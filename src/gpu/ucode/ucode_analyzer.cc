// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/ucode/ucode_analyzer.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace xello::gpu::ucode {

namespace {

struct VFetchStickyState {
  bool valid = false;
  std::uint32_t fetch_slot = 0U;
  std::uint8_t const_index = 0U;
  std::uint8_t const_index_sel = 0U;
  std::uint8_t src_reg = 0U;
  bool src_reg_am = false;
  SwizzleChannel src_channel = SwizzleChannel::kX;
  std::uint8_t stride = 0U;
  bool is_index_rounded = false;
};

struct LiftContext {
  const DecodedShader& decoded;
  ShaderModule& module;
  std::vector<std::string>& warnings;
  AllocType active_alloc = AllocType::kNone;
  bool in_memexport_alloc = false;
  std::uint8_t active_memexport_stream = 0U;
  std::uint8_t active_memexport_alloc_size = 0U;
  std::uint8_t used_memexport_streams = 0U;
  bool active_memexport_has_writes = false;
  std::array<std::int16_t, max_memexport_streams> memexport_stream_consts = {-1, -1, -1, -1};
  VFetchStickyState vfetch_state{};
  std::vector<std::uint32_t> pending_subroutines;
  std::set<std::uint32_t> seen_subroutines;
};

std::uint8_t AllocateNextFreeMemExportStream(const LiftContext& ctx) noexcept {
  for (std::uint8_t s = 0U; s < max_memexport_streams; ++s) {
    if ((ctx.used_memexport_streams & (1U << s)) == 0U) {
      return s;
    }
  }
  return static_cast<std::uint8_t>(max_memexport_streams - 1U);
}

[[nodiscard]] std::uint8_t RawScalarConstIndex(const AluInstruction& alu) noexcept {
  // For IsAluScalarConstOp (mulsc0/1, addsc0/1, subsc0/1), src3_sel is bit 1 of the temp GPR
  // index rather than a const/GPR selector, so raw src3_reg[7:0] is always the 8-bit float
  // constant index even when DecodeAlu split bits [7:6] into src_abs/src_rel_addr.
  if (alu.src_is_const[2]) {
    return alu.src_reg[2];
  }
  return static_cast<std::uint8_t>((alu.src_reg[2] & 0x3FU) | (alu.src_rel_addr[2] ? 0x40U : 0U) |
                                   (alu.src_abs[2] ? 0x80U : 0U));
}

std::int16_t FindMemExportStreamConstIndex(const AluInstruction& alu, bool is_scalar) noexcept {
  if (!is_scalar) {
    // Scan backwards so the trailing stream constant is chosen in standard Xenos idioms:
    //   mad eA, rIdx, cStride, cStream  -> picks cStream (operand 2)
    //   add eA, cOffset, cStream        -> picks cStream (operand 1)
    //   add eA, rIdx, cStream           -> picks cStream (operand 1)
    //   add eA, cStream, rIdx           -> picks cStream (operand 0)
    const std::uint32_t count = AluVectorOperandCount(alu.vector_opc);
    for (std::uint32_t i = count; i > 0U; --i) {
      if (alu.src_is_const[i - 1U]) {
        return static_cast<std::int16_t>(alu.src_reg[i - 1U]);
      }
    }
    return -1;
  }
  if (IsAluScalarConstOp(alu.scalar_opc)) {
    return static_cast<std::int16_t>(RawScalarConstIndex(alu));
  }
  if (alu.src_is_const[2]) {
    return static_cast<std::int16_t>(alu.src_reg[2]);
  }
  return -1;
}

std::uint8_t ResolveMemExportStream(LiftContext& ctx, std::int16_t const_idx) noexcept {
  if (const_idx >= 0) {
    for (std::uint8_t s = 0U; s < max_memexport_streams; ++s) {
      if (ctx.memexport_stream_consts[s] == const_idx) {
        ctx.used_memexport_streams =
            static_cast<std::uint8_t>(ctx.used_memexport_streams | (1U << s));
        return s;
      }
    }
    if (ctx.active_memexport_stream < max_memexport_streams &&
        ctx.memexport_stream_consts[ctx.active_memexport_stream] < 0) {
      ctx.memexport_stream_consts[ctx.active_memexport_stream] = const_idx;
      ctx.used_memexport_streams = static_cast<std::uint8_t>(ctx.used_memexport_streams |
                                                             (1U << ctx.active_memexport_stream));
      return ctx.active_memexport_stream;
    }
    for (std::uint8_t s = 0U; s < max_memexport_streams; ++s) {
      if (ctx.memexport_stream_consts[s] < 0) {
        ctx.memexport_stream_consts[s] = const_idx;
        ctx.used_memexport_streams =
            static_cast<std::uint8_t>(ctx.used_memexport_streams | (1U << s));
        return s;
      }
    }
  }
  const std::uint8_t s = std::min<std::uint8_t>(
      ctx.active_memexport_stream, static_cast<std::uint8_t>(max_memexport_streams - 1U));
  ctx.used_memexport_streams = static_cast<std::uint8_t>(ctx.used_memexport_streams | (1U << s));
  return s;
}

void BackpatchUncommittedMemExportStream(ShaderBlock& block, std::uint8_t stream_idx) noexcept {
  for (std::size_t idx = block.stmts.size(); idx > 0U; --idx) {
    auto& stmt = block.stmts[idx - 1U];
    if (stmt.kind != ShaderStmtKind::kExport) {
      continue;
    }
    if (stmt.export_stmt.target == IrExportTarget::kMemExportCommit ||
        stmt.export_stmt.target == IrExportTarget::kMemExportAddr) {
      break;
    }
    if (stmt.export_stmt.target == IrExportTarget::kMemExportData) {
      stmt.export_stmt.memexport_stream_index = stream_idx;
    }
  }
}

void EmitMemExportCommit(LiftContext& ctx, ShaderBlock& out_block, std::uint32_t slot_index) {
  if (!ctx.active_memexport_has_writes) {
    return;
  }
  ShaderStmt commit{};
  commit.kind = ShaderStmtKind::kExport;
  commit.export_stmt.slot_index = slot_index;
  commit.export_stmt.target = IrExportTarget::kMemExportCommit;
  commit.export_stmt.target_index = 0U;
  commit.export_stmt.write_mask = 0xFU;
  commit.export_stmt.source_ssa_id = 0U;
  commit.export_stmt.memexport_stream_index = ctx.active_memexport_stream;
  commit.export_stmt.memexport_alloc_size = ctx.active_memexport_alloc_size;
  out_block.stmts.push_back(std::move(commit));
  ctx.active_memexport_has_writes = false;
}

std::pair<IrExportTarget, std::uint8_t> ClassifyExportTarget(std::uint8_t dst, ShaderType type,
                                                             AllocType active_alloc) noexcept {
  if (active_alloc == AllocType::kMemory) {
    if (dst == export_mem_addr) {
      return {IrExportTarget::kMemExportAddr, 0U};
    }
    if (dst >= export_mem_data_first && dst <= export_mem_data_last) {
      return {IrExportTarget::kMemExportData,
              static_cast<std::uint8_t>(dst - export_mem_data_first)};
    }
    // Also tolerate legacy 32..35 mapping when alloc_type == kMemory.
    return {IrExportTarget::kMemExportData, static_cast<std::uint8_t>(dst & 0x3U)};
  }

  if (dst == export_position) {
    return {IrExportTarget::kPosition, 0U};
  }
  if (dst == export_point_size) {
    return {IrExportTarget::kPointSize, 0U};
  }
  if (dst == export_depth) {
    return {IrExportTarget::kDepth, 0U};
  }
  if (dst == export_mem_addr) {
    return {IrExportTarget::kMemExportAddr, 0U};
  }
  if (dst >= export_mem_data_first && dst <= export_mem_data_last) {
    return {IrExportTarget::kMemExportData, static_cast<std::uint8_t>(dst - export_mem_data_first)};
  }

  if (type == ShaderType::kPixel && dst < max_color_targets) {
    return {IrExportTarget::kColor, dst};
  }
  if (type == ShaderType::kVertex && dst < max_interpolators) {
    return {IrExportTarget::kInterpolator, dst};
  }
  return {IrExportTarget::kNone, dst};
}

IrOperand BuildAluOperand(const AluInstruction& alu, std::uint32_t src_idx) noexcept {
  IrOperand op{};
  op.kind = alu.src_is_const[src_idx] ? IrOperandKind::kFloatConst : IrOperandKind::kGpr;
  op.index = alu.src_reg[src_idx];
  op.is_relative = alu.src_rel_addr[src_idx];
  op.rel_reg = alu.relative_addressing;
  op.swizzle.channels = DecodeAluSwizzle(alu.src_swiz[src_idx]);
  op.negate = alu.src_negate[src_idx];
  op.abs = alu.src_abs[src_idx];
  return op;
}

IrOperand SplatChannel(IrOperand op, SwizzleChannel ch) noexcept {
  op.swizzle.channels = {ch, ch, ch, ch};
  return op;
}

std::uint8_t ComputeFetchWriteMask(const std::array<SwizzleChannel, 4U>& swiz) noexcept {
  std::uint8_t mask = 0U;
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    if (swiz[i] != SwizzleChannel::kKeep && swiz[i] != SwizzleChannel::kUnused) {
      mask = static_cast<std::uint8_t>(mask | (1U << i));
    }
  }
  return mask;
}

void LiftAluInstruction(const ClauseInstruction& ci, LiftContext& ctx, ShaderBlock& out_block) {
  const AluInstruction& alu = ci.alu;
  const std::uint32_t vm = static_cast<std::uint32_t>(alu.vector_write_mask) & 0xFU;
  const std::uint32_t sm = static_cast<std::uint32_t>(alu.scalar_write_mask) & 0xFU;
  // Xenos export_data unified write-mask rules (both vector & scalar export to vector_dest):
  //   (vm=1, sm=0) -> vector result
  //   (vm=0, sm=1) -> scalar result
  //   (vm=1, sm=1) -> constant 1.0f
  //   (vm=0, sm=0 && scalar_dest_rel=1) -> constant 0.0f
  const auto vec_export_mask = static_cast<std::uint8_t>(alu.export_data ? (vm & ~sm) : vm);
  const auto sca_export_mask = static_cast<std::uint8_t>(alu.export_data ? (sm & ~vm) : sm);
  const auto const1_export_mask = static_cast<std::uint8_t>(alu.export_data ? (vm & sm) : 0U);
  const auto const0_export_mask = static_cast<std::uint8_t>(
      (alu.export_data && alu.scalar_dest_rel) ? (~(vm | sm) & 0xFU) : 0U);

  const bool has_vec = alu.has_vector_op();
  // When export_data overlaps vm & sm for constant 1.0f with retain_prev or reserved scalar
  // opcode, no scalar op is needed.
  const bool has_sca =
      alu.has_scalar_op() &&
      (!alu.export_data ||
       (alu.scalar_opc != AluScalarOpcode::kRetainPrev && !IsAluScalarReserved(alu.scalar_opc)) ||
       sca_export_mask != 0U);
  if (!has_vec && !has_sca && const0_export_mask == 0U && const1_export_mask == 0U) {
    return;
  }

  ShaderStmt alu_stmt{};
  alu_stmt.kind = ShaderStmtKind::kAlu;
  auto& ir = alu_stmt.alu;
  ir.slot_index = ci.slot_index;
  ir.pred_select = alu.pred_select;
  ir.pred_condition = alu.pred_condition;
  ir.relative_addressing = alu.relative_addressing;

  std::vector<ShaderStmt> follow_up;
  auto append_export = [&](std::uint8_t export_mask, bool is_scalar_src, std::uint32_t ssa_id,
                           bool is_mem_scalar_src) {
    if (export_mask == 0U) {
      return;
    }
    const auto [target, target_idx] =
        ClassifyExportTarget(alu.vector_dest, ctx.decoded.shader_type, ctx.active_alloc);
    if (target == IrExportTarget::kNone) {
      return;
    }
    ShaderStmt exp{};
    exp.kind = ShaderStmtKind::kExport;
    exp.export_stmt.slot_index = ci.slot_index;
    exp.export_stmt.target = target;
    exp.export_stmt.target_index = target_idx;
    exp.export_stmt.write_mask = export_mask;
    exp.export_stmt.is_scalar_source = is_scalar_src;
    exp.export_stmt.source_ssa_id = ssa_id;
    exp.export_stmt.pred_select = alu.pred_select;
    exp.export_stmt.pred_condition = alu.pred_condition;
    if (target == IrExportTarget::kMemExportAddr) {
      const std::int16_t const_idx = FindMemExportStreamConstIndex(alu, is_mem_scalar_src);
      const std::uint8_t stream_idx = ResolveMemExportStream(ctx, const_idx);
      ctx.active_memexport_stream = stream_idx;
      ctx.active_memexport_has_writes = true;
      exp.export_stmt.memexport_stream_index = stream_idx;
      exp.export_stmt.memexport_alloc_size = ctx.active_memexport_alloc_size;
      exp.export_stmt.memexport_const_index = const_idx;
      BackpatchUncommittedMemExportStream(out_block, stream_idx);
      for (auto& pending : follow_up) {
        if (pending.kind == ShaderStmtKind::kExport &&
            pending.export_stmt.target == IrExportTarget::kMemExportData) {
          pending.export_stmt.memexport_stream_index = stream_idx;
        }
      }
    } else if (target == IrExportTarget::kMemExportData) {
      ctx.used_memexport_streams = static_cast<std::uint8_t>(ctx.used_memexport_streams |
                                                             (1U << ctx.active_memexport_stream));
      ctx.active_memexport_has_writes = true;
      exp.export_stmt.memexport_stream_index = ctx.active_memexport_stream;
      exp.export_stmt.memexport_alloc_size = ctx.active_memexport_alloc_size;
    }
    follow_up.push_back(std::move(exp));
  };

  // Lift vector half.
  if (has_vec) {
    ir.has_vector = true;
    ir.vector_ssa_id = ctx.module.AllocateSsaId();
    ir.vector_opc = alu.vector_opc;
    ir.vector_operand_count = static_cast<std::uint8_t>(AluVectorOperandCount(alu.vector_opc));
    for (std::uint32_t i = 0U; i < ir.vector_operand_count; ++i) {
      ir.vector_operands[i] = BuildAluOperand(alu, i);
    }
    ir.vector_write_mask = alu.vector_write_mask;
    ir.vector_clamp = alu.vector_clamp;

    if (alu.export_data) {
      ir.vector_writes_gpr = false;
      append_export(vec_export_mask, /*is_scalar_src=*/false, ir.vector_ssa_id,
                    /*is_mem_scalar_src=*/false);
    } else {
      ir.vector_writes_gpr = (alu.vector_write_mask != 0U);
      ir.vector_dst_gpr = alu.vector_dest;
      ir.vector_dst_rel = alu.vector_dest_rel;
    }

    if (IsAluVectorKill(alu.vector_opc)) {
      ShaderStmt kill{};
      kill.kind = ShaderStmtKind::kKill;
      kill.kill.slot_index = ci.slot_index;
      kill.kill.is_scalar = false;
      kill.kill.vector_opc = alu.vector_opc;
      kill.kill.source_ssa_id = ir.vector_ssa_id;
      kill.kill.pred_select = alu.pred_select;
      kill.kill.pred_condition = alu.pred_condition;
      follow_up.push_back(std::move(kill));
    }
  }

  // Lift scalar half.
  // Xenos R500 scalar ALU swizzle convention:
  //   operand 0 (a): src3_swiz[3] (W lane = ((src3_swiz >> 6) + 3) & 3)
  //   operand 1 (b): src3_swiz[0] (X lane = src3_swiz & 3)
  if (has_sca) {
    ir.has_scalar = true;
    ir.scalar_ssa_id = ctx.module.AllocateSsaId();
    ir.scalar_opc = alu.scalar_opc;
    ir.scalar_write_mask = alu.scalar_write_mask;
    ir.scalar_clamp = alu.scalar_clamp;

    const auto src3_swiz = DecodeAluSwizzle(alu.src_swiz[2]);
    if (alu.scalar_opc == AluScalarOpcode::kRetainPrev) {
      ir.scalar_operand_count = 1U;
      ir.scalar_operands[0].kind = IrOperandKind::kPrevScalar;
    } else if (alu.scalar_opc == AluScalarOpcode::kPredSetClr) {
      ir.scalar_operand_count = 0U;
    } else if (IsAluScalarConstOp(alu.scalar_opc)) {
      // Xenos mulsc0/1, addsc0/1, subsc0/1:
      //   operand 0 (a) = float const c[raw src3_reg[7:0]] using src3_swiz[3] (W lane)
      //   operand 1 (b) = temp GPR r[(opc & 1) | (src3_sel << 1) | (src3_swiz & 0x3C)]
      //                   using src3_swiz[0] (X lane)
      // On R500 hardware, `src3_reg_negate` (w1[24]) negates both operands for `subsc0/1`
      // (`(-c) - (-r) = r - c`, matching `subs`), whereas `mulsc0/1` negates only the constant
      // (`(-c) * r = -(c * r)`).
      ir.scalar_operand_count = 2U;
      IrOperand c_op{};
      c_op.kind = IrOperandKind::kFloatConst;
      c_op.index = RawScalarConstIndex(alu);
      const bool uses_c1 = (static_cast<std::uint32_t>(alu.scalar_opc) & 1U) != 0U;
      const bool const_flag = uses_c1 ? alu.const_1_rel_abs : alu.const_0_rel_abs;
      c_op.is_relative = alu.abs_constants ? false : const_flag;
      c_op.rel_reg = alu.relative_addressing;
      c_op.abs = alu.abs_constants ? const_flag : false;
      c_op.negate = alu.src_negate[2];
      ir.scalar_operands[0] = SplatChannel(c_op, src3_swiz[3]);

      const std::uint32_t src3_sel = alu.src_is_const[2] ? 0U : 1U;
      const auto temp_reg = static_cast<std::uint8_t>(
          (static_cast<std::uint32_t>(alu.scalar_opc) & 1U) | (src3_sel << 1U) |
          (static_cast<std::uint32_t>(alu.src_swiz[2]) & 0x3CU));
      IrOperand r_op{};
      r_op.kind = IrOperandKind::kGpr;
      r_op.index = temp_reg;
      r_op.rel_reg = alu.relative_addressing;
      if (alu.scalar_opc == AluScalarOpcode::kSubConst0 ||
          alu.scalar_opc == AluScalarOpcode::kSubConst1) {
        r_op.negate = alu.src_negate[2];
      }
      ir.scalar_operands[1] = SplatChannel(r_op, src3_swiz[0]);
    } else if (alu.scalar_opc == AluScalarOpcode::kAddPrev ||
               alu.scalar_opc == AluScalarOpcode::kMulPrev ||
               alu.scalar_opc == AluScalarOpcode::kMulPrev2 ||
               alu.scalar_opc == AluScalarOpcode::kSubPrev) {
      ir.scalar_operand_count = 2U;
      ir.scalar_operands[0] = SplatChannel(BuildAluOperand(alu, 2U), src3_swiz[3]);
      ir.scalar_operands[1].kind = IrOperandKind::kPrevScalar;
    } else if (AluScalarOperandCount(alu.scalar_opc) == 2U) {
      ir.scalar_operand_count = 2U;
      const IrOperand base = BuildAluOperand(alu, 2U);
      ir.scalar_operands[0] = SplatChannel(base, src3_swiz[3]);
      ir.scalar_operands[1] = SplatChannel(base, src3_swiz[0]);
    } else {
      ir.scalar_operand_count = 1U;
      ir.scalar_operands[0] = SplatChannel(BuildAluOperand(alu, 2U), src3_swiz[3]);
    }

    if (alu.export_data) {
      ir.scalar_writes_gpr = false;
      append_export(sca_export_mask, /*is_scalar_src=*/true, ir.scalar_ssa_id,
                    /*is_mem_scalar_src=*/true);
    } else {
      ir.scalar_writes_gpr = (alu.scalar_write_mask != 0U);
      ir.scalar_dst_gpr = alu.scalar_dest;
      ir.scalar_dst_rel = alu.scalar_dest_rel;
    }

    if (IsAluScalarKill(alu.scalar_opc)) {
      ShaderStmt kill{};
      kill.kind = ShaderStmtKind::kKill;
      kill.kill.slot_index = ci.slot_index;
      kill.kill.is_scalar = true;
      kill.kill.scalar_opc = alu.scalar_opc;
      kill.kill.source_ssa_id = ir.scalar_ssa_id;
      kill.kill.pred_select = alu.pred_select;
      kill.kill.pred_condition = alu.pred_condition;
      follow_up.push_back(std::move(kill));
    }
  }

  if (alu.export_data) {
    append_export(const1_export_mask, /*is_scalar_src=*/true, export_const_one_ssa_id,
                  /*is_mem_scalar_src=*/false);
    append_export(const0_export_mask, /*is_scalar_src=*/true, export_const_zero_ssa_id,
                  /*is_mem_scalar_src=*/false);
  }

  if (ir.has_vector || ir.has_scalar) {
    out_block.stmts.push_back(std::move(alu_stmt));
  }
  for (auto& stmt : follow_up) {
    out_block.stmts.push_back(std::move(stmt));
  }
}

void LiftFetchInstruction(const ClauseInstruction& ci, LiftContext& ctx, ShaderBlock& out_block) {
  if (ci.fetch.is_vertex_fetch) {
    const VertexFetchInstruction& vf = ci.fetch.vfetch;
    ShaderStmt stmt{};
    stmt.kind = ShaderStmtKind::kVFetch;
    auto& ir = stmt.vfetch;
    ir.slot_index = ci.slot_index;
    ir.ssa_id = ctx.module.AllocateSsaId();
    ir.is_mini_fetch = vf.is_mini_fetch;

    if (!vf.is_mini_fetch) {
      ir.fetch_slot = vf.fetch_slot();
      ir.const_index = vf.const_index;
      ir.const_index_sel = vf.const_index_sel;
      ir.src_reg = vf.src_reg;
      ir.src_reg_am = vf.src_reg_am;
      ir.src_channel = static_cast<SwizzleChannel>(vf.src_swiz & 0x3U);
      ir.stride = vf.stride;
      ir.is_index_rounded = vf.is_index_rounded;
      ir.uses_latched_vidx = false;

      ctx.vfetch_state.valid = true;
      ctx.vfetch_state.fetch_slot = ir.fetch_slot;
      ctx.vfetch_state.const_index = ir.const_index;
      ctx.vfetch_state.const_index_sel = ir.const_index_sel;
      ctx.vfetch_state.src_reg = ir.src_reg;
      ctx.vfetch_state.src_reg_am = ir.src_reg_am;
      ctx.vfetch_state.src_channel = ir.src_channel;
      ctx.vfetch_state.stride = ir.stride;
      ctx.vfetch_state.is_index_rounded = ir.is_index_rounded;
    } else if (ctx.vfetch_state.valid) {
      // On Xenos R500 hardware, vfetch_mini inherits fetch_slot, stride (d2[7:0] is undefined in
      // vfetch_mini), index rounding, and the latched integer vertex index from the preceding
      // vfetch_full — even if vfetch_full overwrote src_reg (e.g. `vfetch_full r0, r0.x, vf0`)!
      ir.fetch_slot = ctx.vfetch_state.fetch_slot;
      ir.const_index = ctx.vfetch_state.const_index;
      ir.const_index_sel = ctx.vfetch_state.const_index_sel;
      ir.src_reg = ctx.vfetch_state.src_reg;
      ir.src_reg_am = ctx.vfetch_state.src_reg_am;
      ir.src_channel = ctx.vfetch_state.src_channel;
      ir.stride = ctx.vfetch_state.stride;
      ir.is_index_rounded = ctx.vfetch_state.is_index_rounded;
      ir.uses_latched_vidx = true;
    } else {
      ctx.warnings.push_back(std::format(
          "Slot {}: vfetch_mini encountered without preceding vfetch_full.", ci.slot_index));
      ir.fetch_slot = vf.fetch_slot();
      ir.const_index = vf.const_index;
      ir.const_index_sel = vf.const_index_sel;
      ir.src_reg = vf.src_reg;
      ir.src_reg_am = vf.src_reg_am;
      ir.src_channel = static_cast<SwizzleChannel>(vf.src_swiz & 0x3U);
      ir.stride = vf.stride;
      ir.is_index_rounded = vf.is_index_rounded;
      ir.uses_latched_vidx = false;
    }

    ir.dst_reg = vf.dst_reg;
    ir.dst_reg_am = vf.dst_reg_am;
    ir.dst_swizzle.channels = DecodeFetchDstSwizzle(vf.dst_swiz);
    ir.dst_write_mask = ComputeFetchWriteMask(ir.dst_swizzle.channels);
    ir.format = vf.format;
    ir.is_signed = vf.is_signed;
    ir.is_normalized = vf.is_normalized;
    ir.signed_rf_mode = vf.signed_rf_mode;
    ir.exp_adjust = vf.exp_adjust;
    ir.offset = vf.offset;
    ir.pred_select = vf.pred_select;
    ir.pred_condition = vf.pred_condition;
    out_block.stmts.push_back(std::move(stmt));
  } else {
    const TextureFetchInstruction& tf = ci.fetch.tfetch;
    ShaderStmt stmt{};
    stmt.kind = ShaderStmtKind::kTFetch;
    auto& ir = stmt.tfetch;
    ir.slot_index = ci.slot_index;
    ir.ssa_id = ctx.module.AllocateSsaId();
    ir.opcode = tf.opcode;
    ir.fetch_slot = tf.const_index;
    ir.dimension = tf.dimension;
    ir.src_reg = tf.src_reg;
    ir.src_reg_am = tf.src_reg_am;
    ir.src_swizzle = DecodeTextureSrcSwizzle(tf.src_swiz);
    ir.dst_reg = tf.dst_reg;
    ir.dst_reg_am = tf.dst_reg_am;
    ir.dst_swizzle.channels = DecodeFetchDstSwizzle(tf.dst_swiz);
    ir.dst_write_mask = ComputeFetchWriteMask(ir.dst_swizzle.channels);
    ir.fetch_valid_only = tf.fetch_valid_only;
    ir.unnormalized_coords = tf.unnormalized_coords;
    ir.mag_filter = tf.mag_filter;
    ir.min_filter = tf.min_filter;
    ir.mip_filter = tf.mip_filter;
    ir.aniso_filter = tf.aniso_filter;
    ir.vol_mag_filter = tf.vol_mag_filter;
    ir.vol_min_filter = tf.vol_min_filter;
    ir.use_computed_lod = tf.use_computed_lod;
    ir.use_register_lod = tf.use_register_lod;
    ir.use_register_gradients = tf.use_register_gradients;
    ir.lod_bias = tf.lod_bias;
    ir.offset_x = tf.offset_x;
    ir.offset_y = tf.offset_y;
    ir.offset_z = tf.offset_z;
    ir.pred_select = tf.pred_select;
    ir.pred_condition = tf.pred_condition;
    out_block.stmts.push_back(std::move(stmt));
  }
}

void LiftClause(std::uint32_t cf_index, LiftContext& ctx, ShaderBlock& out_block) {
  const DecodedClause* clause = ctx.decoded.FindClause(cf_index);
  if (clause == nullptr) {
    return;
  }
  for (const auto& ci : clause->instructions) {
    if (ci.is_fetch) {
      LiftFetchInstruction(ci, ctx, out_block);
    } else {
      LiftAluInstruction(ci, ctx, out_block);
    }
  }
}

[[nodiscard]] std::optional<std::uint32_t> ResolveCfTarget(const ControlFlowInstruction& cf,
                                                           std::uint32_t cf_index) noexcept {
  if (cf.addressing_mode == AddressingMode::kAbsolute) {
    return cf.address;
  }
  const bool is_backward =
      (cf.opcode == ControlFlowOpcode::kLoopEnd) ||
      ((cf.opcode == ControlFlowOpcode::kCondJmp || cf.opcode == ControlFlowOpcode::kCondCall) &&
       cf.direction);
  if (is_backward) {
    if (cf.address > cf_index) {
      return std::nullopt;
    }
    return cf_index - cf.address;
  }
  return cf_index + cf.address;
}

std::uint32_t FindMatchingLoopEnd(const std::vector<ControlFlowInstruction>& cfs,
                                  std::uint32_t loop_start_idx, std::uint32_t end_cf) noexcept {
  const auto& start_cf = cfs[loop_start_idx];
  // First honor explicit hardware target address when it points directly after a matching LoopEnd.
  const std::optional<std::uint32_t> resolved = ResolveCfTarget(start_cf, loop_start_idx);
  if (resolved.has_value() && *resolved > loop_start_idx + 1U && *resolved <= end_cf) {
    const std::uint32_t candidate = *resolved - 1U;
    if (cfs[candidate].opcode == ControlFlowOpcode::kLoopEnd &&
        cfs[candidate].loop_id == start_cf.loop_id) {
      return candidate;
    }
  }

  // Fallback: lexical nesting scan for LoopStart / LoopEnd pairs.
  std::uint32_t depth = 1U;
  for (std::uint32_t i = loop_start_idx + 1U; i < end_cf; ++i) {
    if (cfs[i].opcode == ControlFlowOpcode::kLoopStart) {
      ++depth;
    } else if (cfs[i].opcode == ControlFlowOpcode::kLoopEnd) {
      --depth;
      if (depth == 0U) {
        return i;
      }
    }
  }
  return end_cf;
}

bool RangeNeedsStateMachine(const std::vector<ControlFlowInstruction>& cfs, std::uint32_t start_cf,
                            std::uint32_t end_cf, bool stop_on_return, std::uint32_t nesting_depth,
                            std::optional<std::uint32_t> active_loop_end_cf) {
  std::uint32_t i = start_cf;
  while (i < end_cf && i < cfs.size()) {
    const ControlFlowInstruction& cf = cfs[i];
    switch (cf.opcode) {
      case ControlFlowOpcode::kNop:
      case ControlFlowOpcode::kMarkVsFetchDone:
      case ControlFlowOpcode::kAlloc:
      case ControlFlowOpcode::kCondCall:
      case ControlFlowOpcode::kLoopEnd:
        ++i;
        break;

      case ControlFlowOpcode::kExec:
      case ControlFlowOpcode::kExecEnd:
        if (IsControlFlowEnd(cf.opcode)) {
          return false;
        }
        ++i;
        break;

      case ControlFlowOpcode::kCondExec:
      case ControlFlowOpcode::kCondExecEnd: {
        bool ended = IsControlFlowEnd(cf.opcode);
        if (!ended && i + 1U < end_cf && IsControlFlowCondExec(cfs[i + 1U].opcode) &&
            cfs[i + 1U].bool_addr == cf.bool_addr && cfs[i + 1U].condition != cf.condition) {
          ++i;
          ended = IsControlFlowEnd(cfs[i].opcode);
        }
        if (ended) {
          return false;
        }
        ++i;
        break;
      }

      case ControlFlowOpcode::kCondExecPred:
      case ControlFlowOpcode::kCondExecPredEnd:
      case ControlFlowOpcode::kCondExecPredClean:
      case ControlFlowOpcode::kCondExecPredCleanEnd: {
        bool ended = IsControlFlowEnd(cf.opcode);
        if (cf.opcode == ControlFlowOpcode::kCondExecPredClean && !ended && i + 1U < end_cf &&
            IsControlFlowPredicatedExec(cfs[i + 1U].opcode) &&
            cfs[i + 1U].condition != cf.condition) {
          ++i;
          ended = IsControlFlowEnd(cfs[i].opcode);
        }
        if (ended) {
          return false;
        }
        ++i;
        break;
      }

      case ControlFlowOpcode::kLoopStart: {
        const std::uint32_t loop_end_idx = FindMatchingLoopEnd(cfs, i, end_cf);
        if (loop_end_idx < end_cf) {
          if (RangeNeedsStateMachine(cfs, i + 1U, loop_end_idx, stop_on_return, nesting_depth + 1U,
                                     loop_end_idx)) {
            return true;
          }
          i = loop_end_idx + 1U;
        } else {
          return RangeNeedsStateMachine(cfs, i + 1U, end_cf, stop_on_return, nesting_depth + 1U,
                                        std::nullopt);
        }
        break;
      }

      case ControlFlowOpcode::kCondJmp: {
        const std::optional<std::uint32_t> resolved_target = ResolveCfTarget(cf, i);
        if (!resolved_target.has_value()) {
          return true;
        }
        const std::uint32_t target = *resolved_target;
        if (active_loop_end_cf.has_value() &&
            (target == *active_loop_end_cf || target == *active_loop_end_cf + 1U)) {
          ++i;
          break;
        }
        if (cf.is_unconditional) {
          if (target > i && target <= end_cf) {
            i = target;
            continue;
          }
          return true;
        }
        if (target > i + 1U && target <= end_cf) {
          const std::uint32_t pre_target = target - 1U;
          std::optional<std::uint32_t> merge_target;
          if (pre_target > i && cfs[pre_target].opcode == ControlFlowOpcode::kCondJmp &&
              cfs[pre_target].is_unconditional) {
            merge_target = ResolveCfTarget(cfs[pre_target], pre_target);
          }
          if (merge_target.has_value() && *merge_target > target && *merge_target <= end_cf) {
            const std::uint32_t merge_cf = *merge_target;
            if (RangeNeedsStateMachine(cfs, i + 1U, pre_target, stop_on_return, nesting_depth + 1U,
                                       active_loop_end_cf) ||
                RangeNeedsStateMachine(cfs, target, merge_cf, stop_on_return, nesting_depth + 1U,
                                       active_loop_end_cf)) {
              return true;
            }
            i = merge_cf;
          } else {
            if (RangeNeedsStateMachine(cfs, i + 1U, target, stop_on_return, nesting_depth + 1U,
                                       active_loop_end_cf)) {
              return true;
            }
            i = target;
          }
          continue;
        }
        return true;
      }

      case ControlFlowOpcode::kReturn:
        if (stop_on_return && nesting_depth == 0U) {
          return false;
        }
        ++i;
        break;
    }
  }
  return false;
}

void LiftCfStateMachine(LiftContext& ctx, std::uint32_t start_cf, std::uint32_t end_cf,
                        ShaderBlock& out_block, bool stop_on_return) {
  const auto& cfs = ctx.decoded.cf_instructions;
  const std::uint32_t limit =
      std::min<std::uint32_t>(end_cf, static_cast<std::uint32_t>(cfs.size()));
  if (start_cf >= limit) {
    return;
  }

  // Pair kLoopStart <-> kLoopEnd within [0, limit).
  std::unordered_map<std::uint32_t, std::uint32_t> loop_pairs;
  for (std::uint32_t idx = 0U; idx < limit; ++idx) {
    if (cfs[idx].opcode == ControlFlowOpcode::kLoopStart) {
      const std::uint32_t end_idx = FindMatchingLoopEnd(cfs, idx, limit);
      if (end_idx < limit) {
        loop_pairs[idx] = end_idx;
        loop_pairs[end_idx] = idx;
      }
    }
  }

  // Collect all reachable CF indices starting from start_cf so unrelated subroutines are excluded.
  std::set<std::uint32_t> reachable;
  std::vector<std::uint32_t> worklist;
  worklist.push_back(start_cf);
  reachable.insert(start_cf);
  auto enqueue = [&](std::uint32_t next) {
    if (next < limit && reachable.insert(next).second) {
      worklist.push_back(next);
    }
  };

  while (!worklist.empty()) {
    const std::uint32_t pc = worklist.back();
    worklist.pop_back();
    const ControlFlowInstruction& cf = cfs[pc];
    switch (cf.opcode) {
      case ControlFlowOpcode::kExecEnd:
      case ControlFlowOpcode::kCondExecEnd:
      case ControlFlowOpcode::kCondExecPredEnd:
      case ControlFlowOpcode::kCondExecPredCleanEnd:
        break;
      case ControlFlowOpcode::kReturn:
        if (!stop_on_return) {
          enqueue(pc + 1U);
        }
        break;
      case ControlFlowOpcode::kCondJmp:
        if (const auto target = ResolveCfTarget(cf, pc); target.has_value()) {
          enqueue(*target);
        }
        if (!cf.is_unconditional) {
          enqueue(pc + 1U);
        }
        break;
      case ControlFlowOpcode::kLoopStart:
        enqueue(pc + 1U);
        if (const auto it = loop_pairs.find(pc); it != loop_pairs.end()) {
          enqueue(it->second + 1U);
        }
        break;
      case ControlFlowOpcode::kLoopEnd:
        enqueue(pc + 1U);
        if (const auto it = loop_pairs.find(pc); it != loop_pairs.end()) {
          enqueue(it->second + 1U);
        }
        break;
      default:
        enqueue(pc + 1U);
        break;
    }
  }

  ShaderStmt sm_stmt{};
  sm_stmt.kind = ShaderStmtKind::kCfStateMachine;
  sm_stmt.cf_state_machine.entry_cf_index = start_cf;
  sm_stmt.cf_state_machine.exit_cf_index = limit;
  sm_stmt.cf_state_machine.cases.reserve(reachable.size());

  for (const std::uint32_t pc : reachable) {
    const ControlFlowInstruction& cf = cfs[pc];
    IrCfStateCase cf_case{};
    cf_case.cf_index = pc;
    cf_case.next_cf_index = pc + 1U;

    switch (cf.opcode) {
      case ControlFlowOpcode::kNop:
      case ControlFlowOpcode::kMarkVsFetchDone:
        break;

      case ControlFlowOpcode::kAlloc:
        if (ctx.active_memexport_has_writes) {
          EmitMemExportCommit(ctx, cf_case.body, pc);
        }
        ctx.active_alloc = cf.alloc_type;
        if (cf.alloc_type == AllocType::kMemory) {
          ctx.in_memexport_alloc = true;
          ctx.active_memexport_stream = AllocateNextFreeMemExportStream(ctx);
          ctx.active_memexport_alloc_size =
              static_cast<std::uint8_t>(std::min<std::uint8_t>(cf.alloc_size, 4U));
          ctx.active_memexport_has_writes = false;
        } else {
          ctx.in_memexport_alloc = false;
        }
        break;

      case ControlFlowOpcode::kExec:
      case ControlFlowOpcode::kExecEnd:
        LiftClause(pc, ctx, cf_case.body);
        if (IsControlFlowEnd(cf.opcode)) {
          if (ctx.active_memexport_has_writes) {
            EmitMemExportCommit(ctx, cf_case.body, pc);
          }
          cf_case.ends_shader = true;
        }
        break;

      case ControlFlowOpcode::kCondExec:
      case ControlFlowOpcode::kCondExecEnd: {
        ShaderStmt if_stmt{};
        if_stmt.kind = ShaderStmtKind::kIf;
        if_stmt.if_stmt.is_predicated = false;
        if_stmt.if_stmt.bool_addr = cf.bool_addr;
        if_stmt.if_stmt.expected_condition = cf.condition;
        LiftClause(pc, ctx, if_stmt.if_stmt.then_stmts);
        cf_case.body.stmts.push_back(std::move(if_stmt));
        if (IsControlFlowEnd(cf.opcode)) {
          if (ctx.active_memexport_has_writes) {
            EmitMemExportCommit(ctx, cf_case.body, pc);
          }
          cf_case.ends_shader = true;
        }
        break;
      }

      case ControlFlowOpcode::kCondExecPred:
      case ControlFlowOpcode::kCondExecPredEnd:
      case ControlFlowOpcode::kCondExecPredClean:
      case ControlFlowOpcode::kCondExecPredCleanEnd: {
        ShaderStmt if_stmt{};
        if_stmt.kind = ShaderStmtKind::kIf;
        if_stmt.if_stmt.is_predicated = true;
        if_stmt.if_stmt.expected_condition = cf.condition;
        LiftClause(pc, ctx, if_stmt.if_stmt.then_stmts);
        cf_case.body.stmts.push_back(std::move(if_stmt));
        if (IsControlFlowEnd(cf.opcode)) {
          if (ctx.active_memexport_has_writes) {
            EmitMemExportCommit(ctx, cf_case.body, pc);
          }
          cf_case.ends_shader = true;
        }
        break;
      }

      case ControlFlowOpcode::kLoopStart:
        cf_case.is_loop_start = true;
        cf_case.loop_const_index = cf.loop_id;
        cf_case.loop_is_repeat = cf.is_repeat;
        if (const auto it = loop_pairs.find(pc); it != loop_pairs.end()) {
          cf_case.loop_pair_cf_index = it->second;
        } else {
          cf_case.loop_pair_cf_index = limit;
        }
        break;

      case ControlFlowOpcode::kLoopEnd:
        cf_case.is_loop_end = true;
        cf_case.loop_has_predicated_break = cf.is_predicated_break;
        cf_case.loop_break_condition = cf.condition;
        if (const auto it = loop_pairs.find(pc); it != loop_pairs.end()) {
          cf_case.loop_pair_cf_index = it->second;
        } else {
          cf_case.loop_pair_cf_index = pc;
        }
        break;

      case ControlFlowOpcode::kCondJmp: {
        const std::optional<std::uint32_t> resolved_target = ResolveCfTarget(cf, pc);
        const std::uint32_t target =
            (resolved_target.has_value() && *resolved_target < limit) ? *resolved_target : limit;
        cf_case.has_jump = true;
        cf_case.jump = IrCfJumpEdge{
            .is_unconditional = cf.is_unconditional,
            .is_predicated = cf.is_predicated,
            .bool_addr = cf.bool_addr,
            .expected_condition = cf.condition,
            .target_cf_index = target,
        };
        break;
      }

      case ControlFlowOpcode::kCondCall: {
        const std::optional<std::uint32_t> resolved_target = ResolveCfTarget(cf, pc);
        if (resolved_target.has_value() && *resolved_target < cfs.size()) {
          const std::uint32_t target = *resolved_target;
          if (ctx.seen_subroutines.insert(target).second) {
            ctx.pending_subroutines.push_back(target);
          }
          ShaderStmt call{};
          call.kind = ShaderStmtKind::kCall;
          call.call_stmt.target_cf_index = target;
          call.call_stmt.target_name = std::format("xenos_sub_{}", target);
          call.call_stmt.is_unconditional = cf.is_unconditional;
          call.call_stmt.is_predicated = cf.is_predicated;
          call.call_stmt.bool_addr = cf.bool_addr;
          call.call_stmt.expected_condition = cf.condition;
          cf_case.body.stmts.push_back(std::move(call));
        } else {
          ctx.warnings.push_back(std::format(
              "CF[{}]: kCondCall target {} out of range.", pc,
              resolved_target.has_value() ? std::to_string(*resolved_target) : "underflow"));
        }
        break;
      }

      case ControlFlowOpcode::kReturn:
        if (ctx.active_memexport_has_writes) {
          EmitMemExportCommit(ctx, cf_case.body, pc);
        }
        cf_case.returns_subroutine = true;
        break;
    }

    sm_stmt.cf_state_machine.cases.push_back(std::move(cf_case));
  }

  out_block.stmts.push_back(std::move(sm_stmt));
}

void LiftCfRange(LiftContext& ctx, std::uint32_t start_cf, std::uint32_t end_cf,
                 ShaderBlock& out_block, bool stop_on_return, std::uint32_t nesting_depth = 0U,
                 std::optional<std::uint32_t> active_loop_end_cf = std::nullopt) {
  const auto& cfs = ctx.decoded.cf_instructions;
  if (nesting_depth == 0U &&
      RangeNeedsStateMachine(cfs, start_cf, end_cf, stop_on_return, 0U, std::nullopt)) {
    LiftCfStateMachine(ctx, start_cf, end_cf, out_block, stop_on_return);
    return;
  }

  std::uint32_t i = start_cf;

  while (i < end_cf && i < cfs.size()) {
    const ControlFlowInstruction& cf = cfs[i];
    switch (cf.opcode) {
      case ControlFlowOpcode::kNop:
      case ControlFlowOpcode::kMarkVsFetchDone:
        ++i;
        break;

      case ControlFlowOpcode::kAlloc:
        if (ctx.active_memexport_has_writes) {
          EmitMemExportCommit(ctx, out_block, i);
        }
        ctx.active_alloc = cf.alloc_type;
        if (cf.alloc_type == AllocType::kMemory) {
          ctx.in_memexport_alloc = true;
          ctx.active_memexport_stream = AllocateNextFreeMemExportStream(ctx);
          ctx.active_memexport_alloc_size =
              static_cast<std::uint8_t>(std::min<std::uint8_t>(cf.alloc_size, 4U));
          ctx.active_memexport_has_writes = false;
        } else {
          ctx.in_memexport_alloc = false;
        }
        ++i;
        break;

      case ControlFlowOpcode::kExec:
      case ControlFlowOpcode::kExecEnd: {
        LiftClause(i, ctx, out_block);
        if (IsControlFlowEnd(cf.opcode)) {
          if (ctx.active_memexport_has_writes) {
            EmitMemExportCommit(ctx, out_block, i);
          }
          if (nesting_depth > 0U) {
            ShaderStmt end_stmt{};
            end_stmt.kind = ShaderStmtKind::kEndShader;
            out_block.stmts.push_back(std::move(end_stmt));
          }
          return;
        }
        ++i;
        break;
      }

      case ControlFlowOpcode::kCondExec:
      case ControlFlowOpcode::kCondExecEnd: {
        ShaderStmt if_stmt{};
        if_stmt.kind = ShaderStmtKind::kIf;
        if_stmt.if_stmt.is_predicated = false;
        if_stmt.if_stmt.bool_addr = cf.bool_addr;
        if_stmt.if_stmt.expected_condition = cf.condition;
        LiftClause(i, ctx, if_stmt.if_stmt.then_stmts);

        bool ended = IsControlFlowEnd(cf.opcode);
        // Merge adjacent complementary CondExec (same bool_addr, opposite condition) into if/else.
        if (!ended && i + 1U < end_cf && IsControlFlowCondExec(cfs[i + 1U].opcode) &&
            cfs[i + 1U].bool_addr == cf.bool_addr && cfs[i + 1U].condition != cf.condition) {
          ++i;
          LiftClause(i, ctx, if_stmt.if_stmt.else_stmts);
          ended = IsControlFlowEnd(cfs[i].opcode);
        }

        out_block.stmts.push_back(std::move(if_stmt));
        if (ended) {
          if (ctx.active_memexport_has_writes) {
            EmitMemExportCommit(ctx, out_block, i);
          }
          if (nesting_depth > 0U) {
            ShaderStmt end_stmt{};
            end_stmt.kind = ShaderStmtKind::kEndShader;
            out_block.stmts.push_back(std::move(end_stmt));
          }
          return;
        }
        ++i;
        break;
      }

      case ControlFlowOpcode::kCondExecPred:
      case ControlFlowOpcode::kCondExecPredEnd:
      case ControlFlowOpcode::kCondExecPredClean:
      case ControlFlowOpcode::kCondExecPredCleanEnd: {
        ShaderStmt if_stmt{};
        if_stmt.kind = ShaderStmtKind::kIf;
        if_stmt.if_stmt.is_predicated = true;
        if_stmt.if_stmt.expected_condition = cf.condition;
        LiftClause(i, ctx, if_stmt.if_stmt.then_stmts);

        bool ended = IsControlFlowEnd(cf.opcode);
        // Only fuse into if/else when the first clause is kCondExecPredClean (guaranteed not to
        // modify p0). Non-clean kCondExecPred may mutate p0 via setp_*/setp_pop/setp_inv.
        if (cf.opcode == ControlFlowOpcode::kCondExecPredClean && !ended && i + 1U < end_cf &&
            IsControlFlowPredicatedExec(cfs[i + 1U].opcode) &&
            cfs[i + 1U].condition != cf.condition) {
          ++i;
          LiftClause(i, ctx, if_stmt.if_stmt.else_stmts);
          ended = IsControlFlowEnd(cfs[i].opcode);
        }

        out_block.stmts.push_back(std::move(if_stmt));
        if (ended) {
          if (ctx.active_memexport_has_writes) {
            EmitMemExportCommit(ctx, out_block, i);
          }
          if (nesting_depth > 0U) {
            ShaderStmt end_stmt{};
            end_stmt.kind = ShaderStmtKind::kEndShader;
            out_block.stmts.push_back(std::move(end_stmt));
          }
          return;
        }
        ++i;
        break;
      }

      case ControlFlowOpcode::kLoopStart: {
        const std::uint32_t loop_end_idx = FindMatchingLoopEnd(cfs, i, end_cf);
        ShaderStmt loop_stmt{};
        loop_stmt.kind = ShaderStmtKind::kLoop;
        loop_stmt.loop_stmt.loop_const_index = cf.loop_id;
        loop_stmt.loop_stmt.is_repeat = cf.is_repeat;

        if (loop_end_idx < end_cf) {
          const auto& end_inst = cfs[loop_end_idx];
          loop_stmt.loop_stmt.has_predicated_break = end_inst.is_predicated_break;
          loop_stmt.loop_stmt.break_condition = end_inst.condition;
          LiftCfRange(ctx, i + 1U, loop_end_idx, loop_stmt.loop_stmt.body, stop_on_return,
                      nesting_depth + 1U, loop_end_idx);
          if (ctx.active_memexport_has_writes) {
            EmitMemExportCommit(ctx, loop_stmt.loop_stmt.body, loop_end_idx);
          }
          out_block.stmts.push_back(std::move(loop_stmt));
          i = loop_end_idx + 1U;
        } else {
          ctx.warnings.push_back(std::format("CF[{}]: kLoopStart without matching kLoopEnd.", i));
          LiftCfRange(ctx, i + 1U, end_cf, loop_stmt.loop_stmt.body, stop_on_return,
                      nesting_depth + 1U, std::nullopt);
          if (ctx.active_memexport_has_writes) {
            EmitMemExportCommit(ctx, loop_stmt.loop_stmt.body, end_cf);
          }
          out_block.stmts.push_back(std::move(loop_stmt));
          return;
        }
        break;
      }

      case ControlFlowOpcode::kLoopEnd: {
        // Standalone unmatched LoopEnd inside range.
        ++i;
        break;
      }

      case ControlFlowOpcode::kCondJmp: {
        const std::optional<std::uint32_t> resolved_target = ResolveCfTarget(cf, i);
        if (!resolved_target.has_value()) {
          ctx.warnings.push_back(
              std::format("CF[{}]: unstructured kCondJmp relative target underflow ignored.", i));
          ++i;
          break;
        }
        const std::uint32_t target = *resolved_target;
        // Structured loop continue (target == loop_end) or break (target == loop_end + 1).
        if (active_loop_end_cf.has_value() &&
            (target == *active_loop_end_cf || target == *active_loop_end_cf + 1U)) {
          ShaderStmt flow_stmt{};
          flow_stmt.kind =
              (target == *active_loop_end_cf) ? ShaderStmtKind::kContinue : ShaderStmtKind::kBreak;
          if (cf.is_unconditional) {
            out_block.stmts.push_back(std::move(flow_stmt));
          } else {
            ShaderStmt if_stmt{};
            if_stmt.kind = ShaderStmtKind::kIf;
            if_stmt.if_stmt.is_predicated = cf.is_predicated;
            if_stmt.if_stmt.bool_addr = cf.bool_addr;
            if_stmt.if_stmt.expected_condition = cf.condition;
            if_stmt.if_stmt.then_stmts.stmts.push_back(std::move(flow_stmt));
            out_block.stmts.push_back(std::move(if_stmt));
          }
          ++i;
          break;
        }

        if (cf.is_unconditional) {
          if (target > i && target <= end_cf) {
            i = target;
            continue;
          }
          ++i;
          break;
        }

        // Structured forward conditional jump: skip [i + 1, target) when jump condition holds.
        if (target > i + 1U && target <= end_cf) {
          ShaderStmt if_stmt{};
          if_stmt.kind = ShaderStmtKind::kIf;
          if_stmt.if_stmt.is_predicated = cf.is_predicated;
          if_stmt.if_stmt.bool_addr = cf.bool_addr;
          // Body executes when jump is NOT taken.
          if_stmt.if_stmt.expected_condition = !cf.condition;

          // Detect classic if/else diamond: last CF before target is unconditional forward jump.
          const std::uint32_t pre_target = target - 1U;
          std::optional<std::uint32_t> merge_target;
          if (pre_target > i && cfs[pre_target].opcode == ControlFlowOpcode::kCondJmp &&
              cfs[pre_target].is_unconditional) {
            merge_target = ResolveCfTarget(cfs[pre_target], pre_target);
          }
          if (merge_target.has_value() && *merge_target > target && *merge_target <= end_cf) {
            const std::uint32_t merge_cf = *merge_target;
            LiftCfRange(ctx, i + 1U, pre_target, if_stmt.if_stmt.then_stmts, stop_on_return,
                        nesting_depth + 1U, active_loop_end_cf);
            LiftCfRange(ctx, target, merge_cf, if_stmt.if_stmt.else_stmts, stop_on_return,
                        nesting_depth + 1U, active_loop_end_cf);
            out_block.stmts.push_back(std::move(if_stmt));
            i = merge_cf;
          } else {
            LiftCfRange(ctx, i + 1U, target, if_stmt.if_stmt.then_stmts, stop_on_return,
                        nesting_depth + 1U, active_loop_end_cf);
            out_block.stmts.push_back(std::move(if_stmt));
            i = target;
          }
          continue;
        }

        ctx.warnings.push_back(
            std::format("CF[{}]: unstructured kCondJmp target {} ignored.", i, target));
        ++i;
        break;
      }

      case ControlFlowOpcode::kCondCall: {
        const std::optional<std::uint32_t> resolved_target = ResolveCfTarget(cf, i);
        if (resolved_target.has_value() && *resolved_target < cfs.size()) {
          const std::uint32_t target = *resolved_target;
          if (ctx.seen_subroutines.insert(target).second) {
            ctx.pending_subroutines.push_back(target);
          }
          ShaderStmt call{};
          call.kind = ShaderStmtKind::kCall;
          call.call_stmt.target_cf_index = target;
          call.call_stmt.target_name = std::format("xenos_sub_{}", target);
          call.call_stmt.is_unconditional = cf.is_unconditional;
          call.call_stmt.is_predicated = cf.is_predicated;
          call.call_stmt.bool_addr = cf.bool_addr;
          call.call_stmt.expected_condition = cf.condition;
          out_block.stmts.push_back(std::move(call));
        } else {
          ctx.warnings.push_back(std::format(
              "CF[{}]: kCondCall target {} out of range.", i,
              resolved_target.has_value() ? std::to_string(*resolved_target) : "underflow"));
        }
        ++i;
        break;
      }

      case ControlFlowOpcode::kReturn: {
        if (ctx.active_memexport_has_writes) {
          EmitMemExportCommit(ctx, out_block, i);
        }
        ShaderStmt ret{};
        ret.kind = ShaderStmtKind::kReturn;
        ret.return_stmt.cf_index = i;
        out_block.stmts.push_back(std::move(ret));
        if (stop_on_return) {
          return;
        }
        ++i;
        break;
      }
    }
  }
}

struct TextureBindingRecord {
  TextureBinding binding{};
  bool from_sample_op = false;
};

struct MetadataCollector {
  ShaderMetadata meta{};
  // Tracks per-channel writes before read (detects PS interpolator inputs r0..r15 accurately even
  // after partial-lane writes like `mov r0.w, c0.x`).
  std::array<std::uint8_t, max_gpr_count> written_gpr_masks{};
  bool r0x_overwritten = false;
  bool last_vfetch_computed_index = false;
  std::set<std::tuple<std::uint32_t, std::uint8_t, std::int32_t, std::uint8_t, bool, bool, bool>>
      seen_vfetch;
  std::unordered_map<std::uint8_t, TextureBindingRecord> seen_tfetch;

  [[nodiscard]] static std::uint8_t OperandReadMask(const IrOperand& op,
                                                    std::uint8_t active_mask) noexcept {
    std::uint8_t read_mask = 0U;
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      if ((active_mask & (1U << i)) == 0U) {
        continue;
      }
      const auto ch = static_cast<std::uint32_t>(op.swizzle.channels[i]);
      if (ch < 4U) {
        read_mask = static_cast<std::uint8_t>(read_mask | (1U << ch));
      }
    }
    return read_mask;
  }

  void RecordGprRead(std::uint32_t reg, bool is_relative, std::uint8_t read_mask = 0xFU) noexcept {
    if (is_relative) {
      meta.uses_dynamic_indexing = true;
      if (meta.shader_type == ShaderType::kPixel) {
        for (std::uint32_t r = 0U; r < max_interpolators; ++r) {
          if (written_gpr_masks[r] != 0xFU) {
            meta.interpolator_mask = static_cast<std::uint16_t>(meta.interpolator_mask | (1U << r));
          }
        }
      }
    }
    if (reg < max_gpr_count) {
      meta.max_gpr_used = std::max(meta.max_gpr_used, reg + 1U);
      // In Xenos pixel shaders, interpolators arrive directly in r0..r15 at shader entry.
      if (meta.shader_type == ShaderType::kPixel && reg < max_interpolators &&
          (static_cast<std::uint32_t>(read_mask) &
           (~static_cast<std::uint32_t>(written_gpr_masks[reg]) & 0xFU)) != 0U) {
        meta.interpolator_mask = static_cast<std::uint16_t>(meta.interpolator_mask | (1U << reg));
      }
    }
  }

  void RecordGprWrite(std::uint32_t reg, bool is_relative,
                      std::uint8_t write_mask = 0xFU) noexcept {
    if (is_relative) {
      meta.uses_dynamic_indexing = true;
      r0x_overwritten = true;
      return;
    }
    if (reg == 0U && (write_mask & 0x1U) != 0U) {
      r0x_overwritten = true;
    }
    if (reg < max_gpr_count) {
      meta.max_gpr_used = std::max(meta.max_gpr_used, reg + 1U);
      written_gpr_masks[reg] =
          static_cast<std::uint8_t>(written_gpr_masks[reg] | (write_mask & 0xFU));
    }
  }

  void RecordOperand(const IrOperand& op, std::uint8_t active_mask = 0xFU) noexcept {
    if (op.is_relative) {
      meta.uses_dynamic_indexing = true;
    }
    if (op.kind == IrOperandKind::kGpr) {
      RecordGprRead(op.index, op.is_relative, OperandReadMask(op, active_mask));
    } else if (op.kind == IrOperandKind::kFloatConst) {
      meta.MarkFloatConstant(op.index);
    }
  }

  void VisitBlock(const ShaderBlock& block) {
    for (const auto& stmt : block.stmts) {
      switch (stmt.kind) {
        case ShaderStmtKind::kAlu: {
          const auto& alu = stmt.alu;
          const bool predicated = alu.pred_select == AluPredicateSelect::kEqual ||
                                  alu.pred_select == AluPredicateSelect::kNotEqual;
          if (predicated) {
            meta.uses_predication = true;
          }
          // Record reads for BOTH vector and scalar before writes (dual-issue semantics).
          if (alu.has_vector) {
            for (std::uint32_t i = 0U; i < alu.vector_operand_count; ++i) {
              RecordOperand(alu.vector_operands[i], 0xFU);
            }
            if (IsAluVectorPredPush(alu.vector_opc)) {
              meta.uses_predication = true;
            }
            if (alu.vector_opc == AluVectorOpcode::kMovA) {
              meta.uses_dynamic_indexing = true;
            }
          }
          if (alu.has_scalar) {
            for (std::uint32_t i = 0U; i < alu.scalar_operand_count; ++i) {
              RecordOperand(alu.scalar_operands[i], 0x1U);
            }
            if (IsAluScalarPredOp(alu.scalar_opc)) {
              meta.uses_predication = true;
            }
            if (alu.scalar_opc == AluScalarOpcode::kMovAs ||
                alu.scalar_opc == AluScalarOpcode::kMovAFloor) {
              meta.uses_dynamic_indexing = true;
            }
          }
          if (alu.has_vector && alu.vector_writes_gpr) {
            if (!predicated) {
              RecordGprWrite(alu.vector_dst_gpr, alu.vector_dst_rel, alu.vector_write_mask);
            } else if (alu.vector_dst_gpr < max_gpr_count) {
              meta.max_gpr_used = std::max(meta.max_gpr_used, alu.vector_dst_gpr + 1U);
              if (alu.vector_dst_rel ||
                  (alu.vector_dst_gpr == 0U && (alu.vector_write_mask & 0x1U) != 0U)) {
                r0x_overwritten = true;
              }
            }
          }
          if (alu.has_scalar && alu.scalar_writes_gpr) {
            if (!predicated) {
              RecordGprWrite(alu.scalar_dst_gpr, alu.scalar_dst_rel, alu.scalar_write_mask);
            } else if (alu.scalar_dst_gpr < max_gpr_count) {
              meta.max_gpr_used = std::max(meta.max_gpr_used, alu.scalar_dst_gpr + 1U);
              if (alu.scalar_dst_rel ||
                  (alu.scalar_dst_gpr == 0U && (alu.scalar_write_mask & 0x1U) != 0U)) {
                r0x_overwritten = true;
              }
            }
          }
          break;
        }

        case ShaderStmtKind::kVFetch: {
          const auto& vf = stmt.vfetch;
          if (vf.pred_select) {
            meta.uses_predication = true;
          }
          const bool r0x_modified = r0x_overwritten || meta.uses_dynamic_indexing;
          bool computed_index = false;
          if (!vf.uses_latched_vidx) {
            const auto src_ch = static_cast<std::uint32_t>(vf.src_channel);
            const std::uint8_t src_mask =
                (src_ch < 4U) ? static_cast<std::uint8_t>(1U << src_ch) : 0xFU;
            RecordGprRead(vf.src_reg, vf.src_reg_am, src_mask);
            computed_index = (vf.src_reg != 0U) || (vf.src_channel != SwizzleChannel::kX) ||
                             vf.src_reg_am || (vf.stride == 0U) || r0x_modified;
            if (!vf.is_mini_fetch) {
              last_vfetch_computed_index = computed_index;
            }
          } else {
            computed_index = last_vfetch_computed_index || (vf.stride == 0U);
          }
          if (!vf.pred_select) {
            RecordGprWrite(vf.dst_reg, vf.dst_reg_am, vf.dst_write_mask);
          } else if (vf.dst_reg < max_gpr_count) {
            meta.max_gpr_used = std::max(meta.max_gpr_used, vf.dst_reg + 1U);
            if (vf.dst_reg_am || (vf.dst_reg == 0U && (vf.dst_write_mask & 0x1U) != 0U)) {
              r0x_overwritten = true;
            }
          }
          if (vf.dst_write_mask != 0U) {
            const auto key = std::make_tuple(vf.fetch_slot, vf.stride, vf.offset,
                                             static_cast<std::uint8_t>(vf.format), vf.is_signed,
                                             vf.is_normalized, vf.signed_rf_mode);
            if (seen_vfetch.insert(key).second) {
              meta.vertex_bindings.push_back(VertexBinding{
                  .fetch_slot = vf.fetch_slot,
                  .stride = vf.stride,
                  .offset = vf.offset,
                  .format = vf.format,
                  .is_signed = vf.is_signed,
                  .is_normalized = vf.is_normalized,
                  .signed_rf_mode = vf.signed_rf_mode,
                  .uses_computed_index = computed_index,
              });
            } else if (computed_index) {
              for (auto& existing : meta.vertex_bindings) {
                if (existing.fetch_slot == vf.fetch_slot && existing.stride == vf.stride &&
                    existing.offset == vf.offset && existing.format == vf.format &&
                    existing.is_signed == vf.is_signed &&
                    existing.is_normalized == vf.is_normalized &&
                    existing.signed_rf_mode == vf.signed_rf_mode) {
                  existing.uses_computed_index = true;
                  break;
                }
              }
            }
          }
          break;
        }

        case ShaderStmtKind::kTFetch: {
          const auto& tf = stmt.tfetch;
          if (tf.pred_select) {
            meta.uses_predication = true;
          }
          std::uint8_t src_mask = 0U;
          const bool is_gradient_setter = tf.opcode == FetchOpcode::kSetTextureGradientsH ||
                                          tf.opcode == FetchOpcode::kSetTextureGradientsV;
          const std::uint32_t dims =
              is_gradient_setter ? 3U
                                 : ((tf.dimension == TextureDimension::k1D)
                                        ? 1U
                                        : ((tf.dimension == TextureDimension::k2D) ? 2U : 3U));
          for (std::uint32_t d = 0U; d < dims; ++d) {
            const auto ch = static_cast<std::uint32_t>(tf.src_swizzle[d]);
            if (ch < 4U) {
              src_mask = static_cast<std::uint8_t>(src_mask | (1U << ch));
            }
          }
          if (src_mask == 0U) {
            src_mask = 0xFU;
          }
          RecordGprRead(tf.src_reg, tf.src_reg_am, src_mask);
          const bool is_setter = tf.opcode == FetchOpcode::kSetTextureLod ||
                                 tf.opcode == FetchOpcode::kSetTextureGradientsH ||
                                 tf.opcode == FetchOpcode::kSetTextureGradientsV;
          if (!is_setter) {
            if (!tf.pred_select) {
              RecordGprWrite(tf.dst_reg, tf.dst_reg_am, tf.dst_write_mask);
            } else if (tf.dst_reg < max_gpr_count) {
              meta.max_gpr_used = std::max(meta.max_gpr_used, tf.dst_reg + 1U);
            }
          }
          // Only opcodes that reference tex_<slot> in MSL need a texture binding.
          // kGetTextureGradients (dfdx/dfdy) and kGetTextureBorderColorFrac do not sample tex_N
          // and typically encode dimension=0 (k1D) even when tex_N is 2D/3D/Cube.
          const bool uses_texture_resource = tf.opcode == FetchOpcode::kTextureFetch ||
                                             tf.opcode == FetchOpcode::kGetTextureComputedLod ||
                                             tf.opcode == FetchOpcode::kGetTextureWeights;
          if (uses_texture_resource) {
            const bool is_sample = (tf.opcode == FetchOpcode::kTextureFetch);
            const auto it = seen_tfetch.find(tf.fetch_slot);
            if (it == seen_tfetch.end()) {
              seen_tfetch.emplace(tf.fetch_slot,
                                  TextureBindingRecord{
                                      .binding =
                                          TextureBinding{
                                              .fetch_slot = tf.fetch_slot,
                                              .dimension = tf.dimension,
                                              .unnormalized_coords = tf.unnormalized_coords,
                                          },
                                      .from_sample_op = is_sample,
                                  });
            } else {
              // Prefer actual kTextureFetch over query ops, and on conflicting dimensions
              // deterministically promote to the higher dimensionality (Cube > 3D > 2D > 1D).
              auto& rec = it->second;
              if ((is_sample && !rec.from_sample_op) ||
                  (is_sample == rec.from_sample_op &&
                   static_cast<std::uint8_t>(tf.dimension) >
                       static_cast<std::uint8_t>(rec.binding.dimension))) {
                rec.binding.dimension = tf.dimension;
                rec.from_sample_op = is_sample;
              }
              rec.binding.unnormalized_coords =
                  rec.binding.unnormalized_coords || tf.unnormalized_coords;
            }
          }
          break;
        }

        case ShaderStmtKind::kExport: {
          const auto& ex = stmt.export_stmt;
          if (ex.pred_select == AluPredicateSelect::kEqual ||
              ex.pred_select == AluPredicateSelect::kNotEqual) {
            meta.uses_predication = true;
          }
          switch (ex.target) {
            case IrExportTarget::kPosition:
              meta.writes_position = true;
              break;
            case IrExportTarget::kPointSize:
              meta.writes_point_size = true;
              break;
            case IrExportTarget::kInterpolator:
              if (ex.target_index < max_interpolators) {
                meta.interpolator_mask =
                    static_cast<std::uint16_t>(meta.interpolator_mask | (1U << ex.target_index));
              }
              break;
            case IrExportTarget::kColor:
              if (ex.target_index < max_color_targets) {
                meta.color_target_mask =
                    static_cast<std::uint8_t>(meta.color_target_mask | (1U << ex.target_index));
              }
              break;
            case IrExportTarget::kDepth:
              meta.writes_depth = true;
              break;
            case IrExportTarget::kMemExportAddr:
              meta.uses_memexport = true;
              meta.writes_memexport_addr = true;
              if (ex.memexport_stream_index < max_memexport_streams) {
                meta.memexport_stream_mask = static_cast<std::uint8_t>(
                    meta.memexport_stream_mask | (1U << ex.memexport_stream_index));
                if (ex.memexport_const_index >= 0 &&
                    meta.memexport_stream_const_indices[ex.memexport_stream_index] < 0) {
                  meta.memexport_stream_const_indices[ex.memexport_stream_index] =
                      ex.memexport_const_index;
                }
              }
              break;
            case IrExportTarget::kMemExportData:
              meta.uses_memexport = true;
              if (ex.target_index < max_memexport_data_regs) {
                const auto reg_bit = static_cast<std::uint8_t>(1U << ex.target_index);
                meta.memexport_data_mask =
                    static_cast<std::uint8_t>(meta.memexport_data_mask | reg_bit);
                if (ex.memexport_stream_index < max_memexport_streams) {
                  meta.memexport_stream_mask = static_cast<std::uint8_t>(
                      meta.memexport_stream_mask | (1U << ex.memexport_stream_index));
                  meta.memexport_stream_data_masks[ex.memexport_stream_index] =
                      static_cast<std::uint8_t>(
                          meta.memexport_stream_data_masks[ex.memexport_stream_index] | reg_bit);
                }
              }
              break;
            case IrExportTarget::kMemExportCommit:
              meta.uses_memexport = true;
              ++meta.memexport_alloc_count;
              if (ex.memexport_stream_index < max_memexport_streams) {
                meta.memexport_stream_mask = static_cast<std::uint8_t>(
                    meta.memexport_stream_mask | (1U << ex.memexport_stream_index));
              }
              break;
            case IrExportTarget::kNone:
              break;
          }
          break;
        }

        case ShaderStmtKind::kKill:
          meta.uses_kill = true;
          if (stmt.kill.pred_select == AluPredicateSelect::kEqual ||
              stmt.kill.pred_select == AluPredicateSelect::kNotEqual) {
            meta.uses_predication = true;
          }
          break;

        case ShaderStmtKind::kIf: {
          const auto& i = stmt.if_stmt;
          if (i.is_predicated) {
            meta.uses_predication = true;
          } else {
            meta.MarkBoolConstant(i.bool_addr);
          }
          const auto saved_written = written_gpr_masks;
          VisitBlock(i.then_stmts);
          const auto then_written = written_gpr_masks;
          written_gpr_masks = saved_written;
          VisitBlock(i.else_stmts);
          for (std::uint32_t r = 0U; r < max_gpr_count; ++r) {
            written_gpr_masks[r] =
                static_cast<std::uint8_t>(static_cast<std::uint32_t>(saved_written[r]) |
                                          (static_cast<std::uint32_t>(then_written[r]) &
                                           static_cast<std::uint32_t>(written_gpr_masks[r])));
          }
          break;
        }

        case ShaderStmtKind::kLoop: {
          meta.uses_loops = true;
          meta.MarkLoopConstant(stmt.loop_stmt.loop_const_index);
          if (stmt.loop_stmt.has_predicated_break) {
            meta.uses_predication = true;
          }
          const auto saved_written = written_gpr_masks;
          VisitBlock(stmt.loop_stmt.body);
          written_gpr_masks = saved_written;
          break;
        }

        case ShaderStmtKind::kCall: {
          meta.uses_subroutines = true;
          if (!stmt.call_stmt.is_unconditional) {
            if (stmt.call_stmt.is_predicated) {
              meta.uses_predication = true;
            } else {
              meta.MarkBoolConstant(stmt.call_stmt.bool_addr);
            }
          }
          break;
        }

        case ShaderStmtKind::kReturn:
        case ShaderStmtKind::kBreak:
        case ShaderStmtKind::kContinue:
        case ShaderStmtKind::kEndShader:
          break;

        case ShaderStmtKind::kCfStateMachine: {
          const auto saved_written = written_gpr_masks;
          for (const auto& cf_case : stmt.cf_state_machine.cases) {
            if (cf_case.has_jump && !cf_case.jump.is_unconditional) {
              if (cf_case.jump.is_predicated) {
                meta.uses_predication = true;
              } else {
                meta.MarkBoolConstant(cf_case.jump.bool_addr);
              }
            }
            if (cf_case.is_loop_start) {
              meta.uses_loops = true;
              meta.MarkLoopConstant(cf_case.loop_const_index);
            }
            if (cf_case.is_loop_end && cf_case.loop_has_predicated_break) {
              meta.uses_predication = true;
            }
            // Conservatively assume arbitrary jump order may reach any case before overwrites.
            written_gpr_masks = saved_written;
            VisitBlock(cf_case.body);
          }
          written_gpr_masks = saved_written;
          break;
        }
      }
    }
  }
};

}  // namespace

ShaderMetadata AnalyzeShaderMetadata(const ShaderModule& module) {
  MetadataCollector collector{};
  collector.meta.shader_type = module.shader_type;
  collector.meta.ucode_hash = module.ucode_hash;

  // Vertex shader receives vertex index in r0.x at entry; mark r0 as pre-initialized.
  if (module.shader_type == ShaderType::kVertex) {
    collector.written_gpr_masks[0] = 0xFU;
    collector.meta.max_gpr_used = 1U;
  }

  collector.VisitBlock(module.main_block);
  for (const auto& sub : module.subroutines) {
    collector.meta.uses_subroutines = true;
    // Reset written_gpr_masks per subroutine so interpolator reads inside subroutines are never
    // masked by later writes in main_block or another subroutine.
    collector.written_gpr_masks.fill(0U);
    if (module.shader_type == ShaderType::kVertex) {
      collector.written_gpr_masks[0] = 0xFU;
    }
    collector.VisitBlock(sub.body);
  }

  std::ranges::sort(collector.meta.vertex_bindings,
                    [](const VertexBinding& a, const VertexBinding& b) {
                      return std::tie(a.fetch_slot, a.offset) < std::tie(b.fetch_slot, b.offset);
                    });

  collector.meta.texture_bindings.reserve(collector.seen_tfetch.size());
  for (const auto& [slot, rec] : collector.seen_tfetch) {
    (void)slot;
    collector.meta.texture_bindings.push_back(rec.binding);
  }
  std::ranges::sort(
      collector.meta.texture_bindings,
      [](const TextureBinding& a, const TextureBinding& b) { return a.fetch_slot < b.fetch_slot; });

  return collector.meta;
}

AnalyzeResult AnalyzeAndLiftShader(const DecodedShader& decoded, AnalyzeOptions options) {
  AnalyzeResult result{};
  if (decoded.cf_instructions.empty()) {
    result.error = "Cannot analyze shader with no control flow instructions.";
    return result;
  }

  result.module.shader_type = decoded.shader_type;
  result.module.ucode_hash = decoded.ucode_hash;
  result.warnings = decoded.warnings;

  LiftContext ctx{
      .decoded = decoded,
      .module = result.module,
      .warnings = result.warnings,
      .active_alloc = AllocType::kNone,
      .in_memexport_alloc = false,
      .active_memexport_stream = 0U,
      .active_memexport_alloc_size = 0U,
      .used_memexport_streams = 0U,
      .active_memexport_has_writes = false,
      .memexport_stream_consts = {-1, -1, -1, -1},
      .vfetch_state = VFetchStickyState{},
      .pending_subroutines = {},
      .seen_subroutines = {},
  };

  // Lift main shader entry starting at CF[0].
  LiftCfRange(ctx, 0U, static_cast<std::uint32_t>(decoded.cf_instructions.size()),
              result.module.main_block, false);
  if (ctx.active_memexport_has_writes) {
    EmitMemExportCommit(ctx, result.module.main_block,
                        static_cast<std::uint32_t>(decoded.cf_instructions.size()));
  }

  // Lift any discovered subroutines (preserving discovery order).
  for (std::size_t idx = 0U; idx < ctx.pending_subroutines.size(); ++idx) {
    const std::uint32_t entry_cf = ctx.pending_subroutines[idx];
    IrSubroutine sub{};
    sub.entry_cf_index = entry_cf;
    sub.name = std::format("xenos_sub_{}", entry_cf);
    ctx.vfetch_state = VFetchStickyState{};
    ctx.active_memexport_has_writes = false;
    LiftCfRange(ctx, entry_cf, static_cast<std::uint32_t>(decoded.cf_instructions.size()), sub.body,
                true);
    if (ctx.active_memexport_has_writes) {
      EmitMemExportCommit(ctx, sub.body,
                          static_cast<std::uint32_t>(decoded.cf_instructions.size()));
    }
    result.module.subroutines.push_back(std::move(sub));
  }

  if (options.run_optimizations) {
    (void)OptimizeShaderModule(result.module);
  }

  result.module.metadata = AnalyzeShaderMetadata(result.module);
  result.ok = true;
  return result;
}

}  // namespace xello::gpu::ucode
