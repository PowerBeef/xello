// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/gpu/ucode/ucode.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace xello::gpu::ucode {

struct IrSwizzle {
  std::array<SwizzleChannel, 4U> channels = {
      SwizzleChannel::kX,
      SwizzleChannel::kY,
      SwizzleChannel::kZ,
      SwizzleChannel::kW,
  };

  [[nodiscard]] static constexpr IrSwizzle Identity() noexcept { return IrSwizzle{}; }

  [[nodiscard]] constexpr bool IsIdentity() const noexcept {
    return channels[0] == SwizzleChannel::kX && channels[1] == SwizzleChannel::kY &&
           channels[2] == SwizzleChannel::kZ && channels[3] == SwizzleChannel::kW;
  }

  [[nodiscard]] constexpr bool operator==(const IrSwizzle&) const noexcept = default;
};

enum class IrOperandKind : std::uint8_t {
  kGpr = 0U,
  kFloatConst = 1U,
  kPrevVector = 2U,
  kPrevScalar = 3U,
  kImmediate = 4U,
};

struct IrOperand {
  IrOperandKind kind = IrOperandKind::kGpr;
  std::uint32_t index = 0U;
  bool is_relative = false;
  RelativeRegister rel_reg = RelativeRegister::kAddressA0;
  IrSwizzle swizzle = IrSwizzle::Identity();
  bool negate = false;
  bool abs = false;
  std::array<float, 4U> imm = {0.0F, 0.0F, 0.0F, 0.0F};

  [[nodiscard]] static constexpr IrOperand MakeImmediate(float x, float y, float z,
                                                         float w) noexcept {
    IrOperand op{};
    op.kind = IrOperandKind::kImmediate;
    op.imm = {x, y, z, w};
    return op;
  }

  [[nodiscard]] static constexpr IrOperand MakeScalarImmediate(float v) noexcept {
    return MakeImmediate(v, v, v, v);
  }

  [[nodiscard]] constexpr bool operator==(const IrOperand&) const noexcept = default;
};

inline constexpr std::uint32_t max_memexport_streams = 4U;
inline constexpr std::uint32_t max_memexport_data_regs = 5U;

enum class IrExportTarget : std::uint8_t {
  kNone = 0U,
  kPosition = 1U,
  kPointSize = 2U,
  kInterpolator = 3U,
  kColor = 4U,
  kDepth = 5U,
  kMemExportAddr = 6U,
  kMemExportData = 7U,
  kMemExportCommit = 8U,
};

enum class ShaderStmtKind : std::uint8_t {
  kAlu = 0U,
  kVFetch = 1U,
  kTFetch = 2U,
  kExport = 3U,
  kKill = 4U,
  kIf = 5U,
  kLoop = 6U,
  kCall = 7U,
  kReturn = 8U,
  kBreak = 9U,
  kContinue = 10U,
  kEndShader = 11U,
  kCfStateMachine = 12U,
};

struct IrAluStmt {
  std::uint32_t slot_index = 0U;

  // Vector half of the dual-issue ALU instruction.
  bool has_vector = false;
  std::uint32_t vector_ssa_id = 0U;
  AluVectorOpcode vector_opc = AluVectorOpcode::kAdd;
  std::uint8_t vector_operand_count = 0U;
  std::array<IrOperand, 3U> vector_operands{};
  bool vector_writes_gpr = false;
  std::uint8_t vector_dst_gpr = 0U;
  bool vector_dst_rel = false;
  std::uint8_t vector_write_mask = 0U;
  bool vector_clamp = false;

  // Scalar half of the dual-issue ALU instruction.
  bool has_scalar = false;
  std::uint32_t scalar_ssa_id = 0U;
  AluScalarOpcode scalar_opc = AluScalarOpcode::kRetainPrev;
  std::uint8_t scalar_operand_count = 0U;
  std::array<IrOperand, 2U> scalar_operands{};
  bool scalar_writes_gpr = false;
  std::uint8_t scalar_dst_gpr = 0U;
  bool scalar_dst_rel = false;
  std::uint8_t scalar_write_mask = 0U;
  bool scalar_clamp = false;

  // Shared instruction predication and addressing mode.
  AluPredicateSelect pred_select = AluPredicateSelect::kNone;
  bool pred_condition = false;
  RelativeRegister relative_addressing = RelativeRegister::kAddressA0;
};

struct IrVFetchStmt {
  std::uint32_t slot_index = 0U;
  std::uint32_t ssa_id = 0U;
  bool is_mini_fetch = false;

  // Resolved fetch parameters (with vfetch_mini inheriting full-fetch slot/src/stride).
  std::uint32_t fetch_slot = 0U;
  std::uint8_t const_index = 0U;
  std::uint8_t const_index_sel = 0U;
  std::uint8_t src_reg = 0U;
  bool src_reg_am = false;
  SwizzleChannel src_channel = SwizzleChannel::kX;

  std::uint8_t dst_reg = 0U;
  bool dst_reg_am = false;
  IrSwizzle dst_swizzle = IrSwizzle::Identity();
  std::uint8_t dst_write_mask = 0xFU;

  VertexFormat format = VertexFormat::kUndefined;
  bool is_signed = false;
  bool is_normalized = true;
  bool is_index_rounded = false;
  bool signed_rf_mode = false;
  bool uses_latched_vidx = false;
  std::int8_t exp_adjust = 0;
  std::uint8_t stride = 0U;
  std::int32_t offset = 0;

  bool pred_select = false;
  bool pred_condition = false;
};

struct IrTFetchStmt {
  std::uint32_t slot_index = 0U;
  std::uint32_t ssa_id = 0U;
  FetchOpcode opcode = FetchOpcode::kTextureFetch;

  std::uint8_t fetch_slot = 0U;
  TextureDimension dimension = TextureDimension::k2D;

  std::uint8_t src_reg = 0U;
  bool src_reg_am = false;
  std::array<SwizzleChannel, 3U> src_swizzle = {
      SwizzleChannel::kX,
      SwizzleChannel::kY,
      SwizzleChannel::kZ,
  };

  std::uint8_t dst_reg = 0U;
  bool dst_reg_am = false;
  IrSwizzle dst_swizzle = IrSwizzle::Identity();
  std::uint8_t dst_write_mask = 0xFU;

  bool fetch_valid_only = false;
  bool unnormalized_coords = false;
  TextureFilter mag_filter = TextureFilter::kUseFetchConst;
  TextureFilter min_filter = TextureFilter::kUseFetchConst;
  TextureFilter mip_filter = TextureFilter::kUseFetchConst;
  AnisoFilter aniso_filter = AnisoFilter::kUseFetchConst;
  TextureFilter vol_mag_filter = TextureFilter::kUseFetchConst;
  TextureFilter vol_min_filter = TextureFilter::kUseFetchConst;

  bool use_computed_lod = true;
  bool use_register_lod = false;
  bool use_register_gradients = false;
  std::int8_t lod_bias = 0;
  std::int8_t offset_x = 0;
  std::int8_t offset_y = 0;
  std::int8_t offset_z = 0;

  bool pred_select = false;
  bool pred_condition = false;
};

struct IrExportStmt {
  std::uint32_t slot_index = 0U;
  IrExportTarget target = IrExportTarget::kNone;
  std::uint8_t target_index = 0U;  // Interpolator 0..15, color 0..3, mem data 0..4
  std::uint8_t write_mask = 0xFU;
  bool is_scalar_source = false;  // false => reads vector SSA value, true => reads scalar SSA value
  std::uint32_t source_ssa_id = 0U;
  AluPredicateSelect pred_select = AluPredicateSelect::kNone;
  bool pred_condition = false;
  std::uint8_t memexport_stream_index = 0U;  // 0..3 for kMemExportAddr/Data/Commit
  std::uint8_t memexport_alloc_size = 0U;    // Encoded kAlloc alloc_size (0..4 => 1..5 vectors)
  std::int16_t memexport_const_index = -1;   // Float const c[k] referenced by eA, or -1 if none
};

struct IrKillStmt {
  std::uint32_t slot_index = 0U;
  bool is_scalar = false;
  AluVectorOpcode vector_opc = AluVectorOpcode::kKillEq;
  AluScalarOpcode scalar_opc = AluScalarOpcode::kKillEq;
  std::uint32_t source_ssa_id = 0U;
  AluPredicateSelect pred_select = AluPredicateSelect::kNone;
  bool pred_condition = false;
};

struct ShaderStmt;

struct ShaderBlock {
  std::vector<ShaderStmt> stmts;
};

struct IrIfStmt {
  bool is_predicated = false;  // true => tests p0; false => tests bool_const[bool_addr]
  std::uint8_t bool_addr = 0U;
  bool expected_condition = true;
  ShaderBlock then_stmts;
  ShaderBlock else_stmts;
};

struct IrLoopStmt {
  std::uint8_t loop_const_index = 0U;
  bool is_repeat = false;
  bool has_predicated_break = false;
  bool break_condition = true;
  ShaderBlock body;
};

struct IrCallStmt {
  std::uint32_t target_cf_index = 0U;
  std::string target_name;
  bool is_unconditional = true;
  bool is_predicated = false;
  std::uint8_t bool_addr = 0U;
  bool expected_condition = true;
};

struct IrReturnStmt {
  std::uint32_t cf_index = 0U;
};

struct IrCfJumpEdge {
  bool is_unconditional = true;
  bool is_predicated = false;
  std::uint8_t bool_addr = 0U;
  bool expected_condition = true;
  std::uint32_t target_cf_index = 0U;
};

struct IrCfStateCase {
  std::uint32_t cf_index = 0U;
  std::uint32_t next_cf_index = 0U;
  bool ends_shader = false;
  bool returns_subroutine = false;
  bool has_jump = false;
  IrCfJumpEdge jump{};
  bool is_loop_start = false;
  bool is_loop_end = false;
  std::uint8_t loop_const_index = 0U;
  bool loop_is_repeat = false;
  bool loop_has_predicated_break = false;
  bool loop_break_condition = true;
  std::uint32_t loop_pair_cf_index = 0U;
  ShaderBlock body;
};

struct IrCfStateMachineStmt {
  std::uint32_t entry_cf_index = 0U;
  std::uint32_t exit_cf_index = 0U;
  std::vector<IrCfStateCase> cases;
};

struct ShaderStmt {
  ShaderStmtKind kind = ShaderStmtKind::kAlu;
  IrAluStmt alu{};
  IrVFetchStmt vfetch{};
  IrTFetchStmt tfetch{};
  IrExportStmt export_stmt{};
  IrKillStmt kill{};
  IrIfStmt if_stmt{};
  IrLoopStmt loop_stmt{};
  IrCallStmt call_stmt{};
  IrReturnStmt return_stmt{};
  IrCfStateMachineStmt cf_state_machine{};
};

struct IrSubroutine {
  std::uint32_t entry_cf_index = 0U;
  std::string name;
  ShaderBlock body;
};

// Complete static analysis metadata for a lifted shader module.
struct VertexBinding {
  std::uint32_t fetch_slot = 0U;
  std::uint8_t stride = 0U;
  std::int32_t offset = 0;
  VertexFormat format = VertexFormat::kUndefined;
  bool is_signed = false;
  bool is_normalized = true;
  bool signed_rf_mode = false;
  // True when vfetch indexes by a shader-computed value (e.g. SetStreamSourceFreq instancing
  // computing vert/instance indices via ALU, non-r0.x src, or stride == 0).
  bool uses_computed_index = false;

  [[nodiscard]] constexpr bool operator==(const VertexBinding&) const noexcept = default;
};

struct TextureBinding {
  std::uint8_t fetch_slot = 0U;
  TextureDimension dimension = TextureDimension::k2D;
  bool unnormalized_coords = false;

  [[nodiscard]] constexpr bool operator==(const TextureBinding&) const noexcept = default;
};

struct ShaderMetadata {
  ShaderType shader_type = ShaderType::kVertex;
  std::uint64_t ucode_hash = 0U;
  std::uint32_t max_gpr_used = 0U;

  // 256-bit masks covering float constants c0..c255 and bool constants b0..b255.
  std::array<std::uint64_t, 4U> float_constants_used = {0U, 0U, 0U, 0U};
  std::array<std::uint64_t, 4U> bool_constants_used = {0U, 0U, 0U, 0U};
  std::uint32_t loop_constants_used = 0U;  // 32-bit mask for aL0..aL31

  std::vector<VertexBinding> vertex_bindings;
  std::vector<TextureBinding> texture_bindings;

  std::uint16_t interpolator_mask = 0U;  // Bit N => oInterpN (0..15)
  std::uint8_t color_target_mask = 0U;   // Bit N => oColorN (0..3)
  bool writes_position = false;
  bool writes_depth = false;
  bool writes_point_size = false;
  bool uses_kill = false;
  bool uses_memexport = false;
  bool writes_memexport_addr = false;
  std::uint8_t memexport_stream_mask = 0U;  // Bit N (0..3) => memexport stream N active
  std::uint8_t memexport_data_mask = 0U;    // Bit M (0..4) => eM<M> written
  std::uint32_t memexport_alloc_count = 0U;
  std::array<std::uint8_t, max_memexport_streams> memexport_stream_data_masks = {0U, 0U, 0U, 0U};
  std::array<std::int16_t, max_memexport_streams> memexport_stream_const_indices = {-1, -1, -1, -1};
  bool uses_dynamic_indexing = false;
  bool uses_predication = false;
  bool uses_loops = false;
  bool uses_subroutines = false;

  [[nodiscard]] constexpr bool UsesMemExportStream(std::uint32_t stream_idx) const noexcept {
    return stream_idx < max_memexport_streams && (memexport_stream_mask & (1U << stream_idx)) != 0U;
  }

  [[nodiscard]] constexpr bool WritesMemExportDataReg(std::uint32_t reg_idx) const noexcept {
    return reg_idx < max_memexport_data_regs && (memexport_data_mask & (1U << reg_idx)) != 0U;
  }

  void MarkFloatConstant(std::uint32_t index) noexcept {
    if (index < max_float_constants) {
      float_constants_used[index / 64U] |= (1ULL << (index % 64U));
    }
  }

  [[nodiscard]] bool IsFloatConstantUsed(std::uint32_t index) const noexcept {
    if (index >= max_float_constants) {
      return false;
    }
    return (float_constants_used[index / 64U] & (1ULL << (index % 64U))) != 0ULL;
  }

  void MarkBoolConstant(std::uint32_t index) noexcept {
    if (index < max_bool_constants) {
      bool_constants_used[index / 64U] |= (1ULL << (index % 64U));
    }
  }

  [[nodiscard]] bool IsBoolConstantUsed(std::uint32_t index) const noexcept {
    if (index >= max_bool_constants) {
      return false;
    }
    return (bool_constants_used[index / 64U] & (1ULL << (index % 64U))) != 0ULL;
  }

  void MarkLoopConstant(std::uint32_t index) noexcept {
    if (index < max_loop_constants) {
      loop_constants_used |= (1U << index);
    }
  }

  [[nodiscard]] bool IsLoopConstantUsed(std::uint32_t index) const noexcept {
    if (index >= max_loop_constants) {
      return false;
    }
    return (loop_constants_used & (1U << index)) != 0U;
  }

  [[nodiscard]] std::vector<std::uint32_t> FloatConstantIndices() const;
  [[nodiscard]] std::vector<std::uint32_t> BoolConstantIndices() const;
  [[nodiscard]] std::vector<std::uint32_t> LoopConstantIndices() const;
};

struct OptimizationStats {
  std::uint32_t folded_constants = 0U;
  std::uint32_t eliminated_dead_channels = 0U;
  std::uint32_t removed_nops = 0U;
};

struct ShaderModule {
  ShaderType shader_type = ShaderType::kVertex;
  std::uint64_t ucode_hash = 0U;
  std::uint32_t next_ssa_id = 1U;
  ShaderBlock main_block;
  std::vector<IrSubroutine> subroutines;
  ShaderMetadata metadata{};
  OptimizationStats opt_stats{};

  [[nodiscard]] std::uint32_t AllocateSsaId() noexcept { return next_ssa_id++; }
};

// IR optimization passes.
std::uint32_t OptimizeConstantFolding(ShaderModule& module);
std::uint32_t OptimizeDeadChannelElimination(ShaderModule& module);
OptimizationStats OptimizeShaderModule(ShaderModule& module);

// Human-readable IR textual dump for diagnostics and unit tests.
[[nodiscard]] std::string DumpShaderIr(const ShaderModule& module);

}  // namespace xello::gpu::ucode
