// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/ucode/ucode_ir.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace xello::gpu::ucode {

namespace {

// Evaluates Xenos safe multiply preserving 0 * Inf == 0.
float XenosMulScalar(float a, float b) noexcept {
  if (a == 0.0F || b == 0.0F) {
    return 0.0F;
  }
  return a * b;
}

float Clamp01(float v) noexcept {
  if (v < 0.0F) {
    return 0.0F;
  }
  if (v > 1.0F) {
    return 1.0F;
  }
  return v;
}

// Applies swizzle, abs, and negate directly into an immediate float4 operand.
bool FoldImmediateModifiers(IrOperand& op) noexcept {
  if (op.kind != IrOperandKind::kImmediate) {
    return false;
  }
  const bool had_modifiers = !op.swizzle.IsIdentity() || op.abs || op.negate;
  if (!had_modifiers) {
    return false;
  }
  std::array<float, 4U> next{};
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    float val = 0.0F;
    switch (op.swizzle.channels[i]) {
      case SwizzleChannel::kX:
        val = op.imm[0];
        break;
      case SwizzleChannel::kY:
        val = op.imm[1];
        break;
      case SwizzleChannel::kZ:
        val = op.imm[2];
        break;
      case SwizzleChannel::kW:
        val = op.imm[3];
        break;
      case SwizzleChannel::kZero:
        val = 0.0F;
        break;
      case SwizzleChannel::kOne:
        val = 1.0F;
        break;
      default:
        val = 0.0F;
        break;
    }
    if (op.abs) {
      val = std::fabs(val);
    }
    if (op.negate) {
      val = -val;
    }
    next[i] = val;
  }
  op.imm = next;
  op.swizzle = IrSwizzle::Identity();
  op.abs = false;
  op.negate = false;
  return true;
}

bool IsAllZero(const IrOperand& op) noexcept {
  return op.kind == IrOperandKind::kImmediate && op.imm[0] == 0.0F && op.imm[1] == 0.0F &&
         op.imm[2] == 0.0F && op.imm[3] == 0.0F;
}

struct KnownGprConstants {
  std::array<std::uint8_t, max_gpr_count> valid_mask{};
  std::array<std::array<float, 4U>, max_gpr_count> values{};

  void InvalidateAll() noexcept { valid_mask.fill(0U); }

  void Invalidate(std::uint8_t gpr, std::uint8_t mask) noexcept {
    if (gpr < max_gpr_count) {
      valid_mask[gpr] = static_cast<std::uint8_t>(static_cast<std::uint32_t>(valid_mask[gpr]) &
                                                  ~static_cast<std::uint32_t>(mask));
    }
  }

  void SetLane(std::uint8_t gpr, std::uint32_t lane, float val) noexcept {
    if (gpr < max_gpr_count && lane < 4U) {
      valid_mask[gpr] = static_cast<std::uint8_t>(valid_mask[gpr] | (1U << lane));
      values[gpr][lane] = val;
    }
  }

  bool TrySubstitute(IrOperand& op, std::uint8_t active_mask) const noexcept {
    if (op.kind != IrOperandKind::kGpr || op.is_relative || op.index >= max_gpr_count) {
      return false;
    }
    const std::uint8_t gpr_valid = valid_mask[op.index];
    if (gpr_valid == 0U) {
      return false;
    }
    std::array<float, 4U> imm{};
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      if ((active_mask & (1U << i)) == 0U) {
        imm[i] = 0.0F;
        continue;
      }
      const auto ch = op.swizzle.channels[i];
      if (ch == SwizzleChannel::kZero) {
        imm[i] = 0.0F;
      } else if (ch == SwizzleChannel::kOne) {
        imm[i] = 1.0F;
      } else {
        const auto lane = static_cast<std::uint32_t>(ch);
        if (lane >= 4U || (gpr_valid & (1U << lane)) == 0U) {
          return false;
        }
        imm[i] = values[op.index][lane];
      }
      if (op.abs) {
        imm[i] = std::fabs(imm[i]);
      }
      if (op.negate) {
        imm[i] = -imm[i];
      }
    }
    op.kind = IrOperandKind::kImmediate;
    op.index = 0U;
    op.swizzle = IrSwizzle::Identity();
    op.abs = false;
    op.negate = false;
    op.imm = imm;
    return true;
  }
};

bool TryEvalConstantVectorAlu(const IrAluStmt& alu, std::array<float, 4U>& out) noexcept {
  for (std::uint32_t i = 0U; i < alu.vector_operand_count; ++i) {
    if (alu.vector_operands[i].kind != IrOperandKind::kImmediate) {
      return false;
    }
  }
  const auto& a = alu.vector_operands[0].imm;
  const auto& b = alu.vector_operands[1].imm;
  const auto& c = alu.vector_operands[2].imm;

  switch (alu.vector_opc) {
    case AluVectorOpcode::kAdd:
      for (std::uint32_t i = 0U; i < 4U; ++i) {
        out[i] = a[i] + b[i];
      }
      break;
    case AluVectorOpcode::kMul:
      for (std::uint32_t i = 0U; i < 4U; ++i) {
        out[i] = XenosMulScalar(a[i], b[i]);
      }
      break;
    case AluVectorOpcode::kMax:
      for (std::uint32_t i = 0U; i < 4U; ++i) {
        out[i] = (a[i] >= b[i]) ? a[i] : b[i];
      }
      break;
    case AluVectorOpcode::kMin:
      for (std::uint32_t i = 0U; i < 4U; ++i) {
        out[i] = (a[i] < b[i]) ? a[i] : b[i];
      }
      break;
    case AluVectorOpcode::kMulAdd:
      for (std::uint32_t i = 0U; i < 4U; ++i) {
        out[i] = XenosMulScalar(a[i], b[i]) + c[i];
      }
      break;
    case AluVectorOpcode::kFloor:
      for (std::uint32_t i = 0U; i < 4U; ++i) {
        out[i] = std::floor(a[i]);
      }
      break;
    case AluVectorOpcode::kTrunc:
      for (std::uint32_t i = 0U; i < 4U; ++i) {
        out[i] = std::trunc(a[i]);
      }
      break;
    case AluVectorOpcode::kFrac:
      for (std::uint32_t i = 0U; i < 4U; ++i) {
        out[i] = a[i] - std::floor(a[i]);
      }
      break;
    case AluVectorOpcode::kDot4: {
      const float dp = XenosMulScalar(a[0], b[0]) + XenosMulScalar(a[1], b[1]) +
                       XenosMulScalar(a[2], b[2]) + XenosMulScalar(a[3], b[3]);
      out = {dp, dp, dp, dp};
      break;
    }
    case AluVectorOpcode::kDot3: {
      const float dp =
          XenosMulScalar(a[0], b[0]) + XenosMulScalar(a[1], b[1]) + XenosMulScalar(a[2], b[2]);
      out = {dp, dp, dp, dp};
      break;
    }
    default:
      return false;
  }

  if (alu.vector_clamp) {
    for (float& lane : out) {
      lane = Clamp01(lane);
    }
  }
  return true;
}

std::uint8_t VectorSourceActiveMask(AluVectorOpcode opc, std::uint8_t write_mask,
                                    std::uint32_t operand_index) noexcept {
  switch (opc) {
    case AluVectorOpcode::kDot4:
    case AluVectorOpcode::kMax4:
    case AluVectorOpcode::kCube:
    case AluVectorOpcode::kKillEq:
    case AluVectorOpcode::kKillGt:
    case AluVectorOpcode::kKillGe:
    case AluVectorOpcode::kKillNe:
    case AluVectorOpcode::kPredSetEqPush:
    case AluVectorOpcode::kPredSetNePush:
    case AluVectorOpcode::kPredSetGtPush:
    case AluVectorOpcode::kPredSetGePush:
    case AluVectorOpcode::kMovA:
      return 0xFU;
    case AluVectorOpcode::kDot3:
      return 0x7U;
    case AluVectorOpcode::kDot2Add:
      return (operand_index == 2U) ? 0x1U : 0x3U;
    case AluVectorOpcode::kDst:
      return (operand_index == 0U) ? 0x6U : 0xAU;
    default:
      return (write_mask != 0U) ? write_mask : 0xFU;
  }
}

std::uint32_t FoldBlockConstants(ShaderBlock& block, KnownGprConstants& known) {
  std::uint32_t folded = 0U;
  for (auto& stmt : block.stmts) {
    switch (stmt.kind) {
      case ShaderStmtKind::kAlu: {
        auto& alu = stmt.alu;
        const bool predicated = alu.pred_select == AluPredicateSelect::kEqual ||
                                alu.pred_select == AluPredicateSelect::kNotEqual;

        // Track what is written by vector & scalar halves BEFORE updating known state
        // (preserving simultaneous dual-issue read-before-write semantics).
        std::array<float, 4U> folded_vec{};
        bool vec_is_const = false;

        if (alu.has_vector) {
          for (std::uint32_t i = 0U; i < alu.vector_operand_count; ++i) {
            if (FoldImmediateModifiers(alu.vector_operands[i])) {
              ++folded;
            }
            // Evaluate all 4 output lanes (0xFU) rather than vector_write_mask so pre-mask
            // `pv.xyzw` results never receive synthetic zeros on unmasked lanes.
            const std::uint8_t active_mask = VectorSourceActiveMask(alu.vector_opc, 0xFU, i);
            if (!predicated && known.TrySubstitute(alu.vector_operands[i], active_mask)) {
              ++folded;
            }
          }

          // Algebraic identities (sound under Xenos 0*Inf == 0).
          if (alu.vector_opc == AluVectorOpcode::kMulAdd && IsAllZero(alu.vector_operands[2])) {
            alu.vector_opc = AluVectorOpcode::kMul;
            alu.vector_operand_count = 2U;
            ++folded;
          } else if (alu.vector_opc == AluVectorOpcode::kMul &&
                     (IsAllZero(alu.vector_operands[0]) || IsAllZero(alu.vector_operands[1]))) {
            alu.vector_opc = AluVectorOpcode::kMax;
            alu.vector_operands[0] = IrOperand::MakeScalarImmediate(0.0F);
            alu.vector_operands[1] = IrOperand::MakeScalarImmediate(0.0F);
            alu.vector_operand_count = 2U;
            ++folded;
          }

          if (!predicated && !IsAluVectorKill(alu.vector_opc) &&
              !IsAluVectorPredPush(alu.vector_opc) && alu.vector_opc != AluVectorOpcode::kMovA &&
              TryEvalConstantVectorAlu(alu, folded_vec)) {
            alu.vector_opc = AluVectorOpcode::kMax;
            alu.vector_operand_count = 2U;
            alu.vector_operands[0] = IrOperand::MakeImmediate(folded_vec[0], folded_vec[1],
                                                              folded_vec[2], folded_vec[3]);
            alu.vector_operands[1] = alu.vector_operands[0];
            alu.vector_clamp = false;
            vec_is_const = true;
            ++folded;
          }
        }

        if (alu.has_scalar) {
          for (std::uint32_t i = 0U; i < alu.scalar_operand_count; ++i) {
            if (FoldImmediateModifiers(alu.scalar_operands[i])) {
              ++folded;
            }
            if (!predicated && known.TrySubstitute(alu.scalar_operands[i], 0x1U)) {
              ++folded;
            }
          }
        }

        // Update known GPR table AFTER reading inputs for both vector & scalar ops.
        if (alu.has_vector && alu.vector_writes_gpr && alu.vector_write_mask != 0U) {
          if (alu.vector_dst_rel || predicated) {
            known.InvalidateAll();
          } else if (vec_is_const) {
            for (std::uint32_t lane = 0U; lane < 4U; ++lane) {
              if ((alu.vector_write_mask & (1U << lane)) != 0U) {
                known.SetLane(alu.vector_dst_gpr, lane, folded_vec[lane]);
              }
            }
          } else {
            known.Invalidate(alu.vector_dst_gpr, alu.vector_write_mask);
          }
        }
        if (alu.has_scalar && alu.scalar_writes_gpr && alu.scalar_write_mask != 0U) {
          if (alu.scalar_dst_rel || predicated) {
            known.InvalidateAll();
          } else {
            known.Invalidate(alu.scalar_dst_gpr, alu.scalar_write_mask);
          }
        }
        break;
      }

      case ShaderStmtKind::kVFetch: {
        const auto& vf = stmt.vfetch;
        if (vf.dst_reg_am || vf.pred_select) {
          known.InvalidateAll();
        } else {
          for (std::uint32_t lane = 0U; lane < 4U; ++lane) {
            if ((vf.dst_write_mask & (1U << lane)) == 0U) {
              continue;
            }
            const auto ch = vf.dst_swizzle.channels[lane];
            if (ch == SwizzleChannel::kZero) {
              known.SetLane(vf.dst_reg, lane, 0.0F);
            } else if (ch == SwizzleChannel::kOne) {
              known.SetLane(vf.dst_reg, lane, 1.0F);
            } else {
              known.Invalidate(vf.dst_reg, static_cast<std::uint8_t>(1U << lane));
            }
          }
        }
        break;
      }

      case ShaderStmtKind::kTFetch: {
        const auto& tf = stmt.tfetch;
        if (tf.dst_reg_am || tf.pred_select) {
          known.InvalidateAll();
        } else {
          for (std::uint32_t lane = 0U; lane < 4U; ++lane) {
            if ((tf.dst_write_mask & (1U << lane)) == 0U) {
              continue;
            }
            const auto ch = tf.dst_swizzle.channels[lane];
            if (ch == SwizzleChannel::kZero) {
              known.SetLane(tf.dst_reg, lane, 0.0F);
            } else if (ch == SwizzleChannel::kOne) {
              known.SetLane(tf.dst_reg, lane, 1.0F);
            } else {
              known.Invalidate(tf.dst_reg, static_cast<std::uint8_t>(1U << lane));
            }
          }
        }
        break;
      }

      case ShaderStmtKind::kIf: {
        KnownGprConstants then_known = known;
        KnownGprConstants else_known = known;
        folded += FoldBlockConstants(stmt.if_stmt.then_stmts, then_known);
        folded += FoldBlockConstants(stmt.if_stmt.else_stmts, else_known);
        // Conservative join after branch reconvergence.
        known.InvalidateAll();
        break;
      }

      case ShaderStmtKind::kLoop: {
        known.InvalidateAll();
        KnownGprConstants loop_known{};
        folded += FoldBlockConstants(stmt.loop_stmt.body, loop_known);
        known.InvalidateAll();
        break;
      }

      case ShaderStmtKind::kCall:
      case ShaderStmtKind::kBreak:
      case ShaderStmtKind::kContinue:
      case ShaderStmtKind::kEndShader:
        known.InvalidateAll();
        break;

      case ShaderStmtKind::kCfStateMachine:
        known.InvalidateAll();
        for (auto& cf_case : stmt.cf_state_machine.cases) {
          KnownGprConstants case_known{};
          folded += FoldBlockConstants(cf_case.body, case_known);
        }
        known.InvalidateAll();
        break;

      case ShaderStmtKind::kExport:
      case ShaderStmtKind::kKill:
      case ShaderStmtKind::kReturn:
        break;
    }
  }
  return folded;
}

struct LivenessState {
  std::array<std::uint8_t, max_gpr_count> live_gpr{};
  bool live_ps = false;
  bool live_pv = false;
  bool live_vfetch_latch = false;
  std::unordered_set<std::uint32_t> live_ssa_ids;

  void MarkAllGprsLive() noexcept {
    live_gpr.fill(0xFU);
    live_ps = true;
    live_pv = true;
    live_vfetch_latch = true;
  }

  void MarkOperandRead(const IrOperand& op, std::uint8_t active_mask) noexcept {
    if (op.kind == IrOperandKind::kPrevScalar) {
      live_ps = true;
      return;
    }
    if (op.kind == IrOperandKind::kPrevVector) {
      live_pv = true;
      return;
    }
    if (op.kind != IrOperandKind::kGpr) {
      return;
    }
    if (op.is_relative) {
      live_gpr.fill(0xFU);
      return;
    }
    if (op.index >= max_gpr_count) {
      return;
    }
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      if ((active_mask & (1U << i)) == 0U) {
        continue;
      }
      const auto lane = static_cast<std::uint32_t>(op.swizzle.channels[i]);
      if (lane < 4U) {
        live_gpr[op.index] = static_cast<std::uint8_t>(live_gpr[op.index] | (1U << lane));
      }
    }
  }

  void MergeFrom(const LivenessState& other) {
    for (std::uint32_t i = 0U; i < max_gpr_count; ++i) {
      live_gpr[i] = static_cast<std::uint8_t>(live_gpr[i] | other.live_gpr[i]);
    }
    live_ps = live_ps || other.live_ps;
    live_pv = live_pv || other.live_pv;
    live_vfetch_latch = live_vfetch_latch || other.live_vfetch_latch;
    for (const std::uint32_t id : other.live_ssa_ids) {
      live_ssa_ids.insert(id);
    }
  }
};

void EliminateDeadChannelsInBlock(ShaderBlock& block, LivenessState& live,
                                  std::uint32_t& dead_channels_removed,
                                  std::uint32_t& nops_removed) {
  std::vector<bool> keep(block.stmts.size(), true);

  for (std::size_t idx = block.stmts.size(); idx > 0U; --idx) {
    auto& stmt = block.stmts[idx - 1U];
    switch (stmt.kind) {
      case ShaderStmtKind::kExport: {
        const std::uint32_t ssa = stmt.export_stmt.source_ssa_id;
        if (ssa != 0U && ssa != export_const_zero_ssa_id && ssa != export_const_one_ssa_id) {
          live.live_ssa_ids.insert(ssa);
        }
        break;
      }

      case ShaderStmtKind::kKill: {
        live.live_ssa_ids.insert(stmt.kill.source_ssa_id);
        break;
      }

      case ShaderStmtKind::kAlu: {
        auto& alu = stmt.alu;
        const bool predicated = alu.pred_select == AluPredicateSelect::kEqual ||
                                alu.pred_select == AluPredicateSelect::kNotEqual;

        // VLIW dual-issue bundle semantics: both vector and scalar halves read from pre-bundle
        // state and commit writes simultaneously to post-bundle state. Evaluate both halves
        // against the post-bundle liveness snapshot first, then apply kills before gens.
        std::array<std::uint8_t, max_gpr_count> bundle_kill_gpr{};
        bool kill_ps = false;
        bool kill_pv = false;
        LivenessState bundle_gen{};
        const bool erase_scalar_ssa = alu.has_scalar;
        const bool erase_vector_ssa = alu.has_vector;

        // 1. Evaluate scalar half against post-bundle `live`.
        if (alu.has_scalar) {
          const bool ssa_live = live.live_ssa_ids.contains(alu.scalar_ssa_id);
          const bool has_side_effect = IsAluScalarKill(alu.scalar_opc) ||
                                       IsAluScalarPredOp(alu.scalar_opc) ||
                                       alu.scalar_opc == AluScalarOpcode::kMovAs ||
                                       alu.scalar_opc == AluScalarOpcode::kMovAFloor;

          if (alu.scalar_writes_gpr && !alu.scalar_dst_rel && alu.scalar_dst_gpr < max_gpr_count) {
            const std::uint8_t old_mask = alu.scalar_write_mask;
            const auto needed_mask = static_cast<std::uint8_t>(
                static_cast<std::uint32_t>(old_mask) &
                static_cast<std::uint32_t>(live.live_gpr[alu.scalar_dst_gpr]));
            const auto dropped = static_cast<std::uint8_t>(
                static_cast<std::uint32_t>(old_mask) & ~static_cast<std::uint32_t>(needed_mask));
            if (dropped != 0U) {
              dead_channels_removed += xello::base::PopCount(static_cast<std::uint32_t>(dropped));
              alu.scalar_write_mask = needed_mask;
            }
            if (!predicated) {
              bundle_kill_gpr[alu.scalar_dst_gpr] =
                  static_cast<std::uint8_t>(bundle_kill_gpr[alu.scalar_dst_gpr] | needed_mask);
            }
          }

          if (!has_side_effect && !ssa_live && !live.live_ps && alu.scalar_write_mask == 0U) {
            alu.has_scalar = false;
            alu.scalar_writes_gpr = false;
          } else {
            // Scalar op writes ps (killing prior ps unless predicated or retain_prev).
            if (!predicated && alu.scalar_opc != AluScalarOpcode::kRetainPrev) {
              kill_ps = true;
            }
            for (std::uint32_t i = 0U; i < alu.scalar_operand_count; ++i) {
              bundle_gen.MarkOperandRead(alu.scalar_operands[i], 0x1U);
            }
          }
        }

        // 2. Evaluate vector half against the same post-bundle `live`.
        if (alu.has_vector) {
          const bool ssa_live = live.live_ssa_ids.contains(alu.vector_ssa_id);
          const bool has_side_effect = IsAluVectorKill(alu.vector_opc) ||
                                       IsAluVectorPredPush(alu.vector_opc) ||
                                       alu.vector_opc == AluVectorOpcode::kMovA;

          if (alu.vector_writes_gpr && !alu.vector_dst_rel && alu.vector_dst_gpr < max_gpr_count) {
            const std::uint8_t old_mask = alu.vector_write_mask;
            const auto needed_mask = static_cast<std::uint8_t>(
                static_cast<std::uint32_t>(old_mask) &
                static_cast<std::uint32_t>(live.live_gpr[alu.vector_dst_gpr]));
            const auto dropped = static_cast<std::uint8_t>(
                static_cast<std::uint32_t>(old_mask) & ~static_cast<std::uint32_t>(needed_mask));
            if (dropped != 0U) {
              dead_channels_removed += xello::base::PopCount(static_cast<std::uint32_t>(dropped));
              alu.vector_write_mask = needed_mask;
            }
            if (!predicated) {
              bundle_kill_gpr[alu.vector_dst_gpr] =
                  static_cast<std::uint8_t>(bundle_kill_gpr[alu.vector_dst_gpr] | needed_mask);
            }
          }

          if (!has_side_effect && !ssa_live && !live.live_pv && alu.vector_write_mask == 0U) {
            alu.has_vector = false;
            alu.vector_writes_gpr = false;
          } else {
            if (!predicated) {
              kill_pv = true;
            }
            for (std::uint32_t i = 0U; i < alu.vector_operand_count; ++i) {
              const std::uint8_t active_mask =
                  (ssa_live || live.live_pv)
                      ? 0xFU
                      : VectorSourceActiveMask(alu.vector_opc, alu.vector_write_mask, i);
              bundle_gen.MarkOperandRead(alu.vector_operands[i], active_mask);
            }
          }
        }

        // 3. Apply simultaneous bundle kills then gens: live_in = (live_out & ~kills) | gens.
        for (std::uint32_t r = 0U; r < max_gpr_count; ++r) {
          live.live_gpr[r] =
              static_cast<std::uint8_t>((static_cast<std::uint32_t>(live.live_gpr[r]) &
                                         ~static_cast<std::uint32_t>(bundle_kill_gpr[r])) |
                                        static_cast<std::uint32_t>(bundle_gen.live_gpr[r]));
        }
        live.live_ps = (live.live_ps && !kill_ps) || bundle_gen.live_ps;
        live.live_pv = (live.live_pv && !kill_pv) || bundle_gen.live_pv;
        if (erase_scalar_ssa) {
          live.live_ssa_ids.erase(alu.scalar_ssa_id);
        }
        if (erase_vector_ssa) {
          live.live_ssa_ids.erase(alu.vector_ssa_id);
        }

        if (!alu.has_vector && !alu.has_scalar) {
          keep[idx - 1U] = false;
          ++nops_removed;
        }
        break;
      }

      case ShaderStmtKind::kVFetch: {
        auto& vf = stmt.vfetch;
        if (!vf.dst_reg_am && vf.dst_reg < max_gpr_count) {
          const std::uint8_t old_mask = vf.dst_write_mask;
          const auto needed_mask =
              static_cast<std::uint8_t>(static_cast<std::uint32_t>(old_mask) &
                                        static_cast<std::uint32_t>(live.live_gpr[vf.dst_reg]));
          const auto dropped = static_cast<std::uint8_t>(static_cast<std::uint32_t>(old_mask) &
                                                         ~static_cast<std::uint32_t>(needed_mask));
          if (dropped != 0U) {
            dead_channels_removed += xello::base::PopCount(static_cast<std::uint32_t>(dropped));
            vf.dst_write_mask = needed_mask;
            for (std::uint32_t lane = 0U; lane < 4U; ++lane) {
              if ((dropped & (1U << lane)) != 0U) {
                vf.dst_swizzle.channels[lane] = SwizzleChannel::kKeep;
              }
            }
          }
          if (!vf.pred_select) {
            live.live_gpr[vf.dst_reg] =
                static_cast<std::uint8_t>(static_cast<std::uint32_t>(live.live_gpr[vf.dst_reg]) &
                                          ~static_cast<std::uint32_t>(needed_mask));
          }
        }
        const bool keeps_latch = (!vf.is_mini_fetch) && live.live_vfetch_latch;
        if (vf.dst_write_mask == 0U && !keeps_latch) {
          keep[idx - 1U] = false;
          ++nops_removed;
        } else if (vf.uses_latched_vidx) {
          live.live_vfetch_latch = true;
        } else {
          if (!vf.is_mini_fetch && !vf.pred_select) {
            live.live_vfetch_latch = false;
          }
          if (vf.src_reg_am) {
            live.live_gpr.fill(0xFU);
          } else if (vf.src_reg < max_gpr_count) {
            const auto ch = static_cast<std::uint32_t>(vf.src_channel);
            if (ch < 4U) {
              live.live_gpr[vf.src_reg] =
                  static_cast<std::uint8_t>(live.live_gpr[vf.src_reg] | (1U << ch));
            }
          }
        }
        break;
      }

      case ShaderStmtKind::kTFetch: {
        auto& tf = stmt.tfetch;
        const bool is_state_setter = tf.opcode == FetchOpcode::kSetTextureLod ||
                                     tf.opcode == FetchOpcode::kSetTextureGradientsH ||
                                     tf.opcode == FetchOpcode::kSetTextureGradientsV;
        if (!is_state_setter && !tf.dst_reg_am && tf.dst_reg < max_gpr_count) {
          const std::uint8_t old_mask = tf.dst_write_mask;
          const auto needed_mask =
              static_cast<std::uint8_t>(static_cast<std::uint32_t>(old_mask) &
                                        static_cast<std::uint32_t>(live.live_gpr[tf.dst_reg]));
          const auto dropped = static_cast<std::uint8_t>(static_cast<std::uint32_t>(old_mask) &
                                                         ~static_cast<std::uint32_t>(needed_mask));
          if (dropped != 0U) {
            dead_channels_removed += xello::base::PopCount(static_cast<std::uint32_t>(dropped));
            tf.dst_write_mask = needed_mask;
            for (std::uint32_t lane = 0U; lane < 4U; ++lane) {
              if ((dropped & (1U << lane)) != 0U) {
                tf.dst_swizzle.channels[lane] = SwizzleChannel::kKeep;
              }
            }
          }
          if (!tf.pred_select) {
            live.live_gpr[tf.dst_reg] =
                static_cast<std::uint8_t>(static_cast<std::uint32_t>(live.live_gpr[tf.dst_reg]) &
                                          ~static_cast<std::uint32_t>(needed_mask));
          }
        }
        if (!is_state_setter && tf.dst_write_mask == 0U) {
          keep[idx - 1U] = false;
          ++nops_removed;
        } else {
          if (tf.src_reg_am) {
            live.live_gpr.fill(0xFU);
          } else if (tf.src_reg < max_gpr_count) {
            const bool is_gradient_setter = tf.opcode == FetchOpcode::kSetTextureGradientsH ||
                                            tf.opcode == FetchOpcode::kSetTextureGradientsV;
            std::uint32_t dims = is_gradient_setter
                                     ? 3U
                                     : ((tf.dimension == TextureDimension::k1D)
                                            ? 1U
                                            : ((tf.dimension == TextureDimension::k2D) ? 2U : 3U));
            if (tf.opcode == FetchOpcode::kGetTextureGradients) {
              dims = std::max(dims, 2U);
            }
            for (std::uint32_t d = 0U; d < dims; ++d) {
              const auto ch = static_cast<std::uint32_t>(tf.src_swizzle[d]);
              if (ch < 4U) {
                live.live_gpr[tf.src_reg] =
                    static_cast<std::uint8_t>(live.live_gpr[tf.src_reg] | (1U << ch));
              }
            }
            if (tf.use_register_lod) {
              live.live_gpr[tf.src_reg] =
                  static_cast<std::uint8_t>(live.live_gpr[tf.src_reg] | 0x8U);
            }
          }
        }
        break;
      }

      case ShaderStmtKind::kIf: {
        LivenessState then_live = live;
        LivenessState else_live = live;
        EliminateDeadChannelsInBlock(stmt.if_stmt.then_stmts, then_live, dead_channels_removed,
                                     nops_removed);
        EliminateDeadChannelsInBlock(stmt.if_stmt.else_stmts, else_live, dead_channels_removed,
                                     nops_removed);
        live = then_live;
        live.MergeFrom(else_live);
        if (stmt.if_stmt.then_stmts.stmts.empty() && stmt.if_stmt.else_stmts.stmts.empty()) {
          keep[idx - 1U] = false;
          ++nops_removed;
        }
        break;
      }

      case ShaderStmtKind::kLoop: {
        // Conservatively keep all GPRs live across loop back-edges.
        live.MarkAllGprsLive();
        LivenessState body_live = live;
        EliminateDeadChannelsInBlock(stmt.loop_stmt.body, body_live, dead_channels_removed,
                                     nops_removed);
        live.MarkAllGprsLive();
        break;
      }

      case ShaderStmtKind::kCall:
      case ShaderStmtKind::kReturn:
      case ShaderStmtKind::kBreak:
      case ShaderStmtKind::kContinue:
      case ShaderStmtKind::kEndShader: {
        live.MarkAllGprsLive();
        break;
      }

      case ShaderStmtKind::kCfStateMachine: {
        live.MarkAllGprsLive();
        for (auto& cf_case : stmt.cf_state_machine.cases) {
          LivenessState case_live{};
          case_live.MarkAllGprsLive();
          EliminateDeadChannelsInBlock(cf_case.body, case_live, dead_channels_removed,
                                       nops_removed);
        }
        live.MarkAllGprsLive();
        break;
      }
    }
  }

  std::vector<ShaderStmt> compacted;
  compacted.reserve(block.stmts.size());
  for (std::size_t i = 0U; i < block.stmts.size(); ++i) {
    if (keep[i]) {
      compacted.push_back(std::move(block.stmts[i]));
    }
  }
  block.stmts = std::move(compacted);
}

std::string FormatIrOperand(const IrOperand& op) {
  std::string out;
  switch (op.kind) {
    case IrOperandKind::kGpr:
      out = op.is_relative ? std::format("r[{}+{}]", op.index,
                                         op.rel_reg == RelativeRegister::kLoopAL ? "aL" : "a0")
                           : std::format("r{}", op.index);
      break;
    case IrOperandKind::kFloatConst:
      out = op.is_relative ? std::format("c[{}+{}]", op.index,
                                         op.rel_reg == RelativeRegister::kLoopAL ? "aL" : "a0")
                           : std::format("c{}", op.index);
      break;
    case IrOperandKind::kPrevVector:
      out = "pv";
      break;
    case IrOperandKind::kPrevScalar:
      out = "ps";
      break;
    case IrOperandKind::kImmediate:
      return std::format("float4({:.4g}, {:.4g}, {:.4g}, {:.4g})", op.imm[0], op.imm[1], op.imm[2],
                         op.imm[3]);
  }
  if (!op.swizzle.IsIdentity()) {
    out.push_back('.');
    for (const auto ch : op.swizzle.channels) {
      out.push_back(SwizzleChannelChar(ch));
    }
  }
  if (op.abs) {
    out = std::format("|{}|", out);
  }
  if (op.negate) {
    out = "-" + out;
  }
  return out;
}

void DumpBlock(const ShaderBlock& block, std::ostringstream& oss, std::uint32_t indent) {
  const std::string pad(static_cast<std::size_t>(indent) * 2U, ' ');
  for (const auto& stmt : block.stmts) {
    switch (stmt.kind) {
      case ShaderStmtKind::kAlu: {
        const auto& alu = stmt.alu;
        oss << pad << "alu ";
        if (alu.has_vector) {
          oss << std::format("%v{} = {} (", alu.vector_ssa_id, AluVectorOpcodeName(alu.vector_opc));
          for (std::uint32_t i = 0U; i < alu.vector_operand_count; ++i) {
            if (i > 0U) {
              oss << ", ";
            }
            oss << FormatIrOperand(alu.vector_operands[i]);
          }
          oss << ')';
          if (alu.vector_writes_gpr) {
            oss << std::format(" -> r{}[0x{:X}]", alu.vector_dst_gpr, alu.vector_write_mask);
          }
        }
        if (alu.has_vector && alu.has_scalar) {
          oss << " || ";
        }
        if (alu.has_scalar) {
          oss << std::format("%s{} = {} (", alu.scalar_ssa_id, AluScalarOpcodeName(alu.scalar_opc));
          for (std::uint32_t i = 0U; i < alu.scalar_operand_count; ++i) {
            if (i > 0U) {
              oss << ", ";
            }
            oss << FormatIrOperand(alu.scalar_operands[i]);
          }
          oss << ')';
          if (alu.scalar_writes_gpr) {
            oss << std::format(" -> r{}[0x{:X}]", alu.scalar_dst_gpr, alu.scalar_write_mask);
          }
        }
        oss << '\n';
        break;
      }

      case ShaderStmtKind::kVFetch: {
        const auto& vf = stmt.vfetch;
        oss << pad
            << std::format(
                   "vfetch %vf{} = vf{}[r{}.{}, stride={}, off={}, fmt={}] -> r{}[0x{:X}]\n",
                   vf.ssa_id, vf.fetch_slot, vf.src_reg, SwizzleChannelChar(vf.src_channel),
                   vf.stride, vf.offset, VertexFormatName(vf.format), vf.dst_reg,
                   vf.dst_write_mask);
        break;
      }

      case ShaderStmtKind::kTFetch: {
        const auto& tf = stmt.tfetch;
        oss << pad
            << std::format("tfetch %tf{} = {}_{} tf{}[r{}] -> r{}[0x{:X}]\n", tf.ssa_id,
                           FetchOpcodeName(tf.opcode), TextureDimensionName(tf.dimension),
                           tf.fetch_slot, tf.src_reg, tf.dst_reg, tf.dst_write_mask);
        break;
      }

      case ShaderStmtKind::kExport: {
        const auto& ex = stmt.export_stmt;
        const std::string src_label =
            (ex.source_ssa_id == export_const_zero_ssa_id)
                ? std::string("0.0")
                : ((ex.source_ssa_id == export_const_one_ssa_id)
                       ? std::string("1.0")
                       : std::format("%{}{}", ex.is_scalar_source ? "s" : "v", ex.source_ssa_id));
        if (ex.target == IrExportTarget::kMemExportCommit) {
          oss << pad
              << std::format("memexport_commit stream={} alloc_size={}\n",
                             ex.memexport_stream_index, ex.memexport_alloc_size);
        } else if (ex.target == IrExportTarget::kMemExportAddr) {
          oss << pad
              << std::format("export eA[stream={}, c={}] mask=0x{:X} <- {}\n",
                             ex.memexport_stream_index, ex.memexport_const_index, ex.write_mask,
                             src_label);
        } else if (ex.target == IrExportTarget::kMemExportData) {
          oss << pad
              << std::format("export eM{}[stream={}] mask=0x{:X} <- {}\n", ex.target_index,
                             ex.memexport_stream_index, ex.write_mask, src_label);
        } else {
          oss << pad
              << std::format("export target={} idx={} mask=0x{:X} <- {}\n",
                             static_cast<std::uint32_t>(ex.target), ex.target_index, ex.write_mask,
                             src_label);
        }
        break;
      }

      case ShaderStmtKind::kKill: {
        const auto& k = stmt.kill;
        oss << pad
            << std::format("kill {} (%{}{})\n",
                           k.is_scalar ? AluScalarOpcodeName(k.scalar_opc)
                                       : AluVectorOpcodeName(k.vector_opc),
                           k.is_scalar ? "s" : "v", k.source_ssa_id);
        break;
      }

      case ShaderStmtKind::kIf: {
        const auto& i = stmt.if_stmt;
        if (i.is_predicated) {
          oss << pad << std::format("if ({}p0) {{\n", i.expected_condition ? "" : "!");
        } else {
          oss << pad
              << std::format("if ({}b{}) {{\n", i.expected_condition ? "" : "!", i.bool_addr);
        }
        DumpBlock(i.then_stmts, oss, indent + 1U);
        if (!i.else_stmts.stmts.empty()) {
          oss << pad << "} else {\n";
          DumpBlock(i.else_stmts, oss, indent + 1U);
        }
        oss << pad << "}\n";
        break;
      }

      case ShaderStmtKind::kLoop: {
        const auto& l = stmt.loop_stmt;
        oss << pad << std::format("loop (aL{}) {{\n", l.loop_const_index);
        DumpBlock(l.body, oss, indent + 1U);
        oss << pad << "}\n";
        break;
      }

      case ShaderStmtKind::kCall: {
        oss << pad << std::format("call {}()\n", stmt.call_stmt.target_name);
        break;
      }

      case ShaderStmtKind::kReturn: {
        oss << pad << "return\n";
        break;
      }

      case ShaderStmtKind::kBreak: {
        oss << pad << "break\n";
        break;
      }

      case ShaderStmtKind::kContinue: {
        oss << pad << "continue\n";
        break;
      }

      case ShaderStmtKind::kEndShader: {
        oss << pad << "end_shader\n";
        break;
      }

      case ShaderStmtKind::kCfStateMachine: {
        const auto& sm = stmt.cf_state_machine;
        oss << pad
            << std::format("cf_state_machine (entry={}, exit={}) {{\n", sm.entry_cf_index,
                           sm.exit_cf_index);
        for (const auto& cf_case : sm.cases) {
          oss << pad << std::format("  case {}:\n", cf_case.cf_index);
          DumpBlock(cf_case.body, oss, indent + 2U);
          if (cf_case.has_jump) {
            oss << pad
                << std::format("    jmp -> {} (uncond={})\n", cf_case.jump.target_cf_index,
                               cf_case.jump.is_unconditional ? 1 : 0);
          } else if (cf_case.ends_shader) {
            oss << pad << "    end_shader\n";
          } else if (cf_case.returns_subroutine) {
            oss << pad << "    return\n";
          }
        }
        oss << pad << "}\n";
        break;
      }
    }
  }
}

}  // namespace

std::vector<std::uint32_t> ShaderMetadata::FloatConstantIndices() const {
  std::vector<std::uint32_t> out;
  for (std::uint32_t i = 0U; i < max_float_constants; ++i) {
    if (IsFloatConstantUsed(i)) {
      out.push_back(i);
    }
  }
  return out;
}

std::vector<std::uint32_t> ShaderMetadata::BoolConstantIndices() const {
  std::vector<std::uint32_t> out;
  for (std::uint32_t i = 0U; i < max_bool_constants; ++i) {
    if (IsBoolConstantUsed(i)) {
      out.push_back(i);
    }
  }
  return out;
}

std::vector<std::uint32_t> ShaderMetadata::LoopConstantIndices() const {
  std::vector<std::uint32_t> out;
  for (std::uint32_t i = 0U; i < max_loop_constants; ++i) {
    if (IsLoopConstantUsed(i)) {
      out.push_back(i);
    }
  }
  return out;
}

std::uint32_t OptimizeConstantFolding(ShaderModule& module) {
  KnownGprConstants known{};
  std::uint32_t total = FoldBlockConstants(module.main_block, known);
  for (auto& sub : module.subroutines) {
    KnownGprConstants sub_known{};
    total += FoldBlockConstants(sub.body, sub_known);
  }
  module.opt_stats.folded_constants += total;
  return total;
}

std::uint32_t OptimizeDeadChannelElimination(ShaderModule& module) {
  std::uint32_t dead_channels = 0U;
  std::uint32_t removed_nops = 0U;

  LivenessState main_live{};
  EliminateDeadChannelsInBlock(module.main_block, main_live, dead_channels, removed_nops);

  for (auto& sub : module.subroutines) {
    LivenessState sub_live{};
    sub_live.MarkAllGprsLive();
    EliminateDeadChannelsInBlock(sub.body, sub_live, dead_channels, removed_nops);
  }

  module.opt_stats.eliminated_dead_channels += dead_channels;
  module.opt_stats.removed_nops += removed_nops;
  return dead_channels + removed_nops;
}

OptimizationStats OptimizeShaderModule(ShaderModule& module) {
  (void)OptimizeConstantFolding(module);
  (void)OptimizeDeadChannelElimination(module);
  return module.opt_stats;
}

std::string DumpShaderIr(const ShaderModule& module) {
  std::ostringstream oss;
  oss << std::format("; Xello SSA Shader IR | {} | hash=0x{:016X}\n",
                     module.shader_type == ShaderType::kVertex ? "Vertex" : "Pixel",
                     module.ucode_hash);
  for (const auto& sub : module.subroutines) {
    oss << std::format("subroutine {} (cf={}) {{\n", sub.name, sub.entry_cf_index);
    DumpBlock(sub.body, oss, 1U);
    oss << "}\n";
  }
  oss << "entry main {\n";
  DumpBlock(module.main_block, oss, 1U);
  oss << "}\n";
  return oss.str();
}

}  // namespace xello::gpu::ucode
