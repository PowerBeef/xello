// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "msl4_emit_internal.h"

#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

namespace xello::gpu::ucode::detail {

namespace {

std::string FormatMslSwizzle(const IrSwizzle& swiz) {
  if (swiz.IsIdentity()) {
    return {};
  }
  std::string out = ".";
  for (const auto ch : swiz.channels) {
    switch (ch) {
      case SwizzleChannel::kX:
        out.push_back('x');
        break;
      case SwizzleChannel::kY:
        out.push_back('y');
        break;
      case SwizzleChannel::kZ:
        out.push_back('z');
        break;
      case SwizzleChannel::kW:
        out.push_back('w');
        break;
      default:
        out.push_back('x');
        break;
    }
  }
  return out;
}

std::string FormatConstIndex(std::uint32_t base, bool is_relative, RelativeRegister rel_reg) {
  if (!is_relative) {
    return std::format("float_consts[{}]", base & 0xFFU);
  }
  const char* reg_name = (rel_reg == RelativeRegister::kLoopAL) ? "aL" : "a0";
  return std::format("float_consts[clamp(int({}) + {}, 0, 255)]", base, reg_name);
}

std::string EmitVectorOperand(const IrOperand& op, std::uint32_t max_gprs) {
  std::string expr;
  switch (op.kind) {
    case IrOperandKind::kGpr:
      expr = FormatGprIndex(op.index, op.is_relative, op.rel_reg, max_gprs) +
             FormatMslSwizzle(op.swizzle);
      break;
    case IrOperandKind::kFloatConst:
      expr = FormatConstIndex(op.index, op.is_relative, op.rel_reg) + FormatMslSwizzle(op.swizzle);
      break;
    case IrOperandKind::kPrevVector:
      expr = "pv" + FormatMslSwizzle(op.swizzle);
      break;
    case IrOperandKind::kPrevScalar:
      expr = "float4(ps)";
      break;
    case IrOperandKind::kImmediate:
      return std::format("float4({}, {}, {}, {})", FormatFloat(op.imm[0]), FormatFloat(op.imm[1]),
                         FormatFloat(op.imm[2]), FormatFloat(op.imm[3]));
  }
  if (op.abs) {
    expr = std::format("fabs({})", expr);
  }
  if (op.negate) {
    expr = std::format("(-{})", expr);
  }
  return expr;
}

std::string EmitScalarOperand(const IrOperand& op, std::uint32_t max_gprs) {
  std::string expr;
  switch (op.kind) {
    case IrOperandKind::kGpr:
      expr = std::format("{}.{}", FormatGprIndex(op.index, op.is_relative, op.rel_reg, max_gprs),
                         FormatMslChannel(op.swizzle.channels[0]));
      break;
    case IrOperandKind::kFloatConst:
      expr = std::format("{}.{}", FormatConstIndex(op.index, op.is_relative, op.rel_reg),
                         FormatMslChannel(op.swizzle.channels[0]));
      break;
    case IrOperandKind::kPrevVector:
      expr = std::format("pv.{}", FormatMslChannel(op.swizzle.channels[0]));
      break;
    case IrOperandKind::kPrevScalar:
      expr = "ps";
      break;
    case IrOperandKind::kImmediate:
      return FormatFloat(op.imm[0]);
  }
  if (op.abs) {
    expr = std::format("fabs({})", expr);
  }
  if (op.negate) {
    expr = std::format("(-{})", expr);
  }
  return expr;
}

void EmitVectorAluExpr(const IrAluStmt& alu, const EmitterContext& ctx, std::ostringstream& out,
                       std::uint32_t indent, bool declare_var,
                       std::optional<std::string>& pending_a0,
                       std::optional<std::string>& pending_p0) {
  const std::string pad = Indent(indent);
  const std::string var = std::format("v_{}", alu.vector_ssa_id);
  const std::string a = (alu.vector_operand_count >= 1U)
                            ? EmitVectorOperand(alu.vector_operands[0], ctx.gpr_array_size)
                            : "float4(0.0f)";
  const std::string b = (alu.vector_operand_count >= 2U)
                            ? EmitVectorOperand(alu.vector_operands[1], ctx.gpr_array_size)
                            : "float4(0.0f)";
  const std::string c = (alu.vector_operand_count >= 3U)
                            ? EmitVectorOperand(alu.vector_operands[2], ctx.gpr_array_size)
                            : "float4(0.0f)";

  std::string rhs;
  switch (alu.vector_opc) {
    case AluVectorOpcode::kAdd:
      rhs = std::format("({} + {})", a, b);
      break;
    case AluVectorOpcode::kMul:
      rhs = std::format("xenos_mul({}, {})", a, b);
      break;
    case AluVectorOpcode::kMax:
      rhs = (alu.vector_operands[0] == alu.vector_operands[1])
                ? a
                : std::format("xenos_max({}, {})", a, b);
      break;
    case AluVectorOpcode::kMin:
      rhs = (alu.vector_operands[0] == alu.vector_operands[1])
                ? a
                : std::format("xenos_min({}, {})", a, b);
      break;
    case AluVectorOpcode::kSeq:
      rhs = std::format("select(float4(0.0f), float4(1.0f), {} == {})", a, b);
      break;
    case AluVectorOpcode::kSgt:
      rhs = std::format("select(float4(0.0f), float4(1.0f), {} > {})", a, b);
      break;
    case AluVectorOpcode::kSge:
      rhs = std::format("select(float4(0.0f), float4(1.0f), {} >= {})", a, b);
      break;
    case AluVectorOpcode::kSne:
      rhs = std::format("select(float4(0.0f), float4(1.0f), {} != {})", a, b);
      break;
    case AluVectorOpcode::kFrac:
      rhs = std::format("fract({})", a);
      break;
    case AluVectorOpcode::kTrunc:
      rhs = std::format("trunc({})", a);
      break;
    case AluVectorOpcode::kFloor:
      rhs = std::format("floor({})", a);
      break;
    case AluVectorOpcode::kMulAdd:
      rhs = std::format("(xenos_mul({}, {}) + {})", a, b, c);
      break;
    case AluVectorOpcode::kCndEq:
      rhs = std::format("select({}, {}, {} == 0.0f)", c, b, a);
      break;
    case AluVectorOpcode::kCndGe:
      rhs = std::format("select({}, {}, {} >= 0.0f)", c, b, a);
      break;
    case AluVectorOpcode::kCndGt:
      rhs = std::format("select({}, {}, {} > 0.0f)", c, b, a);
      break;
    case AluVectorOpcode::kDot4: {
      out << pad << std::format("float4 {}_p = xenos_mul({}, {});\n", var, a, b);
      rhs = std::format("float4({0}_p.x + {0}_p.y + {0}_p.z + {0}_p.w)", var);
      break;
    }
    case AluVectorOpcode::kDot3: {
      out << pad << std::format("float4 {}_p = xenos_mul({}, {});\n", var, a, b);
      rhs = std::format("float4({0}_p.x + {0}_p.y + {0}_p.z)", var);
      break;
    }
    case AluVectorOpcode::kDot2Add: {
      out << pad << std::format("float4 {}_p = xenos_mul({}, {});\n", var, a, b);
      rhs = std::format("float4({0}_p.x + {0}_p.y + ({1}).x)", var, c);
      break;
    }
    case AluVectorOpcode::kCube:
      rhs = std::format("xenos_cube({}, {})", a, b);
      break;
    case AluVectorOpcode::kMax4: {
      out << pad << std::format("float4 {}_m = {};\n", var, a);
      rhs = std::format(
          "float4(xenos_max(xenos_max({0}_m.x, {0}_m.y), xenos_max({0}_m.z, {0}_m.w)))", var);
      break;
    }
    case AluVectorOpcode::kPredSetEqPush:
    case AluVectorOpcode::kPredSetNePush:
    case AluVectorOpcode::kPredSetGtPush:
    case AluVectorOpcode::kPredSetGePush: {
      const char* cmp =
          (alu.vector_opc == AluVectorOpcode::kPredSetEqPush)
              ? "=="
              : ((alu.vector_opc == AluVectorOpcode::kPredSetNePush)
                     ? "!="
                     : ((alu.vector_opc == AluVectorOpcode::kPredSetGtPush) ? ">" : ">="));
      out << pad << std::format("float4 {}_a = {};\n", var, a);
      out << pad << std::format("float4 {}_b = {};\n", var, b);
      // Xenos R500 setp_*_push evaluates both p0 and the pushed counter consistently from .w.
      out << pad
          << std::format("bool {0}_p0 = ({0}_a.w == 0.0f) && ({0}_b.w {1} 0.0f);\n", var, cmp);
      pending_p0 = std::format("{}_p0", var);
      rhs = std::format("float4({0}_p0 ? 0.0f : ({0}_a.w + 1.0f))", var);
      break;
    }
    case AluVectorOpcode::kKillEq:
      rhs = std::format("select(float4(0.0f), float4(1.0f), {} == {})", a, b);
      break;
    case AluVectorOpcode::kKillGt:
      rhs = std::format("select(float4(0.0f), float4(1.0f), {} > {})", a, b);
      break;
    case AluVectorOpcode::kKillGe:
      rhs = std::format("select(float4(0.0f), float4(1.0f), {} >= {})", a, b);
      break;
    case AluVectorOpcode::kKillNe:
      rhs = std::format("select(float4(0.0f), float4(1.0f), {} != {})", a, b);
      break;
    case AluVectorOpcode::kDst: {
      out << pad << std::format("float4 {}_a = {};\n", var, a);
      out << pad << std::format("float4 {}_b = {};\n", var, b);
      rhs = std::format("float4(1.0f, xenos_mul({0}_a.y, {0}_b.y), {0}_a.z, {0}_b.w)", var);
      break;
    }
    case AluVectorOpcode::kMovA: {
      out << pad << std::format("float4 {}_a = {};\n", var, a);
      out << pad
          << std::format("int {0}_a0 = clamp(int(floor({0}_a.w + 0.5f)), -256, 255);\n", var);
      pending_a0 = std::format("{}_a0", var);
      rhs = std::format("xenos_max({}_a, {})", var, b);
      break;
    }
    default:
      rhs = "float4(0.0f)";
      break;
  }

  if (alu.vector_clamp) {
    rhs = std::format("saturate({})", rhs);
  }
  out << pad << std::format("{}{} = {};\n", declare_var ? "float4 " : "", var, rhs);
}

void EmitScalarAluExpr(const IrAluStmt& alu, const EmitterContext& ctx, std::ostringstream& out,
                       std::uint32_t indent, bool declare_var,
                       std::optional<std::string>& pending_a0,
                       std::optional<std::string>& pending_p0) {
  const std::string pad = Indent(indent);
  const std::string var = std::format("s_{}", alu.scalar_ssa_id);
  const std::string a = (alu.scalar_operand_count >= 1U)
                            ? EmitScalarOperand(alu.scalar_operands[0], ctx.gpr_array_size)
                            : "0.0f";
  const std::string b = (alu.scalar_operand_count >= 2U)
                            ? EmitScalarOperand(alu.scalar_operands[1], ctx.gpr_array_size)
                            : "0.0f";

  std::string rhs;
  switch (alu.scalar_opc) {
    case AluScalarOpcode::kAdds:
    case AluScalarOpcode::kAddPrev:
    case AluScalarOpcode::kAddConst0:
    case AluScalarOpcode::kAddConst1:
      rhs = std::format("({} + {})", a, b);
      break;
    case AluScalarOpcode::kMuls:
    case AluScalarOpcode::kMulPrev:
    case AluScalarOpcode::kMulConst0:
    case AluScalarOpcode::kMulConst1:
      rhs = std::format("xenos_mul({}, {})", a, b);
      break;
    case AluScalarOpcode::kMulPrev2:
      rhs = std::format(
          "((ps == -FLT_MAX || !isfinite(ps) || ps <= 0.0f) ? -FLT_MAX : xenos_mul({}, ps))", a);
      break;
    case AluScalarOpcode::kMaxs:
      rhs = std::format("xenos_max({}, {})", a, b);
      break;
    case AluScalarOpcode::kMins:
      rhs = std::format("xenos_min({}, {})", a, b);
      break;
    case AluScalarOpcode::kSeqs:
      rhs = std::format("(({} == 0.0f) ? 1.0f : 0.0f)", a);
      break;
    case AluScalarOpcode::kSgts:
      rhs = std::format("(({} > 0.0f) ? 1.0f : 0.0f)", a);
      break;
    case AluScalarOpcode::kSges:
      rhs = std::format("(({} >= 0.0f) ? 1.0f : 0.0f)", a);
      break;
    case AluScalarOpcode::kSnes:
      rhs = std::format("(({} != 0.0f) ? 1.0f : 0.0f)", a);
      break;
    case AluScalarOpcode::kFracs:
      rhs = std::format("fract({})", a);
      break;
    case AluScalarOpcode::kTruncs:
      rhs = std::format("trunc({})", a);
      break;
    case AluScalarOpcode::kFloors:
      rhs = std::format("floor({})", a);
      break;
    case AluScalarOpcode::kExpIeee:
      rhs = std::format("xenos_exp2({})", a);
      break;
    case AluScalarOpcode::kLogClamp:
      rhs = std::format("xenos_log2c({})", a);
      break;
    case AluScalarOpcode::kLogIeee:
      rhs = std::format("xenos_log2({})", a);
      break;
    case AluScalarOpcode::kRecipClamp:
      rhs = std::format("xenos_rcpc({})", a);
      break;
    case AluScalarOpcode::kRecipFf:
      rhs = std::format("xenos_rcpf({})", a);
      break;
    case AluScalarOpcode::kRecipIeee:
      rhs = std::format("xenos_rcp({})", a);
      break;
    case AluScalarOpcode::kRecipSqClamp:
      rhs = std::format("xenos_rsqc({})", a);
      break;
    case AluScalarOpcode::kRecipSqFf:
      rhs = std::format("xenos_rsqf({})", a);
      break;
    case AluScalarOpcode::kRecipSqIeee:
      rhs = std::format("xenos_rsq({})", a);
      break;
    case AluScalarOpcode::kMovAs:
      out << pad << std::format("float {}_a = {};\n", var, a);
      out << pad << std::format("int {0}_a0 = clamp(int(floor({0}_a + 0.5f)), -256, 255);\n", var);
      pending_a0 = std::format("{}_a0", var);
      rhs = std::format("xenos_max({}_a, {})", var, b);
      break;
    case AluScalarOpcode::kMovAFloor:
      out << pad << std::format("float {}_a = {};\n", var, a);
      out << pad << std::format("int {0}_a0 = clamp(int(floor({0}_a)), -256, 255);\n", var);
      pending_a0 = std::format("{}_a0", var);
      rhs = std::format("xenos_max({}_a, {})", var, b);
      break;
    case AluScalarOpcode::kSubs:
    case AluScalarOpcode::kSubPrev:
    case AluScalarOpcode::kSubConst0:
    case AluScalarOpcode::kSubConst1:
      rhs = std::format("({} - {})", a, b);
      break;
    case AluScalarOpcode::kPredSetEq:
    case AluScalarOpcode::kPredSetNe:
    case AluScalarOpcode::kPredSetGt:
    case AluScalarOpcode::kPredSetGe: {
      const char* cmp =
          (alu.scalar_opc == AluScalarOpcode::kPredSetEq)
              ? "=="
              : ((alu.scalar_opc == AluScalarOpcode::kPredSetNe)
                     ? "!="
                     : ((alu.scalar_opc == AluScalarOpcode::kPredSetGt) ? ">" : ">="));
      out << pad << std::format("bool {}_p0 = ({} {} 0.0f);\n", var, a, cmp);
      pending_p0 = std::format("{}_p0", var);
      rhs = std::format("{}_p0 ? 0.0f : 1.0f", var);
      break;
    }
    case AluScalarOpcode::kPredSetInv:
      out << pad << std::format("float {}_a = {};\n", var, a);
      out << pad << std::format("bool {0}_p0 = ({0}_a == 1.0f);\n", var);
      pending_p0 = std::format("{}_p0", var);
      rhs = std::format("{0}_p0 ? 0.0f : (({0}_a == 0.0f) ? 1.0f : {0}_a)", var);
      break;
    case AluScalarOpcode::kPredSetPop:
      out << pad << std::format("float {}_a = {} - 1.0f;\n", var, a);
      out << pad << std::format("bool {0}_p0 = ({0}_a <= 0.0f);\n", var);
      pending_p0 = std::format("{}_p0", var);
      rhs = std::format("{0}_p0 ? 0.0f : {0}_a", var);
      break;
    case AluScalarOpcode::kPredSetClr:
      pending_p0 = "false";
      rhs = "FLT_MAX";
      break;
    case AluScalarOpcode::kPredSetRestore:
      out << pad << std::format("float {}_a = {};\n", var, a);
      out << pad << std::format("bool {0}_p0 = ({0}_a == 0.0f);\n", var);
      pending_p0 = std::format("{}_p0", var);
      rhs = std::format("{}_a", var);
      break;
    case AluScalarOpcode::kKillEq:
      rhs = std::format("(({} == 0.0f) ? 1.0f : 0.0f)", a);
      break;
    case AluScalarOpcode::kKillGt:
      rhs = std::format("(({} > 0.0f) ? 1.0f : 0.0f)", a);
      break;
    case AluScalarOpcode::kKillGe:
      rhs = std::format("(({} >= 0.0f) ? 1.0f : 0.0f)", a);
      break;
    case AluScalarOpcode::kKillNe:
      rhs = std::format("(({} != 0.0f) ? 1.0f : 0.0f)", a);
      break;
    case AluScalarOpcode::kKillOne:
      rhs = std::format("(({} == 1.0f) ? 1.0f : 0.0f)", a);
      break;
    case AluScalarOpcode::kSqrtIeee:
      rhs = std::format("sqrt({})", a);
      break;
    case AluScalarOpcode::kSin:
      rhs = std::format("sin({})", a);
      break;
    case AluScalarOpcode::kCos:
      rhs = std::format("cos({})", a);
      break;
    case AluScalarOpcode::kRetainPrev:
      rhs = "ps";
      break;
    case AluScalarOpcode::kReserved41:
    default:
      rhs = "0.0f";
      break;
  }

  if (alu.scalar_clamp) {
    rhs = std::format("saturate({})", rhs);
  }
  out << pad << std::format("{}{} = {};\n", declare_var ? "float " : "", var, rhs);
}

}  // namespace

void EmitBlock(const ShaderBlock& block, EmitterContext& ctx, std::ostringstream& out,
               std::uint32_t indent, bool inside_subroutine, std::uint32_t saved_al_depth) {
  const std::string pad = Indent(indent);
  std::optional<std::uint32_t> snapshot_p0_slot;
  std::string snapshot_p0_var;

  for (std::size_t stmt_idx = 0U; stmt_idx < block.stmts.size(); ++stmt_idx) {
    const auto& stmt = block.stmts[stmt_idx];
    switch (stmt.kind) {
      case ShaderStmtKind::kAlu: {
        const auto& alu = stmt.alu;
        if (ctx.options.emit_debug_comments) {
          out << pad << std::format("// [slot {:03}] alu", alu.slot_index);
          if (alu.has_vector) {
            out << ' ' << AluVectorOpcodeName(alu.vector_opc);
          }
          if (alu.has_scalar) {
            out << " || " << AluScalarOpcodeName(alu.scalar_opc);
          }
          out << '\n';
        }

        const bool predicated = alu.pred_select == AluPredicateSelect::kEqual ||
                                alu.pred_select == AluPredicateSelect::kNotEqual;
        const bool mutates_p0 = (alu.has_vector && IsAluVectorPredPush(alu.vector_opc)) ||
                                (alu.has_scalar && IsAluScalarPredOp(alu.scalar_opc));
        bool paired_predicated_side_effect = false;
        if (mutates_p0) {
          for (std::size_t next_idx = stmt_idx + 1U; next_idx < block.stmts.size(); ++next_idx) {
            const auto& next_stmt = block.stmts[next_idx];
            if (next_stmt.kind == ShaderStmtKind::kExport &&
                next_stmt.export_stmt.slot_index == alu.slot_index) {
              if (next_stmt.export_stmt.pred_select == AluPredicateSelect::kEqual ||
                  next_stmt.export_stmt.pred_select == AluPredicateSelect::kNotEqual) {
                paired_predicated_side_effect = true;
              }
            } else if (next_stmt.kind == ShaderStmtKind::kKill &&
                       next_stmt.kill.slot_index == alu.slot_index) {
              if (next_stmt.kill.pred_select == AluPredicateSelect::kEqual ||
                  next_stmt.kill.pred_select == AluPredicateSelect::kNotEqual) {
                paired_predicated_side_effect = true;
              }
            } else {
              break;
            }
          }
        }
        if (paired_predicated_side_effect) {
          snapshot_p0_slot = alu.slot_index;
          snapshot_p0_var = std::format("slot_p0_{}_{}", alu.slot_index, stmt_idx);
          out << pad << std::format("const bool {} = p0;\n", snapshot_p0_var);
        } else {
          snapshot_p0_slot.reset();
          snapshot_p0_var.clear();
        }

        // Evaluate BOTH vector and scalar expressions before committing a0/p0/pv/ps/GPR writes
        // (preserving simultaneous dual-issue read-before-write semantics).
        std::optional<std::string> vec_pending_a0;
        std::optional<std::string> vec_pending_p0;
        std::optional<std::string> sca_pending_a0;
        std::optional<std::string> sca_pending_p0;

        std::uint32_t commit_indent = indent;
        if (predicated) {
          if (alu.has_vector) {
            out << pad << std::format("float4 v_{} = float4(0.0f);\n", alu.vector_ssa_id);
          }
          if (alu.has_scalar) {
            out << pad << std::format("float s_{} = 0.0f;\n", alu.scalar_ssa_id);
          }
          out << pad << std::format("if ({}p0) {{\n", alu.pred_condition ? "" : "!");
          ++commit_indent;
          if (alu.has_vector) {
            EmitVectorAluExpr(alu, ctx, out, commit_indent, false, vec_pending_a0, vec_pending_p0);
          }
          if (alu.has_scalar) {
            EmitScalarAluExpr(alu, ctx, out, commit_indent, false, sca_pending_a0, sca_pending_p0);
          }
        } else {
          if (alu.has_vector) {
            EmitVectorAluExpr(alu, ctx, out, indent, true, vec_pending_a0, vec_pending_p0);
          }
          if (alu.has_scalar) {
            EmitScalarAluExpr(alu, ctx, out, indent, true, sca_pending_a0, sca_pending_p0);
          }
        }
        const std::string cpad = Indent(commit_indent);

        if (vec_pending_a0.has_value()) {
          out << cpad << std::format("a0 = {};\n", *vec_pending_a0);
        }
        if (sca_pending_a0.has_value()) {
          out << cpad << std::format("a0 = {};\n", *sca_pending_a0);
        }
        if (vec_pending_p0.has_value()) {
          out << cpad << std::format("p0 = ({});\n", *vec_pending_p0);
        }
        if (sca_pending_p0.has_value()) {
          out << cpad << std::format("p0 = ({});\n", *sca_pending_p0);
        }

        if (alu.has_vector) {
          out << cpad << std::format("pv = v_{};\n", alu.vector_ssa_id);
          if (alu.vector_writes_gpr && alu.vector_write_mask != 0U) {
            const std::string dst = FormatGprIndex(alu.vector_dst_gpr, alu.vector_dst_rel,
                                                   alu.relative_addressing, ctx.gpr_array_size);
            EmitMaskedAssignVector(dst, std::format("v_{}", alu.vector_ssa_id),
                                   alu.vector_write_mask, out, commit_indent);
          }
        }
        if (alu.has_scalar) {
          out << cpad << std::format("ps = s_{};\n", alu.scalar_ssa_id);
          if (alu.scalar_writes_gpr && alu.scalar_write_mask != 0U) {
            const std::string dst = FormatGprIndex(alu.scalar_dst_gpr, alu.scalar_dst_rel,
                                                   alu.relative_addressing, ctx.gpr_array_size);
            EmitMaskedAssignScalar(dst, std::format("s_{}", alu.scalar_ssa_id),
                                   alu.scalar_write_mask, out, commit_indent);
          }
        }

        if (predicated) {
          out << pad << "}\n";
        }
        break;
      }

      case ShaderStmtKind::kVFetch:
        snapshot_p0_slot.reset();
        EmitVFetchStmt(stmt.vfetch, ctx, out, indent);
        break;

      case ShaderStmtKind::kTFetch:
        snapshot_p0_slot.reset();
        EmitTFetchStmt(stmt.tfetch, ctx, out, indent);
        break;

      case ShaderStmtKind::kExport: {
        const auto& ex = stmt.export_stmt;
        const bool predicated = ex.pred_select == AluPredicateSelect::kEqual ||
                                ex.pred_select == AluPredicateSelect::kNotEqual;
        const std::string pred_expr =
            (snapshot_p0_slot.has_value() && *snapshot_p0_slot == ex.slot_index)
                ? snapshot_p0_var
                : std::string("p0");
        std::uint32_t inner = indent;
        if (predicated) {
          out << pad << std::format("if ({}{}) {{\n", ex.pred_condition ? "" : "!", pred_expr);
          ++inner;
        }
        const std::string ip = Indent(inner);
        const bool is_const_zero = (ex.source_ssa_id == export_const_zero_ssa_id);
        const bool is_const_one = (ex.source_ssa_id == export_const_one_ssa_id);
        const bool scalar_src = ex.is_scalar_source || is_const_zero || is_const_one;
        const std::string src =
            is_const_zero
                ? std::string("0.0f")
                : (is_const_one ? std::string("1.0f")
                                : (ex.is_scalar_source ? std::format("s_{}", ex.source_ssa_id)
                                                       : std::format("v_{}", ex.source_ssa_id)));

        switch (ex.target) {
          case IrExportTarget::kPosition:
            if (ctx.module.shader_type == ShaderType::kVertex) {
              if (scalar_src) {
                EmitMaskedAssignScalar("out.position", src, ex.write_mask, out, inner);
              } else {
                EmitMaskedAssignVector("out.position", src, ex.write_mask, out, inner);
              }
            }
            break;
          case IrExportTarget::kPointSize:
            if (ctx.module.shader_type == ShaderType::kVertex) {
              out << ip << std::format("out.point_size = {};\n", scalar_src ? src : (src + ".x"));
            }
            break;
          case IrExportTarget::kInterpolator:
            if (ctx.module.shader_type == ShaderType::kVertex) {
              const std::string dst = std::format("out.interp{}", ex.target_index);
              if (scalar_src) {
                EmitMaskedAssignScalar(dst, src, ex.write_mask, out, inner);
              } else {
                EmitMaskedAssignVector(dst, src, ex.write_mask, out, inner);
              }
            }
            break;
          case IrExportTarget::kColor:
            if (ctx.module.shader_type == ShaderType::kPixel) {
              std::string dst;
              if (ctx.dual_source_prog) {
                if (ex.target_index == 0U) {
                  dst = "out.color0";
                } else if (ex.target_index == 1U) {
                  dst = "dual_src1";
                }
              } else if (ctx.dual_source_hw) {
                if (ex.target_index <= 1U) {
                  dst = std::format("out.color{}", ex.target_index);
                }
              } else if (ctx.rov_mode ||
                         ((ctx.active_color_mask & (1U << ex.target_index)) != 0U)) {
                dst = std::format("out.color{}", ex.target_index);
              }
              if (!dst.empty()) {
                if (scalar_src) {
                  EmitMaskedAssignScalar(dst, src, ex.write_mask, out, inner);
                } else {
                  EmitMaskedAssignVector(dst, src, ex.write_mask, out, inner);
                }
                if (ctx.rov_mode && ex.target_index < max_color_targets) {
                  out << ip
                      << std::format("out.color_written_mask |= {}u;\n", (1U << ex.target_index));
                }
              }
            }
            break;
          case IrExportTarget::kDepth:
            if (ctx.module.shader_type == ShaderType::kPixel) {
              std::string depth_val = src;
              if (!scalar_src) {
                const char* lane = ".x";
                if ((ex.write_mask & 0x1U) != 0U) {
                  lane = ".x";
                } else if ((ex.write_mask & 0x2U) != 0U) {
                  lane = ".y";
                } else if ((ex.write_mask & 0x4U) != 0U) {
                  lane = ".z";
                } else if ((ex.write_mask & 0x8U) != 0U) {
                  lane = ".w";
                }
                depth_val = src + lane;
              }
              out << ip << std::format("out.depth = {};\n", depth_val);
              if (ctx.rov_mode) {
                out << ip << "out.writes_depth = true;\n";
              }
            }
            break;
          case IrExportTarget::kMemExportAddr:
          case IrExportTarget::kMemExportData:
          case IrExportTarget::kMemExportCommit:
            EmitMemExportExportStmt(ex, src, scalar_src, ctx, out, inner);
            break;
          case IrExportTarget::kNone:
            break;
        }

        if (predicated) {
          out << pad << "}\n";
        }
        break;
      }

      case ShaderStmtKind::kKill: {
        const auto& k = stmt.kill;
        if (ctx.module.shader_type != ShaderType::kPixel) {
          if (ctx.options.emit_debug_comments) {
            out << pad << "// kill ignored in vertex stage\n";
          }
          break;
        }
        const bool predicated = k.pred_select == AluPredicateSelect::kEqual ||
                                k.pred_select == AluPredicateSelect::kNotEqual;
        const std::string pred_expr =
            (snapshot_p0_slot.has_value() && *snapshot_p0_slot == k.slot_index) ? snapshot_p0_var
                                                                                : std::string("p0");
        const std::string cond = k.is_scalar ? std::format("(s_{} != 0.0f)", k.source_ssa_id)
                                             : std::format("any(v_{} != 0.0f)", k.source_ssa_id);
        const char* kill_action =
            ctx.rov_mode ? (ctx.ps_memexport_guard
                                ? "memexport_killed = true; memexport_ps_q.count = 0u; "
                                  "memexport_addr_valid = false; memexport_written_mask = 0u; "
                                  "out.killed = true; discard_fragment(); return;"
                                : "out.killed = true; discard_fragment(); return;")
                         : (ctx.ps_memexport_guard
                                ? "memexport_killed = true; memexport_ps_q.count = 0u; "
                                  "memexport_addr_valid = false; memexport_written_mask = 0u; "
                                  "discard_fragment();"
                                : "discard_fragment();");
        if (predicated) {
          out << pad
              << std::format("if ({}{} && {}) {{ {} }}\n", k.pred_condition ? "" : "!", pred_expr,
                             cond, kill_action);
        } else {
          out << pad << std::format("if ({}) {{ {} }}\n", cond, kill_action);
        }
        break;
      }

      case ShaderStmtKind::kIf: {
        snapshot_p0_slot.reset();
        const auto& i = stmt.if_stmt;
        std::string cond;
        if (i.is_predicated) {
          cond = i.expected_condition ? "p0" : "!p0";
        } else {
          const std::string bc = std::format("xenos_bool_const(sys, {}u)", i.bool_addr);
          cond = i.expected_condition ? bc : std::format("!{}", bc);
        }
        out << pad << std::format("if ({}) {{\n", cond);
        EmitBlock(i.then_stmts, ctx, out, indent + 1U, inside_subroutine, saved_al_depth);
        if (!i.else_stmts.stmts.empty()) {
          out << pad << "} else {\n";
          EmitBlock(i.else_stmts, ctx, out, indent + 1U, inside_subroutine, saved_al_depth);
        }
        out << pad << "}\n";
        break;
      }

      case ShaderStmtKind::kLoop: {
        snapshot_p0_slot.reset();
        const auto& l = stmt.loop_stmt;
        const std::uint32_t lc_idx = l.loop_const_index & (max_loop_constants - 1U);
        out << pad << "{\n";
        const std::string ip = Indent(indent + 1U);
        out << ip << std::format("uint loop_ctrl = sys.loop_constants[{}u];\n", lc_idx);
        out << ip << "uint loop_count = loop_ctrl & 0xFFu;\n";
        if (!l.is_repeat) {
          out << ip << "int loop_start = int((loop_ctrl >> 8u) & 0xFFu);\n";
          out << ip << "int loop_step = int(char((loop_ctrl >> 16u) & 0xFFu));\n";
          out << ip << std::format("int saved_aL_{} = aL;\n", saved_al_depth);
        }
        out << ip << "for (uint loop_iter = 0u; loop_iter < loop_count; ++loop_iter) {\n";
        if (!l.is_repeat) {
          out << Indent(indent + 2U) << "aL = loop_start + int(loop_iter) * loop_step;\n";
        }
        EmitBlock(l.body, ctx, out, indent + 2U, inside_subroutine,
                  l.is_repeat ? saved_al_depth : (saved_al_depth + 1U));
        if (l.has_predicated_break) {
          out << Indent(indent + 2U)
              << std::format("if ({}p0) {{ break; }}\n", l.break_condition ? "" : "!");
        }
        out << ip << "}\n";
        if (!l.is_repeat) {
          out << ip << std::format("aL = saved_aL_{};\n", saved_al_depth);
        }
        out << pad << "}\n";
        break;
      }

      case ShaderStmtKind::kCall: {
        snapshot_p0_slot.reset();
        const auto& c = stmt.call_stmt;
        const std::string call_expr =
            std::format("{}({});", c.target_name, FormatSubroutineCallArgs(ctx));
        if (c.is_unconditional) {
          out << pad << call_expr << '\n';
        } else if (c.is_predicated) {
          out << pad
              << std::format("if ({}p0) {{ {} }}\n", c.expected_condition ? "" : "!", call_expr);
        } else {
          const std::string bc = std::format("xenos_bool_const(sys, {}u)", c.bool_addr);
          out << pad
              << std::format("if ({}{}) {{ {} }}\n", c.expected_condition ? "" : "!", bc,
                             call_expr);
        }
        if (ctx.rov_mode) {
          out << pad << "if (out.killed) { return; }\n";
        }
        break;
      }

      case ShaderStmtKind::kReturn:
        snapshot_p0_slot.reset();
        if (inside_subroutine) {
          if (saved_al_depth > 0U) {
            out << pad << "aL = saved_aL_0;\n";
          }
          out << pad << "return;\n";
        }
        break;

      case ShaderStmtKind::kBreak:
        snapshot_p0_slot.reset();
        out << pad << "break;\n";
        break;

      case ShaderStmtKind::kContinue:
        snapshot_p0_slot.reset();
        out << pad << "continue;\n";
        break;

      case ShaderStmtKind::kEndShader:
        snapshot_p0_slot.reset();
        if (inside_subroutine) {
          if (saved_al_depth > 0U) {
            out << pad << "aL = saved_aL_0;\n";
          }
          out << pad << "return;\n";
        } else {
          EmitShaderEpilogue(ctx, out, indent, true);
        }
        break;

      case ShaderStmtKind::kCfStateMachine: {
        snapshot_p0_slot.reset();
        const auto& sm = stmt.cf_state_machine;
        bool has_loops = false;
        for (const auto& cf_case : sm.cases) {
          if (cf_case.is_loop_start || cf_case.is_loop_end) {
            has_loops = true;
            break;
          }
        }
        out << pad << "{\n";
        const std::string ip = Indent(indent + 1U);
        const std::string cp = Indent(indent + 2U);
        const std::string bp = Indent(indent + 3U);
        out << ip << std::format("uint cf_pc = {}u;\n", sm.entry_cf_index);
        out << ip << "uint cf_guard = 0u;\n";
        if (has_loops) {
          out << ip << "uint cf_loop_rem[4] = { 0u, 0u, 0u, 0u };\n";
          out << ip << "int cf_loop_step[4] = { 0, 0, 0, 0 };\n";
          out << ip << "int cf_loop_saved_al[4] = { 0, 0, 0, 0 };\n";
          out << ip << "bool cf_loop_is_repeat[4] = { false, false, false, false };\n";
          out << ip << "uint cf_loop_depth = 0u;\n";
        }
        out << ip
            << std::format("while (cf_pc != {}u && cf_guard++ < 65536u) {{\n", sm.exit_cf_index);
        out << cp << "switch (cf_pc) {\n";
        for (const auto& cf_case : sm.cases) {
          out << cp << std::format("  case {}u: {{\n", cf_case.cf_index);
          EmitBlock(cf_case.body, ctx, out, indent + 4U, inside_subroutine, saved_al_depth);
          if (cf_case.ends_shader) {
            if (inside_subroutine) {
              if (has_loops) {
                out << bp << "  if (cf_loop_depth > 0u) { aL = cf_loop_saved_al[0]; }\n";
              }
              if (saved_al_depth > 0U) {
                out << bp << "  aL = saved_aL_0;\n";
              }
              out << bp << "  return;\n";
            } else {
              EmitShaderEpilogue(ctx, out, indent + 4U, true);
            }
          } else if (cf_case.returns_subroutine) {
            if (inside_subroutine) {
              if (has_loops) {
                out << bp << "  if (cf_loop_depth > 0u) { aL = cf_loop_saved_al[0]; }\n";
              }
              if (saved_al_depth > 0U) {
                out << bp << "  aL = saved_aL_0;\n";
              }
              out << bp << "  return;\n";
            } else {
              out << bp << std::format("  cf_pc = {}u;\n", sm.exit_cf_index);
              out << bp << "  break;\n";
            }
          } else if (cf_case.has_jump) {
            if (cf_case.jump.is_unconditional) {
              out << bp << std::format("  cf_pc = {}u;\n", cf_case.jump.target_cf_index);
            } else {
              std::string jcond;
              if (cf_case.jump.is_predicated) {
                jcond = cf_case.jump.expected_condition ? "p0" : "!p0";
              } else {
                const std::string bc =
                    std::format("xenos_bool_const(sys, {}u)", cf_case.jump.bool_addr);
                jcond = cf_case.jump.expected_condition ? bc : std::format("!{}", bc);
              }
              out << bp
                  << std::format("  cf_pc = ({}) ? {}u : {}u;\n", jcond,
                                 cf_case.jump.target_cf_index, cf_case.next_cf_index);
            }
            out << bp << "  break;\n";
          } else if (cf_case.is_loop_start) {
            const std::uint32_t lc_idx = cf_case.loop_const_index & (max_loop_constants - 1U);
            const std::uint32_t skip_pc = (cf_case.loop_pair_cf_index < sm.exit_cf_index)
                                              ? (cf_case.loop_pair_cf_index + 1U)
                                              : sm.exit_cf_index;
            out << bp << std::format("  uint lc = sys.loop_constants[{}u];\n", lc_idx);
            out << bp << "  uint lcnt = lc & 0xFFu;\n";
            out << bp << std::format("  if (lcnt == 0u) {{ cf_pc = {}u; break; }}\n", skip_pc);
            out << bp << "  if (cf_loop_depth < 4u) {\n";
            out << bp << "    cf_loop_rem[cf_loop_depth] = lcnt;\n";
            out << bp << "    cf_loop_step[cf_loop_depth] = int(char((lc >> 16u) & 0xFFu));\n";
            out << bp << "    cf_loop_saved_al[cf_loop_depth] = aL;\n";
            out << bp
                << std::format("    cf_loop_is_repeat[cf_loop_depth] = {};\n",
                               cf_case.loop_is_repeat ? "true" : "false");
            if (!cf_case.loop_is_repeat) {
              out << bp << "    aL = int((lc >> 8u) & 0xFFu);\n";
            }
            out << bp << "    ++cf_loop_depth;\n";
            out << bp << "  }\n";
            out << bp << std::format("  cf_pc = {}u;\n", cf_case.next_cf_index);
            out << bp << "  break;\n";
          } else if (cf_case.is_loop_end) {
            out << bp << "  if (cf_loop_depth > 0u) {\n";
            if (cf_case.loop_has_predicated_break) {
              out << bp
                  << std::format("    bool lbrk = {}p0;\n",
                                 cf_case.loop_break_condition ? "" : "!");
            } else {
              out << bp << "    bool lbrk = false;\n";
            }
            out << bp << "    if (!lbrk && cf_loop_rem[cf_loop_depth - 1u] > 1u) {\n";
            out << bp << "      --cf_loop_rem[cf_loop_depth - 1u];\n";
            out << bp << "      if (!cf_loop_is_repeat[cf_loop_depth - 1u]) {\n";
            out << bp << "        aL += cf_loop_step[cf_loop_depth - 1u];\n";
            out << bp << "      }\n";
            out << bp << std::format("      cf_pc = {}u;\n", cf_case.loop_pair_cf_index + 1U);
            out << bp << "      break;\n";
            out << bp << "    }\n";
            out << bp << "    --cf_loop_depth;\n";
            out << bp << "    if (!cf_loop_is_repeat[cf_loop_depth]) {\n";
            out << bp << "      aL = cf_loop_saved_al[cf_loop_depth];\n";
            out << bp << "    }\n";
            out << bp << "  }\n";
            out << bp << std::format("  cf_pc = {}u;\n", cf_case.next_cf_index);
            out << bp << "  break;\n";
          } else {
            out << bp << std::format("  cf_pc = {}u;\n", cf_case.next_cf_index);
            out << bp << "  break;\n";
          }
          out << cp << "  }\n";
        }
        out << cp << std::format("  default: cf_pc = {}u; break;\n", sm.exit_cf_index);
        out << cp << "}\n";
        out << ip << "}\n";
        out << pad << "}\n";
        break;
      }
    }
  }
}

}  // namespace xello::gpu::ucode::detail
