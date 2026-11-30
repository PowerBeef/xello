// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/cpu/a64/a64_emitter.h"

#include <cstdint>

namespace xmetal::cpu::a64 {

namespace {

using namespace Xbyak_aarch64;

[[nodiscard]] std::uint32_t RegBit(const Reg& reg) noexcept {
  const std::uint32_t idx = reg.getIdx();
  return idx < 32U ? (1U << idx) : 0U;
}

[[nodiscard]] Cond FpCompareOpcodeToCond(hir::Opcode op) noexcept {
  // Exact ARM64 FCMP condition codes (NaN sets N=0, Z=0, C=1, V=1):
  //   Eq: EQ (Z==1) -> false on NaN
  //   Lt: MI (N==1) -> false on NaN (NOTE: LT would be true on NaN!)
  //   Le: LS (C==0 || Z==1) -> false on NaN
  //   Gt: GT (Z==0 && N==V) -> false on NaN
  //   Ge: GE (N==V) -> false on NaN
  //   Unordered: VS (V==1) -> true iff NaN
  switch (op) {
    case hir::Opcode::kFpCompareEq:
      return EQ;
    case hir::Opcode::kFpCompareLt:
      return MI;
    case hir::Opcode::kFpCompareLe:
      return LS;
    case hir::Opcode::kFpCompareGt:
      return GT;
    case hir::Opcode::kFpCompareGe:
      return GE;
    case hir::Opcode::kFpCompareUnordered:
      return VS;
    default:
      return EQ;
  }
}

}  // namespace

bool A64Emitter::EmitFpuInstr(const hir::HIRInstr* instr) {
  CodeGenerator& cg = Asm();
  const hir::Opcode op = instr->opcode;
  const hir::HIRValue* dst = instr->dest;

  switch (op) {
    case hir::Opcode::kFpAdd:
    case hir::Opcode::kFpSub:
    case hir::Opcode::kFpMul:
    case hir::Opcode::kFpDiv:
    case hir::Opcode::kFpMin:
    case hir::Opcode::kFpMax: {
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s1 = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s1), 1U);
      const VReg s2 = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
      const VReg d = DestVec(dst, tv2.V());

      if (dst->type == hir::TypeName::kFloat64) {
        const DReg dn = DRegFor(d.getIdx());
        const DReg a = DRegFor(s1.getIdx());
        const DReg b = DRegFor(s2.getIdx());
        switch (op) {
          case hir::Opcode::kFpAdd:
            cg.fadd(dn, a, b);
            break;
          case hir::Opcode::kFpSub:
            cg.fsub(dn, a, b);
            break;
          case hir::Opcode::kFpMul:
            cg.fmul(dn, a, b);
            break;
          case hir::Opcode::kFpDiv:
            cg.fdiv(dn, a, b);
            break;
          case hir::Opcode::kFpMin:
            cg.fminnm(dn, a, b);
            break;
          case hir::Opcode::kFpMax:
            cg.fmaxnm(dn, a, b);
            break;
          default:
            break;
        }
      } else {
        const SReg dn = SRegFor(d.getIdx());
        const SReg a = SRegFor(s1.getIdx());
        const SReg b = SRegFor(s2.getIdx());
        switch (op) {
          case hir::Opcode::kFpAdd:
            cg.fadd(dn, a, b);
            break;
          case hir::Opcode::kFpSub:
            cg.fsub(dn, a, b);
            break;
          case hir::Opcode::kFpMul:
            cg.fmul(dn, a, b);
            break;
          case hir::Opcode::kFpDiv:
            cg.fdiv(dn, a, b);
            break;
          case hir::Opcode::kFpMin:
            cg.fminnm(dn, a, b);
            break;
          case hir::Opcode::kFpMax:
            cg.fmaxnm(dn, a, b);
            break;
          default:
            break;
        }
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kFpMulAdd:
    case hir::Opcode::kFpMulSub: {
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s1 = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s1), 1U);
      const VReg s2 = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
      const VReg s3 = LoadVec(instr->src3.value, tv2.V());
      ScopedTempVec tv3(*this, RegBit(s1) | RegBit(s2) | RegBit(s3), 3U);
      const VReg d = DestVec(dst, tv3.V());

      if (dst->type == hir::TypeName::kFloat64) {
        const DReg dn = DRegFor(d.getIdx());
        const DReg a = DRegFor(s1.getIdx());
        const DReg b = DRegFor(s2.getIdx());
        const DReg c = DRegFor(s3.getIdx());
        if (op == hir::Opcode::kFpMulAdd) {
          // fmadd Rd, Rn, Rm, Ra computes Ra + Rn * Rm = a * b + c.
          cg.fmadd(dn, a, b, c);
        } else {
          // fnmsub Rd, Rn, Rm, Ra computes -(Ra - Rn * Rm) = Rn * Rm - Ra = a * b - c.
          cg.fnmsub(dn, a, b, c);
        }
      } else {
        const SReg dn = SRegFor(d.getIdx());
        const SReg a = SRegFor(s1.getIdx());
        const SReg b = SRegFor(s2.getIdx());
        const SReg c = SRegFor(s3.getIdx());
        if (op == hir::Opcode::kFpMulAdd) {
          cg.fmadd(dn, a, b, c);
        } else {
          cg.fnmsub(dn, a, b, c);
        }
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kFpNeg:
    case hir::Opcode::kFpAbs:
    case hir::Opcode::kFpSqrt:
    case hir::Opcode::kFpRecip:
    case hir::Opcode::kFpRsqrt: {
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s), 1U);
      const VReg d = DestVec(dst, tv1.V());
      const bool is_f64 = (dst->type == hir::TypeName::kFloat64);

      if (op == hir::Opcode::kFpNeg) {
        if (is_f64) {
          cg.fneg(DRegFor(d.getIdx()), DRegFor(s.getIdx()));
        } else {
          cg.fneg(SRegFor(d.getIdx()), SRegFor(s.getIdx()));
        }
      } else if (op == hir::Opcode::kFpAbs) {
        if (is_f64) {
          cg.fabs(DRegFor(d.getIdx()), DRegFor(s.getIdx()));
        } else {
          cg.fabs(SRegFor(d.getIdx()), SRegFor(s.getIdx()));
        }
      } else if (op == hir::Opcode::kFpSqrt) {
        if (is_f64) {
          cg.fsqrt(DRegFor(d.getIdx()), DRegFor(s.getIdx()));
        } else {
          cg.fsqrt(SRegFor(d.getIdx()), SRegFor(s.getIdx()));
        }
      } else if (op == hir::Opcode::kFpRecip) {
        ScopedTempVec tv_one(*this, RegBit(s) | RegBit(d), 2U);
        if (is_f64) {
          cg.fmov(tv_one.D(), 1.0);
          cg.fdiv(DRegFor(d.getIdx()), tv_one.D(), DRegFor(s.getIdx()));
        } else {
          cg.fmov(tv_one.S(), 1.0);
          cg.fdiv(SRegFor(d.getIdx()), tv_one.S(), SRegFor(s.getIdx()));
        }
      } else {  // kFpRsqrt
        ScopedTempVec tv_one(*this, RegBit(s) | RegBit(d), 2U);
        if (is_f64) {
          cg.fsqrt(DRegFor(d.getIdx()), DRegFor(s.getIdx()));
          cg.fmov(tv_one.D(), 1.0);
          cg.fdiv(DRegFor(d.getIdx()), tv_one.D(), DRegFor(d.getIdx()));
        } else {
          cg.fsqrt(SRegFor(d.getIdx()), SRegFor(s.getIdx()));
          cg.fmov(tv_one.S(), 1.0);
          cg.fdiv(SRegFor(d.getIdx()), tv_one.S(), SRegFor(d.getIdx()));
        }
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kFpCompareEq:
    case hir::Opcode::kFpCompareLt:
    case hir::Opcode::kFpCompareLe:
    case hir::Opcode::kFpCompareGt:
    case hir::Opcode::kFpCompareGe:
    case hir::Opcode::kFpCompareUnordered: {
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s1 = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s1), 1U);
      const VReg s2 = LoadVec(instr->src2.value, tv1.V());
      const WReg d = DestGpr32(dst, cg.w16);

      if (instr->src1.value->type == hir::TypeName::kFloat64) {
        cg.fcmp(DRegFor(s1.getIdx()), DRegFor(s2.getIdx()));
      } else {
        cg.fcmp(SRegFor(s1.getIdx()), SRegFor(s2.getIdx()));
      }
      cg.cset(d, FpCompareOpcodeToCond(op));
      CommitGpr32(dst, d);
      return true;
    }

    case hir::Opcode::kFpSelect: {
      // Exact PowerPC fsel semantics: (!isnan(cond) && cond >= 0.0) ? true_val : false_val.
      // ARM64 `fcmp cond, #0.0; fcsel dst, true_val, false_val, ge` matches GE (N==V), which is
      // true for +0.0, -0.0, +finite, +Inf and false for < 0.0 and NaN (N=0, V=1).
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg vc = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(vc), 1U);
      const VReg vt = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(vc) | RegBit(vt), 2U);
      const VReg vf = LoadVec(instr->src3.value, tv2.V());
      ScopedTempVec tv3(*this, RegBit(vc) | RegBit(vt) | RegBit(vf), 3U);
      const VReg d = DestVec(dst, tv3.V());

      if (instr->src1.value->type == hir::TypeName::kFloat64) {
        cg.fcmp(DRegFor(vc.getIdx()), 0.0);
      } else {
        cg.fcmp(SRegFor(vc.getIdx()), 0.0);
      }
      if (dst->type == hir::TypeName::kFloat64) {
        cg.fcsel(DRegFor(d.getIdx()), DRegFor(vt.getIdx()), DRegFor(vf.getIdx()), GE);
      } else {
        cg.fcsel(SRegFor(d.getIdx()), SRegFor(vt.getIdx()), SRegFor(vf.getIdx()), GE);
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kFpIsNan: {
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s = LoadVec(instr->src1.value, tv0.V());
      const WReg d = DestGpr32(dst, cg.w16);
      if (instr->src1.value->type == hir::TypeName::kFloat64) {
        cg.fcmp(DRegFor(s.getIdx()), DRegFor(s.getIdx()));
      } else {
        cg.fcmp(SRegFor(s.getIdx()), SRegFor(s.getIdx()));
      }
      cg.cset(d, VS);
      CommitGpr32(dst, d);
      return true;
    }

    default:
      return false;
  }
}

}  // namespace xmetal::cpu::a64
