// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_emitter.h"

#include <cstdint>

namespace xello::cpu::a64 {

namespace {

using namespace Xbyak_aarch64;

[[nodiscard]] std::uint32_t RegBit(const Reg& reg) noexcept {
  const std::uint32_t idx = reg.getIdx();
  return idx < 32U ? (1U << idx) : 0U;
}

void MaskSmallInt(CodeGenerator& cg, hir::TypeName type, const WReg& reg) {
  if (type == hir::TypeName::kInt8) {
    cg.and_(reg, reg, 0xFFU);
  } else if (type == hir::TypeName::kInt16) {
    cg.and_(reg, reg, 0xFFFFU);
  }
}

void SignExtendSmallIntTo32(CodeGenerator& cg, hir::TypeName type, const WReg& dst,
                            const WReg& src) {
  if (type == hir::TypeName::kInt8) {
    cg.sxtb(dst, src);
  } else if (type == hir::TypeName::kInt16) {
    cg.sxth(dst, src);
  } else if (dst.getIdx() != src.getIdx()) {
    cg.mov(dst, src);
  }
}

void ZeroExtendSmallIntTo32(CodeGenerator& cg, hir::TypeName type, const WReg& dst,
                            const WReg& src) {
  if (type == hir::TypeName::kInt8) {
    cg.uxtb(dst, src);
  } else if (type == hir::TypeName::kInt16) {
    cg.uxth(dst, src);
  } else if (dst.getIdx() != src.getIdx()) {
    cg.mov(dst, src);
  }
}

[[nodiscard]] Cond CompareOpcodeToCond(hir::Opcode op) noexcept {
  switch (op) {
    case hir::Opcode::kCompareEq:
      return EQ;
    case hir::Opcode::kCompareNe:
      return NE;
    case hir::Opcode::kCompareSlt:
      return LT;
    case hir::Opcode::kCompareSle:
      return LE;
    case hir::Opcode::kCompareSgt:
      return GT;
    case hir::Opcode::kCompareSge:
      return GE;
    case hir::Opcode::kCompareUlt:
      return LO;
    case hir::Opcode::kCompareUle:
      return LS;
    case hir::Opcode::kCompareUgt:
      return HI;
    case hir::Opcode::kCompareUge:
      return HS;
    default:
      return EQ;
  }
}

[[nodiscard]] bool IsSignedCompare(hir::Opcode op) noexcept {
  return op == hir::Opcode::kCompareSlt || op == hir::Opcode::kCompareSle ||
         op == hir::Opcode::kCompareSgt || op == hir::Opcode::kCompareSge;
}

}  // namespace

bool A64Emitter::EmitAluInstr(const hir::HIRInstr* instr) {
  CodeGenerator& cg = Asm();
  const hir::Opcode op = instr->opcode;

  switch (op) {
    case hir::Opcode::kComment:
    case hir::Opcode::kNop:
      return true;

    case hir::Opcode::kAssign: {
      const hir::HIRValue* src = instr->src1.value;
      const hir::HIRValue* dst = instr->dest;
      if (hir::IsIntegerType(dst->type)) {
        if (dst->type == hir::TypeName::kInt64) {
          const XReg s = LoadGpr64(src, cg.x16);
          CommitGpr(dst, s);
        } else {
          const WReg s = LoadGpr32(src, cg.w16);
          CommitGpr32(dst, s);
        }
      } else {
        ScopedTempVec tv(*this, 0U, 0U);
        const VReg s = LoadVec(src, tv.V());
        CommitVec(dst, s);
      }
      return true;
    }

    case hir::Opcode::kCast: {
      const hir::HIRValue* src = instr->src1.value;
      const hir::HIRValue* dst = instr->dest;
      if (hir::IsIntegerType(src->type) && hir::IsFloatType(dst->type)) {
        ScopedTempVec tv(*this, 0U, 0U);
        const VReg d = DestVec(dst, tv.V());
        if (dst->type == hir::TypeName::kFloat32) {
          const WReg s = LoadGpr32(src, cg.w16);
          cg.fmov(SRegFor(d.getIdx()), s);
        } else {
          const XReg s = LoadGpr64(src, cg.x16);
          cg.fmov(DRegFor(d.getIdx()), s);
        }
        CommitVec(dst, d);
      } else if (hir::IsFloatType(src->type) && hir::IsIntegerType(dst->type)) {
        ScopedTempVec tv(*this, 0U, 0U);
        const VReg s = LoadVec(src, tv.V());
        if (src->type == hir::TypeName::kFloat32) {
          const WReg d = DestGpr32(dst, cg.w16);
          cg.fmov(d, SRegFor(s.getIdx()));
          MaskSmallInt(cg, dst->type, d);
          CommitGpr32(dst, d);
        } else {
          const XReg d = DestGpr64(dst, cg.x16);
          cg.fmov(d, DRegFor(s.getIdx()));
          CommitGpr(dst, d);
        }
      } else if (hir::IsIntegerType(src->type) && hir::IsIntegerType(dst->type)) {
        if (dst->type == hir::TypeName::kInt64) {
          const XReg s = LoadGpr64(src, cg.x16);
          CommitGpr(dst, s);
        } else {
          const WReg s = LoadGpr32(src, cg.w16);
          const WReg d = DestGpr32(dst, cg.w16);
          if (d.getIdx() != s.getIdx()) {
            cg.mov(d, s);
          }
          MaskSmallInt(cg, dst->type, d);
          CommitGpr32(dst, d);
        }
      } else {
        ScopedTempVec tv(*this, 0U, 0U);
        const VReg s = LoadVec(src, tv.V());
        CommitVec(dst, s);
      }
      return true;
    }

    case hir::Opcode::kZeroExtend: {
      const hir::HIRValue* src = instr->src1.value;
      const hir::HIRValue* dst = instr->dest;
      if (dst->type == hir::TypeName::kInt64) {
        const XReg d = DestGpr64(dst, cg.x16);
        if (src->type == hir::TypeName::kInt64) {
          const XReg s = LoadGpr64(src, cg.x16);
          if (d.getIdx() != s.getIdx()) {
            cg.mov(d, s);
          }
        } else {
          const WReg s = LoadGpr32(src, cg.w16);
          const WReg dw = WRegFor(d.getIdx());
          if (src->type == hir::TypeName::kInt8) {
            cg.uxtb(dw, s);
          } else if (src->type == hir::TypeName::kInt16) {
            cg.uxth(dw, s);
          } else {
            // 32-bit write zero-extends upper 32 bits of Xd automatically.
            cg.mov(dw, s);
          }
        }
        CommitGpr(dst, d);
      } else {
        const WReg s = LoadGpr32(src, cg.w16);
        const WReg d = DestGpr32(dst, cg.w16);
        ZeroExtendSmallIntTo32(cg, src->type, d, s);
        CommitGpr32(dst, d);
      }
      return true;
    }

    case hir::Opcode::kSignExtend: {
      const hir::HIRValue* src = instr->src1.value;
      const hir::HIRValue* dst = instr->dest;
      if (dst->type == hir::TypeName::kInt64) {
        const XReg d = DestGpr64(dst, cg.x16);
        if (src->type == hir::TypeName::kInt64) {
          const XReg s = LoadGpr64(src, cg.x16);
          if (d.getIdx() != s.getIdx()) {
            cg.mov(d, s);
          }
        } else {
          const WReg s = LoadGpr32(src, cg.w16);
          if (src->type == hir::TypeName::kInt8) {
            cg.sxtb(d, s);
          } else if (src->type == hir::TypeName::kInt16) {
            cg.sxth(d, s);
          } else {
            cg.sxtw(d, s);
          }
        }
        CommitGpr(dst, d);
      } else {
        const WReg s = LoadGpr32(src, cg.w16);
        const WReg d = DestGpr32(dst, cg.w16);
        SignExtendSmallIntTo32(cg, src->type, d, s);
        MaskSmallInt(cg, dst->type, d);
        CommitGpr32(dst, d);
      }
      return true;
    }

    case hir::Opcode::kTruncate: {
      const hir::HIRValue* src = instr->src1.value;
      const hir::HIRValue* dst = instr->dest;
      const WReg s = LoadGpr32(src, cg.w16);
      const WReg d = DestGpr32(dst, cg.w16);
      if (d.getIdx() != s.getIdx()) {
        cg.mov(d, s);
      }
      MaskSmallInt(cg, dst->type, d);
      CommitGpr32(dst, d);
      return true;
    }

    case hir::Opcode::kConvert: {
      const hir::HIRValue* src = instr->src1.value;
      const hir::HIRValue* dst = instr->dest;
      const hir::RoundingMode rmode = hir::UnpackConvertRounding(instr->flags);
      const hir::ConvertFlags cflags = hir::UnpackConvertFlags(instr->flags);
      const bool is_unsigned = hir::HasConvertFlag(cflags, hir::ConvertFlags::kUnsigned);
      const bool saturate = hir::HasConvertFlag(cflags, hir::ConvertFlags::kSaturate);
      const bool track_sat = HasFlagConsumer(dst, hir::Opcode::kDidSaturate);

      // Float <-> Float
      if (hir::IsFloatType(src->type) && hir::IsFloatType(dst->type)) {
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s = LoadVec(src, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s), 1U);
        const VReg d = DestVec(dst, tv1.V());
        if (src->type == hir::TypeName::kFloat32 && dst->type == hir::TypeName::kFloat64) {
          cg.fcvt(DRegFor(d.getIdx()), SRegFor(s.getIdx()));
        } else if (src->type == hir::TypeName::kFloat64 && dst->type == hir::TypeName::kFloat32) {
          cg.fcvt(SRegFor(d.getIdx()), DRegFor(s.getIdx()));
        } else if (d.getIdx() != s.getIdx()) {
          if (dst->type == hir::TypeName::kFloat32) {
            cg.fmov(SRegFor(d.getIdx()), SRegFor(s.getIdx()));
          } else {
            cg.fmov(DRegFor(d.getIdx()), DRegFor(s.getIdx()));
          }
        }
        CommitVec(dst, d);
        return true;
      }

      // Integer -> Float
      if (hir::IsIntegerType(src->type) && hir::IsFloatType(dst->type)) {
        ScopedTempVec tv(*this, 0U, 0U);
        const VReg d = DestVec(dst, tv.V());
        const bool dst_f64 = (dst->type == hir::TypeName::kFloat64);
        if (src->type == hir::TypeName::kInt64) {
          const XReg s = LoadGpr64(src, cg.x16);
          if (is_unsigned) {
            if (dst_f64) {
              cg.ucvtf(DRegFor(d.getIdx()), s);
            } else {
              cg.ucvtf(SRegFor(d.getIdx()), s);
            }
          } else {
            if (dst_f64) {
              cg.scvtf(DRegFor(d.getIdx()), s);
            } else {
              cg.scvtf(SRegFor(d.getIdx()), s);
            }
          }
        } else {
          WReg s = LoadGpr32(src, cg.w16);
          if (src->type == hir::TypeName::kInt8 || src->type == hir::TypeName::kInt16) {
            if (is_unsigned) {
              ZeroExtendSmallIntTo32(cg, src->type, cg.w16, s);
            } else {
              SignExtendSmallIntTo32(cg, src->type, cg.w16, s);
            }
            s = cg.w16;
          }
          if (is_unsigned) {
            if (dst_f64) {
              cg.ucvtf(DRegFor(d.getIdx()), s);
            } else {
              cg.ucvtf(SRegFor(d.getIdx()), s);
            }
          } else {
            if (dst_f64) {
              cg.scvtf(DRegFor(d.getIdx()), s);
            } else {
              cg.scvtf(SRegFor(d.getIdx()), s);
            }
          }
        }
        CommitVec(dst, d);
        return true;
      }

      // Float -> Integer (uses Apple Silicon FEAT_FRINTTS for saturating signed PowerPC
      // fctiw*/fctid* — NEVER FEAT_JSCVT / FJCVTZS!)
      if (hir::IsFloatType(src->type) && hir::IsIntegerType(dst->type)) {
        ScopedTempVec tv_src(*this, 0U, 0U);
        const VReg s = LoadVec(src, tv_src.V());
        ScopedTempVec tv_tmp(*this, RegBit(s), 1U);
        const bool src_f64 = (src->type == hir::TypeName::kFloat64);
        const bool dst_i64 = (dst->type == hir::TypeName::kInt64);

        const XReg d64 = DestGpr64(dst, cg.x17);
        const WReg d32 = WRegFor(d64.getIdx());

        auto emit_round_to_tmp = [&](const VReg& out_v) {
          if (src_f64) {
            const DReg sn = DRegFor(s.getIdx());
            const DReg dn = DRegFor(out_v.getIdx());
            switch (rmode) {
              case hir::RoundingMode::kToNearest:
                cg.frintn(dn, sn);
                break;
              case hir::RoundingMode::kToZero:
                cg.frintz(dn, sn);
                break;
              case hir::RoundingMode::kToPosInf:
                cg.frintp(dn, sn);
                break;
              case hir::RoundingMode::kToNegInf:
                cg.frintm(dn, sn);
                break;
              case hir::RoundingMode::kDynamic:
                cg.frinti(dn, sn);
                break;
            }
          } else {
            const SReg sn = SRegFor(s.getIdx());
            const SReg dn = SRegFor(out_v.getIdx());
            switch (rmode) {
              case hir::RoundingMode::kToNearest:
                cg.frintn(dn, sn);
                break;
              case hir::RoundingMode::kToZero:
                cg.frintz(dn, sn);
                break;
              case hir::RoundingMode::kToPosInf:
                cg.frintp(dn, sn);
                break;
              case hir::RoundingMode::kToNegInf:
                cg.frintm(dn, sn);
                break;
              case hir::RoundingMode::kDynamic:
                cg.frinti(dn, sn);
                break;
            }
          }
        };

        if (!is_unsigned && saturate && features_.feat_frintts) {
          // Verified 5-instruction FEAT_FRINTTS saturating PowerPC float-to-int lowering:
          //   1. FRINT{32,64}{Z,X} maps NaN, < INT_MIN, and > INT_MAX -> -2^{31,63}.
          //   2. FCVTZS converts exact in-range values and maps -2^{31,63} -> INT_MIN.
          //   3. Positive overflow (src > 0.0 && dst < 0) clamps cleanly to INT_MAX!
          if (src_f64) {
            const DReg sn = DRegFor(s.getIdx());
            const DReg tn = tv_tmp.D();
            if (rmode == hir::RoundingMode::kToZero) {
              if (dst_i64) {
                EmitFrint64z(tn, sn);
              } else {
                EmitFrint32z(tn, sn);
              }
            } else if (rmode == hir::RoundingMode::kDynamic) {
              if (dst_i64) {
                EmitFrint64x(tn, sn);
              } else {
                EmitFrint32x(tn, sn);
              }
            } else {
              emit_round_to_tmp(tv_tmp.V());
              if (dst_i64) {
                EmitFrint64z(tn, tn);
              } else {
                EmitFrint32z(tn, tn);
              }
            }

            if (dst_i64) {
              cg.fcvtzs(d64, tn);
              cg.fcmp(sn, 0.0);
              cg.ccmp(d64, 0U, 0U, GT);
              EmitLoadImm64(cg.x17, 0x7FFFFFFFFFFFFFFFULL);
              cg.csel(d64, cg.x17, d64, LT);
            } else {
              cg.fcvtzs(d32, tn);
              cg.fcmp(sn, 0.0);
              cg.ccmp(d32, 0U, 0U, GT);
              EmitLoadImm32(cg.w17, 0x7FFFFFFFU);
              cg.csel(d32, cg.w17, d32, LT);
            }
          } else {
            const SReg sn = SRegFor(s.getIdx());
            const SReg tn = tv_tmp.S();
            if (rmode == hir::RoundingMode::kToZero) {
              if (dst_i64) {
                EmitFrint64z(tn, sn);
              } else {
                EmitFrint32z(tn, sn);
              }
            } else if (rmode == hir::RoundingMode::kDynamic) {
              if (dst_i64) {
                EmitFrint64x(tn, sn);
              } else {
                EmitFrint32x(tn, sn);
              }
            } else {
              emit_round_to_tmp(tv_tmp.V());
              if (dst_i64) {
                EmitFrint64z(tn, tn);
              } else {
                EmitFrint32z(tn, tn);
              }
            }

            if (dst_i64) {
              cg.fcvtzs(d64, tn);
              cg.fcmp(sn, 0.0);
              cg.ccmp(d64, 0U, 0U, GT);
              EmitLoadImm64(cg.x17, 0x7FFFFFFFFFFFFFFFULL);
              cg.csel(d64, cg.x17, d64, LT);
            } else {
              cg.fcvtzs(d32, tn);
              cg.fcmp(sn, 0.0);
              cg.ccmp(d32, 0U, 0U, GT);
              EmitLoadImm32(cg.w17, 0x7FFFFFFFU);
              cg.csel(d32, cg.w17, d32, LT);
            }
          }
        } else {
          // Unsigned or non-FRINTTS path: round first, convert via FCVTZS/FCVTZU, and fix
          // NaN->INT_MIN if signed + saturate.
          emit_round_to_tmp(tv_tmp.V());
          if (is_unsigned) {
            if (src_f64) {
              if (dst_i64) {
                cg.fcvtzu(d64, tv_tmp.D());
              } else {
                cg.fcvtzu(d32, tv_tmp.D());
              }
            } else {
              if (dst_i64) {
                cg.fcvtzu(d64, tv_tmp.S());
              } else {
                cg.fcvtzu(d32, tv_tmp.S());
              }
            }
          } else {
            if (src_f64) {
              if (dst_i64) {
                cg.fcvtzs(d64, tv_tmp.D());
              } else {
                cg.fcvtzs(d32, tv_tmp.D());
              }
            } else {
              if (dst_i64) {
                cg.fcvtzs(d64, tv_tmp.S());
              } else {
                cg.fcvtzs(d32, tv_tmp.S());
              }
            }
            if (saturate) {
              if (src_f64) {
                cg.fcmp(DRegFor(s.getIdx()), DRegFor(s.getIdx()));
              } else {
                cg.fcmp(SRegFor(s.getIdx()), SRegFor(s.getIdx()));
              }
              if (dst_i64) {
                EmitLoadImm64(cg.x16, 0x8000000000000000ULL);
                cg.csel(d64, cg.x16, d64, VS);
              } else {
                EmitLoadImm32(cg.w16, 0x80000000U);
                cg.csel(d32, cg.w16, d32, VS);
              }
            }
          }
        }

        if (track_sat) {
          // Saturated iff rounded input is NaN or differs from round-tripped converted value.
          ScopedTempVec tv_chk(*this, RegBit(s) | RegBit(tv_tmp.V()), 2U);
          emit_round_to_tmp(tv_tmp.V());
          if (src_f64) {
            if (is_unsigned) {
              if (dst_i64) {
                cg.ucvtf(tv_chk.D(), d64);
              } else {
                cg.ucvtf(tv_chk.D(), d32);
              }
            } else {
              if (dst_i64) {
                cg.scvtf(tv_chk.D(), d64);
              } else {
                cg.scvtf(tv_chk.D(), d32);
              }
            }
            cg.fcmp(tv_tmp.D(), tv_chk.D());
          } else {
            if (is_unsigned) {
              if (dst_i64) {
                cg.ucvtf(tv_chk.S(), d64);
              } else {
                cg.ucvtf(tv_chk.S(), d32);
              }
            } else {
              if (dst_i64) {
                cg.scvtf(tv_chk.S(), d64);
              } else {
                cg.scvtf(tv_chk.S(), d32);
              }
            }
            cg.fcmp(tv_tmp.S(), tv_chk.S());
          }
          cg.cset(cg.w16, NE);
          StoreFlagSlot(dst, cg.w16);
        }

        if (dst_i64) {
          CommitGpr(dst, d64);
        } else {
          MaskSmallInt(cg, dst->type, d32);
          CommitGpr32(dst, d32);
        }
        return true;
      }

      return false;
    }

    case hir::Opcode::kRound: {
      const hir::HIRValue* src = instr->src1.value;
      const hir::HIRValue* dst = instr->dest;
      const auto rmode = static_cast<hir::RoundingMode>(instr->flags & 0x0FU);
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s = LoadVec(src, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s), 1U);
      const VReg d = DestVec(dst, tv1.V());
      if (dst->type == hir::TypeName::kFloat64) {
        const DReg dn = DRegFor(d.getIdx());
        const DReg sn = DRegFor(s.getIdx());
        switch (rmode) {
          case hir::RoundingMode::kToNearest:
            cg.frintn(dn, sn);
            break;
          case hir::RoundingMode::kToZero:
            cg.frintz(dn, sn);
            break;
          case hir::RoundingMode::kToPosInf:
            cg.frintp(dn, sn);
            break;
          case hir::RoundingMode::kToNegInf:
            cg.frintm(dn, sn);
            break;
          case hir::RoundingMode::kDynamic:
            cg.frinti(dn, sn);
            break;
        }
      } else {
        const SReg dn = SRegFor(d.getIdx());
        const SReg sn = SRegFor(s.getIdx());
        switch (rmode) {
          case hir::RoundingMode::kToNearest:
            cg.frintn(dn, sn);
            break;
          case hir::RoundingMode::kToZero:
            cg.frintz(dn, sn);
            break;
          case hir::RoundingMode::kToPosInf:
            cg.frintp(dn, sn);
            break;
          case hir::RoundingMode::kToNegInf:
            cg.frintm(dn, sn);
            break;
          case hir::RoundingMode::kDynamic:
            cg.frinti(dn, sn);
            break;
        }
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kByteSwap: {
      const hir::HIRValue* src = instr->src1.value;
      const hir::HIRValue* dst = instr->dest;
      switch (dst->type) {
        case hir::TypeName::kInt8: {
          const WReg s = LoadGpr32(src, cg.w16);
          CommitGpr32(dst, s);
          break;
        }
        case hir::TypeName::kInt16: {
          const WReg s = LoadGpr32(src, cg.w16);
          const WReg d = DestGpr32(dst, cg.w16);
          cg.rev16(d, s);
          cg.uxth(d, d);
          CommitGpr32(dst, d);
          break;
        }
        case hir::TypeName::kInt32: {
          const WReg s = LoadGpr32(src, cg.w16);
          const WReg d = DestGpr32(dst, cg.w16);
          cg.rev(d, s);
          CommitGpr32(dst, d);
          break;
        }
        case hir::TypeName::kInt64: {
          const XReg s = LoadGpr64(src, cg.x16);
          const XReg d = DestGpr64(dst, cg.x16);
          cg.rev(d, s);
          CommitGpr(dst, d);
          break;
        }
        case hir::TypeName::kVec128: {
          ScopedTempVec tv0(*this, 0U, 0U);
          const VReg s = LoadVec(src, tv0.V());
          ScopedTempVec tv1(*this, RegBit(s), 1U);
          const VReg d = DestVec(dst, tv1.V());
          cg.rev32(d.b16, s.b16);
          CommitVec(dst, d);
          break;
        }
        default:
          return false;
      }
      return true;
    }

    case hir::Opcode::kAdd: {
      const hir::HIRValue* dst = instr->dest;
      const bool track_carry = HasFlagConsumer(dst, hir::Opcode::kDidCarry);
      if (dst->type == hir::TypeName::kInt64) {
        const XReg s1 = LoadGpr64(instr->src1.value, cg.x16);
        const XReg d = DestGpr64(dst, cg.x16);
        if (!track_carry && instr->src2.value->IsConstant()) {
          EmitAddImmSafe(d, s1,
                         static_cast<std::int64_t>(instr->src2.value->ConstantMaskedUint64()));
          CommitGpr(dst, d);
        } else {
          const XReg s2 = LoadGpr64(instr->src2.value, cg.x17);
          if (track_carry) {
            // Commit d BEFORE cset(w16, CS): CommitGpr preserves NZCV flags even on >32 KiB
            // frames, and avoids clobbering spilled d == x16 (C-7).
            cg.adds(d, s1, s2);
            CommitGpr(dst, d);
            cg.cset(cg.w16, CS);
            StoreFlagSlot(dst, cg.w16);
          } else {
            cg.add(d, s1, s2);
            CommitGpr(dst, d);
          }
        }
      } else if (dst->type == hir::TypeName::kInt32) {
        const WReg s1 = LoadGpr32(instr->src1.value, cg.w16);
        const WReg d = DestGpr32(dst, cg.w16);
        if (!track_carry && instr->src2.value->IsConstant()) {
          const auto imm32 = static_cast<std::int32_t>(
              static_cast<std::uint32_t>(instr->src2.value->ConstantMaskedUint64()));
          EmitAddImmSafe(d, s1, static_cast<std::int64_t>(imm32));
          CommitGpr32(dst, d);
        } else {
          const WReg s2 = LoadGpr32(instr->src2.value, cg.w17);
          if (track_carry) {
            cg.adds(d, s1, s2);
            CommitGpr32(dst, d);
            cg.cset(cg.w16, CS);
            StoreFlagSlot(dst, cg.w16);
          } else {
            cg.add(d, s1, s2);
            CommitGpr32(dst, d);
          }
        }
      } else {
        const WReg s1 = LoadGpr32(instr->src1.value, cg.w16);
        const WReg s2 = LoadGpr32(instr->src2.value, cg.w17);
        ZeroExtendSmallIntTo32(cg, dst->type, cg.w16, s1);
        ZeroExtendSmallIntTo32(cg, dst->type, cg.w17, s2);
        const WReg d = DestGpr32(dst, cg.w16);
        cg.add(d, cg.w16, cg.w17);
        if (track_carry) {
          ScopedTempGpr t_carry(*this, RegBit(d), 0U);
          const std::uint32_t shift = hir::TypeBitSize(dst->type);
          cg.lsr(t_carry.W(), d, shift);
          cg.and_(t_carry.W(), t_carry.W(), 1U);
          MaskSmallInt(cg, dst->type, d);
          CommitGpr32(dst, d);
          StoreFlagSlot(dst, t_carry.W());
        } else {
          MaskSmallInt(cg, dst->type, d);
          CommitGpr32(dst, d);
        }
      }
      return true;
    }

    case hir::Opcode::kAddWithCarry: {
      const hir::HIRValue* dst = instr->dest;
      const bool track_carry = HasFlagConsumer(dst, hir::Opcode::kDidCarry);
      if (dst->type == hir::TypeName::kInt64) {
        const XReg s1 = LoadGpr64(instr->src1.value, cg.x16);
        const XReg s2 = LoadGpr64(instr->src2.value, cg.x17);
        ScopedTempGpr tg(*this, RegBit(s1) | RegBit(s2), 0U);
        const WReg c = LoadGpr32(instr->src3.value, tg.W());
        const XReg d = DestGpr64(dst, cg.x16);
        cg.cmp(c, 1U);  // Sets C=1 iff c >= 1 (i.e. carry_in != 0)
        cg.adcs(d, s1, s2);
        CommitGpr(dst, d);
        if (track_carry) {
          cg.cset(cg.w16, CS);
          StoreFlagSlot(dst, cg.w16);
        }
      } else if (dst->type == hir::TypeName::kInt32) {
        const WReg s1 = LoadGpr32(instr->src1.value, cg.w16);
        const WReg s2 = LoadGpr32(instr->src2.value, cg.w17);
        ScopedTempGpr tg(*this, RegBit(s1) | RegBit(s2), 0U);
        const WReg c = LoadGpr32(instr->src3.value, tg.W());
        const WReg d = DestGpr32(dst, cg.w16);
        cg.cmp(c, 1U);
        cg.adcs(d, s1, s2);
        CommitGpr32(dst, d);
        if (track_carry) {
          cg.cset(cg.w16, CS);
          StoreFlagSlot(dst, cg.w16);
        }
      } else {
        const WReg s1 = LoadGpr32(instr->src1.value, cg.w16);
        const WReg s2 = LoadGpr32(instr->src2.value, cg.w17);
        ZeroExtendSmallIntTo32(cg, dst->type, cg.w16, s1);
        ZeroExtendSmallIntTo32(cg, dst->type, cg.w17, s2);
        ScopedTempGpr tg(*this, 0U, 0U);
        const WReg c = LoadGpr32(instr->src3.value, tg.W());
        const WReg d = DestGpr32(dst, cg.w16);
        cg.cmp(c, 0U);
        cg.cset(tg.W(), NE);
        cg.add(d, cg.w16, cg.w17);
        cg.add(d, d, tg.W());
        if (track_carry) {
          cg.lsr(tg.W(), d, hir::TypeBitSize(dst->type));
          cg.and_(tg.W(), tg.W(), 1U);
          MaskSmallInt(cg, dst->type, d);
          CommitGpr32(dst, d);
          StoreFlagSlot(dst, tg.W());
        } else {
          MaskSmallInt(cg, dst->type, d);
          CommitGpr32(dst, d);
        }
      }
      return true;
    }

    case hir::Opcode::kSub: {
      const hir::HIRValue* dst = instr->dest;
      const bool track_carry = HasFlagConsumer(dst, hir::Opcode::kDidCarry);
      if (dst->type == hir::TypeName::kInt64) {
        const XReg s1 = LoadGpr64(instr->src1.value, cg.x16);
        const XReg d = DestGpr64(dst, cg.x16);
        if (!track_carry && instr->src2.value->IsConstant()) {
          EmitSubImmSafe(d, s1,
                         static_cast<std::int64_t>(instr->src2.value->ConstantMaskedUint64()));
          CommitGpr(dst, d);
        } else {
          const XReg s2 = LoadGpr64(instr->src2.value, cg.x17);
          if (track_carry) {
            cg.subs(d, s1, s2);  // C=1 iff s1 >= s2 (no borrow, matches PowerPC subfc!)
            CommitGpr(dst, d);
            cg.cset(cg.w16, CS);
            StoreFlagSlot(dst, cg.w16);
          } else {
            cg.sub(d, s1, s2);
            CommitGpr(dst, d);
          }
        }
      } else if (dst->type == hir::TypeName::kInt32) {
        const WReg s1 = LoadGpr32(instr->src1.value, cg.w16);
        const WReg d = DestGpr32(dst, cg.w16);
        if (!track_carry && instr->src2.value->IsConstant()) {
          const auto imm32 = static_cast<std::int32_t>(
              static_cast<std::uint32_t>(instr->src2.value->ConstantMaskedUint64()));
          EmitSubImmSafe(d, s1, static_cast<std::int64_t>(imm32));
          CommitGpr32(dst, d);
        } else {
          const WReg s2 = LoadGpr32(instr->src2.value, cg.w17);
          if (track_carry) {
            cg.subs(d, s1, s2);
            CommitGpr32(dst, d);
            cg.cset(cg.w16, CS);
            StoreFlagSlot(dst, cg.w16);
          } else {
            cg.sub(d, s1, s2);
            CommitGpr32(dst, d);
          }
        }
      } else {
        const WReg s1 = LoadGpr32(instr->src1.value, cg.w16);
        const WReg s2 = LoadGpr32(instr->src2.value, cg.w17);
        ZeroExtendSmallIntTo32(cg, dst->type, cg.w16, s1);
        ZeroExtendSmallIntTo32(cg, dst->type, cg.w17, s2);
        const WReg d = DestGpr32(dst, cg.w16);
        cg.subs(d, cg.w16, cg.w17);
        MaskSmallInt(cg, dst->type, d);
        CommitGpr32(dst, d);
        if (track_carry) {
          cg.cset(cg.w16, CS);
          StoreFlagSlot(dst, cg.w16);
        }
      }
      return true;
    }

    case hir::Opcode::kMul: {
      const hir::HIRValue* dst = instr->dest;
      if (dst->type == hir::TypeName::kInt64) {
        const XReg s1 = LoadGpr64(instr->src1.value, cg.x16);
        const XReg s2 = LoadGpr64(instr->src2.value, cg.x17);
        const XReg d = DestGpr64(dst, cg.x16);
        cg.mul(d, s1, s2);
        CommitGpr(dst, d);
      } else {
        const WReg s1 = LoadGpr32(instr->src1.value, cg.w16);
        const WReg s2 = LoadGpr32(instr->src2.value, cg.w17);
        const WReg d = DestGpr32(dst, cg.w16);
        cg.mul(d, s1, s2);
        MaskSmallInt(cg, dst->type, d);
        CommitGpr32(dst, d);
      }
      return true;
    }

    case hir::Opcode::kMulHi: {
      const hir::HIRValue* dst = instr->dest;
      const bool is_u =
          hir::HasArithFlag(static_cast<hir::ArithFlags>(instr->flags), hir::ArithFlags::kUnsigned);
      if (dst->type == hir::TypeName::kInt64) {
        const XReg s1 = LoadGpr64(instr->src1.value, cg.x16);
        const XReg s2 = LoadGpr64(instr->src2.value, cg.x17);
        const XReg d = DestGpr64(dst, cg.x16);
        if (is_u) {
          cg.umulh(d, s1, s2);
        } else {
          cg.smulh(d, s1, s2);
        }
        CommitGpr(dst, d);
      } else if (dst->type == hir::TypeName::kInt32) {
        const WReg s1 = LoadGpr32(instr->src1.value, cg.w16);
        const WReg s2 = LoadGpr32(instr->src2.value, cg.w17);
        const XReg d64 = DestGpr64(dst, cg.x16);
        if (is_u) {
          cg.umull(d64, s1, s2);
        } else {
          cg.smull(d64, s1, s2);
        }
        cg.lsr(d64, d64, 32U);
        CommitGpr32(dst, WRegFor(d64.getIdx()));
      } else {
        const WReg s1 = LoadGpr32(instr->src1.value, cg.w16);
        const WReg s2 = LoadGpr32(instr->src2.value, cg.w17);
        if (is_u) {
          ZeroExtendSmallIntTo32(cg, dst->type, cg.w16, s1);
          ZeroExtendSmallIntTo32(cg, dst->type, cg.w17, s2);
        } else {
          SignExtendSmallIntTo32(cg, dst->type, cg.w16, s1);
          SignExtendSmallIntTo32(cg, dst->type, cg.w17, s2);
        }
        const WReg d = DestGpr32(dst, cg.w16);
        cg.mul(d, cg.w16, cg.w17);
        cg.lsr(d, d, hir::TypeBitSize(dst->type));
        MaskSmallInt(cg, dst->type, d);
        CommitGpr32(dst, d);
      }
      return true;
    }

    case hir::Opcode::kDiv: {
      const hir::HIRValue* dst = instr->dest;
      const bool is_u =
          hir::HasArithFlag(static_cast<hir::ArithFlags>(instr->flags), hir::ArithFlags::kUnsigned);
      if (dst->type == hir::TypeName::kInt64) {
        const XReg s1 = LoadGpr64(instr->src1.value, cg.x16);
        const XReg s2 = LoadGpr64(instr->src2.value, cg.x17);
        const XReg d = DestGpr64(dst, cg.x16);
        if (is_u) {
          cg.udiv(d, s1, s2);
        } else {
          cg.sdiv(d, s1, s2);
        }
        CommitGpr(dst, d);
      } else {
        WReg s1 = LoadGpr32(instr->src1.value, cg.w16);
        WReg s2 = LoadGpr32(instr->src2.value, cg.w17);
        if (dst->type == hir::TypeName::kInt8 || dst->type == hir::TypeName::kInt16) {
          if (is_u) {
            ZeroExtendSmallIntTo32(cg, dst->type, cg.w16, s1);
            ZeroExtendSmallIntTo32(cg, dst->type, cg.w17, s2);
          } else {
            SignExtendSmallIntTo32(cg, dst->type, cg.w16, s1);
            SignExtendSmallIntTo32(cg, dst->type, cg.w17, s2);
          }
          s1 = cg.w16;
          s2 = cg.w17;
        }
        const WReg d = DestGpr32(dst, cg.w16);
        if (is_u) {
          cg.udiv(d, s1, s2);
        } else {
          cg.sdiv(d, s1, s2);
        }
        MaskSmallInt(cg, dst->type, d);
        CommitGpr32(dst, d);
      }
      return true;
    }

    case hir::Opcode::kNeg: {
      const hir::HIRValue* dst = instr->dest;
      if (dst->type == hir::TypeName::kInt64) {
        const XReg s = LoadGpr64(instr->src1.value, cg.x16);
        const XReg d = DestGpr64(dst, cg.x16);
        cg.neg(d, s);
        CommitGpr(dst, d);
      } else {
        const WReg s = LoadGpr32(instr->src1.value, cg.w16);
        const WReg d = DestGpr32(dst, cg.w16);
        cg.neg(d, s);
        MaskSmallInt(cg, dst->type, d);
        CommitGpr32(dst, d);
      }
      return true;
    }

    case hir::Opcode::kAbs: {
      const hir::HIRValue* dst = instr->dest;
      if (dst->type == hir::TypeName::kInt64) {
        const XReg s = LoadGpr64(instr->src1.value, cg.x16);
        const XReg d = DestGpr64(dst, cg.x16);
        if (features_.feat_cssc) {
          EmitCsscAbs(d, s);
        } else {
          cg.cmp(s, 0U);
          cg.cneg(d, s, LT);
        }
        CommitGpr(dst, d);
      } else {
        WReg s = LoadGpr32(instr->src1.value, cg.w16);
        if (dst->type == hir::TypeName::kInt8 || dst->type == hir::TypeName::kInt16) {
          SignExtendSmallIntTo32(cg, dst->type, cg.w16, s);
          s = cg.w16;
        }
        const WReg d = DestGpr32(dst, cg.w16);
        if (features_.feat_cssc) {
          EmitCsscAbs(d, s);
        } else {
          cg.cmp(s, 0U);
          cg.cneg(d, s, LT);
        }
        MaskSmallInt(cg, dst->type, d);
        CommitGpr32(dst, d);
      }
      return true;
    }

    case hir::Opcode::kAnd:
    case hir::Opcode::kOr:
    case hir::Opcode::kXor: {
      const hir::HIRValue* dst = instr->dest;
      if (dst->type == hir::TypeName::kInt64) {
        const XReg s1 = LoadGpr64(instr->src1.value, cg.x16);
        const XReg d = DestGpr64(dst, cg.x16);
        if (instr->src2.value->IsConstant()) {
          const std::uint64_t imm = instr->src2.value->ConstantMaskedUint64();
          if (op == hir::Opcode::kAnd) {
            EmitAndImmSafe(d, s1, imm);
          } else if (op == hir::Opcode::kOr) {
            EmitOrrImmSafe(d, s1, imm);
          } else {
            EmitEorImmSafe(d, s1, imm);
          }
        } else {
          const XReg s2 = LoadGpr64(instr->src2.value, cg.x17);
          if (op == hir::Opcode::kAnd) {
            cg.and_(d, s1, s2);
          } else if (op == hir::Opcode::kOr) {
            cg.orr(d, s1, s2);
          } else {
            cg.eor(d, s1, s2);
          }
        }
        CommitGpr(dst, d);
      } else {
        const WReg s1 = LoadGpr32(instr->src1.value, cg.w16);
        const WReg d = DestGpr32(dst, cg.w16);
        if (instr->src2.value->IsConstant()) {
          const auto imm = static_cast<std::uint32_t>(instr->src2.value->ConstantMaskedUint64());
          if (op == hir::Opcode::kAnd) {
            EmitAndImmSafe(d, s1, imm);
          } else if (op == hir::Opcode::kOr) {
            EmitOrrImmSafe(d, s1, imm);
          } else {
            EmitEorImmSafe(d, s1, imm);
          }
        } else {
          const WReg s2 = LoadGpr32(instr->src2.value, cg.w17);
          if (op == hir::Opcode::kAnd) {
            cg.and_(d, s1, s2);
          } else if (op == hir::Opcode::kOr) {
            cg.orr(d, s1, s2);
          } else {
            cg.eor(d, s1, s2);
          }
        }
        MaskSmallInt(cg, dst->type, d);
        CommitGpr32(dst, d);
      }
      return true;
    }

    case hir::Opcode::kNot: {
      const hir::HIRValue* dst = instr->dest;
      if (dst->type == hir::TypeName::kInt64) {
        const XReg s = LoadGpr64(instr->src1.value, cg.x16);
        const XReg d = DestGpr64(dst, cg.x16);
        cg.mvn(d, s);
        CommitGpr(dst, d);
      } else {
        const WReg s = LoadGpr32(instr->src1.value, cg.w16);
        const WReg d = DestGpr32(dst, cg.w16);
        cg.mvn(d, s);
        MaskSmallInt(cg, dst->type, d);
        CommitGpr32(dst, d);
      }
      return true;
    }

    case hir::Opcode::kShl:
    case hir::Opcode::kShr:
    case hir::Opcode::kSha: {
      const hir::HIRValue* dst = instr->dest;
      const hir::HIRValue* sh_val = instr->src2.value;
      const std::uint32_t bits = hir::TypeBitSize(dst->type);

      if (dst->type == hir::TypeName::kInt64) {
        const XReg s1 = LoadGpr64(instr->src1.value, cg.x16);
        const XReg d = DestGpr64(dst, cg.x16);
        if (sh_val->IsConstant()) {
          const std::uint64_t sh = sh_val->ConstantMaskedUint64();
          if (sh >= 64U) {
            if (op == hir::Opcode::kSha) {
              cg.asr(d, s1, 63U);
            } else {
              cg.movz(d, 0U);
            }
          } else if (sh == 0U) {
            if (d.getIdx() != s1.getIdx()) {
              cg.mov(d, s1);
            }
          } else if (op == hir::Opcode::kShl) {
            cg.lsl(d, s1, static_cast<std::uint32_t>(sh));
          } else if (op == hir::Opcode::kShr) {
            cg.lsr(d, s1, static_cast<std::uint32_t>(sh));
          } else {
            cg.asr(d, s1, static_cast<std::uint32_t>(sh));
          }
        } else {
          const XReg s2 = LoadGpr64(sh_val, cg.x17);
          if (op == hir::Opcode::kSha) {
            ScopedTempGpr tg(*this, RegBit(s1) | RegBit(s2) | RegBit(d), 0U);
            cg.mov(tg.X(), 63U);
            cg.cmp(s2, 64U);
            cg.csel(tg.X(), tg.X(), s2, HS);
            cg.asrv(d, s1, tg.X());
          } else {
            ScopedTempGpr tg(*this, RegBit(s1) | RegBit(s2) | RegBit(d), 0U);
            if (op == hir::Opcode::kShl) {
              cg.lslv(tg.X(), s1, s2);
            } else {
              cg.lsrv(tg.X(), s1, s2);
            }
            cg.cmp(s2, 64U);
            cg.csel(d, cg.xzr, tg.X(), HS);
          }
        }
        CommitGpr(dst, d);
      } else {
        WReg s1 = LoadGpr32(instr->src1.value, cg.w16);
        if (dst->type == hir::TypeName::kInt8 || dst->type == hir::TypeName::kInt16) {
          if (op == hir::Opcode::kSha) {
            SignExtendSmallIntTo32(cg, dst->type, cg.w16, s1);
          } else {
            ZeroExtendSmallIntTo32(cg, dst->type, cg.w16, s1);
          }
          s1 = cg.w16;
        }
        const WReg d = DestGpr32(dst, cg.w16);
        if (sh_val->IsConstant()) {
          const std::uint64_t sh = sh_val->ConstantMaskedUint64();
          if (sh >= bits) {
            if (op == hir::Opcode::kSha) {
              cg.asr(d, s1, bits - 1U);
            } else {
              cg.movz(d, 0U);
            }
          } else if (sh == 0U) {
            if (d.getIdx() != s1.getIdx()) {
              cg.mov(d, s1);
            }
          } else if (op == hir::Opcode::kShl) {
            cg.lsl(d, s1, static_cast<std::uint32_t>(sh));
          } else if (op == hir::Opcode::kShr) {
            cg.lsr(d, s1, static_cast<std::uint32_t>(sh));
          } else {
            cg.asr(d, s1, static_cast<std::uint32_t>(sh));
          }
        } else {
          const WReg s2 = LoadGpr32(sh_val, cg.w17);
          if (op == hir::Opcode::kSha) {
            ScopedTempGpr tg(*this, RegBit(s1) | RegBit(s2) | RegBit(d), 0U);
            cg.mov(tg.W(), bits - 1U);
            cg.cmp(s2, bits);
            cg.csel(tg.W(), tg.W(), s2, HS);
            cg.asrv(d, s1, tg.W());
          } else {
            ScopedTempGpr tg(*this, RegBit(s1) | RegBit(s2) | RegBit(d), 0U);
            if (op == hir::Opcode::kShl) {
              cg.lslv(tg.W(), s1, s2);
            } else {
              cg.lsrv(tg.W(), s1, s2);
            }
            cg.cmp(s2, bits);
            cg.csel(d, cg.wzr, tg.W(), HS);
          }
        }
        MaskSmallInt(cg, dst->type, d);
        CommitGpr32(dst, d);
      }
      return true;
    }

    case hir::Opcode::kRotateLeft: {
      const hir::HIRValue* dst = instr->dest;
      const hir::HIRValue* sh_val = instr->src2.value;
      const std::uint32_t bits = hir::TypeBitSize(dst->type);

      if (dst->type == hir::TypeName::kInt64) {
        const XReg s1 = LoadGpr64(instr->src1.value, cg.x16);
        const XReg d = DestGpr64(dst, cg.x16);
        if (sh_val->IsConstant()) {
          const auto rot = static_cast<std::uint32_t>(sh_val->ConstantMaskedUint64() & 63U);
          if (rot == 0U) {
            if (d.getIdx() != s1.getIdx()) {
              cg.mov(d, s1);
            }
          } else {
            cg.ror(d, s1, 64U - rot);
          }
        } else {
          const XReg s2 = LoadGpr64(sh_val, cg.x17);
          cg.neg(cg.x17, s2);  // ARM64 rorv masks mod 64, so (-s) & 63 == (64 - s) & 63!
          cg.rorv(d, s1, cg.x17);
        }
        CommitGpr(dst, d);
      } else if (dst->type == hir::TypeName::kInt32) {
        const WReg s1 = LoadGpr32(instr->src1.value, cg.w16);
        const WReg d = DestGpr32(dst, cg.w16);
        if (sh_val->IsConstant()) {
          const auto rot = static_cast<std::uint32_t>(sh_val->ConstantMaskedUint64() & 31U);
          if (rot == 0U) {
            if (d.getIdx() != s1.getIdx()) {
              cg.mov(d, s1);
            }
          } else {
            cg.ror(d, s1, 32U - rot);
          }
        } else {
          const WReg s2 = LoadGpr32(sh_val, cg.w17);
          cg.neg(cg.w17, s2);
          cg.rorv(d, s1, cg.w17);
        }
        CommitGpr32(dst, d);
      } else {
        // Spill-safe 8/16-bit rotate left: never clobber s1 in w16 when dst is spilled (C-7).
        const WReg s1 = LoadGpr32(instr->src1.value, cg.w16);
        ZeroExtendSmallIntTo32(cg, dst->type, cg.w16, s1);
        const WReg s2 = LoadGpr32(sh_val, cg.w17);
        ScopedTempGpr tg(*this, 0U, 0U);
        ScopedTempGpr t_sh(*this, RegBit(tg.W()), 1U);
        const WReg d = DestGpr32(dst, cg.w16);
        cg.and_(t_sh.W(), s2, bits - 1U);
        cg.lslv(tg.W(), cg.w16, t_sh.W());
        cg.mov(cg.w17, bits);
        cg.sub(cg.w17, cg.w17, t_sh.W());
        cg.lsrv(cg.w17, cg.w16, cg.w17);
        cg.orr(d, tg.W(), cg.w17);
        MaskSmallInt(cg, dst->type, d);
        CommitGpr32(dst, d);
      }
      return true;
    }

    case hir::Opcode::kCountLeadingZeros: {
      const hir::HIRValue* dst = instr->dest;
      if (dst->type == hir::TypeName::kInt64) {
        const XReg s = LoadGpr64(instr->src1.value, cg.x16);
        const XReg d = DestGpr64(dst, cg.x16);
        cg.clz(d, s);
        CommitGpr(dst, d);
      } else if (dst->type == hir::TypeName::kInt32) {
        const WReg s = LoadGpr32(instr->src1.value, cg.w16);
        const WReg d = DestGpr32(dst, cg.w16);
        cg.clz(d, s);
        CommitGpr32(dst, d);
      } else if (dst->type == hir::TypeName::kInt16) {
        const WReg s = LoadGpr32(instr->src1.value, cg.w16);
        const WReg d = DestGpr32(dst, cg.w16);
        cg.lsl(cg.w16, s, 16U);
        cg.orr(cg.w16, cg.w16, 0xFFFFU);
        cg.clz(d, cg.w16);
        CommitGpr32(dst, d);
      } else {
        const WReg s = LoadGpr32(instr->src1.value, cg.w16);
        const WReg d = DestGpr32(dst, cg.w16);
        cg.lsl(cg.w16, s, 24U);
        cg.orr(cg.w16, cg.w16, 0x00FFFFFFU);
        cg.clz(d, cg.w16);
        CommitGpr32(dst, d);
      }
      return true;
    }

    case hir::Opcode::kPopCount: {
      const hir::HIRValue* dst = instr->dest;
      if (features_.feat_cssc) {
        // Apple Silicon M4/M5/M6 FEAT_CSSC single-instruction scalar CNT!
        if (dst->type == hir::TypeName::kInt64) {
          const XReg s = LoadGpr64(instr->src1.value, cg.x16);
          const XReg d = DestGpr64(dst, cg.x16);
          EmitCsscCnt(d, s);
          CommitGpr(dst, d);
        } else {
          WReg s = LoadGpr32(instr->src1.value, cg.w16);
          if (dst->type == hir::TypeName::kInt8 || dst->type == hir::TypeName::kInt16) {
            ZeroExtendSmallIntTo32(cg, dst->type, cg.w16, s);
            s = cg.w16;
          }
          const WReg d = DestGpr32(dst, cg.w16);
          EmitCsscCnt(d, s);
          CommitGpr32(dst, d);
        }
      } else {
        // Clean baseline Apple9 (M3) fallback via NEON CNT + ADDV (zero CSSC required).
        ScopedTempVec tv(*this, 0U, 0U);
        if (dst->type == hir::TypeName::kInt64) {
          const XReg s = LoadGpr64(instr->src1.value, cg.x16);
          const XReg d = DestGpr64(dst, cg.x16);
          cg.fmov(tv.D(), s);
          cg.cnt(tv.V().b8, tv.V().b8);
          cg.addv(BReg(tv.Idx()), tv.V().b8);
          cg.umov(WRegFor(d.getIdx()), tv.V().b[0]);
          CommitGpr(dst, d);
        } else {
          WReg s = LoadGpr32(instr->src1.value, cg.w16);
          if (dst->type == hir::TypeName::kInt8 || dst->type == hir::TypeName::kInt16) {
            ZeroExtendSmallIntTo32(cg, dst->type, cg.w16, s);
            s = cg.w16;
          } else {
            cg.mov(cg.w16, s);  // Zero-extend to 64 bits in x16!
            s = cg.w16;
          }
          const WReg d = DestGpr32(dst, cg.w16);
          cg.fmov(tv.D(), XRegFor(s.getIdx()));
          cg.cnt(tv.V().b8, tv.V().b8);
          cg.addv(BReg(tv.Idx()), tv.V().b8);
          cg.umov(d, tv.V().b[0]);
          CommitGpr32(dst, d);
        }
      }
      return true;
    }

    case hir::Opcode::kSelect: {
      const hir::HIRValue* cond = instr->src1.value;
      const hir::HIRValue* tval = instr->src2.value;
      const hir::HIRValue* fval = instr->src3.value;
      const hir::HIRValue* dst = instr->dest;

      if (hir::IsIntegerType(dst->type)) {
        // CPU-OPT-11: Lower integer min/max Select(Compare*, a, b) to single-cycle FEAT_CSSC
        // SMIN/SMAX/UMIN/UMAX (no flags, no CSEL, and elides single-use Compare*!).
        if (features_.feat_cssc) {
          const SelectMinMaxMatch mm = MatchSelectMinMax(instr);
          if (mm.kind != SelectMinMaxKind::kNone) {
            if (dst->type == hir::TypeName::kInt64) {
              const XReg vt = LoadGpr64(tval, cg.x16);
              const XReg vf = LoadGpr64(fval, cg.x17);
              const XReg d = DestGpr64(dst, cg.x16);
              switch (mm.kind) {
                case SelectMinMaxKind::kSmin:
                  EmitCsscSmin(d, vt, vf);
                  break;
                case SelectMinMaxKind::kSmax:
                  EmitCsscSmax(d, vt, vf);
                  break;
                case SelectMinMaxKind::kUmin:
                  EmitCsscUmin(d, vt, vf);
                  break;
                case SelectMinMaxKind::kUmax:
                  EmitCsscUmax(d, vt, vf);
                  break;
                case SelectMinMaxKind::kNone:
                  break;
              }
              CommitGpr(dst, d);
              return true;
            }
            WReg vt = LoadGpr32(tval, cg.w16);
            WReg vf = LoadGpr32(fval, cg.w17);
            if (dst->type == hir::TypeName::kInt8 || dst->type == hir::TypeName::kInt16) {
              const bool is_signed =
                  (mm.kind == SelectMinMaxKind::kSmin || mm.kind == SelectMinMaxKind::kSmax);
              if (is_signed) {
                SignExtendSmallIntTo32(cg, dst->type, cg.w16, vt);
                SignExtendSmallIntTo32(cg, dst->type, cg.w17, vf);
              } else {
                ZeroExtendSmallIntTo32(cg, dst->type, cg.w16, vt);
                ZeroExtendSmallIntTo32(cg, dst->type, cg.w17, vf);
              }
              vt = cg.w16;
              vf = cg.w17;
            }
            const WReg d = DestGpr32(dst, cg.w16);
            switch (mm.kind) {
              case SelectMinMaxKind::kSmin:
                EmitCsscSmin(d, vt, vf);
                break;
              case SelectMinMaxKind::kSmax:
                EmitCsscSmax(d, vt, vf);
                break;
              case SelectMinMaxKind::kUmin:
                EmitCsscUmin(d, vt, vf);
                break;
              case SelectMinMaxKind::kUmax:
                EmitCsscUmax(d, vt, vf);
                break;
              case SelectMinMaxKind::kNone:
                break;
            }
            MaskSmallInt(cg, dst->type, d);
            CommitGpr32(dst, d);
            return true;
          }
        }
        if (dst->type == hir::TypeName::kInt64) {
          const XReg vt = LoadGpr64(tval, cg.x16);
          const XReg vf = LoadGpr64(fval, cg.x17);
          ScopedTempGpr tg(*this, RegBit(vt) | RegBit(vf), 0U);
          if (cond->type == hir::TypeName::kInt64) {
            const XReg vc = LoadGpr64(cond, tg.X());
            cg.cmp(vc, 0U);
          } else {
            const WReg vc = LoadGpr32(cond, tg.W());
            cg.cmp(vc, 0U);
          }
          const XReg d = DestGpr64(dst, cg.x16);
          cg.csel(d, vt, vf, NE);
          CommitGpr(dst, d);
        } else {
          const WReg vt = LoadGpr32(tval, cg.w16);
          const WReg vf = LoadGpr32(fval, cg.w17);
          ScopedTempGpr tg(*this, RegBit(vt) | RegBit(vf), 0U);
          if (cond->type == hir::TypeName::kInt64) {
            const XReg vc = LoadGpr64(cond, tg.X());
            cg.cmp(vc, 0U);
          } else {
            const WReg vc = LoadGpr32(cond, tg.W());
            cg.cmp(vc, 0U);
          }
          const WReg d = DestGpr32(dst, cg.w16);
          cg.csel(d, vt, vf, NE);
          CommitGpr32(dst, d);
        }
      } else if (hir::IsFloatType(dst->type)) {
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg vt = LoadVec(tval, tv0.V());
        ScopedTempVec tv1(*this, RegBit(vt), 1U);
        const VReg vf = LoadVec(fval, tv1.V());
        if (cond->type == hir::TypeName::kInt64) {
          const XReg vc = LoadGpr64(cond, cg.x16);
          cg.cmp(vc, 0U);
        } else {
          const WReg vc = LoadGpr32(cond, cg.w16);
          cg.cmp(vc, 0U);
        }
        ScopedTempVec tv2(*this, RegBit(vt) | RegBit(vf), 2U);
        const VReg d = DestVec(dst, tv2.V());
        if (dst->type == hir::TypeName::kFloat64) {
          cg.fcsel(DRegFor(d.getIdx()), DRegFor(vt.getIdx()), DRegFor(vf.getIdx()), NE);
        } else {
          cg.fcsel(SRegFor(d.getIdx()), SRegFor(vt.getIdx()), SRegFor(vf.getIdx()), NE);
        }
        CommitVec(dst, d);
      } else {
        // Vec128 scalar boolean select: broadcast 0 or ~0 mask and use NEON BSL.
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg vt = LoadVec(tval, tv0.V());
        ScopedTempVec tv1(*this, RegBit(vt), 1U);
        const VReg vf = LoadVec(fval, tv1.V());
        ScopedTempVec tv_mask(*this, RegBit(vt) | RegBit(vf), 2U);
        if (cond->type == hir::TypeName::kInt64) {
          const XReg vc = LoadGpr64(cond, cg.x16);
          cg.cmp(vc, 0U);
        } else {
          const WReg vc = LoadGpr32(cond, cg.w16);
          cg.cmp(vc, 0U);
        }
        cg.csetm(cg.w16, NE);
        cg.dup(tv_mask.V().s4, cg.w16);
        cg.bsl(tv_mask.V().b16, vt.b16, vf.b16);
        CommitVec(dst, tv_mask.V());
      }
      return true;
    }

    case hir::Opcode::kCompareEq:
    case hir::Opcode::kCompareNe:
    case hir::Opcode::kCompareSlt:
    case hir::Opcode::kCompareSle:
    case hir::Opcode::kCompareSgt:
    case hir::Opcode::kCompareSge:
    case hir::Opcode::kCompareUlt:
    case hir::Opcode::kCompareUle:
    case hir::Opcode::kCompareUgt:
    case hir::Opcode::kCompareUge: {
      const hir::HIRValue* lhs = instr->src1.value;
      const hir::HIRValue* rhs = instr->src2.value;
      const hir::HIRValue* dst = instr->dest;
      const Cond cc = CompareOpcodeToCond(op);
      const WReg d = DestGpr32(dst, cg.w16);
      if (lhs->type == hir::TypeName::kInt64) {
        const XReg s1 = LoadGpr64(lhs, cg.x16);
        const XReg s2 = LoadGpr64(rhs, cg.x17);
        cg.cmp(s1, s2);
      } else if (lhs->type == hir::TypeName::kInt32) {
        const WReg s1 = LoadGpr32(lhs, cg.w16);
        const WReg s2 = LoadGpr32(rhs, cg.w17);
        cg.cmp(s1, s2);
      } else {
        const WReg s1 = LoadGpr32(lhs, cg.w16);
        const WReg s2 = LoadGpr32(rhs, cg.w17);
        if (IsSignedCompare(op)) {
          SignExtendSmallIntTo32(cg, lhs->type, cg.w16, s1);
          SignExtendSmallIntTo32(cg, rhs->type, cg.w17, s2);
        } else {
          ZeroExtendSmallIntTo32(cg, lhs->type, cg.w16, s1);
          ZeroExtendSmallIntTo32(cg, rhs->type, cg.w17, s2);
        }
        cg.cmp(cg.w16, cg.w17);
      }
      cg.cset(d, cc);
      CommitGpr32(dst, d);
      return true;
    }

    case hir::Opcode::kDidCarry:
    case hir::Opcode::kDidSaturate: {
      const WReg d = DestGpr32(instr->dest, cg.w16);
      LoadFlagSlot(instr->src1.value, d);
      CommitGpr32(instr->dest, d);
      return true;
    }

    case hir::Opcode::kExtractBit: {
      const hir::HIRValue* val = instr->src1.value;
      const hir::HIRValue* idx = instr->src2.value;
      const hir::HIRValue* dst = instr->dest;
      const std::uint32_t src_bits = hir::TypeBitSize(val->type);
      const WReg d = DestGpr32(dst, cg.w16);

      // CPU-OPT-5: Constant bit index lowers directly to 1 single ARM64 UBFX instruction!
      if (idx->IsConstant()) {
        const std::uint64_t bit = idx->ConstantMaskedUint64();
        if (bit >= src_bits) {
          cg.movz(d, 0U);
        } else if (val->type == hir::TypeName::kInt64) {
          const XReg s1 = LoadGpr64(val, cg.x16);
          cg.ubfx(XRegFor(d.getIdx()), s1, static_cast<std::uint32_t>(bit), 1U);
        } else {
          const WReg s1 = LoadGpr32(val, cg.w16);
          cg.ubfx(d, s1, static_cast<std::uint32_t>(bit), 1U);
        }
        CommitGpr32(dst, d);
        return true;
      }

      if (val->type == hir::TypeName::kInt64) {
        const XReg s1 = LoadGpr64(val, cg.x16);
        const XReg s2 = LoadGpr64(idx, cg.x17);
        ScopedTempGpr tg(*this, RegBit(s1) | RegBit(s2) | RegBit(d), 0U);
        cg.lsrv(tg.X(), s1, s2);
        cg.and_(tg.W(), tg.W(), 1U);
        cg.cmp(s2, src_bits);
        cg.csel(d, cg.wzr, tg.W(), HS);
      } else {
        const WReg s1 = LoadGpr32(val, cg.w16);
        const WReg s2 = LoadGpr32(idx, cg.w17);
        ScopedTempGpr tg(*this, RegBit(s1) | RegBit(s2) | RegBit(d), 0U);
        cg.lsrv(tg.W(), s1, s2);
        cg.and_(tg.W(), tg.W(), 1U);
        cg.cmp(s2, src_bits);
        cg.csel(d, cg.wzr, tg.W(), HS);
      }
      CommitGpr32(dst, d);
      return true;
    }

    case hir::Opcode::kSetBit: {
      const hir::HIRValue* val = instr->src1.value;
      const hir::HIRValue* idx = instr->src2.value;
      const hir::HIRValue* bit = instr->src3.value;
      const hir::HIRValue* dst = instr->dest;
      const std::uint32_t bits = hir::TypeBitSize(dst->type);

      if (dst->type == hir::TypeName::kInt64) {
        const XReg s1 = LoadGpr64(val, cg.x16);
        const XReg s2 = LoadGpr64(idx, cg.x17);
        ScopedTempGpr t_bit(*this, RegBit(s1) | RegBit(s2), 0U);
        ScopedTempGpr t_mask(*this, RegBit(s1) | RegBit(s2) | RegBit(t_bit.X()), 1U);
        const WReg breg = LoadGpr32(bit, t_bit.W());
        const XReg d = DestGpr64(dst, cg.x16);

        // mask = (idx < 64) ? (1ULL << idx) : 0
        cg.mov(t_mask.X(), 1U);
        cg.lslv(t_mask.X(), t_mask.X(), s2);
        cg.cmp(s2, 64U);
        cg.csel(t_mask.X(), cg.xzr, t_mask.X(), HS);

        // cleared = s1 & ~mask; set = s1 | mask; pick by (breg != 0)
        cg.bic(cg.x16, s1, t_mask.X());
        cg.orr(cg.x17, s1, t_mask.X());
        cg.cmp(breg, 0U);
        cg.csel(d, cg.x17, cg.x16, NE);
        CommitGpr(dst, d);
      } else {
        const WReg s1 = LoadGpr32(val, cg.w16);
        const WReg s2 = LoadGpr32(idx, cg.w17);
        ScopedTempGpr t_bit(*this, RegBit(s1) | RegBit(s2), 0U);
        ScopedTempGpr t_mask(*this, RegBit(s1) | RegBit(s2) | RegBit(t_bit.W()), 1U);
        const WReg breg = LoadGpr32(bit, t_bit.W());
        const WReg d = DestGpr32(dst, cg.w16);

        cg.mov(t_mask.W(), 1U);
        cg.lslv(t_mask.W(), t_mask.W(), s2);
        cg.cmp(s2, bits);
        cg.csel(t_mask.W(), cg.wzr, t_mask.W(), HS);

        cg.bic(cg.w16, s1, t_mask.W());
        cg.orr(cg.w17, s1, t_mask.W());
        cg.cmp(breg, 0U);
        cg.csel(d, cg.w17, cg.w16, NE);
        MaskSmallInt(cg, dst->type, d);
        CommitGpr32(dst, d);
      }
      return true;
    }

    case hir::Opcode::kBitfieldExtract: {
      // CPU-OPT-1: Single-instruction ARM64 UBFM (UBFX / UBFIZ / LSL / LSR)!
      const hir::HIRValue* src = instr->src1.value;
      const hir::HIRValue* dst = instr->dest;
      const hir::BitfieldImm bf = hir::UnpackBitfieldImm(instr->src2.imm_u64);
      const std::uint32_t width_bits = hir::TypeBitSize(dst->type);
      if (dst->type == hir::TypeName::kInt64) {
        const XReg s = LoadGpr64(src, cg.x16);
        const XReg d = DestGpr64(dst, cg.x16);
        if (bf.src_lsb == 0U && bf.dst_lsb == 0U && bf.width == width_bits) {
          if (d.getIdx() != s.getIdx()) {
            cg.mov(d, s);
          }
        } else if (bf.dst_lsb == 0U) {
          cg.ubfx(d, s, bf.src_lsb, bf.width);
        } else if (bf.src_lsb == 0U) {
          cg.ubfiz(d, s, bf.dst_lsb, bf.width);
        } else {
          cg.ubfx(d, s, bf.src_lsb, bf.width);
          cg.lsl(d, d, bf.dst_lsb);
        }
        CommitGpr(dst, d);
      } else {
        const WReg s = LoadGpr32(src, cg.w16);
        const WReg d = DestGpr32(dst, cg.w16);
        if (bf.src_lsb == 0U && bf.dst_lsb == 0U && bf.width == width_bits) {
          if (d.getIdx() != s.getIdx()) {
            cg.mov(d, s);
          }
        } else if (bf.dst_lsb == 0U) {
          cg.ubfx(d, s, bf.src_lsb, bf.width);
        } else if (bf.src_lsb == 0U) {
          cg.ubfiz(d, s, bf.dst_lsb, bf.width);
        } else {
          cg.ubfx(d, s, bf.src_lsb, bf.width);
          cg.lsl(d, d, bf.dst_lsb);
        }
        CommitGpr32(dst, d);
      }
      return true;
    }

    case hir::Opcode::kBitfieldInsert: {
      // CPU-OPT-1: Single-instruction ARM64 BFM (BFI / BFXIL) preserving untouched dst_base bits!
      const hir::HIRValue* base_val = instr->src1.value;
      const hir::HIRValue* src_val = instr->src2.value;
      const hir::HIRValue* dst = instr->dest;
      const hir::BitfieldImm bf = hir::UnpackBitfieldImm(instr->src3.imm_u64);
      const std::uint32_t width_bits = hir::TypeBitSize(dst->type);

      if (dst->type == hir::TypeName::kInt64) {
        const XReg base = LoadGpr64(base_val, cg.x16);
        XReg src = LoadGpr64(src_val, cg.x17);
        const XReg d = DestGpr64(dst, cg.x16);
        if (bf.src_lsb == 0U && bf.dst_lsb == 0U && bf.width == width_bits) {
          if (d.getIdx() != src.getIdx()) {
            cg.mov(d, src);
          }
        } else {
          // Guard d == src aliasing so moving base into d never clobbers src!
          if (d.getIdx() == src.getIdx() && d.getIdx() != base.getIdx()) {
            cg.mov(cg.x17, src);
            src = cg.x17;
          }
          if (d.getIdx() != base.getIdx()) {
            cg.mov(d, base);
          }
          if (bf.dst_lsb == 0U) {
            cg.bfxil(d, src, bf.src_lsb, bf.width);
          } else if (bf.src_lsb == 0U) {
            cg.bfi(d, src, bf.dst_lsb, bf.width);
          } else {
            cg.ubfx(cg.x17, src, bf.src_lsb, bf.width);
            cg.bfi(d, cg.x17, bf.dst_lsb, bf.width);
          }
        }
        CommitGpr(dst, d);
      } else {
        const WReg base = LoadGpr32(base_val, cg.w16);
        WReg src = LoadGpr32(src_val, cg.w17);
        const WReg d = DestGpr32(dst, cg.w16);
        if (bf.src_lsb == 0U && bf.dst_lsb == 0U && bf.width == width_bits) {
          if (d.getIdx() != src.getIdx()) {
            cg.mov(d, src);
          }
        } else {
          if (d.getIdx() == src.getIdx() && d.getIdx() != base.getIdx()) {
            cg.mov(cg.w17, src);
            src = cg.w17;
          }
          if (d.getIdx() != base.getIdx()) {
            cg.mov(d, base);
          }
          if (bf.dst_lsb == 0U) {
            cg.bfxil(d, src, bf.src_lsb, bf.width);
          } else if (bf.src_lsb == 0U) {
            cg.bfi(d, src, bf.dst_lsb, bf.width);
          } else {
            cg.ubfx(cg.w17, src, bf.src_lsb, bf.width);
            cg.bfi(d, cg.w17, bf.dst_lsb, bf.width);
          }
        }
        CommitGpr32(dst, d);
      }
      return true;
    }

    default:
      return false;
  }
}

}  // namespace xello::cpu::a64
