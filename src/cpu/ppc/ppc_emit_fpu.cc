// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/hir/hir_types.h"
#include "xello/cpu/ppc/ppc_opcode.h"

#include "ppc_emit_internal.h"

#include <cstdint>

namespace xello::cpu::ppc::detail {

namespace {

void StoreFpResult(PpcEmitContext& ctx, const DecodedInstr& instr, hir::HIRValue* value) {
  ctx.StoreFpr(instr.rd, value);
  if (instr.rc_bit) {
    ctx.UpdateCr1FromFpscr();
  }
}

void EmitFpCompare(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  hir::HIRValue* fa = ctx.LoadFpr(instr.ra);
  hir::HIRValue* fb = ctx.LoadFpr(instr.rb);
  hir::HIRValue* lt = b.FpCompareLt(fa, fb);
  hir::HIRValue* gt = b.FpCompareGt(fa, fb);
  hir::HIRValue* eq = b.FpCompareEq(fa, fb);
  hir::HIRValue* un = b.FpCompareUnordered(fa, fb);
  ctx.StoreCrBits(instr.rd, lt, gt, eq, un);
}

}  // namespace

bool EmitFpuInstruction(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();

  switch (instr.opcode) {
    // ---- Double-Precision Binary & Ternary Arithmetic ----
    case PpcOpcode::kFadd:
      StoreFpResult(ctx, instr, b.FpAdd(ctx.LoadFpr(instr.ra), ctx.LoadFpr(instr.rb)));
      return true;
    case PpcOpcode::kFsub:
      StoreFpResult(ctx, instr, b.FpSub(ctx.LoadFpr(instr.ra), ctx.LoadFpr(instr.rb)));
      return true;
    case PpcOpcode::kFmul:
      // PowerPC A-form fmul uses FRA and FRC (not FRB).
      StoreFpResult(ctx, instr, b.FpMul(ctx.LoadFpr(instr.ra), ctx.LoadFpr(instr.rc)));
      return true;
    case PpcOpcode::kFdiv:
      StoreFpResult(ctx, instr, b.FpDiv(ctx.LoadFpr(instr.ra), ctx.LoadFpr(instr.rb)));
      return true;
    case PpcOpcode::kFmadd:
      // PowerPC A-form: (FRA * FRC) + FRB.
      StoreFpResult(
          ctx, instr,
          b.FpMulAdd(ctx.LoadFpr(instr.ra), ctx.LoadFpr(instr.rc), ctx.LoadFpr(instr.rb)));
      return true;
    case PpcOpcode::kFmsub:
      // PowerPC A-form: (FRA * FRC) - FRB.
      StoreFpResult(
          ctx, instr,
          b.FpMulSub(ctx.LoadFpr(instr.ra), ctx.LoadFpr(instr.rc), ctx.LoadFpr(instr.rb)));
      return true;
    case PpcOpcode::kFnmadd:
      // PowerPC A-form: -((FRA * FRC) + FRB).
      StoreFpResult(
          ctx, instr,
          b.FpNeg(b.FpMulAdd(ctx.LoadFpr(instr.ra), ctx.LoadFpr(instr.rc), ctx.LoadFpr(instr.rb))));
      return true;
    case PpcOpcode::kFnmsub:
      // PowerPC A-form: -((FRA * FRC) - FRB).
      StoreFpResult(
          ctx, instr,
          b.FpNeg(b.FpMulSub(ctx.LoadFpr(instr.ra), ctx.LoadFpr(instr.rc), ctx.LoadFpr(instr.rb))));
      return true;

    // ---- Single-Precision Binary & Ternary Arithmetic (rounded to f32, stored as f64) ----
    case PpcOpcode::kFadds: {
      hir::HIRValue* a = b.Convert(ctx.LoadFpr(instr.ra), hir::TypeName::kFloat32);
      hir::HIRValue* rhs = b.Convert(ctx.LoadFpr(instr.rb), hir::TypeName::kFloat32);
      StoreFpResult(ctx, instr, b.Convert(b.FpAdd(a, rhs), hir::TypeName::kFloat64));
      return true;
    }
    case PpcOpcode::kFsubs: {
      hir::HIRValue* a = b.Convert(ctx.LoadFpr(instr.ra), hir::TypeName::kFloat32);
      hir::HIRValue* rhs = b.Convert(ctx.LoadFpr(instr.rb), hir::TypeName::kFloat32);
      StoreFpResult(ctx, instr, b.Convert(b.FpSub(a, rhs), hir::TypeName::kFloat64));
      return true;
    }
    case PpcOpcode::kFmuls: {
      hir::HIRValue* a = b.Convert(ctx.LoadFpr(instr.ra), hir::TypeName::kFloat32);
      hir::HIRValue* c = b.Convert(ctx.LoadFpr(instr.rc), hir::TypeName::kFloat32);
      StoreFpResult(ctx, instr, b.Convert(b.FpMul(a, c), hir::TypeName::kFloat64));
      return true;
    }
    case PpcOpcode::kFdivs: {
      hir::HIRValue* a = b.Convert(ctx.LoadFpr(instr.ra), hir::TypeName::kFloat32);
      hir::HIRValue* rhs = b.Convert(ctx.LoadFpr(instr.rb), hir::TypeName::kFloat32);
      StoreFpResult(ctx, instr, b.Convert(b.FpDiv(a, rhs), hir::TypeName::kFloat64));
      return true;
    }
    case PpcOpcode::kFmadds: {
      hir::HIRValue* a = b.Convert(ctx.LoadFpr(instr.ra), hir::TypeName::kFloat32);
      hir::HIRValue* c = b.Convert(ctx.LoadFpr(instr.rc), hir::TypeName::kFloat32);
      hir::HIRValue* rhs = b.Convert(ctx.LoadFpr(instr.rb), hir::TypeName::kFloat32);
      StoreFpResult(ctx, instr, b.Convert(b.FpMulAdd(a, c, rhs), hir::TypeName::kFloat64));
      return true;
    }
    case PpcOpcode::kFmsubs: {
      hir::HIRValue* a = b.Convert(ctx.LoadFpr(instr.ra), hir::TypeName::kFloat32);
      hir::HIRValue* c = b.Convert(ctx.LoadFpr(instr.rc), hir::TypeName::kFloat32);
      hir::HIRValue* rhs = b.Convert(ctx.LoadFpr(instr.rb), hir::TypeName::kFloat32);
      StoreFpResult(ctx, instr, b.Convert(b.FpMulSub(a, c, rhs), hir::TypeName::kFloat64));
      return true;
    }
    case PpcOpcode::kFnmadds: {
      hir::HIRValue* a = b.Convert(ctx.LoadFpr(instr.ra), hir::TypeName::kFloat32);
      hir::HIRValue* c = b.Convert(ctx.LoadFpr(instr.rc), hir::TypeName::kFloat32);
      hir::HIRValue* rhs = b.Convert(ctx.LoadFpr(instr.rb), hir::TypeName::kFloat32);
      StoreFpResult(ctx, instr, b.Convert(b.FpNeg(b.FpMulAdd(a, c, rhs)), hir::TypeName::kFloat64));
      return true;
    }
    case PpcOpcode::kFnmsubs: {
      hir::HIRValue* a = b.Convert(ctx.LoadFpr(instr.ra), hir::TypeName::kFloat32);
      hir::HIRValue* c = b.Convert(ctx.LoadFpr(instr.rc), hir::TypeName::kFloat32);
      hir::HIRValue* rhs = b.Convert(ctx.LoadFpr(instr.rb), hir::TypeName::kFloat32);
      StoreFpResult(ctx, instr, b.Convert(b.FpNeg(b.FpMulSub(a, c, rhs)), hir::TypeName::kFloat64));
      return true;
    }

    // ---- Square Root, Reciprocal Estimates, Select, Moves & Rounding ----
    case PpcOpcode::kFsqrt:
      StoreFpResult(ctx, instr, b.FpSqrt(ctx.LoadFpr(instr.rb)));
      return true;
    case PpcOpcode::kFsqrts: {
      hir::HIRValue* f32 = b.Convert(ctx.LoadFpr(instr.rb), hir::TypeName::kFloat32);
      StoreFpResult(ctx, instr, b.Convert(b.FpSqrt(f32), hir::TypeName::kFloat64));
      return true;
    }
    case PpcOpcode::kFre:
      StoreFpResult(ctx, instr, b.FpRecip(ctx.LoadFpr(instr.rb)));
      return true;
    case PpcOpcode::kFres: {
      hir::HIRValue* f32 = b.Convert(ctx.LoadFpr(instr.rb), hir::TypeName::kFloat32);
      StoreFpResult(ctx, instr, b.Convert(b.FpRecip(f32), hir::TypeName::kFloat64));
      return true;
    }
    case PpcOpcode::kFrsqrte:
      StoreFpResult(ctx, instr, b.FpRsqrt(ctx.LoadFpr(instr.rb)));
      return true;
    case PpcOpcode::kFrsqrtes: {
      hir::HIRValue* f32 = b.Convert(ctx.LoadFpr(instr.rb), hir::TypeName::kFloat32);
      StoreFpResult(ctx, instr, b.Convert(b.FpRsqrt(f32), hir::TypeName::kFloat64));
      return true;
    }
    case PpcOpcode::kFsel:
      // PowerPC fsel frt, fra, frc, frb: (fra >= 0.0) ? frc : frb (NaN selects frb).
      StoreFpResult(
          ctx, instr,
          b.FpSelect(ctx.LoadFpr(instr.ra), ctx.LoadFpr(instr.rc), ctx.LoadFpr(instr.rb)));
      return true;
    case PpcOpcode::kFmr:
      StoreFpResult(ctx, instr, b.Assign(ctx.LoadFpr(instr.rb)));
      return true;
    case PpcOpcode::kFneg:
      StoreFpResult(ctx, instr, b.FpNeg(ctx.LoadFpr(instr.rb)));
      return true;
    case PpcOpcode::kFabs:
      StoreFpResult(ctx, instr, b.FpAbs(ctx.LoadFpr(instr.rb)));
      return true;
    case PpcOpcode::kFnabs:
      StoreFpResult(ctx, instr, b.FpNeg(b.FpAbs(ctx.LoadFpr(instr.rb))));
      return true;
    case PpcOpcode::kFrsp: {
      hir::HIRValue* f32 =
          b.Convert(ctx.LoadFpr(instr.rb), hir::TypeName::kFloat32, hir::RoundingMode::kDynamic);
      StoreFpResult(ctx, instr, b.Convert(f32, hir::TypeName::kFloat64));
      return true;
    }

    // ---- Saturating Float <-> Integer Conversions (ARM64 FEAT_FRINTTS) ----
    case PpcOpcode::kFctiw: {
      hir::HIRValue* i32 = b.Convert(ctx.LoadFpr(instr.rb), hir::TypeName::kInt32,
                                     hir::RoundingMode::kDynamic, hir::ConvertFlags::kSaturate);
      hir::HIRValue* packed =
          b.Cast(b.ZeroExtend(i32, hir::TypeName::kInt64), hir::TypeName::kFloat64);
      StoreFpResult(ctx, instr, packed);
      return true;
    }
    case PpcOpcode::kFctiwz: {
      hir::HIRValue* i32 = b.Convert(ctx.LoadFpr(instr.rb), hir::TypeName::kInt32,
                                     hir::RoundingMode::kToZero, hir::ConvertFlags::kSaturate);
      hir::HIRValue* packed =
          b.Cast(b.ZeroExtend(i32, hir::TypeName::kInt64), hir::TypeName::kFloat64);
      StoreFpResult(ctx, instr, packed);
      return true;
    }
    case PpcOpcode::kFctid: {
      hir::HIRValue* i64 = b.Convert(ctx.LoadFpr(instr.rb), hir::TypeName::kInt64,
                                     hir::RoundingMode::kDynamic, hir::ConvertFlags::kSaturate);
      StoreFpResult(ctx, instr, b.Cast(i64, hir::TypeName::kFloat64));
      return true;
    }
    case PpcOpcode::kFctidz: {
      hir::HIRValue* i64 = b.Convert(ctx.LoadFpr(instr.rb), hir::TypeName::kInt64,
                                     hir::RoundingMode::kToZero, hir::ConvertFlags::kSaturate);
      StoreFpResult(ctx, instr, b.Cast(i64, hir::TypeName::kFloat64));
      return true;
    }
    case PpcOpcode::kFcfid: {
      hir::HIRValue* i64 = b.Cast(ctx.LoadFpr(instr.rb), hir::TypeName::kInt64);
      hir::HIRValue* f64 = b.Convert(i64, hir::TypeName::kFloat64, hir::RoundingMode::kDynamic);
      StoreFpResult(ctx, instr, f64);
      return true;
    }

    // ---- Floating-Point Compare ----
    case PpcOpcode::kFcmpu:
    case PpcOpcode::kFcmpo:
      EmitFpCompare(ctx, instr);
      return true;

    // ---- FPSCR Control ----
    case PpcOpcode::kMffs: {
      hir::HIRValue* fpscr = ctx.LoadFpscr();
      hir::HIRValue* packed =
          b.Cast(b.ZeroExtend(fpscr, hir::TypeName::kInt64), hir::TypeName::kFloat64);
      StoreFpResult(ctx, instr, packed);
      return true;
    }
    case PpcOpcode::kMcrfs: {
      const auto shift = static_cast<std::uint8_t>((7U - (instr.ra & 7U)) * 4U);
      hir::HIRValue* fpscr = ctx.LoadFpscr();
      hir::HIRValue* shifted = (shift == 0U) ? fpscr : b.Shr(fpscr, b.LoadConstantUint8(shift));
      ctx.StoreCrField(instr.rd, b.And(shifted, b.LoadConstantUint32(0xFU)));
      // Clear copied exception status bits in FPSCR fields 0..5 per PowerPC 2.02.
      constexpr std::uint32_t k_clearable_mask = 0x9FF80700U;
      const std::uint32_t field_mask = (0xFU << shift) & k_clearable_mask;
      if (field_mask != 0U) {
        ctx.StoreFpscr(b.And(fpscr, b.LoadConstantUint32(~field_mask)));
      }
      return true;
    }
    case PpcOpcode::kMtfsfi: {
      const auto shift = static_cast<std::uint8_t>((7U - (instr.rd & 7U)) * 4U);
      const std::uint32_t clear_mask = ~(0xFU << shift);
      const std::uint32_t imm_bits = (instr.uimm & 0xFU) << shift;
      hir::HIRValue* updated = b.Or(b.And(ctx.LoadFpscr(), b.LoadConstantUint32(clear_mask)),
                                    b.LoadConstantUint32(imm_bits));
      ctx.StoreFpscr(updated);
      b.CallExtern(ppc_internal_sync_fpcr_extern_id, hir::CallFlags::kNone);
      if (instr.rc_bit) {
        ctx.UpdateCr1FromFpscr();
      }
      return true;
    }
    case PpcOpcode::kMtfsf: {
      std::uint32_t bit_mask = 0U;
      const std::uint32_t crm = instr.crm;
      for (std::uint32_t i = 0U; i < 8U; ++i) {
        if (((crm >> (7U - i)) & 1U) != 0U) {
          bit_mask |= (0xFU << ((7U - i) * 4U));
        }
      }
      hir::HIRValue* src32 =
          b.Truncate(b.Cast(ctx.LoadFpr(instr.rb), hir::TypeName::kInt64), hir::TypeName::kInt32);
      hir::HIRValue* cur = ctx.LoadFpscr();
      hir::HIRValue* updated = b.Or(b.And(cur, b.LoadConstantUint32(~bit_mask)),
                                    b.And(src32, b.LoadConstantUint32(bit_mask)));
      ctx.StoreFpscr(updated);
      b.CallExtern(ppc_internal_sync_fpcr_extern_id, hir::CallFlags::kNone);
      if (instr.rc_bit) {
        ctx.UpdateCr1FromFpscr();
      }
      return true;
    }
    case PpcOpcode::kMtfsb0: {
      const std::uint32_t host_bit = 31U - (instr.rd & 31U);
      const std::uint32_t mask = ~(1U << host_bit);
      ctx.StoreFpscr(b.And(ctx.LoadFpscr(), b.LoadConstantUint32(mask)));
      b.CallExtern(ppc_internal_sync_fpcr_extern_id, hir::CallFlags::kNone);
      if (instr.rc_bit) {
        ctx.UpdateCr1FromFpscr();
      }
      return true;
    }
    case PpcOpcode::kMtfsb1: {
      const std::uint32_t host_bit = 31U - (instr.rd & 31U);
      const std::uint32_t mask = 1U << host_bit;
      ctx.StoreFpscr(b.Or(ctx.LoadFpscr(), b.LoadConstantUint32(mask)));
      b.CallExtern(ppc_internal_sync_fpcr_extern_id, hir::CallFlags::kNone);
      if (instr.rc_bit) {
        ctx.UpdateCr1FromFpscr();
      }
      return true;
    }

    default:
      return false;
  }
}

}  // namespace xello::cpu::ppc::detail
