// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/hir/hir_types.h"
#include "xello/cpu/ppc/ppc_opcode.h"

#include "ppc_emit_internal.h"

#include <bit>
#include <cstdint>
#include <limits>

namespace xello::cpu::ppc::detail {

namespace {

inline constexpr std::uint64_t k_xenon_pvr = 0x00710500ULL;

// PowerPC 64-bit MSB-0 inclusive bitmask MASK(mb, me) in [0..63].
[[nodiscard]] constexpr std::uint64_t PpcMask64(std::uint32_t mb, std::uint32_t me) noexcept {
  const std::uint64_t m_begin = (~0ULL) >> (mb & 63U);
  const std::uint64_t m_end = (~0ULL) << (63U - (me & 63U));
  return (mb <= me) ? (m_begin & m_end) : (m_begin | m_end);
}

// Signed 32-bit addition overflow predicate for PowerPC 2.02 MSR[SF]=0 (Xbox 360 32-bit mode):
// bit 31 of (~(lhs ^ rhs) & (lhs ^ sum)), recording signed overflow of the low 32-bit word.
[[nodiscard]] hir::HIRValue* ComputeSignedAddOverflow32(hir::HIRBuilder& b, hir::HIRValue* lhs,
                                                        hir::HIRValue* rhs, hir::HIRValue* sum) {
  hir::HIRValue* same_sign = b.Not(b.Xor(lhs, rhs));
  hir::HIRValue* sign_flipped = b.Xor(lhs, sum);
  return b.ExtractBit(b.And(same_sign, sign_flipped), b.LoadConstantUint8(31U));
}

// PowerPC 2.02 MSR[SF]=0 (Xbox 360 32-bit mode): fixed-point carrying/extended add & sub
// instructions write the full 64-bit GPR result, while XER.CA records the carry out of bit 32
// (low 32-bit word). When XER.CA is dead, ContextPromotion + DCE eliminate these 32-bit ops.
[[nodiscard]] hir::HIRValue* ComputeCarryAdd32(hir::HIRBuilder& b, hir::HIRValue* lhs64,
                                               hir::HIRValue* rhs32) {
  return b.DidCarry(b.Add(b.Truncate(lhs64, hir::TypeName::kInt32), rhs32));
}

[[nodiscard]] hir::HIRValue* ComputeCarrySub32(hir::HIRBuilder& b, hir::HIRValue* lhs32,
                                               hir::HIRValue* rhs64) {
  return b.DidCarry(b.Sub(lhs32, b.Truncate(rhs64, hir::TypeName::kInt32)));
}

[[nodiscard]] hir::HIRValue* ComputeCarryAddWithCarry32(hir::HIRBuilder& b, hir::HIRValue* lhs64,
                                                        hir::HIRValue* rhs32, hir::HIRValue* ca) {
  return b.DidCarry(b.AddWithCarry(b.Truncate(lhs64, hir::TypeName::kInt32), rhs32, ca));
}

void EmitCompare(PpcEmitContext& ctx, std::uint32_t bf, hir::HIRValue* lhs, hir::HIRValue* rhs,
                 bool is_unsigned) {
  auto& b = ctx.Builder();
  hir::HIRValue* lt = is_unsigned ? b.CompareUlt(lhs, rhs) : b.CompareSlt(lhs, rhs);
  hir::HIRValue* gt = is_unsigned ? b.CompareUgt(lhs, rhs) : b.CompareSgt(lhs, rhs);
  hir::HIRValue* eq = b.CompareEq(lhs, rhs);
  ctx.StoreCrBits(bf, lt, gt, eq, ctx.LoadXerSo());
}

void EmitCrLogical(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  hir::HIRValue* ba = ctx.ExtractCrBit(instr.ra);
  hir::HIRValue* bb = ctx.ExtractCrBit(instr.rb);
  hir::HIRValue* one = b.LoadConstantUint8(1U);

  hir::HIRValue* res = nullptr;
  switch (instr.opcode) {
    case PpcOpcode::kCrand:
      res = b.And(ba, bb);
      break;
    case PpcOpcode::kCror:
      res = b.Or(ba, bb);
      break;
    case PpcOpcode::kCrxor:
      res = b.Xor(ba, bb);
      break;
    case PpcOpcode::kCrnand:
      res = b.Xor(b.And(ba, bb), one);
      break;
    case PpcOpcode::kCrnor:
      res = b.Xor(b.Or(ba, bb), one);
      break;
    case PpcOpcode::kCreqv:
      res = b.Xor(b.Xor(ba, bb), one);
      break;
    case PpcOpcode::kCrandc:
      res = b.And(ba, b.Xor(bb, one));
      break;
    case PpcOpcode::kCrorc:
      res = b.Or(ba, b.Xor(bb, one));
      break;
    default:
      return;
  }
  ctx.InsertCrBit(instr.rd, res);
}

void EmitRotate32(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  hir::HIRValue* rs64 = ctx.LoadGpr(instr.rs);
  const std::uint64_t mask64 = PpcMask64(instr.mb + 32U, instr.me + 32U);
  hir::HIRValue* res = nullptr;

  if (instr.opcode != PpcOpcode::kRlwnm && instr.mb <= instr.me) {
    // Non-wrapping 32-bit mask: destination bits lie strictly in [0..31]; for rlwinm upper 32 bits
    // [63:32] are always 0, while for rlwimi upper 32 bits of rA are preserved unchanged.
    const std::uint32_t dst_lsb = 31U - instr.me;
    const std::uint32_t width = (instr.me - instr.mb) + 1U;
    const std::uint32_t src_lsb = (dst_lsb + 32U - instr.sh) & 31U;
    const bool single_bfm_eligible = (src_lsb + width <= 32U) && (dst_lsb == 0U || src_lsb == 0U);

    if (instr.opcode == PpcOpcode::kRlwinm) {
      if (instr.sh == 0U) {
        // Pure contiguous 32-bit mask -> single 64-bit kAnd (also preserves address-range info).
        res = b.And(rs64, b.LoadConstantUint64(mask64));
      } else if (single_bfm_eligible) {
        // Single ARM64 UBFM (UBFX / UBFIZ / LSL / LSR) directly on i64!
        res =
            b.BitfieldExtract(rs64, static_cast<std::uint8_t>(src_lsb),
                              static_cast<std::uint8_t>(dst_lsb), static_cast<std::uint8_t>(width));
      }
    } else if (instr.opcode == PpcOpcode::kRlwimi) {
      if (single_bfm_eligible) {
        // Single 64-bit ARM64 BFM (BFI / BFXIL) inserts strictly into [0..31] and preserves
        // rA[63:32] bit-for-bit per PPC64 semantics.
        res =
            b.BitfieldInsert(ctx.LoadGpr(instr.ra), rs64, static_cast<std::uint8_t>(src_lsb),
                             static_cast<std::uint8_t>(dst_lsb), static_cast<std::uint8_t>(width));
      } else if (instr.sh == 0U) {
        // Zero-rotate non-wrapping insert with dst_lsb == src_lsb > 0: avoid rotate + zero-extend.
        hir::HIRValue* masked = b.And(rs64, b.LoadConstantUint64(mask64));
        hir::HIRValue* kept = b.And(ctx.LoadGpr(instr.ra), b.LoadConstantUint64(~mask64));
        res = b.Or(masked, kept);
      }
    }
  }

  if (res == nullptr) {
    hir::HIRValue* rs32 = b.Truncate(rs64, hir::TypeName::kInt32);
    hir::HIRValue* rot32 = nullptr;
    if (instr.opcode == PpcOpcode::kRlwnm) {
      hir::HIRValue* sh =
          b.And(b.Truncate(ctx.LoadGpr(instr.rb), hir::TypeName::kInt8), b.LoadConstantUint8(31U));
      rot32 = b.RotateLeft(rs32, sh);
    } else if (instr.sh == 0U) {
      rot32 = rs32;
    } else {
      rot32 = b.RotateLeft(rs32, b.LoadConstantUint8(instr.sh));
    }

    hir::HIRValue* rot_wide = nullptr;
    if (instr.mb <= instr.me) {
      // Mask lies purely within low 32 bits -> upper 32 bits of (r & m) are always 0.
      rot_wide = b.ZeroExtend(rot32, hir::TypeName::kInt64);
    } else {
      // Wrapping 32-bit mask sets upper 32 bits too; PPC replicates rot32 into both halves.
      hir::HIRValue* lo = b.ZeroExtend(rot32, hir::TypeName::kInt64);
      rot_wide = b.Or(b.Shl(lo, b.LoadConstantUint8(32U)), lo);
    }

    hir::HIRValue* masked = b.And(rot_wide, b.LoadConstantUint64(mask64));
    res = masked;
    if (instr.opcode == PpcOpcode::kRlwimi) {
      hir::HIRValue* kept = b.And(ctx.LoadGpr(instr.ra), b.LoadConstantUint64(~mask64));
      res = b.Or(masked, kept);
    }
  }

  ctx.StoreGpr(instr.ra, res);
  if (instr.rc_bit) {
    ctx.UpdateCr0(res);
  }
}

void EmitRotate64(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  hir::HIRValue* rs = ctx.LoadGpr(instr.rs);

  if (instr.opcode == PpcOpcode::kRldicl || instr.opcode == PpcOpcode::kRldicr ||
      instr.opcode == PpcOpcode::kRldic || instr.opcode == PpcOpcode::kRldimi) {
    const std::uint32_t sh = instr.sh;
    std::uint32_t mb = 0U;
    std::uint32_t me = 63U;
    switch (instr.opcode) {
      case PpcOpcode::kRldicl:
        mb = instr.mb;
        me = 63U;
        break;
      case PpcOpcode::kRldicr:
        mb = 0U;
        me = instr.me;
        break;
      case PpcOpcode::kRldic:
      case PpcOpcode::kRldimi:
        mb = instr.mb;
        me = 63U - sh;
        break;
      default:
        break;
    }

    const std::uint64_t mask = PpcMask64(mb, me);
    hir::HIRValue* res = nullptr;

    if (mb <= me) {
      const std::uint32_t dst_lsb = 63U - me;
      const std::uint32_t width = (me - mb) + 1U;
      const std::uint32_t src_lsb = (dst_lsb + 64U - sh) & 63U;
      const bool single_bfm_eligible = (src_lsb + width <= 64U) && (dst_lsb == 0U || src_lsb == 0U);

      if (instr.opcode == PpcOpcode::kRldimi) {
        if (sh == 0U && mb == 0U) {
          res = rs;
        } else if (single_bfm_eligible) {
          res = b.BitfieldInsert(ctx.LoadGpr(instr.ra), rs, static_cast<std::uint8_t>(src_lsb),
                                 static_cast<std::uint8_t>(dst_lsb),
                                 static_cast<std::uint8_t>(width));
        }
      } else {
        if (sh == 0U) {
          res = (mask == ~0ULL) ? rs : b.And(rs, b.LoadConstantUint64(mask));
        } else if (single_bfm_eligible) {
          res = b.BitfieldExtract(rs, static_cast<std::uint8_t>(src_lsb),
                                  static_cast<std::uint8_t>(dst_lsb),
                                  static_cast<std::uint8_t>(width));
        }
      }
    }

    if (res == nullptr) {
      hir::HIRValue* rot = (sh == 0U) ? rs : b.RotateLeft(rs, b.LoadConstantUint8(sh));
      hir::HIRValue* masked = (mask == ~0ULL) ? rot : b.And(rot, b.LoadConstantUint64(mask));
      res = masked;
      if (instr.opcode == PpcOpcode::kRldimi) {
        hir::HIRValue* kept = b.And(ctx.LoadGpr(instr.ra), b.LoadConstantUint64(~mask));
        res = b.Or(masked, kept);
      }
    }

    ctx.StoreGpr(instr.ra, res);
    if (instr.rc_bit) {
      ctx.UpdateCr0(res);
    }
    return;
  }

  if (instr.opcode != PpcOpcode::kRldcl && instr.opcode != PpcOpcode::kRldcr) {
    return;
  }

  hir::HIRValue* sh =
      b.And(b.Truncate(ctx.LoadGpr(instr.rb), hir::TypeName::kInt8), b.LoadConstantUint8(63U));
  hir::HIRValue* rot = b.RotateLeft(rs, sh);
  const std::uint64_t mask =
      (instr.opcode == PpcOpcode::kRldcl) ? PpcMask64(instr.mb, 63U) : PpcMask64(0U, instr.me);
  hir::HIRValue* res = b.And(rot, b.LoadConstantUint64(mask));

  ctx.StoreGpr(instr.ra, res);
  if (instr.rc_bit) {
    ctx.UpdateCr0(res);
  }
}

void EmitMfcrOrMfocrf(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  if (instr.opcode == PpcOpcode::kMfocrf) {
    if (instr.crm == 0U) {
      ctx.StoreGpr(instr.rd, b.LoadConstantUint64(0ULL));
      return;
    }
    // PPC CRM bit 7 (0x80) = CR0, bit 0 (0x01) = CR7.
    const auto tz = static_cast<std::uint32_t>(std::countr_zero(instr.crm));
    const std::uint32_t field = 7U - tz;
    const auto shift = static_cast<std::uint8_t>(tz * 4U);
    hir::HIRValue* fval = b.And(ctx.LoadCrField(field), b.LoadConstantUint32(0xFU));
    hir::HIRValue* positioned = (shift == 0U) ? fval : b.Shl(fval, b.LoadConstantUint8(shift));
    ctx.StoreGpr(instr.rd, b.ZeroExtend(positioned, hir::TypeName::kInt64));
    return;
  }

  hir::HIRValue* packed = b.LoadConstantUint32(0U);
  for (std::uint32_t i = 0U; i < num_cr_fields; ++i) {
    const auto shift = static_cast<std::uint8_t>((7U - i) * 4U);
    hir::HIRValue* fval = b.And(ctx.LoadCrField(i), b.LoadConstantUint32(0xFU));
    hir::HIRValue* positioned = (shift == 0U) ? fval : b.Shl(fval, b.LoadConstantUint8(shift));
    packed = b.Or(packed, positioned);
  }
  ctx.StoreGpr(instr.rd, b.ZeroExtend(packed, hir::TypeName::kInt64));
}

void EmitMtcrfOrMtocrf(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  hir::HIRValue* rs32 = b.Truncate(ctx.LoadGpr(instr.rs), hir::TypeName::kInt32);
  hir::HIRValue* mask = b.LoadConstantUint32(0xFU);
  const std::uint32_t crm = instr.crm;

  for (std::uint32_t i = 0U; i < num_cr_fields; ++i) {
    if (((crm >> (7U - i)) & 1U) == 0U) {
      continue;
    }
    const auto shift = static_cast<std::uint8_t>((7U - i) * 4U);
    hir::HIRValue* shifted = (shift == 0U) ? rs32 : b.Shr(rs32, b.LoadConstantUint8(shift));
    ctx.StoreCrField(i, b.And(shifted, mask));
  }
}

void EmitMfspr(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  switch (instr.spr) {
    case 1U: {  // XER
      hir::HIRValue* so =
          b.Shl(b.ZeroExtend(ctx.LoadXerSo(), hir::TypeName::kInt32), b.LoadConstantUint8(31U));
      hir::HIRValue* ov =
          b.Shl(b.ZeroExtend(ctx.LoadXerOv(), hir::TypeName::kInt32), b.LoadConstantUint8(30U));
      hir::HIRValue* ca =
          b.Shl(b.ZeroExtend(ctx.LoadXerCa(), hir::TypeName::kInt32), b.LoadConstantUint8(29U));
      hir::HIRValue* bc = b.And(b.ZeroExtend(ctx.LoadXerByteCount(), hir::TypeName::kInt32),
                                b.LoadConstantUint32(xer_byte_count_mask));
      hir::HIRValue* xer32 = b.Or(b.Or(so, ov), b.Or(ca, bc));
      ctx.StoreGpr(instr.rd, b.ZeroExtend(xer32, hir::TypeName::kInt64));
      break;
    }
    case 8U:  // LR
      ctx.StoreGpr(instr.rd, ctx.LoadLr());
      break;
    case 9U:  // CTR
      ctx.StoreGpr(instr.rd, ctx.LoadCtr());
      break;
    case 256U:  // VRSAVE (all 128 VRs are always preserved on Xbox 360)
      ctx.StoreGpr(instr.rd, b.LoadConstantUint64(0xFFFFFFFFULL));
      break;
    case 268U:  // TBL / TB (64-bit timebase)
      ctx.StoreGpr(instr.rd, b.LoadClock());
      break;
    case 269U:  // TBU (upper 32 bits of timebase)
      ctx.StoreGpr(instr.rd, b.Shr(b.LoadClock(), b.LoadConstantUint8(32U)));
      break;
    case 287U:  // PVR (Xenon Processor Version Register)
      ctx.StoreGpr(instr.rd, b.LoadConstantUint64(k_xenon_pvr));
      break;
    default:
      ctx.StoreGpr(instr.rd, b.LoadConstantUint64(0ULL));
      break;
  }
}

void EmitMtspr(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  hir::HIRValue* rs = ctx.LoadGpr(instr.rs);
  switch (instr.spr) {
    case 1U: {  // XER
      hir::HIRValue* rs32 = b.Truncate(rs, hir::TypeName::kInt32);
      ctx.StoreXerSo(b.ExtractBit(rs32, b.LoadConstantUint8(31U)));
      ctx.StoreXerOv(b.ExtractBit(rs32, b.LoadConstantUint8(30U)));
      ctx.StoreXerCa(b.ExtractBit(rs32, b.LoadConstantUint8(29U)));
      ctx.StoreXerByteCount(
          b.And(b.Truncate(rs32, hir::TypeName::kInt8),
                b.LoadConstantUint8(static_cast<std::uint8_t>(xer_byte_count_mask))));
      break;
    }
    case 8U:  // LR
      ctx.StoreLr(rs);
      break;
    case 9U:  // CTR
      ctx.StoreCtr(rs);
      break;
    default:
      b.Nop();
      break;
  }
}

}  // namespace

bool EmitAluInstruction(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();

  switch (instr.opcode) {
    // ---- Condition Register Logical ----
    case PpcOpcode::kMcrf:
      ctx.StoreCrField(instr.rd, ctx.LoadCrField(instr.ra));
      return true;
    case PpcOpcode::kCrnor:
    case PpcOpcode::kCrandc:
    case PpcOpcode::kCrxor:
    case PpcOpcode::kCrnand:
    case PpcOpcode::kCrand:
    case PpcOpcode::kCreqv:
    case PpcOpcode::kCrorc:
    case PpcOpcode::kCror:
      EmitCrLogical(ctx, instr);
      return true;

    // ---- Integer Arithmetic (Immediate) ----
    case PpcOpcode::kAddi: {
      hir::HIRValue* imm = b.LoadConstantInt64(instr.simm);
      hir::HIRValue* res = (instr.ra == 0U) ? imm : b.Add(ctx.LoadGpr(instr.ra), imm);
      ctx.StoreGpr(instr.rd, res);
      return true;
    }
    case PpcOpcode::kAddis: {
      const auto shifted_imm = static_cast<std::int64_t>(
          static_cast<std::int32_t>(static_cast<std::uint32_t>(instr.simm) << 16U));
      hir::HIRValue* imm = b.LoadConstantInt64(shifted_imm);
      hir::HIRValue* res = (instr.ra == 0U) ? imm : b.Add(ctx.LoadGpr(instr.ra), imm);
      ctx.StoreGpr(instr.rd, res);
      return true;
    }
    case PpcOpcode::kAddic:
    case PpcOpcode::kAddicDot: {
      hir::HIRValue* a = ctx.LoadGpr(instr.ra);
      hir::HIRValue* imm = b.LoadConstantInt64(instr.simm);
      hir::HIRValue* res = b.Add(a, imm);
      ctx.StoreXerCa(ComputeCarryAdd32(b, a, b.LoadConstantInt32(instr.simm)));
      ctx.StoreGpr(instr.rd, res);
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kSubfic: {
      hir::HIRValue* a = ctx.LoadGpr(instr.ra);
      hir::HIRValue* imm = b.LoadConstantInt64(instr.simm);
      // PPC subfic: (~a) + imm + 1 == imm - a; in MSR[SF]=0, CA = (imm32 >=u a32).
      hir::HIRValue* res = b.Sub(imm, a);
      ctx.StoreXerCa(ComputeCarrySub32(b, b.LoadConstantInt32(instr.simm), a));
      ctx.StoreGpr(instr.rd, res);
      return true;
    }
    case PpcOpcode::kMulli: {
      hir::HIRValue* res = b.Mul(ctx.LoadGpr(instr.ra), b.LoadConstantInt64(instr.simm));
      ctx.StoreGpr(instr.rd, res);
      return true;
    }

    // ---- Integer Arithmetic (Register) ----
    case PpcOpcode::kAdd: {
      hir::HIRValue* a = ctx.LoadGpr(instr.ra);
      hir::HIRValue* rhs = ctx.LoadGpr(instr.rb);
      hir::HIRValue* res = b.Add(a, rhs);
      ctx.StoreGpr(instr.rd, res);
      if (instr.oe_bit) {
        ctx.UpdateXerOv(ComputeSignedAddOverflow32(b, a, rhs, res));
      }
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kAddc: {
      hir::HIRValue* a = ctx.LoadGpr(instr.ra);
      hir::HIRValue* rhs = ctx.LoadGpr(instr.rb);
      hir::HIRValue* res = b.Add(a, rhs);
      ctx.StoreXerCa(ComputeCarryAdd32(b, a, b.Truncate(rhs, hir::TypeName::kInt32)));
      ctx.StoreGpr(instr.rd, res);
      if (instr.oe_bit) {
        ctx.UpdateXerOv(ComputeSignedAddOverflow32(b, a, rhs, res));
      }
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kAdde: {
      hir::HIRValue* a = ctx.LoadGpr(instr.ra);
      hir::HIRValue* rhs = ctx.LoadGpr(instr.rb);
      hir::HIRValue* ca = ctx.LoadXerCa();
      hir::HIRValue* res = b.AddWithCarry(a, rhs, ca);
      ctx.StoreXerCa(ComputeCarryAddWithCarry32(b, a, b.Truncate(rhs, hir::TypeName::kInt32), ca));
      ctx.StoreGpr(instr.rd, res);
      if (instr.oe_bit) {
        ctx.UpdateXerOv(ComputeSignedAddOverflow32(b, a, rhs, res));
      }
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kAddme: {
      hir::HIRValue* a = ctx.LoadGpr(instr.ra);
      hir::HIRValue* neg1 = b.LoadConstantInt64(-1);
      hir::HIRValue* ca = ctx.LoadXerCa();
      hir::HIRValue* res = b.AddWithCarry(a, neg1, ca);
      ctx.StoreXerCa(ComputeCarryAddWithCarry32(b, a, b.LoadConstantInt32(-1), ca));
      ctx.StoreGpr(instr.rd, res);
      if (instr.oe_bit) {
        ctx.UpdateXerOv(ComputeSignedAddOverflow32(b, a, neg1, res));
      }
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kAddze: {
      hir::HIRValue* a = ctx.LoadGpr(instr.ra);
      hir::HIRValue* zero = b.LoadConstantUint64(0ULL);
      hir::HIRValue* ca = ctx.LoadXerCa();
      hir::HIRValue* res = b.AddWithCarry(a, zero, ca);
      ctx.StoreXerCa(ComputeCarryAddWithCarry32(b, a, b.LoadConstantUint32(0U), ca));
      ctx.StoreGpr(instr.rd, res);
      if (instr.oe_bit) {
        ctx.UpdateXerOv(ComputeSignedAddOverflow32(b, a, zero, res));
      }
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kSubf: {
      hir::HIRValue* a = ctx.LoadGpr(instr.ra);
      hir::HIRValue* rhs = ctx.LoadGpr(instr.rb);
      hir::HIRValue* res = b.Sub(rhs, a);
      ctx.StoreGpr(instr.rd, res);
      if (instr.oe_bit) {
        ctx.UpdateXerOv(ComputeSignedAddOverflow32(b, b.Not(a), rhs, res));
      }
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kSubfc: {
      hir::HIRValue* a = ctx.LoadGpr(instr.ra);
      hir::HIRValue* rhs = ctx.LoadGpr(instr.rb);
      hir::HIRValue* res = b.Sub(rhs, a);
      ctx.StoreXerCa(ComputeCarrySub32(b, b.Truncate(rhs, hir::TypeName::kInt32), a));
      ctx.StoreGpr(instr.rd, res);
      if (instr.oe_bit) {
        ctx.UpdateXerOv(ComputeSignedAddOverflow32(b, b.Not(a), rhs, res));
      }
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kSubfe: {
      hir::HIRValue* not_a = b.Not(ctx.LoadGpr(instr.ra));
      hir::HIRValue* rhs = ctx.LoadGpr(instr.rb);
      hir::HIRValue* ca = ctx.LoadXerCa();
      hir::HIRValue* res = b.AddWithCarry(not_a, rhs, ca);
      ctx.StoreXerCa(
          ComputeCarryAddWithCarry32(b, not_a, b.Truncate(rhs, hir::TypeName::kInt32), ca));
      ctx.StoreGpr(instr.rd, res);
      if (instr.oe_bit) {
        ctx.UpdateXerOv(ComputeSignedAddOverflow32(b, not_a, rhs, res));
      }
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kSubfme: {
      hir::HIRValue* not_a = b.Not(ctx.LoadGpr(instr.ra));
      hir::HIRValue* neg1 = b.LoadConstantInt64(-1);
      hir::HIRValue* ca = ctx.LoadXerCa();
      hir::HIRValue* res = b.AddWithCarry(not_a, neg1, ca);
      ctx.StoreXerCa(ComputeCarryAddWithCarry32(b, not_a, b.LoadConstantInt32(-1), ca));
      ctx.StoreGpr(instr.rd, res);
      if (instr.oe_bit) {
        ctx.UpdateXerOv(ComputeSignedAddOverflow32(b, not_a, neg1, res));
      }
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kSubfze: {
      hir::HIRValue* not_a = b.Not(ctx.LoadGpr(instr.ra));
      hir::HIRValue* zero = b.LoadConstantUint64(0ULL);
      hir::HIRValue* ca = ctx.LoadXerCa();
      hir::HIRValue* res = b.AddWithCarry(not_a, zero, ca);
      ctx.StoreXerCa(ComputeCarryAddWithCarry32(b, not_a, b.LoadConstantUint32(0U), ca));
      ctx.StoreGpr(instr.rd, res);
      if (instr.oe_bit) {
        ctx.UpdateXerOv(ComputeSignedAddOverflow32(b, not_a, zero, res));
      }
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kNeg: {
      hir::HIRValue* a = ctx.LoadGpr(instr.ra);
      hir::HIRValue* res = b.Neg(a);
      ctx.StoreGpr(instr.rd, res);
      if (instr.oe_bit) {
        ctx.UpdateXerOv(b.CompareEq(b.Truncate(a, hir::TypeName::kInt32),
                                    b.LoadConstantInt32(std::numeric_limits<std::int32_t>::min())));
      }
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }

    // ---- Integer Multiply & Divide ----
    case PpcOpcode::kMullw: {
      hir::HIRValue* a = b.SignExtend(b.Truncate(ctx.LoadGpr(instr.ra), hir::TypeName::kInt32),
                                      hir::TypeName::kInt64);
      hir::HIRValue* rhs = b.SignExtend(b.Truncate(ctx.LoadGpr(instr.rb), hir::TypeName::kInt32),
                                        hir::TypeName::kInt64);
      hir::HIRValue* prod = b.Mul(a, rhs);
      ctx.StoreGpr(instr.rd, prod);
      if (instr.oe_bit) {
        hir::HIRValue* sext32 =
            b.SignExtend(b.Truncate(prod, hir::TypeName::kInt32), hir::TypeName::kInt64);
        ctx.UpdateXerOv(b.CompareNe(prod, sext32));
      }
      if (instr.rc_bit) {
        ctx.UpdateCr0(prod);
      }
      return true;
    }
    case PpcOpcode::kMulhw:
    case PpcOpcode::kMulhwu: {
      const bool is_u = instr.opcode == PpcOpcode::kMulhwu;
      hir::HIRValue* a32 = b.Truncate(ctx.LoadGpr(instr.ra), hir::TypeName::kInt32);
      hir::HIRValue* b32 = b.Truncate(ctx.LoadGpr(instr.rb), hir::TypeName::kInt32);
      hir::HIRValue* hi32 = b.MulHi(a32, b32, is_u);
      hir::HIRValue* res = is_u ? b.ZeroExtend(hi32, hir::TypeName::kInt64)
                                : b.SignExtend(hi32, hir::TypeName::kInt64);
      ctx.StoreGpr(instr.rd, res);
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kMulld: {
      hir::HIRValue* a = ctx.LoadGpr(instr.ra);
      hir::HIRValue* rhs = ctx.LoadGpr(instr.rb);
      hir::HIRValue* lo = b.Mul(a, rhs);
      ctx.StoreGpr(instr.rd, lo);
      if (instr.oe_bit) {
        hir::HIRValue* hi = b.MulHi(a, rhs, false);
        hir::HIRValue* sign = b.Sha(lo, b.LoadConstantUint8(63U));
        ctx.UpdateXerOv(b.CompareNe(hi, sign));
      }
      if (instr.rc_bit) {
        ctx.UpdateCr0(lo);
      }
      return true;
    }
    case PpcOpcode::kMulhd:
    case PpcOpcode::kMulhdu: {
      const bool is_u = instr.opcode == PpcOpcode::kMulhdu;
      hir::HIRValue* res = b.MulHi(ctx.LoadGpr(instr.ra), ctx.LoadGpr(instr.rb), is_u);
      ctx.StoreGpr(instr.rd, res);
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kDivw:
    case PpcOpcode::kDivwu: {
      const bool is_u = instr.opcode == PpcOpcode::kDivwu;
      hir::HIRValue* a32 = b.Truncate(ctx.LoadGpr(instr.ra), hir::TypeName::kInt32);
      hir::HIRValue* b32 = b.Truncate(ctx.LoadGpr(instr.rb), hir::TypeName::kInt32);
      hir::HIRValue* is_zero = b.CompareEq(b32, b.LoadConstantInt32(0));
      hir::HIRValue* bad = is_zero;
      if (!is_u) {
        hir::HIRValue* min_ov =
            b.And(b.CompareEq(a32, b.LoadConstantInt32(std::numeric_limits<std::int32_t>::min())),
                  b.CompareEq(b32, b.LoadConstantInt32(-1)));
        bad = b.Or(is_zero, min_ov);
      }
      hir::HIRValue* safe_b = b.Select(bad, b.LoadConstantInt32(1), b32);
      hir::HIRValue* q32 = b.Select(bad, b.LoadConstantInt32(0), b.Div(a32, safe_b, is_u));
      hir::HIRValue* res = is_u ? b.ZeroExtend(q32, hir::TypeName::kInt64)
                                : b.SignExtend(q32, hir::TypeName::kInt64);
      ctx.StoreGpr(instr.rd, res);
      if (instr.oe_bit) {
        ctx.UpdateXerOv(bad);
      }
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kDivd:
    case PpcOpcode::kDivdu: {
      const bool is_u = instr.opcode == PpcOpcode::kDivdu;
      hir::HIRValue* a64 = ctx.LoadGpr(instr.ra);
      hir::HIRValue* b64 = ctx.LoadGpr(instr.rb);
      hir::HIRValue* is_zero = b.CompareEq(b64, b.LoadConstantInt64(0));
      hir::HIRValue* bad = is_zero;
      if (!is_u) {
        hir::HIRValue* min_ov =
            b.And(b.CompareEq(a64, b.LoadConstantInt64(std::numeric_limits<std::int64_t>::min())),
                  b.CompareEq(b64, b.LoadConstantInt64(-1)));
        bad = b.Or(is_zero, min_ov);
      }
      hir::HIRValue* safe_b = b.Select(bad, b.LoadConstantInt64(1), b64);
      hir::HIRValue* res = b.Select(bad, b.LoadConstantInt64(0), b.Div(a64, safe_b, is_u));
      ctx.StoreGpr(instr.rd, res);
      if (instr.oe_bit) {
        ctx.UpdateXerOv(bad);
      }
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }

    // ---- Integer Compare ----
    case PpcOpcode::kCmpi: {
      if (instr.l_bit != 0U) {
        EmitCompare(ctx, instr.rd, ctx.LoadGpr(instr.ra), b.LoadConstantInt64(instr.simm), false);
      } else {
        EmitCompare(ctx, instr.rd, b.Truncate(ctx.LoadGpr(instr.ra), hir::TypeName::kInt32),
                    b.LoadConstantInt32(instr.simm), false);
      }
      return true;
    }
    case PpcOpcode::kCmpli: {
      if (instr.l_bit != 0U) {
        EmitCompare(ctx, instr.rd, ctx.LoadGpr(instr.ra), b.LoadConstantUint64(instr.uimm), true);
      } else {
        EmitCompare(ctx, instr.rd, b.Truncate(ctx.LoadGpr(instr.ra), hir::TypeName::kInt32),
                    b.LoadConstantUint32(instr.uimm), true);
      }
      return true;
    }
    case PpcOpcode::kCmp:
    case PpcOpcode::kCmpl: {
      const bool is_u = instr.opcode == PpcOpcode::kCmpl;
      if (instr.l_bit != 0U) {
        EmitCompare(ctx, instr.rd, ctx.LoadGpr(instr.ra), ctx.LoadGpr(instr.rb), is_u);
      } else {
        EmitCompare(ctx, instr.rd, b.Truncate(ctx.LoadGpr(instr.ra), hir::TypeName::kInt32),
                    b.Truncate(ctx.LoadGpr(instr.rb), hir::TypeName::kInt32), is_u);
      }
      return true;
    }
    case PpcOpcode::kCmpb: {
      // Compare each of the 8 bytes of rs and rb independently; output 0xFF if equal else 0x00.
      hir::HIRValue* rs = ctx.LoadGpr(instr.rs);
      hir::HIRValue* rb = ctx.LoadGpr(instr.rb);
      hir::HIRValue* acc = b.LoadConstantUint64(0ULL);
      for (std::uint32_t byte_i = 0U; byte_i < 8U; ++byte_i) {
        const auto sh = static_cast<std::uint8_t>(byte_i * 8U);
        hir::HIRValue* s_byte =
            b.Truncate(sh == 0U ? rs : b.Shr(rs, b.LoadConstantUint8(sh)), hir::TypeName::kInt8);
        hir::HIRValue* b_byte =
            b.Truncate(sh == 0U ? rb : b.Shr(rb, b.LoadConstantUint8(sh)), hir::TypeName::kInt8);
        hir::HIRValue* eq = b.CompareEq(s_byte, b_byte);
        hir::HIRValue* mask =
            b.Select(eq, b.LoadConstantUint64(0xFFULL << sh), b.LoadConstantUint64(0ULL));
        acc = b.Or(acc, mask);
      }
      ctx.StoreGpr(instr.ra, acc);
      return true;
    }

    // ---- Integer Logical & Bit Manipulation ----
    case PpcOpcode::kOri: {
      if (instr.ra == 0U && instr.rs == 0U && instr.uimm == 0U) {
        b.Nop();
        return true;
      }
      hir::HIRValue* res = b.Or(ctx.LoadGpr(instr.rs), b.LoadConstantUint64(instr.uimm));
      ctx.StoreGpr(instr.ra, res);
      return true;
    }
    case PpcOpcode::kOris: {
      hir::HIRValue* res =
          b.Or(ctx.LoadGpr(instr.rs),
               b.LoadConstantUint64(static_cast<std::uint64_t>(instr.uimm) << 16U));
      ctx.StoreGpr(instr.ra, res);
      return true;
    }
    case PpcOpcode::kXori: {
      hir::HIRValue* res = b.Xor(ctx.LoadGpr(instr.rs), b.LoadConstantUint64(instr.uimm));
      ctx.StoreGpr(instr.ra, res);
      return true;
    }
    case PpcOpcode::kXoris: {
      hir::HIRValue* res =
          b.Xor(ctx.LoadGpr(instr.rs),
                b.LoadConstantUint64(static_cast<std::uint64_t>(instr.uimm) << 16U));
      ctx.StoreGpr(instr.ra, res);
      return true;
    }
    case PpcOpcode::kAndiDot: {
      hir::HIRValue* res = b.And(ctx.LoadGpr(instr.rs), b.LoadConstantUint64(instr.uimm));
      ctx.StoreGpr(instr.ra, res);
      ctx.UpdateCr0(res);
      return true;
    }
    case PpcOpcode::kAndisDot: {
      hir::HIRValue* res =
          b.And(ctx.LoadGpr(instr.rs),
                b.LoadConstantUint64(static_cast<std::uint64_t>(instr.uimm) << 16U));
      ctx.StoreGpr(instr.ra, res);
      ctx.UpdateCr0(res);
      return true;
    }
    case PpcOpcode::kAnd:
    case PpcOpcode::kAndc:
    case PpcOpcode::kOr:
    case PpcOpcode::kOrc:
    case PpcOpcode::kXor:
    case PpcOpcode::kNand:
    case PpcOpcode::kNor:
    case PpcOpcode::kEqv: {
      hir::HIRValue* rs = ctx.LoadGpr(instr.rs);
      hir::HIRValue* rb = ctx.LoadGpr(instr.rb);
      hir::HIRValue* res = nullptr;
      switch (instr.opcode) {
        case PpcOpcode::kAnd:
          res = b.And(rs, rb);
          break;
        case PpcOpcode::kAndc:
          res = b.And(rs, b.Not(rb));
          break;
        case PpcOpcode::kOr:
          res = (instr.rs == instr.rb) ? rs : b.Or(rs, rb);
          break;
        case PpcOpcode::kOrc:
          res = b.Or(rs, b.Not(rb));
          break;
        case PpcOpcode::kXor:
          res = b.Xor(rs, rb);
          break;
        case PpcOpcode::kNand:
          res = b.Not(b.And(rs, rb));
          break;
        case PpcOpcode::kNor:
          res = b.Not(b.Or(rs, rb));
          break;
        case PpcOpcode::kEqv:
          res = b.Not(b.Xor(rs, rb));
          break;
        default:
          return false;
      }
      ctx.StoreGpr(instr.ra, res);
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kExtsb: {
      hir::HIRValue* res = b.SignExtend(b.Truncate(ctx.LoadGpr(instr.rs), hir::TypeName::kInt8),
                                        hir::TypeName::kInt64);
      ctx.StoreGpr(instr.ra, res);
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kExtsh: {
      hir::HIRValue* res = b.SignExtend(b.Truncate(ctx.LoadGpr(instr.rs), hir::TypeName::kInt16),
                                        hir::TypeName::kInt64);
      ctx.StoreGpr(instr.ra, res);
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kExtsw: {
      hir::HIRValue* res = b.SignExtend(b.Truncate(ctx.LoadGpr(instr.rs), hir::TypeName::kInt32),
                                        hir::TypeName::kInt64);
      ctx.StoreGpr(instr.ra, res);
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kCntlzw: {
      hir::HIRValue* clz32 =
          b.CountLeadingZeros(b.Truncate(ctx.LoadGpr(instr.rs), hir::TypeName::kInt32));
      hir::HIRValue* res = b.ZeroExtend(clz32, hir::TypeName::kInt64);
      ctx.StoreGpr(instr.ra, res);
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kCntlzd: {
      hir::HIRValue* res = b.CountLeadingZeros(ctx.LoadGpr(instr.rs));
      ctx.StoreGpr(instr.ra, res);
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kPopcntb: {
      // PowerPC popcntb counts 1-bits independently in each of the 8 bytes via SWAR.
      hir::HIRValue* x = ctx.LoadGpr(instr.rs);
      x = b.Sub(
          x, b.And(b.Shr(x, b.LoadConstantUint8(1U)), b.LoadConstantUint64(0x5555555555555555ULL)));
      x = b.Add(
          b.And(x, b.LoadConstantUint64(0x3333333333333333ULL)),
          b.And(b.Shr(x, b.LoadConstantUint8(2U)), b.LoadConstantUint64(0x3333333333333333ULL)));
      x = b.And(b.Add(x, b.Shr(x, b.LoadConstantUint8(4U))),
                b.LoadConstantUint64(0x0F0F0F0F0F0F0F0FULL));
      ctx.StoreGpr(instr.ra, x);
      return true;
    }

    // ---- Integer Rotate & Shift ----
    case PpcOpcode::kRlwimi:
    case PpcOpcode::kRlwinm:
    case PpcOpcode::kRlwnm:
      EmitRotate32(ctx, instr);
      return true;

    case PpcOpcode::kRldicl:
    case PpcOpcode::kRldicr:
    case PpcOpcode::kRldic:
    case PpcOpcode::kRldimi:
    case PpcOpcode::kRldcl:
    case PpcOpcode::kRldcr:
      EmitRotate64(ctx, instr);
      return true;

    case PpcOpcode::kSlw:
    case PpcOpcode::kSrw: {
      hir::HIRValue* rs32 = b.Truncate(ctx.LoadGpr(instr.rs), hir::TypeName::kInt32);
      hir::HIRValue* sh6 = b.And(b.Truncate(ctx.LoadGpr(instr.rb), hir::TypeName::kInt8),
                                 b.LoadConstantUint8(0x3FU));
      hir::HIRValue* in_range = b.CompareUlt(sh6, b.LoadConstantUint8(32U));
      hir::HIRValue* shifted =
          (instr.opcode == PpcOpcode::kSlw) ? b.Shl(rs32, sh6) : b.Shr(rs32, sh6);
      hir::HIRValue* res32 = b.Select(in_range, shifted, b.LoadConstantUint32(0U));
      hir::HIRValue* res = b.ZeroExtend(res32, hir::TypeName::kInt64);
      ctx.StoreGpr(instr.ra, res);
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kSrawi: {
      hir::HIRValue* rs32 = b.Truncate(ctx.LoadGpr(instr.rs), hir::TypeName::kInt32);
      hir::HIRValue* res32 = rs32;
      hir::HIRValue* ca = b.LoadConstantUint8(0U);
      if (instr.sh != 0U) {
        res32 = b.Sha(rs32, b.LoadConstantUint8(instr.sh));
        const std::uint32_t lost_mask = (1U << instr.sh) - 1U;
        hir::HIRValue* is_neg = b.CompareSlt(rs32, b.LoadConstantInt32(0));
        hir::HIRValue* has_lost =
            b.CompareNe(b.And(rs32, b.LoadConstantUint32(lost_mask)), b.LoadConstantUint32(0U));
        ca = b.And(is_neg, has_lost);
      }
      hir::HIRValue* res = b.SignExtend(res32, hir::TypeName::kInt64);
      ctx.StoreXerCa(ca);
      ctx.StoreGpr(instr.ra, res);
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kSraw: {
      hir::HIRValue* rs32 = b.Truncate(ctx.LoadGpr(instr.rs), hir::TypeName::kInt32);
      hir::HIRValue* sh6 = b.And(b.Truncate(ctx.LoadGpr(instr.rb), hir::TypeName::kInt8),
                                 b.LoadConstantUint8(0x3FU));
      hir::HIRValue* in_range = b.CompareUlt(sh6, b.LoadConstantUint8(32U));
      hir::HIRValue* sh_clamped = b.Select(in_range, sh6, b.LoadConstantUint8(31U));
      hir::HIRValue* res32 = b.Sha(rs32, sh_clamped);
      hir::HIRValue* is_neg = b.CompareSlt(rs32, b.LoadConstantInt32(0));
      hir::HIRValue* lost_mask =
          b.Sub(b.Shl(b.LoadConstantUint32(1U), sh_clamped), b.LoadConstantUint32(1U));
      hir::HIRValue* lost_in_range = b.CompareNe(b.And(rs32, lost_mask), b.LoadConstantUint32(0U));
      // When sh6 >= 32, any negative value has bit 31 == 1 shifted out -> CA = is_neg.
      hir::HIRValue* ca = b.And(is_neg, b.Select(in_range, lost_in_range, b.LoadConstantUint8(1U)));
      hir::HIRValue* res = b.SignExtend(res32, hir::TypeName::kInt64);
      ctx.StoreXerCa(ca);
      ctx.StoreGpr(instr.ra, res);
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kSld:
    case PpcOpcode::kSrd: {
      hir::HIRValue* rs = ctx.LoadGpr(instr.rs);
      hir::HIRValue* sh7 = b.And(b.Truncate(ctx.LoadGpr(instr.rb), hir::TypeName::kInt8),
                                 b.LoadConstantUint8(0x7FU));
      hir::HIRValue* in_range = b.CompareUlt(sh7, b.LoadConstantUint8(64U));
      hir::HIRValue* shifted = (instr.opcode == PpcOpcode::kSld) ? b.Shl(rs, sh7) : b.Shr(rs, sh7);
      hir::HIRValue* res = b.Select(in_range, shifted, b.LoadConstantUint64(0ULL));
      ctx.StoreGpr(instr.ra, res);
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kSradi: {
      hir::HIRValue* rs = ctx.LoadGpr(instr.rs);
      hir::HIRValue* res = rs;
      hir::HIRValue* ca = b.LoadConstantUint8(0U);
      if (instr.sh != 0U) {
        res = b.Sha(rs, b.LoadConstantUint8(instr.sh));
        const std::uint64_t lost_mask = (1ULL << instr.sh) - 1ULL;
        hir::HIRValue* is_neg = b.CompareSlt(rs, b.LoadConstantInt64(0));
        hir::HIRValue* has_lost =
            b.CompareNe(b.And(rs, b.LoadConstantUint64(lost_mask)), b.LoadConstantUint64(0ULL));
        ca = b.And(is_neg, has_lost);
      }
      ctx.StoreXerCa(ca);
      ctx.StoreGpr(instr.ra, res);
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }
    case PpcOpcode::kSrad: {
      hir::HIRValue* rs = ctx.LoadGpr(instr.rs);
      hir::HIRValue* sh7 = b.And(b.Truncate(ctx.LoadGpr(instr.rb), hir::TypeName::kInt8),
                                 b.LoadConstantUint8(0x7FU));
      hir::HIRValue* in_range = b.CompareUlt(sh7, b.LoadConstantUint8(64U));
      hir::HIRValue* sh_clamped = b.Select(in_range, sh7, b.LoadConstantUint8(63U));
      hir::HIRValue* res = b.Sha(rs, sh_clamped);
      hir::HIRValue* is_neg = b.CompareSlt(rs, b.LoadConstantInt64(0));
      hir::HIRValue* lost_mask =
          b.Sub(b.Shl(b.LoadConstantUint64(1ULL), sh_clamped), b.LoadConstantUint64(1ULL));
      hir::HIRValue* lost_in_range = b.CompareNe(b.And(rs, lost_mask), b.LoadConstantUint64(0ULL));
      hir::HIRValue* ca = b.And(is_neg, b.Select(in_range, lost_in_range, b.LoadConstantUint8(1U)));
      ctx.StoreXerCa(ca);
      ctx.StoreGpr(instr.ra, res);
      if (instr.rc_bit) {
        ctx.UpdateCr0(res);
      }
      return true;
    }

    // ---- System / SPR / CR / MSR / Timebase ----
    case PpcOpcode::kMfcr:
    case PpcOpcode::kMfocrf:
      EmitMfcrOrMfocrf(ctx, instr);
      return true;
    case PpcOpcode::kMtcrf:
    case PpcOpcode::kMtocrf:
      EmitMtcrfOrMtocrf(ctx, instr);
      return true;
    case PpcOpcode::kMcrxr: {
      ctx.StoreCrBits(instr.rd, ctx.LoadXerSo(), ctx.LoadXerOv(), ctx.LoadXerCa(),
                      b.LoadConstantUint8(0U));
      hir::HIRValue* zero8 = b.LoadConstantUint8(0U);
      ctx.StoreXerSo(zero8);
      ctx.StoreXerOv(zero8);
      ctx.StoreXerCa(zero8);
      return true;
    }
    case PpcOpcode::kMfspr:
      EmitMfspr(ctx, instr);
      return true;
    case PpcOpcode::kMtspr:
      EmitMtspr(ctx, instr);
      return true;
    case PpcOpcode::kMftb: {
      hir::HIRValue* clk = b.LoadClock();
      hir::HIRValue* res = (instr.spr == 269U) ? b.Shr(clk, b.LoadConstantUint8(32U)) : clk;
      ctx.StoreGpr(instr.rd, res);
      return true;
    }
    case PpcOpcode::kMfmsr:
      ctx.StoreGpr(instr.rd, b.ZeroExtend(ctx.LoadMsr(), hir::TypeName::kInt64));
      return true;
    case PpcOpcode::kMtmsr:
    case PpcOpcode::kMtmsrd:
      ctx.StoreMsr(b.Truncate(ctx.LoadGpr(instr.rs), hir::TypeName::kInt32));
      return true;
    case PpcOpcode::kMfsr:
    case PpcOpcode::kMfsrin:
    case PpcOpcode::kSlbmfev:
    case PpcOpcode::kSlbmfee:
    case PpcOpcode::kEciwx:
      ctx.StoreGpr(instr.rd, b.LoadConstantUint64(0ULL));
      return true;
    case PpcOpcode::kMtsr:
    case PpcOpcode::kMtsrin:
    case PpcOpcode::kTlbie:
    case PpcOpcode::kTlbia:
    case PpcOpcode::kTlbsync:
    case PpcOpcode::kSlbie:
    case PpcOpcode::kSlbia:
    case PpcOpcode::kSlbmte:
    case PpcOpcode::kEcowx:
      b.Nop();
      return true;

    default:
      return false;
  }
}

}  // namespace xello::cpu::ppc::detail
