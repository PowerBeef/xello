// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/hir/hir_types.h"
#include "xello/cpu/ppc/ppc_opcode.h"

#include "ppc_emit_internal.h"

#include <array>
#include <cstdint>

namespace xello::cpu::ppc::detail {

namespace {

// Under Xello's Xenia-compatible REV32 Vec128 storage layout:
//   - 32-bit words [0..3] sit directly at host u32[0..3] / f32[0..3] (X, Y, Z, W).
//   - PPC 16-bit halfword `h` sits at host halfword `h ^ 1`.
//   - PPC 8-bit byte `p` sits at host byte `p ^ 3`.

// Base byte-index table for lvsl (sh=0): host byte `p ^ 3` holds PPC byte index `p`.
constexpr hir::Vec128 k_lvsl_base =
    hir::Vec128::FromBytes({3U, 2U, 1U, 0U, 7U, 6U, 5U, 4U, 11U, 10U, 9U, 8U, 15U, 14U, 13U, 12U});

// Base byte-index table for lvsr (sh=0): host byte `p ^ 3` holds `16 + p`.
constexpr hir::Vec128 k_lvsr_base = hir::Vec128::FromBytes(
    {19U, 18U, 17U, 16U, 23U, 22U, 21U, 20U, 27U, 26U, 25U, 24U, 31U, 30U, 29U, 28U});

// Maps Xello's REV32 Vec128 storage into linear host byte order {B[0], B[1], ..., B[15]} so
// little-endian 8/4/2/1-byte host stores write exact big-endian guest bytes without byte swaps.
constexpr hir::Vec128 k_rev32_to_linear =
    hir::Vec128::FromBytes({3U, 2U, 1U, 0U, 7U, 6U, 5U, 4U, 11U, 10U, 9U, 8U, 15U, 14U, 13U, 12U});

// Linear indices 16..31 used to compute `16 + k - sh` for stvrx* right-tail extraction.
constexpr hir::Vec128 k_linear_plus_16 = hir::Vec128::FromBytes(
    {16U, 17U, 18U, 19U, 20U, 21U, 22U, 23U, 24U, 25U, 26U, 27U, 28U, 29U, 30U, 31U});

// [P0-PPC-03]: Emits exact byte-granular 8/4/2/1-byte stores for `count32` in [1..15] bytes from
// linear byte vector `raw = {src[0], src[1], ..., src[15]}` into `[base_ea, base_ea + count32)`.
// Never reads or writes bytes outside `[base_ea, base_ea + count32)`, eliminating the non-atomic
// 16-byte RMW race against concurrent threads touching adjacent bytes in the same 16B line!
void EmitLinearByteGranularStore(hir::HIRBuilder& b, hir::HIRValue* base_ea, hir::HIRValue* raw,
                                 hir::HIRValue* count32) {
  hir::HIRValue* lo64 = b.VecExtract(raw, 0U, hir::VecLaneType::kUint64);
  hir::HIRValue* hi64 = b.VecExtract(raw, 1U, hir::VecLaneType::kUint64);
  hir::HIRValue* zero32 = b.LoadConstantUint32(0U);

  // Bit 3: 8 bytes at offset 0.
  {
    hir::HIRLabel* skip8 = b.NewLabel("stvx_skip8");
    hir::HIRValue* has8 = b.CompareNe(b.And(count32, b.LoadConstantUint32(8U)), zero32);
    b.BranchFalse(has8, skip8);
    b.Store(base_ea, lo64, hir::MemFlags::kNone);
    b.Branch(skip8);
    b.MarkLabel(skip8);
  }

  // Bit 2: 4 bytes at off4 = count & 8 (0 or 8).
  {
    hir::HIRLabel* skip4 = b.NewLabel("stvx_skip4");
    hir::HIRValue* has4 = b.CompareNe(b.And(count32, b.LoadConstantUint32(4U)), zero32);
    b.BranchFalse(has4, skip4);
    hir::HIRValue* off4 = b.And(count32, b.LoadConstantUint32(8U));
    hir::HIRValue* in_hi = b.CompareNe(off4, zero32);
    hir::HIRValue* word64 = b.Select(in_hi, hi64, lo64);
    hir::HIRValue* val32 = b.Truncate(word64, hir::TypeName::kInt32);
    b.Store(b.Add(base_ea, off4), val32, hir::MemFlags::kNone);
    b.Branch(skip4);
    b.MarkLabel(skip4);
  }

  // Bit 1: 2 bytes at off2 = count & 12 (0, 4, 8, or 12).
  {
    hir::HIRLabel* skip2 = b.NewLabel("stvx_skip2");
    hir::HIRValue* has2 = b.CompareNe(b.And(count32, b.LoadConstantUint32(2U)), zero32);
    b.BranchFalse(has2, skip2);
    hir::HIRValue* off2 = b.And(count32, b.LoadConstantUint32(12U));
    hir::HIRValue* in_hi = b.CompareNe(b.And(off2, b.LoadConstantUint32(8U)), zero32);
    hir::HIRValue* word64 = b.Select(in_hi, hi64, lo64);
    hir::HIRValue* shift64 =
        b.ZeroExtend(b.Shl(b.And(off2, b.LoadConstantUint32(7U)), b.LoadConstantUint8(3U)),
                     hir::TypeName::kInt64);
    hir::HIRValue* val16 = b.Truncate(b.Shr(word64, shift64), hir::TypeName::kInt16);
    b.Store(b.Add(base_ea, off2), val16, hir::MemFlags::kNone);
    b.Branch(skip2);
    b.MarkLabel(skip2);
  }

  // Bit 0: 1 byte at off1 = count & 14 (0, 2, 4, 6, 8, 10, 12, or 14).
  {
    hir::HIRLabel* skip1 = b.NewLabel("stvx_skip1");
    hir::HIRValue* has1 = b.CompareNe(b.And(count32, b.LoadConstantUint32(1U)), zero32);
    b.BranchFalse(has1, skip1);
    hir::HIRValue* off1 = b.And(count32, b.LoadConstantUint32(14U));
    hir::HIRValue* in_hi = b.CompareNe(b.And(off1, b.LoadConstantUint32(8U)), zero32);
    hir::HIRValue* word64 = b.Select(in_hi, hi64, lo64);
    hir::HIRValue* shift64 =
        b.ZeroExtend(b.Shl(b.And(off1, b.LoadConstantUint32(7U)), b.LoadConstantUint8(3U)),
                     hir::TypeName::kInt64);
    hir::HIRValue* val8 = b.Truncate(b.Shr(word64, shift64), hir::TypeName::kInt8);
    b.Store(b.Add(base_ea, off1), val8, hir::MemFlags::kNone);
    b.Branch(skip1);
    b.MarkLabel(skip1);
  }
}

[[nodiscard]] constexpr hir::Vec128 MakeSplatU16(std::uint16_t v) noexcept {
  const std::uint32_t pair = static_cast<std::uint32_t>(v) | (static_cast<std::uint32_t>(v) << 16U);
  return hir::Vec128::SplatU32(pair);
}

// Converts a PPC big-endian 16-byte permute index array `ppc_indices[0..15]` (values in 0..31)
// into a host NEON TBL control vector honoring `host_byte = ppc_byte ^ 3`.
[[nodiscard]] constexpr hir::Vec128 MakeHostPermuteFromPpcBytes(
    std::array<std::uint8_t, 16> ppc_indices) noexcept {
  std::array<std::uint8_t, 16> host{};
  for (std::size_t p = 0U; p < 16U; ++p) {
    host[p ^ 3U] = static_cast<std::uint8_t>((ppc_indices[p] & 0x1FU) ^ 3U);
  }
  return hir::Vec128::FromBytes(host);
}

// Converts PPC word-level permute indices `ppc_words[0..3]` (0..3 = va, 4..7 = vb) into a host
// NEON TBL control vector.
[[nodiscard]] constexpr hir::Vec128 MakeHostPermuteFromWords(
    std::array<std::uint8_t, 4> words) noexcept {
  std::array<std::uint8_t, 16> host{};
  for (std::size_t w = 0U; w < 4U; ++w) {
    const auto base = static_cast<std::uint8_t>((words[w] & 7U) * 4U);
    host[w * 4U + 0U] = static_cast<std::uint8_t>(base + 0U);
    host[w * 4U + 1U] = static_cast<std::uint8_t>(base + 1U);
    host[w * 4U + 2U] = static_cast<std::uint8_t>(base + 2U);
    host[w * 4U + 3U] = static_cast<std::uint8_t>(base + 3U);
  }
  return hir::Vec128::FromBytes(host);
}

// Converts PPC vpermwi128 8-bit immediate (`[X:7..6][Y:5..4][Z:3..2][W:1..0]`) into HIR
// VecSwizzle mask (`[W:7..6][Z:5..4][Y:3..2][X:1..0]`).
[[nodiscard]] constexpr std::uint8_t ConvertPermWiToSwizzle(std::uint8_t perm) noexcept {
  const std::uint32_t p = perm;
  return static_cast<std::uint8_t>(((p >> 6U) & 3U) | (((p >> 4U) & 3U) << 2U) |
                                   (((p >> 2U) & 3U) << 4U) | ((p & 3U) << 6U));
}

[[nodiscard]] hir::HIRValue* EmitVpermHelper(hir::HIRBuilder& b, hir::HIRValue* va,
                                             hir::HIRValue* vb, hir::HIRValue* vc) {
  // Mask to 5 bits (PPC ignores top 3 bits; ARM64 TBL zeroes indices >= 32) and XOR with 3 for
  // REV32 byte layout.
  hir::HIRValue* masked = b.VecAnd(vc, b.LoadConstantVec128(hir::Vec128::SplatU8(0x1FU)));
  hir::HIRValue* ctrl = b.VecXor(masked, b.LoadConstantVec128(hir::Vec128::SplatU8(0x03U)));
  return b.VecPermute(va, vb, ctrl);
}

void EmitVmxCompare(PpcEmitContext& ctx, const DecodedInstr& instr, hir::Opcode cmp_op,
                    hir::VecLaneType lane) {
  auto& b = ctx.Builder();
  const hir::ArithFlags flags = instr.rc_bit ? hir::ArithFlags::kRecordCr6 : hir::ArithFlags::kNone;
  hir::HIRValue* va = ctx.LoadVr(instr.va);
  hir::HIRValue* vb = ctx.LoadVr(instr.vb);
  hir::HIRValue* res = nullptr;
  if (cmp_op == hir::Opcode::kVecCompareEq) {
    res = b.VecCompareEq(va, vb, lane, flags);
  } else if (cmp_op == hir::Opcode::kVecCompareGt) {
    res = b.VecCompareGt(va, vb, lane, flags);
  } else {
    res = b.VecCompareGe(va, vb, lane, flags);
  }
  ctx.StoreVr(instr.vd, res);
  if (instr.rc_bit) {
    hir::HIRValue* cr6 = b.VecCompareCr6(res, lane);
    ctx.StoreCrField(6U, b.ZeroExtend(cr6, hir::TypeName::kInt32));
  }
}

void EmitVmxBoundsCompareFp(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  hir::HIRValue* va = ctx.LoadVr(instr.va);
  hir::HIRValue* vb = ctx.LoadVr(instr.vb);
  hir::HIRValue* neg_vb = b.VecNeg(vb, hir::VecLaneType::kFloat32);

  // [P1-PPC-04]: PowerISA v2.02 / VMX128 `vcmpbfp[.]` & `vcmpbfp128[.]` IEEE-754 bounds check:
  //   Bit 31 (0x80000000) = !(va <= vb)  == 0x80000000 & ~(vb >= va)
  //   Bit 30 (0x40000000) = !(va >= -vb) == 0x40000000 & ~(va >= -vb)
  // Ordered `>=` evaluates false on NaN in either operand, producing 0xC0000000 (out-of-bounds)
  // and clearing CR6 bit 2 (mask 0x02).
  hir::HIRValue* hi_bit = b.VecAndNot(b.LoadConstantVec128(hir::Vec128::SplatU32(0x80000000U)),
                                      b.VecCompareGe(vb, va, hir::VecLaneType::kFloat32));
  hir::HIRValue* lo_bit = b.VecAndNot(b.LoadConstantVec128(hir::Vec128::SplatU32(0x40000000U)),
                                      b.VecCompareGe(va, neg_vb, hir::VecLaneType::kFloat32));
  hir::HIRValue* res = b.VecOr(hi_bit, lo_bit);
  ctx.StoreVr(instr.vd, res);

  if (instr.rc_bit) {
    // vcmpbfp. sets CR6 bit 2 (0x2 = all lanes 0, i.e., all in-bounds) and clears all other bits.
    hir::HIRValue* cr6_raw = b.VecCompareCr6(res, hir::VecLaneType::kUint32);
    hir::HIRValue* cr6 = b.And(cr6_raw, b.LoadConstantUint8(0x02U));
    ctx.StoreCrField(6U, b.ZeroExtend(cr6, hir::TypeName::kInt32));
  }
}

void EmitVavg(PpcEmitContext& ctx, const DecodedInstr& instr, hir::VecLaneType lane,
              bool is_signed) {
  auto& b = ctx.Builder();
  hir::HIRValue* va = ctx.LoadVr(instr.va);
  hir::HIRValue* vb = ctx.LoadVr(instr.vb);
  // Overflow-free rounding average: (a + b + 1) >> 1 == (a | b) - ((a ^ b) >> 1).
  hir::HIRValue* one = b.LoadConstantUint8(1U);
  hir::HIRValue* or_v = b.VecOr(va, vb);
  hir::HIRValue* xor_v = b.VecXor(va, vb);
  hir::HIRValue* half_xor =
      is_signed ? b.VecShiftArithRight(xor_v, one, lane) : b.VecShiftRight(xor_v, one, lane);
  ctx.StoreVr(instr.vd, b.VecSub(or_v, half_xor, lane));
}

void EmitVrot(PpcEmitContext& ctx, const DecodedInstr& instr, hir::VecLaneType lane,
              std::uint8_t width_bits) {
  auto& b = ctx.Builder();
  hir::HIRValue* va = ctx.LoadVr(instr.va);
  hir::HIRValue* vb = ctx.LoadVr(instr.vb);
  const auto mask_val = static_cast<std::uint8_t>(width_bits - 1U);

  hir::Vec128 mask_vec{};
  hir::Vec128 width_vec{};
  if (width_bits == 8U) {
    mask_vec = hir::Vec128::SplatU8(mask_val);
    width_vec = hir::Vec128::SplatU8(width_bits);
  } else if (width_bits == 16U) {
    mask_vec = MakeSplatU16(mask_val);
    width_vec = MakeSplatU16(width_bits);
  } else {
    mask_vec = hir::Vec128::SplatU32(mask_val);
    width_vec = hir::Vec128::SplatU32(width_bits);
  }

  hir::HIRValue* sh = b.VecAnd(vb, b.LoadConstantVec128(mask_vec));
  // inv = (width - sh) & (width - 1): when sh == 0, inv == 0 so (a << 0) | (a >> 0) == a!
  hir::HIRValue* inv =
      b.VecAnd(b.VecSub(b.LoadConstantVec128(width_vec), sh, lane), b.LoadConstantVec128(mask_vec));
  hir::HIRValue* left = b.VecShiftLeft(va, sh, lane);
  hir::HIRValue* right = b.VecShiftRight(va, inv, lane);
  ctx.StoreVr(instr.vd, b.VecOr(left, right));
}

void EmitVslOrVsr128Bit(PpcEmitContext& ctx, const DecodedInstr& instr, bool is_left) {
  auto& b = ctx.Builder();
  hir::HIRValue* va = ctx.LoadVr(instr.va);
  hir::HIRValue* vb = ctx.LoadVr(instr.vb);
  // PPC byte 15 sits at host byte 12 (15 ^ 3 = 12); low 3 bits hold shift count [0..7].
  hir::HIRValue* sh8 =
      b.And(b.VecExtract(vb, 12U, hir::VecLaneType::kUint8), b.LoadConstantUint8(7U));
  hir::HIRValue* sh32 = b.ZeroExtend(sh8, hir::TypeName::kInt32);
  hir::HIRValue* sh_vec = b.VecSplat(sh32, hir::VecLaneType::kUint32);
  hir::HIRValue* zero_v = b.LoadConstantVec128(hir::Vec128::Zero());

  hir::HIRValue* main_part = is_left ? b.VecShiftLeft(va, sh_vec, hir::VecLaneType::kUint32)
                                     : b.VecShiftRight(va, sh_vec, hir::VecLaneType::kUint32);

  // Pull adjacent word for cross-word bit carry (word[1,2,3,0] for left, word[0,0,1,2] for right).
  const hir::Vec128 neighbor_perm = is_left ? MakeHostPermuteFromWords({1U, 2U, 3U, 4U})
                                            : MakeHostPermuteFromWords({4U, 0U, 1U, 2U});
  hir::HIRValue* neighbor = b.VecPermute(va, zero_v, b.LoadConstantVec128(neighbor_perm));

  hir::HIRValue* is_zero = b.CompareEq(sh8, b.LoadConstantUint8(0U));
  hir::HIRValue* inv32 =
      b.Select(is_zero, b.LoadConstantUint32(0U), b.Sub(b.LoadConstantUint32(32U), sh32));
  hir::HIRValue* inv_vec = b.VecSplat(inv32, hir::VecLaneType::kUint32);
  hir::HIRValue* raw_carry = is_left ? b.VecShiftRight(neighbor, inv_vec, hir::VecLaneType::kUint32)
                                     : b.VecShiftLeft(neighbor, inv_vec, hir::VecLaneType::kUint32);
  hir::HIRValue* non_zero_mask = b.VecCompareGt(sh_vec, zero_v, hir::VecLaneType::kUint32);
  hir::HIRValue* carry = b.VecAnd(raw_carry, non_zero_mask);
  ctx.StoreVr(instr.vd, b.VecOr(main_part, carry));
}

void EmitVsloOrVsro(PpcEmitContext& ctx, const DecodedInstr& instr, bool is_left) {
  auto& b = ctx.Builder();
  hir::HIRValue* va = ctx.LoadVr(instr.va);
  hir::HIRValue* vb = ctx.LoadVr(instr.vb);
  hir::HIRValue* zero_v = b.LoadConstantVec128(hir::Vec128::Zero());
  // Octet shift count lives in bits [121:124] = (ppc_byte[15] >> 3) & 0xF (host byte 12).
  hir::HIRValue* sh8 =
      b.And(b.Shr(b.VecExtract(vb, 12U, hir::VecLaneType::kUint8), b.LoadConstantUint8(3U)),
            b.LoadConstantUint8(0x0FU));
  hir::HIRValue* sh_splat = b.VecSplat(sh8, hir::VecLaneType::kUint8);
  hir::HIRValue* xor3 = b.LoadConstantVec128(hir::Vec128::SplatU8(0x03U));

  if (is_left) {
    hir::HIRValue* ppc_idx =
        b.VecAdd(b.LoadConstantVec128(k_lvsl_base), sh_splat, hir::VecLaneType::kUint8);
    hir::HIRValue* ctrl = b.VecXor(ppc_idx, xor3);
    ctx.StoreVr(instr.vd, b.VecPermute(va, zero_v, ctrl));
  } else {
    hir::HIRValue* ppc_idx =
        b.VecSub(b.LoadConstantVec128(k_lvsr_base), sh_splat, hir::VecLaneType::kUint8);
    hir::HIRValue* ctrl = b.VecXor(ppc_idx, xor3);
    ctx.StoreVr(instr.vd, b.VecPermute(zero_v, va, ctrl));
  }
}

void EmitVmulByteEvenOdd(PpcEmitContext& ctx, const DecodedInstr& instr, bool is_even,
                         bool is_signed) {
  auto& b = ctx.Builder();
  hir::HIRValue* va = ctx.LoadVr(instr.va);
  hir::HIRValue* vb = ctx.LoadVr(instr.vb);
  const auto lane = is_signed ? hir::VecLaneType::kInt16 : hir::VecLaneType::kUint16;
  hir::HIRValue* sh8 = b.LoadConstantUint8(8U);

  auto extract_half = [&](hir::HIRValue* v) -> hir::HIRValue* {
    if (is_even) {
      // PPC even byte sits in the upper 8 bits of every host 16-bit lane.
      return is_signed ? b.VecShiftArithRight(v, sh8, hir::VecLaneType::kInt16)
                       : b.VecShiftRight(v, sh8, hir::VecLaneType::kUint16);
    }
    // PPC odd byte sits in the lower 8 bits of every host 16-bit lane.
    if (is_signed) {
      return b.VecShiftArithRight(b.VecShiftLeft(v, sh8, hir::VecLaneType::kInt16), sh8,
                                  hir::VecLaneType::kInt16);
    }
    return b.VecAnd(v, b.LoadConstantVec128(MakeSplatU16(0x00FFU)));
  };

  ctx.StoreVr(instr.vd, b.VecMul(extract_half(va), extract_half(vb), lane));
}

void EmitVmulHalfEvenOdd(PpcEmitContext& ctx, const DecodedInstr& instr, bool is_even,
                         bool is_signed) {
  auto& b = ctx.Builder();
  hir::HIRValue* va = ctx.LoadVr(instr.va);
  hir::HIRValue* vb = ctx.LoadVr(instr.vb);
  const auto lane = is_signed ? hir::VecLaneType::kInt32 : hir::VecLaneType::kUint32;
  hir::HIRValue* sh16 = b.LoadConstantUint8(16U);

  auto extract_word = [&](hir::HIRValue* v) -> hir::HIRValue* {
    if (is_even) {
      // PPC even halfword sits in the upper 16 bits of every host 32-bit word.
      return is_signed ? b.VecShiftArithRight(v, sh16, hir::VecLaneType::kInt32)
                       : b.VecShiftRight(v, sh16, hir::VecLaneType::kUint32);
    }
    if (is_signed) {
      return b.VecShiftArithRight(b.VecShiftLeft(v, sh16, hir::VecLaneType::kInt32), sh16,
                                  hir::VecLaneType::kInt32);
    }
    return b.VecAnd(v, b.LoadConstantVec128(hir::Vec128::SplatU32(0x0000FFFFU)));
  };

  ctx.StoreVr(instr.vd, b.VecMul(extract_word(va), extract_word(vb), lane));
}

// Latches VSCR.SAT (bit 0) from an i8 boolean (0 or 1) without modifying VSCR.NJ (bit 16).
void LatchVscrSatFromBool(PpcEmitContext& ctx, hir::HIRValue* sat_i8) {
  auto& b = ctx.Builder();
  hir::HIRValue* sat32 = b.ZeroExtend(sat_i8, hir::TypeName::kInt32);
  ctx.StoreVscr(b.Or(ctx.LoadVscr(), sat32));
}

// Latches VSCR.SAT (bit 0) iff any bit in 128-bit `sat_mask` is non-zero.
void LatchVscrSatFromVecMask(PpcEmitContext& ctx, hir::HIRValue* sat_mask) {
  auto& b = ctx.Builder();
  hir::HIRValue* lo = b.VecExtract(sat_mask, 0U, hir::VecLaneType::kUint64);
  hir::HIRValue* hi = b.VecExtract(sat_mask, 1U, hir::VecLaneType::kUint64);
  hir::HIRValue* any = b.CompareNe(b.Or(lo, hi), b.LoadConstantUint64(0ULL));
  LatchVscrSatFromBool(ctx, any);
}

// Saturates a widened exact i64 sum ONCE to signed 32-bit [INT32_MIN, INT32_MAX] per PowerISA
// 2.02 infinite-precision intermediate semantics, returning the i32 result and i8 saturation bit.
[[nodiscard]] hir::HIRValue* SaturateSigned64To32(hir::HIRBuilder& b, hir::HIRValue* sum64,
                                                  hir::HIRValue** out_sat_i8) {
  hir::HIRValue* min_i32 = b.LoadConstantInt64(-2147483648LL);
  hir::HIRValue* max_i32 = b.LoadConstantInt64(2147483647LL);
  hir::HIRValue* too_lo = b.CompareSlt(sum64, min_i32);
  hir::HIRValue* too_hi = b.CompareSgt(sum64, max_i32);
  hir::HIRValue* clamped = b.Select(too_lo, min_i32, b.Select(too_hi, max_i32, sum64));
  if (out_sat_i8 != nullptr) {
    *out_sat_i8 = b.Or(too_lo, too_hi);
  }
  return b.Truncate(clamped, hir::TypeName::kInt32);
}

void EmitVmhaddshs(PpcEmitContext& ctx, const DecodedInstr& instr, bool round) {
  auto& b = ctx.Builder();
  hir::HIRValue* va = ctx.LoadVr(instr.va);
  hir::HIRValue* vb = ctx.LoadVr(instr.vb);
  hir::HIRValue* vc = ctx.LoadVr(instr.vc);
  hir::HIRValue* sh16 = b.LoadConstantUint8(16U);
  hir::HIRValue* sh15 = b.LoadConstantUint8(15U);

  auto compute_half = [&](bool is_even, hir::HIRValue** out_sat_diff) -> hir::HIRValue* {
    auto ext = [&](hir::HIRValue* v) -> hir::HIRValue* {
      return is_even ? b.VecShiftArithRight(v, sh16, hir::VecLaneType::kInt32)
                     : b.VecShiftArithRight(b.VecShiftLeft(v, sh16, hir::VecLaneType::kInt32), sh16,
                                            hir::VecLaneType::kInt32);
    };
    hir::HIRValue* prod = b.VecMul(ext(va), ext(vb), hir::VecLaneType::kInt32);
    if (round) {
      prod = b.VecAdd(prod, b.LoadConstantVec128(hir::Vec128::SplatU32(0x4000U)),
                      hir::VecLaneType::kInt32);
    }
    hir::HIRValue* hi = b.VecShiftArithRight(prod, sh15, hir::VecLaneType::kInt32);
    hir::HIRValue* sum = b.VecAdd(hi, ext(vc), hir::VecLaneType::kInt32);
    hir::HIRValue* clamped = b.VecMin(
        b.VecMax(sum, b.LoadConstantVec128(hir::Vec128::SplatU32(0xFFFF8000U)),
                 hir::VecLaneType::kInt32),
        b.LoadConstantVec128(hir::Vec128::SplatU32(0x00007FFFU)), hir::VecLaneType::kInt32);
    *out_sat_diff = b.VecXor(sum, clamped);
    return clamped;
  };

  hir::HIRValue* even_diff = nullptr;
  hir::HIRValue* odd_diff = nullptr;
  hir::HIRValue* even_clamped =
      b.VecShiftLeft(compute_half(true, &even_diff), sh16, hir::VecLaneType::kUint32);
  hir::HIRValue* odd_clamped = b.VecAnd(compute_half(false, &odd_diff),
                                        b.LoadConstantVec128(hir::Vec128::SplatU32(0x0000FFFFU)));
  LatchVscrSatFromVecMask(ctx, b.VecOr(even_diff, odd_diff));
  ctx.StoreVr(instr.vd, b.VecOr(even_clamped, odd_clamped));
}

void EmitVmsumBytes(PpcEmitContext& ctx, const DecodedInstr& instr, bool signed_a) {
  auto& b = ctx.Builder();
  hir::HIRValue* va = ctx.LoadVr(instr.va);
  hir::HIRValue* vb = ctx.LoadVr(instr.vb);
  hir::HIRValue* vc = ctx.LoadVr(instr.vc);
  const auto lane = signed_a ? hir::VecLaneType::kInt32 : hir::VecLaneType::kUint32;
  hir::HIRValue* mask_ff = b.LoadConstantVec128(hir::Vec128::SplatU32(0x000000FFU));

  auto extract_byte_a = [&](std::uint8_t shift_right) -> hir::HIRValue* {
    if (signed_a) {
      const auto sh_left = static_cast<std::uint8_t>(24U - shift_right);
      hir::HIRValue* l =
          (sh_left == 0U) ? va : b.VecShiftLeft(va, b.LoadConstantUint8(sh_left), lane);
      return b.VecShiftArithRight(l, b.LoadConstantUint8(24U), lane);
    }
    hir::HIRValue* r =
        (shift_right == 0U) ? va : b.VecShiftRight(va, b.LoadConstantUint8(shift_right), lane);
    return b.VecAnd(r, mask_ff);
  };

  auto extract_byte_b = [&](std::uint8_t shift_right) -> hir::HIRValue* {
    hir::HIRValue* r = (shift_right == 0U) ? vb
                                           : b.VecShiftRight(vb, b.LoadConstantUint8(shift_right),
                                                             hir::VecLaneType::kUint32);
    return b.VecAnd(r, mask_ff);
  };

  hir::HIRValue* acc = vc;
  for (const std::uint8_t sh :
       {std::uint8_t{24U}, std::uint8_t{16U}, std::uint8_t{8U}, std::uint8_t{0U}}) {
    hir::HIRValue* prod = b.VecMul(extract_byte_a(sh), extract_byte_b(sh), lane);
    acc = b.VecAdd(acc, prod, lane);
  }
  ctx.StoreVr(instr.vd, acc);
}

void EmitVmsumHalfs(PpcEmitContext& ctx, const DecodedInstr& instr, bool is_signed, bool saturate) {
  auto& b = ctx.Builder();
  hir::HIRValue* va = ctx.LoadVr(instr.va);
  hir::HIRValue* vb = ctx.LoadVr(instr.vb);
  hir::HIRValue* vc = ctx.LoadVr(instr.vc);
  const auto lane = is_signed ? hir::VecLaneType::kInt32 : hir::VecLaneType::kUint32;
  hir::HIRValue* sh16 = b.LoadConstantUint8(16U);
  hir::HIRValue* mask16 = b.LoadConstantVec128(hir::Vec128::SplatU32(0x0000FFFFU));

  auto ext_hi = [&](hir::HIRValue* v) -> hir::HIRValue* {
    return is_signed ? b.VecShiftArithRight(v, sh16, lane) : b.VecShiftRight(v, sh16, lane);
  };
  auto ext_lo = [&](hir::HIRValue* v) -> hir::HIRValue* {
    return is_signed ? b.VecShiftArithRight(b.VecShiftLeft(v, sh16, lane), sh16, lane)
                     : b.VecAnd(v, mask16);
  };

  // Both products are exact in 32-bit: s16*s16 in [-0x3FFF8000, +0x40000000]; u16*u16 <=
  // 0xFFFE0001.
  hir::HIRValue* p_even = b.VecMul(ext_hi(va), ext_hi(vb), lane);
  hir::HIRValue* p_odd = b.VecMul(ext_lo(va), ext_lo(vb), lane);

  if (saturate && is_signed) {
    // [P2-PPC-08]: vmsumshs must widen to i64 before summing so (-32768)^2 + (-32768)^2 = +2^31
    // does NOT clamp early to INT32_MAX before adding a negative vC lane! Saturate ONCE per lane.
    auto ext_s64 = [&](hir::HIRValue* v, std::uint8_t idx) {
      return b.SignExtend(b.VecExtract(v, idx, hir::VecLaneType::kUint32), hir::TypeName::kInt64);
    };
    hir::HIRValue* out = b.LoadConstantVec128(hir::Vec128::Zero());
    hir::HIRValue* any_sat = b.LoadConstantUint8(0U);
    for (std::uint8_t idx = 0U; idx < 4U; ++idx) {
      hir::HIRValue* sum64 =
          b.Add(b.Add(ext_s64(p_even, idx), ext_s64(p_odd, idx)), ext_s64(vc, idx));
      hir::HIRValue* lane_sat = nullptr;
      hir::HIRValue* res32 = SaturateSigned64To32(b, sum64, &lane_sat);
      out = b.VecInsert(out, res32, idx, hir::VecLaneType::kUint32);
      any_sat = b.Or(any_sat, lane_sat);
    }
    LatchVscrSatFromBool(ctx, any_sat);
    ctx.StoreVr(instr.vd, out);
    return;
  }

  // Non-saturating modulo forms (vmsumshm/vmsumuhm) are exact mod 2^32; unsigned saturating
  // vmsumuhs has strictly non-negative terms so no overflow cancellation is possible and NEON
  // UQADD sets hardware FPSR.QC iff exact sum > UINT32_MAX.
  const hir::ArithFlags af = saturate ? hir::ArithFlags::kSaturate : hir::ArithFlags::kNone;
  hir::HIRValue* sum = b.VecAdd(b.VecAdd(p_even, p_odd, lane, af), vc, lane, af);
  ctx.StoreVr(instr.vd, sum);
}

void EmitVsum4(PpcEmitContext& ctx, const DecodedInstr& instr, bool is_half, bool is_signed) {
  auto& b = ctx.Builder();
  hir::HIRValue* va = ctx.LoadVr(instr.va);
  hir::HIRValue* vb = ctx.LoadVr(instr.vb);
  const auto lane = is_signed ? hir::VecLaneType::kInt32 : hir::VecLaneType::kUint32;

  // [P2-PPC-08]: Accumulate widened elements of each 32-bit word of vA WITHOUT premature
  // saturation (4 signed bytes in [-512, 508], 4 unsigned bytes in [0, 1020], 2 signed halfwords
  // in [-65536, 65534] — strictly exact in 32-bit!), then saturate ONCE when adding vB (NEON
  // SQADD/UQADD sets hardware FPSR.QC iff the exact single-saturated sum overflows).
  hir::HIRValue* partial_sum = nullptr;
  if (is_half) {
    hir::HIRValue* sh16 = b.LoadConstantUint8(16U);
    hir::HIRValue* hi = b.VecShiftArithRight(va, sh16, lane);
    hir::HIRValue* lo = b.VecShiftArithRight(b.VecShiftLeft(va, sh16, lane), sh16, lane);
    partial_sum = b.VecAdd(hi, lo, lane, hir::ArithFlags::kNone);
  } else {
    hir::HIRValue* mask_ff = b.LoadConstantVec128(hir::Vec128::SplatU32(0x000000FFU));
    auto extract_byte = [&](std::uint8_t sh) -> hir::HIRValue* {
      if (is_signed) {
        const auto sh_left = static_cast<std::uint8_t>(24U - sh);
        hir::HIRValue* l =
            (sh_left == 0U) ? va : b.VecShiftLeft(va, b.LoadConstantUint8(sh_left), lane);
        return b.VecShiftArithRight(l, b.LoadConstantUint8(24U), lane);
      }
      hir::HIRValue* r = (sh == 0U) ? va : b.VecShiftRight(va, b.LoadConstantUint8(sh), lane);
      return b.VecAnd(r, mask_ff);
    };
    hir::HIRValue* s01 =
        b.VecAdd(extract_byte(24U), extract_byte(16U), lane, hir::ArithFlags::kNone);
    hir::HIRValue* s23 = b.VecAdd(extract_byte(8U), extract_byte(0U), lane, hir::ArithFlags::kNone);
    partial_sum = b.VecAdd(s01, s23, lane, hir::ArithFlags::kNone);
  }
  ctx.StoreVr(instr.vd, b.VecAdd(vb, partial_sum, lane, hir::ArithFlags::kSaturate));
}

void EmitVsum2Sws(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  hir::HIRValue* va = ctx.LoadVr(instr.va);
  hir::HIRValue* vb = ctx.LoadVr(instr.vb);
  // [P2-PPC-08]: PowerISA 2.02 infinite-precision intermediate sums in i64 for word pairs
  // (vA[0]+vA[1]+vB[1] -> vD[1]) and (vA[2]+vA[3]+vB[3] -> vD[3]); saturate ONCE per active lane
  // without consulting unused vB[0]/vB[2] lanes.
  auto ext_s64 = [&](hir::HIRValue* v, std::uint8_t idx) {
    return b.SignExtend(b.VecExtract(v, idx, hir::VecLaneType::kUint32), hir::TypeName::kInt64);
  };
  hir::HIRValue* sum1 = b.Add(b.Add(ext_s64(va, 0U), ext_s64(va, 1U)), ext_s64(vb, 1U));
  hir::HIRValue* sum3 = b.Add(b.Add(ext_s64(va, 2U), ext_s64(va, 3U)), ext_s64(vb, 3U));
  hir::HIRValue* sat1 = nullptr;
  hir::HIRValue* sat3 = nullptr;
  hir::HIRValue* res1 = SaturateSigned64To32(b, sum1, &sat1);
  hir::HIRValue* res3 = SaturateSigned64To32(b, sum3, &sat3);
  LatchVscrSatFromBool(ctx, b.Or(sat1, sat3));
  hir::HIRValue* out =
      b.VecInsert(b.LoadConstantVec128(hir::Vec128::Zero()), res1, 1U, hir::VecLaneType::kUint32);
  out = b.VecInsert(out, res3, 3U, hir::VecLaneType::kUint32);
  ctx.StoreVr(instr.vd, out);
}

void EmitVsumSws(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  hir::HIRValue* va = ctx.LoadVr(instr.va);
  hir::HIRValue* vb = ctx.LoadVr(instr.vb);
  // [P2-PPC-08]: PowerISA 2.02 exact i64 sum of all 4 signed words of vA plus vB[3], saturated
  // ONCE to signed 32-bit in word 3 (words 0..2 = 0), latching VSCR.SAT iff saturated.
  auto ext_s64 = [&](hir::HIRValue* v, std::uint8_t idx) {
    return b.SignExtend(b.VecExtract(v, idx, hir::VecLaneType::kUint32), hir::TypeName::kInt64);
  };
  hir::HIRValue* sum =
      b.Add(b.Add(ext_s64(va, 0U), ext_s64(va, 1U)), b.Add(ext_s64(va, 2U), ext_s64(va, 3U)));
  sum = b.Add(sum, ext_s64(vb, 3U));
  hir::HIRValue* sat = nullptr;
  hir::HIRValue* res32 = SaturateSigned64To32(b, sum, &sat);
  LatchVscrSatFromBool(ctx, sat);
  ctx.StoreVr(instr.vd, b.VecInsert(b.LoadConstantVec128(hir::Vec128::Zero()), res32, 3U,
                                    hir::VecLaneType::kUint32));
}

// Swaps adjacent 16-bit halfwords within each 32-bit word to convert raw host-lane
// integer VecPack output into Xenia REV32 u16[h^1] / u8[p^3] order.
constexpr hir::Vec128 k_swap_halfwords_perm =
    hir::Vec128::FromBytes({2U, 3U, 0U, 1U, 6U, 7U, 4U, 5U, 10U, 11U, 8U, 9U, 14U, 15U, 12U, 13U});

[[nodiscard]] hir::HIRValue* EmitIntVecPack(hir::HIRBuilder& b, hir::HIRValue* va,
                                            hir::HIRValue* vb, hir::PackType pack_type) {
  hir::HIRValue* packed = b.VecPack(va, vb, pack_type);
  return b.VecPermute(packed, packed, b.LoadConstantVec128(k_swap_halfwords_perm));
}

[[nodiscard]] hir::HIRValue* EmitIntVecUnpack(hir::HIRBuilder& b, hir::HIRValue* vb,
                                              hir::PackType pack_type) {
  // Swizzle [1, 0, 3, 2] (0xB1) converts raw host-lane sxtl/sxtl2 output into REV32 order.
  return b.VecSwizzle(b.VecUnpack(vb, pack_type), 0xB1U);
}

void EmitVpkpx(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  auto pack4 = [&](hir::HIRValue* v) -> hir::HIRValue* {
    // 32-bit pixel [31:24]=A, [23:16]=R, [15:8]=G, [7:0]=B -> 16-bit [15]=A[0], [14:10]=R[7:3],
    // [9:5]=G[7:3], [4:0]=B[7:3].
    hir::HIRValue* a = b.VecShiftLeft(
        b.VecAnd(b.VecShiftRight(v, b.LoadConstantUint8(24U), hir::VecLaneType::kUint32),
                 b.LoadConstantVec128(hir::Vec128::SplatU32(1U))),
        b.LoadConstantUint8(15U), hir::VecLaneType::kUint32);
    hir::HIRValue* r = b.VecShiftLeft(
        b.VecAnd(b.VecShiftRight(v, b.LoadConstantUint8(19U), hir::VecLaneType::kUint32),
                 b.LoadConstantVec128(hir::Vec128::SplatU32(0x1FU))),
        b.LoadConstantUint8(10U), hir::VecLaneType::kUint32);
    hir::HIRValue* g = b.VecShiftLeft(
        b.VecAnd(b.VecShiftRight(v, b.LoadConstantUint8(11U), hir::VecLaneType::kUint32),
                 b.LoadConstantVec128(hir::Vec128::SplatU32(0x1FU))),
        b.LoadConstantUint8(5U), hir::VecLaneType::kUint32);
    hir::HIRValue* blue =
        b.VecAnd(b.VecShiftRight(v, b.LoadConstantUint8(3U), hir::VecLaneType::kUint32),
                 b.LoadConstantVec128(hir::Vec128::SplatU32(0x1FU)));
    return b.VecOr(b.VecOr(a, r), b.VecOr(g, blue));
  };
  ctx.StoreVr(instr.vd, EmitIntVecPack(b, pack4(ctx.LoadVr(instr.va)), pack4(ctx.LoadVr(instr.vb)),
                                       hir::PackType::kUint16Wrap));
}

void EmitVupkpx(PpcEmitContext& ctx, const DecodedInstr& instr, bool high_half) {
  auto& b = ctx.Builder();
  hir::HIRValue* wide = EmitIntVecUnpack(
      b, ctx.LoadVr(instr.vb), high_half ? hir::PackType::kShortHi : hir::PackType::kShortLo);
  // Bit 15 sign-extended -> bits [31:24], [14:10] -> [20:16], [9:5] -> [12:8], [4:0] -> [4:0].
  hir::HIRValue* a =
      b.VecAnd(b.VecShiftArithRight(wide, b.LoadConstantUint8(15U), hir::VecLaneType::kInt32),
               b.LoadConstantVec128(hir::Vec128::SplatU32(0xFF000000U)));
  hir::HIRValue* r =
      b.VecShiftLeft(b.VecAnd(wide, b.LoadConstantVec128(hir::Vec128::SplatU32(0x7C00U))),
                     b.LoadConstantUint8(6U), hir::VecLaneType::kUint32);
  hir::HIRValue* g =
      b.VecShiftLeft(b.VecAnd(wide, b.LoadConstantVec128(hir::Vec128::SplatU32(0x03E0U))),
                     b.LoadConstantUint8(3U), hir::VecLaneType::kUint32);
  hir::HIRValue* blue = b.VecAnd(wide, b.LoadConstantVec128(hir::Vec128::SplatU32(0x001FU)));
  ctx.StoreVr(instr.vd, b.VecOr(b.VecOr(a, r), b.VecOr(g, blue)));
}

[[nodiscard]] hir::PackType MapD3dPackType(std::uint8_t d3d_type) noexcept {
  // Xenon VMX128 d3d_type (VD3D0, 3 bits) solely determines the packed D3D vertex format;
  // d3d_pack (VD3D1, 2 bits) controls destination word clear vs. merge (NEVER signedness!).
  switch (d3d_type & 7U) {
    case 0U:
      return hir::PackType::kD3dColor;  // D3DCOLOR: 4x unsigned 8-bit ARGB8888 (32-bit)
    case 1U:
      return hir::PackType::kShort2;  // NORMSHORT2: 2x signed 16-bit (32-bit)
    case 2U:
      return hir::PackType::kSint2101010;  // NORMPACKED32: 3x signed 10-bit + 2-bit W (32-bit)
    case 3U:
      return hir::PackType::kFloat16_2;  // FLOAT16_2: 2x IEEE fp16 (32-bit)
    case 4U:
      return hir::PackType::kShort4;  // NORMSHORT4: 4x signed 16-bit (64-bit)
    case 5U:
      return hir::PackType::kFloat16_4;  // FLOAT16_4: 4x IEEE fp16 (64-bit)
    case 6U:
      return hir::PackType::kUShort4;  // NORMPACKED64 / USHORT4: 4x unsigned 16-bit (64-bit)
    case 7U:
    default:
      return hir::PackType::kUint2101010;  // UINT_2_10_10_10: 3x u10 + 1x u2 (32-bit)
  }
}

[[nodiscard]] bool IsD3d64BitPack(hir::PackType pt) noexcept {
  return pt == hir::PackType::kFloat16_4 || pt == hir::PackType::kShort4 ||
         pt == hir::PackType::kUShort4;
}

void EmitVpkd3d128(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  const hir::PackType pack_type = MapD3dPackType(instr.d3d_type);
  hir::HIRValue* vb = ctx.LoadVr(instr.vb);
  hir::HIRValue* packed = b.VecPack(vb, b.LoadZero(hir::TypeName::kVec128), pack_type);

  const std::uint8_t rot = instr.d3d_rot & 3U;
  if (rot != 0U) {
    // Rotate left by `rot` words so unrotated out[3] (and out[2] for 64-bit packs) align to the
    // target word slot(s): dst[i] = src[(i + rot) & 3].
    const auto swiz =
        static_cast<std::uint8_t>(((0U + rot) & 3U) | (((1U + rot) & 3U) << 2U) |
                                  (((2U + rot) & 3U) << 4U) | (((3U + rot) & 3U) << 6U));
    packed = b.VecSwizzle(packed, swiz);
  }

  // Xenon d3d_pack (2 bits): 0/1 = clear untouched destination words to 0;
  // 2/3 = merge packed slot(s) into existing vd while preserving untouched words.
  const bool merge_vd = (instr.d3d_pack & 2U) != 0U;
  if (merge_vd) {
    hir::HIRValue* old_vd = ctx.LoadVr(instr.vd);
    std::array<std::uint32_t, 4> mask_words{0U, 0U, 0U, 0U};
    mask_words[(3U - rot) & 3U] = 0xFFFFFFFFU;
    if (IsD3d64BitPack(pack_type)) {
      mask_words[(2U - rot) & 3U] = 0xFFFFFFFFU;
    }
    hir::HIRValue* mask = b.LoadConstantVec128(
        hir::Vec128::FromU32(mask_words[0], mask_words[1], mask_words[2], mask_words[3]));
    packed = b.VecSelect(mask, packed, old_vd);
  }
  ctx.StoreVr(instr.vd, packed);
}

void EmitVupkd3d128(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  const hir::PackType pt = MapD3dPackType(instr.d3d_type);
  ctx.StoreVr(instr.vd, b.VecUnpack(ctx.LoadVr(instr.vb), pt));
}

void EmitVrlimi128(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  hir::HIRValue* old_vd = ctx.LoadVr(instr.vd);
  hir::HIRValue* vb = ctx.LoadVr(instr.vb);
  const std::uint8_t rot = instr.d3d_rot & 3U;
  const auto swiz =
      static_cast<std::uint8_t>(((0U + rot) & 3U) | (((1U + rot) & 3U) << 2U) |
                                (((2U + rot) & 3U) << 4U) | (((3U + rot) & 3U) << 6U));
  hir::HIRValue* rotated = (rot == 0U) ? vb : b.VecSwizzle(vb, swiz);

  // uimm bits [3:0] select which of X, Y, Z, W words to overwrite in vd.
  const std::uint32_t m = instr.uimm & 0xFU;
  hir::HIRValue* mask = b.LoadConstantVec128(
      hir::Vec128::FromU32((m & 8U) != 0U ? 0xFFFFFFFFU : 0U, (m & 4U) != 0U ? 0xFFFFFFFFU : 0U,
                           (m & 2U) != 0U ? 0xFFFFFFFFU : 0U, (m & 1U) != 0U ? 0xFFFFFFFFU : 0U));
  ctx.StoreVr(instr.vd, b.VecSelect(mask, rotated, old_vd));
}

}  // namespace

bool EmitVmx128Instruction(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();

  switch (instr.opcode) {
    // ---- AltiVec & VMX128 Memory Operations ----
    case PpcOpcode::kLvsl:
    case PpcOpcode::kLvsl128: {
      hir::HIRValue* ea = ctx.ComputeEaX32(instr.ra, instr.rb);
      hir::HIRValue* sh = b.And(b.Truncate(ea, hir::TypeName::kInt8), b.LoadConstantUint8(0x0FU));
      hir::HIRValue* res =
          b.VecAdd(b.LoadConstantVec128(k_lvsl_base), b.VecSplat(sh, hir::VecLaneType::kUint8),
                   hir::VecLaneType::kUint8);
      ctx.StoreVr(instr.vd, res);
      return true;
    }
    case PpcOpcode::kLvsr:
    case PpcOpcode::kLvsr128: {
      hir::HIRValue* ea = ctx.ComputeEaX32(instr.ra, instr.rb);
      hir::HIRValue* sh = b.And(b.Truncate(ea, hir::TypeName::kInt8), b.LoadConstantUint8(0x0FU));
      hir::HIRValue* res =
          b.VecSub(b.LoadConstantVec128(k_lvsr_base), b.VecSplat(sh, hir::VecLaneType::kUint8),
                   hir::VecLaneType::kUint8);
      ctx.StoreVr(instr.vd, res);
      return true;
    }
    case PpcOpcode::kLvx:
    case PpcOpcode::kLvxl:
    case PpcOpcode::kLvx128:
    case PpcOpcode::kLvxl128: {
      hir::HIRValue* ea = b.And(ctx.ComputeEaX32(instr.ra, instr.rb), b.LoadConstantUint32(~15U));
      ctx.StoreVr(instr.vd, b.Load(ea, hir::TypeName::kVec128, hir::MemFlags::kBigEndian));
      return true;
    }
    case PpcOpcode::kStvx:
    case PpcOpcode::kStvxl:
    case PpcOpcode::kStvx128:
    case PpcOpcode::kStvxl128: {
      hir::HIRValue* ea = b.And(ctx.ComputeEaX32(instr.ra, instr.rb), b.LoadConstantUint32(~15U));
      b.Store(ea, ctx.LoadVr(instr.vd), hir::MemFlags::kBigEndian);
      return true;
    }
    case PpcOpcode::kLvebx: {
      hir::HIRValue* ea = ctx.ComputeEaX32(instr.ra, instr.rb);
      hir::HIRValue* val8 = b.Load(ea, hir::TypeName::kInt8, hir::MemFlags::kNone);
      ctx.StoreVr(instr.vd, b.VecSplat(val8, hir::VecLaneType::kUint8));
      return true;
    }
    case PpcOpcode::kLvehx: {
      hir::HIRValue* ea = b.And(ctx.ComputeEaX32(instr.ra, instr.rb), b.LoadConstantUint32(~1U));
      hir::HIRValue* val16 = b.Load(ea, hir::TypeName::kInt16, hir::MemFlags::kBigEndian);
      ctx.StoreVr(instr.vd, b.VecSplat(val16, hir::VecLaneType::kUint16));
      return true;
    }
    case PpcOpcode::kLvewx:
    case PpcOpcode::kLvewx128: {
      hir::HIRValue* ea = b.And(ctx.ComputeEaX32(instr.ra, instr.rb), b.LoadConstantUint32(~3U));
      hir::HIRValue* val32 = b.Load(ea, hir::TypeName::kInt32, hir::MemFlags::kBigEndian);
      ctx.StoreVr(instr.vd, b.VecSplat(val32, hir::VecLaneType::kUint32));
      return true;
    }
    case PpcOpcode::kStvebx: {
      hir::HIRValue* ea = ctx.ComputeEaX32(instr.ra, instr.rb);
      hir::HIRValue* host_idx =
          b.Xor(b.And(b.Truncate(ea, hir::TypeName::kInt8), b.LoadConstantUint8(0x0FU)),
                b.LoadConstantUint8(0x03U));
      hir::HIRValue* moved =
          b.VecPermute(ctx.LoadVr(instr.vd), b.LoadConstantVec128(hir::Vec128::Zero()),
                       b.VecSplat(host_idx, hir::VecLaneType::kUint8));
      b.Store(ea, b.VecExtract(moved, 0U, hir::VecLaneType::kUint8), hir::MemFlags::kNone);
      return true;
    }
    case PpcOpcode::kStvehx: {
      hir::HIRValue* ea = b.And(ctx.ComputeEaX32(instr.ra, instr.rb), b.LoadConstantUint32(~1U));
      hir::HIRValue* host_h =
          b.Xor(b.And(b.Truncate(b.Shr(ea, b.LoadConstantUint8(1U)), hir::TypeName::kInt8),
                      b.LoadConstantUint8(0x07U)),
                b.LoadConstantUint8(0x01U));
      hir::HIRValue* byte_off = b.Shl(host_h, b.LoadConstantUint8(1U));
      constexpr hir::Vec128 k_pair =
          hir::Vec128::FromBytes({0U, 1U, 0U, 1U, 0U, 1U, 0U, 1U, 0U, 1U, 0U, 1U, 0U, 1U, 0U, 1U});
      hir::HIRValue* ctrl =
          b.VecAdd(b.LoadConstantVec128(k_pair), b.VecSplat(byte_off, hir::VecLaneType::kUint8),
                   hir::VecLaneType::kUint8);
      hir::HIRValue* moved =
          b.VecPermute(ctx.LoadVr(instr.vd), b.LoadConstantVec128(hir::Vec128::Zero()), ctrl);
      b.Store(ea, b.VecExtract(moved, 0U, hir::VecLaneType::kUint16), hir::MemFlags::kBigEndian);
      return true;
    }
    case PpcOpcode::kStvewx:
    case PpcOpcode::kStvewx128: {
      hir::HIRValue* ea = b.And(ctx.ComputeEaX32(instr.ra, instr.rb), b.LoadConstantUint32(~3U));
      hir::HIRValue* byte_off =
          b.And(b.Truncate(ea, hir::TypeName::kInt8), b.LoadConstantUint8(0x0CU));
      constexpr hir::Vec128 k_quad =
          hir::Vec128::FromBytes({0U, 1U, 2U, 3U, 0U, 1U, 2U, 3U, 0U, 1U, 2U, 3U, 0U, 1U, 2U, 3U});
      hir::HIRValue* ctrl =
          b.VecAdd(b.LoadConstantVec128(k_quad), b.VecSplat(byte_off, hir::VecLaneType::kUint8),
                   hir::VecLaneType::kUint8);
      hir::HIRValue* moved =
          b.VecPermute(ctx.LoadVr(instr.vd), b.LoadConstantVec128(hir::Vec128::Zero()), ctrl);
      b.Store(ea, b.VecExtract(moved, 0U, hir::VecLaneType::kUint32), hir::MemFlags::kBigEndian);
      return true;
    }
    case PpcOpcode::kLvlx:
    case PpcOpcode::kLvlxl:
    case PpcOpcode::kLvlx128:
    case PpcOpcode::kLvlxl128: {
      hir::HIRValue* ea = ctx.ComputeEaX32(instr.ra, instr.rb);
      hir::HIRValue* ea_aligned = b.And(ea, b.LoadConstantUint32(~15U));
      hir::HIRValue* mem_v = b.Load(ea_aligned, hir::TypeName::kVec128, hir::MemFlags::kBigEndian);
      hir::HIRValue* sh = b.And(b.Truncate(ea, hir::TypeName::kInt8), b.LoadConstantUint8(0x0FU));
      hir::HIRValue* ppc_idx =
          b.VecAdd(b.LoadConstantVec128(k_lvsl_base), b.VecSplat(sh, hir::VecLaneType::kUint8),
                   hir::VecLaneType::kUint8);
      hir::HIRValue* ctrl = b.VecXor(ppc_idx, b.LoadConstantVec128(hir::Vec128::SplatU8(0x03U)));
      ctx.StoreVr(instr.vd, b.VecPermute(mem_v, b.LoadConstantVec128(hir::Vec128::Zero()), ctrl));
      return true;
    }
    case PpcOpcode::kLvrx:
    case PpcOpcode::kLvrxl:
    case PpcOpcode::kLvrx128:
    case PpcOpcode::kLvrxl128: {
      // [P0-PPC-03]: When (ea & 0xF) == 0, lvrx* returns {0,0,0,0} WITHOUT issuing any memory load
      // so paired `lvlx(p) + lvrx(p + 16)` at a 16B-aligned page boundary never faults on the next
      // (potentially PROT_NONE / unmapped) page!
      hir::HIRValue* ea = ctx.ComputeEaX32(instr.ra, instr.rb);
      hir::HIRValue* sh = b.And(b.Truncate(ea, hir::TypeName::kInt8), b.LoadConstantUint8(0x0FU));
      hir::HIRValue* is_zero = b.CompareEq(sh, b.LoadConstantUint8(0U));
      hir::HIRLabel* zero_lbl = b.NewLabel("lvrx_zero");
      hir::HIRLabel* done_lbl = b.NewLabel("lvrx_done");
      b.BranchTrue(is_zero, zero_lbl);

      hir::HIRValue* ea_aligned = b.And(ea, b.LoadConstantUint32(~15U));
      hir::HIRValue* mem_v = b.Load(ea_aligned, hir::TypeName::kVec128, hir::MemFlags::kBigEndian);
      hir::HIRValue* ppc_idx =
          b.VecAdd(b.LoadConstantVec128(k_lvsl_base), b.VecSplat(sh, hir::VecLaneType::kUint8),
                   hir::VecLaneType::kUint8);
      hir::HIRValue* ctrl = b.VecXor(ppc_idx, b.LoadConstantVec128(hir::Vec128::SplatU8(0x03U)));
      ctx.StoreVr(instr.vd, b.VecPermute(b.LoadConstantVec128(hir::Vec128::Zero()), mem_v, ctrl));
      b.Branch(done_lbl);

      b.MarkLabel(zero_lbl);
      ctx.StoreVr(instr.vd, b.LoadConstantVec128(hir::Vec128::Zero()));
      b.Branch(done_lbl);

      b.MarkLabel(done_lbl);
      return true;
    }
    case PpcOpcode::kStvlx:
    case PpcOpcode::kStvlxl:
    case PpcOpcode::kStvlx128:
    case PpcOpcode::kStvlxl128: {
      // [P0-PPC-03]: Write exact `16 - sh` bytes to `[ea, (ea & ~15) + 16)` via byte-granular
      // 8/4/2/1-byte stores (or a single 16B store when sh == 0) with ZERO 16B RMW so adjacent
      // bytes written concurrently by other threads in `[ea & ~15, ea)` can never be clobbered!
      hir::HIRValue* ea = ctx.ComputeEaX32(instr.ra, instr.rb);
      hir::HIRValue* vs = ctx.LoadVr(instr.vd);
      hir::HIRValue* sh32 = b.And(ea, b.LoadConstantUint32(0x0FU));
      hir::HIRValue* is_aligned = b.CompareEq(sh32, b.LoadConstantUint32(0U));
      hir::HIRLabel* aligned_lbl = b.NewLabel("stvlx_aligned");
      hir::HIRLabel* done_lbl = b.NewLabel("stvlx_done");
      b.BranchTrue(is_aligned, aligned_lbl);

      hir::HIRValue* raw = b.VecPermute(vs, b.LoadConstantVec128(hir::Vec128::Zero()),
                                        b.LoadConstantVec128(k_rev32_to_linear));
      hir::HIRValue* count32 = b.Sub(b.LoadConstantUint32(16U), sh32);
      EmitLinearByteGranularStore(b, ea, raw, count32);
      b.Branch(done_lbl);

      b.MarkLabel(aligned_lbl);
      b.Store(ea, vs, hir::MemFlags::kBigEndian);
      b.Branch(done_lbl);

      b.MarkLabel(done_lbl);
      return true;
    }
    case PpcOpcode::kStvrx:
    case PpcOpcode::kStvrxl:
    case PpcOpcode::kStvrx128:
    case PpcOpcode::kStvrxl128: {
      // [P0-PPC-03]: When (ea & 0xF) == 0, perform ZERO memory reads or writes (page-boundary
      // safe!). Otherwise write exact `sh` bytes `B[16 - sh .. 15]` into `[ea & ~15, ea)` via
      // byte-granular 8/4/2/1-byte stores with ZERO 16B RMW!
      hir::HIRValue* ea = ctx.ComputeEaX32(instr.ra, instr.rb);
      hir::HIRValue* sh32 = b.And(ea, b.LoadConstantUint32(0x0FU));
      hir::HIRValue* is_zero = b.CompareEq(sh32, b.LoadConstantUint32(0U));
      hir::HIRLabel* done_lbl = b.NewLabel("stvrx_done");
      b.BranchTrue(is_zero, done_lbl);

      hir::HIRValue* ea_aligned = b.And(ea, b.LoadConstantUint32(~15U));
      hir::HIRValue* vs = ctx.LoadVr(instr.vd);
      hir::HIRValue* sh8 = b.Truncate(sh32, hir::TypeName::kInt8);
      hir::HIRValue* ppc_idx =
          b.VecSub(b.LoadConstantVec128(k_linear_plus_16),
                   b.VecSplat(sh8, hir::VecLaneType::kUint8), hir::VecLaneType::kUint8);
      hir::HIRValue* ctrl = b.VecXor(ppc_idx, b.LoadConstantVec128(hir::Vec128::SplatU8(0x03U)));
      hir::HIRValue* raw = b.VecPermute(vs, b.LoadConstantVec128(hir::Vec128::Zero()), ctrl);
      EmitLinearByteGranularStore(b, ea_aligned, raw, sh32);
      b.Branch(done_lbl);

      b.MarkLabel(done_lbl);
      return true;
    }

    // ---- Floating-Point Vector Arithmetic & Dot Products ----
    case PpcOpcode::kVaddfp:
    case PpcOpcode::kVaddfp128:
      ctx.StoreVr(instr.vd,
                  b.VecAdd(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kFloat32));
      return true;
    case PpcOpcode::kVsubfp:
    case PpcOpcode::kVsubfp128:
      ctx.StoreVr(instr.vd,
                  b.VecSub(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kFloat32));
      return true;
    case PpcOpcode::kVmulfp128:
      ctx.StoreVr(instr.vd,
                  b.VecMul(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kFloat32));
      return true;
    case PpcOpcode::kVmaddfp:
      // AltiVec VA-form: vd = (va * vc) + vb.
      ctx.StoreVr(instr.vd, b.VecMulAdd(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vc),
                                        ctx.LoadVr(instr.vb), hir::VecLaneType::kFloat32));
      return true;
    case PpcOpcode::kVmaddfp128:
      // VMX128 3-operand: vd = (va * vb) + vd.
      ctx.StoreVr(instr.vd, b.VecMulAdd(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                        ctx.LoadVr(instr.vd), hir::VecLaneType::kFloat32));
      return true;
    case PpcOpcode::kVmaddcfp128:
      // VMX128 3-operand: vd = (va * vd) + vb.
      ctx.StoreVr(instr.vd, b.VecMulAdd(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vd),
                                        ctx.LoadVr(instr.vb), hir::VecLaneType::kFloat32));
      return true;
    case PpcOpcode::kVnmsubfp: {
      // AltiVec VA-form: vd = -((va * vc) - vb) == vb - (va * vc).
      hir::HIRValue* neg_vb = b.VecNeg(ctx.LoadVr(instr.vb), hir::VecLaneType::kFloat32);
      hir::HIRValue* msub = b.VecMulAdd(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vc), neg_vb,
                                        hir::VecLaneType::kFloat32);
      ctx.StoreVr(instr.vd, b.VecNeg(msub, hir::VecLaneType::kFloat32));
      return true;
    }
    case PpcOpcode::kVnmsubfp128: {
      // VMX128 3-operand: vd = -((va * vb) - vd).
      hir::HIRValue* neg_vd = b.VecNeg(ctx.LoadVr(instr.vd), hir::VecLaneType::kFloat32);
      hir::HIRValue* msub = b.VecMulAdd(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), neg_vd,
                                        hir::VecLaneType::kFloat32);
      ctx.StoreVr(instr.vd, b.VecNeg(msub, hir::VecLaneType::kFloat32));
      return true;
    }
    case PpcOpcode::kVmsum3fp128:
      ctx.StoreVr(instr.vd, b.VecDotProduct3(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb)));
      return true;
    case PpcOpcode::kVmsum4fp128:
      ctx.StoreVr(instr.vd, b.VecDotProduct4(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb)));
      return true;
    case PpcOpcode::kVmaxfp:
    case PpcOpcode::kVmaxfp128:
      ctx.StoreVr(instr.vd,
                  b.VecMax(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kFloat32));
      return true;
    case PpcOpcode::kVminfp:
    case PpcOpcode::kVminfp128:
      ctx.StoreVr(instr.vd,
                  b.VecMin(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kFloat32));
      return true;
    case PpcOpcode::kVrefp:
    case PpcOpcode::kVrefp128:
      ctx.StoreVr(instr.vd, b.VecRecip(ctx.LoadVr(instr.vb)));
      return true;
    case PpcOpcode::kVrsqrtefp:
    case PpcOpcode::kVrsqrtefp128:
      ctx.StoreVr(instr.vd, b.VecRsqrt(ctx.LoadVr(instr.vb)));
      return true;
    case PpcOpcode::kVexptefp:
    case PpcOpcode::kVexptefp128:
      ctx.StoreVr(instr.vd, b.VecExp2(ctx.LoadVr(instr.vb)));
      return true;
    case PpcOpcode::kVlogefp:
    case PpcOpcode::kVlogefp128:
      ctx.StoreVr(instr.vd, b.VecLog2(ctx.LoadVr(instr.vb)));
      return true;
    case PpcOpcode::kVrfin:
    case PpcOpcode::kVrfin128:
      ctx.StoreVr(instr.vd, b.VecRound(ctx.LoadVr(instr.vb)));
      return true;
    case PpcOpcode::kVrfiz:
    case PpcOpcode::kVrfiz128:
      ctx.StoreVr(instr.vd, b.VecTrunc(ctx.LoadVr(instr.vb)));
      return true;
    case PpcOpcode::kVrfip:
    case PpcOpcode::kVrfip128:
      ctx.StoreVr(instr.vd, b.VecCeil(ctx.LoadVr(instr.vb)));
      return true;
    case PpcOpcode::kVrfim:
    case PpcOpcode::kVrfim128:
      ctx.StoreVr(instr.vd, b.VecFloor(ctx.LoadVr(instr.vb)));
      return true;
    case PpcOpcode::kVcfux:
    case PpcOpcode::kVcuxwfp128:
      ctx.StoreVr(instr.vd, b.VecConvertI2F(ctx.LoadVr(instr.vb), hir::ArithFlags::kUnsigned,
                                            static_cast<std::uint8_t>(instr.uimm & 0x1FU)));
      return true;
    case PpcOpcode::kVcfsx:
    case PpcOpcode::kVcsxwfp128:
      ctx.StoreVr(instr.vd, b.VecConvertI2F(ctx.LoadVr(instr.vb), hir::ArithFlags::kNone,
                                            static_cast<std::uint8_t>(instr.uimm & 0x1FU)));
      return true;
    case PpcOpcode::kVctuxs:
    case PpcOpcode::kVcfpuxws128:
      ctx.StoreVr(instr.vd, b.VecConvertF2I(ctx.LoadVr(instr.vb),
                                            hir::ArithFlags::kUnsigned | hir::ArithFlags::kSaturate,
                                            static_cast<std::uint8_t>(instr.uimm & 0x1FU)));
      return true;
    case PpcOpcode::kVctsxs:
    case PpcOpcode::kVcfpsxws128:
      ctx.StoreVr(instr.vd, b.VecConvertF2I(ctx.LoadVr(instr.vb), hir::ArithFlags::kSaturate,
                                            static_cast<std::uint8_t>(instr.uimm & 0x1FU)));
      return true;

    // ---- Integer Vector Add / Sub ----
    case PpcOpcode::kVaddubm:
      ctx.StoreVr(instr.vd,
                  b.VecAdd(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kUint8));
      return true;
    case PpcOpcode::kVadduhm:
      ctx.StoreVr(instr.vd,
                  b.VecAdd(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kUint16));
      return true;
    case PpcOpcode::kVadduwm:
      ctx.StoreVr(instr.vd,
                  b.VecAdd(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kUint32));
      return true;
    case PpcOpcode::kVaddcuw: {
      hir::HIRValue* va = ctx.LoadVr(instr.va);
      hir::HIRValue* sum = b.VecAdd(va, ctx.LoadVr(instr.vb), hir::VecLaneType::kUint32);
      hir::HIRValue* carry = b.VecCompareGt(va, sum, hir::VecLaneType::kUint32);
      ctx.StoreVr(instr.vd, b.VecAnd(carry, b.LoadConstantVec128(hir::Vec128::SplatU32(1U))));
      return true;
    }
    case PpcOpcode::kVaddubs:
      ctx.StoreVr(instr.vd, b.VecAdd(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                     hir::VecLaneType::kUint8, hir::ArithFlags::kSaturate));
      return true;
    case PpcOpcode::kVadduhs:
      ctx.StoreVr(instr.vd, b.VecAdd(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                     hir::VecLaneType::kUint16, hir::ArithFlags::kSaturate));
      return true;
    case PpcOpcode::kVadduws:
      ctx.StoreVr(instr.vd, b.VecAdd(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                     hir::VecLaneType::kUint32, hir::ArithFlags::kSaturate));
      return true;
    case PpcOpcode::kVaddsbs:
      ctx.StoreVr(instr.vd, b.VecAdd(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                     hir::VecLaneType::kInt8, hir::ArithFlags::kSaturate));
      return true;
    case PpcOpcode::kVaddshs:
      ctx.StoreVr(instr.vd, b.VecAdd(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                     hir::VecLaneType::kInt16, hir::ArithFlags::kSaturate));
      return true;
    case PpcOpcode::kVaddsws:
      ctx.StoreVr(instr.vd, b.VecAdd(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                     hir::VecLaneType::kInt32, hir::ArithFlags::kSaturate));
      return true;
    case PpcOpcode::kVsububm:
      ctx.StoreVr(instr.vd,
                  b.VecSub(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kUint8));
      return true;
    case PpcOpcode::kVsubuhm:
      ctx.StoreVr(instr.vd,
                  b.VecSub(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kUint16));
      return true;
    case PpcOpcode::kVsubuwm:
      ctx.StoreVr(instr.vd,
                  b.VecSub(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kUint32));
      return true;
    case PpcOpcode::kVsubcuw: {
      hir::HIRValue* ge =
          b.VecCompareGe(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kUint32);
      ctx.StoreVr(instr.vd, b.VecAnd(ge, b.LoadConstantVec128(hir::Vec128::SplatU32(1U))));
      return true;
    }
    case PpcOpcode::kVsububs:
      ctx.StoreVr(instr.vd, b.VecSub(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                     hir::VecLaneType::kUint8, hir::ArithFlags::kSaturate));
      return true;
    case PpcOpcode::kVsubuhs:
      ctx.StoreVr(instr.vd, b.VecSub(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                     hir::VecLaneType::kUint16, hir::ArithFlags::kSaturate));
      return true;
    case PpcOpcode::kVsubuws:
      ctx.StoreVr(instr.vd, b.VecSub(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                     hir::VecLaneType::kUint32, hir::ArithFlags::kSaturate));
      return true;
    case PpcOpcode::kVsubsbs:
      ctx.StoreVr(instr.vd, b.VecSub(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                     hir::VecLaneType::kInt8, hir::ArithFlags::kSaturate));
      return true;
    case PpcOpcode::kVsubshs:
      ctx.StoreVr(instr.vd, b.VecSub(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                     hir::VecLaneType::kInt16, hir::ArithFlags::kSaturate));
      return true;
    case PpcOpcode::kVsubsws:
      ctx.StoreVr(instr.vd, b.VecSub(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                     hir::VecLaneType::kInt32, hir::ArithFlags::kSaturate));
      return true;

    // ---- Integer Vector Min / Max / Avg ----
    case PpcOpcode::kVmaxub:
      ctx.StoreVr(instr.vd,
                  b.VecMax(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kUint8));
      return true;
    case PpcOpcode::kVmaxuh:
      ctx.StoreVr(instr.vd,
                  b.VecMax(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kUint16));
      return true;
    case PpcOpcode::kVmaxuw:
      ctx.StoreVr(instr.vd,
                  b.VecMax(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kUint32));
      return true;
    case PpcOpcode::kVmaxsb:
      ctx.StoreVr(instr.vd,
                  b.VecMax(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kInt8));
      return true;
    case PpcOpcode::kVmaxsh:
      ctx.StoreVr(instr.vd,
                  b.VecMax(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kInt16));
      return true;
    case PpcOpcode::kVmaxsw:
      ctx.StoreVr(instr.vd,
                  b.VecMax(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kInt32));
      return true;
    case PpcOpcode::kVminub:
      ctx.StoreVr(instr.vd,
                  b.VecMin(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kUint8));
      return true;
    case PpcOpcode::kVminuh:
      ctx.StoreVr(instr.vd,
                  b.VecMin(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kUint16));
      return true;
    case PpcOpcode::kVminuw:
      ctx.StoreVr(instr.vd,
                  b.VecMin(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kUint32));
      return true;
    case PpcOpcode::kVminsb:
      ctx.StoreVr(instr.vd,
                  b.VecMin(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kInt8));
      return true;
    case PpcOpcode::kVminsh:
      ctx.StoreVr(instr.vd,
                  b.VecMin(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kInt16));
      return true;
    case PpcOpcode::kVminsw:
      ctx.StoreVr(instr.vd,
                  b.VecMin(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb), hir::VecLaneType::kInt32));
      return true;
    case PpcOpcode::kVavgub:
      EmitVavg(ctx, instr, hir::VecLaneType::kUint8, false);
      return true;
    case PpcOpcode::kVavguh:
      EmitVavg(ctx, instr, hir::VecLaneType::kUint16, false);
      return true;
    case PpcOpcode::kVavguw:
      EmitVavg(ctx, instr, hir::VecLaneType::kUint32, false);
      return true;
    case PpcOpcode::kVavgsb:
      EmitVavg(ctx, instr, hir::VecLaneType::kInt8, true);
      return true;
    case PpcOpcode::kVavgsh:
      EmitVavg(ctx, instr, hir::VecLaneType::kInt16, true);
      return true;
    case PpcOpcode::kVavgsw:
      EmitVavg(ctx, instr, hir::VecLaneType::kInt32, true);
      return true;

    // ---- Bitwise Logic, Select & VSCR ----
    case PpcOpcode::kVand:
    case PpcOpcode::kVand128:
      ctx.StoreVr(instr.vd, b.VecAnd(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb)));
      return true;
    case PpcOpcode::kVandc:
    case PpcOpcode::kVandc128:
      ctx.StoreVr(instr.vd, b.VecAndNot(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb)));
      return true;
    case PpcOpcode::kVor:
    case PpcOpcode::kVor128:
      ctx.StoreVr(instr.vd, (instr.va == instr.vb)
                                ? ctx.LoadVr(instr.va)
                                : b.VecOr(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb)));
      return true;
    case PpcOpcode::kVxor:
    case PpcOpcode::kVxor128:
      ctx.StoreVr(instr.vd, b.VecXor(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb)));
      return true;
    case PpcOpcode::kVnor:
    case PpcOpcode::kVnor128:
      ctx.StoreVr(instr.vd, b.VecNot(b.VecOr(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb))));
      return true;
    case PpcOpcode::kVsel:
      ctx.StoreVr(instr.vd,
                  b.VecSelect(ctx.LoadVr(instr.vc), ctx.LoadVr(instr.vb), ctx.LoadVr(instr.va)));
      return true;
    case PpcOpcode::kVsel128:
      ctx.StoreVr(instr.vd,
                  b.VecSelect(ctx.LoadVr(instr.vd), ctx.LoadVr(instr.vb), ctx.LoadVr(instr.va)));
      return true;
    case PpcOpcode::kMfvscr:
      // [P2-PPC-09]: Lazily fold ARM64 hardware FPSR.QC into PPCContext::vscr.SAT before reading.
      b.CallExtern(ppc_internal_fold_vscr_sat_extern_id, hir::CallFlags::kNone);
      ctx.StoreVr(instr.vd, b.VecInsert(b.LoadConstantVec128(hir::Vec128::Zero()), ctx.LoadVscr(),
                                        3U, hir::VecLaneType::kUint32));
      return true;
    case PpcOpcode::kMtvscr: {
      hir::HIRValue* raw = b.VecExtract(ctx.LoadVr(instr.vb), 3U, hir::VecLaneType::kUint32);
      ctx.StoreVscr(b.And(raw, b.LoadConstantUint32(0x00010001U)));
      b.CallExtern(ppc_internal_sync_vscr_extern_id, hir::CallFlags::kNone);
      return true;
    }

    // ---- Vector Compares (+ CR6) ----
    case PpcOpcode::kVcmpequb:
      EmitVmxCompare(ctx, instr, hir::Opcode::kVecCompareEq, hir::VecLaneType::kUint8);
      return true;
    case PpcOpcode::kVcmpequh:
      EmitVmxCompare(ctx, instr, hir::Opcode::kVecCompareEq, hir::VecLaneType::kUint16);
      return true;
    case PpcOpcode::kVcmpequw:
    case PpcOpcode::kVcmpequw128:
      EmitVmxCompare(ctx, instr, hir::Opcode::kVecCompareEq, hir::VecLaneType::kUint32);
      return true;
    case PpcOpcode::kVcmpeqfp:
    case PpcOpcode::kVcmpeqfp128:
      EmitVmxCompare(ctx, instr, hir::Opcode::kVecCompareEq, hir::VecLaneType::kFloat32);
      return true;
    case PpcOpcode::kVcmpgefp:
    case PpcOpcode::kVcmpgefp128:
      EmitVmxCompare(ctx, instr, hir::Opcode::kVecCompareGe, hir::VecLaneType::kFloat32);
      return true;
    case PpcOpcode::kVcmpgtfp:
    case PpcOpcode::kVcmpgtfp128:
      EmitVmxCompare(ctx, instr, hir::Opcode::kVecCompareGt, hir::VecLaneType::kFloat32);
      return true;
    case PpcOpcode::kVcmpgtub:
      EmitVmxCompare(ctx, instr, hir::Opcode::kVecCompareGt, hir::VecLaneType::kUint8);
      return true;
    case PpcOpcode::kVcmpgtuh:
      EmitVmxCompare(ctx, instr, hir::Opcode::kVecCompareGt, hir::VecLaneType::kUint16);
      return true;
    case PpcOpcode::kVcmpgtuw:
      EmitVmxCompare(ctx, instr, hir::Opcode::kVecCompareGt, hir::VecLaneType::kUint32);
      return true;
    case PpcOpcode::kVcmpgtsb:
      EmitVmxCompare(ctx, instr, hir::Opcode::kVecCompareGt, hir::VecLaneType::kInt8);
      return true;
    case PpcOpcode::kVcmpgtsh:
      EmitVmxCompare(ctx, instr, hir::Opcode::kVecCompareGt, hir::VecLaneType::kInt16);
      return true;
    case PpcOpcode::kVcmpgtsw:
      EmitVmxCompare(ctx, instr, hir::Opcode::kVecCompareGt, hir::VecLaneType::kInt32);
      return true;
    case PpcOpcode::kVcmpbfp:
    case PpcOpcode::kVcmpbfp128:
      EmitVmxBoundsCompareFp(ctx, instr);
      return true;

    // ---- Rotates & Shifts ----
    case PpcOpcode::kVrlb:
      EmitVrot(ctx, instr, hir::VecLaneType::kUint8, 8U);
      return true;
    case PpcOpcode::kVrlh:
      EmitVrot(ctx, instr, hir::VecLaneType::kUint16, 16U);
      return true;
    case PpcOpcode::kVrlw:
    case PpcOpcode::kVrlw128:
      EmitVrot(ctx, instr, hir::VecLaneType::kUint32, 32U);
      return true;
    case PpcOpcode::kVslb:
      ctx.StoreVr(instr.vd, b.VecShiftLeft(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                           hir::VecLaneType::kUint8));
      return true;
    case PpcOpcode::kVslh:
      ctx.StoreVr(instr.vd, b.VecShiftLeft(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                           hir::VecLaneType::kUint16));
      return true;
    case PpcOpcode::kVslw:
    case PpcOpcode::kVslw128:
      ctx.StoreVr(instr.vd, b.VecShiftLeft(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                           hir::VecLaneType::kUint32));
      return true;
    case PpcOpcode::kVsrb:
      ctx.StoreVr(instr.vd, b.VecShiftRight(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                            hir::VecLaneType::kUint8));
      return true;
    case PpcOpcode::kVsrh:
      ctx.StoreVr(instr.vd, b.VecShiftRight(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                            hir::VecLaneType::kUint16));
      return true;
    case PpcOpcode::kVsrw:
    case PpcOpcode::kVsrw128:
      ctx.StoreVr(instr.vd, b.VecShiftRight(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                            hir::VecLaneType::kUint32));
      return true;
    case PpcOpcode::kVsrab:
      ctx.StoreVr(instr.vd, b.VecShiftArithRight(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                                 hir::VecLaneType::kInt8));
      return true;
    case PpcOpcode::kVsrah:
      ctx.StoreVr(instr.vd, b.VecShiftArithRight(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                                 hir::VecLaneType::kInt16));
      return true;
    case PpcOpcode::kVsraw:
    case PpcOpcode::kVsraw128:
      ctx.StoreVr(instr.vd, b.VecShiftArithRight(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                                 hir::VecLaneType::kInt32));
      return true;
    case PpcOpcode::kVsl:
      EmitVslOrVsr128Bit(ctx, instr, true);
      return true;
    case PpcOpcode::kVsr:
      EmitVslOrVsr128Bit(ctx, instr, false);
      return true;
    case PpcOpcode::kVslo:
    case PpcOpcode::kVslo128:
      EmitVsloOrVsro(ctx, instr, true);
      return true;
    case PpcOpcode::kVsro:
    case PpcOpcode::kVsro128:
      EmitVsloOrVsro(ctx, instr, false);
      return true;
    case PpcOpcode::kVsldoi:
    case PpcOpcode::kVsldoi128: {
      std::array<std::uint8_t, 16> ppc_idx{};
      const std::uint8_t sh = instr.sh & 0x0FU;
      for (std::size_t p = 0U; p < 16U; ++p) {
        ppc_idx[p] = static_cast<std::uint8_t>(p + sh);
      }
      ctx.StoreVr(instr.vd,
                  b.VecPermute(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                               b.LoadConstantVec128(MakeHostPermuteFromPpcBytes(ppc_idx))));
      return true;
    }

    // ---- Permute, Swizzle, Merge & Splat ----
    case PpcOpcode::kVperm:
    case PpcOpcode::kVperm128:
      ctx.StoreVr(instr.vd, EmitVpermHelper(b, ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                            ctx.LoadVr(instr.vc)));
      return true;
    case PpcOpcode::kVpermwi128:
      ctx.StoreVr(instr.vd, b.VecSwizzle(ctx.LoadVr(instr.vb), ConvertPermWiToSwizzle(instr.perm)));
      return true;
    case PpcOpcode::kVrlimi128:
      EmitVrlimi128(ctx, instr);
      return true;
    case PpcOpcode::kVmrghb: {
      constexpr hir::Vec128 k_perm = MakeHostPermuteFromPpcBytes(
          {0U, 16U, 1U, 17U, 2U, 18U, 3U, 19U, 4U, 20U, 5U, 21U, 6U, 22U, 7U, 23U});
      ctx.StoreVr(instr.vd, b.VecPermute(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                         b.LoadConstantVec128(k_perm)));
      return true;
    }
    case PpcOpcode::kVmrglb: {
      constexpr hir::Vec128 k_perm = MakeHostPermuteFromPpcBytes(
          {8U, 24U, 9U, 25U, 10U, 26U, 11U, 27U, 12U, 28U, 13U, 29U, 14U, 30U, 15U, 31U});
      ctx.StoreVr(instr.vd, b.VecPermute(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                         b.LoadConstantVec128(k_perm)));
      return true;
    }
    case PpcOpcode::kVmrghh: {
      constexpr hir::Vec128 k_perm = MakeHostPermuteFromPpcBytes(
          {0U, 1U, 16U, 17U, 2U, 3U, 18U, 19U, 4U, 5U, 20U, 21U, 6U, 7U, 22U, 23U});
      ctx.StoreVr(instr.vd, b.VecPermute(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                         b.LoadConstantVec128(k_perm)));
      return true;
    }
    case PpcOpcode::kVmrglh: {
      constexpr hir::Vec128 k_perm = MakeHostPermuteFromPpcBytes(
          {8U, 9U, 24U, 25U, 10U, 11U, 26U, 27U, 12U, 13U, 28U, 29U, 14U, 15U, 30U, 31U});
      ctx.StoreVr(instr.vd, b.VecPermute(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                         b.LoadConstantVec128(k_perm)));
      return true;
    }
    case PpcOpcode::kVmrghw:
    case PpcOpcode::kVmrghw128: {
      constexpr hir::Vec128 k_perm = MakeHostPermuteFromWords({0U, 4U, 1U, 5U});
      ctx.StoreVr(instr.vd, b.VecPermute(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                         b.LoadConstantVec128(k_perm)));
      return true;
    }
    case PpcOpcode::kVmrglw:
    case PpcOpcode::kVmrglw128: {
      constexpr hir::Vec128 k_perm = MakeHostPermuteFromWords({2U, 6U, 3U, 7U});
      ctx.StoreVr(instr.vd, b.VecPermute(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                         b.LoadConstantVec128(k_perm)));
      return true;
    }
    case PpcOpcode::kVspltb:
      ctx.StoreVr(instr.vd, b.VecSplat(ctx.LoadVr(instr.vb), hir::VecLaneType::kUint8,
                                       static_cast<std::uint8_t>((instr.uimm & 0x0FU) ^ 3U)));
      return true;
    case PpcOpcode::kVsplth:
      ctx.StoreVr(instr.vd, b.VecSplat(ctx.LoadVr(instr.vb), hir::VecLaneType::kUint16,
                                       static_cast<std::uint8_t>((instr.uimm & 0x07U) ^ 1U)));
      return true;
    case PpcOpcode::kVspltw:
    case PpcOpcode::kVspltw128:
      ctx.StoreVr(instr.vd, b.VecSplat(ctx.LoadVr(instr.vb), hir::VecLaneType::kUint32,
                                       static_cast<std::uint8_t>(instr.uimm & 0x03U)));
      return true;
    case PpcOpcode::kVspltisb:
      ctx.StoreVr(instr.vd,
                  b.VecLoadConst(hir::Vec128::SplatU8(static_cast<std::uint8_t>(instr.simm))));
      return true;
    case PpcOpcode::kVspltish:
      ctx.StoreVr(instr.vd, b.VecLoadConst(MakeSplatU16(static_cast<std::uint16_t>(instr.simm))));
      return true;
    case PpcOpcode::kVspltisw:
    case PpcOpcode::kVspltisw128:
      ctx.StoreVr(instr.vd,
                  b.VecLoadConst(hir::Vec128::SplatU32(static_cast<std::uint32_t>(instr.simm))));
      return true;

    // ---- Integer Multiply / Multiply-Add / Sum-Across ----
    case PpcOpcode::kVmuloub:
      EmitVmulByteEvenOdd(ctx, instr, /*is_even=*/false, /*is_signed=*/false);
      return true;
    case PpcOpcode::kVmuleub:
      EmitVmulByteEvenOdd(ctx, instr, /*is_even=*/true, /*is_signed=*/false);
      return true;
    case PpcOpcode::kVmulosb:
      EmitVmulByteEvenOdd(ctx, instr, /*is_even=*/false, /*is_signed=*/true);
      return true;
    case PpcOpcode::kVmulesb:
      EmitVmulByteEvenOdd(ctx, instr, /*is_even=*/true, /*is_signed=*/true);
      return true;
    case PpcOpcode::kVmulouh:
      EmitVmulHalfEvenOdd(ctx, instr, /*is_even=*/false, /*is_signed=*/false);
      return true;
    case PpcOpcode::kVmuleuh:
      EmitVmulHalfEvenOdd(ctx, instr, /*is_even=*/true, /*is_signed=*/false);
      return true;
    case PpcOpcode::kVmulosh:
      EmitVmulHalfEvenOdd(ctx, instr, /*is_even=*/false, /*is_signed=*/true);
      return true;
    case PpcOpcode::kVmulesh:
      EmitVmulHalfEvenOdd(ctx, instr, /*is_even=*/true, /*is_signed=*/true);
      return true;
    case PpcOpcode::kVmladduhm:
      ctx.StoreVr(instr.vd, b.VecAdd(b.VecMul(ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                              hir::VecLaneType::kUint16),
                                     ctx.LoadVr(instr.vc), hir::VecLaneType::kUint16));
      return true;
    case PpcOpcode::kVmhaddshs:
      EmitVmhaddshs(ctx, instr, /*round=*/false);
      return true;
    case PpcOpcode::kVmhraddshs:
      EmitVmhaddshs(ctx, instr, /*round=*/true);
      return true;
    case PpcOpcode::kVmsumubm:
      EmitVmsumBytes(ctx, instr, /*signed_a=*/false);
      return true;
    case PpcOpcode::kVmsummbm:
      EmitVmsumBytes(ctx, instr, /*signed_a=*/true);
      return true;
    case PpcOpcode::kVmsumuhm:
      EmitVmsumHalfs(ctx, instr, /*is_signed=*/false, /*saturate=*/false);
      return true;
    case PpcOpcode::kVmsumuhs:
      EmitVmsumHalfs(ctx, instr, /*is_signed=*/false, /*saturate=*/true);
      return true;
    case PpcOpcode::kVmsumshm:
      EmitVmsumHalfs(ctx, instr, /*is_signed=*/true, /*saturate=*/false);
      return true;
    case PpcOpcode::kVmsumshs:
      EmitVmsumHalfs(ctx, instr, /*is_signed=*/true, /*saturate=*/true);
      return true;
    case PpcOpcode::kVsum4ubs:
      EmitVsum4(ctx, instr, /*is_half=*/false, /*is_signed=*/false);
      return true;
    case PpcOpcode::kVsum4sbs:
      EmitVsum4(ctx, instr, /*is_half=*/false, /*is_signed=*/true);
      return true;
    case PpcOpcode::kVsum4shs:
      EmitVsum4(ctx, instr, /*is_half=*/true, /*is_signed=*/true);
      return true;
    case PpcOpcode::kVsum2sws:
      EmitVsum2Sws(ctx, instr);
      return true;
    case PpcOpcode::kVsumsws:
      EmitVsumSws(ctx, instr);
      return true;

    // ---- Pack / Unpack (AltiVec & VMX128 D3D) ----
    case PpcOpcode::kVpkuhum:
    case PpcOpcode::kVpkuhum128:
      ctx.StoreVr(instr.vd, EmitIntVecPack(b, ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                           hir::PackType::kUint8Wrap));
      return true;
    case PpcOpcode::kVpkuwum:
    case PpcOpcode::kVpkuwum128:
      ctx.StoreVr(instr.vd, EmitIntVecPack(b, ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                           hir::PackType::kUint16Wrap));
      return true;
    case PpcOpcode::kVpkuhus:
    case PpcOpcode::kVpkuhus128: {
      hir::HIRValue* va_raw = ctx.LoadVr(instr.va);
      hir::HIRValue* vb_raw = ctx.LoadVr(instr.vb);
      hir::HIRValue* cap = b.LoadConstantVec128(MakeSplatU16(0x00FFU));
      hir::HIRValue* sat_mask = b.VecOr(b.VecCompareGt(va_raw, cap, hir::VecLaneType::kUint16),
                                        b.VecCompareGt(vb_raw, cap, hir::VecLaneType::kUint16));
      LatchVscrSatFromVecMask(ctx, sat_mask);
      hir::HIRValue* a = b.VecMin(va_raw, cap, hir::VecLaneType::kUint16);
      hir::HIRValue* rhs = b.VecMin(vb_raw, cap, hir::VecLaneType::kUint16);
      ctx.StoreVr(instr.vd, EmitIntVecPack(b, a, rhs, hir::PackType::kUint8Wrap));
      return true;
    }
    case PpcOpcode::kVpkuwus:
    case PpcOpcode::kVpkuwus128: {
      hir::HIRValue* va_raw = ctx.LoadVr(instr.va);
      hir::HIRValue* vb_raw = ctx.LoadVr(instr.vb);
      hir::HIRValue* cap = b.LoadConstantVec128(hir::Vec128::SplatU32(0x0000FFFFU));
      hir::HIRValue* sat_mask = b.VecOr(b.VecCompareGt(va_raw, cap, hir::VecLaneType::kUint32),
                                        b.VecCompareGt(vb_raw, cap, hir::VecLaneType::kUint32));
      LatchVscrSatFromVecMask(ctx, sat_mask);
      hir::HIRValue* a = b.VecMin(va_raw, cap, hir::VecLaneType::kUint32);
      hir::HIRValue* rhs = b.VecMin(vb_raw, cap, hir::VecLaneType::kUint32);
      ctx.StoreVr(instr.vd, EmitIntVecPack(b, a, rhs, hir::PackType::kUint16Wrap));
      return true;
    }
    case PpcOpcode::kVpkshus:
    case PpcOpcode::kVpkshus128:
      ctx.StoreVr(instr.vd, EmitIntVecPack(b, ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                           hir::PackType::kUint8Saturate));
      return true;
    case PpcOpcode::kVpkswus:
    case PpcOpcode::kVpkswus128:
      ctx.StoreVr(instr.vd, EmitIntVecPack(b, ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                           hir::PackType::kUint16Saturate));
      return true;
    case PpcOpcode::kVpkshss:
    case PpcOpcode::kVpkshss128:
      ctx.StoreVr(instr.vd, EmitIntVecPack(b, ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                           hir::PackType::kInt8Saturate));
      return true;
    case PpcOpcode::kVpkswss:
    case PpcOpcode::kVpkswss128:
      ctx.StoreVr(instr.vd, EmitIntVecPack(b, ctx.LoadVr(instr.va), ctx.LoadVr(instr.vb),
                                           hir::PackType::kInt16Saturate));
      return true;
    case PpcOpcode::kVupkhsb:
    case PpcOpcode::kVupkhsb128:
      ctx.StoreVr(instr.vd, EmitIntVecUnpack(b, ctx.LoadVr(instr.vb), hir::PackType::kSbyteHi));
      return true;
    case PpcOpcode::kVupklsb:
    case PpcOpcode::kVupklsb128:
      ctx.StoreVr(instr.vd, EmitIntVecUnpack(b, ctx.LoadVr(instr.vb), hir::PackType::kSbyteLo));
      return true;
    case PpcOpcode::kVupkhsh:
    case PpcOpcode::kVupkhsh128:
      ctx.StoreVr(instr.vd, EmitIntVecUnpack(b, ctx.LoadVr(instr.vb), hir::PackType::kShortHi));
      return true;
    case PpcOpcode::kVupklsh:
    case PpcOpcode::kVupklsh128:
      ctx.StoreVr(instr.vd, EmitIntVecUnpack(b, ctx.LoadVr(instr.vb), hir::PackType::kShortLo));
      return true;
    case PpcOpcode::kVpkpx:
      EmitVpkpx(ctx, instr);
      return true;
    case PpcOpcode::kVupkhpx:
      EmitVupkpx(ctx, instr, /*high_half=*/true);
      return true;
    case PpcOpcode::kVupklpx:
      EmitVupkpx(ctx, instr, /*high_half=*/false);
      return true;
    case PpcOpcode::kVpkd3d128:
      EmitVpkd3d128(ctx, instr);
      return true;
    case PpcOpcode::kVupkd3d128:
      EmitVupkd3d128(ctx, instr);
      return true;

    default:
      return false;
  }
}

}  // namespace xello::cpu::ppc::detail
