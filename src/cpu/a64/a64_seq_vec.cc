// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_emitter.h"
#include "xello/cpu/ppc/ppc_fpscr.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace xello::cpu::a64 {

namespace {

using namespace Xbyak_aarch64;

[[nodiscard]] std::uint32_t RegBit(const Reg& reg) noexcept {
  const std::uint32_t idx = reg.getIdx();
  return idx < 32U ? (1U << idx) : 0U;
}

// ============================================================================
// VMX128 C++ Runtime Helpers (ScopedVmxFpcr: FEAT_AFP FPCR.AH / M3 FZ|DN)
// ============================================================================

// Xenon VMX128 IEEE-754 mantissa biases used by vpkd3d128 / vupkd3d128:
// - 3.0f (0x40400000, [2.0, 4.0), ULP = 2^-22): used by ALL integer vpkd3d128 packs (both signed
//   and unsigned) and by SIGNED vupkd3d128 unpack fields (NORMSHORT2, NORMSHORT4, NORMPACKED32
//   X/Y/Z).
// - 1.0f (0x3F800000, [1.0, 2.0), ULP = 2^-23): used by UNSIGNED vupkd3d128 unpack fields
//   (D3DCOLOR RGBA bytes, NORMPACKED32 2-bit unsigned W, UINT_2_10_10_10, USHORT2/4).
constexpr std::uint32_t k_xenon_d3d_bias_bits = 0x40400000U;   // 3.0f
constexpr std::uint32_t k_xenon_d3d_bias1_bits = 0x3F800000U;  // 1.0f
constexpr std::uint32_t k_float32_zero_bits = 0x00000000U;     // 0.0f
constexpr std::uint32_t k_float32_one_bits = 0x3F800000U;      // 1.0f

[[nodiscard]] std::uint16_t Float32ToFloat16Bits(float v) noexcept {
  // Xenon vpkd3d128 FLOAT16_2 / FLOAT16_4 saturates overflow/Inf to +/-65504.0f (0x7BFF / 0xFBFF)
  // rather than emitting IEEE +/-Inf (0x7C00 / 0xFC00), and maps NaN to 0.
  constexpr float k_max_fp16 = 65504.0F;
  if (std::isnan(v)) {
    return 0x0000U;
  }
  if (v >= k_max_fp16) {
    return 0x7BFFU;
  }
  if (v <= -k_max_fp16) {
    return 0xFBFFU;
  }
  const auto f = static_cast<__fp16>(v);
  return std::bit_cast<std::uint16_t>(f);
}

[[nodiscard]] float Float16BitsToFloat32(std::uint16_t h) noexcept {
  const auto f = std::bit_cast<__fp16>(h);
  return static_cast<float>(f);
}

[[nodiscard]] std::uint32_t ClampBiasedUnsigned(float f, std::uint32_t bit_width) noexcept {
  // Exact Xenon vpkd3d128 unsigned 3.0-biased clamp:
  //   Range [3.0f, 3.0f + mask * 2^-22] -> low `bit_width` mantissa bits [0 .. mask].
  //   NaN (including 0xFFFFFFFF) or <= 3.0f saturates to 0; >= max saturates to mask.
  const std::uint32_t mask = (1U << bit_width) - 1U;
  const auto min_f = std::bit_cast<float>(k_xenon_d3d_bias_bits);
  const auto max_f = std::bit_cast<float>(k_xenon_d3d_bias_bits | mask);
  if (std::isnan(f) || f <= min_f) {
    return 0U;
  }
  if (f >= max_f) {
    return mask;
  }
  return std::bit_cast<std::uint32_t>(f) & mask;
}

[[nodiscard]] std::uint32_t ClampBiasedSigned(float f, std::uint32_t bit_width) noexcept {
  // Exact Xenon vpkd3d128 signed 3.0-biased clamp:
  //   Range [3.0f - half * 2^-22, 3.0f + (half - 1) * 2^-22] (spans [2.0, 4.0)) ->
  //   2's complement low `bit_width` mantissa bits.
  //   NaN (including 0xFFFFFFFF) or <= min_f saturates to -half (bit pattern `half`);
  //   >= max_f saturates to +(half - 1).
  const std::uint32_t mask = (1U << bit_width) - 1U;
  const std::uint32_t half = 1U << (bit_width - 1U);
  const auto min_f = std::bit_cast<float>(k_xenon_d3d_bias_bits - half);
  const auto max_f = std::bit_cast<float>(k_xenon_d3d_bias_bits + (half - 1U));
  if (std::isnan(f) || f <= min_f) {
    return half;
  }
  if (f >= max_f) {
    return half - 1U;
  }
  return std::bit_cast<std::uint32_t>(f) & mask;
}

[[nodiscard]] std::int32_t SignExtendBits(std::uint32_t raw, std::uint32_t bit_width) noexcept {
  const std::uint32_t sign_bit = 1U << (bit_width - 1U);
  const std::uint32_t mask = (1U << bit_width) - 1U;
  const std::uint32_t masked = raw & mask;
  return ((masked & sign_bit) != 0U) ? static_cast<std::int32_t>(masked | ~mask)
                                     : static_cast<std::int32_t>(masked);
}

[[nodiscard]] std::uint32_t EncodeBiasedUnsigned1f(std::uint32_t raw,
                                                   std::uint32_t bit_width) noexcept {
  const std::uint32_t mask = (1U << bit_width) - 1U;
  return k_xenon_d3d_bias1_bits | (raw & mask);
}

[[nodiscard]] std::uint32_t EncodeBiasedSigned(std::uint32_t raw,
                                               std::uint32_t bit_width) noexcept {
  const std::int32_t s = SignExtendBits(raw, bit_width);
  return k_xenon_d3d_bias_bits + static_cast<std::uint32_t>(s);
}

extern "C" void XelloA64VecLog2Helper(const ppc::PPCContext* ctx, const hir::Vec128* src,
                                      hir::Vec128* dst, std::uint32_t use_afp) noexcept {
  const ppc::ScopedVmxFpcr guard(ctx->vscr, use_afp == 0U);
  const auto in = src->AsF32();
  *dst = hir::Vec128::FromF32(std::log2f(in[0]), std::log2f(in[1]), std::log2f(in[2]),
                              std::log2f(in[3]));
}

extern "C" void XelloA64VecExp2Helper(const ppc::PPCContext* ctx, const hir::Vec128* src,
                                      hir::Vec128* dst, std::uint32_t use_afp) noexcept {
  const ppc::ScopedVmxFpcr guard(ctx->vscr, use_afp == 0U);
  const auto in = src->AsF32();
  *dst = hir::Vec128::FromF32(std::exp2f(in[0]), std::exp2f(in[1]), std::exp2f(in[2]),
                              std::exp2f(in[3]));
}

extern "C" void XelloA64VecShift128Helper(const hir::Vec128* src, hir::Vec128* dst,
                                          std::uint32_t shift_amount, std::uint32_t dir,
                                          std::uint32_t is_bit_mode) noexcept {
  // Raw host u8[0..15] little-endian 128-bit order (aligned with kVecPermute / kVecSwizzle).
  // dir: 0 = left, 1 = logical right, 2 = arithmetic right.
  const auto bytes = src->AsU8();
  std::array<std::uint8_t, 16> out{};

  if (is_bit_mode == 0U) {
    // kByte128 shift
    const std::uint32_t byte_shift = shift_amount;
    if (byte_shift < 16U) {
      if (dir == 0U) {
        for (std::uint32_t i = byte_shift; i < 16U; ++i) {
          out[i] = bytes[i - byte_shift];
        }
      } else {
        const std::uint8_t fill = (dir == 2U && (bytes[15] & 0x80U) != 0U) ? 0xFFU : 0x00U;
        out.fill(fill);
        for (std::uint32_t i = 0U; i < 16U - byte_shift; ++i) {
          out[i] = bytes[i + byte_shift];
        }
      }
    } else if (dir == 2U && (bytes[15] & 0x80U) != 0U) {
      out.fill(0xFFU);
    }
    *dst = hir::Vec128::FromBytes(out);
    return;
  }

  // kBit128 shift
  unsigned __int128 val = 0U;
  std::memcpy(&val, bytes.data(), sizeof(val));
  unsigned __int128 res = 0U;
  if (shift_amount < 128U) {
    if (dir == 0U) {
      res = val << shift_amount;
    } else if (dir == 1U) {
      res = val >> shift_amount;
    } else {
      const bool neg = (bytes[15] & 0x80U) != 0U;
      res = val >> shift_amount;
      if (neg && shift_amount > 0U) {
        const unsigned __int128 fill = (~static_cast<unsigned __int128>(0U))
                                       << (128U - shift_amount);
        res |= fill;
      }
    }
  } else if (dir == 2U && (bytes[15] & 0x80U) != 0U) {
    res = ~static_cast<unsigned __int128>(0U);
  }
  std::memcpy(out.data(), &res, sizeof(res));
  *dst = hir::Vec128::FromBytes(out);
}

}  // namespace

extern "C" void XelloA64VecPackD3d(const ppc::PPCContext* ctx, const hir::Vec128* lhs,
                                   const hir::Vec128* rhs, hir::Vec128* dst,
                                   std::uint32_t pack_type_raw, std::uint32_t use_afp) noexcept {
  const ppc::ScopedVmxFpcr guard(ctx->vscr, use_afp == 0U);
  const auto pack_type = static_cast<hir::PackType>(pack_type_raw);
  const auto in_f = lhs->AsF32();
  const auto in_i = lhs->AsI32();
  const auto rhs_u = rhs->AsU32();
  std::array<std::uint32_t, 4> out = rhs_u;

  // Xenon VMX128 vpkd3d128 (unrotated rot=0) writes 32-bit packed formats into PPC word 3
  // (out[3]) and 64-bit packed formats into PPC words 2..3 (out[2], out[3]), using big-endian
  // halfword order ((e0 << 16) | e1) inside each REV32-loaded 32-bit word.
  switch (pack_type) {
    case hir::PackType::kD3dColor: {
      // ARGB8888 packed in word 3: (A << 24) | (R << 16) | (G << 8) | B (3.0f-biased [0..255]).
      const std::uint32_t r = ClampBiasedUnsigned(in_f[0], 8U);
      const std::uint32_t g = ClampBiasedUnsigned(in_f[1], 8U);
      const std::uint32_t b = ClampBiasedUnsigned(in_f[2], 8U);
      const std::uint32_t a = ClampBiasedUnsigned(in_f[3], 8U);
      out[3] = (a << 24U) | (r << 16U) | (g << 8U) | b;
      break;
    }
    case hir::PackType::kFloat16_2: {
      const std::uint32_t h0 = Float32ToFloat16Bits(in_f[0]);
      const std::uint32_t h1 = Float32ToFloat16Bits(in_f[1]);
      out[3] = (h0 << 16U) | h1;
      break;
    }
    case hir::PackType::kFloat16_4: {
      const std::uint32_t h0 = Float32ToFloat16Bits(in_f[0]);
      const std::uint32_t h1 = Float32ToFloat16Bits(in_f[1]);
      const std::uint32_t h2 = Float32ToFloat16Bits(in_f[2]);
      const std::uint32_t h3 = Float32ToFloat16Bits(in_f[3]);
      out[2] = (h0 << 16U) | h1;
      out[3] = (h2 << 16U) | h3;
      break;
    }
    case hir::PackType::kUint2101010: {
      const std::uint32_t x = ClampBiasedUnsigned(in_f[0], 10U);
      const std::uint32_t y = ClampBiasedUnsigned(in_f[1], 10U);
      const std::uint32_t z = ClampBiasedUnsigned(in_f[2], 10U);
      const std::uint32_t w = ClampBiasedUnsigned(in_f[3], 2U);
      out[3] = x | (y << 10U) | (z << 20U) | (w << 30U);
      break;
    }
    case hir::PackType::kSint2101010: {
      // Xenon NORMPACKED32: signed 10-bit X/Y/Z ([-512..511]), unsigned 2-bit W ([0..3]).
      const std::uint32_t x = ClampBiasedSigned(in_f[0], 10U);
      const std::uint32_t y = ClampBiasedSigned(in_f[1], 10U);
      const std::uint32_t z = ClampBiasedSigned(in_f[2], 10U);
      const std::uint32_t w = ClampBiasedUnsigned(in_f[3], 2U);
      out[3] = x | (y << 10U) | (z << 20U) | (w << 30U);
      break;
    }
    case hir::PackType::kShort2: {
      const auto s0 = static_cast<std::uint16_t>(ClampBiasedSigned(in_f[0], 16U));
      const auto s1 = static_cast<std::uint16_t>(ClampBiasedSigned(in_f[1], 16U));
      out[3] = (static_cast<std::uint32_t>(s0) << 16U) | static_cast<std::uint32_t>(s1);
      break;
    }
    case hir::PackType::kShort4: {
      const auto s0 = static_cast<std::uint16_t>(ClampBiasedSigned(in_f[0], 16U));
      const auto s1 = static_cast<std::uint16_t>(ClampBiasedSigned(in_f[1], 16U));
      const auto s2 = static_cast<std::uint16_t>(ClampBiasedSigned(in_f[2], 16U));
      const auto s3 = static_cast<std::uint16_t>(ClampBiasedSigned(in_f[3], 16U));
      out[2] = (static_cast<std::uint32_t>(s0) << 16U) | static_cast<std::uint32_t>(s1);
      out[3] = (static_cast<std::uint32_t>(s2) << 16U) | static_cast<std::uint32_t>(s3);
      break;
    }
    case hir::PackType::kUShort2: {
      const auto u0 = static_cast<std::uint16_t>(ClampBiasedUnsigned(in_f[0], 16U));
      const auto u1 = static_cast<std::uint16_t>(ClampBiasedUnsigned(in_f[1], 16U));
      out[3] = (static_cast<std::uint32_t>(u0) << 16U) | static_cast<std::uint32_t>(u1);
      break;
    }
    case hir::PackType::kUShort4: {
      const auto u0 = static_cast<std::uint16_t>(ClampBiasedUnsigned(in_f[0], 16U));
      const auto u1 = static_cast<std::uint16_t>(ClampBiasedUnsigned(in_f[1], 16U));
      const auto u2 = static_cast<std::uint16_t>(ClampBiasedUnsigned(in_f[2], 16U));
      const auto u3 = static_cast<std::uint16_t>(ClampBiasedUnsigned(in_f[3], 16U));
      out[2] = (static_cast<std::uint32_t>(u0) << 16U) | static_cast<std::uint32_t>(u1);
      out[3] = (static_cast<std::uint32_t>(u2) << 16U) | static_cast<std::uint32_t>(u3);
      break;
    }
    default: {
      out = {static_cast<std::uint32_t>(in_i[0]), static_cast<std::uint32_t>(in_i[1]),
             static_cast<std::uint32_t>(in_i[2]), static_cast<std::uint32_t>(in_i[3])};
      break;
    }
  }
  *dst = hir::Vec128::FromU32(out[0], out[1], out[2], out[3]);
}

extern "C" void XelloA64VecUnpackD3d(const ppc::PPCContext* ctx, const hir::Vec128* src,
                                     hir::Vec128* dst, std::uint32_t pack_type_raw,
                                     std::uint32_t use_afp) noexcept {
  const ppc::ScopedVmxFpcr guard(ctx->vscr, use_afp == 0U);
  const auto pack_type = static_cast<hir::PackType>(pack_type_raw);
  const auto in_u = src->AsU32();
  // Xenon VMX128 vupkd3d128 reads 32-bit packed formats from PPC word 3 (in_u[3]) and 64-bit
  // packed formats from PPC words 2..3 (in_u[2], in_u[3]), with big-endian halfwords (hi16, lo16).
  const std::uint32_t w2 = in_u[2];
  const std::uint32_t w3 = in_u[3];

  switch (pack_type) {
    case hir::PackType::kD3dColor: {
      // Unpack ARGB8888 word 3 into Xenon 1.0f-biased RGBA floats (0x3F800000 | byte).
      const std::uint32_t r = EncodeBiasedUnsigned1f((w3 >> 16U) & 0xFFU, 8U);
      const std::uint32_t g = EncodeBiasedUnsigned1f((w3 >> 8U) & 0xFFU, 8U);
      const std::uint32_t b = EncodeBiasedUnsigned1f(w3 & 0xFFU, 8U);
      const std::uint32_t a = EncodeBiasedUnsigned1f((w3 >> 24U) & 0xFFU, 8U);
      *dst = hir::Vec128::FromU32(r, g, b, a);
      break;
    }
    case hir::PackType::kFloat16_2: {
      const float f0 = Float16BitsToFloat32(static_cast<std::uint16_t>((w3 >> 16U) & 0xFFFFU));
      const float f1 = Float16BitsToFloat32(static_cast<std::uint16_t>(w3 & 0xFFFFU));
      *dst = hir::Vec128::FromF32(f0, f1, 0.0F, 1.0F);
      break;
    }
    case hir::PackType::kFloat16_4: {
      const float f0 = Float16BitsToFloat32(static_cast<std::uint16_t>((w2 >> 16U) & 0xFFFFU));
      const float f1 = Float16BitsToFloat32(static_cast<std::uint16_t>(w2 & 0xFFFFU));
      const float f2 = Float16BitsToFloat32(static_cast<std::uint16_t>((w3 >> 16U) & 0xFFFFU));
      const float f3 = Float16BitsToFloat32(static_cast<std::uint16_t>(w3 & 0xFFFFU));
      *dst = hir::Vec128::FromF32(f0, f1, f2, f3);
      break;
    }
    case hir::PackType::kUint2101010: {
      const std::uint32_t x = EncodeBiasedUnsigned1f(w3 & 0x3FFU, 10U);
      const std::uint32_t y = EncodeBiasedUnsigned1f((w3 >> 10U) & 0x3FFU, 10U);
      const std::uint32_t z = EncodeBiasedUnsigned1f((w3 >> 20U) & 0x3FFU, 10U);
      const std::uint32_t w = EncodeBiasedUnsigned1f((w3 >> 30U) & 0x3U, 2U);
      *dst = hir::Vec128::FromU32(x, y, z, w);
      break;
    }
    case hir::PackType::kSint2101010: {
      // Xenon NORMPACKED32: 10-bit signed X/Y/Z (3.0f-biased: 0x40400000 + s10) + 2-bit unsigned
      // W (1.0f-biased: 0x3F800000 | u2).
      const std::uint32_t x = EncodeBiasedSigned(w3 & 0x3FFU, 10U);
      const std::uint32_t y = EncodeBiasedSigned((w3 >> 10U) & 0x3FFU, 10U);
      const std::uint32_t z = EncodeBiasedSigned((w3 >> 20U) & 0x3FFU, 10U);
      const std::uint32_t w = EncodeBiasedUnsigned1f((w3 >> 30U) & 0x3U, 2U);
      *dst = hir::Vec128::FromU32(x, y, z, w);
      break;
    }
    case hir::PackType::kShort2: {
      // Xenon NORMSHORT2: 2x signed 16-bit 3.0f-biased (hi16, lo16) + Z=0.0f, W=1.0f.
      const std::uint32_t s0 = EncodeBiasedSigned((w3 >> 16U) & 0xFFFFU, 16U);
      const std::uint32_t s1 = EncodeBiasedSigned(w3 & 0xFFFFU, 16U);
      *dst = hir::Vec128::FromU32(s0, s1, k_float32_zero_bits, k_float32_one_bits);
      break;
    }
    case hir::PackType::kShort4: {
      // Xenon NORMSHORT4: 4x signed 16-bit 3.0f-biased in words 2..3 (hi16, lo16).
      const std::uint32_t s0 = EncodeBiasedSigned((w2 >> 16U) & 0xFFFFU, 16U);
      const std::uint32_t s1 = EncodeBiasedSigned(w2 & 0xFFFFU, 16U);
      const std::uint32_t s2 = EncodeBiasedSigned((w3 >> 16U) & 0xFFFFU, 16U);
      const std::uint32_t s3 = EncodeBiasedSigned(w3 & 0xFFFFU, 16U);
      *dst = hir::Vec128::FromU32(s0, s1, s2, s3);
      break;
    }
    case hir::PackType::kUShort2: {
      const std::uint32_t u0 = EncodeBiasedUnsigned1f((w3 >> 16U) & 0xFFFFU, 16U);
      const std::uint32_t u1 = EncodeBiasedUnsigned1f(w3 & 0xFFFFU, 16U);
      *dst = hir::Vec128::FromU32(u0, u1, k_float32_zero_bits, k_float32_one_bits);
      break;
    }
    case hir::PackType::kUShort4: {
      const std::uint32_t u0 = EncodeBiasedUnsigned1f((w2 >> 16U) & 0xFFFFU, 16U);
      const std::uint32_t u1 = EncodeBiasedUnsigned1f(w2 & 0xFFFFU, 16U);
      const std::uint32_t u2 = EncodeBiasedUnsigned1f((w3 >> 16U) & 0xFFFFU, 16U);
      const std::uint32_t u3 = EncodeBiasedUnsigned1f(w3 & 0xFFFFU, 16U);
      *dst = hir::Vec128::FromU32(u0, u1, u2, u3);
      break;
    }
    default:
      *dst = *src;
      break;
  }
}

bool A64Emitter::EmitVecInstr(const hir::HIRInstr* instr) {
  CodeGenerator& cg = Asm();
  const hir::Opcode op = instr->opcode;
  const hir::HIRValue* dst = instr->dest;

  switch (op) {
    case hir::Opcode::kVecLoadConst: {
      ScopedTempVec tv(*this, 0U, 0U);
      const VReg d = DestVec(dst, tv.V());
      EmitLoadVec128Const(d, instr->src1.value->ConstantVec128());
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecSplat: {
      const hir::HIRValue* src = instr->src1.value;
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      const auto src_lane = static_cast<std::uint32_t>(instr->src2.imm_u64);
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg d = DestVec(dst, tv0.V());

      if (src->type == hir::TypeName::kVec128) {
        ScopedTempVec tv_src(*this, RegBit(d), 1U);
        const VReg s = LoadVec(src, tv_src.V());
        switch (lane) {
          case hir::VecLaneType::kInt8:
          case hir::VecLaneType::kUint8:
            cg.dup(d.b16, s.b[src_lane & 15U]);
            break;
          case hir::VecLaneType::kInt16:
          case hir::VecLaneType::kUint16:
            cg.dup(d.h8, s.h[src_lane & 7U]);
            break;
          case hir::VecLaneType::kInt32:
          case hir::VecLaneType::kUint32:
          case hir::VecLaneType::kFloat32:
            cg.dup(d.s4, s.s[src_lane & 3U]);
            break;
          case hir::VecLaneType::kInt64:
          case hir::VecLaneType::kUint64:
          case hir::VecLaneType::kFloat64:
            cg.dup(d.d2, s.d[src_lane & 1U]);
            break;
        }
      } else if (hir::IsFloatType(src->type)) {
        ScopedTempVec tv_src(*this, RegBit(d), 1U);
        const VReg s = LoadVec(src, tv_src.V());
        if (src->type == hir::TypeName::kFloat64) {
          cg.dup(d.d2, s.d[0]);
        } else {
          cg.dup(d.s4, s.s[0]);
        }
      } else {
        switch (lane) {
          case hir::VecLaneType::kInt8:
          case hir::VecLaneType::kUint8: {
            const WReg s = LoadGpr32(src, cg.w16);
            cg.dup(d.b16, s);
            break;
          }
          case hir::VecLaneType::kInt16:
          case hir::VecLaneType::kUint16: {
            const WReg s = LoadGpr32(src, cg.w16);
            cg.dup(d.h8, s);
            break;
          }
          case hir::VecLaneType::kInt32:
          case hir::VecLaneType::kUint32:
          case hir::VecLaneType::kFloat32: {
            const WReg s = LoadGpr32(src, cg.w16);
            cg.dup(d.s4, s);
            break;
          }
          case hir::VecLaneType::kInt64:
          case hir::VecLaneType::kUint64:
          case hir::VecLaneType::kFloat64: {
            const XReg s = LoadGpr64(src, cg.x16);
            cg.dup(d.d2, s);
            break;
          }
        }
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecExtract: {
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      const auto idx = static_cast<std::uint32_t>(instr->src2.imm_u64);
      ScopedTempVec tv_src(*this, 0U, 0U);
      const VReg s = LoadVec(instr->src1.value, tv_src.V());

      switch (lane) {
        case hir::VecLaneType::kInt8:
        case hir::VecLaneType::kUint8: {
          const WReg d = DestGpr32(dst, cg.w16);
          cg.umov(d, s.b[idx & 15U]);
          CommitGpr32(dst, d);
          break;
        }
        case hir::VecLaneType::kInt16:
        case hir::VecLaneType::kUint16: {
          const WReg d = DestGpr32(dst, cg.w16);
          cg.umov(d, s.h[idx & 7U]);
          CommitGpr32(dst, d);
          break;
        }
        case hir::VecLaneType::kInt32:
        case hir::VecLaneType::kUint32: {
          const WReg d = DestGpr32(dst, cg.w16);
          cg.umov(d, s.s[idx & 3U]);
          CommitGpr32(dst, d);
          break;
        }
        case hir::VecLaneType::kInt64:
        case hir::VecLaneType::kUint64: {
          const XReg d = DestGpr64(dst, cg.x16);
          cg.umov(d, s.d[idx & 1U]);
          CommitGpr(dst, d);
          break;
        }
        case hir::VecLaneType::kFloat32: {
          ScopedTempVec tv_d(*this, RegBit(s), 1U);
          const VReg d = DestVec(dst, tv_d.V());
          cg.dup(SRegFor(d.getIdx()), s.s[idx & 3U]);
          CommitVec(dst, d);
          break;
        }
        case hir::VecLaneType::kFloat64: {
          ScopedTempVec tv_d(*this, RegBit(s), 1U);
          const VReg d = DestVec(dst, tv_d.V());
          cg.dup(DRegFor(d.getIdx()), s.d[idx & 1U]);
          CommitVec(dst, d);
          break;
        }
      }
      return true;
    }

    case hir::Opcode::kVecInsert: {
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      const auto idx = static_cast<std::uint32_t>(instr->src3.imm_u64);
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s_vec = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s_vec), 1U);
      const VReg d = DestVec(dst, tv1.V());

      if (hir::IsFloatType(instr->src2.value->type)) {
        ScopedTempVec tv_sc(*this, RegBit(s_vec) | RegBit(d), 2U);
        const VReg sc = LoadVec(instr->src2.value, tv_sc.V());
        // Avoid clobbering sc if d aliases sc.
        const VReg out = (d.getIdx() == sc.getIdx()) ? tv1.V() : d;
        if (out.getIdx() != s_vec.getIdx()) {
          cg.mov(out.b16, s_vec.b16);
        }
        if (lane == hir::VecLaneType::kFloat64) {
          cg.ins(out.d[idx & 1U], sc.d[0]);
        } else {
          cg.ins(out.s[idx & 3U], sc.s[0]);
        }
        CommitVec(dst, out);
      } else {
        if (d.getIdx() != s_vec.getIdx()) {
          cg.mov(d.b16, s_vec.b16);
        }
        switch (lane) {
          case hir::VecLaneType::kInt8:
          case hir::VecLaneType::kUint8: {
            const WReg sc = LoadGpr32(instr->src2.value, cg.w16);
            cg.ins(d.b[idx & 15U], sc);
            break;
          }
          case hir::VecLaneType::kInt16:
          case hir::VecLaneType::kUint16: {
            const WReg sc = LoadGpr32(instr->src2.value, cg.w16);
            cg.ins(d.h[idx & 7U], sc);
            break;
          }
          case hir::VecLaneType::kInt32:
          case hir::VecLaneType::kUint32:
          case hir::VecLaneType::kFloat32: {
            const WReg sc = LoadGpr32(instr->src2.value, cg.w16);
            cg.ins(d.s[idx & 3U], sc);
            break;
          }
          case hir::VecLaneType::kInt64:
          case hir::VecLaneType::kUint64:
          case hir::VecLaneType::kFloat64: {
            const XReg sc = LoadGpr64(instr->src2.value, cg.x16);
            cg.ins(d.d[idx & 1U], sc);
            break;
          }
        }
        CommitVec(dst, d);
      }
      return true;
    }

    case hir::Opcode::kVecPermute: {
      // Single-instruction 2-register Apple Silicon NEON TBL:
      //   out[i] = (ctrl[i] & 0x1F) < 16 ? v1[idx] : v2[idx - 16]
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg v1 = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(v1), 1U);
      const VReg v2 = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv_ctrl(*this, RegBit(v1) | RegBit(v2), 2U);
      const VReg ctrl = LoadVec(instr->src3.value, tv_ctrl.V());
      ScopedTempVec tv_idx(*this, RegBit(v1) | RegBit(v2) | RegBit(ctrl), 3U);
      const VReg d = DestVec(dst, tv_idx.V());

      if (v1.getIdx() == v2.getIdx()) {
        // Identical sources: single-register TBL with mask 0x0F.
        cg.movi(tv_idx.V().b16, 0x0FU);
        cg.and_(tv_idx.V().b16, ctrl.b16, tv_idx.V().b16);
        cg.tbl(d.b16, v1.b16, 1U, tv_idx.V().b16);
      } else if (v2.getIdx() == v1.getIdx() + 1U) {
        // Optimal path: RegisterAllocationPass honored kPreferAdjacentPair {vN, vN+1}!
        cg.movi(tv_idx.V().b16, 0x1FU);
        cg.and_(tv_idx.V().b16, ctrl.b16, tv_idx.V().b16);
        cg.tbl(d.b16, VReg16BList(v1.b16, v2.b16), tv_idx.V().b16);
      } else {
        // Non-adjacent sources: copy into consecutive scratch pair {vP, vP+1} and emit 2-reg TBL.
        cg.movi(tv_idx.V().b16, 0x1FU);
        cg.and_(tv_idx.V().b16, ctrl.b16, tv_idx.V().b16);
        ScopedTempVecPair pair(*this, RegBit(v1) | RegBit(v2) | RegBit(tv_idx.V()) | RegBit(d));
        cg.mov(pair.First().b16, v1.b16);
        cg.mov(pair.Second().b16, v2.b16);
        cg.tbl(d.b16, VReg16BList(pair.First().b16, pair.Second().b16), tv_idx.V().b16);
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecSwizzle: {
      const auto mask = static_cast<std::uint32_t>(instr->src2.imm_u64);
      std::array<std::uint8_t, 16> tbl_ctrl{};
      for (std::uint32_t lane = 0U; lane < 4U; ++lane) {
        const auto src_word = static_cast<std::uint8_t>((mask >> (lane * 2U)) & 3U);
        const auto base_byte = static_cast<std::uint8_t>(src_word * 4U);
        tbl_ctrl[lane * 4U + 0U] = static_cast<std::uint8_t>(base_byte + 0U);
        tbl_ctrl[lane * 4U + 1U] = static_cast<std::uint8_t>(base_byte + 1U);
        tbl_ctrl[lane * 4U + 2U] = static_cast<std::uint8_t>(base_byte + 2U);
        tbl_ctrl[lane * 4U + 3U] = static_cast<std::uint8_t>(base_byte + 3U);
      }
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv_ctrl(*this, RegBit(s), 1U);
      EmitLoadVec128Const(tv_ctrl.V(), hir::Vec128::FromBytes(tbl_ctrl));
      ScopedTempVec tv_d(*this, RegBit(s) | RegBit(tv_ctrl.V()), 2U);
      const VReg d = DestVec(dst, tv_d.V());
      cg.tbl(d.b16, s.b16, 1U, tv_ctrl.V().b16);
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecShiftLeft:
    case hir::Opcode::kVecShiftRight:
    case hir::Opcode::kVecShiftArithRight: {
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      const hir::VecShiftMode mode = hir::UnpackVecShiftMode(instr->flags);

      if (mode == hir::VecShiftMode::kByte128 || mode == hir::VecShiftMode::kBit128) {
        // 128-bit byte or bit shift via clean stack-marshaled runtime helper (zero aliasing).
        if (ModuleHasVmxFp()) {
          EnsureFpcrMode(FpcrMode::kScalar);
        }
        const LiveSaveState live = ComputeLiveAcross(instr);
        {
          ScopedTempVec tv_src(*this, 0U, 0U);
          const VReg s = LoadVec(instr->src1.value, tv_src.V());
          // Extract shift amount (supports both scalar i8/i32 and v128 low byte).
          if (instr->src2.value->type == hir::TypeName::kVec128) {
            ScopedTempVec tv_sh(*this, RegBit(s), 1U);
            const VReg shv = LoadVec(instr->src2.value, tv_sh.V());
            cg.umov(cg.w17, shv.b[0]);
          } else {
            const WReg shw = LoadGpr32(instr->src2.value, cg.w17);
            if (shw.getIdx() != reg_idx_scratch1) {
              cg.mov(cg.w17, shw);
            }
          }
          // Stash input Vec128 in dedicated helper staging slot before releasing temp vecs.
          EmitStoreStack128(QRegFor(s.getIdx()), helper_vec_arg_offset_);
        }
        EmitSaveLiveRegs(live);

        // Note: w17 holds the shift amount! Move to w2 BEFORE EmitAddImmSafe (which uses x16/x17
        // for huge stack frames > 4 KiB).
        cg.mov(cg.w2, cg.w17);
        EmitAddImmSafe(cg.x0, cg.sp, static_cast<std::int64_t>(helper_vec_arg_offset_));
        EmitAddImmSafe(cg.x1, cg.sp, static_cast<std::int64_t>(helper_vec_arg_offset_) + 16);
        const std::uint32_t dir = (op == hir::Opcode::kVecShiftLeft)
                                      ? 0U
                                      : ((op == hir::Opcode::kVecShiftRight) ? 1U : 2U);
        cg.mov(cg.w3, dir);
        cg.mov(cg.w4, (mode == hir::VecShiftMode::kBit128) ? 1U : 0U);
        EmitLoadImm64(cg.x16, reinterpret_cast<std::uintptr_t>(&XelloA64VecShift128Helper));
        cg.blr(cg.x16);

        EmitRestoreLiveRegs(live);
        ScopedTempVec tv_out(*this, 0U, 2U);
        const VReg d = DestVec(dst, tv_out.V());
        EmitLoadStack128(QRegFor(d.getIdx()), helper_vec_arg_offset_ + 16);
        CommitVec(dst, d);
        return true;
      }

      // Per-lane shifts via NEON USHL / SSHL (positive = left, negative = right).
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv_sh(*this, RegBit(s), 1U);
      ScopedTempVec tv_mask(*this, RegBit(s) | RegBit(tv_sh.V()), 2U);
      ScopedTempVec tv_d(*this, RegBit(s) | RegBit(tv_sh.V()) | RegBit(tv_mask.V()), 3U);
      const VReg d = DestVec(dst, tv_d.V());

      if (instr->src2.value->type == hir::TypeName::kVec128) {
        const VReg sh_in = LoadVec(instr->src2.value, tv_sh.V());
        if (sh_in.getIdx() != tv_sh.Idx()) {
          cg.mov(tv_sh.V().b16, sh_in.b16);
        }
      } else {
        const WReg sh_w = LoadGpr32(instr->src2.value, cg.w16);
        switch (lane) {
          case hir::VecLaneType::kInt8:
          case hir::VecLaneType::kUint8:
            cg.dup(tv_sh.V().b16, sh_w);
            break;
          case hir::VecLaneType::kInt16:
          case hir::VecLaneType::kUint16:
            cg.dup(tv_sh.V().h8, sh_w);
            break;
          case hir::VecLaneType::kInt32:
          case hir::VecLaneType::kUint32:
          case hir::VecLaneType::kFloat32:
            cg.dup(tv_sh.V().s4, sh_w);
            break;
          case hir::VecLaneType::kInt64:
          case hir::VecLaneType::kUint64:
          case hir::VecLaneType::kFloat64:
            cg.dup(tv_sh.V().d2, XRegFor(sh_w.getIdx()));
            break;
        }
      }

      const bool is_right = (op != hir::Opcode::kVecShiftLeft);
      const bool is_arith = (op == hir::Opcode::kVecShiftArithRight);

      switch (lane) {
        case hir::VecLaneType::kInt8:
        case hir::VecLaneType::kUint8:
          cg.movi(tv_mask.V().b16, 7U);
          cg.and_(tv_sh.V().b16, tv_sh.V().b16, tv_mask.V().b16);
          if (is_right) {
            cg.neg(tv_sh.V().b16, tv_sh.V().b16);
          }
          if (is_arith) {
            cg.sshl(d.b16, s.b16, tv_sh.V().b16);
          } else {
            cg.ushl(d.b16, s.b16, tv_sh.V().b16);
          }
          break;
        case hir::VecLaneType::kInt16:
        case hir::VecLaneType::kUint16:
          cg.movi(tv_mask.V().h8, 15U);
          cg.and_(tv_sh.V().b16, tv_sh.V().b16, tv_mask.V().b16);
          if (is_right) {
            cg.neg(tv_sh.V().h8, tv_sh.V().h8);
          }
          if (is_arith) {
            cg.sshl(d.h8, s.h8, tv_sh.V().h8);
          } else {
            cg.ushl(d.h8, s.h8, tv_sh.V().h8);
          }
          break;
        case hir::VecLaneType::kInt32:
        case hir::VecLaneType::kUint32:
        case hir::VecLaneType::kFloat32:
          cg.movi(tv_mask.V().s4, 31U);
          cg.and_(tv_sh.V().b16, tv_sh.V().b16, tv_mask.V().b16);
          if (is_right) {
            cg.neg(tv_sh.V().s4, tv_sh.V().s4);
          }
          if (is_arith) {
            cg.sshl(d.s4, s.s4, tv_sh.V().s4);
          } else {
            cg.ushl(d.s4, s.s4, tv_sh.V().s4);
          }
          break;
        case hir::VecLaneType::kInt64:
        case hir::VecLaneType::kUint64:
        case hir::VecLaneType::kFloat64:
          EmitLoadVec128Const(tv_mask.V(), hir::Vec128::FromU64(63ULL, 63ULL));
          cg.and_(tv_sh.V().b16, tv_sh.V().b16, tv_mask.V().b16);
          if (is_right) {
            cg.neg(tv_sh.V().d2, tv_sh.V().d2);
          }
          if (is_arith) {
            cg.sshl(d.d2, s.d2, tv_sh.V().d2);
          } else {
            cg.ushl(d.d2, s.d2, tv_sh.V().d2);
          }
          break;
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecAdd:
    case hir::Opcode::kVecSub: {
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      const hir::ArithFlags arith = hir::UnpackVecArithFlags(instr->flags);
      const bool sat = hir::HasArithFlag(arith, hir::ArithFlags::kSaturate);
      const bool is_add = (op == hir::Opcode::kVecAdd);
      const bool track_sat = sat && HasFlagConsumer(dst, hir::Opcode::kDidSaturate);

      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s1 = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s1), 1U);
      const VReg s2 = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
      const VReg d = DestVec(dst, tv2.V());

      if (track_sat) {
        // Clear ARM64 FPSR.QC (bit 27) before saturating NEON op.
        EmitMrsFpsr(cg.x16);
        cg.and_(cg.x16, cg.x16, ~(1ULL << 27U));
        EmitMsrFpsr(cg.x16);
      }

      switch (lane) {
        case hir::VecLaneType::kInt8:
          if (sat) {
            if (is_add) {
              cg.sqadd(d.b16, s1.b16, s2.b16);
            } else {
              cg.sqsub(d.b16, s1.b16, s2.b16);
            }
          } else if (is_add) {
            cg.add(d.b16, s1.b16, s2.b16);
          } else {
            cg.sub(d.b16, s1.b16, s2.b16);
          }
          break;
        case hir::VecLaneType::kUint8:
          if (sat) {
            if (is_add) {
              cg.uqadd(d.b16, s1.b16, s2.b16);
            } else {
              cg.uqsub(d.b16, s1.b16, s2.b16);
            }
          } else if (is_add) {
            cg.add(d.b16, s1.b16, s2.b16);
          } else {
            cg.sub(d.b16, s1.b16, s2.b16);
          }
          break;
        case hir::VecLaneType::kInt16:
          if (sat) {
            if (is_add) {
              cg.sqadd(d.h8, s1.h8, s2.h8);
            } else {
              cg.sqsub(d.h8, s1.h8, s2.h8);
            }
          } else if (is_add) {
            cg.add(d.h8, s1.h8, s2.h8);
          } else {
            cg.sub(d.h8, s1.h8, s2.h8);
          }
          break;
        case hir::VecLaneType::kUint16:
          if (sat) {
            if (is_add) {
              cg.uqadd(d.h8, s1.h8, s2.h8);
            } else {
              cg.uqsub(d.h8, s1.h8, s2.h8);
            }
          } else if (is_add) {
            cg.add(d.h8, s1.h8, s2.h8);
          } else {
            cg.sub(d.h8, s1.h8, s2.h8);
          }
          break;
        case hir::VecLaneType::kInt32:
          if (sat) {
            if (is_add) {
              cg.sqadd(d.s4, s1.s4, s2.s4);
            } else {
              cg.sqsub(d.s4, s1.s4, s2.s4);
            }
          } else if (is_add) {
            cg.add(d.s4, s1.s4, s2.s4);
          } else {
            cg.sub(d.s4, s1.s4, s2.s4);
          }
          break;
        case hir::VecLaneType::kUint32:
          if (sat) {
            if (is_add) {
              cg.uqadd(d.s4, s1.s4, s2.s4);
            } else {
              cg.uqsub(d.s4, s1.s4, s2.s4);
            }
          } else if (is_add) {
            cg.add(d.s4, s1.s4, s2.s4);
          } else {
            cg.sub(d.s4, s1.s4, s2.s4);
          }
          break;
        case hir::VecLaneType::kInt64:
          if (sat) {
            if (is_add) {
              cg.sqadd(d.d2, s1.d2, s2.d2);
            } else {
              cg.sqsub(d.d2, s1.d2, s2.d2);
            }
          } else if (is_add) {
            cg.add(d.d2, s1.d2, s2.d2);
          } else {
            cg.sub(d.d2, s1.d2, s2.d2);
          }
          break;
        case hir::VecLaneType::kUint64:
          if (sat) {
            if (is_add) {
              cg.uqadd(d.d2, s1.d2, s2.d2);
            } else {
              cg.uqsub(d.d2, s1.d2, s2.d2);
            }
          } else if (is_add) {
            cg.add(d.d2, s1.d2, s2.d2);
          } else {
            cg.sub(d.d2, s1.d2, s2.d2);
          }
          break;
        case hir::VecLaneType::kFloat32:
          if (is_add) {
            cg.fadd(d.s4, s1.s4, s2.s4);
          } else {
            cg.fsub(d.s4, s1.s4, s2.s4);
          }
          break;
        case hir::VecLaneType::kFloat64:
          if (is_add) {
            cg.fadd(d.d2, s1.d2, s2.d2);
          } else {
            cg.fsub(d.d2, s1.d2, s2.d2);
          }
          break;
      }

      if (track_sat) {
        EmitMrsFpsr(cg.x16);
        cg.ubfx(cg.w16, cg.w16, 27U, 1U);
        StoreFlagSlot(dst, cg.w16);
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecMul: {
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s1 = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s1), 1U);
      const VReg s2 = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
      const VReg d = DestVec(dst, tv2.V());

      switch (lane) {
        case hir::VecLaneType::kInt8:
        case hir::VecLaneType::kUint8:
          cg.mul(d.b16, s1.b16, s2.b16);
          break;
        case hir::VecLaneType::kInt16:
        case hir::VecLaneType::kUint16:
          cg.mul(d.h8, s1.h8, s2.h8);
          break;
        case hir::VecLaneType::kInt32:
        case hir::VecLaneType::kUint32:
          cg.mul(d.s4, s1.s4, s2.s4);
          break;
        case hir::VecLaneType::kInt64:
        case hir::VecLaneType::kUint64: {
          cg.umov(cg.x16, s1.d[0]);
          cg.umov(cg.x17, s2.d[0]);
          cg.mul(cg.x16, cg.x16, cg.x17);
          cg.ins(d.d[0], cg.x16);
          cg.umov(cg.x16, s1.d[1]);
          cg.umov(cg.x17, s2.d[1]);
          cg.mul(cg.x16, cg.x16, cg.x17);
          cg.ins(d.d[1], cg.x16);
          break;
        }
        case hir::VecLaneType::kFloat32:
          cg.fmul(d.s4, s1.s4, s2.s4);
          break;
        case hir::VecLaneType::kFloat64:
          cg.fmul(d.d2, s1.d2, s2.d2);
          break;
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecMulAdd: {
      // vmaddfp / FMLA: dst = a * b + c
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg a = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(a), 1U);
      const VReg b = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(a) | RegBit(b), 2U);
      const VReg c = LoadVec(instr->src3.value, tv2.V());
      ScopedTempVec tv_acc(*this, RegBit(a) | RegBit(b) | RegBit(c), 3U);

      const VReg d_pref = DestVec(dst, tv_acc.V());
      // Avoid clobbering a or b if d_pref aliases either source.
      const VReg acc =
          (d_pref.getIdx() == a.getIdx() || d_pref.getIdx() == b.getIdx()) ? tv_acc.V() : d_pref;
      if (acc.getIdx() != c.getIdx()) {
        cg.mov(acc.b16, c.b16);
      }

      switch (lane) {
        case hir::VecLaneType::kInt8:
        case hir::VecLaneType::kUint8:
          cg.mla(acc.b16, a.b16, b.b16);
          break;
        case hir::VecLaneType::kInt16:
        case hir::VecLaneType::kUint16:
          cg.mla(acc.h8, a.h8, b.h8);
          break;
        case hir::VecLaneType::kInt32:
        case hir::VecLaneType::kUint32:
          cg.mla(acc.s4, a.s4, b.s4);
          break;
        case hir::VecLaneType::kFloat32:
          cg.fmla(acc.s4, a.s4, b.s4);
          break;
        case hir::VecLaneType::kFloat64:
          cg.fmla(acc.d2, a.d2, b.d2);
          break;
        default:
          return false;
      }
      CommitVec(dst, acc);
      return true;
    }

    case hir::Opcode::kVecNeg:
    case hir::Opcode::kVecAbs: {
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      const bool is_neg = (op == hir::Opcode::kVecNeg);
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s), 1U);
      const VReg d = DestVec(dst, tv1.V());

      switch (lane) {
        case hir::VecLaneType::kInt8:
        case hir::VecLaneType::kUint8:
          if (is_neg) {
            cg.neg(d.b16, s.b16);
          } else {
            cg.abs(d.b16, s.b16);
          }
          break;
        case hir::VecLaneType::kInt16:
        case hir::VecLaneType::kUint16:
          if (is_neg) {
            cg.neg(d.h8, s.h8);
          } else {
            cg.abs(d.h8, s.h8);
          }
          break;
        case hir::VecLaneType::kInt32:
        case hir::VecLaneType::kUint32:
          if (is_neg) {
            cg.neg(d.s4, s.s4);
          } else {
            cg.abs(d.s4, s.s4);
          }
          break;
        case hir::VecLaneType::kInt64:
        case hir::VecLaneType::kUint64:
          if (is_neg) {
            cg.neg(d.d2, s.d2);
          } else {
            cg.abs(d.d2, s.d2);
          }
          break;
        case hir::VecLaneType::kFloat32:
          if (is_neg) {
            cg.fneg(d.s4, s.s4);
          } else {
            cg.fabs(d.s4, s.s4);
          }
          break;
        case hir::VecLaneType::kFloat64:
          if (is_neg) {
            cg.fneg(d.d2, s.d2);
          } else {
            cg.fabs(d.d2, s.d2);
          }
          break;
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecMin:
    case hir::Opcode::kVecMax: {
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      const bool is_min = (op == hir::Opcode::kVecMin);
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s1 = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s1), 1U);
      const VReg s2 = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
      const VReg d = DestVec(dst, tv2.V());

      switch (lane) {
        case hir::VecLaneType::kInt8:
          if (is_min) {
            cg.smin(d.b16, s1.b16, s2.b16);
          } else {
            cg.smax(d.b16, s1.b16, s2.b16);
          }
          break;
        case hir::VecLaneType::kUint8:
          if (is_min) {
            cg.umin(d.b16, s1.b16, s2.b16);
          } else {
            cg.umax(d.b16, s1.b16, s2.b16);
          }
          break;
        case hir::VecLaneType::kInt16:
          if (is_min) {
            cg.smin(d.h8, s1.h8, s2.h8);
          } else {
            cg.smax(d.h8, s1.h8, s2.h8);
          }
          break;
        case hir::VecLaneType::kUint16:
          if (is_min) {
            cg.umin(d.h8, s1.h8, s2.h8);
          } else {
            cg.umax(d.h8, s1.h8, s2.h8);
          }
          break;
        case hir::VecLaneType::kInt32:
          if (is_min) {
            cg.smin(d.s4, s1.s4, s2.s4);
          } else {
            cg.smax(d.s4, s1.s4, s2.s4);
          }
          break;
        case hir::VecLaneType::kUint32:
          if (is_min) {
            cg.umin(d.s4, s1.s4, s2.s4);
          } else {
            cg.umax(d.s4, s1.s4, s2.s4);
          }
          break;
        case hir::VecLaneType::kInt64:
        case hir::VecLaneType::kUint64: {
          // NEON lacks smin.2d/umin.2d: synthesize via cmgt/cmhi + bsl.
          ScopedTempVec tv_m(*this, RegBit(s1) | RegBit(s2) | RegBit(d), 3U);
          if (lane == hir::VecLaneType::kInt64) {
            cg.cmgt(tv_m.V().d2, s1.d2, s2.d2);
          } else {
            cg.cmhi(tv_m.V().d2, s1.d2, s2.d2);
          }
          if (is_min) {
            cg.bsl(tv_m.V().b16, s2.b16, s1.b16);
          } else {
            cg.bsl(tv_m.V().b16, s1.b16, s2.b16);
          }
          if (d.getIdx() != tv_m.Idx()) {
            cg.mov(d.b16, tv_m.V().b16);
          }
          break;
        }
        case hir::VecLaneType::kFloat32:
          if (is_min) {
            cg.fminnm(d.s4, s1.s4, s2.s4);
          } else {
            cg.fmaxnm(d.s4, s1.s4, s2.s4);
          }
          break;
        case hir::VecLaneType::kFloat64:
          if (is_min) {
            cg.fminnm(d.d2, s1.d2, s2.d2);
          } else {
            cg.fmaxnm(d.d2, s1.d2, s2.d2);
          }
          break;
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecAnd:
    case hir::Opcode::kVecAndNot:
    case hir::Opcode::kVecOr:
    case hir::Opcode::kVecXor: {
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s1 = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s1), 1U);
      const VReg s2 = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
      const VReg d = DestVec(dst, tv2.V());

      if (op == hir::Opcode::kVecAnd) {
        cg.and_(d.b16, s1.b16, s2.b16);
      } else if (op == hir::Opcode::kVecAndNot) {
        cg.bic(d.b16, s1.b16, s2.b16);  // s1 & ~s2
      } else if (op == hir::Opcode::kVecOr) {
        cg.orr(d.b16, s1.b16, s2.b16);
      } else {
        cg.eor(d.b16, s1.b16, s2.b16);
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecNot: {
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s), 1U);
      const VReg d = DestVec(dst, tv1.V());
      cg.not_(d.b16, s.b16);
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecSelect: {
      // Bitwise select: (mask & true_val) | (~mask & false_val) -> NEON BSL!
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg mask = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(mask), 1U);
      const VReg tval = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(mask) | RegBit(tval), 2U);
      const VReg fval = LoadVec(instr->src3.value, tv2.V());
      ScopedTempVec tv_d(*this, RegBit(mask) | RegBit(tval) | RegBit(fval), 3U);

      const VReg d_pref = DestVec(dst, tv_d.V());
      const VReg out = (d_pref.getIdx() == tval.getIdx() || d_pref.getIdx() == fval.getIdx())
                           ? tv_d.V()
                           : d_pref;
      if (out.getIdx() != mask.getIdx()) {
        cg.mov(out.b16, mask.b16);
      }
      cg.bsl(out.b16, tval.b16, fval.b16);
      CommitVec(dst, out);
      return true;
    }

    case hir::Opcode::kVecCompareEq:
    case hir::Opcode::kVecCompareGt:
    case hir::Opcode::kVecCompareGe: {
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s1 = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s1), 1U);
      const VReg s2 = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
      const VReg d = DestVec(dst, tv2.V());

      if (op == hir::Opcode::kVecCompareEq) {
        switch (lane) {
          case hir::VecLaneType::kInt8:
          case hir::VecLaneType::kUint8:
            cg.cmeq(d.b16, s1.b16, s2.b16);
            break;
          case hir::VecLaneType::kInt16:
          case hir::VecLaneType::kUint16:
            cg.cmeq(d.h8, s1.h8, s2.h8);
            break;
          case hir::VecLaneType::kInt32:
          case hir::VecLaneType::kUint32:
            cg.cmeq(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kInt64:
          case hir::VecLaneType::kUint64:
            cg.cmeq(d.d2, s1.d2, s2.d2);
            break;
          case hir::VecLaneType::kFloat32:
            cg.fcmeq(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kFloat64:
            cg.fcmeq(d.d2, s1.d2, s2.d2);
            break;
        }
      } else if (op == hir::Opcode::kVecCompareGt) {
        switch (lane) {
          case hir::VecLaneType::kInt8:
            cg.cmgt(d.b16, s1.b16, s2.b16);
            break;
          case hir::VecLaneType::kUint8:
            cg.cmhi(d.b16, s1.b16, s2.b16);
            break;
          case hir::VecLaneType::kInt16:
            cg.cmgt(d.h8, s1.h8, s2.h8);
            break;
          case hir::VecLaneType::kUint16:
            cg.cmhi(d.h8, s1.h8, s2.h8);
            break;
          case hir::VecLaneType::kInt32:
            cg.cmgt(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kUint32:
            cg.cmhi(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kInt64:
            cg.cmgt(d.d2, s1.d2, s2.d2);
            break;
          case hir::VecLaneType::kUint64:
            cg.cmhi(d.d2, s1.d2, s2.d2);
            break;
          case hir::VecLaneType::kFloat32:
            cg.fcmgt(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kFloat64:
            cg.fcmgt(d.d2, s1.d2, s2.d2);
            break;
        }
      } else {  // kVecCompareGe
        switch (lane) {
          case hir::VecLaneType::kInt8:
            cg.cmge(d.b16, s1.b16, s2.b16);
            break;
          case hir::VecLaneType::kUint8:
            cg.cmhs(d.b16, s1.b16, s2.b16);
            break;
          case hir::VecLaneType::kInt16:
            cg.cmge(d.h8, s1.h8, s2.h8);
            break;
          case hir::VecLaneType::kUint16:
            cg.cmhs(d.h8, s1.h8, s2.h8);
            break;
          case hir::VecLaneType::kInt32:
            cg.cmge(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kUint32:
            cg.cmhs(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kInt64:
            cg.cmge(d.d2, s1.d2, s2.d2);
            break;
          case hir::VecLaneType::kUint64:
            cg.cmhs(d.d2, s1.d2, s2.d2);
            break;
          case hir::VecLaneType::kFloat32:
            cg.fcmge(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kFloat64:
            cg.fcmge(d.d2, s1.d2, s2.d2);
            break;
        }
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecCompareCr6: {
      // Computes PPC CR6 summary: bit 3 (0x8) = all lanes true (all bytes 0xFF),
      // bit 1 (0x2) = all lanes false (all bytes 0x00).
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg m = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(m), 1U);
      const WReg d = DestGpr32(dst, cg.w17);

      cg.uminv(BReg(tv1.Idx()), m.b16);
      cg.umov(cg.w16, tv1.V().b[0]);
      cg.cmp(cg.w16, 0xFFU);
      cg.cset(d, EQ);
      cg.lsl(d, d, 3U);

      cg.umaxv(BReg(tv1.Idx()), m.b16);
      cg.umov(cg.w16, tv1.V().b[0]);
      cg.cmp(cg.w16, 0U);
      cg.cset(cg.w16, EQ);
      cg.orr(d, d, cg.w16, LSL, 1U);
      CommitGpr32(dst, d);
      return true;
    }

    case hir::Opcode::kVecDotProduct3:
    case hir::Opcode::kVecDotProduct4: {
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg a = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(a), 1U);
      const VReg b = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(a) | RegBit(b), 2U);
      const VReg d = DestVec(dst, tv2.V());

      cg.fmul(d.s4, a.s4, b.s4);
      if (op == hir::Opcode::kVecDotProduct3) {
        cg.ins(d.s[3], cg.wzr);  // Zero 4th lane for 3D dot product
      }
      cg.faddp(d.s4, d.s4, d.s4);
      cg.faddp(d.s4, d.s4, d.s4);
      cg.dup(d.s4, d.s[0]);
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecFloor:
    case hir::Opcode::kVecCeil:
    case hir::Opcode::kVecTrunc:
    case hir::Opcode::kVecRound:
    case hir::Opcode::kVecRecip:
    case hir::Opcode::kVecRsqrt: {
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s), 1U);
      const VReg d = DestVec(dst, tv1.V());

      switch (op) {
        case hir::Opcode::kVecFloor:
          cg.frintm(d.s4, s.s4);
          break;
        case hir::Opcode::kVecCeil:
          cg.frintp(d.s4, s.s4);
          break;
        case hir::Opcode::kVecTrunc:
          cg.frintz(d.s4, s.s4);
          break;
        case hir::Opcode::kVecRound:
          cg.frintn(d.s4, s.s4);
          break;
        case hir::Opcode::kVecRecip: {
          if (features_.feat_rpres && features_.feat_afp) {
            // Apple Silicon M4..M6 FEAT_RPRES (with FPCR.AH=1 set by EmitSyncVmxFpcr) upgrades
            // NEON FRECPE to 12-bit mantissa precision, matching Xenon VMX128 vrefp in 1 insn!
            cg.frecpe(d.s4, s.s4);
          } else {
            ScopedTempVec tv_one(*this, RegBit(s) | RegBit(d), 2U);
            EmitLoadVec128Const(tv_one.V(), hir::Vec128::SplatF32(1.0F));
            cg.fdiv(d.s4, tv_one.V().s4, s.s4);
          }
          break;
        }
        case hir::Opcode::kVecRsqrt: {
          if (features_.feat_rpres && features_.feat_afp) {
            // Apple Silicon M4..M6 FEAT_RPRES (with FPCR.AH=1) upgrades NEON FRSQRTE to 12-bit
            // mantissa precision, matching Xenon VMX128 vrsqrtefp in 1 instruction!
            cg.frsqrte(d.s4, s.s4);
          } else {
            ScopedTempVec tv_one(*this, RegBit(s) | RegBit(d), 2U);
            EmitLoadVec128Const(tv_one.V(), hir::Vec128::SplatF32(1.0F));
            cg.fsqrt(d.s4, s.s4);
            cg.fdiv(d.s4, tv_one.V().s4, d.s4);
          }
          break;
        }
        default:
          break;
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecLog2:
    case hir::Opcode::kVecExp2: {
      if (ModuleHasVmxFp()) {
        EnsureFpcrMode(FpcrMode::kScalar);
      }
      const LiveSaveState live = ComputeLiveAcross(instr);
      {
        ScopedTempVec tv_src(*this, 0U, 0U);
        const VReg s = LoadVec(instr->src1.value, tv_src.V());
        EmitStoreStack128(QRegFor(s.getIdx()), helper_vec_arg_offset_);
      }
      EmitSaveLiveRegs(live);

      cg.mov(cg.x0, cg.x19);
      EmitAddImmSafe(cg.x1, cg.sp, static_cast<std::int64_t>(helper_vec_arg_offset_));
      EmitAddImmSafe(cg.x2, cg.sp, static_cast<std::int64_t>(helper_vec_arg_offset_) + 16);
      cg.mov(cg.w3, features_.feat_afp ? 1U : 0U);
      const auto fn = (op == hir::Opcode::kVecLog2)
                          ? reinterpret_cast<std::uintptr_t>(&XelloA64VecLog2Helper)
                          : reinterpret_cast<std::uintptr_t>(&XelloA64VecExp2Helper);
      EmitLoadImm64(cg.x16, fn);
      cg.blr(cg.x16);

      EmitRestoreLiveRegs(live);
      ScopedTempVec tv_d(*this, 0U, 2U);
      const VReg d = DestVec(dst, tv_d.V());
      EmitLoadStack128(QRegFor(d.getIdx()), helper_vec_arg_offset_ + 16);
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecConvertI2F:
    case hir::Opcode::kVecConvertF2I: {
      const hir::ArithFlags arith = hir::UnpackVecArithFlags(instr->flags);
      const std::uint8_t shift = hir::UnpackVecConvertShift(instr->flags);
      const bool is_u = hir::HasArithFlag(arith, hir::ArithFlags::kUnsigned);
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s), 1U);
      const VReg d = DestVec(dst, tv1.V());

      if (op == hir::Opcode::kVecConvertI2F) {
        if (shift > 0U && shift <= 32U) {
          if (is_u) {
            cg.ucvtf(d.s4, s.s4, shift);
          } else {
            cg.scvtf(d.s4, s.s4, shift);
          }
        } else {
          if (is_u) {
            cg.ucvtf(d.s4, s.s4);
          } else {
            cg.scvtf(d.s4, s.s4);
          }
        }
      } else {
        if (shift > 0U && shift <= 32U) {
          if (is_u) {
            cg.fcvtzu(d.s4, s.s4, shift);
          } else {
            cg.fcvtzs(d.s4, s.s4, shift);
          }
        } else {
          if (is_u) {
            cg.fcvtzu(d.s4, s.s4);
          } else {
            cg.fcvtzs(d.s4, s.s4);
          }
        }
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecPack: {
      const auto pack_type = static_cast<hir::PackType>(instr->flags & 0xFFU);
      const bool track_sat = HasFlagConsumer(dst, hir::Opcode::kDidSaturate);

      // Native NEON single-pass paths for integer narrow packs.
      // FLOAT16_4 routes through XelloA64VecPackD3dHelper so +/-65504.0f Xenon saturation,
      // NaN handling, ScopedVmxFpcr, and raw rhs word 2..3 preservation are exact!
      if (pack_type == hir::PackType::kInt8Saturate || pack_type == hir::PackType::kUint8Saturate ||
          pack_type == hir::PackType::kInt16Saturate ||
          pack_type == hir::PackType::kUint16Saturate || pack_type == hir::PackType::kUint8Wrap ||
          pack_type == hir::PackType::kUint16Wrap) {
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s1 = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s1), 1U);
        const VReg s2 = LoadVec(instr->src2.value, tv1.V());
        ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
        const VReg d_pref = DestVec(dst, tv2.V());
        const VReg d = (d_pref.getIdx() == s2.getIdx()) ? tv2.V() : d_pref;

        if (track_sat) {
          EmitMrsFpsr(cg.x16);
          cg.and_(cg.x16, cg.x16, ~(1ULL << 27U));
          EmitMsrFpsr(cg.x16);
        }

        switch (pack_type) {
          case hir::PackType::kInt8Saturate:
            cg.sqxtn(d.b8, s1.h8);
            cg.sqxtn2(d.b16, s2.h8);
            break;
          case hir::PackType::kUint8Saturate:
            cg.sqxtun(d.b8, s1.h8);
            cg.sqxtun2(d.b16, s2.h8);
            break;
          case hir::PackType::kInt16Saturate:
            cg.sqxtn(d.h4, s1.s4);
            cg.sqxtn2(d.h8, s2.s4);
            break;
          case hir::PackType::kUint16Saturate:
            cg.sqxtun(d.h4, s1.s4);
            cg.sqxtun2(d.h8, s2.s4);
            break;
          case hir::PackType::kUint8Wrap:
            cg.xtn(d.b8, s1.h8);
            cg.xtn2(d.b16, s2.h8);
            break;
          case hir::PackType::kUint16Wrap:
            cg.xtn(d.h4, s1.s4);
            cg.xtn2(d.h8, s2.s4);
            break;
          default:
            break;
        }

        if (track_sat) {
          EmitMrsFpsr(cg.x16);
          cg.ubfx(cg.w16, cg.w16, 27U, 1U);
          StoreFlagSlot(dst, cg.w16);
        }
        CommitVec(dst, d);
        return true;
      }

      // Exotic D3D vertex packing formats (D3DCOLOR, FLOAT16_2/4, UINT/SINT_2101010, SHORT/USHORT).
      if (ModuleHasVmxFp()) {
        EnsureFpcrMode(FpcrMode::kScalar);
      }
      const LiveSaveState live = ComputeLiveAcross(instr);
      {
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s1 = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s1), 1U);
        const VReg s2 = LoadVec(instr->src2.value, tv1.V());
        EmitStoreStack128(QRegFor(s1.getIdx()), helper_vec_arg_offset_);
        EmitStoreStack128(QRegFor(s2.getIdx()), helper_vec_arg_offset_ + 16);
      }
      EmitSaveLiveRegs(live);

      cg.mov(cg.x0, cg.x19);
      EmitAddImmSafe(cg.x1, cg.sp, static_cast<std::int64_t>(helper_vec_arg_offset_));
      EmitAddImmSafe(cg.x2, cg.sp, static_cast<std::int64_t>(helper_vec_arg_offset_) + 16);
      EmitAddImmSafe(cg.x3, cg.sp, static_cast<std::int64_t>(helper_vec_arg_offset_) + 32);
      cg.mov(cg.w4, static_cast<std::uint32_t>(pack_type));
      cg.mov(cg.w5, features_.feat_afp ? 1U : 0U);
      EmitLoadImm64(cg.x16, reinterpret_cast<std::uintptr_t>(&XelloA64VecPackD3d));
      cg.blr(cg.x16);

      EmitRestoreLiveRegs(live);
      if (track_sat) {
        // Xenon VMX128 D3D packs (vpkd3d128) do not modify VSCR.SAT.
        cg.movz(cg.w16, 0U);
        StoreFlagSlot(dst, cg.w16);
      }
      ScopedTempVec tv_d(*this, 0U, 2U);
      const VReg d = DestVec(dst, tv_d.V());
      EmitLoadStack128(QRegFor(d.getIdx()), helper_vec_arg_offset_ + 32);
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecUnpack: {
      const auto pack_type = static_cast<hir::PackType>(instr->flags & 0xFFU);

      // Native NEON single-instruction unpacks (sxtl/sxtl2 & FEAT_FP16 fcvtl)!
      if (pack_type == hir::PackType::kSbyteHi || pack_type == hir::PackType::kSbyteLo ||
          pack_type == hir::PackType::kShortHi || pack_type == hir::PackType::kShortLo ||
          pack_type == hir::PackType::kFloat16_4) {
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s), 1U);
        const VReg d = DestVec(dst, tv1.V());

        switch (pack_type) {
          case hir::PackType::kSbyteHi:
            cg.sxtl(d.h8, s.b8);
            break;
          case hir::PackType::kSbyteLo:
            cg.sxtl2(d.h8, s.b16);
            break;
          case hir::PackType::kShortHi:
            cg.sxtl(d.s4, s.h4);
            break;
          case hir::PackType::kShortLo:
            cg.sxtl2(d.s4, s.h8);
            break;
          case hir::PackType::kFloat16_4:
            // Xenon FLOAT16_4 lives in PPC words 2..3 with big-endian halfwords (hi16, lo16).
            cg.rev32(d.h8, s.h8);
            cg.fcvtl2(d.s4, d.h8);
            break;
          default:
            break;
        }
        CommitVec(dst, d);
        return true;
      }

      // Exotic D3D vertex unpacking formats.
      if (ModuleHasVmxFp()) {
        EnsureFpcrMode(FpcrMode::kScalar);
      }
      const LiveSaveState live = ComputeLiveAcross(instr);
      {
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s = LoadVec(instr->src1.value, tv0.V());
        EmitStoreStack128(QRegFor(s.getIdx()), helper_vec_arg_offset_);
      }
      EmitSaveLiveRegs(live);

      cg.mov(cg.x0, cg.x19);
      EmitAddImmSafe(cg.x1, cg.sp, static_cast<std::int64_t>(helper_vec_arg_offset_));
      EmitAddImmSafe(cg.x2, cg.sp, static_cast<std::int64_t>(helper_vec_arg_offset_) + 16);
      cg.mov(cg.w3, static_cast<std::uint32_t>(pack_type));
      cg.mov(cg.w4, features_.feat_afp ? 1U : 0U);
      EmitLoadImm64(cg.x16, reinterpret_cast<std::uintptr_t>(&XelloA64VecUnpackD3d));
      cg.blr(cg.x16);

      EmitRestoreLiveRegs(live);
      ScopedTempVec tv_d(*this, 0U, 2U);
      const VReg d = DestVec(dst, tv_d.V());
      EmitLoadStack128(QRegFor(d.getIdx()), helper_vec_arg_offset_ + 16);
      CommitVec(dst, d);
      return true;
    }

    default:
      return false;
  }
}

}  // namespace xello::cpu::a64
