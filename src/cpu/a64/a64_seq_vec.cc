// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/detail/a64_lowerer_vec.h"
#include "xello/cpu/ppc/ppc_fpscr.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>

namespace xello::cpu::a64 {

namespace {

// Xenon VMX128 IEEE-754 mantissa biases used by vpkd3d128 / vupkd3d128.
constexpr std::uint32_t k_xenon_d3d_bias_bits = 0x40400000U;   // 3.0f
constexpr std::uint32_t k_xenon_d3d_bias1_bits = 0x3F800000U;  // 1.0f
constexpr std::uint32_t k_float32_zero_bits = 0x00000000U;     // 0.0f
constexpr std::uint32_t k_float32_one_bits = 0x3F800000U;      // 1.0f

[[nodiscard]] std::uint16_t Float32ToFloat16Bits(float v) noexcept {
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

}  // namespace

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

extern "C" void XelloA64VecPackD3d(const ppc::PPCContext* ctx, const hir::Vec128* lhs,
                                   const hir::Vec128* rhs, hir::Vec128* dst,
                                   std::uint32_t pack_type_raw, std::uint32_t use_afp) noexcept {
  const ppc::ScopedVmxFpcr guard(ctx->vscr, use_afp == 0U);
  const auto pack_type = static_cast<hir::PackType>(pack_type_raw);
  const auto in_f = lhs->AsF32();
  const auto in_i = lhs->AsI32();
  const auto rhs_u = rhs->AsU32();
  std::array<std::uint32_t, 4> out = rhs_u;

  switch (pack_type) {
    case hir::PackType::kD3dColor: {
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
  const std::uint32_t w2 = in_u[2];
  const std::uint32_t w3 = in_u[3];

  switch (pack_type) {
    case hir::PackType::kD3dColor: {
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
      const std::uint32_t x = EncodeBiasedSigned(w3 & 0x3FFU, 10U);
      const std::uint32_t y = EncodeBiasedSigned((w3 >> 10U) & 0x3FFU, 10U);
      const std::uint32_t z = EncodeBiasedSigned((w3 >> 20U) & 0x3FFU, 10U);
      const std::uint32_t w = EncodeBiasedUnsigned1f((w3 >> 30U) & 0x3U, 2U);
      *dst = hir::Vec128::FromU32(x, y, z, w);
      break;
    }
    case hir::PackType::kShort2: {
      const std::uint32_t s0 = EncodeBiasedSigned((w3 >> 16U) & 0xFFFFU, 16U);
      const std::uint32_t s1 = EncodeBiasedSigned(w3 & 0xFFFFU, 16U);
      *dst = hir::Vec128::FromU32(s0, s1, k_float32_zero_bits, k_float32_one_bits);
      break;
    }
    case hir::PackType::kShort4: {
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

template bool A64HirInstructionLowerer<Tier1RelocPolicy>::EmitVecInstr(const hir::HIRInstr*);

}  // namespace xello::cpu::a64
