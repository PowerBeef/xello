// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/common/edram_math.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <span>

namespace xello::gpu {
namespace {

// FNV-1a 32-bit hash mixer for lightweight surface-descriptor fingerprinting.
constexpr std::uint32_t fnv_offset_basis = 2166136261U;
constexpr std::uint32_t fnv_prime = 16777619U;

constexpr std::uint32_t MixHash(std::uint32_t h, std::uint32_t v) noexcept {
  h ^= v;
  return h * fnv_prime;
}

// Exact Xenos hardware MSAA sample positions in normalized [0.0, 1.0) pixel space
// (matching Apple Metal MTLSamplePosition 1/16th subpixel grid coordinates).
constexpr std::array<SamplePosition2D, 1> msaa_1x_positions = {{
    {.x = 0.5F, .y = 0.5F},
}};

// Xenos 2x MSAA uses the top-right / bottom-left diagonal ((+4, -4) and (-4, +4) in 1/16ths
// relative to pixel center), which is the opposite diagonal from standard D3D11/12 2x MSAA.
constexpr std::array<SamplePosition2D, 2> msaa_2x_positions = {{
    {.x = 0.75F, .y = 0.25F},
    {.x = 0.25F, .y = 0.75F},
}};

// Xenos 4x MSAA 2x2 sample grid matching eDRAM sample ordering (left column 0,1; right column 2,3).
constexpr std::array<SamplePosition2D, 4> msaa_4x_positions = {{
    {.x = 0.25F, .y = 0.25F},
    {.x = 0.25F, .y = 0.75F},
    {.x = 0.75F, .y = 0.25F},
    {.x = 0.75F, .y = 0.75F},
}};

// Helper to iterate all tile indices covered by an active surface descriptor.
template <typename Callback>
void ForEachSurfaceTile(const EdramSurfaceDesc& surface, Callback&& callback) noexcept {
  const std::uint32_t pitch_tiles = surface.PitchTiles();
  const std::uint32_t height_tiles = surface.HeightTiles();
  const std::uint32_t total_tiles = pitch_tiles * height_tiles;
  if (total_tiles == 0U) {
    return;
  }
  const std::uint32_t clamped_tiles = std::min(total_tiles, edram_tile_count);
  for (std::uint32_t i = 0U; i < clamped_tiles; ++i) {
    const std::uint32_t tile_idx = (surface.edram_base + i) & (edram_tile_count - 1U);
    callback(tile_idx);
  }
}

}  // namespace

float Float7e3To32(std::uint16_t bits10) noexcept {
  const std::uint32_t f10 = static_cast<std::uint32_t>(bits10) & float_7e3_max_bits;
  const std::uint32_t exp = f10 >> 7U;
  const std::uint32_t mant = f10 & 0x7FU;
  if (exp == 0U) {
    // Subnormal: mant * 2^-9 (bias = 3 -> min normal exponent is 2^-2, 7 mantissa bits -> 2^-9).
    return static_cast<float>(mant) * (1.0F / 512.0F);
  }
  // Normal: IEEE-754 exponent = (exp - 3) + 127 = exp + 124; 7-bit mantissa shifted left by 16.
  const std::uint32_t f32_bits = ((exp + 124U) << 23U) | (mant << 16U);
  return std::bit_cast<float>(f32_bits);
}

std::uint16_t Float32To7e3(float value, bool round_to_nearest_even) noexcept {
  if (std::isnan(value) || value <= 0.0F) {
    return 0U;
  }
  if (value >= float_7e3_max) {
    return float_7e3_max_bits;
  }

  const auto bits = std::bit_cast<std::uint32_t>(value);
  const std::uint32_t ieee_exp = (bits >> 23U) & 0xFFU;
  const std::uint32_t ieee_mant = bits & 0x007FFFFFU;

  // Normal range in 7e3 starts at 0.25f (IEEE exponent 125 = 0x3E800000).
  if (ieee_exp >= 125U) {
    const std::uint32_t exp = ieee_exp - 124U;
    const std::uint32_t mant = ieee_mant >> 16U;
    std::uint32_t result = (exp << 7U) | mant;
    if (round_to_nearest_even) {
      const std::uint32_t rem = ieee_mant & 0xFFFFU;
      if (rem > 0x8000U || (rem == 0x8000U && (result & 1U) != 0U)) {
        ++result;
      }
    }
    return static_cast<std::uint16_t>(std::min<std::uint32_t>(result, float_7e3_max_bits));
  }

  // Subnormal range in 7e3: (0.0, 0.25), step size 2^-9 (IEEE exp 118).
  // Half of smallest subnormal is 2^-10 (IEEE exp 117). Anything below 2^-10 rounds to 0.
  if (ieee_exp < 117U) {
    return 0U;
  }

  const std::uint32_t shift = (125U - ieee_exp) + 16U;  // Range [17..24]
  const std::uint32_t full_mant = (1U << 23U) | ieee_mant;
  std::uint32_t mant = full_mant >> shift;
  if (round_to_nearest_even) {
    const std::uint32_t half = 1U << (shift - 1U);
    const std::uint32_t rem = full_mant & ((1U << shift) - 1U);
    if (rem > half || (rem == half && (mant & 1U) != 0U)) {
      ++mant;  // Carry from 127 -> 128 cleanly encodes exp=1, mant=0 (0.25f).
    }
  }
  return static_cast<std::uint16_t>(mant);
}

std::uint32_t Pack7e3Rgb10A2(const Float4& rgba, bool round_to_nearest_even) noexcept {
  const std::uint32_t r = Float32To7e3(rgba.x, round_to_nearest_even);
  const std::uint32_t g = Float32To7e3(rgba.y, round_to_nearest_even);
  const std::uint32_t b = Float32To7e3(rgba.z, round_to_nearest_even);

  const float clamped_a = std::isnan(rgba.w) ? 0.0F : std::clamp(rgba.w, 0.0F, 1.0F);
  const auto a = static_cast<std::uint32_t>(std::lround(clamped_a * 3.0F));
  return r | (g << 10U) | (b << 20U) | ((a & 0x3U) << 30U);
}

Float4 Unpack7e3Rgb10A2(std::uint32_t raw) noexcept {
  const auto r_bits = static_cast<std::uint16_t>(raw & 0x3FFU);
  const auto g_bits = static_cast<std::uint16_t>((raw >> 10U) & 0x3FFU);
  const auto b_bits = static_cast<std::uint16_t>((raw >> 20U) & 0x3FFU);
  const std::uint32_t a_bits = (raw >> 30U) & 0x3U;
  return Float4{
      .x = Float7e3To32(r_bits),
      .y = Float7e3To32(g_bits),
      .z = Float7e3To32(b_bits),
      .w = static_cast<float>(a_bits) * (1.0F / 3.0F),
  };
}

float Float20e4To32(std::uint32_t bits24) noexcept {
  const std::uint32_t f24 = bits24 & float_20e4_max_bits;
  const std::uint32_t exp = f24 >> 20U;
  const std::uint32_t mant = f24 & 0x000FFFFFU;
  if (exp != 0U) {
    // Normal: IEEE bias (127) - 20e4 bias (15) = 112 -> 112 << 23 = 0x38000000.
    // Exact bit identity: 0x38000000 + (f24 << 3).
    const std::uint32_t f32_bits = 0x38000000U + (f24 << 3U);
    return std::bit_cast<float>(f32_bits);
  }
  if (mant == 0U) {
    return 0.0F;
  }
  // Subnormal: mant * 2^-34 (exact normal IEEE-754 float with exponent in [93..112]).
  const auto lz = static_cast<std::uint32_t>(std::countl_zero(mant));
  const std::uint32_t shift = lz - 11U;  // Bit 19 set -> lz=12 -> shift=1 (2^-15, IEEE exp 112).
  const std::uint32_t ieee_exp = 113U - shift;
  const std::uint32_t ieee_mant = ((mant << shift) & 0x000FFFFFU) << 3U;
  return std::bit_cast<float>((ieee_exp << 23U) | ieee_mant);
}

std::uint32_t Float32To20e4(float value, bool round_to_nearest_even) noexcept {
  if (std::isnan(value) || value <= 0.0F) {
    return 0U;
  }

  const auto bits = std::bit_cast<std::uint32_t>(value);
  // Maximum representable 20e4 float is 0x3FFFFFF8 (2.0 - 2^-20).
  constexpr std::uint32_t max_f32_bits = 0x3FFFFFF8U;
  if (bits >= max_f32_bits) {
    return float_20e4_max_bits;
  }

  const std::uint32_t ieee_exp = (bits >> 23U) & 0xFFU;
  // Normal 20e4 starts at 2^-14 (IEEE exponent 113 = 0x38800000).
  if (ieee_exp >= 113U) {
    std::uint32_t f24 = (bits - 0x38000000U) >> 3U;
    if (round_to_nearest_even) {
      const std::uint32_t rem = bits & 0x7U;
      if (rem > 4U || (rem == 4U && (f24 & 1U) != 0U)) {
        ++f24;
      }
    }
    return std::min(f24, float_20e4_max_bits);
  }

  // Subnormal 20e4: smallest step is 2^-34 (IEEE exp 93); half step is 2^-35 (IEEE exp 92).
  if (ieee_exp < 92U) {
    return 0U;
  }

  const std::uint32_t ieee_mant = bits & 0x007FFFFFU;
  const std::uint32_t shift = (113U - ieee_exp) + 3U;  // Range [4..24]
  const std::uint32_t full_mant = (1U << 23U) | ieee_mant;
  std::uint32_t mant = full_mant >> shift;
  if (round_to_nearest_even) {
    const std::uint32_t half = 1U << (shift - 1U);
    const std::uint32_t rem = full_mant & ((1U << shift) - 1U);
    if (rem > half || (rem == half && (mant & 1U) != 0U)) {
      ++mant;  // Carry from 0xFFFFF -> 0x100000 seamlessly promotes to exp=1, mant=0 (2^-14).
    }
  }
  return mant;
}

std::uint32_t PackD24FS8(float depth, std::uint8_t stencil, bool round_to_nearest_even) noexcept {
  const std::uint32_t depth_bits = Float32To20e4(depth, round_to_nearest_even);
  return (depth_bits << 8U) | static_cast<std::uint32_t>(stencil);
}

DepthStencilSample UnpackD24FS8(std::uint32_t raw) noexcept {
  return DepthStencilSample{
      .depth = Float20e4To32(raw >> 8U),
      .stencil = static_cast<std::uint8_t>(raw & 0xFFU),
  };
}

std::uint32_t PackD24S8(float depth, std::uint8_t stencil) noexcept {
  const float clamped = std::isnan(depth) ? 0.0F : std::clamp(depth, 0.0F, 1.0F);
  const auto depth_bits = static_cast<std::uint32_t>(
      std::llround(static_cast<double>(clamped) * static_cast<double>(0x00FFFFFFU)));
  return ((depth_bits & 0x00FFFFFFU) << 8U) | static_cast<std::uint32_t>(stencil);
}

DepthStencilSample UnpackD24S8(std::uint32_t raw) noexcept {
  const std::uint32_t depth_bits = (raw >> 8U) & 0x00FFFFFFU;
  return DepthStencilSample{
      .depth =
          static_cast<float>(static_cast<double>(depth_bits) / static_cast<double>(0x00FFFFFFU)),
      .stencil = static_cast<std::uint8_t>(raw & 0xFFU),
  };
}

float LinearToPwlGamma(float linear_value) noexcept {
  if (std::isnan(linear_value) || linear_value <= 0.0F) {
    return 0.0F;
  }
  if (linear_value >= 1.0F) {
    return 1.0F;
  }
  if (linear_value < 0.0625F) {
    return linear_value * 4.0F;
  }
  if (linear_value < 0.125F) {
    return 0.25F + ((linear_value - 0.0625F) * 2.0F);
  }
  if (linear_value < 0.5F) {
    return 0.375F + (linear_value - 0.125F);
  }
  return 0.75F + ((linear_value - 0.5F) * 0.5F);
}

float PwlGammaToLinear(float gamma_value) noexcept {
  if (std::isnan(gamma_value) || gamma_value <= 0.0F) {
    return 0.0F;
  }
  if (gamma_value >= 1.0F) {
    return 1.0F;
  }
  if (gamma_value < 0.25F) {
    return gamma_value * 0.25F;
  }
  if (gamma_value < 0.375F) {
    return 0.0625F + ((gamma_value - 0.25F) * 0.5F);
  }
  if (gamma_value < 0.75F) {
    return 0.125F + (gamma_value - 0.375F);
  }
  return 0.5F + ((gamma_value - 0.75F) * 2.0F);
}

float Expand16ToFloat(std::int16_t raw) noexcept {
  if (raw <= -32767) {
    return expand16_min;
  }
  return static_cast<float>(raw) * (expand16_max / 32767.0F);
}

std::int16_t FloatToExpand16(float value) noexcept {
  if (std::isnan(value)) {
    return 0;
  }
  const float clamped = std::clamp(value, expand16_min, expand16_max);
  const long rounded = std::lround(clamped * (32767.0F / expand16_max));
  return static_cast<std::int16_t>(std::clamp<long>(rounded, -32767L, 32767L));
}

namespace {

[[nodiscard]] float Float16BitsToFloat32(std::uint16_t bits) noexcept {
  const std::uint32_t raw = bits;
  const std::uint32_t sign = (raw & 0x8000U) << 16U;
  const std::uint32_t exp = (raw >> 10U) & 0x1FU;
  const std::uint32_t frac = raw & 0x03FFU;
  if (exp == 0U) {
    if (frac == 0U) {
      return std::bit_cast<float>(sign);
    }
    const float val = std::ldexp(static_cast<float>(frac), -24);
    return (sign != 0U) ? -val : val;
  }
  if (exp == 31U) {
    return std::bit_cast<float>(sign | 0x7F800000U | (frac << 13U));
  }
  return std::bit_cast<float>(sign | ((exp + 112U) << 23U) | (frac << 13U));
}

}  // namespace

std::array<float, 4U> UnpackEdramClearColor(ColorRenderTargetFormat fmt, std::uint32_t clear_lo,
                                            std::uint32_t clear_hi) noexcept {
  switch (fmt) {
    case ColorRenderTargetFormat::k_8_8_8_8:
      return {
          static_cast<float>((clear_lo >> 0U) & 0xFFU) / 255.0F,
          static_cast<float>((clear_lo >> 8U) & 0xFFU) / 255.0F,
          static_cast<float>((clear_lo >> 16U) & 0xFFU) / 255.0F,
          static_cast<float>((clear_lo >> 24U) & 0xFFU) / 255.0F,
      };
    case ColorRenderTargetFormat::k_8_8_8_8_GAMMA:
      return {
          PwlGammaToLinear(static_cast<float>((clear_lo >> 0U) & 0xFFU) / 255.0F),
          PwlGammaToLinear(static_cast<float>((clear_lo >> 8U) & 0xFFU) / 255.0F),
          PwlGammaToLinear(static_cast<float>((clear_lo >> 16U) & 0xFFU) / 255.0F),
          static_cast<float>((clear_lo >> 24U) & 0xFFU) / 255.0F,
      };
    case ColorRenderTargetFormat::k_2_10_10_10:
    case ColorRenderTargetFormat::k_2_10_10_10_AS_16_16_16_16:
      return {
          static_cast<float>((clear_lo >> 0U) & 0x3FFU) / 1023.0F,
          static_cast<float>((clear_lo >> 10U) & 0x3FFU) / 1023.0F,
          static_cast<float>((clear_lo >> 20U) & 0x3FFU) / 1023.0F,
          static_cast<float>((clear_lo >> 30U) & 0x3U) / 3.0F,
      };
    case ColorRenderTargetFormat::k_2_10_10_10_FLOAT:
    case ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16: {
      const Float4 unpacked = Unpack7e3Rgb10A2(clear_lo);
      return {unpacked.x, unpacked.y, unpacked.z, unpacked.w};
    }
    case ColorRenderTargetFormat::k_16_16:
      return {
          Expand16ToFloat(static_cast<std::int16_t>(clear_lo & 0xFFFFU)),
          Expand16ToFloat(static_cast<std::int16_t>(clear_lo >> 16U)),
          0.0F,
          1.0F,
      };
    case ColorRenderTargetFormat::k_16_16_16_16:
      return {
          Expand16ToFloat(static_cast<std::int16_t>(clear_lo & 0xFFFFU)),
          Expand16ToFloat(static_cast<std::int16_t>(clear_lo >> 16U)),
          Expand16ToFloat(static_cast<std::int16_t>(clear_hi & 0xFFFFU)),
          Expand16ToFloat(static_cast<std::int16_t>(clear_hi >> 16U)),
      };
    case ColorRenderTargetFormat::k_16_16_FLOAT:
      return {
          Float16BitsToFloat32(static_cast<std::uint16_t>(clear_lo & 0xFFFFU)),
          Float16BitsToFloat32(static_cast<std::uint16_t>(clear_lo >> 16U)),
          0.0F,
          1.0F,
      };
    case ColorRenderTargetFormat::k_16_16_16_16_FLOAT:
      return {
          Float16BitsToFloat32(static_cast<std::uint16_t>(clear_lo & 0xFFFFU)),
          Float16BitsToFloat32(static_cast<std::uint16_t>(clear_lo >> 16U)),
          Float16BitsToFloat32(static_cast<std::uint16_t>(clear_hi & 0xFFFFU)),
          Float16BitsToFloat32(static_cast<std::uint16_t>(clear_hi >> 16U)),
      };
    case ColorRenderTargetFormat::k_32_FLOAT:
      return {std::bit_cast<float>(clear_lo), 0.0F, 0.0F, 1.0F};
    case ColorRenderTargetFormat::k_32_32_FLOAT:
      return {std::bit_cast<float>(clear_lo), std::bit_cast<float>(clear_hi), 0.0F, 1.0F};
  }
  return {
      static_cast<float>((clear_lo >> 0U) & 0xFFU) / 255.0F,
      static_cast<float>((clear_lo >> 8U) & 0xFFU) / 255.0F,
      static_cast<float>((clear_lo >> 16U) & 0xFFU) / 255.0F,
      static_cast<float>((clear_lo >> 24U) & 0xFFU) / 255.0F,
  };
}

std::span<const SamplePosition2D> GetXenosMsaaSamplePositions(MsaaSamples msaa) noexcept {
  switch (msaa) {
    case MsaaSamples::k1X:
      return msaa_1x_positions;
    case MsaaSamples::k2X:
      return msaa_2x_positions;
    case MsaaSamples::k4X:
      return msaa_4x_positions;
  }
  return msaa_1x_positions;
}

std::string_view EdramTierName(EdramTier tier) noexcept {
  switch (tier) {
    case EdramTier::kTierA_NativeTBDR:
      return "TierA_NativeTBDR";
    case EdramTier::kTierB_BitExactROV:
      return "TierB_BitExactROV";
  }
  return "Unknown";
}

std::string_view EdramEscalationReasonBitName(std::uint32_t bit_index) noexcept {
  switch (bit_index) {
    case 0U:
      return "ColorDepthTileOverlap";
    case 1U:
      return "FormatReinterpretation";
    case 2U:
      return "PitchMismatch";
    case 3U:
      return "MidTileAlias";
    case 4U:
      return "DepthColumnSwapAlias";
    case 5U:
      return "ForcedByProfile";
    case 6U:
      return "OverlappingMrtTiles";
    case 7U:
      return "Exact20e4Equality";
    case 8U:
      return "CrossStripPartialClear";
    case 9U:
      return "DualSourceMrtConflict";
    default:
      return "Unknown";
  }
}

std::uint32_t EdramSurfaceDesc::SurfaceHash() const noexcept {
  std::uint32_t h = fnv_offset_basis;
  h = MixHash(h, edram_base);
  h = MixHash(h, pitch_pixels);
  h = MixHash(h, height_pixels);
  h = MixHash(h, static_cast<std::uint32_t>(msaa_samples));
  h = MixHash(h, static_cast<std::uint32_t>(FormatId()));
  h = MixHash(h, is_depth ? 1U : 0U);
  return h;
}

EdramTier SelectRenderPassEdramTier(const EdramPassDesc& pass,
                                    std::span<const TileOwnership, edram_tile_count> tiles,
                                    EdramEscalationReason* out_reason) noexcept {
  EdramEscalationReason reasons = EdramEscalationReason::kNone;

  if (pass.force_tier_b) {
    reasons |= EdramEscalationReason::kForcedByProfile;
  }
  if (pass.requires_exact_20e4_equality) {
    reasons |= EdramEscalationReason::kExact20e4Equality;
  }
  if (pass.has_predicated_cross_strip_partial_clear) {
    reasons |= EdramEscalationReason::kCrossStripPartialClear;
  }
  if (pass.has_dual_source_mrt_conflict) {
    reasons |= EdramEscalationReason::kDualSourceMrtConflict;
  }

  // Track intra-pass tile occupancy to catch overlapping MRT targets or same-pass color/depth
  // tile overlap (which requires the Xenos 0-39 <-> 40-79 depth column swap).
  std::array<std::uint8_t, edram_tile_count> pass_color_mask{};

  for (std::uint32_t rt = 0U; rt < pass.color_targets.size(); ++rt) {
    const EdramSurfaceDesc& att = pass.color_targets[rt];
    if (!att.active || att.TileCount() == 0U) {
      continue;
    }

    if (att.HasUnalignedSubtileOffset()) {
      reasons |= EdramEscalationReason::kMidTileAlias;
    }

    const TileRole expected_role = att.ExpectedTileRole();
    const std::uint16_t expected_fmt = att.FormatId();
    const std::uint32_t expected_pitch = att.PitchTiles();
    const std::uint32_t bit = 1U << rt;

    ForEachSurfaceTile(att, [&](std::uint32_t tile_idx) noexcept {
      if ((static_cast<std::uint32_t>(pass_color_mask[tile_idx]) & ~bit) != 0U) {
        reasons |= EdramEscalationReason::kOverlappingMrtTiles;
      }
      pass_color_mask[tile_idx] |= static_cast<std::uint8_t>(bit);

      if (att.cleared_before_load) {
        return;
      }

      const TileOwnership& cur = tiles[tile_idx];
      if (cur.role == TileRole::kFree) {
        return;
      }
      if (cur.role == TileRole::kDepthStencil) {
        reasons |= EdramEscalationReason::kColorDepthTileOverlap;
        reasons |= EdramEscalationReason::kDepthColumnSwapAlias;
      } else {
        if (cur.format_id != expected_fmt || cur.role != expected_role ||
            cur.msaa_samples != att.msaa_samples) {
          reasons |= EdramEscalationReason::kFormatReinterpretation;
        }
        if (cur.pitch_tiles != 0U && cur.pitch_tiles != expected_pitch) {
          reasons |= EdramEscalationReason::kPitchMismatch;
        }
      }
    });
  }

  if (pass.depth_target.active && pass.depth_target.TileCount() != 0U) {
    const EdramSurfaceDesc& depth = pass.depth_target;
    if (depth.HasUnalignedSubtileOffset()) {
      reasons |= EdramEscalationReason::kMidTileAlias;
    }

    const std::uint16_t expected_fmt = depth.FormatId();
    const std::uint32_t expected_pitch = depth.PitchTiles();

    ForEachSurfaceTile(depth, [&](std::uint32_t tile_idx) noexcept {
      if (pass_color_mask[tile_idx] != 0U) {
        reasons |= EdramEscalationReason::kColorDepthTileOverlap;
        reasons |= EdramEscalationReason::kDepthColumnSwapAlias;
      }

      if (depth.cleared_before_load) {
        return;
      }

      const TileOwnership& cur = tiles[tile_idx];
      if (cur.role == TileRole::kFree) {
        return;
      }
      if (cur.role != TileRole::kDepthStencil) {
        reasons |= EdramEscalationReason::kColorDepthTileOverlap;
        reasons |= EdramEscalationReason::kDepthColumnSwapAlias;
      } else {
        if (cur.format_id != expected_fmt || cur.msaa_samples != depth.msaa_samples) {
          reasons |= EdramEscalationReason::kFormatReinterpretation;
        }
        if (cur.pitch_tiles != 0U && cur.pitch_tiles != expected_pitch) {
          reasons |= EdramEscalationReason::kPitchMismatch;
        }
      }
    });
  }

  if (out_reason != nullptr) {
    *out_reason = reasons;
  }

  return (reasons == EdramEscalationReason::kNone) ? EdramTier::kTierA_NativeTBDR
                                                   : EdramTier::kTierB_BitExactROV;
}

void EdramTileTracker::Reset() noexcept {
  tiles_.fill(TileOwnership{});
  stats_ = EdramTrackerStats{};
}

EdramTier EdramTileTracker::SelectRenderPassEdramTier(
    const EdramPassDesc& pass, EdramEscalationReason* out_reason) const noexcept {
  return ::xello::gpu::SelectRenderPassEdramTier(pass, tiles_, out_reason);
}

EdramTier EdramTileTracker::BeginRenderPass(const EdramPassDesc& pass,
                                            EdramEscalationReason* out_reason) noexcept {
  EdramEscalationReason reasons = EdramEscalationReason::kNone;
  const EdramTier tier = SelectRenderPassEdramTier(pass, &reasons);
  if (out_reason != nullptr) {
    *out_reason = reasons;
  }
  CommitRenderPass(pass, tier);
  if (tier == EdramTier::kTierA_NativeTBDR) {
    ++stats_.tier_a_passes;
  } else {
    ++stats_.tier_b_passes;
  }
  stats_.last_escalation_reason_mask = static_cast<std::uint32_t>(reasons);
  return tier;
}

void EdramTileTracker::CommitRenderPass(const EdramPassDesc& pass,
                                        EdramTier executed_tier) noexcept {
  const auto commit_surface = [&](const EdramSurfaceDesc& att) noexcept {
    if (!att.active || att.TileCount() == 0U) {
      return;
    }
    const TileOwnership entry{
        .owner_surface_hash = att.SurfaceHash(),
        .pitch_tiles = att.PitchTiles(),
        .format_id = att.FormatId(),
        .role = att.ExpectedTileRole(),
        .msaa_samples = att.msaa_samples,
        .resident_tier = executed_tier,
    };
    ForEachSurfaceTile(att, [&](std::uint32_t tile_idx) noexcept { tiles_[tile_idx] = entry; });
  };

  for (const EdramSurfaceDesc& rt : pass.color_targets) {
    commit_surface(rt);
  }
  commit_surface(pass.depth_target);
}

void EdramTileTracker::ClearTiles(std::uint32_t tile_begin, std::uint32_t tile_count) noexcept {
  if (tile_count == 0U) {
    return;
  }
  const std::uint32_t clamped = std::min(tile_count, edram_tile_count);
  for (std::uint32_t i = 0U; i < clamped; ++i) {
    const std::uint32_t tile_idx = (tile_begin + i) & (edram_tile_count - 1U);
    tiles_[tile_idx] = TileOwnership{};
  }
  ++stats_.deescalation_clears;
}

void EdramTileTracker::ClearSurface(const EdramSurfaceDesc& surface) noexcept {
  if (!surface.active || surface.TileCount() == 0U) {
    return;
  }
  ClearTiles(surface.edram_base, surface.TileCount());
}

}  // namespace xello::gpu
