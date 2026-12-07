// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/common/edram_math.h"
#include "xello/gpu/common/primitive_processor.h"
#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/texture_tiling.h"

#include <array>
#include <bit>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <span>
#include <unordered_set>
#include <vector>

namespace xello::gpu {
namespace {

template <typename T>
std::vector<std::uint8_t> PackRawIndices(std::span<const T> values, Endian endian) {
  std::vector<std::uint8_t> bytes(values.size() * sizeof(T));
  for (std::size_t i = 0U; i < values.size(); ++i) {
    T encoded = values[i];
    if constexpr (sizeof(T) == 2U) {
      encoded = GpuEndianSwap16(values[i], endian);
    } else {
      encoded = GpuEndianSwap32(values[i], endian);
    }
    std::memcpy(bytes.data() + (i * sizeof(T)), &encoded, sizeof(T));
  }
  return bytes;
}

EdramSurfaceDesc MakeColorSurface(std::uint32_t base, std::uint32_t pitch_px,
                                  std::uint32_t height_px, ColorRenderTargetFormat fmt,
                                  MsaaSamples msaa = MsaaSamples::k1X,
                                  bool cleared = false) noexcept {
  return EdramSurfaceDesc{
      .active = true,
      .is_depth = false,
      .cleared_before_load = cleared,
      .edram_base = base,
      .pitch_pixels = pitch_px,
      .height_pixels = height_px,
      .msaa_samples = msaa,
      .color_format = fmt,
  };
}

EdramSurfaceDesc MakeDepthSurface(std::uint32_t base, std::uint32_t pitch_px,
                                  std::uint32_t height_px, DepthRenderTargetFormat fmt,
                                  MsaaSamples msaa = MsaaSamples::k1X,
                                  bool cleared = false) noexcept {
  return EdramSurfaceDesc{
      .active = true,
      .is_depth = true,
      .cleared_before_load = cleared,
      .edram_base = base,
      .pitch_pixels = pitch_px,
      .height_pixels = height_px,
      .msaa_samples = msaa,
      .depth_format = fmt,
  };
}

}  // namespace

// =============================================================================
// 1. eDRAM Format Math, Tile Geometry, Depth Column Swap & Tier Selection
// =============================================================================

TEST_CASE("Xenos 7e3 FP10 achieves 100% bit-exact round-trip across all 1,024 values",
          "[gpu][edram]") {
  // Exact boundary constants (bias = 3 -> [0.0, 31.875]).
  CHECK(Float7e3To32(0x000U) == 0.0F);
  CHECK(Float7e3To32(0x001U) == (1.0F / 512.0F));
  CHECK(Float7e3To32(0x07FU) == (127.0F / 512.0F));
  CHECK(Float7e3To32(0x080U) == 0.25F);
  CHECK(Float7e3To32(0x100U) == 0.5F);
  CHECK(Float7e3To32(0x180U) == 1.0F);
  CHECK(Float7e3To32(0x200U) == 2.0F);
  CHECK(Float7e3To32(0x280U) == 4.0F);
  CHECK(Float7e3To32(0x300U) == 8.0F);
  CHECK(Float7e3To32(0x380U) == 16.0F);
  CHECK(Float7e3To32(0x3FFU) == 31.875F);
  // Upper bits above bit 9 must be masked off cleanly.
  CHECK(Float7e3To32(0xFFFFU) == 31.875F);

  // Exhaustive 1,024 / 1,024 bit-exact round-trip + strict monotonicity.
  float prev = -1.0F;
  for (std::uint16_t raw = 0U; raw < 1024U; ++raw) {
    const float decoded = Float7e3To32(raw);
    REQUIRE(decoded > prev);
    REQUIRE(decoded >= 0.0F);
    REQUIRE(decoded <= float_7e3_max);
    REQUIRE(Float32To7e3(decoded, true) == raw);
    REQUIRE(Float32To7e3(decoded, false) == raw);
    prev = decoded;
  }

  // Clamping & special IEEE-754 inputs.
  CHECK(Float32To7e3(-0.0F) == 0U);
  CHECK(Float32To7e3(-5.0F) == 0U);
  CHECK(Float32To7e3(std::numeric_limits<float>::quiet_NaN()) == 0U);
  CHECK(Float32To7e3(std::numeric_limits<float>::infinity()) == float_7e3_max_bits);
  CHECK(Float32To7e3(64.0F) == float_7e3_max_bits);
  CHECK(Float32To7e3(1e-7F) == 0U);  // Below 2^-10 (half of smallest subnormal)

  // Subnormal & normal round-to-nearest-even vs truncate behavior.
  const float half_lsb_sub0 = 0.5F / 512.0F;  // Midpoint between 0 (even) and 1 (odd)
  CHECK(Float32To7e3(half_lsb_sub0, true) == 0U);
  CHECK(Float32To7e3(std::nextafter(half_lsb_sub0, 1.0F), true) == 1U);
  const float half_lsb_sub1 = 1.5F / 512.0F;  // Midpoint between 1 (odd) and 2 (even)
  CHECK(Float32To7e3(half_lsb_sub1, true) == 2U);
  CHECK(Float32To7e3(half_lsb_sub1, false) == 1U);
  // Subnormal -> normal carry at 127.75 / 512 -> 0x080 (0.25f).
  CHECK(Float32To7e3(127.75F / 512.0F, true) == 0x080U);
  // Normal tie-to-even: midpoint between 1.0 (0x180, even) and 1.0+1/128 (0x181, odd).
  CHECK(Float32To7e3(1.0F + (0.5F / 128.0F), true) == 0x180U);
  CHECK(Float32To7e3(1.0F + (1.5F / 128.0F), true) == 0x181U + 1U);
  CHECK(Float32To7e3(1.0F + (1.5F / 128.0F), false) == 0x181U);

  // Pack7e3Rgb10A2 / Unpack7e3Rgb10A2 round-trip across alpha steps and HDR RGB.
  const Float4 hdr{.x = 0.0F, .y = 1.0F, .z = 31.875F, .w = 2.0F / 3.0F};
  const std::uint32_t packed = Pack7e3Rgb10A2(hdr);
  const Float4 unpacked = Unpack7e3Rgb10A2(packed);
  CHECK(unpacked.x == 0.0F);
  CHECK(unpacked.y == 1.0F);
  CHECK(unpacked.z == 31.875F);
  CHECK(unpacked.w == Catch::Approx(2.0F / 3.0F));

  // NaN / out-of-range alpha clamps safely.
  const std::uint32_t packed_nan = Pack7e3Rgb10A2(
      Float4{.x = -1.0F, .y = 50.0F, .z = 0.5F, .w = std::numeric_limits<float>::quiet_NaN()});
  const Float4 unpacked_nan = Unpack7e3Rgb10A2(packed_nan);
  CHECK(unpacked_nan.x == 0.0F);
  CHECK(unpacked_nan.y == 31.875F);
  CHECK(unpacked_nan.z == 0.5F);
  CHECK(unpacked_nan.w == 0.0F);
}

TEST_CASE("Xenos 20e4 D24FS8 reversed-Z float depth, D24S8, PWL gamma & Expand16 conversions",
          "[gpu][edram]") {
  // Exact 20e4 boundary values (bias = 15, range [0.0, 2.0)).
  CHECK(Float20e4To32(0x000000U) == 0.0F);
  CHECK(Float20e4To32(0x000001U) == std::ldexp(1.0F, -34));
  CHECK(Float20e4To32(0x080000U) == std::ldexp(1.0F, -15));
  CHECK(Float20e4To32(0x0FFFFFU) == std::ldexp(1.0F, -14) - std::ldexp(1.0F, -34));
  CHECK(Float20e4To32(0x100000U) == std::ldexp(1.0F, -14));
  CHECK(Float20e4To32(0xE00000U) == 0.5F);
  CHECK(Float20e4To32(0xF00000U) == 1.0F);
  CHECK(Float20e4To32(0xFFFFFFU) == float_20e4_max);
  CHECK(Float20e4To32(0xFFFFFFFFU) == float_20e4_max);

  // Dense sweep across all 16 exponents (subnormal + normal) verifying exact round-trip &
  // monotonicity.
  float prev = -1.0F;
  for (std::uint32_t exp = 0U; exp < 16U; ++exp) {
    for (std::uint32_t mant : {0x00000U, 0x00001U, 0x00002U, 0x01234U, 0x55555U, 0x7FFFFU, 0x80000U,
                               0xABCDEU, 0xFFFFEU, 0xFFFFFU}) {
      const std::uint32_t bits24 = (exp << 20U) | mant;
      const float decoded = Float20e4To32(bits24);
      REQUIRE(decoded > prev);
      REQUIRE(decoded >= 0.0F);
      REQUIRE(decoded < 2.0F);
      REQUIRE(Float32To20e4(decoded, false) == bits24);
      REQUIRE(Float32To20e4(decoded, true) == bits24);
      prev = decoded;
    }
  }

  // Reversed-Z precision check: near far plane (z = 1e-4), 20e4 preserves ~1e-10 resolution
  // whereas fixed-point D24S8 quantizes to 1 / 16777215 (~6e-8).
  const float far_z1 = 0.0001000000F;
  const float far_z2 = 0.0001000050F;
  CHECK(Float32To20e4(far_z1) < Float32To20e4(far_z2));
  CHECK((PackD24S8(far_z1, 0U) >> 8U) == (PackD24S8(far_z2, 0U) >> 8U));

  // Edge cases, rounding & clamping for Float32To20e4.
  CHECK(Float32To20e4(-1.0F) == 0U);
  CHECK(Float32To20e4(std::numeric_limits<float>::quiet_NaN()) == 0U);
  CHECK(Float32To20e4(2.0F) == float_20e4_max_bits);
  CHECK(Float32To20e4(std::numeric_limits<float>::infinity()) == float_20e4_max_bits);
  CHECK(Float32To20e4(std::ldexp(1.0F, -40), true) == 0U);

  // Normal tie-to-even (bottom 3 bits of IEEE mantissa = 0b100).
  const auto tie_even_norm = std::bit_cast<float>(0x3F800004U);  // Between 0xF00000 (even) & +1
  const auto tie_odd_norm = std::bit_cast<float>(0x3F80000CU);   // Between 0xF00001 (odd) & +1
  CHECK(Float32To20e4(tie_even_norm, true) == 0xF00000U);
  CHECK(Float32To20e4(tie_odd_norm, true) == 0xF00002U);
  CHECK(Float32To20e4(tie_odd_norm, false) == 0xF00001U);

  // Subnormal rounding & subnormal->normal promotion carry.
  const float almost_normal = std::ldexp(1.0F, -14) - std::ldexp(0.25F, -34);
  CHECK(Float32To20e4(almost_normal, true) == 0x100000U);
  CHECK(Float32To20e4(almost_normal, false) == 0x0FFFFFU);
  CHECK(Float32To20e4(std::ldexp(1.5F, -34), true) == 2U);

  // Pack/Unpack D24FS8 & D24S8.
  const std::uint32_t d24fs8 = PackD24FS8(0.75F, 0xA5U, true);
  const DepthStencilSample ds_f = UnpackD24FS8(d24fs8);
  CHECK(ds_f.depth == 0.75F);
  CHECK(ds_f.stencil == 0xA5U);

  const std::uint32_t d24s8 = PackD24S8(0.5F, 0x3CU);
  const DepthStencilSample ds_u = UnpackD24S8(d24s8);
  CHECK(ds_u.depth == Catch::Approx(0.5F).margin(1e-6F));
  CHECK(ds_u.stencil == 0x3CU);
  CHECK(UnpackD24S8(PackD24S8(std::numeric_limits<float>::quiet_NaN(), 0x11U)).depth == 0.0F);
  CHECK(UnpackD24S8(PackD24S8(5.0F, 0xFFU)).depth == 1.0F);

  // Xbox 360 4-segment PWL gamma exact knot values & round-trip.
  CHECK(LinearToPwlGamma(-0.5F) == 0.0F);
  CHECK(LinearToPwlGamma(std::numeric_limits<float>::quiet_NaN()) == 0.0F);
  CHECK(LinearToPwlGamma(0.0F) == 0.0F);
  CHECK(LinearToPwlGamma(0.0625F) == Catch::Approx(0.25F));
  CHECK(LinearToPwlGamma(0.125F) == Catch::Approx(0.375F));
  CHECK(LinearToPwlGamma(0.5F) == Catch::Approx(0.75F));
  CHECK(LinearToPwlGamma(1.0F) == 1.0F);
  CHECK(LinearToPwlGamma(2.0F) == 1.0F);

  CHECK(PwlGammaToLinear(-0.5F) == 0.0F);
  CHECK(PwlGammaToLinear(std::numeric_limits<float>::quiet_NaN()) == 0.0F);
  CHECK(PwlGammaToLinear(0.25F) == Catch::Approx(0.0625F));
  CHECK(PwlGammaToLinear(0.375F) == Catch::Approx(0.125F));
  CHECK(PwlGammaToLinear(0.75F) == Catch::Approx(0.5F));
  CHECK(PwlGammaToLinear(1.0F) == 1.0F);
  CHECK(PwlGammaToLinear(2.0F) == 1.0F);

  // Round-trip across all 256 8-bit levels.
  for (std::uint32_t i = 0U; i < 256U; ++i) {
    const float g = static_cast<float>(i) / 255.0F;
    const float lin = PwlGammaToLinear(g);
    const float g_back = LinearToPwlGamma(lin);
    REQUIRE(g_back == Catch::Approx(g).margin(1e-6F));
  }

  // Signed [-32.0, +32.0] Expand16 exact round-trip across all 65,535 values [-32767..32767].
  CHECK(Expand16ToFloat(-32768) == -32.0F);
  CHECK(Expand16ToFloat(-32767) == -32.0F);
  CHECK(Expand16ToFloat(0) == 0.0F);
  CHECK(Expand16ToFloat(32767) == 32.0F);
  CHECK(FloatToExpand16(-100.0F) == -32767);
  CHECK(FloatToExpand16(100.0F) == 32767);
  CHECK(FloatToExpand16(std::numeric_limits<float>::quiet_NaN()) == 0);
  for (std::int32_t v = -32767; v <= 32767; ++v) {
    const auto raw = static_cast<std::int16_t>(v);
    REQUIRE(FloatToExpand16(Expand16ToFloat(raw)) == raw);
  }
}

TEST_CASE("Xenos 80x16 eDRAM tile geometry, depth column swap 0-39 <-> 40-79, and MSAA positions",
          "[gpu][edram]") {
  // 32bpp & 64bpp tile pixel dimensions across 1x/2x/4x MSAA.
  CHECK(EdramTileDimensions(MsaaSamples::k1X, false) ==
        EdramTileSize{.width_px = 80U, .height_px = 16U});
  CHECK(EdramTileDimensions(MsaaSamples::k2X, false) ==
        EdramTileSize{.width_px = 80U, .height_px = 8U});
  CHECK(EdramTileDimensions(MsaaSamples::k4X, false) ==
        EdramTileSize{.width_px = 40U, .height_px = 8U});
  CHECK(EdramTileDimensions(MsaaSamples::k1X, true) ==
        EdramTileSize{.width_px = 40U, .height_px = 16U});
  CHECK(EdramTileDimensions(MsaaSamples::k2X, true) ==
        EdramTileSize{.width_px = 40U, .height_px = 8U});
  CHECK(EdramTileDimensions(MsaaSamples::k4X, true) ==
        EdramTileSize{.width_px = 20U, .height_px = 8U});

  // 1280x720 1x 32bpp = 16 x 45 = 720 tiles (3.6 MiB).
  CHECK(EdramSurfacePitchTiles(1280U, MsaaSamples::k1X, false) == 16U);
  CHECK(EdramSurfaceHeightTiles(720U, MsaaSamples::k1X, false) == 45U);
  CHECK(EdramSurfacePitchTiles(0U, MsaaSamples::k1X, false) == 0U);
  CHECK(EdramSurfaceHeightTiles(0U, MsaaSamples::k1X, false) == 0U);

  // Tile indexing & 2048-tile wrap-around.
  CHECK(EdramTileIndex(0U, 16U, 5U, 3U) == 53U);
  CHECK(EdramTileIndex(2040U, 16U, 10U, 0U) == 2U);

  // Depth column swap 0-39 <-> 40-79: verify involution + bijectivity across all 1,280 samples.
  std::set<std::uint32_t> color_offsets;
  std::set<std::uint32_t> depth_offsets;
  for (std::uint32_t y = 0U; y < edram_tile_height_samples; ++y) {
    for (std::uint32_t x = 0U; x < edram_tile_width_samples; ++x) {
      const std::uint32_t c_off = EdramColorTileOffset(x, y);
      const std::uint32_t d_off = EdramDepthTileOffset(x, y);
      REQUIRE(c_off < edram_tile_bytes);
      REQUIRE(d_off < edram_tile_bytes);
      REQUIRE((c_off % edram_tile_sample_bytes) == 0U);
      REQUIRE((d_off % edram_tile_sample_bytes) == 0U);
      const std::uint32_t peer_x = (x < 40U) ? (x + 40U) : (x - 40U);
      REQUIRE(d_off == EdramColorTileOffset(peer_x, y));
      color_offsets.insert(c_off);
      depth_offsets.insert(d_off);
    }
  }
  CHECK(color_offsets.size() == 1280U);
  CHECK(depth_offsets.size() == 1280U);

  // Exact Xenos MSAA sample positions (matching MTLSamplePosition [0.0, 1.0)).
  const auto p1 = GetXenosMsaaSamplePositions(MsaaSamples::k1X);
  REQUIRE(p1.size() == 1U);
  CHECK(p1[0] == SamplePosition2D{.x = 0.5F, .y = 0.5F});

  const auto p2 = GetXenosMsaaSamplePositions(MsaaSamples::k2X);
  REQUIRE(p2.size() == 2U);
  CHECK(p2[0] == SamplePosition2D{.x = 0.75F, .y = 0.25F});
  CHECK(p2[1] == SamplePosition2D{.x = 0.25F, .y = 0.75F});

  const auto p4 = GetXenosMsaaSamplePositions(MsaaSamples::k4X);
  REQUIRE(p4.size() == 4U);
  float sum_x = 0.0F;
  float sum_y = 0.0F;
  for (const SamplePosition2D& pos : p4) {
    CHECK(pos.x >= 0.0F);
    CHECK(pos.x < 1.0F);
    CHECK(pos.y >= 0.0F);
    CHECK(pos.y < 1.0F);
    sum_x += pos.x;
    sum_y += pos.y;
  }
  CHECK(sum_x / 4.0F == Catch::Approx(0.5F));
  CHECK(sum_y / 4.0F == Catch::Approx(0.5F));
  // Invalid enum falls back cleanly to 1x.
  CHECK(GetXenosMsaaSamplePositions(static_cast<MsaaSamples>(3U)).size() == 1U);
}

TEST_CASE("EdramTileTracker and SelectRenderPassEdramTier handle Tier-A, escalations & clears",
          "[gpu][edram]") {
  EdramTileTracker tracker;
  CHECK(EdramTierName(EdramTier::kTierA_NativeTBDR) == "TierA_NativeTBDR");
  CHECK(EdramTierName(EdramTier::kTierB_BitExactROV) == "TierB_BitExactROV");
  CHECK(EdramTierName(static_cast<EdramTier>(99U)) == "Unknown");

  // Pass 1: Clean 1280x720 1x color (tiles 0..719) + D24FS8 depth (tiles 720..1439).
  EdramPassDesc clean_pass{};
  clean_pass.color_targets[0] =
      MakeColorSurface(0U, 1280U, 720U, ColorRenderTargetFormat::k_2_10_10_10_FLOAT);
  clean_pass.depth_target = MakeDepthSurface(720U, 1280U, 720U, DepthRenderTargetFormat::kD24FS8);

  EdramEscalationReason reason = EdramEscalationReason::kNone;
  CHECK(tracker.BeginRenderPass(clean_pass, &reason) == EdramTier::kTierA_NativeTBDR);
  CHECK(reason == EdramEscalationReason::kNone);
  CHECK(tracker.stats().tier_a_passes == 1U);
  CHECK(tracker.stats().tier_b_passes == 0U);
  CHECK(tracker.tile(0U).role == TileRole::kColor32);
  CHECK(tracker.tile(720U).role == TileRole::kDepthStencil);
  CHECK(tracker.tile(1500U).role == TileRole::kFree);

  // Pass 2: Same surfaces again (preserving live contents) stays on Tier-A!
  CHECK(tracker.SelectRenderPassEdramTier(clean_pass, &reason) == EdramTier::kTierA_NativeTBDR);
  CHECK(reason == EdramEscalationReason::kNone);

  // Escalation A: Profile forced Tier-B.
  EdramPassDesc forced_pass = clean_pass;
  forced_pass.force_tier_b = true;
  CHECK(tracker.SelectRenderPassEdramTier(forced_pass, &reason) == EdramTier::kTierB_BitExactROV);
  CHECK(HasEscalationReason(reason, EdramEscalationReason::kForcedByProfile));

  // Escalation B: Exact 20e4 equality & predicated cross-strip partial clear flags.
  EdramPassDesc flag_pass = clean_pass;
  flag_pass.requires_exact_20e4_equality = true;
  flag_pass.has_predicated_cross_strip_partial_clear = true;
  CHECK(tracker.SelectRenderPassEdramTier(flag_pass, &reason) == EdramTier::kTierB_BitExactROV);
  CHECK(HasEscalationReason(reason, EdramEscalationReason::kExact20e4Equality));
  CHECK(HasEscalationReason(reason, EdramEscalationReason::kCrossStripPartialClear));

  // Escalation C: Cross-pass depth-as-color reinterpretation (triggers column swap alias!).
  EdramPassDesc depth_as_color{};
  depth_as_color.color_targets[0] =
      MakeColorSurface(720U, 1280U, 720U, ColorRenderTargetFormat::k_8_8_8_8);
  CHECK(tracker.SelectRenderPassEdramTier(depth_as_color, &reason) ==
        EdramTier::kTierB_BitExactROV);
  CHECK(HasEscalationReason(reason, EdramEscalationReason::kColorDepthTileOverlap));
  CHECK(HasEscalationReason(reason, EdramEscalationReason::kDepthColumnSwapAlias));

  // Escalation D: Cross-pass color-as-depth reinterpretation.
  EdramPassDesc color_as_depth{};
  color_as_depth.depth_target = MakeDepthSurface(0U, 1280U, 720U, DepthRenderTargetFormat::kD24S8);
  CHECK(tracker.SelectRenderPassEdramTier(color_as_depth, &reason) ==
        EdramTier::kTierB_BitExactROV);
  CHECK(HasEscalationReason(reason, EdramEscalationReason::kColorDepthTileOverlap));
  CHECK(HasEscalationReason(reason, EdramEscalationReason::kDepthColumnSwapAlias));

  // Escalation E: Cross-pass color format reinterpretation (7e3 -> RGBA16F 64bpp).
  EdramPassDesc reinterp_color{};
  reinterp_color.color_targets[0] =
      MakeColorSurface(0U, 1280U, 720U, ColorRenderTargetFormat::k_16_16_16_16_FLOAT);
  CHECK(tracker.SelectRenderPassEdramTier(reinterp_color, &reason) ==
        EdramTier::kTierB_BitExactROV);
  CHECK(HasEscalationReason(reason, EdramEscalationReason::kFormatReinterpretation));
  // 64bpp also doubles pitch_tiles (16 -> 32), triggering kPitchMismatch!
  CHECK(HasEscalationReason(reason, EdramEscalationReason::kPitchMismatch));

  // Escalation F: Pure pitch mismatch (same format & MSAA, different pitch).
  EdramPassDesc pitch_mismatch{};
  pitch_mismatch.color_targets[0] =
      MakeColorSurface(0U, 640U, 360U, ColorRenderTargetFormat::k_2_10_10_10_FLOAT);
  CHECK(tracker.SelectRenderPassEdramTier(pitch_mismatch, &reason) ==
        EdramTier::kTierB_BitExactROV);
  CHECK(HasEscalationReason(reason, EdramEscalationReason::kPitchMismatch));
  CHECK_FALSE(HasEscalationReason(reason, EdramEscalationReason::kFormatReinterpretation));

  // Escalation G: Depth format & pitch mismatch.
  EdramPassDesc depth_mismatch{};
  depth_mismatch.depth_target = MakeDepthSurface(720U, 640U, 360U, DepthRenderTargetFormat::kD24S8);
  CHECK(tracker.SelectRenderPassEdramTier(depth_mismatch, &reason) ==
        EdramTier::kTierB_BitExactROV);
  CHECK(HasEscalationReason(reason, EdramEscalationReason::kFormatReinterpretation));
  CHECK(HasEscalationReason(reason, EdramEscalationReason::kPitchMismatch));

  // Escalation H: Same-pass overlapping MRTs & same-pass color/depth overlap.
  EdramPassDesc overlap_pass{};
  overlap_pass.color_targets[0] = MakeColorSurface(
      100U, 320U, 160U, ColorRenderTargetFormat::k_8_8_8_8, MsaaSamples::k1X, true);
  overlap_pass.color_targets[1] = MakeColorSurface(
      110U, 320U, 160U, ColorRenderTargetFormat::k_8_8_8_8, MsaaSamples::k1X, true);
  overlap_pass.depth_target =
      MakeDepthSurface(105U, 320U, 160U, DepthRenderTargetFormat::kD24S8, MsaaSamples::k1X, true);
  CHECK(tracker.BeginRenderPass(overlap_pass, &reason) == EdramTier::kTierB_BitExactROV);
  CHECK(HasEscalationReason(reason, EdramEscalationReason::kOverlappingMrtTiles));
  CHECK((reason & EdramEscalationReason::kColorDepthTileOverlap) ==
        EdramEscalationReason::kColorDepthTileOverlap);
  CHECK(HasEscalationReason(reason, EdramEscalationReason::kColorDepthTileOverlap));
  CHECK(HasEscalationReason(reason, EdramEscalationReason::kDepthColumnSwapAlias));
  CHECK(tracker.stats().tier_b_passes == 1U);

  // Escalation I: Mid-tile unaligned subtile offset (color and depth).
  EdramPassDesc midtile_pass{};
  midtile_pass.color_targets[0] = MakeColorSurface(
      1500U, 160U, 32U, ColorRenderTargetFormat::k_8_8_8_8, MsaaSamples::k1X, true);
  midtile_pass.color_targets[0].subtile_offset_x = 16U;  // Not multiple of 80
  midtile_pass.depth_target =
      MakeDepthSurface(1600U, 160U, 32U, DepthRenderTargetFormat::kD24S8, MsaaSamples::k1X, true);
  midtile_pass.depth_target.subtile_offset_y = 4U;  // Not multiple of 16
  CHECK(tracker.SelectRenderPassEdramTier(midtile_pass, &reason) == EdramTier::kTierB_BitExactROV);
  CHECK(HasEscalationReason(reason, EdramEscalationReason::kMidTileAlias));
  // Tile-aligned subtile offset does NOT trigger mid-tile alias.
  midtile_pass.color_targets[0].subtile_offset_x = 80U;
  midtile_pass.depth_target.subtile_offset_y = 16U;
  CHECK(tracker.SelectRenderPassEdramTier(midtile_pass, &reason) == EdramTier::kTierA_NativeTBDR);

  // De-escalation 1: cleared_before_load breaks prior alias cleanly!
  EdramPassDesc cleared_reinterp = depth_as_color;
  cleared_reinterp.color_targets[0].cleared_before_load = true;
  CHECK(tracker.SelectRenderPassEdramTier(cleared_reinterp, &reason) ==
        EdramTier::kTierA_NativeTBDR);

  // De-escalation 2: ClearSurface / ClearTiles resets tile ownership to kFree.
  tracker.ClearSurface(clean_pass.depth_target);
  CHECK(tracker.stats().deescalation_clears == 1U);
  CHECK(tracker.tile(720U).role == TileRole::kFree);
  CHECK(tracker.SelectRenderPassEdramTier(depth_as_color, &reason) == EdramTier::kTierA_NativeTBDR);

  // Reset clears tiles & telemetry.
  tracker.Reset();
  CHECK(tracker.stats() == EdramTrackerStats{});
  CHECK(tracker.tiles().size() == edram_tile_count);
  CHECK(tracker.tile(0U).role == TileRole::kFree);
}

// =============================================================================
// 2. Xenos 32x32 Macro-Tile Texture Addressing, Format Table & Mip Layouts
// =============================================================================

TEST_CASE("Xenos 2D and 3D tiled addressing is 100% bijective across 1B/2B/4B/8B/16B blocks",
          "[gpu][tiling]") {
  // 2D macro-tile bijectivity & density proof:
  // For bpp=1 (1 KiB/tile) 4 macro-tiles fill 4 KiB; for bpp=2 (2 KiB/tile) 2 macro-tiles fill
  // 4 KiB; for bpp=4/8/16 a single 32x32 macro-tile fills 4/8/16 KiB with zero gaps.
  struct Case2D {
    std::uint32_t bpp;
    std::uint32_t width_blocks;
    std::uint32_t height_blocks;
  };
  constexpr std::array<Case2D, 5> cases_2d = {{
      {.bpp = 1U, .width_blocks = 128U, .height_blocks = 32U},
      {.bpp = 2U, .width_blocks = 64U, .height_blocks = 32U},
      {.bpp = 4U, .width_blocks = 32U, .height_blocks = 32U},
      {.bpp = 8U, .width_blocks = 32U, .height_blocks = 32U},
      {.bpp = 16U, .width_blocks = 32U, .height_blocks = 32U},
  }};

  for (const Case2D& c : cases_2d) {
    const auto log2_bpp = static_cast<std::uint32_t>(std::countr_zero(c.bpp));
    const std::uint32_t total_blocks = c.width_blocks * c.height_blocks;
    const std::uint32_t total_bytes = total_blocks * c.bpp;
    std::unordered_set<std::uint32_t> seen_offsets;
    seen_offsets.reserve(total_blocks);

    for (std::uint32_t y = 0U; y < c.height_blocks; ++y) {
      const std::uint32_t outer = TiledOffset2DOuter(y, c.width_blocks, log2_bpp);
      for (std::uint32_t x = 0U; x < c.width_blocks; ++x) {
        const std::uint32_t inner = TiledOffset2DInner(x, y, c.bpp, outer);
        const std::uint32_t direct = TiledOffset2D(x, y, c.width_blocks, c.bpp);
        REQUIRE(inner == direct);
        REQUIRE((direct % c.bpp) == 0U);
        REQUIRE(direct < total_bytes);
        REQUIRE(TiledBlockIndex2D(x, y, c.width_blocks, c.bpp) == (direct / c.bpp));
        seen_offsets.insert(direct);
      }
    }
    REQUIRE(seen_offsets.size() == total_blocks);
  }

  // Multi-macro-tile 2D surface (non-multiple-of-32 width=50 -> aligned to 64, height=40).
  {
    std::unordered_set<std::uint32_t> seen;
    for (std::uint32_t y = 0U; y < 40U; ++y) {
      for (std::uint32_t x = 0U; x < 50U; ++x) {
        seen.insert(TiledOffset2D(x, y, 50U, 4U));
      }
    }
    CHECK(seen.size() == 50U * 40U);
  }

  // 3D volume macro-tile (32x16x4) bijectivity & density across 1B/2B/4B/8B/16B blocks.
  struct Case3D {
    std::uint32_t bpp;
    std::uint32_t width_blocks;
    std::uint32_t height_blocks;
    std::uint32_t depth_slices;
  };
  constexpr std::array<Case3D, 5> cases_3d = {{
      {.bpp = 1U, .width_blocks = 64U, .height_blocks = 32U, .depth_slices = 8U},
      {.bpp = 2U, .width_blocks = 64U, .height_blocks = 32U, .depth_slices = 8U},
      {.bpp = 4U, .width_blocks = 64U, .height_blocks = 32U, .depth_slices = 8U},
      {.bpp = 8U, .width_blocks = 32U, .height_blocks = 32U, .depth_slices = 8U},
      {.bpp = 16U, .width_blocks = 32U, .height_blocks = 32U, .depth_slices = 8U},
  }};

  for (const Case3D& c : cases_3d) {
    const std::uint32_t total_blocks = c.width_blocks * c.height_blocks * c.depth_slices;
    const std::uint32_t total_bytes = total_blocks * c.bpp;
    std::unordered_set<std::uint32_t> seen;
    seen.reserve(total_blocks);

    for (std::uint32_t z = 0U; z < c.depth_slices; ++z) {
      for (std::uint32_t y = 0U; y < c.height_blocks; ++y) {
        for (std::uint32_t x = 0U; x < c.width_blocks; ++x) {
          const std::uint32_t off = TiledOffset3D(x, y, z, c.width_blocks, c.height_blocks, c.bpp);
          REQUIRE((off % c.bpp) == 0U);
          REQUIRE(off < total_bytes);
          REQUIRE(TiledBlockIndex3D(x, y, z, c.width_blocks, c.height_blocks, c.bpp) ==
                  (off / c.bpp));
          seen.insert(off);
        }
      }
    }
    REQUIRE(seen.size() == total_blocks);
  }

  // Guard edge cases: bpp == 0 and non-power-of-two 12B linear fallback (k_32_32_32_FLOAT).
  CHECK(TiledOffset2D(3U, 4U, 16U, 0U) == 0U);
  CHECK(TiledBlockIndex2D(3U, 4U, 16U, 0U) == 0U);
  CHECK(TiledOffset2DInner(3U, 4U, 0U, 0U) == 0U);
  CHECK(TiledOffset2DInner(3U, 4U, 12U, 0U) == 0U);
  CHECK(TiledOffset2D(3U, 4U, 16U, 12U) == ((4U * 16U) + 3U) * 12U);
  CHECK(TiledBlockIndex2D(3U, 4U, 16U, 12U) == (4U * 16U) + 3U);
  CHECK(TiledOffset3D(2U, 3U, 1U, 8U, 4U, 0U) == 0U);
  CHECK(TiledBlockIndex3D(2U, 3U, 1U, 8U, 4U, 0U) == 0U);
  CHECK(TiledOffset3D(2U, 3U, 1U, 8U, 4U, 12U) == ((((1U * 4U) + 3U) * 8U) + 2U) * 12U);
  CHECK(TiledBlockIndex3D(2U, 3U, 1U, 8U, 4U, 12U) == (((1U * 4U) + 3U) * 8U) + 2U);

  // Verify exact Xenos R500 3D LUT tiling bit layout (64x64x64 RGBA8 4B, proven 262,144/262,144
  // against retail Xbox 360 3D color-grading LUT):
  //   - x=1,y=0,z=0 -> 0x00004 (x[0] at bit 2)
  //   - x=0,y=1,z=0 -> 0x00010 (y[0] at bit 4)
  //   - x=0,y=0,z=1 -> 0x00400 (z[0] at bit 10)
  //   - x=0,y=0,z=2 -> 0x01000 (z[1] at bit 12)
  //   - x=0,y=8,z=0 -> 0x00880 (yz=1 -> bit 11 + bank_pipe 2 << 6)
  //   - x=0,y=0,z=4 -> 0x10880 (macro_outer=8 << 13 + yz=1 -> bit 11 + bank_pipe 2 << 6)
  //   - x=0,y=8,z=4 -> 0x10000 (macro_outer=8 << 13, yz = (1 ^ 1) = 0 -> no bit 11 or bank flip)
  CHECK(TiledOffset3D(1U, 0U, 0U, 64U, 64U, 4U) == 0x00004U);
  CHECK(TiledOffset3D(0U, 1U, 0U, 64U, 64U, 4U) == 0x00010U);
  CHECK(TiledOffset3D(0U, 0U, 1U, 64U, 64U, 4U) == 0x00400U);
  CHECK(TiledOffset3D(0U, 0U, 2U, 64U, 64U, 4U) == 0x01000U);
  CHECK(TiledOffset3D(0U, 8U, 0U, 64U, 64U, 4U) == 0x00880U);
  CHECK(TiledOffset3D(0U, 0U, 4U, 64U, 64U, 4U) == 0x10880U);
  CHECK(TiledOffset3D(0U, 8U, 4U, 64U, 64U, 4U) == 0x10000U);

  // Verify TextureUsesPreappliedIntegerExpAdjust (Diablo III 16_16_16_16 integer bloom):
  CHECK(TextureUsesPreappliedIntegerExpAdjust(/*is_block_compressed=*/false, TextureDimension::k2D,
                                              /*num_format=*/1U));
  CHECK(TextureUsesPreappliedIntegerExpAdjust(/*is_block_compressed=*/false, TextureDimension::k3D,
                                              /*num_format=*/1U));
  CHECK_FALSE(TextureUsesPreappliedIntegerExpAdjust(/*is_block_compressed=*/false,
                                                    TextureDimension::k2D, /*num_format=*/0U));
  CHECK(TextureUsesPreappliedIntegerExpAdjust(/*is_block_compressed=*/false, TextureDimension::k1D,
                                              /*num_format=*/1U));
  CHECK_FALSE(TextureUsesPreappliedIntegerExpAdjust(/*is_block_compressed=*/true,
                                                    TextureDimension::k2D, /*num_format=*/1U));
}

TEST_CASE("TextureFormatInfo covers all 64 Xenos formats and TextureMipLayout computes mip tails",
          "[gpu][tiling]") {
  // Verify all 64 6-bit TextureFormat entries [0x00..0x3F].
  for (std::uint32_t i = 0U; i < 64U; ++i) {
    const auto fmt = static_cast<TextureFormat>(i);
    const TextureFormatInfo& info = GetTextureFormatInfo(fmt);
    REQUIRE(info.format == fmt);
    REQUIRE_FALSE(info.name.empty());
    REQUIRE(info.block_width >= 1U);
    REQUIRE(info.block_height >= 1U);
    REQUIRE(info.bytes_per_block >= 1U);
  }

  // Spot-check critical hardware classifications.
  CHECK(GetTextureFormatInfo(TextureFormat::k_8_8_8_8).decode_mode == DecodeMode::kDirectCopy);
  CHECK(GetTextureFormatInfo(TextureFormat::k_8_8_8_8).log2_bytes_per_block() == 2U);
  CHECK(GetTextureFormatInfo(TextureFormat::k_DXT1).decode_mode == DecodeMode::kNativeBC);
  CHECK(GetTextureFormatInfo(TextureFormat::k_DXT1).block_width == 4U);
  CHECK(GetTextureFormatInfo(TextureFormat::k_DXT1).bytes_per_block == 8U);
  CHECK(GetTextureFormatInfo(TextureFormat::k_DXT5A).decode_mode == DecodeMode::kNativeBC);
  CHECK(GetTextureFormatInfo(TextureFormat::k_DXN).decode_mode == DecodeMode::kNativeBC);
  CHECK(GetTextureFormatInfo(TextureFormat::k_CTX1).decode_mode == DecodeMode::kComputeCtx1);
  CHECK(GetTextureFormatInfo(TextureFormat::k_DXT3A).decode_mode == DecodeMode::kComputeDxt3A);
  CHECK(GetTextureFormatInfo(TextureFormat::k_DXT3A_AS_1_1_1_1).decode_mode ==
        DecodeMode::kComputeDxt3AAs1111);
  CHECK(GetTextureFormatInfo(TextureFormat::k_24_8_FLOAT).is_depth);
  CHECK(GetTextureFormatInfo(TextureFormat::k_8_8_8_8_GAMMA_EDRAM).is_pwl_gamma);
  CHECK_FALSE(GetTextureFormatInfo(TextureFormat::k_32_32_32_FLOAT).supports_hardware_tiling());
  CHECK(GetTextureFormatInfo(TextureFormat::k_32_32_32_FLOAT).log2_bytes_per_block() == 0U);

  // Swizzle word decoding (0x688 = R=0, G=1, B=2, A=3 -> identity RGBA; 7 -> kZero fallback).
  const std::array<std::uint32_t, 2> swiz_words = {
      0x688U,
      (7U << 9U) | (5U << 6U) | (4U << 3U) | 2U,
  };
  const auto id_swiz = DecodeTextureSwizzle(swiz_words[0]);
  CHECK(id_swiz[0] == SwizzleChannel::kRed);
  CHECK(id_swiz[1] == SwizzleChannel::kGreen);
  CHECK(id_swiz[2] == SwizzleChannel::kBlue);
  CHECK(id_swiz[3] == SwizzleChannel::kAlpha);
  const auto custom_swiz = DecodeTextureSwizzle(swiz_words[1]);
  CHECK(custom_swiz[0] == SwizzleChannel::kBlue);
  CHECK(custom_swiz[1] == SwizzleChannel::kZero);
  CHECK(custom_swiz[2] == SwizzleChannel::kOne);
  CHECK(custom_swiz[3] == SwizzleChannel::kZero);

  // 256x256 RGBA8 tiled + packed mip-tail (9 levels: 256..1).
  const TextureMipLayout rgba_layout = CalculateTextureMipLayout(TextureLayoutDesc{
      .format = TextureFormat::k_8_8_8_8,
      .dimension = TextureDimension::k2D,
      .width = 256U,
      .height = 256U,
      .mip_levels = 9U,
      .tiled = true,
      .packed_mips = true,
  });
  REQUIRE(rgba_layout.mip_count == 9U);
  REQUIRE(rgba_layout.active_levels().size() == 9U);
  CHECK(rgba_layout.packed_mip_level == 4U);  // 16x16 starts packed tail
  CHECK(rgba_layout.base_level_bytes == 256U * 256U * 4U);
  CHECK(rgba_layout.levels[0].byte_offset == 0U);
  CHECK(rgba_layout.levels[1].byte_offset == 0U);  // Mip chain starts at mip_address + 0
  CHECK((rgba_layout.levels[2].byte_offset % texture_tile_page_alignment) == 0U);
  CHECK((rgba_layout.levels[3].byte_offset % texture_tile_page_alignment) == 0U);

  // Packed tail levels 4..8 share the SAME byte_offset and occupy non-overlapping coordinates!
  const std::uint32_t tail_off = rgba_layout.levels[4].byte_offset;
  std::set<std::pair<std::uint32_t, std::uint32_t>> tail_blocks;
  for (std::uint32_t lv = 4U; lv < 9U; ++lv) {
    const TextureMipLevelLayout& m = rgba_layout.levels[lv];
    REQUIRE(m.is_packed_tail);
    REQUIRE(m.byte_offset == tail_off);
    for (std::uint32_t by = 0U; by < m.height_blocks; ++by) {
      for (std::uint32_t bx = 0U; bx < m.width_blocks; ++bx) {
        const std::uint32_t px = m.packed_offset.x_blocks + bx;
        const std::uint32_t py = m.packed_offset.y_blocks + by;
        REQUIRE(px < texture_macro_tile_width);
        REQUIRE(py < texture_macro_tile_height);
        REQUIRE(tail_blocks.insert({px, py}).second);
      }
    }
  }
  CHECK(rgba_layout.total_bytes == rgba_layout.base_level_bytes + rgba_layout.mip_chain_bytes);

  // 256x256 DXT1 (4x4 BC1) packed mip-tail: verify ZERO block collisions for 16, 8, 4, 2, 1!
  const TextureMipLayout bc1_layout = CalculateTextureMipLayout(TextureLayoutDesc{
      .format = TextureFormat::k_DXT1,
      .dimension = TextureDimension::k2D,
      .width = 256U,
      .height = 256U,
      .mip_levels = 9U,
      .tiled = true,
      .packed_mips = true,
  });
  std::set<std::pair<std::uint32_t, std::uint32_t>> bc1_tail_blocks;
  for (std::uint32_t lv = 4U; lv < 9U; ++lv) {
    const TextureMipLevelLayout& m = bc1_layout.levels[lv];
    REQUIRE(m.is_packed_tail);
    for (std::uint32_t by = 0U; by < m.height_blocks; ++by) {
      for (std::uint32_t bx = 0U; bx < m.width_blocks; ++bx) {
        const std::uint32_t px = m.packed_offset.x_blocks + bx;
        const std::uint32_t py = m.packed_offset.y_blocks + by;
        REQUIRE(px < texture_macro_tile_width);
        REQUIRE(py < texture_macro_tile_height);
        REQUIRE(bc1_tail_blocks.insert({px, py}).second);
      }
    }
  }

  // Tall texture (128x256): Xenos starts packed tail when min(w, h) <= 16 (level 3 = 16x32)
  // and packs along the shorter X axis for tile_offset >= 4, then along Y for tile_offset < 4.
  const TextureMipLayout tall_layout = CalculateTextureMipLayout(TextureLayoutDesc{
      .format = TextureFormat::k_8_8_8_8,
      .dimension = TextureDimension::k2D,
      .width = 128U,
      .height = 256U,
      .mip_levels = 9U,
      .tiled = true,
      .packed_mips = true,
  });
  CHECK(tall_layout.packed_mip_level == 3U);
  CHECK(tall_layout.levels[3].packed_offset ==
        PackedMipBlockOffset{.x_blocks = 16U, .y_blocks = 0U, .z_slices = 0U});
  CHECK(tall_layout.levels[4].packed_offset ==
        PackedMipBlockOffset{.x_blocks = 8U, .y_blocks = 0U, .z_slices = 0U});
  CHECK(tall_layout.levels[5].packed_offset ==
        PackedMipBlockOffset{.x_blocks = 4U, .y_blocks = 0U, .z_slices = 0U});
  CHECK(tall_layout.levels[6].packed_offset ==
        PackedMipBlockOffset{.x_blocks = 0U, .y_blocks = 4U, .z_slices = 0U});
  CHECK(tall_layout.levels[7].packed_offset ==
        PackedMipBlockOffset{.x_blocks = 0U, .y_blocks = 2U, .z_slices = 0U});
  CHECK(tall_layout.levels[8].packed_offset ==
        PackedMipBlockOffset{.x_blocks = 0U, .y_blocks = 1U, .z_slices = 0U});

  // Retail-verified Xenos Level-0 and non-square packed mip tails (8x8, 16x16, 128x8, 32x128,
  // 128x32, 64x128, 256x32 DXT1/DXT2_3/DXT4_5).
  {
    const TextureMipLayout tex16 = CalculateTextureMipLayout(TextureLayoutDesc{
        .format = TextureFormat::k_DXT1,
        .dimension = TextureDimension::k2D,
        .width = 16U,
        .height = 16U,
        .mip_levels = 3U,
        .tiled = true,
        .packed_mips = true,
    });
    CHECK(tex16.packed_mip_level == 0U);
    CHECK(tex16.mip_chain_bytes == 0U);
    CHECK(tex16.base_level_bytes == 8192U);
    CHECK(tex16.levels[0].is_packed_tail);
    CHECK(tex16.levels[0].packed_offset ==
          PackedMipBlockOffset{.x_blocks = 4U, .y_blocks = 0U, .z_slices = 0U});
    CHECK(tex16.levels[1].packed_offset ==
          PackedMipBlockOffset{.x_blocks = 2U, .y_blocks = 0U, .z_slices = 0U});
    CHECK(tex16.levels[2].packed_offset ==
          PackedMipBlockOffset{.x_blocks = 1U, .y_blocks = 0U, .z_slices = 0U});

    const TextureMipLayout tex8 = CalculateTextureMipLayout(TextureLayoutDesc{
        .format = TextureFormat::k_DXT1,
        .dimension = TextureDimension::k2D,
        .width = 8U,
        .height = 8U,
        .mip_levels = 2U,
        .tiled = true,
        .packed_mips = true,
    });
    CHECK(tex8.packed_mip_level == 0U);
    CHECK(tex8.mip_chain_bytes == 0U);
    CHECK(tex8.levels[0].packed_offset ==
          PackedMipBlockOffset{.x_blocks = 4U, .y_blocks = 0U, .z_slices = 0U});
    CHECK(tex8.levels[1].packed_offset ==
          PackedMipBlockOffset{.x_blocks = 2U, .y_blocks = 0U, .z_slices = 0U});

    const TextureMipLayout wide128x8 = CalculateTextureMipLayout(TextureLayoutDesc{
        .format = TextureFormat::k_DXT1,
        .dimension = TextureDimension::k2D,
        .width = 128U,
        .height = 8U,
        .mip_levels = 2U,
        .tiled = true,
        .packed_mips = true,
    });
    CHECK(wide128x8.packed_mip_level == 0U);
    CHECK(wide128x8.mip_chain_bytes == 0U);
    CHECK(wide128x8.levels[0].packed_offset ==
          PackedMipBlockOffset{.x_blocks = 0U, .y_blocks = 4U, .z_slices = 0U});
    CHECK(wide128x8.levels[1].packed_offset ==
          PackedMipBlockOffset{.x_blocks = 0U, .y_blocks = 2U, .z_slices = 0U});

    const TextureMipLayout tall32x128 = CalculateTextureMipLayout(TextureLayoutDesc{
        .format = TextureFormat::k_DXT4_5,
        .dimension = TextureDimension::k2D,
        .width = 32U,
        .height = 128U,
        .mip_levels = 4U,
        .tiled = true,
        .packed_mips = true,
    });
    CHECK(tall32x128.packed_mip_level == 1U);
    CHECK_FALSE(tall32x128.levels[0].is_packed_tail);
    CHECK(tall32x128.levels[1].is_packed_tail);
    CHECK(tall32x128.levels[1].byte_offset == 0U);
    CHECK(tall32x128.levels[1].packed_offset ==
          PackedMipBlockOffset{.x_blocks = 4U, .y_blocks = 0U, .z_slices = 0U});
    CHECK(tall32x128.levels[2].packed_offset ==
          PackedMipBlockOffset{.x_blocks = 2U, .y_blocks = 0U, .z_slices = 0U});
    CHECK(tall32x128.levels[3].packed_offset ==
          PackedMipBlockOffset{.x_blocks = 1U, .y_blocks = 0U, .z_slices = 0U});

    const TextureMipLayout wide256x32 = CalculateTextureMipLayout(TextureLayoutDesc{
        .format = TextureFormat::k_DXT4_5,
        .dimension = TextureDimension::k2D,
        .width = 256U,
        .height = 32U,
        .mip_levels = 4U,
        .tiled = true,
        .packed_mips = true,
    });
    CHECK(wide256x32.packed_mip_level == 1U);
    CHECK(wide256x32.levels[1].byte_offset == 0U);
    CHECK(wide256x32.levels[1].packed_offset ==
          PackedMipBlockOffset{.x_blocks = 0U, .y_blocks = 4U, .z_slices = 0U});
    CHECK(wide256x32.levels[2].packed_offset ==
          PackedMipBlockOffset{.x_blocks = 0U, .y_blocks = 2U, .z_slices = 0U});
    CHECK(wide256x32.levels[3].packed_offset ==
          PackedMipBlockOffset{.x_blocks = 0U, .y_blocks = 1U, .z_slices = 0U});

    const TextureMipLayout tall64x128 = CalculateTextureMipLayout(TextureLayoutDesc{
        .format = TextureFormat::k_DXT1,
        .dimension = TextureDimension::k2D,
        .width = 64U,
        .height = 128U,
        .mip_levels = 5U,
        .tiled = true,
        .packed_mips = true,
    });
    CHECK(tall64x128.packed_mip_level == 2U);
    CHECK(tall64x128.levels[2].byte_offset == 8192U);
    CHECK(tall64x128.levels[2].packed_offset ==
          PackedMipBlockOffset{.x_blocks = 4U, .y_blocks = 0U, .z_slices = 0U});
    CHECK(tall64x128.levels[3].packed_offset ==
          PackedMipBlockOffset{.x_blocks = 2U, .y_blocks = 0U, .z_slices = 0U});
    CHECK(tall64x128.levels[4].packed_offset ==
          PackedMipBlockOffset{.x_blocks = 1U, .y_blocks = 0U, .z_slices = 0U});
  }

  // Unpacked mips, linear 2D (256-byte row pitch alignment), 1D, Cube, and 3D volume layouts.
  const TextureMipLayout linear_layout = CalculateTextureMipLayout(TextureLayoutDesc{
      .format = TextureFormat::k_8_8_8_8,
      .dimension = TextureDimension::k2D,
      .width = 30U,
      .height = 10U,
      .mip_levels = 2U,
      .tiled = false,
      .packed_mips = false,
      .pitch_override_blocks = 40U,
  });
  CHECK(linear_layout.packed_mip_level == texture_no_packed_mip);
  CHECK(linear_layout.levels[0].storage_width_blocks == 40U);
  CHECK(linear_layout.levels[0].row_pitch_bytes == 256U);  // 40*4=160 aligned up to 256
  CHECK(linear_layout.levels[0].byte_size == 2560U);

  const TextureMipLayout cube_layout = CalculateTextureMipLayout(TextureLayoutDesc{
      .format = TextureFormat::k_8_8_8_8,
      .dimension = TextureDimension::kCube,
      .width = 64U,
      .height = 64U,
      .mip_levels = 3U,
      .tiled = true,
      .packed_mips = false,
  });
  CHECK(cube_layout.levels[0].depth_slices == 6U);
  CHECK(cube_layout.levels[0].byte_size == cube_layout.levels[0].slice_pitch_bytes * 6U);

  const TextureMipLayout vol_layout = CalculateTextureMipLayout(TextureLayoutDesc{
      .format = TextureFormat::k_8_8_8_8,
      .dimension = TextureDimension::k3D,
      .width = 16U,
      .height = 16U,
      .depth = 32U,
      .mip_levels = 6U,
      .tiled = true,
      .packed_mips = true,
  });
  CHECK(vol_layout.packed_mip_level == 1U);  // 32 -> level 1 is 16
  CHECK(vol_layout.levels[0].storage_width_blocks == 32U);
  CHECK(vol_layout.levels[0].storage_height_blocks == 32U);
  CHECK(vol_layout.levels[0].storage_depth == 32U);
  CHECK(vol_layout.levels[1].is_packed_tail);
  CHECK(vol_layout.levels[1].packed_offset.z_slices == 16U);
  CHECK(vol_layout.levels[1].storage_depth == 32U);
  CHECK(vol_layout.levels[4].packed_offset.x_blocks == 2U);

  const TextureMipLayout tex1d_layout = CalculateTextureMipLayout(TextureLayoutDesc{
      .format = TextureFormat::k_32_FLOAT,
      .dimension = TextureDimension::k1D,
      .width = 64U,
      .height = 99U,  // Ignored for 1D
      .mip_levels = 3U,
      .tiled = true,
      .packed_mips = true,
  });
  CHECK(tex1d_layout.levels[0].height_texels == 1U);
  CHECK(tex1d_layout.packed_mip_level == texture_no_packed_mip);
}

// =============================================================================
// 3. Primitive Index Converter
// =============================================================================

TEST_CASE("PrimitiveProcessor converts TriangleFan, LineLoop, QuadList, QuadStrip & RectangleList",
          "[gpu][prim]") {
  CHECK(PrimitiveNeedsConversion(PrimitiveType::kTriangleFan));
  CHECK(PrimitiveNeedsConversion(PrimitiveType::kPolygon));
  CHECK(PrimitiveNeedsConversion(PrimitiveType::kLineLoop));
  CHECK(PrimitiveNeedsConversion(PrimitiveType::kQuadList));
  CHECK(PrimitiveNeedsConversion(PrimitiveType::kQuadStrip));
  CHECK(PrimitiveNeedsConversion(PrimitiveType::kRectangleList));
  CHECK_FALSE(PrimitiveNeedsConversion(PrimitiveType::kTriangleList));
  CHECK_FALSE(PrimitiveNeedsConversion(PrimitiveType::kTriangleStrip));
  CHECK_FALSE(PrimitiveNeedsConversion(PrimitiveType::kTrianglePatch));

  CHECK(ConvertedPrimitiveType(PrimitiveType::kTriangleFan) == PrimitiveType::kTriangleList);
  CHECK(ConvertedPrimitiveType(PrimitiveType::kLineLoop) == PrimitiveType::kLineList);
  CHECK(ConvertedPrimitiveType(PrimitiveType::k2DLineStrip) == PrimitiveType::kLineStrip);
  CHECK(ConvertedPrimitiveType(PrimitiveType::k2DTriStrip) == PrimitiveType::kTriangleStrip);

  std::vector<std::uint32_t> out;
  PrimitiveType dst = PrimitiveType::kNone;

  // 1. kTriangleFan (16-bit big-endian k8in16) with primitive restart separating two fans +
  //    a degenerate 2-vertex fan that must be skipped cleanly.
  {
    const std::array<std::uint16_t, 12> fan_src = {
        10U, 11U, 12U,     13U, 0xFFFFU,  // Fan 1: (10,11,12), (10,12,13)
        90U, 91U, 0xFFFFU,                // Degenerate 2-vert fan -> skipped
        20U, 21U, 22U,     23U,           // Fan 2: (20,21,22), (20,22,23)
    };
    const auto raw = PackRawIndices<std::uint16_t>(fan_src, Endian::k8in16);
    const PrimitiveConversionResult res = ConvertPrimitiveIndices(
        PrimitiveType::kTriangleFan, IndexFormat::kInt16, Endian::k8in16, raw,
        static_cast<std::uint32_t>(fan_src.size()), true, 0xFFFFFFFFU, out, &dst);
    CHECK(dst == PrimitiveType::kTriangleList);
    CHECK(res.converted);
    CHECK(res.primitive_count == 4U);
    CHECK(res.output_index_count == 12U);
    const std::vector<std::uint32_t> expected = {
        10U, 11U, 12U, 10U, 12U, 13U, 20U, 21U, 22U, 20U, 22U, 23U,
    };
    CHECK(out == expected);
  }

  // 2. kPolygon auto-indexed (5 vertices -> 3 triangles).
  {
    const PrimitiveConversionResult res =
        ConvertPrimitiveIndices(PrimitiveType::kPolygon, 5U, out, &dst, 100U);
    CHECK(dst == PrimitiveType::kTriangleList);
    CHECK(res.primitive_count == 3U);
    CHECK(out == std::vector<std::uint32_t>{100U, 101U, 102U, 100U, 102U, 103U, 100U, 103U, 104U});
  }

  // 3. kLineLoop (32-bit big-endian k8in32) with two loops + 1-vert degenerate loop.
  {
    const std::array<std::uint32_t, 9> loop_src = {
        1U, 2U,      3U, 0xDEADU,  // Loop 1: (1,2), (2,3), (3,1)
        9U, 0xDEADU,               // Single vertex -> skipped
        4U, 5U,      6U,           // Loop 2: (4,5), (5,6), (6,4)
    };
    const auto raw = PackRawIndices<std::uint32_t>(loop_src, Endian::k8in32);
    const PrimitiveConversionResult res = ConvertPrimitiveIndices(
        PrimitiveType::kLineLoop, IndexFormat::kInt32, Endian::k8in32, raw,
        static_cast<std::uint32_t>(loop_src.size()), true, 0xDEADU, out, &dst);
    CHECK(dst == PrimitiveType::kLineList);
    CHECK(res.converted);
    CHECK(res.primitive_count == 6U);
    const std::vector<std::uint32_t> expected = {
        1U, 2U, 2U, 3U, 3U, 1U, 4U, 5U, 5U, 6U, 6U, 4U,
    };
    CHECK(out == expected);
  }

  // 4. kQuadList with mid-quad primitive restart discarding incomplete quad.
  {
    const std::array<std::uint16_t, 11> quad_src = {
        0U,  1U,  2U,      3U,   // Quad 1 -> (0,1,2), (0,2,3)
        7U,  8U,  0xFFFFU,       // Incomplete -> discarded
        10U, 11U, 12U,     13U,  // Quad 2 -> (10,11,12), (10,12,13)
    };
    const auto raw = PackRawIndices<std::uint16_t>(quad_src, Endian::kNone);
    const PrimitiveConversionResult res = ConvertPrimitiveIndices(
        PrimitiveType::kQuadList, IndexFormat::kInt16, Endian::kNone, raw,
        static_cast<std::uint32_t>(quad_src.size()), true, 0xFFFFU, out, &dst);
    CHECK(dst == PrimitiveType::kTriangleList);
    CHECK(res.primitive_count == 4U);
    const std::vector<std::uint32_t> expected = {
        0U, 1U, 2U, 0U, 2U, 3U, 10U, 11U, 12U, 10U, 12U, 13U,
    };
    CHECK(out == expected);
  }

  // 5. kQuadStrip (auto-indexed 6 vertices -> 2 quads = 4 triangles + reset test).
  {
    const PrimitiveConversionResult res =
        ConvertPrimitiveIndices(PrimitiveType::kQuadStrip, 6U, out, &dst);
    CHECK(dst == PrimitiveType::kTriangleList);
    CHECK(res.primitive_count == 4U);
    CHECK(out == std::vector<std::uint32_t>{0U, 1U, 2U, 1U, 3U, 2U, 2U, 3U, 4U, 3U, 5U, 4U});

    const std::array<std::uint16_t, 7> strip_reset = {0U, 1U, 0xFFFFU, 2U, 3U, 4U, 5U};
    const auto raw = PackRawIndices<std::uint16_t>(strip_reset, Endian::kNone);
    const PrimitiveConversionResult res2 =
        ConvertPrimitiveIndices(PrimitiveType::kQuadStrip, IndexFormat::kInt16, Endian::kNone, raw,
                                7U, true, 0xFFFFU, out, &dst);
    CHECK(res2.primitive_count == 2U);
    CHECK(out == std::vector<std::uint32_t>{2U, 3U, 4U, 3U, 5U, 4U});
  }

  // 6. kRectangleList -> kTriangleList with exact 4th-vertex extrapolation v3 = v1 + v2 - v0!
  {
    const std::array<std::uint16_t, 9> rect_src = {
        0U,  1U,      2U,           // Rect 0
        99U, 0xFFFFU,               // Incomplete -> discarded
        3U,  4U,      5U, 0xFFFFU,  // Rect 1 (note max_src_index == 99 -> v3_base == 100)
    };
    const auto raw = PackRawIndices<std::uint16_t>(rect_src, Endian::k8in16);
    std::vector<RectListSynthesisRecord> records;
    const PrimitiveConversionResult res = ConvertPrimitiveIndices(
        PrimitiveType::kRectangleList, IndexFormat::kInt16, Endian::k8in16, raw,
        static_cast<std::uint32_t>(rect_src.size()), true, 0xFFFFU, out, &dst, &records);
    CHECK(dst == PrimitiveType::kTriangleList);
    CHECK(res.converted);
    CHECK(res.requires_rect_v3_expansion);
    CHECK(res.rect_v3_base_index == 100U);
    CHECK(res.primitive_count == 4U);
    REQUIRE(records.size() == 2U);
    CHECK(records[0] ==
          RectListSynthesisRecord{
              .v0_index = 0U, .v1_index = 1U, .v2_index = 2U, .synthesized_v3_index = 100U});
    CHECK(records[1] ==
          RectListSynthesisRecord{
              .v0_index = 3U, .v1_index = 4U, .v2_index = 5U, .synthesized_v3_index = 101U});
    CHECK(out == std::vector<std::uint32_t>{0U, 1U, 2U, 1U, 100U, 2U, 3U, 4U, 5U, 4U, 101U, 5U});

    // Auto-indexed 2D screen quad + sheared parallelogram vertex expansion proof.
    std::vector<RectListSynthesisRecord> auto_records;
    const PrimitiveConversionResult auto_res =
        ConvertPrimitiveIndices(PrimitiveType::k2DFillRectList, 6U, out, &dst, 0U, &auto_records);
    CHECK(auto_res.requires_rect_v3_expansion);
    CHECK(auto_res.rect_v3_base_index == 6U);
    REQUIRE(auto_records.size() == 2U);

    const std::array<Float4, 6> src_verts = {{
        {.x = 0.0F, .y = 0.0F, .z = 0.5F, .w = 1.0F},
        {.x = 1280.0F, .y = 0.0F, .z = 0.5F, .w = 1.0F},
        {.x = 0.0F, .y = 720.0F, .z = 0.5F, .w = 1.0F},
        // Sheared parallelogram: v0=(10,20), v1=(30,25), v2=(15,50) -> v3=(35,55)
        {.x = 10.0F, .y = 20.0F, .z = 0.25F, .w = 1.0F},
        {.x = 30.0F, .y = 25.0F, .z = 0.25F, .w = 1.0F},
        {.x = 15.0F, .y = 50.0F, .z = 0.75F, .w = 1.0F},
    }};
    std::vector<Float4> expanded;
    ExpandRectangleListVertices(src_verts, auto_records, expanded);
    REQUIRE(expanded.size() == 8U);
    CHECK(expanded[6] == Float4{.x = 1280.0F, .y = 720.0F, .z = 0.5F, .w = 1.0F});
    CHECK(expanded[7] == Float4{.x = 35.0F, .y = 55.0F, .z = 0.75F, .w = 1.0F});

    // OOB record guard in ExpandRectangleListVertices.
    const std::array<RectListSynthesisRecord, 1> bad_rec = {{
        {.v0_index = 99U, .v1_index = 1U, .v2_index = 2U, .synthesized_v3_index = 8U},
    }};
    ExpandRectangleListVertices(src_verts, bad_rec, expanded);
    CHECK(expanded.size() == 9U);
    CHECK(expanded[8] == Float4{});
  }
}

TEST_CASE("PrimitiveProcessor pass-through topologies, endian swap, restart remapping & guards",
          "[gpu][prim]") {
  std::vector<std::uint32_t> out;
  PrimitiveType dst = PrimitiveType::kNone;

  // TriangleStrip with custom reset index -> remapped to Metal's 0xFFFFFFFF.
  {
    const std::array<std::uint16_t, 9> strip = {0U, 1U, 2U, 3U, 0xABCDU, 4U, 5U, 6U, 7U};
    const auto raw = PackRawIndices<std::uint16_t>(strip, Endian::k8in16);
    const PrimitiveConversionResult res =
        ConvertPrimitiveIndices(PrimitiveType::kTriangleStrip, IndexFormat::kInt16, Endian::k8in16,
                                raw, 9U, true, 0xABCDU, out, &dst);
    CHECK(dst == PrimitiveType::kTriangleStrip);
    CHECK_FALSE(res.converted);
    CHECK(res.primitive_count == 4U);
    CHECK(out == std::vector<std::uint32_t>{0U, 1U, 2U, 3U, metal_primitive_restart_index_32, 4U,
                                            5U, 6U, 7U});
  }

  // LineStrip with custom 32-bit reset index & k16in32 endian swap.
  {
    const std::array<std::uint32_t, 6> strip = {10U, 11U, 12U, 0x5555U, 20U, 21U};
    const auto raw = PackRawIndices<std::uint32_t>(strip, Endian::k16in32);
    const PrimitiveConversionResult res =
        ConvertPrimitiveIndices(PrimitiveType::k2DLineStrip, IndexFormat::kInt32, Endian::k16in32,
                                raw, 6U, true, 0x5555U, out, &dst);
    CHECK(dst == PrimitiveType::kLineStrip);
    CHECK(res.converted);
    CHECK(res.primitive_count == 3U);
    CHECK(out ==
          std::vector<std::uint32_t>{10U, 11U, 12U, metal_primitive_restart_index_32, 20U, 21U});
  }

  // PointList, LineList, TriangleList with reset skipping incomplete primitives.
  {
    const std::array<std::uint16_t, 4> pts = {1U, 0xFFFFU, 2U, 3U};
    const auto raw_pts = PackRawIndices<std::uint16_t>(pts, Endian::kNone);
    CHECK(ConvertPrimitiveIndices(PrimitiveType::kPointList, IndexFormat::kInt16, Endian::kNone,
                                  raw_pts, 4U, true, 0xFFFFU, out, &dst)
              .primitive_count == 3U);
    CHECK(out == std::vector<std::uint32_t>{1U, 2U, 3U});

    const std::array<std::uint16_t, 5> lines = {0U, 0xFFFFU, 1U, 2U, 3U};
    const auto raw_lines = PackRawIndices<std::uint16_t>(lines, Endian::kNone);
    CHECK(ConvertPrimitiveIndices(PrimitiveType::kLineList, IndexFormat::kInt16, Endian::kNone,
                                  raw_lines, 5U, true, 0xFFFFU, out, &dst)
              .primitive_count == 1U);
    CHECK(out == std::vector<std::uint32_t>{1U, 2U});

    const std::array<std::uint16_t, 6> tris = {0U, 1U, 0xFFFFU, 2U, 3U, 4U};
    const auto raw_tris = PackRawIndices<std::uint16_t>(tris, Endian::kNone);
    CHECK(ConvertPrimitiveIndices(PrimitiveType::kTriangleWithWFlags, IndexFormat::kInt16,
                                  Endian::kNone, raw_tris, 6U, true, 0xFFFFU, out, &dst)
              .primitive_count == 1U);
    CHECK(dst == PrimitiveType::kTriangleList);
    CHECK(out == std::vector<std::uint32_t>{2U, 3U, 4U});
  }

  // Patch topologies pass through intact.
  {
    const std::array<std::uint32_t, 5> patch = {0U, 1U, 2U, 0xFFFFU, 3U};
    const auto raw = PackRawIndices<std::uint32_t>(patch, Endian::k8in32);
    CHECK(ConvertPrimitiveIndices(PrimitiveType::kQuadPatch, IndexFormat::kInt32, Endian::k8in32,
                                  raw, 5U, true, 0xFFFFU, out, &dst)
              .primitive_count == 1U);
    CHECK(dst == PrimitiveType::kQuadPatch);
    CHECK(out == std::vector<std::uint32_t>{0U, 1U, 2U, 3U});

    CHECK(ConvertPrimitiveIndices(PrimitiveType::kLinePatch, 4U, out, &dst).primitive_count == 2U);
    CHECK(ConvertPrimitiveIndices(PrimitiveType::kTrianglePatch, 6U, out, &dst).primitive_count ==
          2U);
  }

  // Truncated raw_indices buffer, kNone, zero count, and nullptr out_dst_type safety.
  {
    const std::array<std::uint16_t, 2> short_buf = {7U, 8U};
    const auto raw = PackRawIndices<std::uint16_t>(short_buf, Endian::kNone);
    const PrimitiveConversionResult trunc =
        ConvertPrimitiveIndices(PrimitiveType::kLineList, IndexFormat::kInt16, Endian::kNone, raw,
                                100U, false, 0U, out, nullptr);
    CHECK(trunc.primitive_count == 1U);
    CHECK(out == std::vector<std::uint32_t>{7U, 8U});

    const PrimitiveConversionResult empty =
        ConvertPrimitiveIndices(PrimitiveType::kNone, 10U, out, &dst);
    CHECK(empty.output_index_count == 0U);
    CHECK(dst == PrimitiveType::kNone);
    CHECK(out.empty());
  }
}

TEST_CASE(
    "Sprint 5 Bink FMV & 3D LUT texture layout: 256B linear row pitch on 640x360 k_8/k_8_8, "
    "YUY2/UYVY 2x1 macro-pixels, and 3D volume tiling",
    "[gpu][common][sprint5]") {
  // 1. 720p Bink chroma plane (640x360 linear k_8): logical width = 640 blocks, but Xenos 256B
  //    linear pitch aligns row_pitch_bytes to 768 B (768 blocks != 640!).
  {
    const TextureMipLayout chroma_y = CalculateTextureMipLayout(TextureLayoutDesc{
        .format = TextureFormat::k_8,
        .dimension = TextureDimension::k2D,
        .width = 640U,
        .height = 360U,
        .tiled = false,
    });
    REQUIRE(chroma_y.mip_count == 1U);
    CHECK(chroma_y.levels[0].width_blocks == 640U);
    CHECK(chroma_y.levels[0].storage_width_blocks == 640U);
    CHECK(chroma_y.levels[0].row_pitch_bytes == 768U);
    CHECK((1U * chroma_y.levels[0].row_pitch_bytes + 1U) == 769U);

    // Interleaved Cb/Cr plane (640x360 linear k_8_8, 2 B/texel): 640*2 = 1280 B (256B-aligned),
    // while 360p Bink chroma (320x180 linear k_8_8): 320*2 = 640 B -> aligns to 768 B (384 blocks)!
    const TextureMipLayout uv_360p = CalculateTextureMipLayout(TextureLayoutDesc{
        .format = TextureFormat::k_8_8,
        .dimension = TextureDimension::k2D,
        .width = 320U,
        .height = 180U,
        .tiled = false,
    });
    REQUIRE(uv_360p.mip_count == 1U);
    CHECK(uv_360p.levels[0].storage_width_blocks == 320U);
    CHECK(uv_360p.levels[0].row_pitch_bytes == 768U);
    const TextureFormatInfo fi88 = GetTextureFormatInfo(TextureFormat::k_8_8);
    CHECK((uv_360p.levels[0].row_pitch_bytes / fi88.bytes_per_block) == 384U);
  }

  // 2. Packed 4:2:2 YUY2 (`k_Cr_Y1_Cb_Y0_REP`) and UYVY (`k_Y1_Cr_Y0_Cb_REP`) 2x1 macro-pixels:
  //    block_width = 2, block_height = 1, bytes_per_block = 4.
  for (const TextureFormat fmt :
       {TextureFormat::k_Cr_Y1_Cb_Y0_REP, TextureFormat::k_Y1_Cr_Y0_Cb_REP}) {
    const TextureFormatInfo fi = GetTextureFormatInfo(fmt);
    CHECK(fi.decode_mode == DecodeMode::kComputeConvert);
    CHECK(fi.block_width == 2U);
    CHECK(fi.block_height == 1U);
    CHECK(fi.bytes_per_block == 4U);

    // 960x540 linear YUY2 video: 480 macro-blocks * 4 B = 1920 B -> 256B-aligned to 2048 B
    // (512 macro-blocks guest_pitch_blocks vs 480 storage_width_blocks!).
    const TextureMipLayout yuy2 = CalculateTextureMipLayout(TextureLayoutDesc{
        .format = fmt,
        .dimension = TextureDimension::k2D,
        .width = 960U,
        .height = 540U,
        .tiled = false,
    });
    REQUIRE(yuy2.mip_count == 1U);
    CHECK(yuy2.levels[0].width_blocks == 480U);
    CHECK(yuy2.levels[0].storage_width_blocks == 480U);
    CHECK(yuy2.levels[0].row_pitch_bytes == 2048U);
    CHECK((yuy2.levels[0].row_pitch_bytes / fi.bytes_per_block) == 512U);
  }

  // 3. Tiled sub-surface override (`pitch_override_blocks` > width) and 16x16x16 3D LUT layout.
  {
    const TextureMipLayout tiled_sub = CalculateTextureMipLayout(TextureLayoutDesc{
        .format = TextureFormat::k_8_8_8_8,
        .dimension = TextureDimension::k2D,
        .width = 640U,
        .height = 360U,
        .tiled = true,
        .pitch_override_blocks = 1280U,
    });
    REQUIRE(tiled_sub.mip_count == 1U);
    CHECK(tiled_sub.levels[0].storage_width_blocks == 1280U);

    const TextureMipLayout lut3d = CalculateTextureMipLayout(TextureLayoutDesc{
        .format = TextureFormat::k_8_8_8_8,
        .dimension = TextureDimension::k3D,
        .width = 16U,
        .height = 16U,
        .depth = 16U,
        .tiled = true,
    });
    REQUIRE(lut3d.mip_count == 1U);
    CHECK(lut3d.levels[0].storage_depth >= 16U);
  }
}

TEST_CASE("Sprint 8: Dual-Source SRC1 BlendFactor helpers & kDualSourceMrtConflict escalation",
          "[gpu][edram][common][sprint8]") {
  CHECK_FALSE(IsDualSourceBlendFactor(BlendFactor::kZero));
  CHECK_FALSE(IsDualSourceBlendFactor(BlendFactor::kSrcAlphaSaturate));
  CHECK(IsDualSourceBlendFactor(BlendFactor::kSrc1Color));
  CHECK(IsDualSourceBlendFactor(BlendFactor::kOneMinusSrc1Color));
  CHECK(IsDualSourceBlendFactor(BlendFactor::kSrc1Alpha));
  CHECK(IsDualSourceBlendFactor(BlendFactor::kOneMinusSrc1Alpha));

  RbBlendControl bc{};
  bc.set_color_src_blend(BlendFactor::kOne);
  bc.set_color_dest_blend(BlendFactor::kZero);
  bc.set_alpha_src_blend(BlendFactor::kOne);
  bc.set_alpha_dest_blend(BlendFactor::kZero);
  CHECK_FALSE(bc.UsesDualSourceBlend());

  bc.set_color_dest_blend(BlendFactor::kSrc1Color);
  CHECK(bc.UsesDualSourceBlend());

  bc.set_color_dest_blend(BlendFactor::kZero);
  bc.set_alpha_src_blend(BlendFactor::kOneMinusSrc1Alpha);
  CHECK(bc.UsesDualSourceBlend());

  EdramTileTracker tracker;
  EdramPassDesc pass{};
  pass.color_targets[0] = MakeColorSurface(0U, 1280U, 720U, ColorRenderTargetFormat::k_8_8_8_8);
  EdramEscalationReason reason = EdramEscalationReason::kNone;
  CHECK(tracker.SelectRenderPassEdramTier(pass, &reason) == EdramTier::kTierA_NativeTBDR);
  CHECK(reason == EdramEscalationReason::kNone);

  pass.has_dual_source_mrt_conflict = true;
  CHECK(tracker.SelectRenderPassEdramTier(pass, &reason) == EdramTier::kTierB_BitExactROV);
  CHECK(HasEscalationReason(reason, EdramEscalationReason::kDualSourceMrtConflict));
}

TEST_CASE("S7-GPU-01: 16-bit index FetchGuestIndex16 & ConvertPrimitiveIndices halfword swap",
          "[gpu][prim][s7]") {
  // Raw 8-byte guest memory buffer representing two 32-bit words:
  //   word 0 (bytes 0..3): {0x01, 0x02, 0x03, 0x04} -> LE u32 = 0x04030201
  //   word 1 (bytes 4..7): {0x05, 0x06, 0x07, 0x08} -> LE u32 = 0x08070605
  // Under each Xenos Endian mode (no round-trip helper; anchored to raw guest RAM bytes):
  //   kNone   : hw0=0x0201, hw1=0x0403, hw2=0x0605, hw3=0x0807
  //   k8in16  : hw0=0x0102, hw1=0x0304, hw2=0x0506, hw3=0x0708
  //   k8in32  : swap32(word0)=0x01020304 -> hw0=0x0304, hw1=0x0102;
  //             swap32(word1)=0x05060708 -> hw2=0x0708, hw3=0x0506
  //   k16in32 : swap16in32(word0)=0x02010403 -> hw0=0x0403, hw1=0x0201;
  //             swap16in32(word1)=0x06050807 -> hw2=0x0807, hw3=0x0605
  const std::array<std::uint8_t, 8U> raw_mem = {0x01U, 0x02U, 0x03U, 0x04U,
                                                0x05U, 0x06U, 0x07U, 0x08U};
  const std::array<std::uint32_t, 2U> raw_words = {0x04030201U, 0x08070605U};

  // 1. 4-byte aligned base_phys_addr = 0 across all 4 Endian modes.
  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 0U, 0U, Endian::kNone) == 0x0201U);
  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 0U, 1U, Endian::kNone) == 0x0403U);
  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 0U, 2U, Endian::kNone) == 0x0605U);
  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 0U, 3U, Endian::kNone) == 0x0807U);

  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 0U, 0U, Endian::k8in16) == 0x0102U);
  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 0U, 1U, Endian::k8in16) == 0x0304U);
  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 0U, 2U, Endian::k8in16) == 0x0506U);
  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 0U, 3U, Endian::k8in16) == 0x0708U);

  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 0U, 0U, Endian::k8in32) == 0x0304U);
  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 0U, 1U, Endian::k8in32) == 0x0102U);
  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 0U, 2U, Endian::k8in32) == 0x0708U);
  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 0U, 3U, Endian::k8in32) == 0x0506U);

  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 0U, 0U, Endian::k16in32) == 0x0403U);
  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 0U, 1U, Endian::k16in32) == 0x0201U);
  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 0U, 2U, Endian::k16in32) == 0x0807U);
  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 0U, 3U, Endian::k16in32) == 0x0605U);

  // 2. 2-byte aligned base_phys_addr = 2 (phys_addr & 3 == 2):
  //    index 0 sits at halfword 1 -> under k8in32/k16in32 XORs to halfword 0 (word 0 low half)!
  //    index 1 sits at halfword 2 -> under k8in32/k16in32 XORs to halfword 3 (word 1 high half)!
  //    index 2 sits at halfword 3 -> under k8in32/k16in32 XORs to halfword 2 (word 1 low half)!
  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 2U, 0U, Endian::k8in32) == 0x0102U);
  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 2U, 1U, Endian::k8in32) == 0x0708U);
  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 2U, 2U, Endian::k8in32) == 0x0506U);

  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 2U, 0U, Endian::k16in32) == 0x0201U);
  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 2U, 1U, Endian::k16in32) == 0x0807U);
  CHECK(FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 2U, 2U, Endian::k16in32) == 0x0605U);

  // 3. FetchIndex16FromWords matches FetchGuestIndex16 for inline PM4 words.
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    CHECK(FetchIndex16FromWords(raw_words, i, Endian::kNone) ==
          FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 0U, i, Endian::kNone));
    CHECK(FetchIndex16FromWords(raw_words, i, Endian::k8in16) ==
          FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 0U, i, Endian::k8in16));
    CHECK(FetchIndex16FromWords(raw_words, i, Endian::k8in32) ==
          FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 0U, i, Endian::k8in32));
    CHECK(FetchIndex16FromWords(raw_words, i, Endian::k16in32) ==
          FetchGuestIndex16(raw_mem.data(), raw_mem.size(), 0U, i, Endian::k16in32));
  }

  // 4. ConvertPrimitiveIndices on a 2-byte-aligned TriangleFan with k8in32 & k16in32.
  std::vector<std::uint32_t> out;
  PrimitiveType dst = PrimitiveType::kNone;
  const PrimitiveConversionResult r_8in32 = ConvertPrimitiveIndices(
      PrimitiveType::kTriangleFan, IndexFormat::kInt16, Endian::k8in32, raw_mem, 3U, false, 0xFFFFU,
      out, &dst, nullptr, /*base_byte_offset=*/2U);
  REQUIRE(dst == PrimitiveType::kTriangleList);
  REQUIRE(r_8in32.output_index_count == 3U);
  REQUIRE(out == std::vector<std::uint32_t>{0x0102U, 0x0708U, 0x0506U});

  const PrimitiveConversionResult r_16in32 = ConvertPrimitiveIndices(
      PrimitiveType::kTriangleFan, IndexFormat::kInt16, Endian::k16in32, raw_mem, 3U, false,
      0xFFFFU, out, &dst, nullptr, /*base_byte_offset=*/2U);
  REQUIRE(r_16in32.output_index_count == 3U);
  REQUIRE(out == std::vector<std::uint32_t>{0x0201U, 0x0807U, 0x0605U});
}

TEST_CASE("S7-GPU-05: 3D packed mip-tail collision-free bijection & in-bounds storage sizing",
          "[gpu][tiling][s7]") {
  struct VolCase {
    std::uint32_t w;
    std::uint32_t h;
    std::uint32_t d;
    TextureFormat fmt;
  };
  const std::array<VolCase, 4U> cases = {{
      {.w = 16U, .h = 16U, .d = 32U, .fmt = TextureFormat::k_8_8_8_8},
      {.w = 4U, .h = 4U, .d = 64U, .fmt = TextureFormat::k_8_8_8_8},
      {.w = 64U, .h = 64U, .d = 64U, .fmt = TextureFormat::k_8_8_8_8},
      {.w = 32U, .h = 16U, .d = 16U, .fmt = TextureFormat::k_DXT1},
  }};

  for (const auto& c : cases) {
    const TextureFormatInfo& info = GetTextureFormatInfo(c.fmt);
    const TextureMipLayout layout = CalculateTextureMipLayout(TextureLayoutDesc{
        .format = c.fmt,
        .dimension = TextureDimension::k3D,
        .width = c.w,
        .height = c.h,
        .depth = c.d,
        .mip_levels = 8U,
        .tiled = true,
        .packed_mips = true,
    });
    REQUIRE(layout.packed_mip_level != texture_no_packed_mip);
    REQUIRE(layout.packed_mip_level < layout.mip_count);

    std::unordered_set<std::uint32_t> seen_offsets;
    std::size_t total_packed_blocks = 0U;
    const auto& tail_lv = layout.levels[layout.packed_mip_level];
    for (std::uint32_t level = layout.packed_mip_level; level < layout.mip_count; ++level) {
      const auto& lv = layout.levels[level];
      REQUIRE(lv.is_packed_tail);
      CHECK(lv.byte_offset == tail_lv.byte_offset);
      CHECK(lv.byte_size == tail_lv.byte_size);
      CHECK(lv.storage_width_blocks == tail_lv.storage_width_blocks);
      CHECK(lv.storage_height_blocks == tail_lv.storage_height_blocks);
      CHECK(lv.storage_depth == tail_lv.storage_depth);

      for (std::uint32_t z = 0U; z < lv.depth_slices; ++z) {
        const std::uint32_t gz = z + lv.packed_offset.z_slices;
        REQUIRE(gz < lv.storage_depth);
        for (std::uint32_t y = 0U; y < lv.height_blocks; ++y) {
          const std::uint32_t gy = y + lv.packed_offset.y_blocks;
          REQUIRE(gy < lv.storage_height_blocks);
          for (std::uint32_t x = 0U; x < lv.width_blocks; ++x) {
            const std::uint32_t gx = x + lv.packed_offset.x_blocks;
            REQUIRE(gx < lv.storage_width_blocks);
            const std::uint32_t byte_off =
                TiledOffset3D(gx, gy, gz, lv.storage_width_blocks, lv.storage_height_blocks,
                              info.bytes_per_block);
            REQUIRE(byte_off + info.bytes_per_block <= lv.byte_size);
            REQUIRE(seen_offsets.insert(byte_off).second);
            ++total_packed_blocks;
          }
        }
      }
    }
    CHECK(seen_offsets.size() == total_packed_blocks);
    CHECK(total_packed_blocks > 0U);
  }
}

TEST_CASE("Sprint 11: Long-tail Xenos texture DecodeModes & 32-bit index endianness variants",
          "[gpu][tiling][prim][sprint11]") {
  // 1. 1-bit monochrome & 16-bit packed formats MUST use kComputeConvert (never broken raw byte
  //    kDirectCopy into 4-byte/texel RGBA8Unorm).
  const std::array<TextureFormat, 5U> convert_fmts = {
      TextureFormat::k_1_REVERSE, TextureFormat::k_1,       TextureFormat::k_1_5_5_5,
      TextureFormat::k_5_6_5,     TextureFormat::k_4_4_4_4,
  };
  for (const TextureFormat fmt : convert_fmts) {
    CHECK(GetTextureFormatInfo(fmt).decode_mode == DecodeMode::kComputeConvert);
  }
  const TextureFormatInfo& fmt_1rev = GetTextureFormatInfo(TextureFormat::k_1_REVERSE);
  CHECK(fmt_1rev.block_width == 8U);
  CHECK(fmt_1rev.block_height == 1U);
  CHECK(fmt_1rev.bytes_per_block == 1U);
  const TextureMipLayout layout_1rev = CalculateTextureMipLayout(TextureLayoutDesc{
      .format = TextureFormat::k_1_REVERSE,
      .dimension = TextureDimension::k2D,
      .width = 20U,
      .height = 4U,
      .depth = 1U,
      .mip_levels = 1U,
      .tiled = false,
      .packed_mips = false,
  });
  CHECK(layout_1rev.levels[0].width_blocks == 3U);
  CHECK(layout_1rev.levels[0].height_blocks == 4U);

  // 2. FetchGuestIndex32 & ConvertPrimitiveIndices across all 4 VGT_DMA_SIZE 32-bit swap modes.
  const std::array<std::uint32_t, 4U> logical_quad = {0x00010203U, 0x04050607U, 0x08090A0BU,
                                                      0x0C0D0E0FU};
  const std::array<Endian, 4U> endians = {Endian::kNone, Endian::k8in16, Endian::k8in32,
                                          Endian::k16in32};
  for (const Endian endian : endians) {
    std::array<std::uint32_t, 4U> raw_words{};
    for (std::size_t i = 0U; i < logical_quad.size(); ++i) {
      raw_words[i] = GpuEndianSwap32(logical_quad[i], endian);
    }
    const auto raw_bytes = std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(raw_words.data()), raw_words.size() * 4U);

    for (std::uint32_t i = 0U; i < 4U; ++i) {
      CHECK(FetchGuestIndex32(raw_bytes.data(), raw_bytes.size(), 0U, i, endian) ==
            logical_quad[i]);
    }
    // Out-of-bounds read safely returns 0 without UB.
    CHECK(FetchGuestIndex32(raw_bytes.data(), raw_bytes.size(), 0U, 4U, endian) == 0U);
    CHECK(FetchGuestIndex32(nullptr, 16U, 0U, 0U, endian) == 0U);

    std::vector<std::uint32_t> out_idx;
    PrimitiveType dst_type = PrimitiveType::kNone;
    const PrimitiveConversionResult res = ConvertPrimitiveIndices(
        PrimitiveType::kQuadList, IndexFormat::kInt32, endian, raw_bytes, 4U,
        /*reset_enabled=*/false, /*reset_index=*/0xFFFFFFFFU, out_idx, &dst_type);
    CHECK(dst_type == PrimitiveType::kTriangleList);
    CHECK(res.output_index_count == 6U);
    REQUIRE(out_idx.size() == 6U);
    CHECK(out_idx[0] == logical_quad[0]);
    CHECK(out_idx[1] == logical_quad[1]);
    CHECK(out_idx[2] == logical_quad[2]);
    CHECK(out_idx[3] == logical_quad[0]);
    CHECK(out_idx[4] == logical_quad[2]);
    CHECK(out_idx[5] == logical_quad[3]);
  }
}

TEST_CASE("Sprint #11: 3D tiled 32-row storage alignment, packed mip offsets, and AS_16 FormatId",
          "[gpu][tiling][edram]") {
  // 1. Retail 16x16x16 RGBA8 3D color-grading LUT with packed_mips=1:
  //    Xenos 3D macro-tiles pair two 32x16x4 halves per 32-row Y band -> storage height aligns to
  //    32 blocks, and tiny packed mips (< 4 blocks) on non-Z-dominant volumes land at y = mip*4.
  const TextureMipLayout lut = CalculateTextureMipLayout(TextureLayoutDesc{
      .format = TextureFormat::k_8_8_8_8,
      .dimension = TextureDimension::k3D,
      .width = 16U,
      .height = 16U,
      .depth = 16U,
      .mip_levels = 5U,
      .tiled = true,
      .packed_mips = true,
  });
  REQUIRE(lut.mip_count == 5U);
  CHECK(lut.packed_mip_level == 0U);
  CHECK(lut.levels[0].storage_width_blocks == 32U);
  CHECK(lut.levels[0].storage_height_blocks == 32U);
  CHECK(lut.levels[0].storage_depth == 16U);
  CHECK(lut.levels[0].byte_size == 65536U);
  CHECK(lut.levels[0].packed_offset == PackedMipBlockOffset{16U, 0U, 0U});
  CHECK(lut.levels[1].packed_offset == PackedMipBlockOffset{8U, 0U, 0U});
  CHECK(lut.levels[2].packed_offset == PackedMipBlockOffset{4U, 0U, 0U});
  CHECK(lut.levels[3].packed_offset == PackedMipBlockOffset{0U, 8U, 0U});
  CHECK(lut.levels[4].packed_offset == PackedMipBlockOffset{0U, 4U, 0U});

  // Verify every voxel across all 5 levels maps bijectively inside the 64 KiB volume footprint.
  std::unordered_set<std::uint32_t> offsets;
  offsets.reserve(4680U);
  for (std::uint32_t level = 0U; level < lut.mip_count; ++level) {
    const auto& lv = lut.levels[level];
    for (std::uint32_t z = 0U; z < lv.depth_slices; ++z) {
      for (std::uint32_t y = 0U; y < lv.height_blocks; ++y) {
        for (std::uint32_t x = 0U; x < lv.width_blocks; ++x) {
          const std::uint32_t off = TiledOffset3D(
              x + lv.packed_offset.x_blocks, y + lv.packed_offset.y_blocks,
              z + lv.packed_offset.z_slices, lv.storage_width_blocks, lv.storage_height_blocks, 4U);
          REQUIRE(off < 65536U);
          REQUIRE((off & 3U) == 0U);
          REQUIRE(offsets.insert(off).second);
        }
      }
    }
  }
  CHECK(offsets.size() ==
        (16U * 16U * 16U) + (8U * 8U * 8U) + (4U * 4U * 4U) + (2U * 2U * 2U) + 1U);

  // 2. Canonical 32-bpp eDRAM FormatId(): k_2_10_10_10_AS_16 / k_2_10_10_10_FLOAT_AS_16 are
  //    bit-identical in 10 MiB eDRAM to k_2_10_10_10 / k_2_10_10_10_FLOAT and must not spuriously
  //    escalate EdramTileTracker on cross-pass reinterpretation.
  const EdramSurfaceDesc s_10 =
      MakeColorSurface(0U, 1280U, 720U, ColorRenderTargetFormat::k_2_10_10_10);
  const EdramSurfaceDesc s_10_as16 =
      MakeColorSurface(0U, 1280U, 720U, ColorRenderTargetFormat::k_2_10_10_10_AS_16_16_16_16);
  const EdramSurfaceDesc s_7e3 =
      MakeColorSurface(0U, 1280U, 720U, ColorRenderTargetFormat::k_2_10_10_10_FLOAT);
  const EdramSurfaceDesc s_7e3_as16 =
      MakeColorSurface(0U, 1280U, 720U, ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16);
  CHECK(s_10.FormatId() == s_10_as16.FormatId());
  CHECK(s_7e3.FormatId() == s_7e3_as16.FormatId());
  CHECK(s_10.FormatId() != s_7e3.FormatId());
}

TEST_CASE(
    "Sprint #13 P0-GPU-05: Format-aware UnpackEdramClearColor across RB_COLOR_CLEAR + "
    "RB_COLOR_CLEAR_HI",
    "[gpu][common][edram][sprint13]") {
  // 1. k_8_8_8_8
  {
    const auto c = UnpackEdramClearColor(ColorRenderTargetFormat::k_8_8_8_8, 0xFF804020U, 0U);
    CHECK(c[0] == Catch::Approx(32.0F / 255.0F).margin(1e-5F));
    CHECK(c[1] == Catch::Approx(64.0F / 255.0F).margin(1e-5F));
    CHECK(c[2] == Catch::Approx(128.0F / 255.0F).margin(1e-5F));
    CHECK(c[3] == Catch::Approx(1.0F).margin(1e-5F));
  }

  // 2. k_8_8_8_8_GAMMA (PWL gamma -> linear on RGB, linear alpha)
  {
    // PWL gamma 0.75 (~191/255) -> linear 0.5; gamma 0.25 (~64/255) -> linear ~0.0625.
    const std::uint32_t raw = (191U << 0U) | (64U << 8U) | (255U << 16U) | (128U << 24U);
    const auto c = UnpackEdramClearColor(ColorRenderTargetFormat::k_8_8_8_8_GAMMA, raw, 0U);
    CHECK(c[0] == Catch::Approx(PwlGammaToLinear(191.0F / 255.0F)).margin(1e-5F));
    CHECK(c[1] == Catch::Approx(PwlGammaToLinear(64.0F / 255.0F)).margin(1e-5F));
    CHECK(c[2] == Catch::Approx(1.0F).margin(1e-5F));
    CHECK(c[3] == Catch::Approx(128.0F / 255.0F).margin(1e-5F));
  }

  // 3. k_2_10_10_10_FLOAT (7e3 HDR) & k_2_10_10_10_FLOAT_AS_16_16_16_16
  {
    const std::uint32_t packed = Pack7e3Rgb10A2(Float4{4.0F, 0.5F, 16.0F, 1.0F});
    const auto c1 = UnpackEdramClearColor(ColorRenderTargetFormat::k_2_10_10_10_FLOAT, packed, 0U);
    const auto c2 = UnpackEdramClearColor(
        ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16, packed, 0U);
    CHECK(c1[0] == Catch::Approx(4.0F).margin(1e-4F));
    CHECK(c1[1] == Catch::Approx(0.5F).margin(1e-4F));
    CHECK(c1[2] == Catch::Approx(16.0F).margin(1e-4F));
    CHECK(c1[3] == Catch::Approx(1.0F).margin(1e-4F));
    CHECK(c1 == c2);
  }

  // 4. k_16_16_16_16_FLOAT (uses BOTH RB_COLOR_CLEAR and RB_COLOR_CLEAR_HI!)
  {
    // IEEE binary16: 1.5 = 0x3E00, -2.0 = 0xC000, 0.25 = 0x3400, 8.0 = 0x4800
    const std::uint32_t lo = 0x3E00U | (0xC000U << 16U);
    const std::uint32_t hi = 0x3400U | (0x4800U << 16U);
    const auto c = UnpackEdramClearColor(ColorRenderTargetFormat::k_16_16_16_16_FLOAT, lo, hi);
    CHECK(c[0] == Catch::Approx(1.5F).margin(1e-5F));
    CHECK(c[1] == Catch::Approx(-2.0F).margin(1e-5F));
    CHECK(c[2] == Catch::Approx(0.25F).margin(1e-5F));
    CHECK(c[3] == Catch::Approx(8.0F).margin(1e-5F));
  }

  // 5. k_16_16_16_16 EXPAND [-32, +32] (uses BOTH lo and hi!)
  {
    const auto r = static_cast<std::uint16_t>(FloatToExpand16(16.0F));
    const auto g = static_cast<std::uint16_t>(FloatToExpand16(-8.0F));
    const auto b = static_cast<std::uint16_t>(FloatToExpand16(32.0F));
    const auto a = static_cast<std::uint16_t>(FloatToExpand16(-32.0F));
    const std::uint32_t lo = static_cast<std::uint32_t>(r) | (static_cast<std::uint32_t>(g) << 16U);
    const std::uint32_t hi = static_cast<std::uint32_t>(b) | (static_cast<std::uint32_t>(a) << 16U);
    const auto c = UnpackEdramClearColor(ColorRenderTargetFormat::k_16_16_16_16, lo, hi);
    CHECK(c[0] == Catch::Approx(16.0F).margin(1e-2F));
    CHECK(c[1] == Catch::Approx(-8.0F).margin(1e-2F));
    CHECK(c[2] == Catch::Approx(32.0F).margin(1e-2F));
    CHECK(c[3] == Catch::Approx(-32.0F).margin(1e-2F));
  }

  // 6. k_32_FLOAT & k_32_32_FLOAT
  {
    const std::uint32_t f1 = std::bit_cast<std::uint32_t>(123.5F);
    const std::uint32_t f2 = std::bit_cast<std::uint32_t>(-42.25F);
    const auto c32 = UnpackEdramClearColor(ColorRenderTargetFormat::k_32_FLOAT, f1, f2);
    CHECK(c32[0] == Catch::Approx(123.5F));
    CHECK(c32[1] == 0.0F);
    CHECK(c32[3] == 1.0F);

    const auto c3232 = UnpackEdramClearColor(ColorRenderTargetFormat::k_32_32_FLOAT, f1, f2);
    CHECK(c3232[0] == Catch::Approx(123.5F));
    CHECK(c3232[1] == Catch::Approx(-42.25F));
    CHECK(c3232[2] == 0.0F);
    CHECK(c3232[3] == 1.0F);
  }
}

TEST_CASE("Sprint 14 Wave 2: Escalation reason bit names and canonical RT format compatibility",
          "[gpu][common][edram][sprint14]") {
  // 1. All 10 EdramEscalationReason bits have distinct non-empty names; out-of-range -> "Unknown".
  std::set<std::string_view> seen_names;
  for (std::uint32_t bit = 0U; bit < edram_escalation_reason_bit_count; ++bit) {
    const std::string_view name = EdramEscalationReasonBitName(bit);
    CHECK_FALSE(name.empty());
    CHECK(name != "Unknown");
    CHECK(seen_names.insert(name).second);
  }
  CHECK(EdramEscalationReasonBitName(edram_escalation_reason_bit_count) == "Unknown");
  CHECK(EdramEscalationReasonBitName(31U) == "Unknown");

  // 2. CanonicalColorRenderTargetFormatId unifies bit-identical 32-bpp *_AS_16_16_16_16 pairs
  //    while keeping distinct backing formats / blend interpretations strictly separate.
  CHECK(CanonicalColorRenderTargetFormatId(ColorRenderTargetFormat::k_2_10_10_10) ==
        CanonicalColorRenderTargetFormatId(ColorRenderTargetFormat::k_2_10_10_10_AS_16_16_16_16));
  CHECK(CanonicalColorRenderTargetFormatId(ColorRenderTargetFormat::k_2_10_10_10_FLOAT) ==
        CanonicalColorRenderTargetFormatId(
            ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16));
  CHECK(CanonicalColorRenderTargetFormatId(ColorRenderTargetFormat::k_8_8_8_8) !=
        CanonicalColorRenderTargetFormatId(ColorRenderTargetFormat::k_8_8_8_8_GAMMA));
  CHECK(CanonicalColorRenderTargetFormatId(ColorRenderTargetFormat::k_16_16) !=
        CanonicalColorRenderTargetFormatId(ColorRenderTargetFormat::k_16_16_FLOAT));
  CHECK(CanonicalColorRenderTargetFormatId(ColorRenderTargetFormat::k_16_16_16_16) !=
        CanonicalColorRenderTargetFormatId(ColorRenderTargetFormat::k_16_16_16_16_FLOAT));

  // 3. SelectRenderPassEdramTier keeps bit-identical 2/10 and 3/12 pairs on Tier-A while still
  //    escalating genuine format reinterpretation (0 vs 1, 4 vs 6, 5 vs 7) to Tier-B ROV.
  EdramTileTracker tracker;
  EdramPassDesc p_base{};
  p_base.color_targets[0] = EdramSurfaceDesc{
      .active = true,
      .is_depth = false,
      .cleared_before_load = true,
      .edram_base = 0U,
      .pitch_pixels = 320U,
      .height_pixels = 64U,
      .msaa_samples = MsaaSamples::k1X,
      .color_format = ColorRenderTargetFormat::k_2_10_10_10_FLOAT,
  };
  REQUIRE(tracker.BeginRenderPass(p_base) == EdramTier::kTierA_NativeTBDR);

  EdramPassDesc p_as16 = p_base;
  p_as16.color_targets[0].cleared_before_load = false;
  p_as16.color_targets[0].color_format = ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16;
  EdramEscalationReason reason = EdramEscalationReason::kNone;
  CHECK(tracker.SelectRenderPassEdramTier(p_as16, &reason) == EdramTier::kTierA_NativeTBDR);
  CHECK(reason == EdramEscalationReason::kNone);

  // Switch to distinct format (k_8_8_8_8 -> k_8_8_8_8_GAMMA) MUST still trigger Tier-B!
  tracker.Reset();
  p_base.color_targets[0].color_format = ColorRenderTargetFormat::k_8_8_8_8;
  REQUIRE(tracker.BeginRenderPass(p_base) == EdramTier::kTierA_NativeTBDR);
  EdramPassDesc p_gamma = p_base;
  p_gamma.color_targets[0].cleared_before_load = false;
  p_gamma.color_targets[0].color_format = ColorRenderTargetFormat::k_8_8_8_8_GAMMA;
  CHECK(tracker.SelectRenderPassEdramTier(p_gamma, &reason) == EdramTier::kTierB_BitExactROV);
  CHECK(HasEscalationReason(reason, EdramEscalationReason::kFormatReinterpretation));
}

}  // namespace xello::gpu
