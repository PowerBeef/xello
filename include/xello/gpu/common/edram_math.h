// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/xenos.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace xello::gpu {

// Maximum finite representable values for Xenos custom floating-point eDRAM formats.
// 7e3 (FP10 color, bias = 3): (1 + 127/128) * 2^(7 - 3) = 255 / 8 = 31.875.
inline constexpr float float_7e3_max = 31.875F;
inline constexpr std::uint16_t float_7e3_max_bits = 0x03FFU;

// 20e4 (D24FS8 depth, bias = 15): (1 + (2^20 - 1)/2^20) * 2^(15 - 15) = 2.0 - 2^-20.
inline constexpr float float_20e4_max = 1.99999904632568359375F;
inline constexpr std::uint32_t float_20e4_max_bits = 0x00FFFFFFU;

// Signed 16-bit eDRAM fixed-point range [-32.0, +32.0] (EDRAM 16_16 / 16_16_16_16_EXPAND).
inline constexpr float expand16_max = 32.0F;
inline constexpr float expand16_min = -32.0F;

// Unpacked depth + stencil sample pair for D24FS8 (20e4 float) and D24S8 (24-bit UNORM).
struct DepthStencilSample {
  float depth = 0.0F;
  std::uint8_t stencil = 0U;

  [[nodiscard]] constexpr bool operator==(const DepthStencilSample&) const noexcept = default;
};

// Pixel dimensions covered by a single 5,120-byte (80 x 16 sample @ 32bpp) Xenos eDRAM tile.
struct EdramTileSize {
  std::uint32_t width_px = edram_tile_width_samples;
  std::uint32_t height_px = edram_tile_height_samples;

  [[nodiscard]] constexpr bool operator==(const EdramTileSize&) const noexcept = default;
};

// Normalized 2D MSAA subpixel sample coordinate in [0.0, 1.0) matching MTLSamplePosition.
// Origin (0.0, 0.0) is pixel top-left; (0.5, 0.5) is pixel center.
struct SamplePosition2D {
  float x = 0.5F;
  float y = 0.5F;

  [[nodiscard]] constexpr bool operator==(const SamplePosition2D&) const noexcept = default;
};

// -----------------------------------------------------------------------------
// Xenos 7e3 (FP10, k_2_10_10_10_FLOAT) bit-exact color format conversions
// -----------------------------------------------------------------------------
// 10-bit unsigned float: bits [9:7] = 3-bit exponent (bias 3), bits [6:0] = 7-bit mantissa.
//   exp == 0 (subnormal): mantissa * 2^-9 = mantissa / 512.0f  -> [0.0, 127/512]
//   exp 1..7 (normal):    (1.0f + mantissa / 128.0f) * 2^(exp - 3) -> [0.25, 31.875]
// Guarantees 100% bit-exact round-trip across all 1,024 10-bit values [0..1023].
[[nodiscard]] float Float7e3To32(std::uint16_t bits10) noexcept;
[[nodiscard]] std::uint16_t Float32To7e3(float value, bool round_to_nearest_even = true) noexcept;

// Packs/unpacks Xenos k_2_10_10_10_FLOAT (R[9:0], G[19:10], B[29:20] in 7e3; A[31:30] 2-bit UNORM).
[[nodiscard]] std::uint32_t Pack7e3Rgb10A2(const Float4& rgba,
                                           bool round_to_nearest_even = true) noexcept;
[[nodiscard]] Float4 Unpack7e3Rgb10A2(std::uint32_t raw) noexcept;

// -----------------------------------------------------------------------------
// Xenos 20e4 (D24FS8) & D24S8 bit-exact depth/stencil conversions
// -----------------------------------------------------------------------------
// 24-bit unsigned float: bits [23:20] = 4-bit exponent (bias 15), bits [19:0] = 20-bit mantissa.
//   exp == 0 (subnormal): mantissa * 2^-34                     -> [0.0, 2^-14 - 2^-34]
//   exp 1..15 (normal):   (1.0 + mantissa / 2^20) * 2^(exp-15) -> [2^-14, 2.0 - 2^-20]
// Heavily paired with reversed-Z (1.0 near -> 0.0 far). Exact round-trip for all 2^24 values.
[[nodiscard]] float Float20e4To32(std::uint32_t bits24) noexcept;
[[nodiscard]] std::uint32_t Float32To20e4(float value, bool round_to_nearest_even = false) noexcept;

// Packs/unpacks 32-bit Xenos eDRAM depth/stencil words (depth in bits [31:8], stencil in [7:0]).
[[nodiscard]] std::uint32_t PackD24FS8(float depth, std::uint8_t stencil,
                                       bool round_to_nearest_even = false) noexcept;
[[nodiscard]] DepthStencilSample UnpackD24FS8(std::uint32_t raw) noexcept;
[[nodiscard]] std::uint32_t PackD24S8(float depth, std::uint8_t stencil) noexcept;
[[nodiscard]] DepthStencilSample UnpackD24S8(std::uint32_t raw) noexcept;

// -----------------------------------------------------------------------------
// Xbox 360 4-segment PWL gamma & signed [-32.0, 32.0] 16-bit EXPAND conversions
// -----------------------------------------------------------------------------
// Exact Xbox 360 hardware 4-segment piecewise-linear gamma transfer curve:
//   Linear [0, 1/16, 1/8, 1/2, 1] <-> PWL Gamma [0, 1/4, 3/8, 3/4, 1]
//   Forward slopes: 4.0, 2.0, 1.0, 0.5  |  Inverse slopes: 0.25, 0.5, 1.0, 2.0
[[nodiscard]] float LinearToPwlGamma(float linear_value) noexcept;
[[nodiscard]] float PwlGammaToLinear(float gamma_value) noexcept;

// Signed 16-bit eDRAM fixed-point format mapping [-32767, +32767] <-> [-32.0, +32.0]
// (-32768 clamps to -32.0 per Xenos / D3D SNORM16 semantics).
[[nodiscard]] float Expand16ToFloat(std::int16_t raw) noexcept;
[[nodiscard]] std::int16_t FloatToExpand16(float value) noexcept;

// Format-aware unpack of Xenos RB_COLOR_CLEAR (0x2207, low 32 bits) + RB_COLOR_CLEAR_HI (0x2206,
// high 32 bits for 64-bpp formats) according to RB_COLOR_INFO::color_format into linear float4
// RGBA.
[[nodiscard]] std::array<float, 4U> UnpackEdramClearColor(ColorRenderTargetFormat fmt,
                                                          std::uint32_t clear_lo,
                                                          std::uint32_t clear_hi = 0U) noexcept;

// -----------------------------------------------------------------------------
// Xenos 80x16 eDRAM tile geometry, depth column swap (0-39 <-> 40-79) & MSAA
// -----------------------------------------------------------------------------
[[nodiscard]] constexpr EdramTileSize EdramTileDimensions(MsaaSamples msaa,
                                                          bool is_64bpp) noexcept {
  std::uint32_t width = edram_tile_width_samples;
  std::uint32_t height = edram_tile_height_samples;
  switch (msaa) {
    case MsaaSamples::k1X:
      break;
    case MsaaSamples::k2X:
      height /= 2U;
      break;
    case MsaaSamples::k4X:
      width /= 2U;
      height /= 2U;
      break;
  }
  if (is_64bpp) {
    width /= 2U;
  }
  return EdramTileSize{.width_px = width, .height_px = height};
}

// Rounds a surface pixel pitch up to whole eDRAM tiles for the given MSAA & BPP mode.
[[nodiscard]] constexpr std::uint32_t EdramSurfacePitchTiles(std::uint32_t pitch_pixels,
                                                             MsaaSamples msaa,
                                                             bool is_64bpp) noexcept {
  const EdramTileSize tile = EdramTileDimensions(msaa, is_64bpp);
  if (pitch_pixels == 0U || tile.width_px == 0U) {
    return 0U;
  }
  return (pitch_pixels + tile.width_px - 1U) / tile.width_px;
}

// Rounds a surface pixel height up to whole eDRAM tile rows for the given MSAA mode.
[[nodiscard]] constexpr std::uint32_t EdramSurfaceHeightTiles(std::uint32_t height_pixels,
                                                              MsaaSamples msaa,
                                                              bool is_64bpp = false) noexcept {
  const EdramTileSize tile = EdramTileDimensions(msaa, is_64bpp);
  if (height_pixels == 0U || tile.height_px == 0U) {
    return 0U;
  }
  return (height_pixels + tile.height_px - 1U) / tile.height_px;
}

// Linear tile index within the 2,048-tile (10 MiB) Xenos eDRAM address space (wraps mod 2048).
[[nodiscard]] constexpr std::uint32_t EdramTileIndex(std::uint32_t edram_base,
                                                     std::uint32_t pitch_tiles,
                                                     std::uint32_t tile_x,
                                                     std::uint32_t tile_y) noexcept {
  return (edram_base + (tile_y * pitch_tiles) + tile_x) & (edram_tile_count - 1U);
}

// Byte offset [0, 5120) of sample (sample_x, sample_y) within a 32bpp eDRAM color tile.
[[nodiscard]] constexpr std::uint32_t EdramColorTileOffset(std::uint32_t sample_x,
                                                           std::uint32_t sample_y) noexcept {
  const std::uint32_t sx = sample_x % edram_tile_width_samples;
  const std::uint32_t sy = sample_y % edram_tile_height_samples;
  return ((sy * edram_tile_width_samples) + sx) * edram_tile_sample_bytes;
}

// Byte offset [0, 5120) of sample (sample_x, sample_y) within a Xenos eDRAM depth/stencil tile.
// Models Xenos hardware depth column swap: sample columns [0..39] <-> [40..79].
[[nodiscard]] constexpr std::uint32_t EdramDepthTileOffset(std::uint32_t sample_x,
                                                           std::uint32_t sample_y) noexcept {
  const std::uint32_t sx = sample_x % edram_tile_width_samples;
  const std::uint32_t sy = sample_y % edram_tile_height_samples;
  const std::uint32_t swapped_x = (sx < edram_depth_column_swap_width)
                                      ? (sx + edram_depth_column_swap_width)
                                      : (sx - edram_depth_column_swap_width);
  return ((sy * edram_tile_width_samples) + swapped_x) * edram_tile_sample_bytes;
}

// Returns exact Xenos hardware MSAA sample positions in [0.0, 1.0) (matching MTLSamplePosition).
[[nodiscard]] std::span<const SamplePosition2D> GetXenosMsaaSamplePositions(
    MsaaSamples msaa) noexcept;

// -----------------------------------------------------------------------------
// Two-Tier 10 MiB eDRAM execution tiering & 2,048-tile ownership tracking
// -----------------------------------------------------------------------------
enum class EdramTier : std::uint8_t {
  kTierA_NativeTBDR = 0U,
  kTierB_BitExactROV = 1U,
};

// Bitmask of deterministic reasons triggering automatic Tier-A -> Tier-B ROV escalation.
enum class EdramEscalationReason : std::uint16_t {
  kNone = 0U,
  kColorDepthTileOverlap = 1U << 0U,
  kFormatReinterpretation = 1U << 1U,
  kPitchMismatch = 1U << 2U,
  kMidTileAlias = 1U << 3U,
  kDepthColumnSwapAlias = 1U << 4U,
  kForcedByProfile = 1U << 5U,
  kOverlappingMrtTiles = 1U << 6U,
  kExact20e4Equality = 1U << 7U,
  kCrossStripPartialClear = 1U << 8U,
  kDualSourceMrtConflict = 1U << 9U,
};

[[nodiscard]] constexpr EdramEscalationReason operator|(EdramEscalationReason lhs,
                                                        EdramEscalationReason rhs) noexcept {
  return static_cast<EdramEscalationReason>(static_cast<std::uint32_t>(lhs) |
                                            static_cast<std::uint32_t>(rhs));
}

[[nodiscard]] constexpr EdramEscalationReason operator&(EdramEscalationReason lhs,
                                                        EdramEscalationReason rhs) noexcept {
  return static_cast<EdramEscalationReason>(static_cast<std::uint32_t>(lhs) &
                                            static_cast<std::uint32_t>(rhs));
}

constexpr EdramEscalationReason& operator|=(EdramEscalationReason& lhs,
                                            EdramEscalationReason rhs) noexcept {
  lhs = lhs | rhs;
  return lhs;
}

[[nodiscard]] constexpr bool HasEscalationReason(EdramEscalationReason mask,
                                                 EdramEscalationReason flag) noexcept {
  return (static_cast<std::uint32_t>(mask) & static_cast<std::uint32_t>(flag)) != 0U;
}

inline constexpr std::size_t edram_escalation_reason_bit_count = 10U;

[[nodiscard]] std::string_view EdramTierName(EdramTier tier) noexcept;
[[nodiscard]] std::string_view EdramEscalationReasonBitName(std::uint32_t bit_index) noexcept;

// Canonicalizes Xenos color render-target formats whose 32-bpp eDRAM tile layout, Tier-A backing
// MTLPixelFormat, and blend behavior are bit-identical (`*_AS_16_16_16_16` vs base 2_10_10_10 /
// 7e3 formats differ only in shader export precision).
[[nodiscard]] constexpr std::uint16_t CanonicalColorRenderTargetFormatId(
    ColorRenderTargetFormat color_format) noexcept {
  if (color_format == ColorRenderTargetFormat::k_2_10_10_10_AS_16_16_16_16) {
    return static_cast<std::uint16_t>(ColorRenderTargetFormat::k_2_10_10_10);
  }
  if (color_format == ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16) {
    return static_cast<std::uint16_t>(ColorRenderTargetFormat::k_2_10_10_10_FLOAT);
  }
  return static_cast<std::uint16_t>(color_format);
}

// Hardware role currently occupying an eDRAM tile.
enum class TileRole : std::uint8_t {
  kFree = 0U,
  kColor32 = 1U,
  kColor64 = 2U,
  kDepthStencil = 3U,
};

// Per-tile residency & aliasing metadata (2,048 entries cover the entire 10 MiB eDRAM).
struct TileOwnership {
  std::uint32_t owner_surface_hash = 0U;
  std::uint32_t pitch_tiles = 0U;
  std::uint16_t format_id = 0U;
  TileRole role = TileRole::kFree;
  MsaaSamples msaa_samples = MsaaSamples::k1X;
  EdramTier resident_tier = EdramTier::kTierA_NativeTBDR;

  [[nodiscard]] constexpr bool operator==(const TileOwnership&) const noexcept = default;
};

// Descriptor for one active color MRT or depth/stencil render target in a Xenos render pass.
struct EdramSurfaceDesc {
  bool active = false;
  bool is_depth = false;
  bool cleared_before_load = false;
  std::uint32_t edram_base = 0U;
  std::uint32_t pitch_pixels = 0U;
  std::uint32_t height_pixels = 0U;
  std::uint32_t subtile_offset_x = 0U;
  std::uint32_t subtile_offset_y = 0U;
  MsaaSamples msaa_samples = MsaaSamples::k1X;
  ColorRenderTargetFormat color_format = ColorRenderTargetFormat::k_8_8_8_8;
  DepthRenderTargetFormat depth_format = DepthRenderTargetFormat::kD24S8;

  [[nodiscard]] constexpr bool is_64bpp() const noexcept {
    return !is_depth && IsColorRenderTargetFormat64Bpp(color_format);
  }

  [[nodiscard]] constexpr TileRole ExpectedTileRole() const noexcept {
    if (is_depth) {
      return TileRole::kDepthStencil;
    }
    return is_64bpp() ? TileRole::kColor64 : TileRole::kColor32;
  }

  [[nodiscard]] constexpr std::uint16_t FormatId() const noexcept {
    if (is_depth) {
      return static_cast<std::uint16_t>(0x100U | static_cast<std::uint32_t>(depth_format));
    }
    return CanonicalColorRenderTargetFormatId(color_format);
  }

  [[nodiscard]] constexpr std::uint32_t PitchTiles() const noexcept {
    return EdramSurfacePitchTiles(pitch_pixels, msaa_samples, is_64bpp());
  }

  [[nodiscard]] constexpr std::uint32_t HeightTiles() const noexcept {
    return EdramSurfaceHeightTiles(height_pixels, msaa_samples, is_64bpp());
  }

  [[nodiscard]] constexpr std::uint32_t TileCount() const noexcept {
    return PitchTiles() * HeightTiles();
  }

  [[nodiscard]] constexpr bool HasUnalignedSubtileOffset() const noexcept {
    if (subtile_offset_x == 0U && subtile_offset_y == 0U) {
      return false;
    }
    const EdramTileSize tile = EdramTileDimensions(msaa_samples, is_64bpp());
    return (subtile_offset_x % tile.width_px) != 0U || (subtile_offset_y % tile.height_px) != 0U;
  }

  [[nodiscard]] std::uint32_t SurfaceHash() const noexcept;
};

// Full render-pass descriptor evaluated once per Xenos render-pass boundary.
struct EdramPassDesc {
  std::array<EdramSurfaceDesc, 4> color_targets{};
  EdramSurfaceDesc depth_target{};
  bool force_tier_b = false;
  bool requires_exact_20e4_equality = false;
  bool has_predicated_cross_strip_partial_clear = false;
  bool has_dual_source_mrt_conflict = false;
};

// Telemetry counters for Phase 5/7 Tier-A vs Tier-B diagnostics.
struct EdramTrackerStats {
  std::uint64_t tier_a_passes = 0U;
  std::uint64_t tier_b_passes = 0U;
  std::uint64_t deescalation_clears = 0U;
  std::uint32_t last_escalation_reason_mask = 0U;

  [[nodiscard]] constexpr bool operator==(const EdramTrackerStats&) const noexcept = default;
};

// Stateless deterministic evaluator (O(active_tiles), <= 2,048 entries).
[[nodiscard]] EdramTier SelectRenderPassEdramTier(
    const EdramPassDesc& pass, std::span<const TileOwnership, edram_tile_count> tiles,
    EdramEscalationReason* out_reason = nullptr) noexcept;

// Stateful 2,048-tile eDRAM ownership & Two-Tier escalation/de-escalation tracker.
class EdramTileTracker {
 public:
  EdramTileTracker() = default;

  void Reset() noexcept;

  // Evaluates whether `pass` can execute cleanly on Tier-A Native TBDR or must escalate to
  // Tier-B Bit-Exact ROV, without mutating tile ownership.
  [[nodiscard]] EdramTier SelectRenderPassEdramTier(
      const EdramPassDesc& pass, EdramEscalationReason* out_reason = nullptr) const noexcept;

  // Evaluates tier, commits tile ownership for all active attachments in `pass`, and updates stats.
  EdramTier BeginRenderPass(const EdramPassDesc& pass,
                            EdramEscalationReason* out_reason = nullptr) noexcept;

  // Records tile ownership after a pass executes on `executed_tier`.
  void CommitRenderPass(const EdramPassDesc& pass, EdramTier executed_tier) noexcept;

  // Resets tile ownership to kFree on full clears or RB_COPY_CONTROL resolve-clears, enabling
  // subsequent render passes to de-escalate cleanly back to Tier-A Native TBDR.
  void ClearTiles(std::uint32_t tile_begin, std::uint32_t tile_count) noexcept;
  void ClearSurface(const EdramSurfaceDesc& surface) noexcept;

  [[nodiscard]] std::span<const TileOwnership, edram_tile_count> tiles() const noexcept {
    return tiles_;
  }
  [[nodiscard]] const TileOwnership& tile(std::uint32_t tile_index) const noexcept {
    return tiles_[tile_index & (edram_tile_count - 1U)];
  }
  [[nodiscard]] const EdramTrackerStats& stats() const noexcept { return stats_; }

 private:
  std::array<TileOwnership, edram_tile_count> tiles_{};
  EdramTrackerStats stats_{};
};

}  // namespace xello::gpu
