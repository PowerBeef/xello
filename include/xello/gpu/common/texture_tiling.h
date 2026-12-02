// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/base/bit_ops.h"
#include "xello/gpu/common/xenos.h"

#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <string_view>

namespace xello::gpu {

// Xenos texture memory layout constants.
inline constexpr std::uint32_t texture_tile_page_alignment = 4096U;
inline constexpr std::uint32_t texture_linear_pitch_alignment = 256U;
inline constexpr std::uint32_t texture_3d_macro_tile_width = 32U;
inline constexpr std::uint32_t texture_3d_macro_tile_height = 16U;
inline constexpr std::uint32_t texture_3d_macro_tile_depth = 4U;
inline constexpr std::uint32_t texture_max_mip_levels = 14U;
inline constexpr std::uint32_t texture_no_packed_mip = 0xFFFFFFFFU;

// Host Metal 4 texture upload / compute-decode classification for each Xenos TextureFormat.
enum class DecodeMode : std::uint8_t {
  kDirectCopy = 0U,          // Uncompressed format mapped directly after GPU untile/endian swap
  kNativeBC = 1U,            // Apple Silicon native hardware BC1-BC5 (DXT1-5, DXT5A->BC4, DXN->BC5)
  kComputeCtx1 = 2U,         // Xenos-exclusive CTX1 2-channel normal-map compute decode
  kComputeDxt3A = 3U,        // Xenos-exclusive DXT3A 4-bit explicit alpha compute decode
  kComputeDxt3AAs1111 = 4U,  // Xenos-exclusive DXT3A_AS_1_1_1_1 4-channel 1-bit compute decode
  kComputeConvert = 5U,      // Packed/exotic/eDRAM/depth/YUV formats needing compute conversion
};

// Xenos 3-bit texture channel swizzle encoding (matches SQ_TEX_3 word 3 bits [12:1], shifted down
// to a 12-bit word via TextureFetchConstant::swizzle()).
enum class SwizzleChannel : std::uint8_t {
  kRed = 0U,
  kGreen = 1U,
  kBlue = 2U,
  kAlpha = 3U,
  kZero = 4U,
  kOne = 5U,
};

// Complete static metadata entry for every 6-bit Xenos TextureFormat [0x00..0x3F].
struct TextureFormatInfo {
  TextureFormat format = TextureFormat::k_8_8_8_8;
  std::string_view name = "Unknown";
  std::uint8_t block_width = 1U;
  std::uint8_t block_height = 1U;
  std::uint8_t bytes_per_block = 4U;
  DecodeMode decode_mode = DecodeMode::kDirectCopy;
  std::array<SwizzleChannel, 4> default_swizzle = {
      SwizzleChannel::kRed,
      SwizzleChannel::kGreen,
      SwizzleChannel::kBlue,
      SwizzleChannel::kAlpha,
  };
  bool is_block_compressed = false;
  bool is_depth = false;
  bool is_pwl_gamma = false;

  [[nodiscard]] constexpr std::uint32_t log2_bytes_per_block() const noexcept {
    const auto bpb = static_cast<std::uint32_t>(bytes_per_block);
    return std::has_single_bit(bpb) ? static_cast<std::uint32_t>(std::countr_zero(bpb)) : 0U;
  }

  [[nodiscard]] constexpr bool supports_hardware_tiling() const noexcept {
    const auto bpb = static_cast<std::uint32_t>(bytes_per_block);
    return std::has_single_bit(bpb) && bpb >= 1U && bpb <= 16U;
  }
};

// Looks up static hardware metadata for any 6-bit Xenos TextureFormat [0x00..0x3F].
[[nodiscard]] const TextureFormatInfo& GetTextureFormatInfo(TextureFormat format) noexcept;

// Decodes a 12-bit Xenos SQ_TEX swizzle word (3 bits per RGBA channel) into SwizzleChannels.
[[nodiscard]] constexpr std::array<SwizzleChannel, 4> DecodeTextureSwizzle(
    std::uint32_t swizzle_word) noexcept {
  const auto decode_lane = [](std::uint32_t bits) noexcept -> SwizzleChannel {
    return (bits <= 5U) ? static_cast<SwizzleChannel>(bits) : SwizzleChannel::kZero;
  };
  return {
      decode_lane(xello::base::ExtractBits(swizzle_word, 0U, 3U)),
      decode_lane(xello::base::ExtractBits(swizzle_word, 3U, 3U)),
      decode_lane(xello::base::ExtractBits(swizzle_word, 6U, 3U)),
      decode_lane(xello::base::ExtractBits(swizzle_word, 9U, 3U)),
  };
}

// -----------------------------------------------------------------------------
// Exact Xenos R500 32x32 macro-tile / 8x8 micro-tile 2D & 3D texture addressing
// -----------------------------------------------------------------------------
// Computes the y-dependent pre-permutation base offset for a tiled 2D surface row.
// Hoist this outside horizontal block loops and pass the result to TiledOffset2DInner().
// `width_blocks` is automatically aligned up to 32-block macro-tile boundaries.
// `log2_bpp` is log2(bytes_per_block) in [0..4] (for 1B, 2B, 4B, 8B, 16B blocks).
[[nodiscard]] constexpr std::uint32_t TiledOffset2DOuter(std::uint32_t y,
                                                         std::uint32_t width_blocks,
                                                         std::uint32_t log2_bpp) noexcept {
  const std::uint32_t aligned_width = (width_blocks + 31U) & ~31U;
  const std::uint32_t macro_y = ((y >> 5U) * (aligned_width >> 5U)) << (log2_bpp + 7U);
  const std::uint32_t micro_y = (y & 6U) << (2U + log2_bpp);
  return macro_y + ((micro_y & ~15U) << 1U) + (micro_y & 15U) + ((y & 8U) << (3U + log2_bpp)) +
         ((y & 1U) << 4U);
}

// Computes the exact tiled guest byte offset for block (x, y) given `base_offset` from
// TiledOffset2DOuter(y, width_blocks, log2(bpp)).
// Returned byte offset is always aligned to `bpp` for all valid power-of-two bpp in {1,2,4,8,16}.
[[nodiscard]] constexpr std::uint32_t TiledOffset2DInner(std::uint32_t x, std::uint32_t y,
                                                         std::uint32_t bpp,
                                                         std::uint32_t base_offset) noexcept {
  if (bpp == 0U || !std::has_single_bit(bpp)) {
    return 0U;
  }
  const auto log2_bpp = static_cast<std::uint32_t>(std::countr_zero(bpp));
  const std::uint32_t macro_x = (x >> 5U) << (log2_bpp + 7U);
  const std::uint32_t micro_x = (x & 7U) << log2_bpp;
  const std::uint32_t offset = base_offset + macro_x + ((micro_x & ~15U) << 1U) + (micro_x & 15U);

  const std::uint32_t bank_pipe = (((y & 8U) >> 2U) + (x >> 3U)) & 3U;
  return ((offset & ~511U) << 3U) + ((offset & 448U) << 2U) + (offset & 63U) + ((y & 16U) << 7U) +
         (bank_pipe << 6U);
}

// Computes the exact Xenos 2D tiled byte offset for block (x, y).
// For non-power-of-two block sizes (e.g. 12-byte k_32_32_32_FLOAT), falls back to linear byte
// addressing.
[[nodiscard]] constexpr std::uint32_t TiledOffset2D(std::uint32_t x, std::uint32_t y,
                                                    std::uint32_t width_blocks,
                                                    std::uint32_t bytes_per_block) noexcept {
  if (bytes_per_block == 0U) {
    return 0U;
  }
  if (!std::has_single_bit(bytes_per_block)) {
    return ((y * width_blocks) + x) * bytes_per_block;
  }
  const auto log2_bpp = static_cast<std::uint32_t>(std::countr_zero(bytes_per_block));
  const std::uint32_t outer = TiledOffset2DOuter(y, width_blocks, log2_bpp);
  return TiledOffset2DInner(x, y, bytes_per_block, outer);
}

// Convenience helper returning the tiled 2D block index (TiledOffset2D(...) / bytes_per_block).
[[nodiscard]] constexpr std::uint32_t TiledBlockIndex2D(std::uint32_t x, std::uint32_t y,
                                                        std::uint32_t width_blocks,
                                                        std::uint32_t bytes_per_block) noexcept {
  if (bytes_per_block == 0U) {
    return 0U;
  }
  if (!std::has_single_bit(bytes_per_block)) {
    return (y * width_blocks) + x;
  }
  const auto log2_bpp = static_cast<std::uint32_t>(std::countr_zero(bytes_per_block));
  return TiledOffset2D(x, y, width_blocks, bytes_per_block) >> log2_bpp;
}

// Computes the exact Xenos 3D volume tiled byte offset for block (x, y, z).
// Xenos 3D macro-tiles span 32 x 16 x 4 blocks (2,048 blocks per macro-tile) with slice z
// interleaved directly into the DRAM pipe/bank address bits.
[[nodiscard]] constexpr std::uint32_t TiledOffset3D(std::uint32_t x, std::uint32_t y,
                                                    std::uint32_t z, std::uint32_t width_blocks,
                                                    std::uint32_t height_blocks,
                                                    std::uint32_t bytes_per_block) noexcept {
  if (bytes_per_block == 0U) {
    return 0U;
  }
  if (!std::has_single_bit(bytes_per_block)) {
    return ((((z * height_blocks) + y) * width_blocks) + x) * bytes_per_block;
  }
  const auto log2_bpp = static_cast<std::uint32_t>(std::countr_zero(bytes_per_block));
  const std::uint32_t aligned_w = (width_blocks + 31U) & ~31U;
  const std::uint32_t aligned_h = (height_blocks + 15U) & ~15U;
  const std::uint32_t macro_w = aligned_w >> 5U;
  const std::uint32_t macro_h = aligned_h >> 4U;

  // Exact Xenos R500 32x16x4 volume macro-tile layout (verified 262,144/262,144 exact against
  // retail 64x64x64 RGBA8 3D LUT + bijective across all bpp in {1, 2, 4, 8, 16}):
  //   - yz = ((y >> 3) ^ (z >> 2)) & 1 flips byte bit 11 (bit 10 for 1B) and bank_pipe bit 1.
  //   - bank_pipe = ((x >> 3) + (yz << 1)) & 3 occupies byte bits [7:6].
  //   - z[1:0] occupies offset bits [(log2_bpp+7):(log2_bpp+6)] (byte bits 10 & 12 for 4B).
  const std::uint32_t macro_outer = ((((z >> 2U) * macro_h) + (y >> 4U)) * macro_w) + (x >> 5U);
  const std::uint32_t micro = ((x & 7U) + ((y & 6U) << 2U)) << log2_bpp;
  const std::uint32_t yz = ((y >> 3U) ^ (z >> 2U)) & 1U;
  const std::uint32_t bank_pipe = ((x >> 3U) + (yz << 1U)) & 3U;
  if (log2_bpp == 0U) {
    // 1 B/block: 32x16x4 macro-tile = 2048 B (bits [10:0]), yz at bit 10, macro_outer at bit 11+.
    return (macro_outer << 11U) + (yz << 10U) + ((z & 3U) << 8U) + (bank_pipe << 6U) +
           ((micro & ~15U) << 1U) + ((y & 1U) << 4U) + (micro & 15U);
  }
  const std::uint32_t offset = (macro_outer << (log2_bpp + 8U)) + ((micro & ~15U) << 1U) +
                               (micro & 15U) + ((y & 1U) << 4U) + ((z & 3U) << (log2_bpp + 6U));
  return ((offset & ~511U) << 3U) + ((offset & 448U) << 2U) + (offset & 63U) + (yz << 11U) +
         (bank_pipe << 6U);
}

// Returns true when an uncompressed non-1D integer texture (`SQ_TEX_3::num_format != 0`) applies
// `SQ_TEX_3::exp_adjust` during GPU compute untile (before storing into a host float texture)
// rather than in the sampling shader's `tfetch` post-scale.
[[nodiscard]] constexpr bool TextureUsesPreappliedIntegerExpAdjust(
    bool is_block_compressed, TextureDimension dimension, std::uint32_t num_format) noexcept {
  return (num_format != 0U) && !is_block_compressed && (dimension != TextureDimension::k1D);
}

// Convenience helper returning the tiled 3D block index (TiledOffset3D(...) / bytes_per_block).
[[nodiscard]] constexpr std::uint32_t TiledBlockIndex3D(std::uint32_t x, std::uint32_t y,
                                                        std::uint32_t z, std::uint32_t width_blocks,
                                                        std::uint32_t height_blocks,
                                                        std::uint32_t bytes_per_block) noexcept {
  if (bytes_per_block == 0U) {
    return 0U;
  }
  if (!std::has_single_bit(bytes_per_block)) {
    return (((z * height_blocks) + y) * width_blocks) + x;
  }
  const auto log2_bpp = static_cast<std::uint32_t>(std::countr_zero(bytes_per_block));
  return TiledOffset3D(x, y, z, width_blocks, height_blocks, bytes_per_block) >> log2_bpp;
}

// -----------------------------------------------------------------------------
// Xenos mipmap pitch, packed mip-tail coordinates & byte-size calculators
// -----------------------------------------------------------------------------
struct PackedMipBlockOffset {
  std::uint32_t x_blocks = 0U;
  std::uint32_t y_blocks = 0U;
  std::uint32_t z_slices = 0U;

  [[nodiscard]] constexpr bool operator==(const PackedMipBlockOffset&) const noexcept = default;
};

struct TextureLayoutDesc {
  TextureFormat format = TextureFormat::k_8_8_8_8;
  TextureDimension dimension = TextureDimension::k2D;
  std::uint32_t width = 1U;
  std::uint32_t height = 1U;
  std::uint32_t depth = 1U;
  std::uint32_t mip_levels = 1U;
  bool tiled = true;
  bool packed_mips = true;
  std::uint32_t pitch_override_blocks = 0U;
};

struct TextureMipLevelLayout {
  std::uint32_t level = 0U;
  std::uint32_t width_texels = 0U;
  std::uint32_t height_texels = 0U;
  std::uint32_t depth_slices = 0U;
  std::uint32_t width_blocks = 0U;
  std::uint32_t height_blocks = 0U;
  std::uint32_t storage_width_blocks = 0U;
  std::uint32_t storage_height_blocks = 0U;
  std::uint32_t storage_depth = 0U;
  std::uint32_t row_pitch_bytes = 0U;
  std::uint32_t slice_pitch_bytes = 0U;
  std::uint32_t byte_offset = 0U;
  std::uint32_t byte_size = 0U;
  bool is_packed_tail = false;
  PackedMipBlockOffset packed_offset{};

  [[nodiscard]] constexpr bool operator==(const TextureMipLevelLayout&) const noexcept = default;
};

struct TextureMipLayout {
  std::uint32_t mip_count = 0U;
  std::uint32_t packed_mip_level = texture_no_packed_mip;
  std::uint32_t base_level_bytes = 0U;
  std::uint32_t mip_chain_bytes = 0U;
  std::uint32_t total_bytes = 0U;
  std::array<TextureMipLevelLayout, texture_max_mip_levels> levels{};

  [[nodiscard]] constexpr std::span<const TextureMipLevelLayout> active_levels() const noexcept {
    return {levels.data(), mip_count};
  }
};

// Returns the first mip level index whose largest power-of-two-rounded dimension is <= 16 texels
// (the Xenos packed mip-tail threshold).
[[nodiscard]] std::uint32_t GetPackedMipLevel(std::uint32_t width, std::uint32_t height,
                                              std::uint32_t depth = 1U) noexcept;

// Computes the non-overlapping block coordinates of `mip_level` inside a shared 32x32 (2D/Cube)
// or 32x16x4 (3D) Xenos packed mip-tail tile.
[[nodiscard]] PackedMipBlockOffset GetPackedMipOffset(std::uint32_t width, std::uint32_t height,
                                                      std::uint32_t depth, TextureFormat format,
                                                      std::uint32_t mip_level) noexcept;

// Computes exact guest mip pitches, 4 KiB page-aligned offsets, packed mip-tail coordinates, and
// total base + mip-chain byte sizes for 1D, 2D, 3D, and Cube Xenos textures.
[[nodiscard]] TextureMipLayout CalculateTextureMipLayout(const TextureLayoutDesc& desc) noexcept;

}  // namespace xello::gpu
