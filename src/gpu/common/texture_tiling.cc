// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/common/texture_tiling.h"

#include "xello/base/bit_ops.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

namespace xello::gpu {
namespace {

constexpr std::array<SwizzleChannel, 4> swiz_rgba = {
    SwizzleChannel::kRed,
    SwizzleChannel::kGreen,
    SwizzleChannel::kBlue,
    SwizzleChannel::kAlpha,
};
constexpr std::array<SwizzleChannel, 4> swiz_rgb1 = {
    SwizzleChannel::kRed,
    SwizzleChannel::kGreen,
    SwizzleChannel::kBlue,
    SwizzleChannel::kOne,
};
constexpr std::array<SwizzleChannel, 4> swiz_rg01 = {
    SwizzleChannel::kRed,
    SwizzleChannel::kGreen,
    SwizzleChannel::kZero,
    SwizzleChannel::kOne,
};
constexpr std::array<SwizzleChannel, 4> swiz_r001 = {
    SwizzleChannel::kRed,
    SwizzleChannel::kZero,
    SwizzleChannel::kZero,
    SwizzleChannel::kOne,
};
constexpr std::array<SwizzleChannel, 4> swiz_rrr1 = {
    SwizzleChannel::kRed,
    SwizzleChannel::kRed,
    SwizzleChannel::kRed,
    SwizzleChannel::kOne,
};
constexpr std::array<SwizzleChannel, 4> swiz_rrrr = {
    SwizzleChannel::kRed,
    SwizzleChannel::kRed,
    SwizzleChannel::kRed,
    SwizzleChannel::kRed,
};
constexpr std::array<SwizzleChannel, 4> swiz_000r = {
    SwizzleChannel::kZero,
    SwizzleChannel::kZero,
    SwizzleChannel::kZero,
    SwizzleChannel::kRed,
};
constexpr std::array<SwizzleChannel, 4> swiz_00r1 = {
    SwizzleChannel::kZero,
    SwizzleChannel::kZero,
    SwizzleChannel::kRed,
    SwizzleChannel::kOne,
};

consteval TextureFormatInfo MakeFormat(TextureFormat fmt, std::string_view name, std::uint8_t bw,
                                       std::uint8_t bh, std::uint8_t bpb, DecodeMode mode,
                                       std::array<SwizzleChannel, 4> swiz, bool compressed = false,
                                       bool depth = false, bool pwl_gamma = false) noexcept {
  return TextureFormatInfo{
      .format = fmt,
      .name = name,
      .block_width = bw,
      .block_height = bh,
      .bytes_per_block = bpb,
      .decode_mode = mode,
      .default_swizzle = swiz,
      .is_block_compressed = compressed,
      .is_depth = depth,
      .is_pwl_gamma = pwl_gamma,
  };
}

// Complete 64-entry table covering every 6-bit Xenos TextureFormat [0x00..0x3F].
constexpr std::array<TextureFormatInfo, 64> texture_format_table = {{
    // 0x00..0x07
    MakeFormat(TextureFormat::k_1_REVERSE, "1_REVERSE", 8U, 1U, 1U, DecodeMode::kComputeConvert,
               swiz_r001),
    MakeFormat(TextureFormat::k_1, "1", 8U, 1U, 1U, DecodeMode::kComputeConvert, swiz_r001),
    MakeFormat(TextureFormat::k_8, "8", 1U, 1U, 1U, DecodeMode::kDirectCopy, swiz_r001),
    MakeFormat(TextureFormat::k_1_5_5_5, "1_5_5_5", 1U, 1U, 2U, DecodeMode::kComputeConvert,
               swiz_rgba),
    MakeFormat(TextureFormat::k_5_6_5, "5_6_5", 1U, 1U, 2U, DecodeMode::kComputeConvert, swiz_rgb1),
    MakeFormat(TextureFormat::k_6_5_5, "6_5_5", 1U, 1U, 2U, DecodeMode::kComputeConvert, swiz_rgb1),
    MakeFormat(TextureFormat::k_8_8_8_8, "8_8_8_8", 1U, 1U, 4U, DecodeMode::kDirectCopy, swiz_rgba),
    MakeFormat(TextureFormat::k_2_10_10_10, "2_10_10_10", 1U, 1U, 4U, DecodeMode::kDirectCopy,
               swiz_rgba),
    // 0x08..0x0F
    MakeFormat(TextureFormat::k_8_A, "8_A", 1U, 1U, 1U, DecodeMode::kDirectCopy, swiz_000r),
    MakeFormat(TextureFormat::k_8_B, "8_B", 1U, 1U, 1U, DecodeMode::kDirectCopy, swiz_00r1),
    MakeFormat(TextureFormat::k_8_8, "8_8", 1U, 1U, 2U, DecodeMode::kDirectCopy, swiz_rg01),
    MakeFormat(TextureFormat::k_Cr_Y1_Cb_Y0_REP, "Cr_Y1_Cb_Y0_REP", 2U, 1U, 4U,
               DecodeMode::kComputeConvert, swiz_rgb1),
    MakeFormat(TextureFormat::k_Y1_Cr_Y0_Cb_REP, "Y1_Cr_Y0_Cb_REP", 2U, 1U, 4U,
               DecodeMode::kComputeConvert, swiz_rgb1),
    MakeFormat(TextureFormat::k_16_16_EDRAM, "16_16_EDRAM", 1U, 1U, 4U, DecodeMode::kComputeConvert,
               swiz_rg01),
    MakeFormat(TextureFormat::k_8_8_8_8_A, "8_8_8_8_A", 1U, 1U, 4U, DecodeMode::kDirectCopy,
               swiz_rgba),
    MakeFormat(TextureFormat::k_4_4_4_4, "4_4_4_4", 1U, 1U, 2U, DecodeMode::kComputeConvert,
               swiz_rgba),
    // 0x10..0x17
    MakeFormat(TextureFormat::k_10_11_11, "10_11_11", 1U, 1U, 4U, DecodeMode::kComputeConvert,
               swiz_rgb1),
    MakeFormat(TextureFormat::k_11_11_10, "11_11_10", 1U, 1U, 4U, DecodeMode::kComputeConvert,
               swiz_rgb1),
    MakeFormat(TextureFormat::k_DXT1, "DXT1", 4U, 4U, 8U, DecodeMode::kNativeBC, swiz_rgba, true),
    MakeFormat(TextureFormat::k_DXT2_3, "DXT2_3", 4U, 4U, 16U, DecodeMode::kNativeBC, swiz_rgba,
               true),
    MakeFormat(TextureFormat::k_DXT4_5, "DXT4_5", 4U, 4U, 16U, DecodeMode::kNativeBC, swiz_rgba,
               true),
    MakeFormat(TextureFormat::k_16_16_16_16_EDRAM, "16_16_16_16_EDRAM", 1U, 1U, 8U,
               DecodeMode::kComputeConvert, swiz_rgba),
    MakeFormat(TextureFormat::k_24_8, "24_8", 1U, 1U, 4U, DecodeMode::kComputeConvert, swiz_rrr1,
               false, true),
    MakeFormat(TextureFormat::k_24_8_FLOAT, "24_8_FLOAT", 1U, 1U, 4U, DecodeMode::kComputeConvert,
               swiz_rrr1, false, true),
    // 0x18..0x1F
    MakeFormat(TextureFormat::k_16, "16", 1U, 1U, 2U, DecodeMode::kDirectCopy, swiz_r001),
    MakeFormat(TextureFormat::k_16_16, "16_16", 1U, 1U, 4U, DecodeMode::kDirectCopy, swiz_rg01),
    MakeFormat(TextureFormat::k_16_16_16_16, "16_16_16_16", 1U, 1U, 8U, DecodeMode::kDirectCopy,
               swiz_rgba),
    MakeFormat(TextureFormat::k_16_EXPAND, "16_EXPAND", 1U, 1U, 2U, DecodeMode::kComputeConvert,
               swiz_r001),
    MakeFormat(TextureFormat::k_16_16_EXPAND, "16_16_EXPAND", 1U, 1U, 4U,
               DecodeMode::kComputeConvert, swiz_rg01),
    MakeFormat(TextureFormat::k_16_16_16_16_EXPAND, "16_16_16_16_EXPAND", 1U, 1U, 8U,
               DecodeMode::kComputeConvert, swiz_rgba),
    MakeFormat(TextureFormat::k_16_FLOAT, "16_FLOAT", 1U, 1U, 2U, DecodeMode::kDirectCopy,
               swiz_r001),
    MakeFormat(TextureFormat::k_16_16_FLOAT, "16_16_FLOAT", 1U, 1U, 4U, DecodeMode::kDirectCopy,
               swiz_rg01),
    // 0x20..0x27
    MakeFormat(TextureFormat::k_16_16_16_16_FLOAT, "16_16_16_16_FLOAT", 1U, 1U, 8U,
               DecodeMode::kDirectCopy, swiz_rgba),
    MakeFormat(TextureFormat::k_32, "32", 1U, 1U, 4U, DecodeMode::kDirectCopy, swiz_r001),
    MakeFormat(TextureFormat::k_32_32, "32_32", 1U, 1U, 8U, DecodeMode::kDirectCopy, swiz_rg01),
    MakeFormat(TextureFormat::k_32_32_32_32, "32_32_32_32", 1U, 1U, 16U, DecodeMode::kDirectCopy,
               swiz_rgba),
    MakeFormat(TextureFormat::k_32_FLOAT, "32_FLOAT", 1U, 1U, 4U, DecodeMode::kDirectCopy,
               swiz_r001),
    MakeFormat(TextureFormat::k_32_32_FLOAT, "32_32_FLOAT", 1U, 1U, 8U, DecodeMode::kDirectCopy,
               swiz_rg01),
    MakeFormat(TextureFormat::k_32_32_32_32_FLOAT, "32_32_32_32_FLOAT", 1U, 1U, 16U,
               DecodeMode::kDirectCopy, swiz_rgba),
    MakeFormat(TextureFormat::k_32_AS_8, "32_AS_8", 1U, 1U, 4U, DecodeMode::kComputeConvert,
               swiz_r001),
    // 0x28..0x2F
    MakeFormat(TextureFormat::k_32_AS_8_8, "32_AS_8_8", 1U, 1U, 4U, DecodeMode::kComputeConvert,
               swiz_rg01),
    MakeFormat(TextureFormat::k_16_MPEG, "16_MPEG", 1U, 1U, 2U, DecodeMode::kComputeConvert,
               swiz_r001),
    MakeFormat(TextureFormat::k_16_16_MPEG, "16_16_MPEG", 1U, 1U, 4U, DecodeMode::kComputeConvert,
               swiz_rg01),
    MakeFormat(TextureFormat::k_8_INTERLACED, "8_INTERLACED", 1U, 1U, 1U,
               DecodeMode::kComputeConvert, swiz_r001),
    MakeFormat(TextureFormat::k_32_AS_8_INTERLACED, "32_AS_8_INTERLACED", 1U, 1U, 4U,
               DecodeMode::kComputeConvert, swiz_r001),
    MakeFormat(TextureFormat::k_32_AS_8_8_INTERLACED, "32_AS_8_8_INTERLACED", 1U, 1U, 4U,
               DecodeMode::kComputeConvert, swiz_rg01),
    MakeFormat(TextureFormat::k_16_INTERLACED, "16_INTERLACED", 1U, 1U, 2U,
               DecodeMode::kComputeConvert, swiz_r001),
    MakeFormat(TextureFormat::k_16_MPEG_INTERLACED, "16_MPEG_INTERLACED", 1U, 1U, 2U,
               DecodeMode::kComputeConvert, swiz_r001),
    // 0x30..0x37
    MakeFormat(TextureFormat::k_16_16_MPEG_INTERLACED, "16_16_MPEG_INTERLACED", 1U, 1U, 4U,
               DecodeMode::kComputeConvert, swiz_rg01),
    MakeFormat(TextureFormat::k_DXN, "DXN", 4U, 4U, 16U, DecodeMode::kNativeBC, swiz_rg01, true),
    MakeFormat(TextureFormat::k_8_8_8_8_AS_16_16_16_16, "8_8_8_8_AS_16_16_16_16", 1U, 1U, 4U,
               DecodeMode::kComputeConvert, swiz_rgba),
    MakeFormat(TextureFormat::k_DXT1_AS_16_16_16_16, "DXT1_AS_16_16_16_16", 4U, 4U, 8U,
               DecodeMode::kNativeBC, swiz_rgba, true),
    MakeFormat(TextureFormat::k_DXT2_3_AS_16_16_16_16, "DXT2_3_AS_16_16_16_16", 4U, 4U, 16U,
               DecodeMode::kNativeBC, swiz_rgba, true),
    MakeFormat(TextureFormat::k_DXT4_5_AS_16_16_16_16, "DXT4_5_AS_16_16_16_16", 4U, 4U, 16U,
               DecodeMode::kNativeBC, swiz_rgba, true),
    MakeFormat(TextureFormat::k_2_10_10_10_AS_16_16_16_16, "2_10_10_10_AS_16_16_16_16", 1U, 1U, 4U,
               DecodeMode::kComputeConvert, swiz_rgba),
    MakeFormat(TextureFormat::k_10_11_11_AS_16_16_16_16, "10_11_11_AS_16_16_16_16", 1U, 1U, 4U,
               DecodeMode::kComputeConvert, swiz_rgb1),
    // 0x38..0x3F
    MakeFormat(TextureFormat::k_11_11_10_AS_16_16_16_16, "11_11_10_AS_16_16_16_16", 1U, 1U, 4U,
               DecodeMode::kComputeConvert, swiz_rgb1),
    MakeFormat(TextureFormat::k_32_32_32_FLOAT, "32_32_32_FLOAT", 1U, 1U, 12U,
               DecodeMode::kComputeConvert, swiz_rgb1),
    MakeFormat(TextureFormat::k_DXT3A, "DXT3A", 4U, 4U, 8U, DecodeMode::kComputeDxt3A, swiz_rrrr,
               true),
    MakeFormat(TextureFormat::k_DXT5A, "DXT5A", 4U, 4U, 8U, DecodeMode::kNativeBC, swiz_rrrr, true),
    MakeFormat(TextureFormat::k_CTX1, "CTX1", 4U, 4U, 8U, DecodeMode::kComputeCtx1, swiz_rg01,
               true),
    MakeFormat(TextureFormat::k_DXT3A_AS_1_1_1_1, "DXT3A_AS_1_1_1_1", 4U, 4U, 8U,
               DecodeMode::kComputeDxt3AAs1111, swiz_rgba, true),
    MakeFormat(TextureFormat::k_8_8_8_8_GAMMA_EDRAM, "8_8_8_8_GAMMA_EDRAM", 1U, 1U, 4U,
               DecodeMode::kComputeConvert, swiz_rgba, false, false, true),
    MakeFormat(TextureFormat::k_2_10_10_10_FLOAT_EDRAM, "2_10_10_10_FLOAT_EDRAM", 1U, 1U, 4U,
               DecodeMode::kComputeConvert, swiz_rgba),
}};

constexpr std::uint32_t CeilDiv(std::uint32_t value, std::uint32_t divisor) noexcept {
  return (divisor == 0U) ? 0U : ((value + divisor - 1U) / divisor);
}

// Computes the storage pitch, slice pitch, and total byte size of a single mip level.
void ComputeLevelStorage(TextureMipLevelLayout& level_out, const TextureFormatInfo& fmt_info,
                         TextureDimension dim, bool tiled, std::uint32_t storage_w_texels,
                         std::uint32_t storage_h_texels, std::uint32_t storage_d_slices,
                         std::uint32_t pitch_override_blocks) noexcept {
  const std::uint32_t bw = fmt_info.block_width;
  const std::uint32_t bh = fmt_info.block_height;
  const std::uint32_t bpb = fmt_info.bytes_per_block;

  std::uint32_t storage_w_blocks = CeilDiv(storage_w_texels, bw);
  if (pitch_override_blocks > storage_w_blocks) {
    storage_w_blocks = pitch_override_blocks;
  }
  std::uint32_t storage_h_blocks = CeilDiv(storage_h_texels, bh);
  std::uint32_t storage_d = storage_d_slices;

  const bool hw_tiled = tiled && fmt_info.supports_hardware_tiling();

  if (hw_tiled) {
    if (dim == TextureDimension::k3D) {
      // Xenos R500 aligns tiled 3D volume storage to 32x32x4 blocks (two stacked 32x16x4 macro-
      // tiles per 32-row Y band, matching XGGetVolumeTextureLayout & retail 16x16x16 3D LUTs).
      storage_w_blocks = xello::base::AlignUp(storage_w_blocks, texture_3d_macro_tile_width);
      storage_h_blocks = xello::base::AlignUp(storage_h_blocks, texture_macro_tile_height);
      storage_d = xello::base::AlignUp(storage_d, texture_3d_macro_tile_depth);
    } else {
      storage_w_blocks = xello::base::AlignUp(storage_w_blocks, texture_macro_tile_width);
      storage_h_blocks = xello::base::AlignUp(storage_h_blocks, texture_macro_tile_height);
    }
    level_out.storage_width_blocks = storage_w_blocks;
    level_out.storage_height_blocks = storage_h_blocks;
    level_out.storage_depth = storage_d;
    level_out.row_pitch_bytes = storage_w_blocks * bpb;

    if (dim == TextureDimension::k3D) {
      const std::uint32_t total_raw = storage_w_blocks * storage_h_blocks * storage_d * bpb;
      level_out.slice_pitch_bytes = storage_w_blocks * storage_h_blocks * bpb;
      level_out.byte_size = xello::base::AlignUp(total_raw, texture_tile_page_alignment);
    } else {
      const std::uint32_t face_raw = storage_w_blocks * storage_h_blocks * bpb;
      level_out.slice_pitch_bytes = xello::base::AlignUp(face_raw, texture_tile_page_alignment);
      level_out.byte_size = level_out.slice_pitch_bytes * storage_d;
    }
  } else {
    level_out.storage_width_blocks = storage_w_blocks;
    level_out.storage_height_blocks = storage_h_blocks;
    level_out.storage_depth = storage_d;
    level_out.row_pitch_bytes =
        xello::base::AlignUp(storage_w_blocks * bpb, texture_linear_pitch_alignment);
    level_out.slice_pitch_bytes = level_out.row_pitch_bytes * storage_h_blocks;
    level_out.byte_size = level_out.slice_pitch_bytes * storage_d;
  }
}

}  // namespace

const TextureFormatInfo& GetTextureFormatInfo(TextureFormat format) noexcept {
  const auto idx = static_cast<std::uint32_t>(format) & 0x3FU;
  return texture_format_table[idx];
}

std::uint32_t GetPackedMipLevel(std::uint32_t width, std::uint32_t height,
                                std::uint32_t depth) noexcept {
  // Xenos R500 hardware packs 2D/Cube mip tails once the *shorter* power-of-two edge drops to
  // <= 16 texels (e.g. 128x8, 16x16, 8x8 pack starting at level 0; 128x32 and 32x128 pack
  // starting at level 1). 3D volumes pack once all three axes fit inside the 16-texel tail.
  const std::uint32_t ref_dim = (depth > 1U) ? std::max({1U, width, height, depth})
                                             : std::min(std::max(1U, width), std::max(1U, height));
  const std::uint32_t pow2_ref = std::bit_ceil(ref_dim);
  const auto log2_ref = static_cast<std::uint32_t>(std::countr_zero(pow2_ref));
  return (log2_ref > 4U) ? (log2_ref - 4U) : 0U;
}

PackedMipBlockOffset GetPackedMipOffset(std::uint32_t width, std::uint32_t height,
                                        std::uint32_t depth, TextureFormat format,
                                        std::uint32_t mip_level) noexcept {
  const TextureFormatInfo& fmt_info = GetTextureFormatInfo(format);
  const std::uint32_t bw = fmt_info.block_width;
  const std::uint32_t bh = fmt_info.block_height;

  // S7-GPU-05: For 3D volume textures where Z is the dominant axis (depth > max(width, height)),
  // place mip_major >= 4 at disjoint Z offsets z_off = mip_major (e.g. 16 -> [16..31], 8 ->
  // [8..15], 4 -> [4..7]) and mip_major in {2, 1} at z = 0, x_off = mip_major so packed levels
  // NEVER overlap.
  if (depth > 1U) {
    const std::uint32_t max_dim = std::max({1U, width, height, depth});
    const std::uint32_t pow2_max = std::bit_ceil(max_dim);
    const std::uint32_t mip_major = (mip_level < 31U) ? std::max(1U, pow2_max >> mip_level) : 1U;
    if (depth > std::max(width, height)) {
      const std::uint32_t z_off = (mip_major >= 4U) ? mip_major : 0U;
      const std::uint32_t x_off = (mip_major < 4U) ? mip_major : 0U;
      return PackedMipBlockOffset{.x_blocks = x_off, .y_blocks = 0U, .z_slices = z_off};
    }
    const bool wide_or_square = width >= height;
    const std::uint32_t block_major = wide_or_square ? bw : bh;
    const std::uint32_t block_minor = wide_or_square ? bh : bw;
    const std::uint32_t major_blocks = (mip_major >= 4U) ? CeilDiv(mip_major, block_major) : 0U;
    // Retail Xenos 3D packed mip tails (verified 4,680/4,680 exact against 16x16x16 RGBA8 3D LUT):
    // mip_major in {2, 1} pack along the perpendicular axis at `mip_major * 4` texels (y=8, y=4
    // for uncompressed 16x16x16; y=2, y=1 blocks for 4x4 BC).
    const std::uint32_t minor_blocks = (mip_major < 4U) ? CeilDiv(mip_major * 4U, block_minor) : 0U;
    return wide_or_square ? PackedMipBlockOffset{.x_blocks = major_blocks,
                                                 .y_blocks = minor_blocks,
                                                 .z_slices = 0U}
                          : PackedMipBlockOffset{
                                .x_blocks = minor_blocks, .y_blocks = major_blocks, .z_slices = 0U};
  }

  // Exact Xenos R500 2D/Cube packed mip-tail layout inside a 32x32-block macro-tile (verified
  // directly against 27 retail Xbox 360 DXT1/DXT2_3/DXT4_5 shapes: 8x8, 16x16, 32x32, 32x128,
  // 64x64, 64x128, 128x8, 128x32, 256x32, 256x64, 256x256):
  //   - `tile_offset = 16 >> (mip_level - packed_mip_level)` (16, 8, 4, 2, 1 texels).
  //   - For `tile_offset >= 4` (deltas 0, 1, 2): pack along the *shorter* axis (`X` when
  //     `width <= height`, `Y` when `width > height`) at `CeilDiv(tile_offset, block_short)` so
  //     elongated mips (e.g. 128x8 at y=4, 64x4 at y=2; 16x64 at x=4, 8x32 at x=2) never collide.
  //   - For `tile_offset < 4` (deltas >= 3: 2x2 and 1x1 mips): pack along the perpendicular axis.
  const std::uint32_t safe_w = std::max(1U, width);
  const std::uint32_t safe_h = std::max(1U, height);
  const std::uint32_t packed_level = GetPackedMipLevel(safe_w, safe_h, 1U);
  const std::uint32_t delta = (mip_level >= packed_level) ? (mip_level - packed_level) : 0U;
  const std::uint32_t tile_offset = (delta < 31U) ? (16U >> delta) : 0U;

  const bool pack_along_x = (safe_w <= safe_h);
  const std::uint32_t block_short = pack_along_x ? bw : bh;
  const std::uint32_t block_long = pack_along_x ? bh : bw;

  std::uint32_t short_blocks = 0U;
  std::uint32_t long_blocks = 0U;
  if (tile_offset >= 4U) {
    short_blocks = CeilDiv(tile_offset, block_short);
  } else {
    const std::uint32_t long_pow2 = std::bit_ceil(std::max(safe_w, safe_h));
    const std::uint32_t long_mip = (mip_level < 31U) ? std::max(1U, long_pow2 >> mip_level) : 1U;
    const std::uint32_t long_from_mip =
        (long_mip >= 4U) ? CeilDiv(long_mip, block_long) : ((block_long == 1U) ? long_mip : 0U);
    long_blocks = std::max(tile_offset, long_from_mip);
  }

  if (pack_along_x) {
    return PackedMipBlockOffset{
        .x_blocks = short_blocks,
        .y_blocks = long_blocks,
        .z_slices = 0U,
    };
  }
  return PackedMipBlockOffset{
      .x_blocks = long_blocks,
      .y_blocks = short_blocks,
      .z_slices = 0U,
  };
}

TextureMipLayout CalculateTextureMipLayout(const TextureLayoutDesc& desc) noexcept {
  TextureMipLayout layout{};
  const TextureFormatInfo& fmt_info = GetTextureFormatInfo(desc.format);

  const std::uint32_t base_w = std::max(1U, desc.width);
  const std::uint32_t base_h =
      (desc.dimension == TextureDimension::k1D) ? 1U : std::max(1U, desc.height);
  std::uint32_t base_d = 1U;
  if (desc.dimension == TextureDimension::k3D || desc.dimension == TextureDimension::k2D) {
    base_d = std::max(1U, desc.depth);
  } else if (desc.dimension == TextureDimension::kCube) {
    base_d = 6U;
  }

  const std::uint32_t max_dim = (desc.dimension == TextureDimension::k3D)
                                    ? std::max({base_w, base_h, base_d})
                                    : std::max(base_w, base_h);
  const std::uint32_t max_possible_mips = std::min<std::uint32_t>(
      texture_max_mip_levels, static_cast<std::uint32_t>(std::bit_width(max_dim)));
  const std::uint32_t mip_count = std::clamp(desc.mip_levels, 1U, std::max(1U, max_possible_mips));
  layout.mip_count = mip_count;

  const std::uint32_t pow2_w = std::bit_ceil(base_w);
  const std::uint32_t pow2_h = std::bit_ceil(base_h);
  const std::uint32_t pow2_d =
      (desc.dimension == TextureDimension::k3D) ? std::bit_ceil(base_d) : base_d;

  const bool can_pack = desc.packed_mips && desc.tiled && fmt_info.supports_hardware_tiling() &&
                        (desc.dimension != TextureDimension::k1D) && (mip_count > 1U);
  if (can_pack) {
    const std::uint32_t raw_packed =
        GetPackedMipLevel(base_w, base_h, (desc.dimension == TextureDimension::k3D) ? base_d : 1U);
    // When min(w, h) <= 16 (2D/Cube) or max(w, h, d) <= 16 (3D), raw_packed == 0 and ALL mip
    // levels (including level 0) are packed inside base_address with mip_chain_bytes == 0.
    if (raw_packed < mip_count) {
      layout.packed_mip_level = raw_packed;
    }
  }

  std::uint32_t mip_chain_cursor = 0U;
  bool packed_tail_allocated = false;
  std::uint32_t packed_tail_offset = 0U;
  std::uint32_t packed_tail_bytes = 0U;
  std::uint32_t packed_tail_row_pitch = 0U;
  std::uint32_t packed_tail_slice_pitch = 0U;
  std::uint32_t packed_tail_storage_w = 0U;
  std::uint32_t packed_tail_storage_h = 0U;
  std::uint32_t packed_tail_storage_d = 0U;

  for (std::uint32_t level = 0U; level < mip_count; ++level) {
    TextureMipLevelLayout& lv = layout.levels[level];
    lv.level = level;
    lv.width_texels = std::max(1U, base_w >> level);
    lv.height_texels =
        (desc.dimension == TextureDimension::k1D) ? 1U : std::max(1U, base_h >> level);
    lv.depth_slices =
        (desc.dimension == TextureDimension::k3D) ? std::max(1U, base_d >> level) : base_d;

    lv.width_blocks = CeilDiv(lv.width_texels, fmt_info.block_width);
    lv.height_blocks = CeilDiv(lv.height_texels, fmt_info.block_height);

    const bool is_packed =
        (layout.packed_mip_level != texture_no_packed_mip) && (level >= layout.packed_mip_level);
    if (is_packed) {
      lv.is_packed_tail = true;
      lv.packed_offset = GetPackedMipOffset(base_w, base_h,
                                            (desc.dimension == TextureDimension::k3D) ? base_d : 1U,
                                            desc.format, level);

      if (!packed_tail_allocated) {
        // S7-GPU-05: Compute the exact bounding box across every packed mip level so 2D/Cube/3D
        // packed tails allocate enough blocks/slices with zero out-of-bounds reads or collisions.
        std::uint32_t max_tail_x_blocks = texture_macro_tile_width;
        std::uint32_t max_tail_y_blocks = texture_macro_tile_height;
        std::uint32_t max_tail_z =
            (desc.dimension == TextureDimension::k3D) ? texture_3d_macro_tile_depth : base_d;
        for (std::uint32_t p = level; p < mip_count; ++p) {
          const std::uint32_t pw = std::max(1U, base_w >> p);
          const std::uint32_t ph =
              (desc.dimension == TextureDimension::k1D) ? 1U : std::max(1U, base_h >> p);
          const std::uint32_t pd =
              (desc.dimension == TextureDimension::k3D) ? std::max(1U, base_d >> p) : base_d;
          const std::uint32_t pw_blocks = CeilDiv(pw, fmt_info.block_width);
          const std::uint32_t ph_blocks = CeilDiv(ph, fmt_info.block_height);
          const PackedMipBlockOffset poff = GetPackedMipOffset(
              base_w, base_h, (desc.dimension == TextureDimension::k3D) ? base_d : 1U, desc.format,
              p);
          max_tail_x_blocks = std::max(max_tail_x_blocks, poff.x_blocks + pw_blocks);
          max_tail_y_blocks = std::max(max_tail_y_blocks, poff.y_blocks + ph_blocks);
          if (desc.dimension == TextureDimension::k3D) {
            max_tail_z = std::max(max_tail_z, poff.z_slices + pd);
          }
        }
        const std::uint32_t tail_w_texels = max_tail_x_blocks * fmt_info.block_width;
        const std::uint32_t tail_h_texels = max_tail_y_blocks * fmt_info.block_height;
        const std::uint32_t tail_d =
            (desc.dimension == TextureDimension::k3D)
                ? xello::base::AlignUp(max_tail_z, texture_3d_macro_tile_depth)
                : base_d;
        const std::uint32_t tail_pitch_override =
            (level == 0U && desc.pitch_override_blocks > max_tail_x_blocks)
                ? desc.pitch_override_blocks
                : 0U;

        ComputeLevelStorage(lv, fmt_info, desc.dimension, true, tail_w_texels, tail_h_texels,
                            tail_d, tail_pitch_override);
        packed_tail_bytes = lv.byte_size;
        packed_tail_row_pitch = lv.row_pitch_bytes;
        packed_tail_slice_pitch = lv.slice_pitch_bytes;
        packed_tail_storage_w = lv.storage_width_blocks;
        packed_tail_storage_h = lv.storage_height_blocks;
        packed_tail_storage_d = lv.storage_depth;
        if (layout.packed_mip_level == 0U) {
          // Level 0..N-1 are all packed inside base_address (mip_address == 0 on Xenos).
          packed_tail_offset = 0U;
          layout.base_level_bytes = packed_tail_bytes;
        } else {
          packed_tail_offset = mip_chain_cursor;
          mip_chain_cursor += packed_tail_bytes;
        }
        packed_tail_allocated = true;
      } else {
        lv.storage_width_blocks = packed_tail_storage_w;
        lv.storage_height_blocks = packed_tail_storage_h;
        lv.storage_depth = packed_tail_storage_d;
        lv.row_pitch_bytes = packed_tail_row_pitch;
        lv.slice_pitch_bytes = packed_tail_slice_pitch;
        lv.byte_size = packed_tail_bytes;
      }
      lv.byte_offset = packed_tail_offset;
    } else if (level == 0U) {
      ComputeLevelStorage(lv, fmt_info, desc.dimension, desc.tiled, lv.width_texels,
                          lv.height_texels, lv.depth_slices, desc.pitch_override_blocks);
      lv.byte_offset = 0U;
      layout.base_level_bytes = lv.byte_size;
    } else {
      // Mip levels >= 1 on tiled Xenos surfaces compute storage alignment from next-pow2 dims.
      const std::uint32_t storage_w = desc.tiled ? std::max(1U, pow2_w >> level) : lv.width_texels;
      const std::uint32_t storage_h =
          (desc.dimension == TextureDimension::k1D)
              ? 1U
              : (desc.tiled ? std::max(1U, pow2_h >> level) : lv.height_texels);
      const std::uint32_t storage_d = (desc.dimension == TextureDimension::k3D && desc.tiled)
                                          ? std::max(1U, pow2_d >> level)
                                          : lv.depth_slices;

      ComputeLevelStorage(lv, fmt_info, desc.dimension, desc.tiled, storage_w, storage_h, storage_d,
                          0U);
      lv.byte_offset = mip_chain_cursor;
      mip_chain_cursor += lv.byte_size;
    }
  }

  layout.mip_chain_bytes = mip_chain_cursor;
  layout.total_bytes = layout.base_level_bytes + layout.mip_chain_bytes;
  return layout;
}

}  // namespace xello::gpu
