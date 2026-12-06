// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/metal4/texture_cache.h"

#include "metal4_internal.h"
#include "texture/texture_compute_types.h"
#include "xello/base/bit_ops.h"
#include "xello/base/clock.h"
#include "xello/base/crc32.h"
#include "xello/base/cvar.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/memory/dirty_tracker.h"
#include "xello/memory/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace xello::gpu::metal4 {

namespace {

constexpr std::uint32_t k_max_texture_dim = 8192U;
constexpr std::size_t k_min_staging_bytes = 256ULL * 1024ULL;
constexpr std::size_t k_staging_trim_capacity_threshold = 16ULL * 1024ULL * 1024ULL;
constexpr std::size_t k_staging_trim_low_usage_threshold = 4ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t k_staging_trim_idle_threshold = 120ULL;
constexpr std::uint64_t k_default_texture_cache_budget_mib = 1536ULL;
constexpr std::uint64_t k_min_texture_cache_budget_mib = 64ULL;
constexpr std::uint64_t k_max_texture_cache_budget_mib = 8192ULL;
constexpr std::uint64_t k_bytes_per_mib = 1024ULL * 1024ULL;

std::mutex g_texture_cache_cvar_mutex;
std::atomic<bool> g_texture_cache_cvars_registered{false};
std::atomic<std::uint64_t> g_cached_texture_cache_budget_mib{k_default_texture_cache_budget_mib};

[[nodiscard]] constexpr std::uint64_t ClampTextureCacheBudgetMib(std::uint64_t mib) noexcept {
  return std::clamp<std::uint64_t>(mib, k_min_texture_cache_budget_mib,
                                   k_max_texture_cache_budget_mib);
}

struct TextureCacheKey {
  std::uint32_t base_address = 0U;
  std::uint32_t mip_address = 0U;
  std::uint16_t width = 1U;
  std::uint16_t height = 1U;
  std::uint16_t depth = 1U;
  std::uint8_t mip_levels = 1U;
  TextureDimension dimension = TextureDimension::k2D;
  TextureFormat format = TextureFormat::k_8_8_8_8;
  Endian endian = Endian::kNone;
  bool tiled = true;
  bool packed_mips = true;
  bool is_2d_array = false;
  bool is_integer = false;
  std::int8_t int_exp_adjust = 0;
  std::uint8_t sign_bits = 0U;
  std::uint16_t pitch_tiles = 0U;

  [[nodiscard]] constexpr bool operator==(const TextureCacheKey&) const noexcept = default;
};

struct TextureCacheKeyHash {
  [[nodiscard]] std::size_t operator()(const TextureCacheKey& k) const noexcept {
    std::uint64_t h = (static_cast<std::uint64_t>(k.base_address) << 32U) | k.mip_address;
    h ^= (static_cast<std::uint64_t>(k.width) << 0U) |
         (static_cast<std::uint64_t>(k.height) << 16U) |
         (static_cast<std::uint64_t>(k.depth) << 32U) |
         (static_cast<std::uint64_t>(k.mip_levels) << 48U) |
         (static_cast<std::uint64_t>(k.dimension) << 56U);
    const std::uint64_t meta =
        static_cast<std::uint64_t>(k.format) | (static_cast<std::uint64_t>(k.endian) << 8U) |
        (k.tiled ? (1ULL << 10U) : 0ULL) | (k.packed_mips ? (1ULL << 11U) : 0ULL) |
        (k.is_2d_array ? (1ULL << 12U) : 0ULL) | (k.is_integer ? (1ULL << 13U) : 0ULL) |
        (static_cast<std::uint64_t>(k.pitch_tiles) << 16U) |
        (static_cast<std::uint64_t>(k.sign_bits) << 32U) |
        (static_cast<std::uint64_t>(static_cast<std::uint8_t>(k.int_exp_adjust)) << 40U);
    h ^= meta * 0x9E3779B97F4A7C15ULL;
    return std::hash<std::uint64_t>{}(h);
  }
};

struct SamplerKey {
  std::uint8_t clamp_x = 0U;
  std::uint8_t clamp_y = 0U;
  std::uint8_t clamp_z = 0U;
  std::uint8_t min_filter = 1U;
  std::uint8_t mag_filter = 1U;
  std::uint8_t mip_filter = 2U;
  std::uint8_t max_aniso = 1U;
  std::uint8_t border_color = 0U;
  std::uint8_t mip_max_level = 15U;

  [[nodiscard]] constexpr bool operator==(const SamplerKey&) const noexcept = default;
};

struct SamplerKeyHash {
  [[nodiscard]] std::size_t operator()(const SamplerKey& k) const noexcept {
    const std::uint64_t packed = static_cast<std::uint64_t>(k.clamp_x) |
                                 (static_cast<std::uint64_t>(k.clamp_y) << 8U) |
                                 (static_cast<std::uint64_t>(k.clamp_z) << 16U) |
                                 (static_cast<std::uint64_t>(k.min_filter) << 24U) |
                                 (static_cast<std::uint64_t>(k.mag_filter) << 32U) |
                                 (static_cast<std::uint64_t>(k.mip_filter) << 40U) |
                                 (static_cast<std::uint64_t>(k.max_aniso) << 48U) |
                                 (static_cast<std::uint64_t>(k.border_color) << 56U);
    return std::hash<std::uint64_t>{}(
        packed ^ (static_cast<std::uint64_t>(k.mip_max_level) * 0x9E3779B97F4A7C15ULL));
  }
};

struct CachedTextureEntry {
  TextureCacheKey key{};
  TextureMipLayout layout{};
  id<MTLTexture> texture = nil;
  id<MTLTexture> swizzled_view = nil;
  std::uint32_t swizzled_view_word = 0xFFFFFFFFU;
  MTLPixelFormat host_format = MTLPixelFormatRGBA8Unorm;
  MTLTextureType host_type = MTLTextureType2D;
  std::uint32_t persistent_view_slot = 0U;
  MTLResourceID default_view_id{};
  std::uint32_t default_swizzle_word = 0x688U;
  float default_min_lod = 0.0F;
  std::uint64_t resident_bytes = 0U;
  std::uint32_t base_crc32 = 0U;
  std::uint32_t mip_crc32 = 0U;
  std::uint64_t base_epoch_sum = 0U;
  std::uint64_t mip_epoch_sum = 0U;
  std::uint64_t base_gpu_epoch_sum = 0U;
  std::uint64_t mip_gpu_epoch_sum = 0U;
  bool crc_valid = true;
  bool pending_gpu_upload = false;
  std::uint64_t last_used_seq = 0U;
  std::uint64_t last_used_fence = 0U;
};

[[nodiscard]] MTLTextureSwizzle ToMtlSwizzle(SwizzleChannel ch) noexcept {
  switch (ch) {
    case SwizzleChannel::kRed:
      return MTLTextureSwizzleRed;
    case SwizzleChannel::kGreen:
      return MTLTextureSwizzleGreen;
    case SwizzleChannel::kBlue:
      return MTLTextureSwizzleBlue;
    case SwizzleChannel::kAlpha:
      return MTLTextureSwizzleAlpha;
    case SwizzleChannel::kZero:
      return MTLTextureSwizzleZero;
    case SwizzleChannel::kOne:
      return MTLTextureSwizzleOne;
  }
  return MTLTextureSwizzleZero;
}

[[nodiscard]] MTLTextureSwizzleChannels ComposeMtlSwizzle(
    const std::array<SwizzleChannel, 4U>& fmt_default, std::uint32_t fetch_swizzle_word) noexcept {
  const auto fetch = DecodeTextureSwizzle(fetch_swizzle_word);
  const auto resolve = [&](SwizzleChannel lane) noexcept -> MTLTextureSwizzle {
    const auto idx = static_cast<std::uint32_t>(lane);
    if (idx < 4U) {
      return ToMtlSwizzle(fmt_default[idx]);
    }
    return ToMtlSwizzle(lane);
  };
  return MTLTextureSwizzleChannelsMake(resolve(fetch[0]), resolve(fetch[1]), resolve(fetch[2]),
                                       resolve(fetch[3]));
}

[[nodiscard]] constexpr std::uint8_t PackTextureSignBits(const TextureFetchConstant& tfc) noexcept {
  return static_cast<std::uint8_t>(xello::base::ExtractBits(tfc.words[0], 2U, 8U));
}

[[nodiscard]] constexpr TextureSign ChannelSignAt(std::uint8_t sign_bits,
                                                  std::uint32_t channel) noexcept {
  return static_cast<TextureSign>((static_cast<std::uint32_t>(sign_bits) >> (channel * 2U)) & 0x3U);
}

[[nodiscard]] constexpr bool AllChannelsHaveSign(std::uint8_t sign_bits,
                                                 std::uint32_t channel_count,
                                                 TextureSign expected) noexcept {
  for (std::uint32_t i = 0U; i < channel_count; ++i) {
    if (ChannelSignAt(sign_bits, i) != expected) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] constexpr bool AnyChannelNonUnsigned(std::uint8_t sign_bits,
                                                   std::uint32_t channel_count) noexcept {
  for (std::uint32_t i = 0U; i < channel_count; ++i) {
    if (ChannelSignAt(sign_bits, i) != TextureSign::kUnsigned) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] MTLPixelFormat MapHostTexturePixelFormat(TextureFormat fmt, std::uint8_t sign_bits,
                                                       bool is_integer, std::int8_t int_exp_adjust,
                                                       bool supports_bc) noexcept {
  const TextureFormatInfo& info = GetTextureFormatInfo(fmt);
  switch (info.decode_mode) {
    case DecodeMode::kNativeBC:
      if (supports_bc) {
        switch (fmt) {
          case TextureFormat::k_DXT1:
          case TextureFormat::k_DXT1_AS_16_16_16_16:
            return MTLPixelFormatBC1_RGBA;
          case TextureFormat::k_DXT2_3:
          case TextureFormat::k_DXT2_3_AS_16_16_16_16:
            return MTLPixelFormatBC2_RGBA;
          case TextureFormat::k_DXT4_5:
          case TextureFormat::k_DXT4_5_AS_16_16_16_16:
            return MTLPixelFormatBC3_RGBA;
          case TextureFormat::k_DXT5A:
            return (ChannelSignAt(sign_bits, 0U) == TextureSign::kSigned)
                       ? MTLPixelFormatBC4_RSnorm
                       : MTLPixelFormatBC4_RUnorm;
          case TextureFormat::k_DXN:
            return (ChannelSignAt(sign_bits, 0U) == TextureSign::kSigned ||
                    ChannelSignAt(sign_bits, 1U) == TextureSign::kSigned)
                       ? MTLPixelFormatBC5_RGSnorm
                       : MTLPixelFormatBC5_RGUnorm;
          default:
            break;
        }
      }
      return MTLPixelFormatRGBA8Unorm;
    case DecodeMode::kComputeCtx1:
    case DecodeMode::kComputeDxt3AAs1111:
      return MTLPixelFormatRGBA8Unorm;
    case DecodeMode::kComputeDxt3A:
      return MTLPixelFormatR8Unorm;
    case DecodeMode::kDirectCopy:
    case DecodeMode::kComputeConvert:
      if (is_integer) {
        // S7-GPU-05: Uncompressed SQ_TEX_3::num_format == 1 (integer) textures are decoded &
        // scaled by `ldexp(val, int_exp_adjust)` in tex_untile.metal into float storage so values
        // outside [-1, 1] are never clamped. Keep ALL 16-bit and 32-bit integer formats in FP32
        // (even when `int_exp_adjust < 0`) so 16-bit mantissas are never truncated by FP16's
        // 11-bit significand or flushed to subnormal/zero when `int_exp_adjust < -14`. Only 8-bit
        // integer textures with `-14 <= int_exp_adjust < 0` fit losslessly in FP16.
        const bool use_fp16_for_8bit = (int_exp_adjust < 0 && int_exp_adjust >= -14);
        switch (fmt) {
          case TextureFormat::k_32:
          case TextureFormat::k_32_FLOAT:
          case TextureFormat::k_16:
          case TextureFormat::k_16_MPEG:
          case TextureFormat::k_16_INTERLACED:
          case TextureFormat::k_16_MPEG_INTERLACED:
          case TextureFormat::k_16_EXPAND:
            return MTLPixelFormatR32Float;
          case TextureFormat::k_32_32:
          case TextureFormat::k_32_32_FLOAT:
          case TextureFormat::k_16_16:
          case TextureFormat::k_16_16_MPEG:
          case TextureFormat::k_16_16_MPEG_INTERLACED:
          case TextureFormat::k_16_16_EXPAND:
            return MTLPixelFormatRG32Float;
          case TextureFormat::k_32_32_32_FLOAT:
          case TextureFormat::k_32_32_32_32:
          case TextureFormat::k_32_32_32_32_FLOAT:
          case TextureFormat::k_16_16_16_16:
          case TextureFormat::k_16_16_16_16_EXPAND:
            return MTLPixelFormatRGBA32Float;
          case TextureFormat::k_1_REVERSE:
          case TextureFormat::k_1:
          case TextureFormat::k_8:
          case TextureFormat::k_8_A:
          case TextureFormat::k_8_B:
          case TextureFormat::k_8_INTERLACED:
            return use_fp16_for_8bit ? MTLPixelFormatR16Float : MTLPixelFormatR32Float;
          case TextureFormat::k_8_8:
            return use_fp16_for_8bit ? MTLPixelFormatRG16Float : MTLPixelFormatRG32Float;
          case TextureFormat::k_8_8_8_8:
          case TextureFormat::k_8_8_8_8_A:
            return use_fp16_for_8bit ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA32Float;
          default:
            return MTLPixelFormatRGBA32Float;
        }
      }
      switch (fmt) {
        case TextureFormat::k_24_8:
        case TextureFormat::k_24_8_FLOAT:
          // Preserve full 24-bit depth (R) and 8-bit stencil (G) without 8-bit truncation.
          return MTLPixelFormatRG32Float;
        case TextureFormat::k_1_REVERSE:
        case TextureFormat::k_1:
        case TextureFormat::k_8:
        case TextureFormat::k_8_A:
        case TextureFormat::k_8_B:
        case TextureFormat::k_8_INTERLACED: {
          TextureSign eff_sign = ChannelSignAt(sign_bits, 0U);
          if (fmt == TextureFormat::k_8_A &&
              ChannelSignAt(sign_bits, 3U) != TextureSign::kUnsigned) {
            eff_sign = ChannelSignAt(sign_bits, 3U);
          } else if (fmt == TextureFormat::k_8_B &&
                     ChannelSignAt(sign_bits, 2U) != TextureSign::kUnsigned) {
            eff_sign = ChannelSignAt(sign_bits, 2U);
          }
          if (eff_sign == TextureSign::kSigned) {
            return MTLPixelFormatR8Snorm;
          }
          return (eff_sign == TextureSign::kUnsigned) ? MTLPixelFormatR8Unorm
                                                      : MTLPixelFormatR16Float;
        }
        case TextureFormat::k_8_8:
          if (AllChannelsHaveSign(sign_bits, 2U, TextureSign::kUnsigned)) {
            return MTLPixelFormatRG8Unorm;
          }
          if (AllChannelsHaveSign(sign_bits, 2U, TextureSign::kSigned)) {
            return MTLPixelFormatRG8Snorm;
          }
          return MTLPixelFormatRG16Float;
        case TextureFormat::k_8_8_8_8:
        case TextureFormat::k_8_8_8_8_A:
          if (AllChannelsHaveSign(sign_bits, 4U, TextureSign::kUnsigned)) {
            return MTLPixelFormatRGBA8Unorm;
          }
          if (AllChannelsHaveSign(sign_bits, 4U, TextureSign::kSigned)) {
            return MTLPixelFormatRGBA8Snorm;
          }
          // Mixed signed/unsigned, unsigned-biased, or PWL gamma decode needs FP16 precision.
          return MTLPixelFormatRGBA16Float;
        case TextureFormat::k_16:
        case TextureFormat::k_16_MPEG:
        case TextureFormat::k_16_INTERLACED:
        case TextureFormat::k_16_MPEG_INTERLACED:
          return AnyChannelNonUnsigned(sign_bits, 1U) ? MTLPixelFormatR16Float
                                                      : MTLPixelFormatR16Unorm;
        case TextureFormat::k_16_16:
        case TextureFormat::k_16_16_MPEG:
        case TextureFormat::k_16_16_MPEG_INTERLACED:
          return AnyChannelNonUnsigned(sign_bits, 2U) ? MTLPixelFormatRG16Float
                                                      : MTLPixelFormatRG16Unorm;
        case TextureFormat::k_16_16_16_16:
          return AnyChannelNonUnsigned(sign_bits, 4U) ? MTLPixelFormatRGBA16Float
                                                      : MTLPixelFormatRGBA16Unorm;
        case TextureFormat::k_16_FLOAT:
        case TextureFormat::k_16_EXPAND:
          return MTLPixelFormatR16Float;
        case TextureFormat::k_16_16_FLOAT:
        case TextureFormat::k_16_16_EXPAND:
        case TextureFormat::k_16_16_EDRAM:
          return MTLPixelFormatRG16Float;
        case TextureFormat::k_16_16_16_16_FLOAT:
        case TextureFormat::k_16_16_16_16_EXPAND:
        case TextureFormat::k_16_16_16_16_EDRAM:
        case TextureFormat::k_2_10_10_10_FLOAT_EDRAM:
        case TextureFormat::k_8_8_8_8_GAMMA_EDRAM:
        case TextureFormat::k_8_8_8_8_AS_16_16_16_16:
        case TextureFormat::k_2_10_10_10_AS_16_16_16_16:
        case TextureFormat::k_10_11_11_AS_16_16_16_16:
        case TextureFormat::k_11_11_10_AS_16_16_16_16:
        case TextureFormat::k_10_11_11:
        case TextureFormat::k_11_11_10:
          return MTLPixelFormatRGBA16Float;
        case TextureFormat::k_2_10_10_10:
          return AnyChannelNonUnsigned(sign_bits, 4U) ? MTLPixelFormatRGBA16Float
                                                      : MTLPixelFormatRGB10A2Unorm;
        case TextureFormat::k_32:
        case TextureFormat::k_32_FLOAT:
          return MTLPixelFormatR32Float;
        case TextureFormat::k_32_32:
        case TextureFormat::k_32_32_FLOAT:
          return MTLPixelFormatRG32Float;
        case TextureFormat::k_32_32_32_FLOAT:
        case TextureFormat::k_32_32_32_32:
        case TextureFormat::k_32_32_32_32_FLOAT:
          return MTLPixelFormatRGBA32Float;
        case TextureFormat::k_Cr_Y1_Cb_Y0_REP:
        case TextureFormat::k_Y1_Cr_Y0_Cb_REP:
          return AnyChannelNonUnsigned(sign_bits, 3U) ? MTLPixelFormatRGBA16Float
                                                      : MTLPixelFormatRGBA8Unorm;
        default:
          return AnyChannelNonUnsigned(sign_bits, 4U) ? MTLPixelFormatRGBA16Float
                                                      : MTLPixelFormatRGBA8Unorm;
      }
  }
  return MTLPixelFormatRGBA8Unorm;
}

[[nodiscard]] MTLTextureType MapHostTextureType(TextureDimension dim, bool is_2d_array) noexcept {
  switch (dim) {
    case TextureDimension::k1D:
      return MTLTextureType1D;
    case TextureDimension::k2D:
      return is_2d_array ? MTLTextureType2DArray : MTLTextureType2D;
    case TextureDimension::k3D:
      return MTLTextureType3D;
    case TextureDimension::kCube:
      return MTLTextureTypeCube;
  }
  return MTLTextureType2D;
}

[[nodiscard]] constexpr std::uint32_t SliceCountForKey(const TextureCacheKey& key) noexcept {
  if (key.dimension == TextureDimension::kCube) {
    return 6U;
  }
  if (key.is_2d_array) {
    return std::max<std::uint32_t>(1U, key.depth);
  }
  return 1U;
}

[[nodiscard]] MTLSamplerAddressMode MapXenosClampMode(std::uint8_t mode) noexcept {
  switch (mode & 7U) {
    case 0U:  // Wrap / Repeat
      return MTLSamplerAddressModeRepeat;
    case 1U:  // Mirror
      return MTLSamplerAddressModeMirrorRepeat;
    case 2U:  // ClampLastTexel
    case 4U:  // ClampHalfway
      return MTLSamplerAddressModeClampToEdge;
    case 3U:  // MirrorOnceLastTexel
    case 5U:  // MirrorOnceHalfway
      return MTLSamplerAddressModeMirrorClampToEdge;
    case 6U:  // ClampBorder
    case 7U:  // MirrorOnceBorder
      return MTLSamplerAddressModeClampToBorderColor;
    default:
      return MTLSamplerAddressModeClampToEdge;
  }
}

[[nodiscard]] SamplerKey ExtractSamplerKey(const TextureFetchConstant& tfc) noexcept {
  SamplerKey key{};
  key.clamp_x = static_cast<std::uint8_t>(tfc.clamp_x());
  key.clamp_y = static_cast<std::uint8_t>(tfc.clamp_y());
  key.clamp_z = static_cast<std::uint8_t>(tfc.clamp_z());
  std::uint32_t mag_f = tfc.mag_filter();
  std::uint32_t min_f = tfc.min_filter();
  if (tfc.dimension() == TextureDimension::k3D) {
    // If XY filter is point (0) and Z volume filter is linear (1), upgrade MTLSamplerState to
    // linear only when XY is also linear; mixed XY-linear + Z-point is handled in MSL via
    // xenos_vol_z_coord slice-center snapping so XY stays hardware bilinear!
    if (mag_f == 0U && tfc.vol_mag_filter() == 1U && min_f == 1U) {
      mag_f = 1U;
    }
  }
  key.mag_filter = static_cast<std::uint8_t>(mag_f);
  key.min_filter = static_cast<std::uint8_t>(min_f);
  key.mip_filter = static_cast<std::uint8_t>(tfc.mip_filter());
  const std::uint32_t aniso_raw = tfc.aniso_filter();
  key.max_aniso =
      (aniso_raw >= 1U && aniso_raw <= 4U) ? static_cast<std::uint8_t>(1U << aniso_raw) : 1U;
  key.border_color = static_cast<std::uint8_t>(tfc.border_color());
  // Clamp lodMaxClamp >= mip_min_level so view minLOD never exceeds sampler lodMaxClamp.
  const std::uint32_t max_lod = std::max(tfc.mip_min_level(), tfc.mip_max_level());
  key.mip_max_level = static_cast<std::uint8_t>(std::min<std::uint32_t>(max_lod, 15U));
  return key;
}

[[nodiscard]] TextureCacheKey BuildCacheKey(const TextureFetchConstant& tfc) noexcept {
  TextureCacheKey key{};
  key.base_address = tfc.base_address() & xello::memory::physical_address_mask;
  key.mip_address = tfc.mip_address() & xello::memory::physical_address_mask;
  key.dimension = tfc.dimension();
  key.format = tfc.format();
  key.endian = tfc.endian();
  key.tiled = tfc.tiled();
  key.packed_mips = tfc.packed_mips();
  key.pitch_tiles = static_cast<std::uint16_t>(tfc.pitch_tiles());
  key.sign_bits = PackTextureSignBits(tfc);
  const TextureFormatInfo& fmt_info = GetTextureFormatInfo(key.format);
  key.is_integer = TextureUsesPreappliedIntegerExpAdjust(fmt_info.is_block_compressed,
                                                         key.dimension, tfc.num_format());
  key.int_exp_adjust = key.is_integer ? static_cast<std::int8_t>(tfc.exp_adjust()) : 0;
  key.is_2d_array = false;

  switch (key.dimension) {
    case TextureDimension::k1D:
      key.width = static_cast<std::uint16_t>(std::clamp(tfc.width_1d(), 1U, k_max_texture_dim));
      key.height = 1U;
      key.depth = 1U;
      break;
    case TextureDimension::k2D:
      if (tfc.stacked() && tfc.depth_stack() > 1U) {
        key.is_2d_array = true;
        key.width =
            static_cast<std::uint16_t>(std::clamp(tfc.width_stack(), 1U, k_max_texture_dim));
        key.height =
            static_cast<std::uint16_t>(std::clamp(tfc.height_stack(), 1U, k_max_texture_dim));
        key.depth = static_cast<std::uint16_t>(std::clamp(tfc.depth_stack(), 1U, 64U));
      } else {
        key.width = static_cast<std::uint16_t>(std::clamp(tfc.width_2d(), 1U, k_max_texture_dim));
        key.height = static_cast<std::uint16_t>(std::clamp(tfc.height_2d(), 1U, k_max_texture_dim));
        key.depth = 1U;
      }
      break;
    case TextureDimension::k3D:
      key.width = static_cast<std::uint16_t>(std::clamp(tfc.width_3d(), 1U, 2048U));
      key.height = static_cast<std::uint16_t>(std::clamp(tfc.height_3d(), 1U, 2048U));
      key.depth = static_cast<std::uint16_t>(std::clamp(tfc.depth_3d(), 1U, 2048U));
      break;
    case TextureDimension::kCube:
      key.width = static_cast<std::uint16_t>(std::clamp(tfc.width_2d(), 1U, k_max_texture_dim));
      key.height = static_cast<std::uint16_t>(std::clamp(tfc.height_2d(), 1U, k_max_texture_dim));
      key.depth = 6U;
      break;
  }

  const std::uint32_t req_mips =
      (key.dimension == TextureDimension::k1D) ? 1U : std::max(1U, tfc.mip_max_level() + 1U);
  key.mip_levels =
      static_cast<std::uint8_t>(std::min<std::uint32_t>(req_mips, texture_max_mip_levels));
  return key;
}

[[nodiscard]] TextureLayoutDesc BuildLayoutDesc(const TextureCacheKey& key) noexcept {
  const TextureFormatInfo& info = GetTextureFormatInfo(key.format);
  std::uint32_t pitch_override_blocks = 0U;
  if (key.pitch_tiles != 0U && info.block_width > 0U) {
    // Both tiled and linear SQ_TEX_0::pitch_tiles encode base-level pitch in 32-texel units
    // (critical for Bink video planes & sub-allocated tiled render targets inside wider surfaces).
    const std::uint32_t pitch_texels = static_cast<std::uint32_t>(key.pitch_tiles) * 32U;
    pitch_override_blocks = (pitch_texels + info.block_width - 1U) / info.block_width;
  }
  return TextureLayoutDesc{
      .format = key.format,
      .dimension = key.dimension,
      .width = key.width,
      .height = key.height,
      .depth = (key.dimension == TextureDimension::k3D || key.is_2d_array) ? key.depth : 1U,
      .mip_levels = key.mip_levels,
      .tiled = key.tiled,
      .packed_mips = key.packed_mips,
      .pitch_override_blocks = pitch_override_blocks,
  };
}

}  // namespace

struct TextureCache::Impl {
  bool initialized = false;
  TextureCacheConfig config{};
  Metal4Context* context = nullptr;
  xello::memory::Memory* memory = nullptr;

  xello::base::CVar<std::uint64_t> cvar_budget_mib;
  xello::base::CVar<bool> cvar_clear_page_state;
  bool clear_page_state_override = false;
  bool has_clear_page_state_override = false;
  bool has_explicit_budget_override = false;

  id<MTL4Compiler> compiler = nil;
  id<MTLLibrary> untile_library = nil;
  id<MTLLibrary> decode_library = nil;

  id<MTLComputePipelineState> untile_blocks_pso = nil;
  id<MTLComputePipelineState> untile_1d_pso = nil;
  id<MTLComputePipelineState> untile_2d_pso = nil;
  id<MTLComputePipelineState> untile_3d_pso = nil;
  id<MTLComputePipelineState> decode_ctx1_pso = nil;
  id<MTLComputePipelineState> decode_ctx1_3d_pso = nil;
  id<MTLComputePipelineState> decode_dxt3a_pso = nil;
  id<MTLComputePipelineState> decode_dxt3a_1111_pso = nil;
  id<MTLComputePipelineState> decode_dxt3a_3d_pso = nil;

  // Reusable staging buffer for BC1-BC5 & 1D untile -> copyFromBuffer:toTexture:.
  id<MTLBuffer> linear_staging_buf = nil;
  std::size_t linear_staging_bytes = 0U;
  std::uint64_t linear_staging_last_used_fence = 0U;
  std::uint64_t staging_observed_frame = 0U;
  std::size_t staging_frame_peak_bytes = 0U;
  std::uint64_t staging_low_usage_frames = 0U;
  std::uint64_t staging_low_usage_resolves = 0U;
  MTLTextureViewDescriptor* reusable_view_desc = nil;

  // Per-4 KiB physical page monotonic dirty epoch table (512 KiB).
  // Preserves exact invalidation across multiple textures sharing the same 4 KiB physical page
  // even after DirtyTracker::ConsumeDirtyPagesInRange() atomically clears 0 -> 1 via SWPALB.
  std::array<std::uint32_t, xello::memory::physical_page_count_4k> page_write_epochs{};

  // Per-4 KiB physical page monotonic GPU write epoch table (512 KiB).
  // Bumped whenever an async GPU operation (eDRAM resolve, ROV resolve, MEMEXPORT) writes into
  // guest physical RAM so ValidateEntryNeedsUpload bypasses CPU FEAT_CRC32 skip (avoiding stale
  // CPU reads / CPU-GPU races before GPU fence completion).
  std::array<std::uint32_t, xello::memory::physical_page_count_4k> gpu_write_epochs{};

  std::unordered_map<TextureCacheKey, CachedTextureEntry, TextureCacheKeyHash> textures;
  std::unordered_map<SamplerKey, id<MTLSamplerState>, SamplerKeyHash> samplers;

  std::uint64_t lru_seq = 0U;
  std::uint64_t resident_bytes = 0U;
  TextureCacheStats stats{};

  [[nodiscard]] bool EffectiveClearMemoryPageState() const noexcept {
    if (has_clear_page_state_override) {
      return clear_page_state_override;
    }
    if (cvar_clear_page_state.IsValid()) {
      return cvar_clear_page_state.Get();
    }
    return config.clear_memory_page_state;
  }

  [[nodiscard]] std::uint64_t EffectiveMaxCacheBytes() const noexcept {
    if (has_explicit_budget_override) {
      return config.max_cache_bytes;
    }
    if (cvar_budget_mib.IsValid()) {
      return ClampTextureCacheBudgetMib(cvar_budget_mib.Get()) * k_bytes_per_mib;
    }
    return GetConfiguredTextureCacheBudgetBytes();
  }

  id<MTLComputePipelineState> BuildPso(id<MTLLibrary> lib, NSString* fn_name, NSString* label) {
    if (lib == nil || compiler == nil) {
      return nil;
    }
    MTL4LibraryFunctionDescriptor* fn_desc = [[MTL4LibraryFunctionDescriptor alloc] init];
    fn_desc.library = lib;
    fn_desc.name = fn_name;

    MTL4ComputePipelineDescriptor* desc = [[MTL4ComputePipelineDescriptor alloc] init];
    desc.computeFunctionDescriptor = fn_desc;
    desc.label = label;

    NSError* err = nil;
    id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:desc
                                                                  compilerTaskOptions:nil
                                                                                error:&err];
    if (pso == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu, "TextureCache: compute PSO '{}' failed: {}",
                      [fn_name UTF8String],
                      (err != nil&& err.localizedDescription != nil)
                          ? [err.localizedDescription UTF8String]
                          : "unknown");
    }
    return pso;
  }

  void SyncStagingFrameWindow() noexcept {
    if (context == nullptr || context->impl() == nullptr) {
      return;
    }
    const std::uint64_t cur_frame =
        context->impl()->stat_frames_begun.load(std::memory_order_relaxed);
    if (staging_observed_frame == 0U) {
      staging_observed_frame = cur_frame;
      return;
    }
    if (cur_frame > staging_observed_frame) {
      if (staging_frame_peak_bytes <= k_staging_trim_low_usage_threshold) {
        ++staging_low_usage_frames;
      } else {
        staging_low_usage_frames = 0U;
      }
      const std::uint64_t skipped_idle_frames = cur_frame - staging_observed_frame - 1ULL;
      staging_low_usage_frames += skipped_idle_frames;
      staging_observed_frame = cur_frame;
      staging_frame_peak_bytes = 0U;
    }
  }

  void NoteStagingUsageAndMaybeTrim(std::size_t resolve_staging_bytes) {
    SyncStagingFrameWindow();
    staging_frame_peak_bytes = std::max(staging_frame_peak_bytes, resolve_staging_bytes);
    if (staging_frame_peak_bytes > k_staging_trim_low_usage_threshold) {
      staging_low_usage_frames = 0U;
      staging_low_usage_resolves = 0U;
      stats.staging_buffer_bytes = linear_staging_bytes;
      return;
    }

    if (resolve_staging_bytes <= k_staging_trim_low_usage_threshold) {
      ++staging_low_usage_resolves;
    } else {
      staging_low_usage_resolves = 0U;
    }

    if (linear_staging_buf != nil && linear_staging_bytes > k_staging_trim_capacity_threshold) {
      const std::uint64_t effective_low_frames =
          staging_low_usage_frames +
          ((staging_frame_peak_bytes <= k_staging_trim_low_usage_threshold) ? 1ULL : 0ULL);
      if (effective_low_frames >= k_staging_trim_idle_threshold ||
          staging_low_usage_resolves >= k_staging_trim_idle_threshold) {
        context->impl()->RetireAllocation(linear_staging_buf, linear_staging_last_used_fence);
        linear_staging_buf = nil;
        linear_staging_bytes = 0U;
        linear_staging_last_used_fence = 0U;
        staging_low_usage_frames = 0U;
        staging_low_usage_resolves = 0U;
        ++stats.staging_trims;
      }
    }
    stats.staging_buffer_bytes = linear_staging_bytes;
  }

  bool EnsureStagingBuffer(std::size_t needed_bytes) {
    SyncStagingFrameWindow();
    staging_frame_peak_bytes = std::max(staging_frame_peak_bytes, needed_bytes);
    if (needed_bytes > k_staging_trim_low_usage_threshold) {
      staging_low_usage_frames = 0U;
      staging_low_usage_resolves = 0U;
    }
    if (needed_bytes <= linear_staging_bytes && linear_staging_buf != nil) {
      stats.staging_buffer_bytes = linear_staging_bytes;
      return true;
    }
    @autoreleasepool {
      id<MTLDevice> device = context->impl()->device;
      if (linear_staging_buf != nil) {
        context->impl()->RetireAllocation(linear_staging_buf, linear_staging_last_used_fence);
        linear_staging_buf = nil;
        linear_staging_last_used_fence = 0U;
      }
      const std::size_t alloc_bytes = xello::base::AlignUp(
          std::max(needed_bytes, k_min_staging_bytes), static_cast<std::size_t>(4096U));
      const MTLResourceOptions opts =
          MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
      linear_staging_buf = [device newBufferWithLength:alloc_bytes options:opts];
      if (linear_staging_buf == nil) {
        linear_staging_bytes = 0U;
        stats.staging_buffer_bytes = 0U;
        return false;
      }
      linear_staging_buf.label = @"Xello-TextureCache-UntileStaging";
      context->impl()->AddResidentAllocation(linear_staging_buf);
      linear_staging_bytes = alloc_bytes;
      stats.staging_buffer_bytes = alloc_bytes;
      return true;
    }
  }

  [[nodiscard]] std::uint64_t SumGpuWriteEpochs(std::uint32_t phys_addr,
                                                std::uint32_t byte_len) const noexcept {
    if (byte_len == 0U) {
      return 0U;
    }
    const auto start = static_cast<std::uint64_t>(phys_addr & xello::memory::physical_address_mask);
    const std::uint64_t end =
        std::min<std::uint64_t>(start + byte_len, xello::memory::physical_ram_size);
    if (start >= end) {
      return 0U;
    }
    const auto first_page = static_cast<std::uint32_t>(start >> xello::memory::guest_page_shift_4k);
    const auto last_page =
        static_cast<std::uint32_t>((end - 1ULL) >> xello::memory::guest_page_shift_4k);
    std::uint64_t sum = 0U;
    for (std::uint32_t p = first_page; p <= last_page; ++p) {
      sum += gpu_write_epochs[p];
    }
    return sum;
  }

  // Consumes dirty pages in [phys_addr, phys_addr + byte_len) via SWPALB (0 -> 1), increments
  // per-page monotonic write epochs, and returns the range's current epoch sum.
  std::uint64_t SyncAndSumEpochs(std::uint32_t phys_addr, std::uint32_t byte_len) noexcept {
    if (byte_len == 0U || memory == nullptr || !memory->IsInitialized()) {
      return 0U;
    }
    const auto start = static_cast<std::uint64_t>(phys_addr & xello::memory::physical_address_mask);
    const std::uint64_t end =
        std::min<std::uint64_t>(start + byte_len, xello::memory::physical_ram_size);
    if (start >= end) {
      return 0U;
    }

    auto& tracker = memory->dirty_tracker();
    const std::uint32_t consumed = tracker.ConsumeDirtyPagesInRange(
        static_cast<std::uint32_t>(start), static_cast<std::uint32_t>(end - start),
        [&](std::uint32_t page_idx) noexcept { ++page_write_epochs[page_idx]; });
    stats.dirty_pages_consumed += consumed;

    const auto first_page = static_cast<std::uint32_t>(start >> xello::memory::guest_page_shift_4k);
    const auto last_page =
        static_cast<std::uint32_t>((end - 1ULL) >> xello::memory::guest_page_shift_4k);
    std::uint64_t sum = 0U;
    for (std::uint32_t p = first_page; p <= last_page; ++p) {
      sum += page_write_epochs[p];
    }
    return sum;
  }

  // Hardware ARM64 FEAT_CRC32 content hash over guest physical RAM range.
  std::uint32_t ComputeGuestRangeCrc32(std::uint32_t phys_addr, std::uint32_t byte_len) noexcept {
    if (byte_len == 0U || memory == nullptr || !memory->IsInitialized()) {
      return 0U;
    }
    const auto start = static_cast<std::uint64_t>(phys_addr & xello::memory::physical_address_mask);
    const std::uint64_t clamped =
        std::min<std::uint64_t>(byte_len, xello::memory::physical_ram_size - start);
    if (clamped == 0U) {
      return 0U;
    }
    const std::uint8_t* ptr = memory->TranslatePhysical(static_cast<std::uint32_t>(start));
    stats.crc32_bytes_hashed += clamped;
    return xello::memory::DirtyTracker::HashBytes(ptr, static_cast<std::size_t>(clamped));
  }

  // Resolves effective physical base for mip level >= 1 (separate mip_address or contiguous tail).
  [[nodiscard]] std::uint32_t EffectiveMipChainBase(const TextureCacheKey& key,
                                                    const TextureMipLayout& layout) const noexcept {
    if (key.mip_address != 0U) {
      return key.mip_address;
    }
    return (key.base_address + layout.base_level_bytes) & xello::memory::physical_address_mask;
  }

  // Validates a cached entry against async GPU write epochs + 4 KiB dirty table + FEAT_CRC32.
  // Returns true if the GPU texture MUST be re-untiled; false if clean or CRC-unchanged.
  bool ValidateEntryNeedsUpload(CachedTextureEntry& entry, bool* out_crc_skipped) noexcept {
    const std::uint64_t t0 = xello::base::QueryHostUptimeNs();
    *out_crc_skipped = false;

    const std::uint32_t mip_base = EffectiveMipChainBase(entry.key, entry.layout);
    const std::uint64_t base_gpu_epoch =
        SumGpuWriteEpochs(entry.key.base_address, entry.layout.base_level_bytes);
    const std::uint64_t mip_gpu_epoch =
        (entry.layout.mip_chain_bytes > 0U)
            ? SumGpuWriteEpochs(mip_base, entry.layout.mip_chain_bytes)
            : 0U;
    const bool gpu_epoch_changed =
        (base_gpu_epoch != entry.base_gpu_epoch_sum) || (mip_gpu_epoch != entry.mip_gpu_epoch_sum);

    const std::uint64_t base_epoch =
        SyncAndSumEpochs(entry.key.base_address, entry.layout.base_level_bytes);
    const std::uint64_t mip_epoch = (entry.layout.mip_chain_bytes > 0U)
                                        ? SyncAndSumEpochs(mip_base, entry.layout.mip_chain_bytes)
                                        : 0U;

    const bool epoch_changed =
        (base_epoch != entry.base_epoch_sum) || (mip_epoch != entry.mip_epoch_sum);
    bool needs_upload = entry.pending_gpu_upload;

    if (gpu_epoch_changed) {
      // Async GPU write (eDRAM resolve / ROV resolve / MEMEXPORT) touched guest RAM pages for
      // this texture. Bypass CPU FEAT_CRC32 completely so we neither read stale pre-resolve RAM
      // nor race the GPU timeline, and mark the cached CPU digest invalid until a later CPU write.
      entry.base_gpu_epoch_sum = base_gpu_epoch;
      entry.mip_gpu_epoch_sum = mip_gpu_epoch;
      entry.base_epoch_sum = base_epoch;
      entry.mip_epoch_sum = mip_epoch;
      entry.crc_valid = false;
      entry.pending_gpu_upload = true;
      needs_upload = true;
      ++stats.gpu_write_invalidations;
    } else if (epoch_changed) {
      const std::uint32_t new_base_crc =
          ComputeGuestRangeCrc32(entry.key.base_address, entry.layout.base_level_bytes);
      const std::uint32_t new_mip_crc =
          (entry.layout.mip_chain_bytes > 0U)
              ? ComputeGuestRangeCrc32(mip_base, entry.layout.mip_chain_bytes)
              : 0U;
      entry.base_epoch_sum = base_epoch;
      entry.mip_epoch_sum = mip_epoch;

      const bool content_changed = !entry.crc_valid || (new_base_crc != entry.base_crc32) ||
                                   (new_mip_crc != entry.mip_crc32);
      if (content_changed || EffectiveClearMemoryPageState()) {
        entry.base_crc32 = new_base_crc;
        entry.mip_crc32 = new_mip_crc;
        entry.crc_valid = true;
        entry.pending_gpu_upload = true;
        needs_upload = true;
      } else if (!needs_upload) {
        ++stats.crc_validated_skips;
        *out_crc_skipped = true;
      }
    }

    const std::uint64_t dt_ns = xello::base::QueryHostUptimeNs() - t0;
    ++stats.validate_calls;
    stats.total_validate_ms += static_cast<double>(dt_ns) * 1e-6;
    stats.avg_validate_us =
        (stats.total_validate_ms * 1000.0) / static_cast<double>(stats.validate_calls);
    return needs_upload;
  }

  MTLResourceID GetOrCreateSamplerId(const TextureFetchConstant& tfc) {
    const SamplerKey skey = ExtractSamplerKey(tfc);
    if (const auto it = samplers.find(skey); it != samplers.end()) {
      return it->second.gpuResourceID;
    }

    @autoreleasepool {
      MTLSamplerDescriptor* desc = [[MTLSamplerDescriptor alloc] init];
      desc.sAddressMode = MapXenosClampMode(skey.clamp_x);
      desc.tAddressMode = MapXenosClampMode(skey.clamp_y);
      desc.rAddressMode = MapXenosClampMode(skey.clamp_z);
      desc.minFilter =
          (skey.min_filter == 0U) ? MTLSamplerMinMagFilterNearest : MTLSamplerMinMagFilterLinear;
      desc.magFilter =
          (skey.mag_filter == 0U) ? MTLSamplerMinMagFilterNearest : MTLSamplerMinMagFilterLinear;
      switch (skey.mip_filter) {
        case 0U:
          desc.mipFilter = MTLSamplerMipFilterNearest;
          break;
        case 1U:
          desc.mipFilter = MTLSamplerMipFilterLinear;
          break;
        default:
          desc.mipFilter = MTLSamplerMipFilterNotMipmapped;
          break;
      }
      desc.maxAnisotropy = std::clamp<NSUInteger>(skey.max_aniso, 1U, 16U);
      desc.lodMinClamp = 0.0F;
      desc.lodMaxClamp = static_cast<float>(skey.mip_max_level);
      // Xenos SQ_TEX_5::border_color: 0=ABGR_Black (0,0,0,0), 1=ABGR_White (1,1,1,1),
      // 2=ACBYCR_Black, 3=ACBCRY_Black. Arbitrary & YUV border colors use getBorderColorFrac.
      desc.borderColor = (skey.border_color == 1U) ? MTLSamplerBorderColorOpaqueWhite
                                                   : MTLSamplerBorderColorTransparentBlack;
      desc.supportArgumentBuffers = YES;
      desc.label = @"Xello-CachedSampler";

      id<MTLSamplerState> smp = [context->impl()->device newSamplerStateWithDescriptor:desc];
      if (smp == nil) {
        return context->impl()->default_sampler_id;
      }
      samplers.emplace(skey, smp);
      stats.sampler_cache_count = samplers.size();
      return smp.gpuResourceID;
    }
  }

  std::size_t EvictToBudgetInternal(std::uint64_t target_bytes, const TextureCacheKey* protect_key,
                                    bool reserve_one_slot = false) {
    std::size_t evicted = 0U;
    const std::uint64_t completed = context->CompletedFenceValue();
    const std::uint64_t submitted = context->LastSubmittedFenceValue();
    const std::size_t max_entries =
        reserve_one_slot ? ((config.max_cached_textures > 0U)
                                ? static_cast<std::size_t>(config.max_cached_textures - 1U)
                                : 0U)
                         : static_cast<std::size_t>(config.max_cached_textures);

    while (resident_bytes > target_bytes || textures.size() > max_entries) {
      auto candidate = textures.end();
      // Pass 1: prefer evicting entries already retired on the GPU timeline.
      for (auto it = textures.begin(); it != textures.end(); ++it) {
        if (protect_key != nullptr && it->first == *protect_key) {
          continue;
        }
        if (it->second.last_used_fence <= completed) {
          if (candidate == textures.end() ||
              it->second.last_used_seq < candidate->second.last_used_seq) {
            candidate = it;
          }
        }
      }

      // Pass 2: evict already-submitted (previous-frame) entries via the fence-tagged deferred
      // retirement queue with ZERO CPU stall.
      if (candidate == textures.end()) {
        for (auto it = textures.begin(); it != textures.end(); ++it) {
          if (protect_key != nullptr && it->first == *protect_key) {
            continue;
          }
          if (it->second.last_used_fence <= submitted) {
            if (candidate == textures.end() ||
                it->second.last_used_seq < candidate->second.last_used_seq) {
              candidate = it;
            }
          }
        }
      }

      // Pass 3: if cache capacity / byte budget is still exceeded by entries referenced in the
      // current uncommitted frame, evict the oldest non-protected entry WITHOUT blocking or calling
      // WaitForFence (eliminating the 2,000 ms uncommitted-fence self-deadlock!). Its MTLTexture
      // residency and MTLTextureViewPool slot remain alive inside Metal4Context's fence-tagged
      // DeferredRetirementQueue until `completed_fence >= retire_fence`.
      if (candidate == textures.end()) {
        for (auto it = textures.begin(); it != textures.end(); ++it) {
          if (protect_key != nullptr && it->first == *protect_key) {
            continue;
          }
          if (candidate == textures.end() ||
              it->second.last_used_seq < candidate->second.last_used_seq) {
            candidate = it;
          }
        }
        if (candidate == textures.end()) {
          break;
        }
      }

      const std::uint64_t retire_fence = candidate->second.last_used_fence;
      if (candidate->second.swizzled_view != nil) {
        context->impl()->RetireAllocation(candidate->second.swizzled_view, retire_fence);
      }
      if (candidate->second.texture != nil) {
        context->impl()->RetireAllocation(candidate->second.texture, retire_fence);
      }
      context->impl()->RetirePersistentViewSlot(candidate->second.persistent_view_slot,
                                                retire_fence);
      resident_bytes = (resident_bytes >= candidate->second.resident_bytes)
                           ? (resident_bytes - candidate->second.resident_bytes)
                           : 0U;
      textures.erase(candidate);
      ++evicted;
      ++stats.lru_evictions;
    }

    if (textures.empty()) {
      resident_bytes = 0U;
    }
    stats.cached_texture_count = textures.size();
    stats.resident_bytes = resident_bytes;
    return evicted;
  }

  // Encodes GPU compute untile/decode for every mip level (and slice for Cube) on `comp_enc`.
  bool EncodeUploadEntry(CachedTextureEntry& entry, id<MTL4ComputeCommandEncoder> comp_enc,
                         Metal4BarrierTracker* barrier_tracker, bool is_reupload,
                         std::size_t* out_staging_bytes) {
    if (out_staging_bytes != nullptr) {
      *out_staging_bytes = 0U;
    }
    if (comp_enc == nil || entry.texture == nil || !context->HasGuestRamBuffer()) {
      return false;
    }

    const TextureFormatInfo& fmt_info = GetTextureFormatInfo(entry.key.format);
    const std::uint32_t mip_base = EffectiveMipChainBase(entry.key, entry.layout);
    const std::uint32_t slice_count = SliceCountForKey(entry.key);
    const bool is_3d = (entry.key.dimension == TextureDimension::k3D);
    const bool is_1d = (entry.key.dimension == TextureDimension::k1D);
    const bool use_bc_staging = (fmt_info.decode_mode == DecodeMode::kNativeBC &&
                                 context->Capabilities().supports_bc_compression);

    id<MTL4ArgumentTable> comp_tbl = context->impl()->compute_argument_table;
    id<MTLTextureViewPool> pool = context->impl()->texture_view_pool;
    const std::uint64_t guest_ram_addr = context->GuestRamGpuAddress();

    if (barrier_tracker != nullptr) {
      std::array<BarrierRecord, 2U> ram_barriers{};
      const std::size_t ram_count = barrier_tracker->PlanReadBarriers(
          ResourceDomain::kGuestRam, GpuStage::kDispatch, /*aliased_read=*/false, ram_barriers);
      for (std::size_t bi = 0U; bi < ram_count; ++bi) {
        EmitBarrierOnEncoder(comp_enc, ram_barriers[bi]);
      }
    }
    if (is_reupload) {
      // Prevent WAR hazards when rapid Bink YUY2/k_8 ring-buffer re-uploads overwrite an existing
      // cached texture that was sampled by an earlier draw on the GPU timeline.
      [comp_enc barrierAfterQueueStages:(MTLStageVertex | MTLStageFragment | MTLStageDispatch |
                                         MTLStageBlit)
                           beforeStages:(MTLStageDispatch | MTLStageBlit)
                      visibilityOptions:MTL4VisibilityOptionNone];
    }

    const MTLTextureSwizzleChannels def_swz =
        ComposeMtlSwizzle(fmt_info.default_swizzle, entry.default_swizzle_word);
    const bool is_default_mtl_swizzle =
        (def_swz.red == MTLTextureSwizzleRed && def_swz.green == MTLTextureSwizzleGreen &&
         def_swz.blue == MTLTextureSwizzleBlue && def_swz.alpha == MTLTextureSwizzleAlpha);
    const MTLTextureType write_view_type =
        is_1d ? MTLTextureType1D : (is_3d ? MTLTextureType3D : MTLTextureType2D);
    const bool can_write_via_default_view =
        (entry.host_type == write_view_type) && (entry.layout.mip_count == 1U) &&
        (slice_count == 1U) && (entry.default_min_lod == 0.0F) && is_default_mtl_swizzle &&
        (entry.default_view_id._impl != 0U);

    bool used_blit = false;
    bool staging_queue_war_emitted = false;

    for (std::uint32_t level = 0U; level < entry.layout.mip_count; ++level) {
      const TextureMipLevelLayout& lv = entry.layout.levels[level];
      const bool level_in_base =
          (level == 0U) || (lv.is_packed_tail && entry.layout.packed_mip_level == 0U);
      const std::uint32_t level_base =
          level_in_base ? entry.key.base_address
                        : ((mip_base + lv.byte_offset) & xello::memory::physical_address_mask);

      for (std::uint32_t slice = 0U; slice < slice_count; ++slice) {
        const std::uint32_t slice_base =
            (level_base + (slice * lv.slice_pitch_bytes)) & xello::memory::physical_address_mask;

        if (use_bc_staging) {
          const std::uint32_t bpb = std::max<std::uint32_t>(1U, fmt_info.bytes_per_block);
          const std::uint32_t dst_row_bytes = xello::base::AlignUp(lv.width_blocks * bpb, 16U);
          const std::uint32_t depth_count = is_3d ? lv.depth_slices : 1U;
          const std::uint32_t dst_slice_bytes = dst_row_bytes * lv.height_blocks;
          const std::size_t total_staging =
              static_cast<std::size_t>(dst_slice_bytes) * static_cast<std::size_t>(depth_count);
          if (!EnsureStagingBuffer(total_staging)) {
            return false;
          }
          if (out_staging_bytes != nullptr) {
            *out_staging_bytes = std::max(*out_staging_bytes, total_staging);
          }

          if (!staging_queue_war_emitted) {
            // Cross-encoder WAR barrier on linear_staging_buf: consecutive compute encoders
            // reuse offset 0 of linear_staging_buf; wait for any prior encoder's blit read
            // (and dispatch) before this encoder overwrites it!
            [comp_enc barrierAfterQueueStages:(MTLStageBlit | MTLStageDispatch)
                                 beforeStages:MTLStageDispatch
                            visibilityOptions:MTL4VisibilityOptionNone];
            staging_queue_war_emitted = true;
          }

          shaders::TexUntileParams params{};
          params.guest_base_bytes = slice_base;
          params.guest_pitch_blocks =
              entry.key.tiled ? lv.storage_width_blocks : (lv.row_pitch_bytes / bpb);
          params.guest_height_blocks = lv.storage_height_blocks;
          params.width_blocks = lv.width_blocks;
          params.height_blocks = lv.height_blocks;
          params.depth_slices = depth_count;
          params.bytes_per_block = bpb;
          params.log2_bpb = fmt_info.log2_bytes_per_block();
          params.xenos_format = static_cast<std::uint32_t>(entry.key.format);
          params.endian = static_cast<std::uint32_t>(entry.key.endian);
          params.dst_row_bytes = dst_row_bytes;
          params.dst_slice_bytes = dst_slice_bytes;
          params.flags = (entry.key.tiled ? shaders::k_tex_untile_flag_tiled : 0U) |
                         (is_3d ? shaders::k_tex_untile_flag_is_3d : 0U);
          params.packed_mip_offset_x = lv.packed_offset.x_blocks;
          params.packed_mip_offset_y = lv.packed_offset.y_blocks;
          params.packed_mip_offset_z = lv.packed_offset.z_slices;

          const ConstantRingSlice param_slice =
              context->AllocateConstants(sizeof(shaders::TexUntileParams), 16U);
          if (!param_slice.valid()) {
            return false;
          }
          std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

          [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
          [comp_tbl setAddress:guest_ram_addr atIndex:1];
          [comp_tbl setAddress:linear_staging_buf.gpuAddress atIndex:2];

          [comp_enc setArgumentTable:comp_tbl];
          [comp_enc setComputePipelineState:untile_blocks_pso];
          [comp_enc dispatchThreads:MTLSizeMake(lv.width_blocks, lv.height_blocks, depth_count)
              threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
          ++stats.compute_untile_dispatches;

          if (barrier_tracker != nullptr) {
            barrier_tracker->RecordWrite(ResourceDomain::kStagingBuffer, GpuStage::kDispatch);
            const BarrierRecord intra =
                barrier_tracker->PlanReadBarrier(ResourceDomain::kStagingBuffer, GpuStage::kBlit);
            EmitBarrierOnEncoder(comp_enc, intra);
          } else {
            [comp_enc barrierAfterEncoderStages:MTLStageDispatch
                            beforeEncoderStages:MTLStageBlit
                              visibilityOptions:MTL4VisibilityOptionDevice];
          }

          [comp_enc copyFromBuffer:linear_staging_buf
                      sourceOffset:0
                 sourceBytesPerRow:dst_row_bytes
               sourceBytesPerImage:is_3d ? dst_slice_bytes : 0U
                        sourceSize:MTLSizeMake(lv.width_texels, lv.height_texels, depth_count)
                         toTexture:entry.texture
                  destinationSlice:slice
                  destinationLevel:level
                 destinationOrigin:MTLOriginMake(0, 0, 0)];
          used_blit = true;
          linear_staging_last_used_fence =
              std::max(linear_staging_last_used_fence, context->LastSubmittedFenceValue() + 1U);
          ++stats.bc_blit_uploads;

          // Unconditional WAR barrier on linear_staging_buf: another mip/slice OR a subsequent
          // BC texture uploaded inside the same compute encoder will immediately reuse offset 0.
          [comp_enc barrierAfterEncoderStages:MTLStageBlit
                          beforeEncoderStages:MTLStageDispatch
                            visibilityOptions:MTL4VisibilityOptionNone];
        } else if (fmt_info.decode_mode == DecodeMode::kComputeCtx1 ||
                   fmt_info.decode_mode == DecodeMode::kComputeDxt3A ||
                   fmt_info.decode_mode == DecodeMode::kComputeDxt3AAs1111) {
          const std::uint32_t depth_count = is_3d ? lv.depth_slices : 1U;
          shaders::TexDecodeBlockParams params{};
          params.guest_base_bytes = slice_base;
          params.guest_pitch_blocks =
              entry.key.tiled ? lv.storage_width_blocks : (lv.row_pitch_bytes / 8U);
          params.guest_height_blocks = lv.storage_height_blocks;
          params.width_texels = lv.width_texels;
          params.height_texels = lv.height_texels;
          params.depth_slices = depth_count;
          params.endian = static_cast<std::uint32_t>(entry.key.endian);
          params.flags =
              (entry.key.tiled ? shaders::k_tex_decode_flag_tiled : 0U) |
              (is_3d ? shaders::k_tex_decode_flag_is_3d : 0U) |
              ((fmt_info.decode_mode == DecodeMode::kComputeDxt3AAs1111)
                   ? shaders::k_tex_decode_flag_dxt3a_1111
                   : 0U) |
              (config.ctx1_reconstruct_z ? shaders::k_tex_decode_flag_ctx1_reconstruct_z : 0U);
          params.packed_mip_offset_x = lv.packed_offset.x_blocks;
          params.packed_mip_offset_y = lv.packed_offset.y_blocks;
          params.packed_mip_offset_z = lv.packed_offset.z_slices;

          const ConstantRingSlice param_slice =
              context->AllocateConstants(sizeof(shaders::TexDecodeBlockParams), 16U);
          if (!param_slice.valid()) {
            return false;
          }
          std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

          MTLResourceID write_id = entry.default_view_id;
          if (!can_write_via_default_view) {
            const std::uint32_t view_slot = context->impl()->AllocateTransientViewSlot();
            if (view_slot == 0U || reusable_view_desc == nil) {
              return false;
            }
            reusable_view_desc.pixelFormat = entry.host_format;
            reusable_view_desc.textureType = is_3d ? MTLTextureType3D : MTLTextureType2D;
            reusable_view_desc.levelRange = NSMakeRange(level, 1);
            reusable_view_desc.sliceRange = NSMakeRange(slice, 1);
            reusable_view_desc.swizzle = MTLTextureSwizzleChannelsDefault;
            reusable_view_desc.minLOD = 0.0F;
            write_id = [pool setTextureView:entry.texture
                                 descriptor:reusable_view_desc
                                    atIndex:view_slot];
          }

          [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
          [comp_tbl setAddress:guest_ram_addr atIndex:1];
          [comp_tbl setTexture:write_id atIndex:0];

          id<MTLComputePipelineState> pso = nil;
          if (fmt_info.decode_mode == DecodeMode::kComputeCtx1) {
            pso = is_3d ? decode_ctx1_3d_pso : decode_ctx1_pso;
            ++stats.ctx1_decodes;
          } else if (fmt_info.decode_mode == DecodeMode::kComputeDxt3AAs1111) {
            pso = is_3d ? decode_dxt3a_3d_pso : decode_dxt3a_1111_pso;
            ++stats.dxt3a_decodes;
          } else {
            pso = is_3d ? decode_dxt3a_3d_pso : decode_dxt3a_pso;
            ++stats.dxt3a_decodes;
          }

          [comp_enc setArgumentTable:comp_tbl];
          [comp_enc setComputePipelineState:pso];
          [comp_enc dispatchThreads:MTLSizeMake(lv.width_blocks, lv.height_blocks, depth_count)
              threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
          ++stats.compute_untile_dispatches;
        } else {
          // Direct uncompressed 1D / 2D / 3D / Cube compute untile & format conversion.
          const std::uint32_t depth_count = is_3d ? lv.depth_slices : 1U;
          const std::uint32_t bpb = std::max<std::uint32_t>(1U, fmt_info.bytes_per_block);
          const bool linear_row_bytes = (!entry.key.tiled) && ((lv.row_pitch_bytes % bpb) != 0U);
          shaders::TexUntileParams params{};
          params.guest_base_bytes = slice_base;
          params.guest_pitch_blocks =
              entry.key.tiled
                  ? lv.storage_width_blocks
                  : (linear_row_bytes ? lv.row_pitch_bytes : (lv.row_pitch_bytes / bpb));
          params.guest_height_blocks = lv.storage_height_blocks;
          params.width_blocks = lv.width_blocks;
          params.height_blocks = lv.height_blocks;
          params.depth_slices = depth_count;
          params.bytes_per_block = bpb;
          params.log2_bpb = fmt_info.log2_bytes_per_block();
          params.xenos_format = static_cast<std::uint32_t>(entry.key.format);
          params.endian = static_cast<std::uint32_t>(entry.key.endian);
          const auto sign_u32 = static_cast<std::uint32_t>(entry.key.sign_bits);
          const std::uint32_t sx = (sign_u32 >> 0U) & 0x3U;
          const std::uint32_t sy = (sign_u32 >> 2U) & 0x3U;
          const std::uint32_t sz = (sign_u32 >> 4U) & 0x3U;
          const std::uint32_t sw = (sign_u32 >> 6U) & 0x3U;
          const std::uint32_t eff_sx = fmt_info.is_pwl_gamma ? 3U : sx;
          const std::uint32_t eff_sy = fmt_info.is_pwl_gamma ? 3U : sy;
          const std::uint32_t eff_sz = fmt_info.is_pwl_gamma ? 3U : sz;
          params.flags =
              (entry.key.tiled ? shaders::k_tex_untile_flag_tiled : 0U) |
              (is_3d ? shaders::k_tex_untile_flag_is_3d : 0U) |
              (fmt_info.is_pwl_gamma ? shaders::k_tex_untile_flag_decode_pwl : 0U) |
              (linear_row_bytes ? shaders::k_tex_untile_flag_linear_row_bytes : 0U) |
              (entry.key.is_integer ? shaders::k_tex_untile_flag_integer : 0U) |
              (entry.key.is_integer ? shaders::PackTexUntileExpAdjust(entry.key.int_exp_adjust)
                                    : 0U) |
              shaders::PackTexUntileChannelSigns(eff_sx, eff_sy, eff_sz, sw);
          params.packed_mip_offset_x = lv.packed_offset.x_blocks;
          params.packed_mip_offset_y = lv.packed_offset.y_blocks;
          params.packed_mip_offset_z = lv.packed_offset.z_slices;

          const ConstantRingSlice param_slice =
              context->AllocateConstants(sizeof(shaders::TexUntileParams), 16U);
          if (!param_slice.valid()) {
            return false;
          }
          std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

          MTLResourceID write_id = entry.default_view_id;
          if (!can_write_via_default_view) {
            const std::uint32_t view_slot = context->impl()->AllocateTransientViewSlot();
            if (view_slot == 0U || reusable_view_desc == nil) {
              return false;
            }
            reusable_view_desc.pixelFormat = entry.host_format;
            reusable_view_desc.textureType = write_view_type;
            reusable_view_desc.levelRange = NSMakeRange(level, 1);
            reusable_view_desc.sliceRange = NSMakeRange(slice, 1);
            reusable_view_desc.swizzle = MTLTextureSwizzleChannelsDefault;
            reusable_view_desc.minLOD = 0.0F;
            write_id = [pool setTextureView:entry.texture
                                 descriptor:reusable_view_desc
                                    atIndex:view_slot];
          }

          [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
          [comp_tbl setAddress:guest_ram_addr atIndex:1];
          [comp_tbl setTexture:write_id atIndex:0];

          [comp_enc setArgumentTable:comp_tbl];
          if (is_1d) {
            [comp_enc setComputePipelineState:untile_1d_pso];
            [comp_enc dispatchThreads:MTLSizeMake(lv.width_blocks, 1U, 1U)
                threadsPerThreadgroup:MTLSizeMake(64U, 1U, 1U)];
          } else {
            [comp_enc setComputePipelineState:is_3d ? untile_3d_pso : untile_2d_pso];
            [comp_enc dispatchThreads:MTLSizeMake(lv.width_blocks, lv.height_blocks, depth_count)
                threadsPerThreadgroup:MTLSizeMake(8U, 8U, 1U)];
          }
          ++stats.compute_untile_dispatches;
        }
      }
    }

    if (barrier_tracker != nullptr) {
      barrier_tracker->RecordWrite(
          ResourceDomain::kTextureCache,
          used_blit ? (GpuStage::kDispatch | GpuStage::kBlit) : GpuStage::kDispatch);
    }
    entry.pending_gpu_upload = false;
    return true;
  }

  MTLResourceID ResolveViewIdForEntry(const CachedTextureEntry& entry, std::uint32_t swizzle_word,
                                      float min_lod) {
    if (swizzle_word == entry.default_swizzle_word && min_lod == entry.default_min_lod) {
      return entry.default_view_id;
    }

    const std::uint32_t transient_slot = context->impl()->AllocateTransientViewSlot();
    if (transient_slot == 0U || reusable_view_desc == nil) {
      return entry.default_view_id;
    }

    const TextureFormatInfo& info = GetTextureFormatInfo(entry.key.format);
    reusable_view_desc.pixelFormat = entry.host_format;
    reusable_view_desc.textureType = entry.host_type;
    reusable_view_desc.levelRange = NSMakeRange(0, entry.layout.mip_count);
    reusable_view_desc.sliceRange = NSMakeRange(0, SliceCountForKey(entry.key));
    reusable_view_desc.swizzle = ComposeMtlSwizzle(info.default_swizzle, swizzle_word);
    reusable_view_desc.minLOD = min_lod;
    return [context->impl()->texture_view_pool setTextureView:entry.texture
                                                   descriptor:reusable_view_desc
                                                      atIndex:transient_slot];
  }

  CachedTextureEntry* CreateCachedEntry(const TextureCacheKey& key, std::uint32_t swizzle_word,
                                        float min_lod) {
    const TextureLayoutDesc layout_desc = BuildLayoutDesc(key);
    const TextureMipLayout layout = CalculateTextureMipLayout(layout_desc);
    const TextureFormatInfo& fmt_info = GetTextureFormatInfo(key.format);

    const bool supports_bc = context->Capabilities().supports_bc_compression;
    const MTLPixelFormat host_fmt = MapHostTexturePixelFormat(
        key.format, key.sign_bits, key.is_integer, key.int_exp_adjust, supports_bc);
    const MTLTextureType host_type = MapHostTextureType(key.dimension, key.is_2d_array);
    const bool is_bc = (fmt_info.decode_mode == DecodeMode::kNativeBC && supports_bc);

    // Ensure space within the effective resident GPU texture cache LRU budget before allocating.
    EvictToBudgetInternal(EffectiveMaxCacheBytes(), nullptr, /*reserve_one_slot=*/true);

    std::uint32_t view_slot = context->impl()->AllocatePersistentViewSlot();
    if (view_slot == 0U) {
      // Reclaim any already-completed deferred retirements first, then evict submitted entries.
      (void)context->DrainCompletedRetirements();
      view_slot = context->impl()->AllocatePersistentViewSlot();
    }
    if (view_slot == 0U) {
      EvictToBudgetInternal(resident_bytes > 0U ? (resident_bytes - 1U) : 0U, nullptr,
                            /*reserve_one_slot=*/true);
      (void)context->DrainCompletedRetirements();
      view_slot = context->impl()->AllocatePersistentViewSlot();
    }
    if (view_slot == 0U) {
      // Wait ONLY for already-submitted work (never an uncommitted current-frame fence).
      const std::uint64_t submitted = context->LastSubmittedFenceValue();
      if (submitted > context->CompletedFenceValue()) {
        (void)context->WaitForFence(submitted, 2000U);
        (void)context->DrainCompletedRetirements();
        view_slot = context->impl()->AllocatePersistentViewSlot();
      }
    }
    if (view_slot == 0U) {
      return nullptr;
    }

    return CreateCachedEntryWithSlot(key, layout, fmt_info, host_fmt, host_type, is_bc, view_slot,
                                     swizzle_word, min_lod);
  }

  CachedTextureEntry* CreateCachedEntryWithSlot(const TextureCacheKey& key,
                                                const TextureMipLayout& layout,
                                                const TextureFormatInfo& fmt_info,
                                                MTLPixelFormat host_fmt, MTLTextureType host_type,
                                                bool read_only_upload, std::uint32_t view_slot,
                                                std::uint32_t swizzle_word, float min_lod) {
    @autoreleasepool {
      id<MTLDevice> device = context->impl()->device;
      MTLTextureDescriptor* desc = [[MTLTextureDescriptor alloc] init];
      desc.textureType = host_type;
      desc.pixelFormat = host_fmt;
      desc.width = key.width;
      desc.height = (key.dimension == TextureDimension::k1D) ? 1U : key.height;
      desc.depth = (key.dimension == TextureDimension::k3D) ? key.depth : 1U;
      desc.mipmapLevelCount = std::max<NSUInteger>(1U, layout.mip_count);
      desc.arrayLength = key.is_2d_array ? std::max<NSUInteger>(1U, key.depth) : 1U;
      desc.sampleCount = 1U;
      desc.storageMode = MTLStorageModePrivate;
      desc.compressionType = MTLTextureCompressionTypeLossless;
      desc.allowGPUOptimizedContents = YES;
      desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;
      desc.usage = read_only_upload ? MTLTextureUsageShaderRead
                                    : (MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);

      id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
      if (tex == nil) {
        context->impl()->FreePersistentViewSlot(view_slot);
        return nullptr;
      }
      tex.label = [NSString stringWithFormat:@"Xello-Tex-%08X-%ux%u-m%u", key.base_address,
                                             key.width, key.height, layout.mip_count];
      context->impl()->AddResidentAllocation(tex);

      const float clamped_lod =
          std::clamp(min_lod, 0.0F, static_cast<float>(std::max(1U, layout.mip_count) - 1U));
      MTLTextureViewDescriptor* vdesc = [[MTLTextureViewDescriptor alloc] init];
      vdesc.pixelFormat = host_fmt;
      vdesc.textureType = host_type;
      vdesc.levelRange = NSMakeRange(0, layout.mip_count);
      vdesc.sliceRange = NSMakeRange(0, SliceCountForKey(key));
      vdesc.swizzle = ComposeMtlSwizzle(fmt_info.default_swizzle, swizzle_word);
      vdesc.minLOD = clamped_lod;

      const MTLResourceID view_id = [context->impl()->texture_view_pool setTextureView:tex
                                                                            descriptor:vdesc
                                                                               atIndex:view_slot];

      const std::uint64_t alloc_bytes =
          std::max<std::uint64_t>(static_cast<std::uint64_t>([tex allocatedSize]),
                                  static_cast<std::uint64_t>(layout.total_bytes));

      CachedTextureEntry entry{};
      entry.key = key;
      entry.layout = layout;
      entry.texture = tex;
      entry.host_format = host_fmt;
      entry.host_type = host_type;
      entry.persistent_view_slot = view_slot;
      entry.default_view_id = view_id;
      entry.default_swizzle_word = swizzle_word;
      entry.default_min_lod = clamped_lod;
      entry.resident_bytes = alloc_bytes;
      const std::uint32_t mip_base = EffectiveMipChainBase(key, layout);
      entry.base_gpu_epoch_sum = SumGpuWriteEpochs(key.base_address, layout.base_level_bytes);
      entry.mip_gpu_epoch_sum =
          (layout.mip_chain_bytes > 0U) ? SumGpuWriteEpochs(mip_base, layout.mip_chain_bytes) : 0U;
      entry.base_epoch_sum = SyncAndSumEpochs(key.base_address, layout.base_level_bytes);
      entry.mip_epoch_sum =
          (layout.mip_chain_bytes > 0U) ? SyncAndSumEpochs(mip_base, layout.mip_chain_bytes) : 0U;
      if (entry.base_gpu_epoch_sum != 0U || entry.mip_gpu_epoch_sum != 0U) {
        // Pages were written by an async GPU resolve/MEMEXPORT; skip CPU CRC read to avoid
        // racing in-flight GPU writes until a subsequent CPU write dirties the pages.
        entry.base_crc32 = 0U;
        entry.mip_crc32 = 0U;
        entry.crc_valid = false;
      } else {
        entry.base_crc32 = ComputeGuestRangeCrc32(key.base_address, layout.base_level_bytes);
        entry.mip_crc32 = (layout.mip_chain_bytes > 0U)
                              ? ComputeGuestRangeCrc32(mip_base, layout.mip_chain_bytes)
                              : 0U;
        entry.crc_valid = true;
      }
      entry.pending_gpu_upload = true;
      entry.last_used_seq = ++lru_seq;
      entry.last_used_fence = context->LastSubmittedFenceValue() + 1U;

      const auto [it, inserted] = textures.emplace(key, std::move(entry));
      if (!inserted) {
        context->impl()->RetireAllocation(tex, 0U);
        context->impl()->RetirePersistentViewSlot(view_slot, 0U);
        return &it->second;
      }
      resident_bytes += alloc_bytes;
      EvictToBudgetInternal(EffectiveMaxCacheBytes(), &key, /*reserve_one_slot=*/false);
      stats.cached_texture_count = textures.size();
      stats.resident_bytes = resident_bytes;
      return &it->second;
    }
  }
};

void RegisterTextureCacheCVars() {
  std::scoped_lock lock(g_texture_cache_cvar_mutex);
  auto& reg = xello::base::CVarRegistry::Instance();
  const bool already_present = reg.Find("gpu.texture_cache_budget_mib").has_value();
  auto budget_cvar = reg.Register<std::uint64_t>(
      "gpu", "texture_cache_budget_mib", k_default_texture_cache_budget_mib,
      "Resident GPU texture cache LRU budget in MiB (64-8192)");
  (void)reg.Register<bool>(
      "gpu", "clear_memory_page_state", false,
      "Force texture re-untile whenever guest 4 KiB pages are dirtied (bypass CRC32 skip)");
  g_cached_texture_cache_budget_mib.store(ClampTextureCacheBudgetMib(budget_cvar.Get()),
                                          std::memory_order_relaxed);
  if (!already_present || !g_texture_cache_cvars_registered.load(std::memory_order_acquire)) {
    budget_cvar.AddChangeCallback([](const xello::base::CVarSnapshot& snap) {
      if (const auto* val = std::get_if<std::uint64_t>(&snap.value)) {
        g_cached_texture_cache_budget_mib.store(ClampTextureCacheBudgetMib(*val),
                                                std::memory_order_relaxed);
      }
    });
    g_texture_cache_cvars_registered.store(true, std::memory_order_release);
  }
}

std::uint64_t GetConfiguredTextureCacheBudgetBytes() noexcept {
  try {
    const auto val =
        xello::base::CVarRegistry::Instance().Get<std::uint64_t>("gpu.texture_cache_budget_mib");
    if (val.has_value()) {
      const std::uint64_t clamped = ClampTextureCacheBudgetMib(*val);
      g_cached_texture_cache_budget_mib.store(clamped, std::memory_order_relaxed);
      return clamped * k_bytes_per_mib;
    }
    RegisterTextureCacheCVars();
  } catch (...) {
    return ClampTextureCacheBudgetMib(
               g_cached_texture_cache_budget_mib.load(std::memory_order_relaxed)) *
           k_bytes_per_mib;
  }
  return ClampTextureCacheBudgetMib(
             g_cached_texture_cache_budget_mib.load(std::memory_order_relaxed)) *
         k_bytes_per_mib;
}

TextureCache::TextureCache() : impl_(std::make_unique<Impl>()) {}

TextureCache::~TextureCache() { Shutdown(); }

bool TextureCache::Initialize(Metal4Context* context, xello::memory::Memory* memory,
                              const TextureCacheConfig& config) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kGpu, "metal4_texture_cache_init");

  RegisterTextureCacheCVars();

  if (impl_->initialized) {
    Shutdown();
  }

  if (context == nullptr || !context->IsInitialized() || context->impl() == nullptr ||
      context->impl()->device == nil) {
    XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                    "TextureCache: valid initialized Metal4Context required");
    return false;
  }

  @autoreleasepool {
    impl_->context = context;
    impl_->memory = memory;
    impl_->config = config;
    const std::uint32_t persistent_cap = context->impl()->PersistentViewSlotCapacity();
    const std::uint32_t safe_persistent_cap = (persistent_cap > 64U)
                                                  ? (persistent_cap - 64U)
                                                  : std::max<std::uint32_t>(persistent_cap, 1U);
    impl_->config.max_cached_textures =
        std::clamp<std::uint32_t>(config.max_cached_textures, 1U, safe_persistent_cap);
    impl_->has_explicit_budget_override =
        (config.max_cache_bytes != TextureCacheConfig{}.max_cache_bytes);
    impl_->stats = TextureCacheStats{};
    impl_->resident_bytes = 0U;
    impl_->lru_seq = 0U;
    impl_->linear_staging_last_used_fence = 0U;
    impl_->staging_observed_frame = 0U;
    impl_->staging_frame_peak_bytes = 0U;
    impl_->staging_low_usage_frames = 0U;
    impl_->staging_low_usage_resolves = 0U;
    impl_->page_write_epochs.fill(0U);
    impl_->gpu_write_epochs.fill(0U);
    impl_->textures.reserve(std::min<std::size_t>(impl_->config.max_cached_textures, 4096U));
    impl_->samplers.reserve(32U);
    impl_->reusable_view_desc = [[MTLTextureViewDescriptor alloc] init];

    // Expose typed CVars `gpu.texture_cache_budget_mib` and `gpu.clear_memory_page_state`.
    impl_->cvar_budget_mib = xello::base::CVarRegistry::Instance().Register<std::uint64_t>(
        "gpu", "texture_cache_budget_mib", k_default_texture_cache_budget_mib,
        "Resident GPU texture cache LRU budget in MiB (64-8192)");
    impl_->cvar_clear_page_state = xello::base::CVarRegistry::Instance().Register<bool>(
        "gpu", "clear_memory_page_state", config.clear_memory_page_state,
        "Force texture re-untile whenever guest 4 KiB pages are dirtied (bypass CRC32 skip)");
    impl_->has_clear_page_state_override = false;

    id<MTLDevice> device = context->impl()->device;
    MTL4CompilerDescriptor* comp_desc = [[MTL4CompilerDescriptor alloc] init];
    comp_desc.label = @"Xello-TextureCacheCompiler";
    NSError* comp_err = nil;
    impl_->compiler = [device newCompilerWithDescriptor:comp_desc error:&comp_err];
    if (impl_->compiler == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "TextureCache: newCompilerWithDescriptor failed: {}",
                      (comp_err != nil && comp_err.localizedDescription != nil)
                          ? [comp_err.localizedDescription UTF8String]
                          : "unknown");
      Shutdown();
      return false;
    }

    std::string load_err;
    impl_->untile_library =
        LoadBuiltinMetalLibrary(device, impl_->compiler, "texture/tex_untile.metal",
                                @[
                                  @"tex_untile_blocks_to_buffer",
                                  @"tex_untile_uncompressed_1d",
                                  @"tex_untile_uncompressed_2d",
                                  @"tex_untile_uncompressed_3d",
                                ],
                                &load_err);
    if (impl_->untile_library == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "TextureCache: failed to load tex_untile.metal: {}", load_err);
      Shutdown();
      return false;
    }

    impl_->decode_library =
        LoadBuiltinMetalLibrary(device, impl_->compiler, "texture/tex_decode_ctx1_dxt3a.metal",
                                @[
                                  @"tex_decode_ctx1",
                                  @"tex_decode_ctx1_3d",
                                  @"tex_decode_dxt3a",
                                  @"tex_decode_dxt3a_as_1_1_1_1",
                                  @"tex_decode_dxt3a_3d",
                                ],
                                &load_err);
    if (impl_->decode_library == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "TextureCache: failed to load tex_decode_ctx1_dxt3a.metal: {}", load_err);
      Shutdown();
      return false;
    }

    impl_->untile_blocks_pso = impl_->BuildPso(
        impl_->untile_library, @"tex_untile_blocks_to_buffer", @"Xello-TexUntileBlocks");
    impl_->untile_1d_pso =
        impl_->BuildPso(impl_->untile_library, @"tex_untile_uncompressed_1d", @"Xello-TexUntile1D");
    impl_->untile_2d_pso =
        impl_->BuildPso(impl_->untile_library, @"tex_untile_uncompressed_2d", @"Xello-TexUntile2D");
    impl_->untile_3d_pso =
        impl_->BuildPso(impl_->untile_library, @"tex_untile_uncompressed_3d", @"Xello-TexUntile3D");
    impl_->decode_ctx1_pso =
        impl_->BuildPso(impl_->decode_library, @"tex_decode_ctx1", @"Xello-TexDecodeCTX1");
    impl_->decode_ctx1_3d_pso =
        impl_->BuildPso(impl_->decode_library, @"tex_decode_ctx1_3d", @"Xello-TexDecodeCTX1-3D");
    impl_->decode_dxt3a_pso =
        impl_->BuildPso(impl_->decode_library, @"tex_decode_dxt3a", @"Xello-TexDecodeDXT3A");
    impl_->decode_dxt3a_1111_pso = impl_->BuildPso(
        impl_->decode_library, @"tex_decode_dxt3a_as_1_1_1_1", @"Xello-TexDecodeDXT3A-1111");
    impl_->decode_dxt3a_3d_pso =
        impl_->BuildPso(impl_->decode_library, @"tex_decode_dxt3a_3d", @"Xello-TexDecodeDXT3A-3D");

    if (impl_->untile_blocks_pso == nil || impl_->untile_1d_pso == nil ||
        impl_->untile_2d_pso == nil || impl_->untile_3d_pso == nil ||
        impl_->decode_ctx1_pso == nil || impl_->decode_ctx1_3d_pso == nil ||
        impl_->decode_dxt3a_pso == nil || impl_->decode_dxt3a_1111_pso == nil ||
        impl_->decode_dxt3a_3d_pso == nil) {
      Shutdown();
      return false;
    }

    impl_->initialized = true;
    return true;
  }
}

void TextureCache::Shutdown() {
  if (!impl_) {
    return;
  }
  @autoreleasepool {
    if (impl_->context != nullptr && impl_->context->IsInitialized()) {
      impl_->context->WaitForIdle(5000U);
      for (auto& [key, entry] : impl_->textures) {
        (void)key;
        if (entry.swizzled_view != nil) {
          impl_->context->impl()->RetireAllocation(entry.swizzled_view, entry.last_used_fence);
        }
        if (entry.texture != nil) {
          impl_->context->impl()->RetireAllocation(entry.texture, entry.last_used_fence);
        }
        impl_->context->impl()->RetirePersistentViewSlot(entry.persistent_view_slot,
                                                         entry.last_used_fence);
      }
      if (impl_->linear_staging_buf != nil) {
        impl_->context->impl()->RetireAllocation(impl_->linear_staging_buf,
                                                 impl_->linear_staging_last_used_fence);
      }
      (void)impl_->context->DrainCompletedRetirements();
    }
    impl_->textures.clear();
    impl_->samplers.clear();
    impl_->linear_staging_buf = nil;
    impl_->linear_staging_bytes = 0U;
    impl_->linear_staging_last_used_fence = 0U;
    impl_->staging_observed_frame = 0U;
    impl_->staging_frame_peak_bytes = 0U;
    impl_->staging_low_usage_frames = 0U;
    impl_->staging_low_usage_resolves = 0U;
    impl_->reusable_view_desc = nil;
    impl_->resident_bytes = 0U;
    impl_->untile_blocks_pso = nil;
    impl_->untile_1d_pso = nil;
    impl_->untile_2d_pso = nil;
    impl_->untile_3d_pso = nil;
    impl_->decode_ctx1_pso = nil;
    impl_->decode_ctx1_3d_pso = nil;
    impl_->decode_dxt3a_pso = nil;
    impl_->decode_dxt3a_1111_pso = nil;
    impl_->decode_dxt3a_3d_pso = nil;
    impl_->untile_library = nil;
    impl_->decode_library = nil;
    impl_->compiler = nil;
    impl_->context = nullptr;
    impl_->memory = nullptr;
    impl_->initialized = false;
  }
}

bool TextureCache::IsInitialized() const noexcept { return impl_->initialized; }

bool TextureCache::NeedsComputeUpload(const TextureFetchConstant& tfc) {
  if (!impl_->initialized || tfc.type() != 2U) {
    return false;
  }
  const TextureCacheKey key = BuildCacheKey(tfc);
  const auto it = impl_->textures.find(key);
  if (it == impl_->textures.end()) {
    return true;
  }
  bool crc_skipped = false;
  return impl_->ValidateEntryNeedsUpload(it->second, &crc_skipped);
}

void TextureCache::MarkGpuWrittenRange(std::uint32_t phys_addr, std::uint32_t byte_len) noexcept {
  if (!impl_ || byte_len == 0U) {
    return;
  }
  const auto start = static_cast<std::uint64_t>(phys_addr & xello::memory::physical_address_mask);
  const std::uint64_t end =
      std::min<std::uint64_t>(start + byte_len, xello::memory::physical_ram_size);
  if (start >= end) {
    return;
  }
  const auto first_page = static_cast<std::uint32_t>(start >> xello::memory::guest_page_shift_4k);
  const auto last_page =
      static_cast<std::uint32_t>((end - 1ULL) >> xello::memory::guest_page_shift_4k);
  for (std::uint32_t p = first_page; p <= last_page; ++p) {
    ++impl_->gpu_write_epochs[p];
  }
}

TextureResolveResult TextureCache::ResolveTexture(const TextureFetchConstant& tfc,
                                                  Metal4BarrierTracker* barrier_tracker,
                                                  std::uint64_t current_fence) {
  TextureResolveResult res{};
  if (!impl_->initialized || impl_->context == nullptr || !impl_->context->IsFrameActive()) {
    return res;
  }

  const TextureCacheKey key = BuildCacheKey(tfc);
  const std::uint32_t swizzle_word = tfc.swizzle();
  const auto min_lod = static_cast<float>(tfc.mip_min_level());

  auto it = impl_->textures.find(key);
  bool need_upload = false;
  bool crc_skipped = false;
  CachedTextureEntry* entry = nullptr;

  if (it != impl_->textures.end()) {
    entry = &it->second;
    res.cache_hit = true;
    ++impl_->stats.cache_hits;
    need_upload = impl_->ValidateEntryNeedsUpload(*entry, &crc_skipped);
    if (need_upload) {
      ++impl_->stats.dirty_reuploads;
    }
  } else {
    ++impl_->stats.cache_misses;
    entry = impl_->CreateCachedEntry(key, swizzle_word, min_lod);
    if (entry == nullptr) {
      return res;
    }
    need_upload = true;
  }

  std::size_t resolve_staging_bytes = 0U;
  if (need_upload) {
    id<MTL4CommandBuffer> cmd_buf = impl_->context->impl()->ActiveCommandBuffer();
    id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
    if (comp_enc == nil) {
      return res;
    }
    if (barrier_tracker != nullptr) {
      barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
    }
    const bool ok = impl_->EncodeUploadEntry(*entry, comp_enc, barrier_tracker, res.cache_hit,
                                             &resolve_staging_bytes);
    [comp_enc endEncoding];
    if (barrier_tracker != nullptr) {
      barrier_tracker->EndEncoder();
    }
    if (!ok) {
      return res;
    }
    res.uploaded_or_updated = true;
  }

  const float clamped_lod =
      std::clamp(min_lod, 0.0F, static_cast<float>(std::max(1U, entry->layout.mip_count) - 1U));
  const MTLResourceID view_id = impl_->ResolveViewIdForEntry(*entry, swizzle_word, clamped_lod);
  const MTLResourceID sampler_id = impl_->GetOrCreateSamplerId(tfc);

  entry->last_used_seq = ++impl_->lru_seq;
  entry->last_used_fence =
      (current_fence != 0U) ? current_fence : (impl_->context->LastSubmittedFenceValue() + 1U);
  impl_->NoteStagingUsageAndMaybeTrim(resolve_staging_bytes);
  const std::uint64_t live_budget = impl_->EffectiveMaxCacheBytes();
  if (impl_->resident_bytes > live_budget ||
      impl_->textures.size() > impl_->config.max_cached_textures) {
    (void)impl_->EvictToBudgetInternal(live_budget, &key, /*reserve_one_slot=*/false);
  }

  res.ok = true;
  res.crc_skipped = crc_skipped;
  res.width = entry->key.width;
  res.height = entry->key.height;
  res.depth = entry->key.depth;
  res.mip_levels = entry->layout.mip_count;
  res.applied_min_lod = clamped_lod;
  res.applied_max_lod = static_cast<float>(ExtractSamplerKey(tfc).mip_max_level);
  res.texture_resource_id = view_id._impl;
  res.sampler_resource_id = sampler_id._impl;
  res.is_2d_array = entry->key.is_2d_array;
  res.host_pixel_format = static_cast<std::uint32_t>(entry->host_format);
  return res;
}

std::size_t TextureCache::EvictToBudget(std::uint64_t target_bytes) {
  if (!impl_->initialized) {
    return 0U;
  }
  impl_->NoteStagingUsageAndMaybeTrim(0U);
  return impl_->EvictToBudgetInternal(target_bytes, nullptr, /*reserve_one_slot=*/false);
}

void TextureCache::ClearAll() {
  if (!impl_->initialized || impl_->context == nullptr) {
    return;
  }
  impl_->context->WaitForIdle(5000U);
  for (auto& [key, entry] : impl_->textures) {
    (void)key;
    if (entry.swizzled_view != nil) {
      impl_->context->impl()->RetireAllocation(entry.swizzled_view, entry.last_used_fence);
    }
    if (entry.texture != nil) {
      impl_->context->impl()->RetireAllocation(entry.texture, entry.last_used_fence);
    }
    impl_->context->impl()->RetirePersistentViewSlot(entry.persistent_view_slot,
                                                     entry.last_used_fence);
  }
  if (impl_->linear_staging_buf != nil) {
    impl_->context->impl()->RetireAllocation(impl_->linear_staging_buf,
                                             impl_->linear_staging_last_used_fence);
    impl_->linear_staging_buf = nil;
    impl_->linear_staging_bytes = 0U;
    impl_->linear_staging_last_used_fence = 0U;
    impl_->staging_frame_peak_bytes = 0U;
    impl_->staging_low_usage_frames = 0U;
    impl_->staging_low_usage_resolves = 0U;
  }
  (void)impl_->context->DrainCompletedRetirements();
  impl_->textures.clear();
  impl_->resident_bytes = 0U;
  impl_->stats.cached_texture_count = 0U;
  impl_->stats.resident_bytes = 0U;
  impl_->stats.staging_buffer_bytes = 0U;
}

void TextureCache::SetClearMemoryPageState(bool enabled) noexcept {
  impl_->clear_page_state_override = enabled;
  impl_->has_clear_page_state_override = true;
}

bool TextureCache::ClearMemoryPageState() const noexcept {
  return impl_->EffectiveClearMemoryPageState();
}

std::uint64_t TextureCache::MaxCacheBytes() const noexcept {
  return impl_->EffectiveMaxCacheBytes();
}

std::uint32_t TextureCache::MaxCachedTextures() const noexcept {
  return impl_->config.max_cached_textures;
}

std::uint64_t TextureCache::ResidentBytes() const noexcept { return impl_->resident_bytes; }

std::size_t TextureCache::StagingBufferBytes() const noexcept {
  return impl_->linear_staging_bytes;
}

TextureCacheStats TextureCache::Stats() const noexcept { return impl_->stats; }

void TextureCache::ResetStats() noexcept {
  const std::uint64_t cached = impl_->textures.size();
  const std::uint64_t samplers = impl_->samplers.size();
  const std::uint64_t res_bytes = impl_->resident_bytes;
  const std::uint64_t stg_bytes = impl_->linear_staging_bytes;
  impl_->stats = TextureCacheStats{};
  impl_->stats.cached_texture_count = cached;
  impl_->stats.sampler_cache_count = samplers;
  impl_->stats.resident_bytes = res_bytes;
  impl_->stats.staging_buffer_bytes = stg_bytes;
}

BoundTextureHandle ResolveTextureBindingInternal(TextureCache& cache,
                                                 const TextureFetchConstant& tfc,
                                                 id<MTL4ComputeCommandEncoder> compute_encoder,
                                                 Metal4BarrierTracker* barrier_tracker,
                                                 std::uint64_t current_fence,
                                                 bool* out_needs_compute_encoder) {
  BoundTextureHandle out{};
  if (out_needs_compute_encoder != nullptr) {
    *out_needs_compute_encoder = false;
  }
  auto* impl = cache.impl();
  if (impl == nullptr || !impl->initialized || impl->context == nullptr) {
    return out;
  }

  const TextureCacheKey key = BuildCacheKey(tfc);
  const std::uint32_t swizzle_word = tfc.swizzle();
  const auto min_lod = static_cast<float>(tfc.mip_min_level());

  auto it = impl->textures.find(key);
  bool need_upload = false;
  bool crc_skipped = false;
  CachedTextureEntry* entry = nullptr;

  if (it != impl->textures.end()) {
    entry = &it->second;
    need_upload = impl->ValidateEntryNeedsUpload(*entry, &crc_skipped);
    if (need_upload && compute_encoder == nil) {
      if (out_needs_compute_encoder != nullptr) {
        *out_needs_compute_encoder = true;
      }
      return out;
    }
    ++impl->stats.cache_hits;
    if (need_upload) {
      ++impl->stats.dirty_reuploads;
    }
  } else {
    if (compute_encoder == nil) {
      if (out_needs_compute_encoder != nullptr) {
        *out_needs_compute_encoder = true;
      }
      return out;
    }
    ++impl->stats.cache_misses;
    entry = impl->CreateCachedEntry(key, swizzle_word, min_lod);
    if (entry == nullptr) {
      return out;
    }
    need_upload = true;
  }

  const bool was_cache_hit = (it != impl->textures.end());
  std::size_t resolve_staging_bytes = 0U;
  if (need_upload) {
    if (!impl->EncodeUploadEntry(*entry, compute_encoder, barrier_tracker, was_cache_hit,
                                 &resolve_staging_bytes)) {
      return out;
    }
    out.was_uploaded = true;
  }

  const float clamped_lod =
      std::clamp(min_lod, 0.0F, static_cast<float>(std::max(1U, entry->layout.mip_count) - 1U));
  out.texture_id = impl->ResolveViewIdForEntry(*entry, swizzle_word, clamped_lod);
  out.sampler_id = impl->GetOrCreateSamplerId(tfc);
  out.valid = true;

  entry->last_used_seq = ++impl->lru_seq;
  entry->last_used_fence =
      (current_fence != 0U) ? current_fence : (impl->context->LastSubmittedFenceValue() + 1U);
  impl->NoteStagingUsageAndMaybeTrim(resolve_staging_bytes);
  const std::uint64_t live_budget = impl->EffectiveMaxCacheBytes();
  if (impl->resident_bytes > live_budget ||
      impl->textures.size() > impl->config.max_cached_textures) {
    (void)impl->EvictToBudgetInternal(live_budget, &key, /*reserve_one_slot=*/false);
  }
  return out;
}

ResolvedFrontbufferTexture ResolveFrontbufferTextureInternal(TextureCache& cache,
                                                             const TextureFetchConstant& tfc,
                                                             id<MTL4CommandBuffer> command_buffer,
                                                             Metal4BarrierTracker* barrier_tracker,
                                                             std::uint64_t current_fence) {
  ResolvedFrontbufferTexture out{};
  auto* impl = cache.impl();
  if (impl == nullptr || !impl->initialized || impl->context == nullptr || command_buffer == nil) {
    return out;
  }

  TextureCacheKey key = BuildCacheKey(tfc);
  key.dimension = TextureDimension::k2D;
  key.is_2d_array = false;
  key.depth = 1U;
  key.mip_levels = 1U;

  const std::uint32_t swizzle_word = tfc.swizzle();
  auto it = impl->textures.find(key);
  const bool was_cache_hit = (it != impl->textures.end());
  bool need_upload = false;
  bool crc_skipped = false;
  CachedTextureEntry* entry = nullptr;

  if (was_cache_hit) {
    entry = &it->second;
    ++impl->stats.cache_hits;
    need_upload = impl->ValidateEntryNeedsUpload(*entry, &crc_skipped);
    if (need_upload) {
      ++impl->stats.dirty_reuploads;
    }
  } else {
    ++impl->stats.cache_misses;
    entry = impl->CreateCachedEntry(key, swizzle_word, 0.0F);
    if (entry == nullptr) {
      return out;
    }
    need_upload = true;
  }

  std::size_t resolve_staging_bytes = 0U;
  if (need_upload) {
    id<MTL4ComputeCommandEncoder> comp_enc = [command_buffer computeCommandEncoder];
    if (comp_enc == nil) {
      return out;
    }
    comp_enc.label = @"Xello-Frontbuffer-Untile";
    if (barrier_tracker != nullptr) {
      barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
    }
    const bool ok = impl->EncodeUploadEntry(*entry, comp_enc, barrier_tracker, was_cache_hit,
                                            &resolve_staging_bytes);
    [comp_enc endEncoding];
    if (barrier_tracker != nullptr) {
      barrier_tracker->EndEncoder();
    }
    if (!ok) {
      return out;
    }
  }

  id<MTLTexture> resolved_tex = entry->texture;
  const TextureFormatInfo& fmt_info = GetTextureFormatInfo(key.format);
  const MTLTextureSwizzleChannels swz = ComposeMtlSwizzle(fmt_info.default_swizzle, swizzle_word);
  const bool is_identity_swizzle =
      (swz.red == MTLTextureSwizzleRed && swz.green == MTLTextureSwizzleGreen &&
       swz.blue == MTLTextureSwizzleBlue && swz.alpha == MTLTextureSwizzleAlpha);
  if (!is_identity_swizzle && entry->texture != nil) {
    if (entry->swizzled_view != nil && entry->swizzled_view_word == swizzle_word) {
      resolved_tex = entry->swizzled_view;
    } else {
      @autoreleasepool {
        id<MTLTexture> view = [entry->texture newTextureViewWithPixelFormat:entry->host_format
                                                                textureType:MTLTextureType2D
                                                                     levels:NSMakeRange(0, 1)
                                                                     slices:NSMakeRange(0, 1)
                                                                    swizzle:swz];
        if (view != nil) {
          view.label = @"Xello-Frontbuffer-SwizzleView";
          impl->context->impl()->AddResidentAllocation(view);
          if (entry->swizzled_view != nil) {
            impl->context->impl()->RetireAllocation(entry->swizzled_view, entry->last_used_fence);
          }
          entry->swizzled_view = view;
          entry->swizzled_view_word = swizzle_word;
          resolved_tex = view;
        }
      }
    }
  }

  entry->last_used_seq = ++impl->lru_seq;
  entry->last_used_fence =
      (current_fence != 0U) ? current_fence : (impl->context->LastSubmittedFenceValue() + 1U);
  impl->NoteStagingUsageAndMaybeTrim(resolve_staging_bytes);
  const std::uint64_t live_budget = impl->EffectiveMaxCacheBytes();
  if (impl->resident_bytes > live_budget ||
      impl->textures.size() > impl->config.max_cached_textures) {
    (void)impl->EvictToBudgetInternal(live_budget, &key, /*reserve_one_slot=*/false);
  }

  out.texture = resolved_tex;
  out.width = entry->key.width;
  out.height = entry->key.height;
  out.is_hdr = (key.format == TextureFormat::k_2_10_10_10_FLOAT_EDRAM ||
                key.format == TextureFormat::k_16_16_16_16_FLOAT ||
                key.format == TextureFormat::k_16_16_16_16_EXPAND ||
                key.format == TextureFormat::k_32_32_32_32_FLOAT);
  const bool untiled_pwl = fmt_info.is_pwl_gamma || tfc.has_gamma_sign();
  // S6-GPU-01: Non-PWL *_AS_16_16_16_16 frontbuffers (e.g., Forza 4 & RE:Rev2 2_10_10_10_AS_16
  // with sign=0) hold gamma-encoded values in RGBA16Float storage; only PWL-decoded frontbuffers
  // are linear SDR requiring sRGB re-encoding in the presentation shader.
  out.is_linear_sdr = (!out.is_hdr && untiled_pwl);
  out.has_pwl_dither_floor = out.is_linear_sdr;
  out.valid = (resolved_tex != nil);
  return out;
}

}  // namespace xello::gpu::metal4
