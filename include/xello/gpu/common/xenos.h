// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>

namespace xello::gpu {

// Xenos R500 10 MiB on-package eDRAM geometry constants (2,048 tiles x 5,120 B = 10 MiB).
inline constexpr std::uint32_t edram_size_bytes = 10U * 1024U * 1024U;
inline constexpr std::uint32_t edram_tile_count = 2048U;
inline constexpr std::uint32_t edram_tile_bytes = 5120U;
inline constexpr std::uint32_t edram_tile_width_samples = 80U;
inline constexpr std::uint32_t edram_tile_height_samples = 16U;
inline constexpr std::uint32_t edram_tile_sample_bytes = 4U;
inline constexpr std::uint32_t edram_depth_column_swap_width = 40U;

static_assert(edram_tile_count * edram_tile_bytes == edram_size_bytes,
              "Xenos eDRAM must be exactly 2,048 x 5,120 = 10 MiB.");
static_assert(edram_tile_width_samples * edram_tile_height_samples * edram_tile_sample_bytes ==
                  edram_tile_bytes,
              "Xenos eDRAM tile must be 80 x 16 x 4 = 5,120 bytes.");

// Xenos 2D texture macro-tile dimensions (32x32 pixels/blocks).
inline constexpr std::uint32_t texture_macro_tile_width = 32U;
inline constexpr std::uint32_t texture_macro_tile_height = 32U;

// Xenos memory controller byte-swap modes (2-bit hardware encoding).
enum class Endian : std::uint8_t {
  kNone = 0U,
  k8in16 = 1U,
  k8in32 = 2U,
  k16in32 = 3U,
};

// Xenos unified shader stage selector (matches PM4_IM_LOAD / PM4_IM_LOAD_IMMEDIATE).
enum class ShaderType : std::uint8_t {
  kVertex = 0U,
  kPixel = 1U,
};

// Xenos VGT_DRAW_INITIATOR primitive topology codes (6-bit hardware encoding).
enum class PrimitiveType : std::uint8_t {
  kNone = 0x00U,
  kPointList = 0x01U,
  kLineList = 0x02U,
  kLineStrip = 0x03U,
  kTriangleList = 0x04U,
  kTriangleFan = 0x05U,
  kTriangleStrip = 0x06U,
  kTriangleWithWFlags = 0x07U,
  kRectangleList = 0x08U,
  kLineLoop = 0x0CU,
  kQuadList = 0x0DU,
  kQuadStrip = 0x0EU,
  kPolygon = 0x0FU,
  k2DCopyRectListV0 = 0x10U,
  k2DCopyRectListV1 = 0x11U,
  k2DCopyRectListV2 = 0x12U,
  k2DCopyRectListV3 = 0x13U,
  k2DFillRectList = 0x14U,
  k2DLineStrip = 0x15U,
  k2DTriStrip = 0x16U,
  kLinePatch = 0x17U,
  kTrianglePatch = 0x18U,
  kQuadPatch = 0x19U,
};

// VGT_DRAW_INITIATOR index element width (1-bit encoding).
enum class IndexFormat : std::uint8_t {
  kInt16 = 0U,
  kInt32 = 1U,
};

// VGT_DRAW_INITIATOR index data source (2-bit encoding).
enum class IndexSource : std::uint8_t {
  kDma = 0U,
  kImmediate = 1U,
  kAutoIndex = 2U,
};

// VGT_DRAW_INITIATOR major mode (explicit primitives vs implicit hardware tessellation).
enum class MajorMode : std::uint8_t {
  kExplicit = 0U,
  kImplicit = 1U,
};

// RB_MODECONTROL eDRAM operating mode (3-bit encoding).
enum class EdramMode : std::uint8_t {
  kNop = 0U,
  kColorDepth = 4U,
  kDepthOnly = 5U,
  kCopy = 6U,
};

// RB_SURFACE_INFO MSAA sample count (2-bit encoding).
enum class MsaaSamples : std::uint8_t {
  k1X = 0U,
  k2X = 1U,
  k4X = 2U,
};

// 4-bit eDRAM color render target formats (RB_COLOR_INFO::color_format).
enum class ColorRenderTargetFormat : std::uint8_t {
  k_8_8_8_8 = 0U,
  k_8_8_8_8_GAMMA = 1U,
  k_2_10_10_10 = 2U,
  k_2_10_10_10_FLOAT = 3U,  // 7e3 FP10 HDR
  k_16_16 = 4U,
  k_16_16_16_16 = 5U,
  k_16_16_FLOAT = 6U,
  k_16_16_16_16_FLOAT = 7U,
  k_2_10_10_10_AS_16_16_16_16 = 10U,
  k_2_10_10_10_FLOAT_AS_16_16_16_16 = 12U,
  k_32_FLOAT = 14U,
  k_32_32_FLOAT = 15U,
};

// 6-bit Xenos color surface formats (RB_COPY_DEST_INFO::copy_dest_format and resolve targets).
enum class ColorFormat : std::uint8_t {
  k_8 = 0x02U,
  k_1_5_5_5 = 0x03U,
  k_5_6_5 = 0x04U,
  k_6_5_5 = 0x05U,
  k_8_8_8_8 = 0x06U,
  k_2_10_10_10 = 0x07U,
  k_8_A = 0x08U,
  k_8_B = 0x09U,
  k_8_8 = 0x0AU,
  k_8_8_8_8_A = 0x0EU,
  k_4_4_4_4 = 0x0FU,
  k_10_11_11 = 0x10U,
  k_11_11_10 = 0x11U,
  k_16 = 0x18U,
  k_16_16 = 0x19U,
  k_16_16_16_16 = 0x1AU,
  k_16_EXPAND = 0x1BU,
  k_16_16_EXPAND = 0x1CU,
  k_16_16_16_16_EXPAND = 0x1DU,
  k_16_FLOAT = 0x1EU,
  k_16_16_FLOAT = 0x1FU,
  k_16_16_16_16_FLOAT = 0x20U,
  k_32 = 0x21U,
  k_32_32 = 0x22U,
  k_32_32_32_32 = 0x23U,
  k_32_FLOAT = 0x24U,
  k_32_32_FLOAT = 0x25U,
  k_32_32_32_32_FLOAT = 0x26U,
  k_8_8_8_8_AS_16_16_16_16 = 0x32U,
  k_2_10_10_10_AS_16_16_16_16 = 0x36U,
  k_10_11_11_AS_16_16_16_16 = 0x37U,
  k_11_11_10_AS_16_16_16_16 = 0x38U,
  k_8_8_8_8_GAMMA = 0x3EU,
  k_2_10_10_10_FLOAT = 0x3FU,  // 7e3 FP10 HDR
};

// 1-bit eDRAM depth/stencil render target format (RB_DEPTH_INFO::depth_format).
enum class DepthRenderTargetFormat : std::uint8_t {
  kD24S8 = 0U,
  kD24FS8 = 1U,  // 20e4 floating-point depth + 8-bit stencil
};

// 6-bit Xenos texture formats (SQ_TEX_0..31 fetch constant word 1 [0..5]).
enum class TextureFormat : std::uint8_t {
  k_1_REVERSE = 0x00U,
  k_1 = 0x01U,
  k_8 = 0x02U,
  k_1_5_5_5 = 0x03U,
  k_5_6_5 = 0x04U,
  k_6_5_5 = 0x05U,
  k_8_8_8_8 = 0x06U,
  k_2_10_10_10 = 0x07U,
  k_8_A = 0x08U,
  k_8_B = 0x09U,
  k_8_8 = 0x0AU,
  k_Cr_Y1_Cb_Y0_REP = 0x0BU,
  k_Y1_Cr_Y0_Cb_REP = 0x0CU,
  k_16_16_EDRAM = 0x0DU,
  k_8_8_8_8_A = 0x0EU,
  k_4_4_4_4 = 0x0FU,
  k_10_11_11 = 0x10U,
  k_11_11_10 = 0x11U,
  k_DXT1 = 0x12U,    // BC1
  k_DXT2_3 = 0x13U,  // BC2
  k_DXT4_5 = 0x14U,  // BC3
  k_16_16_16_16_EDRAM = 0x15U,
  k_24_8 = 0x16U,
  k_24_8_FLOAT = 0x17U,
  k_16 = 0x18U,
  k_16_16 = 0x19U,
  k_16_16_16_16 = 0x1AU,
  k_16_EXPAND = 0x1BU,
  k_16_16_EXPAND = 0x1CU,
  k_16_16_16_16_EXPAND = 0x1DU,
  k_16_FLOAT = 0x1EU,
  k_16_16_FLOAT = 0x1FU,
  k_16_16_16_16_FLOAT = 0x20U,
  k_32 = 0x21U,
  k_32_32 = 0x22U,
  k_32_32_32_32 = 0x23U,
  k_32_FLOAT = 0x24U,
  k_32_32_FLOAT = 0x25U,
  k_32_32_32_32_FLOAT = 0x26U,
  k_32_AS_8 = 0x27U,
  k_32_AS_8_8 = 0x28U,
  k_16_MPEG = 0x29U,
  k_16_16_MPEG = 0x2AU,
  k_8_INTERLACED = 0x2BU,
  k_32_AS_8_INTERLACED = 0x2CU,
  k_32_AS_8_8_INTERLACED = 0x2DU,
  k_16_INTERLACED = 0x2EU,
  k_16_MPEG_INTERLACED = 0x2FU,
  k_16_16_MPEG_INTERLACED = 0x30U,
  k_DXN = 0x31U,  // BC5 / 3Dc
  k_8_8_8_8_AS_16_16_16_16 = 0x32U,
  k_DXT1_AS_16_16_16_16 = 0x33U,
  k_DXT2_3_AS_16_16_16_16 = 0x34U,
  k_DXT4_5_AS_16_16_16_16 = 0x35U,
  k_2_10_10_10_AS_16_16_16_16 = 0x36U,
  k_10_11_11_AS_16_16_16_16 = 0x37U,
  k_11_11_10_AS_16_16_16_16 = 0x38U,
  k_32_32_32_FLOAT = 0x39U,
  k_DXT3A = 0x3AU,
  k_DXT5A = 0x3BU,  // BC4
  k_CTX1 = 0x3CU,
  k_DXT3A_AS_1_1_1_1 = 0x3DU,
  k_8_8_8_8_GAMMA_EDRAM = 0x3EU,
  k_2_10_10_10_FLOAT_EDRAM = 0x3FU,
};

// 6-bit Xenos vertex fetch data formats (matches vfetch instruction format field).
enum class VertexFormat : std::uint8_t {
  kUndefined = 0x00U,
  k_8_8_8_8 = 0x06U,
  k_2_10_10_10 = 0x07U,
  k_10_11_11 = 0x10U,
  k_11_11_10 = 0x11U,
  k_16_16 = 0x19U,
  k_16_16_16_16 = 0x1AU,
  k_16_16_FLOAT = 0x1FU,
  k_16_16_16_16_FLOAT = 0x20U,
  k_32 = 0x21U,
  k_32_32 = 0x22U,
  k_32_32_32_32 = 0x23U,
  k_32_FLOAT = 0x24U,
  k_32_32_FLOAT = 0x25U,
  k_32_32_32_32_FLOAT = 0x26U,
  k_32_32_32_FLOAT = 0x39U,
};

// 2-bit Xenos texture dimension encoding (SQ_TEX fetch constant word 5 [9..10]).
enum class TextureDimension : std::uint8_t {
  k1D = 0U,
  k2D = 1U,
  k3D = 2U,
  kCube = 3U,
};

// RB_COPY_CONTROL copy command (2-bit encoding).
enum class CopyCommand : std::uint8_t {
  kRaw = 0U,
  kConvert = 1U,
  kConstantOne = 2U,
  kNull = 3U,
};

// RB_COPY_CONTROL MSAA resolve sample filter (3-bit encoding).
enum class CopySampleSelect : std::uint8_t {
  kSample0 = 0U,
  kSample1 = 1U,
  kSample2 = 2U,
  kSample3 = 3U,
  kAverage2Samples01 = 4U,
  kAverage2Samples23 = 5U,
  kAverage4Samples = 6U,
};

// 3-bit comparison function (depth, stencil, alpha test).
enum class CompareFunction : std::uint8_t {
  kNever = 0U,
  kLess = 1U,
  kEqual = 2U,
  kLessEqual = 3U,
  kGreater = 4U,
  kNotEqual = 5U,
  kGreaterEqual = 6U,
  kAlways = 7U,
};

// 3-bit stencil operation (RB_DEPTHCONTROL).
enum class StencilOp : std::uint8_t {
  kKeep = 0U,
  kZero = 1U,
  kReplace = 2U,
  kIncrClamp = 3U,
  kDecrClamp = 4U,
  kInvert = 5U,
  kIncrWrap = 6U,
  kDecrWrap = 7U,
};

// 5-bit blend factor (RB_BLENDCONTROL0..3).
enum class BlendFactor : std::uint8_t {
  kZero = 0U,
  kOne = 1U,
  kSrcColor = 4U,
  kOneMinusSrcColor = 5U,
  kSrcAlpha = 6U,
  kOneMinusSrcAlpha = 7U,
  kDstColor = 8U,
  kOneMinusDstColor = 9U,
  kDstAlpha = 10U,
  kOneMinusDstAlpha = 11U,
  kConstantColor = 12U,
  kOneMinusConstantColor = 13U,
  kConstantAlpha = 14U,
  kOneMinusConstantAlpha = 15U,
  kSrcAlphaSaturate = 16U,
  kSrc1Color = 17U,
  kOneMinusSrc1Color = 18U,
  kSrc1Alpha = 19U,
  kOneMinusSrc1Alpha = 20U,
};

[[nodiscard]] constexpr bool IsDualSourceBlendFactor(BlendFactor factor) noexcept {
  const auto raw = static_cast<std::uint8_t>(factor);
  return raw >= static_cast<std::uint8_t>(BlendFactor::kSrc1Color) &&
         raw <= static_cast<std::uint8_t>(BlendFactor::kOneMinusSrc1Alpha);
}

// 3-bit blend combine operation (RB_BLENDCONTROL0..3).
enum class BlendOp : std::uint8_t {
  kAdd = 0U,
  kSubtract = 1U,
  kMin = 2U,
  kMax = 3U,
  kReverseSubtract = 4U,
};

// Triangle face culling mode (derived from PA_SU_SC_MODE_CNTL cull_front/cull_back).
enum class CullMode : std::uint8_t {
  kNone = 0U,
  kFront = 1U,
  kBack = 2U,
  kFrontAndBack = 3U,
};

// Polygon rasterization mode (PA_SU_SC_MODE_CNTL polymode_{front,back}_ptype).
enum class FillMode : std::uint8_t {
  kPoint = 0U,
  kLine = 1U,
  kSolid = 2U,
};

// Exact Xenos GPU 32-bit endian swap helper (involution for every Endian mode).
[[nodiscard]] constexpr std::uint32_t GpuEndianSwap32(std::uint32_t value, Endian endian) noexcept {
  switch (endian) {
    case Endian::kNone:
      return value;
    case Endian::k8in16:
      return ((value & 0x00FF00FFU) << 8U) | ((value & 0xFF00FF00U) >> 8U);
    case Endian::k8in32:
      return std::byteswap(value);
    case Endian::k16in32:
      return std::rotl(value, 16);
  }
  return value;
}

// Exact Xenos GPU 16-bit endian swap helper.
[[nodiscard]] constexpr std::uint16_t GpuEndianSwap16(std::uint16_t value, Endian endian) noexcept {
  switch (endian) {
    case Endian::k8in16:
    case Endian::k8in32:
      return std::byteswap(value);
    case Endian::kNone:
    case Endian::k16in32:
      return value;
  }
  return value;
}

// Exact Xenos GPU 16-bit guest RAM index fetch (S7-GPU-01):
// Mirrors `tex_untile.metal::xenos_load_u16` by swapping 16-bit halfword lanes `(hw ^ 1)` inside
// each 32-bit word for `k8in32` and `k16in32`, then byte-swapping within the 16-bit lane for
// `k8in16` and `k8in32`. Handles arbitrary 2-byte-aligned guest addresses (`phys_addr & 2`).
[[nodiscard]] inline std::uint16_t FetchGuestIndex16(const std::uint8_t* guest_ram_base,
                                                     std::size_t guest_ram_size,
                                                     std::uint32_t base_phys_addr,
                                                     std::uint32_t index, Endian endian) noexcept {
  if (guest_ram_base == nullptr) {
    return 0U;
  }
  const std::uint32_t base_hw = base_phys_addr >> 1U;
  const bool swap_hw = (endian == Endian::k8in32 || endian == Endian::k16in32);
  const std::uint32_t phys_hw = (base_hw + index) ^ (swap_hw ? 1U : 0U);
  const std::size_t byte_off = static_cast<std::size_t>(phys_hw) * sizeof(std::uint16_t);
  if (byte_off + sizeof(std::uint16_t) > guest_ram_size) {
    return 0U;
  }
  std::uint16_t raw = 0U;
  std::memcpy(&raw, guest_ram_base + byte_off, sizeof(raw));
  return GpuEndianSwap16(raw, endian);
}

// Exact Xenos GPU 32-bit guest RAM index fetch (bounds-checked, supporting all 4 VGT_DMA_SIZE
// SWAP_MODE endianness variants: kNone, k8in16, k8in32, k16in32).
[[nodiscard]] inline std::uint32_t FetchGuestIndex32(const std::uint8_t* guest_ram_base,
                                                     std::size_t guest_ram_size,
                                                     std::uint32_t base_phys_addr,
                                                     std::uint32_t index, Endian endian) noexcept {
  if (guest_ram_base == nullptr) {
    return 0U;
  }
  const std::size_t byte_off =
      static_cast<std::size_t>(base_phys_addr) + (static_cast<std::size_t>(index) * 4U);
  if (byte_off + sizeof(std::uint32_t) > guest_ram_size) {
    return 0U;
  }
  std::uint32_t raw = 0U;
  std::memcpy(&raw, guest_ram_base + byte_off, sizeof(raw));
  return GpuEndianSwap32(raw, endian);
}

// Exact Xenos GPU 16-bit index fetch from a byte span (starting at a 4-byte-aligned base when
// `base_byte_offset != 0`, e.g., `base_byte_offset = phys_addr & 3U`).
[[nodiscard]] inline std::uint16_t FetchIndex16FromBytes(
    std::span<const std::uint8_t> raw_bytes, std::uint32_t index, Endian endian,
    std::uint32_t base_byte_offset = 0U) noexcept {
  const std::uint32_t base_hw = base_byte_offset >> 1U;
  const bool swap_hw = (endian == Endian::k8in32 || endian == Endian::k16in32);
  const std::uint32_t hw = (base_hw + index) ^ (swap_hw ? 1U : 0U);
  const std::size_t byte_off = static_cast<std::size_t>(hw) * sizeof(std::uint16_t);
  if (byte_off + sizeof(std::uint16_t) > raw_bytes.size()) {
    return 0U;
  }
  std::uint16_t raw = 0U;
  std::memcpy(&raw, raw_bytes.data() + byte_off, sizeof(raw));
  return GpuEndianSwap16(raw, endian);
}

// Exact Xenos GPU 16-bit index fetch from inline 32-bit PM4 words (PM4_DRAW_INDX_2 immediate).
[[nodiscard]] constexpr std::uint16_t FetchIndex16FromWords(std::span<const std::uint32_t> words,
                                                            std::uint32_t index,
                                                            Endian endian) noexcept {
  const bool swap_hw = (endian == Endian::k8in32 || endian == Endian::k16in32);
  const std::uint32_t hw = index ^ (swap_hw ? 1U : 0U);
  const std::uint32_t word_idx = hw >> 1U;
  if (word_idx >= words.size()) {
    return 0U;
  }
  const std::uint32_t raw_word = words[word_idx];
  const auto raw16 =
      static_cast<std::uint16_t>((hw & 1U) == 0U ? (raw_word & 0xFFFFU) : (raw_word >> 16U));
  return GpuEndianSwap16(raw16, endian);
}

// Maps a 4-bit eDRAM ColorRenderTargetFormat to its canonical 6-bit ColorFormat equivalent.
[[nodiscard]] constexpr ColorFormat ColorRenderTargetFormatToColorFormat(
    ColorRenderTargetFormat format) noexcept {
  switch (format) {
    case ColorRenderTargetFormat::k_8_8_8_8:
      return ColorFormat::k_8_8_8_8;
    case ColorRenderTargetFormat::k_8_8_8_8_GAMMA:
      return ColorFormat::k_8_8_8_8_GAMMA;
    case ColorRenderTargetFormat::k_2_10_10_10:
      return ColorFormat::k_2_10_10_10;
    case ColorRenderTargetFormat::k_2_10_10_10_FLOAT:
      return ColorFormat::k_2_10_10_10_FLOAT;
    case ColorRenderTargetFormat::k_16_16:
      return ColorFormat::k_16_16;
    case ColorRenderTargetFormat::k_16_16_16_16:
      return ColorFormat::k_16_16_16_16;
    case ColorRenderTargetFormat::k_16_16_FLOAT:
      return ColorFormat::k_16_16_FLOAT;
    case ColorRenderTargetFormat::k_16_16_16_16_FLOAT:
      return ColorFormat::k_16_16_16_16_FLOAT;
    case ColorRenderTargetFormat::k_2_10_10_10_AS_16_16_16_16:
      return ColorFormat::k_2_10_10_10_AS_16_16_16_16;
    case ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16:
      return ColorFormat::k_2_10_10_10_FLOAT;
    case ColorRenderTargetFormat::k_32_FLOAT:
      return ColorFormat::k_32_FLOAT;
    case ColorRenderTargetFormat::k_32_32_FLOAT:
      return ColorFormat::k_32_32_FLOAT;
  }
  return ColorFormat::k_8_8_8_8;
}

// Returns true if an eDRAM ColorRenderTargetFormat occupies 64 bits per sample (halving tile
// width). On Xenos R500 hardware, k_2_10_10_10_AS_16_16_16_16 (10) and
// k_2_10_10_10_FLOAT_AS_16_16_16_16 (12) are stored as 32-bpp in eDRAM (2:10:10:10 / 7e3) and
// only expand to 16:16:16:16 on resolve/sampling.
[[nodiscard]] constexpr bool IsColorRenderTargetFormat64Bpp(
    ColorRenderTargetFormat format) noexcept {
  switch (format) {
    case ColorRenderTargetFormat::k_16_16_16_16:
    case ColorRenderTargetFormat::k_16_16_16_16_FLOAT:
    case ColorRenderTargetFormat::k_32_32_FLOAT:
      return true;
    default:
      return false;
  }
}

// Returns the number of MSAA samples per pixel for a given MsaaSamples setting.
[[nodiscard]] constexpr std::uint32_t MsaaSampleCount(MsaaSamples samples) noexcept {
  switch (samples) {
    case MsaaSamples::k1X:
      return 1U;
    case MsaaSamples::k2X:
      return 2U;
    case MsaaSamples::k4X:
      return 4U;
  }
  return 1U;
}

// Returns true when PrimitiveType represents a hardware-tessellated patch topology.
[[nodiscard]] constexpr bool IsPatchPrimitiveType(PrimitiveType type) noexcept {
  return type == PrimitiveType::kLinePatch || type == PrimitiveType::kTrianglePatch ||
         type == PrimitiveType::kQuadPatch;
}

[[nodiscard]] constexpr std::string_view PrimitiveTypeName(PrimitiveType type) noexcept {
  switch (type) {
    case PrimitiveType::kNone:
      return "None";
    case PrimitiveType::kPointList:
      return "PointList";
    case PrimitiveType::kLineList:
      return "LineList";
    case PrimitiveType::kLineStrip:
      return "LineStrip";
    case PrimitiveType::kTriangleList:
      return "TriangleList";
    case PrimitiveType::kTriangleFan:
      return "TriangleFan";
    case PrimitiveType::kTriangleStrip:
      return "TriangleStrip";
    case PrimitiveType::kTriangleWithWFlags:
      return "TriangleWithWFlags";
    case PrimitiveType::kRectangleList:
      return "RectangleList";
    case PrimitiveType::kLineLoop:
      return "LineLoop";
    case PrimitiveType::kQuadList:
      return "QuadList";
    case PrimitiveType::kQuadStrip:
      return "QuadStrip";
    case PrimitiveType::kPolygon:
      return "Polygon";
    case PrimitiveType::k2DCopyRectListV0:
      return "2DCopyRectListV0";
    case PrimitiveType::k2DCopyRectListV1:
      return "2DCopyRectListV1";
    case PrimitiveType::k2DCopyRectListV2:
      return "2DCopyRectListV2";
    case PrimitiveType::k2DCopyRectListV3:
      return "2DCopyRectListV3";
    case PrimitiveType::k2DFillRectList:
      return "2DFillRectList";
    case PrimitiveType::k2DLineStrip:
      return "2DLineStrip";
    case PrimitiveType::k2DTriStrip:
      return "2DTriStrip";
    case PrimitiveType::kLinePatch:
      return "LinePatch";
    case PrimitiveType::kTrianglePatch:
      return "TrianglePatch";
    case PrimitiveType::kQuadPatch:
      return "QuadPatch";
  }
  return "Unknown";
}

}  // namespace xello::gpu
