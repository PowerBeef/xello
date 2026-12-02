// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/xenos.h"

#include <cstdint>
#include <span>
#include <vector>

namespace xello::gpu {

// Canonical 32-bit primitive-restart token mandated by Apple Metal for MTLIndexTypeUInt32.
inline constexpr std::uint32_t metal_primitive_restart_index_32 = 0xFFFFFFFFU;

// Describes one synthesized 4th parallelogram corner (v3 = v1 + v2 - v0) produced when converting
// Xenos kRectangleList (3 vertices per rect) into kTriangleList (2 triangles / 6 indices).
struct RectListSynthesisRecord {
  std::uint32_t v0_index = 0U;
  std::uint32_t v1_index = 0U;
  std::uint32_t v2_index = 0U;
  std::uint32_t synthesized_v3_index = 0U;

  [[nodiscard]] constexpr bool operator==(const RectListSynthesisRecord&) const noexcept = default;
};

// Summary returned by ConvertPrimitiveIndices().
struct PrimitiveConversionResult {
  PrimitiveType dst_type = PrimitiveType::kNone;
  std::uint32_t output_index_count = 0U;
  std::uint32_t primitive_count = 0U;
  bool converted = false;
  bool requires_rect_v3_expansion = false;
  std::uint32_t rect_v3_base_index = 0U;

  [[nodiscard]] constexpr bool operator==(const PrimitiveConversionResult&) const noexcept =
      default;
};

// Returns true when `type` is not natively rasterizable by Metal and must be rewritten.
[[nodiscard]] constexpr bool PrimitiveNeedsConversion(PrimitiveType type) noexcept {
  switch (type) {
    case PrimitiveType::kTriangleFan:
    case PrimitiveType::kPolygon:
    case PrimitiveType::kLineLoop:
    case PrimitiveType::kQuadList:
    case PrimitiveType::kQuadStrip:
    case PrimitiveType::kRectangleList:
    case PrimitiveType::kTriangleWithWFlags:
    case PrimitiveType::k2DCopyRectListV0:
    case PrimitiveType::k2DCopyRectListV1:
    case PrimitiveType::k2DCopyRectListV2:
    case PrimitiveType::k2DCopyRectListV3:
    case PrimitiveType::k2DFillRectList:
    case PrimitiveType::k2DLineStrip:
    case PrimitiveType::k2DTriStrip:
      return true;
    default:
      return false;
  }
}

// Returns the target Metal-compatible PrimitiveType emitted by ConvertPrimitiveIndices().
[[nodiscard]] constexpr PrimitiveType ConvertedPrimitiveType(PrimitiveType src_type) noexcept {
  switch (src_type) {
    case PrimitiveType::kTriangleFan:
    case PrimitiveType::kPolygon:
    case PrimitiveType::kQuadList:
    case PrimitiveType::kQuadStrip:
    case PrimitiveType::kRectangleList:
    case PrimitiveType::kTriangleWithWFlags:
    case PrimitiveType::k2DCopyRectListV0:
    case PrimitiveType::k2DCopyRectListV1:
    case PrimitiveType::k2DCopyRectListV2:
    case PrimitiveType::k2DCopyRectListV3:
    case PrimitiveType::k2DFillRectList:
      return PrimitiveType::kTriangleList;
    case PrimitiveType::kLineLoop:
      return PrimitiveType::kLineList;
    case PrimitiveType::k2DLineStrip:
      return PrimitiveType::kLineStrip;
    case PrimitiveType::k2DTriStrip:
      return PrimitiveType::kTriangleStrip;
    default:
      return src_type;
  }
}

// Exact Xenos kRectangleList 4th-vertex parallelogram extrapolation: v3 = v1 + v2 - v0.
// Applies component-wise to clip-space positions, UVs, and linear vertex attributes.
[[nodiscard]] constexpr Float4 ExtrapolateRectangleListVertex(const Float4& v0, const Float4& v1,
                                                              const Float4& v2) noexcept {
  return Float4{
      .x = (v1.x + v2.x) - v0.x,
      .y = (v1.y + v2.y) - v0.y,
      .z = (v1.z + v2.z) - v0.z,
      .w = (v1.w + v2.w) - v0.w,
  };
}

// Converts raw guest index buffer bytes (endian-swapped 16-bit or 32-bit indices) into a
// Metal-ready 32-bit index stream, handling kTriangleFan, kPolygon, kLineLoop, kQuadList,
// kQuadStrip, kRectangleList, primitive-restart indices, and list/strip pass-through.
// `out_indices` (and optional `out_rect_records`) are cleared before writing so callers can reuse
// scratch vectors with zero steady-state allocations.
PrimitiveConversionResult ConvertPrimitiveIndices(
    PrimitiveType src_type, IndexFormat idx_fmt, Endian endian,
    std::span<const std::uint8_t> raw_indices, std::uint32_t index_count, bool reset_enabled,
    std::uint32_t reset_index, std::vector<std::uint32_t>& out_indices, PrimitiveType* out_dst_type,
    std::vector<RectListSynthesisRecord>* out_rect_records = nullptr,
    std::uint32_t base_byte_offset = 0U);

// Auto-indexed overload (no guest index buffer: synthesizes sequential indices starting at
// `base_index`, converting non-Metal topologies identically to the indexed overload).
PrimitiveConversionResult ConvertPrimitiveIndices(
    PrimitiveType src_type, std::uint32_t index_count, std::vector<std::uint32_t>& out_indices,
    PrimitiveType* out_dst_type, std::uint32_t base_index = 0U,
    std::vector<RectListSynthesisRecord>* out_rect_records = nullptr);

// Expands a Float4 attribute stream by appending synthesized 4th corners (`v1 + v2 - v0`) at each
// record's `synthesized_v3_index`.
void ExpandRectangleListVertices(std::span<const Float4> src_vertices,
                                 std::span<const RectListSynthesisRecord> records,
                                 std::vector<Float4>& out_vertices);

}  // namespace xello::gpu
