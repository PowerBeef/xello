// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/common/primitive_processor.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace xello::gpu {
namespace {

bool IsRectangleListType(PrimitiveType type) noexcept {
  switch (type) {
    case PrimitiveType::kRectangleList:
    case PrimitiveType::k2DCopyRectListV0:
    case PrimitiveType::k2DCopyRectListV1:
    case PrimitiveType::k2DCopyRectListV2:
    case PrimitiveType::k2DCopyRectListV3:
    case PrimitiveType::k2DFillRectList:
      return true;
    default:
      return false;
  }
}

struct RawIndexReader {
  std::span<const std::uint8_t> raw_bytes;
  IndexFormat idx_fmt = IndexFormat::kInt16;
  Endian endian = Endian::kNone;
  std::uint32_t count = 0U;
  std::uint32_t base_byte_offset = 0U;

  [[nodiscard]] std::uint32_t Read(std::uint32_t i) const noexcept {
    if (idx_fmt == IndexFormat::kInt16) {
      return static_cast<std::uint32_t>(
          FetchIndex16FromBytes(raw_bytes, i, endian, base_byte_offset));
    }
    const std::size_t off = static_cast<std::size_t>(base_byte_offset) +
                            (static_cast<std::size_t>(i) * sizeof(std::uint32_t));
    if (off + sizeof(std::uint32_t) > raw_bytes.size()) {
      return 0U;
    }
    std::uint32_t raw = 0U;
    std::memcpy(&raw, raw_bytes.data() + off, sizeof(std::uint32_t));
    return GpuEndianSwap32(raw, endian);
  }
};

struct AutoIndexReader {
  std::uint32_t base_index = 0U;
  std::uint32_t count = 0U;

  [[nodiscard]] std::uint32_t Read(std::uint32_t i) const noexcept { return base_index + i; }
};

template <typename IndexReader>
PrimitiveConversionResult ConvertWithReader(
    PrimitiveType src_type, const IndexReader& reader, bool reset_enabled,
    std::uint32_t effective_reset_index, std::vector<std::uint32_t>& out_indices,
    PrimitiveType* out_dst_type, std::vector<RectListSynthesisRecord>* out_rect_records) {
  out_indices.clear();
  if (out_rect_records != nullptr) {
    out_rect_records->clear();
  }

  const PrimitiveType dst_type = ConvertedPrimitiveType(src_type);
  PrimitiveConversionResult result{};
  result.dst_type = dst_type;
  result.converted = PrimitiveNeedsConversion(src_type);

  const auto finalize = [&]() -> PrimitiveConversionResult {
    result.output_index_count = static_cast<std::uint32_t>(out_indices.size());
    if (out_dst_type != nullptr) {
      *out_dst_type = result.dst_type;
    }
    return result;
  };

  if (src_type == PrimitiveType::kNone || reader.count == 0U) {
    return finalize();
  }

  const auto is_reset = [&](std::uint32_t idx) noexcept -> bool {
    return reset_enabled && idx == effective_reset_index;
  };

  // 1. kTriangleFan / kPolygon -> kTriangleList: (v0, v1, v2), (v0, v2, v3), ...
  if (src_type == PrimitiveType::kTriangleFan || src_type == PrimitiveType::kPolygon) {
    if (reader.count >= 3U) {
      out_indices.reserve(static_cast<std::size_t>(reader.count - 2U) * 3U);
    }
    std::uint32_t anchor = 0U;
    std::uint32_t prev = 0U;
    std::uint32_t run_len = 0U;
    for (std::uint32_t i = 0U; i < reader.count; ++i) {
      const std::uint32_t idx = reader.Read(i);
      if (is_reset(idx)) {
        run_len = 0U;
        continue;
      }
      if (run_len == 0U) {
        anchor = idx;
        run_len = 1U;
      } else if (run_len == 1U) {
        prev = idx;
        run_len = 2U;
      } else {
        out_indices.push_back(anchor);
        out_indices.push_back(prev);
        out_indices.push_back(idx);
        prev = idx;
        ++result.primitive_count;
      }
    }
    return finalize();
  }

  // 2. kLineLoop -> kLineList: (v0, v1), (v1, v2), ..., (v_{n-1}, v0) per restart-delimited loop.
  if (src_type == PrimitiveType::kLineLoop) {
    out_indices.reserve(static_cast<std::size_t>(reader.count) * 2U);
    std::uint32_t first = 0U;
    std::uint32_t prev = 0U;
    std::uint32_t run_len = 0U;

    const auto close_loop = [&]() {
      if (run_len >= 2U) {
        out_indices.push_back(prev);
        out_indices.push_back(first);
        ++result.primitive_count;
      }
      run_len = 0U;
    };

    for (std::uint32_t i = 0U; i < reader.count; ++i) {
      const std::uint32_t idx = reader.Read(i);
      if (is_reset(idx)) {
        close_loop();
        continue;
      }
      if (run_len == 0U) {
        first = idx;
        prev = idx;
        run_len = 1U;
      } else {
        out_indices.push_back(prev);
        out_indices.push_back(idx);
        prev = idx;
        ++run_len;
        ++result.primitive_count;
      }
    }
    close_loop();
    return finalize();
  }

  // 3. kQuadList -> kTriangleList: (v0, v1, v2, v3) -> (v0, v1, v2), (v0, v2, v3).
  if (src_type == PrimitiveType::kQuadList) {
    out_indices.reserve((static_cast<std::size_t>(reader.count) / 4U) * 6U);
    std::array<std::uint32_t, 4> quad{};
    std::uint32_t q_len = 0U;
    for (std::uint32_t i = 0U; i < reader.count; ++i) {
      const std::uint32_t idx = reader.Read(i);
      if (is_reset(idx)) {
        q_len = 0U;
        continue;
      }
      quad[q_len++] = idx;
      if (q_len == 4U) {
        out_indices.push_back(quad[0]);
        out_indices.push_back(quad[1]);
        out_indices.push_back(quad[2]);
        out_indices.push_back(quad[0]);
        out_indices.push_back(quad[2]);
        out_indices.push_back(quad[3]);
        result.primitive_count += 2U;
        q_len = 0U;
      }
    }
    return finalize();
  }

  // 4. kQuadStrip -> kTriangleList: pairs (a0, b0), (a1, b1) -> (a0, b0, a1), (b0, b1, a1).
  if (src_type == PrimitiveType::kQuadStrip) {
    if (reader.count >= 4U) {
      out_indices.reserve((static_cast<std::size_t>(reader.count - 2U) / 2U) * 6U);
    }
    std::array<std::uint32_t, 4> ring{};
    std::uint32_t run_len = 0U;
    for (std::uint32_t i = 0U; i < reader.count; ++i) {
      const std::uint32_t idx = reader.Read(i);
      if (is_reset(idx)) {
        run_len = 0U;
        continue;
      }
      if (run_len < 4U) {
        ring[run_len++] = idx;
      } else {
        ring[0] = ring[2];
        ring[1] = ring[3];
        ring[2] = idx;
        run_len = 3U;
      }
      if (run_len == 4U) {
        out_indices.push_back(ring[0]);
        out_indices.push_back(ring[1]);
        out_indices.push_back(ring[2]);
        out_indices.push_back(ring[1]);
        out_indices.push_back(ring[3]);
        out_indices.push_back(ring[2]);
        result.primitive_count += 2U;
      }
    }
    return finalize();
  }

  // 5. kRectangleList -> kTriangleList: 3 vertices (v0, v1, v2) -> 2 triangles (v0, v1, v2) +
  //    (v1, v3_synth, v2) where v3_synth extrapolates v1 + v2 - v0.
  if (IsRectangleListType(src_type)) {
    std::uint32_t max_src_index = 0U;
    bool has_any_valid = false;
    for (std::uint32_t i = 0U; i < reader.count; ++i) {
      const std::uint32_t idx = reader.Read(i);
      if (is_reset(idx)) {
        continue;
      }
      if (!has_any_valid || idx > max_src_index) {
        max_src_index = idx;
        has_any_valid = true;
      }
    }

    const std::uint32_t v3_base =
        (has_any_valid && max_src_index < (metal_primitive_restart_index_32 - 1U))
            ? (max_src_index + 1U)
            : 0U;
    const std::uint32_t est_rects = reader.count / 3U;
    out_indices.reserve(static_cast<std::size_t>(est_rects) * 6U);
    if (out_rect_records != nullptr) {
      out_rect_records->reserve(est_rects);
    }

    std::array<std::uint32_t, 3> rect{};
    std::uint32_t r_len = 0U;
    std::uint32_t rect_idx = 0U;
    for (std::uint32_t i = 0U; i < reader.count; ++i) {
      const std::uint32_t idx = reader.Read(i);
      if (is_reset(idx)) {
        r_len = 0U;
        continue;
      }
      rect[r_len++] = idx;
      if (r_len == 3U) {
        const std::uint32_t v3_idx = v3_base + rect_idx;
        out_indices.push_back(rect[0]);
        out_indices.push_back(rect[1]);
        out_indices.push_back(rect[2]);
        out_indices.push_back(rect[1]);
        out_indices.push_back(v3_idx);
        out_indices.push_back(rect[2]);
        if (out_rect_records != nullptr) {
          out_rect_records->push_back(RectListSynthesisRecord{
              .v0_index = rect[0],
              .v1_index = rect[1],
              .v2_index = rect[2],
              .synthesized_v3_index = v3_idx,
          });
        }
        ++rect_idx;
        result.primitive_count += 2U;
        r_len = 0U;
      }
    }
    if (rect_idx > 0U) {
      result.requires_rect_v3_expansion = true;
      result.rect_v3_base_index = v3_base;
    }
    return finalize();
  }

  // 6. Native list topologies (kPointList, kLineList, kTriangleList, kTriangleWithWFlags).
  if (dst_type == PrimitiveType::kPointList) {
    out_indices.reserve(reader.count);
    for (std::uint32_t i = 0U; i < reader.count; ++i) {
      const std::uint32_t idx = reader.Read(i);
      if (is_reset(idx)) {
        continue;
      }
      out_indices.push_back(idx);
      ++result.primitive_count;
    }
    return finalize();
  }

  if (dst_type == PrimitiveType::kLineList) {
    out_indices.reserve(reader.count);
    std::array<std::uint32_t, 2> seg{};
    std::uint32_t s_len = 0U;
    for (std::uint32_t i = 0U; i < reader.count; ++i) {
      const std::uint32_t idx = reader.Read(i);
      if (is_reset(idx)) {
        s_len = 0U;
        continue;
      }
      seg[s_len++] = idx;
      if (s_len == 2U) {
        out_indices.push_back(seg[0]);
        out_indices.push_back(seg[1]);
        ++result.primitive_count;
        s_len = 0U;
      }
    }
    return finalize();
  }

  if (dst_type == PrimitiveType::kTriangleList) {
    out_indices.reserve(reader.count);
    std::array<std::uint32_t, 3> tri{};
    std::uint32_t t_len = 0U;
    for (std::uint32_t i = 0U; i < reader.count; ++i) {
      const std::uint32_t idx = reader.Read(i);
      if (is_reset(idx)) {
        t_len = 0U;
        continue;
      }
      tri[t_len++] = idx;
      if (t_len == 3U) {
        out_indices.push_back(tri[0]);
        out_indices.push_back(tri[1]);
        out_indices.push_back(tri[2]);
        ++result.primitive_count;
        t_len = 0U;
      }
    }
    return finalize();
  }

  // 7. Native strips (kLineStrip, kTriangleStrip) with Metal canonical restart remapping.
  if (dst_type == PrimitiveType::kLineStrip || dst_type == PrimitiveType::kTriangleStrip) {
    const std::uint32_t min_verts = (dst_type == PrimitiveType::kLineStrip) ? 2U : 3U;
    out_indices.reserve(reader.count);
    std::uint32_t run_len = 0U;
    for (std::uint32_t i = 0U; i < reader.count; ++i) {
      const std::uint32_t idx = reader.Read(i);
      if (is_reset(idx)) {
        out_indices.push_back(metal_primitive_restart_index_32);
        run_len = 0U;
        continue;
      }
      out_indices.push_back(idx);
      ++run_len;
      if (run_len >= min_verts) {
        ++result.primitive_count;
      }
    }
    return finalize();
  }

  // 8. Patch topologies (kLinePatch, kTrianglePatch, kQuadPatch) pass through endian-decoded.
  out_indices.reserve(reader.count);
  for (std::uint32_t i = 0U; i < reader.count; ++i) {
    const std::uint32_t idx = reader.Read(i);
    if (is_reset(idx)) {
      continue;
    }
    out_indices.push_back(idx);
  }
  const std::uint32_t verts_per_patch =
      (dst_type == PrimitiveType::kLinePatch)
          ? 2U
          : ((dst_type == PrimitiveType::kTrianglePatch) ? 3U : 4U);
  result.primitive_count = static_cast<std::uint32_t>(out_indices.size()) / verts_per_patch;
  return finalize();
}

}  // namespace

PrimitiveConversionResult ConvertPrimitiveIndices(
    PrimitiveType src_type, IndexFormat idx_fmt, Endian endian,
    std::span<const std::uint8_t> raw_indices, std::uint32_t index_count, bool reset_enabled,
    std::uint32_t reset_index, std::vector<std::uint32_t>& out_indices, PrimitiveType* out_dst_type,
    std::vector<RectListSynthesisRecord>* out_rect_records, std::uint32_t base_byte_offset) {
  const std::size_t elem_size =
      (idx_fmt == IndexFormat::kInt16) ? sizeof(std::uint16_t) : sizeof(std::uint32_t);
  const std::size_t usable_bytes =
      (raw_indices.size() > base_byte_offset) ? (raw_indices.size() - base_byte_offset) : 0U;
  const auto available_count = static_cast<std::uint32_t>(usable_bytes / elem_size);
  const std::uint32_t effective_count = std::min(index_count, available_count);
  const std::uint32_t effective_reset =
      (idx_fmt == IndexFormat::kInt16) ? (reset_index & 0xFFFFU) : reset_index;

  const RawIndexReader reader{
      .raw_bytes = raw_indices,
      .idx_fmt = idx_fmt,
      .endian = endian,
      .count = effective_count,
      .base_byte_offset = base_byte_offset,
  };
  return ConvertWithReader(src_type, reader, reset_enabled, effective_reset, out_indices,
                           out_dst_type, out_rect_records);
}

PrimitiveConversionResult ConvertPrimitiveIndices(
    PrimitiveType src_type, std::uint32_t index_count, std::vector<std::uint32_t>& out_indices,
    PrimitiveType* out_dst_type, std::uint32_t base_index,
    std::vector<RectListSynthesisRecord>* out_rect_records) {
  const AutoIndexReader reader{
      .base_index = base_index,
      .count = index_count,
  };
  return ConvertWithReader(src_type, reader, false, 0U, out_indices, out_dst_type,
                           out_rect_records);
}

void ExpandRectangleListVertices(std::span<const Float4> src_vertices,
                                 std::span<const RectListSynthesisRecord> records,
                                 std::vector<Float4>& out_vertices) {
  std::size_t required_size = src_vertices.size();
  for (const RectListSynthesisRecord& rec : records) {
    const std::size_t needed = static_cast<std::size_t>(rec.synthesized_v3_index) + 1U;
    if (needed > required_size) {
      required_size = needed;
    }
  }
  out_vertices.assign(required_size, Float4{});
  std::ranges::copy(src_vertices, out_vertices.begin());

  for (const RectListSynthesisRecord& rec : records) {
    if (rec.v0_index >= src_vertices.size() || rec.v1_index >= src_vertices.size() ||
        rec.v2_index >= src_vertices.size()) {
      continue;
    }
    out_vertices[rec.synthesized_v3_index] = ExtrapolateRectangleListVertex(
        src_vertices[rec.v0_index], src_vertices[rec.v1_index], src_vertices[rec.v2_index]);
  }
}

}  // namespace xello::gpu
