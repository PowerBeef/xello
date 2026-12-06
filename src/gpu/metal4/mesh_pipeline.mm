// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/metal4/mesh_pipeline.h"

#include "embedded_prim_point_sprite_mesh.h"
#include "embedded_prim_rect_quad_mesh.h"
#include "embedded_tess_patch_mesh.h"
#include "metal4_internal.h"
#include "primitives/prim_mesh_types.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/gpu/metal4/metal4_context.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

namespace xello::gpu::metal4 {

namespace {

constexpr float k_tess_min_hw = 1.0F;
constexpr float k_tess_max_hw = static_cast<float>(shaders::k_tess_max_level);
constexpr std::size_t k_dummy_constants_bytes = 256U * 4U * sizeof(float);  // 4 KiB = 256 x float4

enum class MeshPipelineKind : std::uint8_t {
  kRectQuad = 0U,
  kPointSprite = 1U,
  kTessTriQuad = 2U,
  kTessLine = 3U,
};

struct MeshPsoKey {
  MeshPipelineKind kind = MeshPipelineKind::kRectQuad;
  std::uint16_t color_pixel_format = 0U;
  std::uint8_t sample_count = 1U;
  std::uint8_t write_mask = 0xFU;
  bool alpha_to_coverage = false;
  std::uint64_t guest_ps_hash = 0U;

  [[nodiscard]] constexpr bool operator==(const MeshPsoKey&) const noexcept = default;
};

struct MeshPsoKeyHash {
  [[nodiscard]] std::size_t operator()(const MeshPsoKey& k) const noexcept {
    const std::uint64_t packed = static_cast<std::uint64_t>(k.kind) |
                                 (static_cast<std::uint64_t>(k.sample_count) << 8U) |
                                 (static_cast<std::uint64_t>(k.color_pixel_format) << 16U) |
                                 (static_cast<std::uint64_t>(k.write_mask & 0xFU) << 32U) |
                                 (k.alpha_to_coverage ? (1ULL << 36U) : 0ULL);
    return std::hash<std::uint64_t>{}(packed ^ (k.guest_ps_hash * 0x9E3779B97F4A7C15ULL));
  }
};

[[nodiscard]] constexpr bool IsRectangleListVariant(PrimitiveType type) noexcept {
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

[[nodiscard]] constexpr std::uint32_t CeilDiv(std::uint32_t num, std::uint32_t den) noexcept {
  return (num + den - 1U) / den;
}

[[nodiscard]] constexpr Float4 ExtrapolateFloat4(const Float4& a, const Float4& b,
                                                 const Float4& c) noexcept {
  return Float4{
      .x = (a.x + b.x) - c.x,
      .y = (a.y + b.y) - c.y,
      .z = (a.z + b.z) - c.z,
      .w = (a.w + b.w) - c.w,
  };
}

[[nodiscard]] Float4 ExtrapolateClipPosition(const Float4& a, const Float4& b,
                                             const Float4& c) noexcept {
  const Float4 pos = ExtrapolateFloat4(a, b, c);
  if (a.w > 1e-6F && b.w > 1e-6F && c.w > 1e-6F && pos.w <= 1e-6F) {
    const float safe_w = std::min(a.w, b.w);
    const float nx = (a.x / a.w) + (b.x / b.w) - (c.x / c.w);
    const float ny = (a.y / a.w) + (b.y / b.w) - (c.y / c.w);
    const float nz = (a.z / a.w) + (b.z / b.w) - (c.z / c.w);
    return Float4{.x = nx * safe_w, .y = ny * safe_w, .z = nz * safe_w, .w = safe_w};
  }
  return pos;
}

[[nodiscard]] std::array<float, 2U> ClipToNdc2(const Float4& c) noexcept {
  const float inv_w = (std::fabs(c.w) > 1e-6F) ? (1.0F / c.w) : 1.0F;
  return {c.x * inv_w, c.y * inv_w};
}

[[nodiscard]] float ClampPointDim(float raw_px, float min_px, float max_px) noexcept {
  const float lo = std::max(0.0F, std::isfinite(min_px) ? min_px : 0.0F);
  const float hi = (std::isfinite(max_px) && max_px >= lo) ? max_px : lo;
  if (!std::isfinite(raw_px)) {
    return lo;
  }
  return std::clamp(raw_px, lo, hi);
}

[[nodiscard]] std::uint32_t PatchTopologyCode(PrimitiveType type) noexcept {
  switch (type) {
    case PrimitiveType::kTrianglePatch:
      return shaders::k_tess_topo_triangle;
    case PrimitiveType::kQuadPatch:
      return shaders::k_tess_topo_quad;
    case PrimitiveType::kLinePatch:
      return shaders::k_tess_topo_line;
    default:
      return shaders::k_tess_topo_triangle;
  }
}

}  // namespace

// =============================================================================
// Pure CPU-Testable Xenos Primitive & Tessellation Reference Math
// =============================================================================

bool SupportsPrimitiveType(PrimitiveType type) noexcept {
  if (IsRectangleListVariant(type)) {
    return true;
  }
  switch (type) {
    case PrimitiveType::kQuadList:
    case PrimitiveType::kPointList:
    case PrimitiveType::kLinePatch:
    case PrimitiveType::kTrianglePatch:
    case PrimitiveType::kQuadPatch:
      return true;
    default:
      return false;
  }
}

TessellationMode DecodeVgtHosTessMode(std::uint32_t vgt_hos_cntl) noexcept {
  switch (vgt_hos_cntl & 0x3U) {
    case 1U:
      return TessellationMode::kContinuous;
    case 2U:
      return TessellationMode::kAdaptive;
    case 0U:
    default:
      return TessellationMode::kDiscrete;
  }
}

TessFactorResult ComputeTessFactor(float raw_factor, TessellationMode mode, float min_tess_level,
                                   float max_tess_level) noexcept {
  const float safe_min = std::isfinite(min_tess_level) ? min_tess_level : k_tess_min_hw;
  const float safe_max = std::isfinite(max_tess_level) ? max_tess_level : k_tess_max_hw;
  const float lo = std::clamp(safe_min, k_tess_min_hw, k_tess_max_hw);
  const float hi = std::clamp(safe_max, lo, k_tess_max_hw);
  const float clamped = std::isfinite(raw_factor) ? std::clamp(raw_factor, lo, hi) : lo;

  std::uint32_t segs = 1U;
  if (mode == TessellationMode::kDiscrete) {
    segs = std::clamp<std::uint32_t>(static_cast<std::uint32_t>(std::floor(clamped)), 1U,
                                     shaders::k_tess_max_level);
  } else {
    // Continuous & adaptive modes use C0-continuous symmetric fractional-even partitioning.
    if (clamped <= 1.0F) {
      segs = 1U;
    } else {
      const auto half_n =
          std::max<std::uint32_t>(1U, static_cast<std::uint32_t>(std::ceil(clamped * 0.5F)));
      segs = std::clamp<std::uint32_t>(half_n * 2U, 2U, shaders::k_tess_max_level);
    }
  }
  return TessFactorResult{
      .clamped_factor = clamped,
      .segments = segs,
  };
}

float EvaluateTessCoord(std::uint32_t vertex_index, std::uint32_t segments, float clamped_factor,
                        TessellationMode mode) noexcept {
  if (segments <= 1U) {
    return (vertex_index == 0U) ? 0.0F : 1.0F;
  }
  if (vertex_index == 0U) {
    return 0.0F;
  }
  if (vertex_index >= segments) {
    return 1.0F;
  }
  if (mode == TessellationMode::kDiscrete || clamped_factor >= static_cast<float>(segments)) {
    return static_cast<float>(vertex_index) / static_cast<float>(segments);
  }
  const std::uint32_t half_n = segments >> 1U;
  if (vertex_index == half_n) {
    return 0.5F;
  }
  const float denom = std::max(clamped_factor, 1.0F);
  if (vertex_index < half_n) {
    return std::min(0.5F, static_cast<float>(vertex_index) / denom);
  }
  const std::uint32_t mirror = segments - vertex_index;
  return 1.0F - std::min(0.5F, static_cast<float>(mirror) / denom);
}

TessMeshTopologyCounts ComputeTessTopologyCounts(PrimitiveType patch_type, TessellationMode mode,
                                                 const std::array<float, 4U>& edge_factors,
                                                 const std::array<float, 2U>& inside_factors,
                                                 float min_tess_level,
                                                 float max_tess_level) noexcept {
  std::array<std::uint32_t, 4U> es{};
  std::uint32_t in_u = 1U;
  std::uint32_t in_v = 1U;

  if (mode == TessellationMode::kAdaptive) {
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      es[i] = ComputeTessFactor(edge_factors[i], mode, min_tess_level, max_tess_level).segments;
    }
    in_u = ComputeTessFactor(inside_factors[0], mode, min_tess_level, max_tess_level).segments;
    in_v = ComputeTessFactor(inside_factors[1], mode, min_tess_level, max_tess_level).segments;
  } else {
    const std::uint32_t u =
        ComputeTessFactor(edge_factors[0], mode, min_tess_level, max_tess_level).segments;
    es.fill(u);
    in_u = u;
    in_v = u;
  }

  if (patch_type == PrimitiveType::kLinePatch) {
    return TessMeshTopologyCounts{
        .vertex_count = es[0] + 1U,
        .primitive_count = es[0],
        .mesh_threadgroups = 1U,
    };
  }

  if (patch_type == PrimitiveType::kQuadPatch) {
    const bool uniform_quad =
        (es[0] == es[2]) && (es[1] == es[3]) && (in_u == es[0]) && (in_v == es[1]);
    if (uniform_quad) {
      const std::uint32_t tiles_u = CeilDiv(in_u, shaders::k_tess_tile_size);
      const std::uint32_t tiles_v = CeilDiv(in_v, shaders::k_tess_tile_size);
      return TessMeshTopologyCounts{
          .vertex_count = (in_u + 1U) * (in_v + 1U),
          .primitive_count = 2U * in_u * in_v,
          .mesh_threadgroups = tiles_u * tiles_v,
      };
    }
    if (in_u <= 1U || in_v <= 1U) {
      const std::uint32_t ring = es[0] + es[1] + es[2] + es[3];
      return TessMeshTopologyCounts{
          .vertex_count = ring + 1U,
          .primitive_count = ring,
          .mesh_threadgroups = 1U,
      };
    }
    const std::uint32_t iq_u = in_u - 2U;
    const std::uint32_t iq_v = in_v - 2U;
    const std::uint32_t interior_tgs =
        (iq_u > 0U && iq_v > 0U)
            ? (CeilDiv(iq_u, shaders::k_tess_tile_size) * CeilDiv(iq_v, shaders::k_tess_tile_size))
            : 0U;
    const std::uint32_t outer_ring = es[0] + es[1] + es[2] + es[3];
    const std::uint32_t inner_verts = (in_u - 1U) * (in_v - 1U);
    const std::uint32_t prims = (2U * iq_u * iq_v) + outer_ring + (2U * iq_u) + (2U * iq_v);
    return TessMeshTopologyCounts{
        .vertex_count = outer_ring + inner_verts,
        .primitive_count = prims,
        .mesh_threadgroups = interior_tgs + 4U,
    };
  }

  if (patch_type == PrimitiveType::kTrianglePatch) {
    const bool uniform_tri = (es[0] == es[1]) && (es[1] == es[2]) && (in_u == es[0]);
    if (uniform_tri) {
      return TessMeshTopologyCounts{
          .vertex_count = ((in_u + 1U) * (in_u + 2U)) / 2U,
          .primitive_count = in_u * in_u,
          .mesh_threadgroups = CeilDiv(in_u, shaders::k_tess_tile_size),
      };
    }
    if (in_u <= 2U) {
      const std::uint32_t ring = es[0] + es[1] + es[2];
      return TessMeshTopologyCounts{
          .vertex_count = ring + 1U,
          .primitive_count = ring,
          .mesh_threadgroups = 1U,
      };
    }
    const std::uint32_t m = in_u - 3U;
    const std::uint32_t interior_tgs = (m > 0U) ? CeilDiv(m, shaders::k_tess_tile_size) : 0U;
    const std::uint32_t outer_ring = es[0] + es[1] + es[2];
    const std::uint32_t inner_verts = ((m + 1U) * (m + 2U)) / 2U;
    const std::uint32_t prims = (m * m) + outer_ring + (3U * m);
    return TessMeshTopologyCounts{
        .vertex_count = outer_ring + inner_verts,
        .primitive_count = prims,
        .mesh_threadgroups = interior_tgs + 3U,
    };
  }

  return TessMeshTopologyCounts{};
}

RectSynthesisResult SynthesizeRectangleListCorner(const Float4& p0, const Float4& p1,
                                                  const Float4& p2, const Float4& a0,
                                                  const Float4& a1, const Float4& a2,
                                                  RectDiagonalMode mode, float viewport_width,
                                                  float viewport_height) noexcept {
  RectDiagonalMode resolved = mode;
  if (resolved == RectDiagonalMode::kAuto) {
    const auto q0 = ClipToNdc2(p0);
    const auto q1 = ClipToNdc2(p1);
    const auto q2 = ClipToNdc2(p2);
    constexpr float k_eps = 1e-5F;

    // 1. Axis-aligned right-angle corner test (exact Xenos VGT hardware rule for screen quads).
    const bool ra0 = (std::fabs(q1[0] - q0[0]) <= k_eps && std::fabs(q2[1] - q0[1]) <= k_eps) ||
                     (std::fabs(q1[1] - q0[1]) <= k_eps && std::fabs(q2[0] - q0[0]) <= k_eps);
    const bool ra1 = (std::fabs(q0[0] - q1[0]) <= k_eps && std::fabs(q2[1] - q1[1]) <= k_eps) ||
                     (std::fabs(q0[1] - q1[1]) <= k_eps && std::fabs(q2[0] - q1[0]) <= k_eps);
    const bool ra2 = (std::fabs(q0[0] - q2[0]) <= k_eps && std::fabs(q1[1] - q2[1]) <= k_eps) ||
                     (std::fabs(q0[1] - q2[1]) <= k_eps && std::fabs(q1[0] - q2[0]) <= k_eps);
    if (ra0) {
      resolved = RectDiagonalMode::kDiagV1V2;
    } else if (ra1) {
      resolved = RectDiagonalMode::kDiagV0V2;
    } else if (ra2) {
      resolved = RectDiagonalMode::kDiagV0V1;
    } else {
      // 2. Rotated 2D right-angle rectangle (uniform w): pick the unique ~90-degree corner in
      //    aspect-corrected screen space rather than longest 2D NDC edge.
      bool found_ortho = false;
      const float max_w = std::max({1.0F, std::fabs(p0.w), std::fabs(p1.w), std::fabs(p2.w)});
      const bool w_agrees =
          (std::fabs(p0.w - p1.w) <= 1e-4F * max_w) && (std::fabs(p0.w - p2.w) <= 1e-4F * max_w);
      if (w_agrees) {
        const float sx = std::max(viewport_width, 1.0F);
        const float sy = std::max(viewport_height, 1.0F);
        const float e01x = (q1[0] - q0[0]) * sx;
        const float e01y = (q1[1] - q0[1]) * sy;
        const float e02x = (q2[0] - q0[0]) * sx;
        const float e02y = (q2[1] - q0[1]) * sy;
        const float e12x = (q2[0] - q1[0]) * sx;
        const float e12y = (q2[1] - q1[1]) * sy;
        const float l01 = std::hypot(e01x, e01y);
        const float l02 = std::hypot(e02x, e02y);
        const float l12 = std::hypot(e12x, e12y);
        if (l01 > 1e-6F && l02 > 1e-6F && l12 > 1e-6F) {
          const float cos0 = std::fabs((e01x * e02x) + (e01y * e02y)) / (l01 * l02);
          const float cos1 = std::fabs((-e01x * e12x) + (-e01y * e12y)) / (l01 * l12);
          const float cos2 = std::fabs((-e02x * -e12x) + (-e02y * -e12y)) / (l02 * l12);
          constexpr float k_ortho_tol = 1e-3F;
          if (cos0 <= k_ortho_tol && cos0 + k_ortho_tol < std::min(cos1, cos2)) {
            resolved = RectDiagonalMode::kDiagV1V2;
            found_ortho = true;
          } else if (cos1 <= k_ortho_tol && cos1 + k_ortho_tol < std::min(cos0, cos2)) {
            resolved = RectDiagonalMode::kDiagV0V2;
            found_ortho = true;
          } else if (cos2 <= k_ortho_tol && cos2 + k_ortho_tol < std::min(cos0, cos1)) {
            resolved = RectDiagonalMode::kDiagV0V1;
            found_ortho = true;
          }
        }
      }
      if (!found_ortho) {
        // 3. General / sheared / perspective-projected D3DPT_RECTLIST fallback:
        //    Canonical Xenos VGT 3-corner rule (origin at v0, diagonal v1-v2, v3 = v1 + v2 - v0),
        //    guarding against flipping behind w = 0 for positive-w quads.
        resolved = RectDiagonalMode::kDiagV1V2;
        if (p0.w > 1e-6F && p1.w > 1e-6F && p2.w > 1e-6F) {
          if ((p1.w + p2.w - p0.w) > 1e-6F) {
            resolved = RectDiagonalMode::kDiagV1V2;
          } else if ((p0.w + p2.w - p1.w) > 1e-6F) {
            resolved = RectDiagonalMode::kDiagV0V2;
          } else if ((p0.w + p1.w - p2.w) > 1e-6F) {
            resolved = RectDiagonalMode::kDiagV0V1;
          }
        }
      }
    }
  }

  RectSynthesisResult out{};
  out.resolved_diagonal = resolved;
  switch (resolved) {
    case RectDiagonalMode::kDiagV0V2:
      out.v3_position = ExtrapolateClipPosition(p0, p2, p1);
      out.v3_attribute = ExtrapolateFloat4(a0, a2, a1);
      out.triangle_indices = {0U, 1U, 2U, 0U, 2U, 3U};
      break;
    case RectDiagonalMode::kDiagV0V1:
      out.v3_position = ExtrapolateClipPosition(p0, p1, p2);
      out.v3_attribute = ExtrapolateFloat4(a0, a1, a2);
      out.triangle_indices = {0U, 1U, 2U, 0U, 3U, 1U};
      break;
    case RectDiagonalMode::kDiagV1V2:
    case RectDiagonalMode::kAuto:
    default:
      out.v3_position = ExtrapolateClipPosition(p1, p2, p0);
      out.v3_attribute = ExtrapolateFloat4(a1, a2, a0);
      out.triangle_indices = {0U, 1U, 2U, 1U, 3U, 2U};
      break;
  }
  return out;
}

std::array<float, 2U> DecodeXenosPointSizeRegister(std::uint32_t pa_su_point_size) noexcept {
  // PA_SU_POINT_SIZE stores 12.4 unsigned fixed-point half-extents (radius):
  //   bits[15:0]  = half_height (1/16 px) -> full height_px = raw_h / 8.0
  //   bits[31:16] = half_width  (1/16 px) -> full width_px  = raw_w / 8.0
  const std::uint32_t raw_h = pa_su_point_size & 0xFFFFU;
  const std::uint32_t raw_w = (pa_su_point_size >> 16U) & 0xFFFFU;
  return {static_cast<float>(raw_w) * 0.125F, static_cast<float>(raw_h) * 0.125F};
}

std::array<float, 2U> DecodeXenosPointMinMaxRegister(std::uint32_t pa_su_point_minmax) noexcept {
  const std::uint32_t raw_min = pa_su_point_minmax & 0xFFFFU;
  const std::uint32_t raw_max = (pa_su_point_minmax >> 16U) & 0xFFFFU;
  return {static_cast<float>(raw_min) * 0.125F, static_cast<float>(raw_max) * 0.125F};
}

PointSpriteExpansionResult ExpandPointSprite(const Float4& center_clip, float raw_width_px,
                                             float raw_height_px, float min_size_px,
                                             float max_size_px, float viewport_width,
                                             float viewport_height, bool flip_y) noexcept {
  PointSpriteExpansionResult res{};
  res.clamped_width_px = ClampPointDim(raw_width_px, min_size_px, max_size_px);
  res.clamped_height_px = ClampPointDim(raw_height_px, min_size_px, max_size_px);
  if (res.clamped_width_px <= 0.0F || res.clamped_height_px <= 0.0F) {
    res.culled = true;
    return res;
  }

  Float4 center = center_clip;
  if (std::fabs(center.w) < 1e-6F) {
    center.w = 1.0F;
  }
  const float vp_w = std::max(viewport_width, 1.0F);
  const float vp_h = std::max(viewport_height, 1.0F);
  const float half_clip_x = (res.clamped_width_px / vp_w) * center.w;
  const float half_clip_y = (res.clamped_height_px / vp_h) * center.w;
  const float y_sign = flip_y ? -1.0F : 1.0F;

  res.clip_positions[0] = Float4{
      .x = center.x - half_clip_x,
      .y = center.y + half_clip_y * y_sign,
      .z = center.z,
      .w = center.w,
  };
  res.clip_positions[1] = Float4{
      .x = center.x + half_clip_x,
      .y = center.y + half_clip_y * y_sign,
      .z = center.z,
      .w = center.w,
  };
  res.clip_positions[2] = Float4{
      .x = center.x - half_clip_x,
      .y = center.y - half_clip_y * y_sign,
      .z = center.z,
      .w = center.w,
  };
  res.clip_positions[3] = Float4{
      .x = center.x + half_clip_x,
      .y = center.y - half_clip_y * y_sign,
      .z = center.z,
      .w = center.w,
  };
  return res;
}

// =============================================================================
// MeshPipelineManager::Impl (Pure Metal 4.1 MTL4MeshRenderPipelineDescriptor)
// =============================================================================

struct MeshPipelineManager::Impl {
  bool initialized = false;
  MeshPipelineManagerConfig config{};
  Metal4Context* context = nullptr;

  id<MTL4Compiler> compiler = nil;
  id<MTL4ArgumentTable> mesh_arg_table = nil;
  id<MTL4ArgumentTable> compute_arg_table = nil;
  id<MTLBuffer> dummy_constants_buffer = nil;

  id<MTLLibrary> rect_quad_library = nil;
  id<MTLLibrary> point_sprite_library = nil;
  id<MTLLibrary> tess_patch_library = nil;

  std::unordered_map<MeshPsoKey, id<MTLRenderPipelineState>, MeshPsoKeyHash> mesh_psos;
  id<MTLComputePipelineState> tess_memexport_pso = nil;

  mutable std::mutex mutex;
  MeshPipelineStats stats{};
  std::string last_error;

  void SetError(std::string msg) {
    std::scoped_lock lock(mutex);
    last_error = std::move(msg);
  }

  id<MTLLibrary> LoadOrCompilePrimitiveLibrary(std::string_view relative_metal_path,
                                               NSArray<NSString*>* required_functions,
                                               std::string_view embedded_msl, NSString* label) {
    id<MTLDevice> device = context->impl()->device;
    std::string builtin_err;
    id<MTLLibrary> lib = LoadBuiltinMetalLibrary(device, compiler, relative_metal_path,
                                                 required_functions, &builtin_err);
    if (lib != nil) {
      return lib;
    }

    if (!config.allow_embedded_msl_fallback || embedded_msl.empty()) {
      SetError("Failed to load shader '" + std::string(relative_metal_path) + "': " + builtin_err);
      return nil;
    }

    @autoreleasepool {
      MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
      lib_desc.source = [[NSString alloc] initWithBytes:embedded_msl.data()
                                                 length:embedded_msl.size()
                                               encoding:NSUTF8StringEncoding];
      lib_desc.options = MakeMsl41CompileOptions();
      lib_desc.name = label;

      NSError* compile_err = nil;
      lib = [compiler newLibraryWithDescriptor:lib_desc error:&compile_err];
      if (lib == nil) {
        const std::string err_str = (compile_err != nil && compile_err.localizedDescription != nil)
                                        ? std::string([compile_err.localizedDescription UTF8String])
                                        : "unknown MTL4Compiler error";
        SetError("Embedded MSL 4.1 fallback compile failed for '" +
                 std::string(relative_metal_path) + "': " + err_str);
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "MeshPipelineManager: embedded MSL fallback failed for '{}': {}",
                        relative_metal_path, err_str);
        return nil;
      }

      {
        std::scoped_lock lock(mutex);
        ++stats.embedded_fallback_compilations;
      }
      return lib;
    }
  }

  // Sprint #13 P2-GPU-17: Lazily load/compile built-in fallback primitive libraries on first use
  // so startup incurs zero wasted shader compilations when guest mesh shaders handle draws.
  id<MTLLibrary> EnsureLibraryForKind(MeshPipelineKind kind) {
    {
      std::scoped_lock lock(mutex);
      switch (kind) {
        case MeshPipelineKind::kRectQuad:
          if (rect_quad_library != nil) {
            return rect_quad_library;
          }
          break;
        case MeshPipelineKind::kPointSprite:
          if (point_sprite_library != nil) {
            return point_sprite_library;
          }
          break;
        case MeshPipelineKind::kTessTriQuad:
        case MeshPipelineKind::kTessLine:
          if (tess_patch_library != nil) {
            return tess_patch_library;
          }
          break;
      }
    }

    if (context == nullptr || context->impl() == nullptr || context->impl()->device == nil ||
        compiler == nil) {
      SetError("MeshPipelineManager: device or MTL4Compiler is nil");
      return nil;
    }

    id<MTLLibrary> compiled = nil;
    switch (kind) {
      case MeshPipelineKind::kRectQuad:
        compiled = LoadOrCompilePrimitiveLibrary(
            "primitives/prim_rect_quad_mesh.metal",
            @[ @"prim_rect_quad_object", @"prim_rect_quad_mesh", @"prim_rect_quad_fragment" ],
            embedded_shaders::k_prim_rect_quad_mesh_msl, @"Xello-PrimRectQuadMesh");
        break;
      case MeshPipelineKind::kPointSprite:
        compiled = LoadOrCompilePrimitiveLibrary(
            "primitives/prim_point_sprite_mesh.metal",
            @[
              @"prim_point_sprite_object", @"prim_point_sprite_mesh", @"prim_point_sprite_fragment"
            ],
            embedded_shaders::k_prim_point_sprite_mesh_msl, @"Xello-PrimPointSpriteMesh");
        break;
      case MeshPipelineKind::kTessTriQuad:
      case MeshPipelineKind::kTessLine:
        compiled = LoadOrCompilePrimitiveLibrary(
            "primitives/tess_patch_mesh.metal",
            @[
              @"tess_patch_object", @"tess_patch_tri_mesh", @"tess_patch_line_mesh",
              @"tess_patch_fragment", @"tess_memexport_kernel"
            ],
            embedded_shaders::k_tess_patch_mesh_msl, @"Xello-TessPatchMesh");
        break;
    }

    if (compiled == nil) {
      return nil;
    }

    std::scoped_lock lock(mutex);
    switch (kind) {
      case MeshPipelineKind::kRectQuad:
        if (rect_quad_library == nil) {
          rect_quad_library = compiled;
        }
        return rect_quad_library;
      case MeshPipelineKind::kPointSprite:
        if (point_sprite_library == nil) {
          point_sprite_library = compiled;
        }
        return point_sprite_library;
      case MeshPipelineKind::kTessTriQuad:
      case MeshPipelineKind::kTessLine:
        if (tess_patch_library == nil) {
          tess_patch_library = compiled;
        }
        return tess_patch_library;
    }
    return nil;
  }

  id<MTLComputePipelineState> EnsureTessMemexportPso() {
    {
      std::scoped_lock lock(mutex);
      if (tess_memexport_pso != nil) {
        return tess_memexport_pso;
      }
    }

    id<MTLLibrary> lib = EnsureLibraryForKind(MeshPipelineKind::kTessTriQuad);
    if (lib == nil || compiler == nil) {
      return nil;
    }

    @autoreleasepool {
      MTL4LibraryFunctionDescriptor* comp_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      comp_fn.library = lib;
      comp_fn.name = @"tess_memexport_kernel";

      MTL4ComputePipelineDescriptor* compute_desc = [[MTL4ComputePipelineDescriptor alloc] init];
      compute_desc.label = @"Xello-ComputePSO-TessMemexport";
      compute_desc.computeFunctionDescriptor = comp_fn;

      NSError* error = nil;
      id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:compute_desc
                                                                    compilerTaskOptions:nil
                                                                                  error:&error];
      if (pso == nil) {
        const std::string err_str = (error != nil && error.localizedDescription != nil)
                                        ? std::string([error.localizedDescription UTF8String])
                                        : "unknown compute PSO error";
        SetError("MeshPipelineManager: tess_memexport_kernel PSO build failed: " + err_str);
        return nil;
      }

      std::scoped_lock lock(mutex);
      if (tess_memexport_pso == nil) {
        tess_memexport_pso = pso;
        ++stats.compute_pso_compilations;
      }
      return tess_memexport_pso;
    }
  }

  id<MTLRenderPipelineState> GetOrCreateMeshPso(MeshPipelineKind kind,
                                                const MeshPipelineTargetDesc& target) {
    const MTLPixelFormat color_fmt = MapXenosColorRenderTargetFormat(target.color_format);
    const std::uint8_t sc =
        (target.sample_count == 4U || target.sample_count == 2U) ? target.sample_count : 1U;
    const bool has_guest_ps = (target.guest_ps_hash != 0U && target.guest_ps_library != nullptr &&
                               target.guest_ps_entry_name != nullptr);
    const MeshPsoKey key{
        .kind = kind,
        .color_pixel_format = static_cast<std::uint16_t>(color_fmt),
        .sample_count = sc,
        .write_mask = static_cast<std::uint8_t>(target.write_mask & 0xFU),
        .alpha_to_coverage = target.alpha_to_coverage,
        .guest_ps_hash = has_guest_ps ? target.guest_ps_hash : 0U,
    };

    {
      std::scoped_lock lock(mutex);
      if (const auto it = mesh_psos.find(key); it != mesh_psos.end()) {
        return it->second;
      }
    }

    @autoreleasepool {
      id<MTLLibrary> lib = nil;
      NSString* obj_name = nil;
      NSString* mesh_name = nil;
      NSString* frag_name = nil;
      NSString* label = nil;
      NSUInteger payload_len = 0;
      NSUInteger max_obj_threads = 32;
      NSUInteger max_mesh_threads = 32;
      NSUInteger max_mesh_grid_tgs = 2;

      switch (kind) {
        case MeshPipelineKind::kRectQuad:
          lib = EnsureLibraryForKind(MeshPipelineKind::kRectQuad);
          obj_name = @"prim_rect_quad_object";
          mesh_name = @"prim_rect_quad_mesh";
          frag_name = @"prim_rect_quad_fragment";
          label = @"Xello-MeshPSO-RectQuad";
          payload_len = sizeof(shaders::RectQuadObjectPayload);
          max_obj_threads = 32;
          max_mesh_threads = 32;
          max_mesh_grid_tgs = 2;
          break;
        case MeshPipelineKind::kPointSprite:
          lib = EnsureLibraryForKind(MeshPipelineKind::kPointSprite);
          obj_name = @"prim_point_sprite_object";
          mesh_name = @"prim_point_sprite_mesh";
          frag_name = @"prim_point_sprite_fragment";
          label = @"Xello-MeshPSO-PointSprite";
          payload_len = sizeof(shaders::PointSpriteObjectPayload);
          max_obj_threads = 32;
          max_mesh_threads = 32;
          max_mesh_grid_tgs = 2;
          break;
        case MeshPipelineKind::kTessTriQuad:
          lib = EnsureLibraryForKind(MeshPipelineKind::kTessTriQuad);
          obj_name = @"tess_patch_object";
          mesh_name = @"tess_patch_tri_mesh";
          frag_name = @"tess_patch_fragment";
          label = @"Xello-MeshPSO-TessTriQuad";
          payload_len = sizeof(shaders::TessPatchObjectPayload);
          max_obj_threads = 32;
          max_mesh_threads = 64;
          max_mesh_grid_tgs = 64;
          break;
        case MeshPipelineKind::kTessLine:
          lib = EnsureLibraryForKind(MeshPipelineKind::kTessLine);
          obj_name = @"tess_patch_object";
          mesh_name = @"tess_patch_line_mesh";
          frag_name = @"tess_patch_fragment";
          label = @"Xello-MeshPSO-TessLine";
          payload_len = sizeof(shaders::TessPatchObjectPayload);
          max_obj_threads = 32;
          max_mesh_threads = 64;
          max_mesh_grid_tgs = 1;
          break;
      }

      if (lib == nil || compiler == nil) {
        SetError("MeshPipelineManager: shader library or MTL4Compiler is nil");
        return nil;
      }

      MTL4LibraryFunctionDescriptor* obj_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      obj_fn.library = lib;
      obj_fn.name = obj_name;

      MTL4LibraryFunctionDescriptor* mesh_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      mesh_fn.library = lib;
      mesh_fn.name = mesh_name;

      MTL4LibraryFunctionDescriptor* frag_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      if (has_guest_ps) {
        frag_fn.library = (__bridge id<MTLLibrary>)target.guest_ps_library;
        frag_fn.name = [NSString stringWithUTF8String:target.guest_ps_entry_name];
      } else {
        frag_fn.library = lib;
        frag_fn.name = frag_name;
      }

      MTL4MeshRenderPipelineDescriptor* desc = [[MTL4MeshRenderPipelineDescriptor alloc] init];
      desc.label = label;
      desc.objectFunctionDescriptor = obj_fn;
      desc.meshFunctionDescriptor = mesh_fn;
      desc.fragmentFunctionDescriptor = frag_fn;
      desc.payloadMemoryLength = payload_len;
      desc.maxTotalThreadsPerObjectThreadgroup = max_obj_threads;
      desc.maxTotalThreadsPerMeshThreadgroup = max_mesh_threads;
      desc.maxTotalThreadgroupsPerMeshGrid = max_mesh_grid_tgs;
      desc.rasterSampleCount = static_cast<NSUInteger>(sc);
      desc.rasterizationEnabled = YES;
      desc.alphaToCoverageState = target.alpha_to_coverage ? MTL4AlphaToCoverageStateEnabled
                                                           : MTL4AlphaToCoverageStateDisabled;
      desc.colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateInherited;
      desc.colorAttachments[0].pixelFormat = color_fmt;
      desc.colorAttachments[0].blendingState = MTL4BlendStateDisabled;
      MTLColorWriteMask mtl_wm = MTLColorWriteMaskNone;
      if ((target.write_mask & 0x1U) != 0U) {
        mtl_wm |= MTLColorWriteMaskRed;
      }
      if ((target.write_mask & 0x2U) != 0U) {
        mtl_wm |= MTLColorWriteMaskGreen;
      }
      if ((target.write_mask & 0x4U) != 0U) {
        mtl_wm |= MTLColorWriteMaskBlue;
      }
      if ((target.write_mask & 0x8U) != 0U) {
        mtl_wm |= MTLColorWriteMaskAlpha;
      }
      desc.colorAttachments[0].writeMask = mtl_wm;

      NSError* err = nil;
      id<MTLRenderPipelineState> pso = [compiler newRenderPipelineStateWithDescriptor:desc
                                                                  compilerTaskOptions:nil
                                                                                error:&err];
      if (pso == nil) {
        const std::string err_str = (err != nil && err.localizedDescription != nil)
                                        ? std::string([err.localizedDescription UTF8String])
                                        : "unknown MTL4MeshRenderPipelineDescriptor error";
        SetError("MeshPipelineManager: failed to compile mesh PSO '" +
                 std::string([label UTF8String]) + "': " + err_str);
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "MeshPipelineManager: mesh PSO '{}' build failed: {}", [label UTF8String],
                        err_str);
        return nil;
      }

      std::scoped_lock lock(mutex);
      auto [it, inserted] = mesh_psos.emplace(key, pso);
      if (inserted) {
        ++stats.mesh_pso_compilations;
      }
      return it->second;
    }
  }

  [[nodiscard]] MTLGPUAddress ResolveGuestRamGpuAddress() const noexcept {
    if (context != nullptr && context->HasGuestRamBuffer()) {
      return static_cast<MTLGPUAddress>(context->GuestRamGpuAddress());
    }
    return (dummy_constants_buffer != nil) ? dummy_constants_buffer.gpuAddress : 0ULL;
  }

  [[nodiscard]] MTLGPUAddress ResolveDomainFloatConstantsGpuAddress(
      std::span<const Float4> constants) const noexcept {
    if (!constants.empty() && context != nullptr && context->IsFrameActive()) {
      const std::size_t count = std::min<std::size_t>(constants.size(), 256U);
      const ConstantRingSlice slice = context->AllocateConstants(k_dummy_constants_bytes, 256U);
      if (slice.valid()) {
        std::memset(slice.cpu_ptr, 0, k_dummy_constants_bytes);
        std::memcpy(slice.cpu_ptr, constants.data(), count * sizeof(Float4));
        return static_cast<MTLGPUAddress>(slice.gpu_address);
      }
    }
    return (dummy_constants_buffer != nil) ? dummy_constants_buffer.gpuAddress : 0ULL;
  }
};

// =============================================================================
// MeshPipelineManager Public API
// =============================================================================

MeshPipelineManager::MeshPipelineManager() : impl_(std::make_unique<Impl>()) {}

MeshPipelineManager::~MeshPipelineManager() { Shutdown(); }

bool MeshPipelineManager::Initialize(Metal4Context* context,
                                     const MeshPipelineManagerConfig& config) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kGpu, "metal4_mesh_pipeline_init");

  if (impl_->initialized) {
    Shutdown();
  }

  if (context == nullptr || !context->IsInitialized() || context->impl() == nullptr ||
      context->impl()->device == nil) {
    impl_->SetError("MeshPipelineManager: valid initialized Metal4Context required");
    return false;
  }

  @autoreleasepool {
    impl_->context = context;
    impl_->config = config;
    impl_->stats = MeshPipelineStats{};
    impl_->SetError({});

    id<MTLDevice> device = context->impl()->device;

    NSError* error = nil;
    MTL4CompilerDescriptor* comp_desc = [[MTL4CompilerDescriptor alloc] init];
    comp_desc.label = @"Xello-MeshPipeline-MTL4Compiler";
    impl_->compiler = [device newCompilerWithDescriptor:comp_desc error:&error];
    if (impl_->compiler == nil) {
      impl_->SetError("MeshPipelineManager: newCompilerWithDescriptor failed");
      Shutdown();
      return false;
    }

    MTL4ArgumentTableDescriptor* arg_desc = [[MTL4ArgumentTableDescriptor alloc] init];
    arg_desc.maxBufferBindCount = 8;
    arg_desc.maxTextureBindCount = 0;
    arg_desc.maxSamplerStateBindCount = 0;
    arg_desc.initializeBindings = YES;

    arg_desc.label = @"Xello-MeshPipeline-ArgTable";
    impl_->mesh_arg_table = [device newArgumentTableWithDescriptor:arg_desc error:&error];
    if (impl_->mesh_arg_table == nil) {
      impl_->SetError("MeshPipelineManager: newArgumentTableWithDescriptor (mesh) failed");
      Shutdown();
      return false;
    }

    arg_desc.label = @"Xello-MeshPipeline-ComputeArgTable";
    impl_->compute_arg_table = [device newArgumentTableWithDescriptor:arg_desc error:&error];
    if (impl_->compute_arg_table == nil) {
      impl_->SetError("MeshPipelineManager: newArgumentTableWithDescriptor (compute) failed");
      Shutdown();
      return false;
    }

    const MTLResourceOptions buf_opts =
        MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    impl_->dummy_constants_buffer = [device newBufferWithLength:k_dummy_constants_bytes
                                                        options:buf_opts];
    if (impl_->dummy_constants_buffer == nil) {
      impl_->SetError("MeshPipelineManager: failed to allocate dummy constants buffer");
      Shutdown();
      return false;
    }
    impl_->dummy_constants_buffer.label = @"Xello-MeshPipeline-DummyConstants";
    std::memset(impl_->dummy_constants_buffer.contents, 0, k_dummy_constants_bytes);
    (void)context->impl()->AddResidentAllocation(impl_->dummy_constants_buffer);

    impl_->initialized = true;

    // Sprint #13 P2-GPU-17: Fallback primitive libraries and PSOs compile lazily on first use.
    // Only prewarm when explicitly opted in via config.prewarm_default_psos.
    if (config.prewarm_default_psos) {
      const MeshPipelineTargetDesc default_target{};
      (void)impl_->GetOrCreateMeshPso(MeshPipelineKind::kRectQuad, default_target);
      (void)impl_->GetOrCreateMeshPso(MeshPipelineKind::kPointSprite, default_target);
      (void)impl_->GetOrCreateMeshPso(MeshPipelineKind::kTessTriQuad, default_target);
      (void)impl_->GetOrCreateMeshPso(MeshPipelineKind::kTessLine, default_target);
      (void)impl_->EnsureTessMemexportPso();
    }

    return true;
  }
}

void MeshPipelineManager::Shutdown() {
  if (!impl_) {
    return;
  }
  @autoreleasepool {
    if (impl_->dummy_constants_buffer != nil && impl_->context != nullptr &&
        impl_->context->impl() != nullptr) {
      impl_->context->impl()->RemoveResidentAllocation(impl_->dummy_constants_buffer);
    }
    std::scoped_lock lock(impl_->mutex);
    impl_->mesh_psos.clear();
    impl_->tess_memexport_pso = nil;
    impl_->rect_quad_library = nil;
    impl_->point_sprite_library = nil;
    impl_->tess_patch_library = nil;
    impl_->dummy_constants_buffer = nil;
    impl_->mesh_arg_table = nil;
    impl_->compute_arg_table = nil;
    impl_->compiler = nil;
    impl_->context = nullptr;
    impl_->initialized = false;
  }
}

bool MeshPipelineManager::IsInitialized() const noexcept { return impl_->initialized; }

bool MeshPipelineManager::EncodeRectQuadMeshDraw(void* mtl4_render_encoder,
                                                 const RectQuadMeshDrawRequest& request,
                                                 Metal4BarrierTracker* barrier_tracker) {
  if (!impl_->initialized || mtl4_render_encoder == nullptr || impl_->context == nullptr ||
      !impl_->context->IsFrameActive()) {
    impl_->SetError("EncodeRectQuadMeshDraw: manager not initialized or no active frame/encoder");
    return false;
  }

  const bool is_quad = (request.primitive_type == PrimitiveType::kQuadList);
  const bool is_rect = IsRectangleListVariant(request.primitive_type);
  if (!is_quad && !is_rect) {
    impl_->SetError("EncodeRectQuadMeshDraw: unsupported primitive type");
    return false;
  }

  const std::uint32_t verts_per_prim = is_quad ? 4U : 3U;
  const std::uint32_t prim_count = request.index_count / verts_per_prim;
  if (prim_count == 0U) {
    return true;
  }

  id<MTLRenderPipelineState> pso =
      impl_->GetOrCreateMeshPso(MeshPipelineKind::kRectQuad, request.target);
  if (pso == nil) {
    return false;
  }

  const ConstantRingSlice params_slice =
      impl_->context->AllocateConstants(sizeof(shaders::PrimRectQuadParams), 256U);
  if (!params_slice.valid()) {
    impl_->SetError("EncodeRectQuadMeshDraw: constant ring exhausted");
    return false;
  }

  std::uint32_t flags = 0U;
  if (request.indexed) {
    flags |= shaders::k_prim_flag_indexed;
  }
  if (request.index_format == IndexFormat::kInt32) {
    flags |= shaders::k_prim_flag_index_32;
  }
  if (request.reset_enabled) {
    flags |= shaders::k_prim_flag_reset_enabled;
  }
  if (request.has_color_attr) {
    flags |= shaders::k_prim_flag_has_color_attr;
  }
  if (request.has_uv_attr) {
    flags |= shaders::k_prim_flag_has_uv_attr;
  }
  if (request.has_extra_attr) {
    flags |= shaders::k_prim_flag_has_extra_attr;
  }
  if (request.target.output_uv_as_color) {
    flags |= shaders::k_prim_flag_output_uv_as_color;
  }
  if (request.apply_viewport_transform) {
    flags |= shaders::k_prim_flag_apply_viewport_xform;
  }
  if (request.provoking_vtx_last) {
    flags |= shaders::k_prim_flag_provoking_vtx_last;
  }

  shaders::PrimRectQuadParams params{};
  params.vertex_base_bytes = request.vertex_base_bytes & shaders::k_prim_guest_ram_byte_mask;
  params.vertex_stride_bytes = std::max<std::uint32_t>(request.vertex_stride_bytes, 16U);
  params.vertex_endian = static_cast<std::uint32_t>(request.vertex_endian);
  params.index_base_bytes = request.index_base_bytes & shaders::k_prim_guest_ram_byte_mask;
  params.index_endian = static_cast<std::uint32_t>(request.index_endian);
  params.index_count = request.index_count;
  params.primitive_count = prim_count;
  params.base_vertex = request.base_vertex;
  params.reset_index = request.reset_index;
  params.topology = is_quad ? shaders::k_prim_topo_quad_list : shaders::k_prim_topo_rect_list;
  params.diag_convention = static_cast<std::uint32_t>(request.diagonal_mode);
  params.flags = flags;
  params.pos_offset_bytes = request.pos_offset_bytes;
  params.color_offset_bytes = request.color_offset_bytes;
  params.uv_offset_bytes = request.uv_offset_bytes;
  params.extra_offset_bytes = request.extra_offset_bytes;
  params.viewport_width = std::max(request.viewport_width, 1.0F);
  params.viewport_height = std::max(request.viewport_height, 1.0F);
  params.default_color = request.default_color;
  std::memcpy(params_slice.cpu_ptr, &params, sizeof(params));

  auto render_enc = (__bridge id<MTL4RenderCommandEncoder>)mtl4_render_encoder;

  if (barrier_tracker != nullptr) {
    (void)EmitReadBarriersOnEncoder(render_enc, barrier_tracker, ResourceDomain::kGuestRam,
                                    GpuStage::kObject | GpuStage::kMesh);
  }

  [impl_->mesh_arg_table setAddress:static_cast<MTLGPUAddress>(params_slice.gpu_address) atIndex:0];
  [impl_->mesh_arg_table setAddress:impl_->ResolveGuestRamGpuAddress() atIndex:1];

  [render_enc setRenderPipelineState:pso];
  if (request.target.guest_ps_hash != 0U && request.target.guest_ps_library != nullptr &&
      request.target.guest_ps_entry_name != nullptr) {
    [render_enc setArgumentTable:impl_->mesh_arg_table
                        atStages:(MTLRenderStageObject | MTLRenderStageMesh)];
    [render_enc setArgumentTable:impl_->context->impl()->fragment_argument_table
                        atStages:MTLRenderStageFragment];
  } else {
    [render_enc
        setArgumentTable:impl_->mesh_arg_table
                atStages:(MTLRenderStageObject | MTLRenderStageMesh | MTLRenderStageFragment)];
  }

  const std::uint32_t object_tgs = CeilDiv(prim_count, shaders::k_prim_mesh_prims_per_object_tg);
  [render_enc drawMeshThreadgroups:MTLSizeMake(object_tgs, 1, 1)
       threadsPerObjectThreadgroup:MTLSizeMake(32, 1, 1)
         threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];

  std::scoped_lock lock(impl_->mutex);
  ++impl_->stats.rect_quad_draws;
  return true;
}

bool MeshPipelineManager::EncodePointSpriteMeshDraw(void* mtl4_render_encoder,
                                                    const PointSpriteMeshDrawRequest& request,
                                                    Metal4BarrierTracker* barrier_tracker) {
  if (!impl_->initialized || mtl4_render_encoder == nullptr || impl_->context == nullptr ||
      !impl_->context->IsFrameActive()) {
    impl_->SetError(
        "EncodePointSpriteMeshDraw: manager not initialized or no active frame/encoder");
    return false;
  }

  if (request.point_count == 0U) {
    return true;
  }

  id<MTLRenderPipelineState> pso =
      impl_->GetOrCreateMeshPso(MeshPipelineKind::kPointSprite, request.target);
  if (pso == nil) {
    return false;
  }

  const ConstantRingSlice params_slice =
      impl_->context->AllocateConstants(sizeof(shaders::PrimPointSpriteParams), 256U);
  if (!params_slice.valid()) {
    impl_->SetError("EncodePointSpriteMeshDraw: constant ring exhausted");
    return false;
  }

  std::uint32_t flags = 0U;
  if (request.indexed) {
    flags |= shaders::k_prim_flag_indexed;
  }
  if (request.index_format == IndexFormat::kInt32) {
    flags |= shaders::k_prim_flag_index_32;
  }
  if (request.reset_enabled) {
    flags |= shaders::k_prim_flag_reset_enabled;
  }
  if (request.has_color_attr) {
    flags |= shaders::k_prim_flag_has_color_attr;
  }
  if (request.use_per_vertex_psize) {
    flags |= shaders::k_prim_flag_per_vertex_psize;
  }
  if (request.flip_y) {
    flags |= shaders::k_prim_flag_flip_viewport_y;
  }
  if (request.target.output_uv_as_color) {
    flags |= shaders::k_prim_flag_output_uv_as_color;
  }

  shaders::PrimPointSpriteParams params{};
  params.vertex_base_bytes = request.vertex_base_bytes & shaders::k_prim_guest_ram_byte_mask;
  params.vertex_stride_bytes = std::max<std::uint32_t>(request.vertex_stride_bytes, 16U);
  params.vertex_endian = static_cast<std::uint32_t>(request.vertex_endian);
  params.index_base_bytes = request.index_base_bytes & shaders::k_prim_guest_ram_byte_mask;
  params.index_endian = static_cast<std::uint32_t>(request.index_endian);
  params.point_count = request.point_count;
  params.base_vertex = request.base_vertex;
  params.reset_index = request.reset_index;
  params.pos_offset_bytes = request.pos_offset_bytes;
  params.color_offset_bytes = request.color_offset_bytes;
  params.psize_offset_bytes = request.psize_offset_bytes;
  params.flags = flags;
  params.point_width_px = request.point_width_px;
  params.point_height_px = request.point_height_px;
  params.min_size_px = request.min_size_px;
  params.max_size_px = request.max_size_px;
  params.viewport_width = std::max(request.viewport_width, 1.0F);
  params.viewport_height = std::max(request.viewport_height, 1.0F);
  params.default_color = request.default_color;
  std::memcpy(params_slice.cpu_ptr, &params, sizeof(params));

  auto render_enc = (__bridge id<MTL4RenderCommandEncoder>)mtl4_render_encoder;

  if (barrier_tracker != nullptr) {
    (void)EmitReadBarriersOnEncoder(render_enc, barrier_tracker, ResourceDomain::kGuestRam,
                                    GpuStage::kObject | GpuStage::kMesh);
  }

  [impl_->mesh_arg_table setAddress:static_cast<MTLGPUAddress>(params_slice.gpu_address) atIndex:0];
  [impl_->mesh_arg_table setAddress:impl_->ResolveGuestRamGpuAddress() atIndex:1];

  [render_enc setRenderPipelineState:pso];
  if (request.target.guest_ps_hash != 0U && request.target.guest_ps_library != nullptr &&
      request.target.guest_ps_entry_name != nullptr) {
    [render_enc setArgumentTable:impl_->mesh_arg_table
                        atStages:(MTLRenderStageObject | MTLRenderStageMesh)];
    [render_enc setArgumentTable:impl_->context->impl()->fragment_argument_table
                        atStages:MTLRenderStageFragment];
  } else {
    [render_enc
        setArgumentTable:impl_->mesh_arg_table
                atStages:(MTLRenderStageObject | MTLRenderStageMesh | MTLRenderStageFragment)];
  }

  const std::uint32_t object_tgs =
      CeilDiv(request.point_count, shaders::k_prim_mesh_prims_per_object_tg);
  [render_enc drawMeshThreadgroups:MTLSizeMake(object_tgs, 1, 1)
       threadsPerObjectThreadgroup:MTLSizeMake(32, 1, 1)
         threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];

  std::scoped_lock lock(impl_->mutex);
  ++impl_->stats.point_sprite_draws;
  return true;
}

bool MeshPipelineManager::EncodeTessPatchMeshDraw(void* mtl4_render_encoder,
                                                  const TessPatchMeshDrawRequest& request,
                                                  Metal4BarrierTracker* barrier_tracker) {
  if (!impl_->initialized || mtl4_render_encoder == nullptr || impl_->context == nullptr ||
      !impl_->context->IsFrameActive()) {
    impl_->SetError("EncodeTessPatchMeshDraw: manager not initialized or no active frame/encoder");
    return false;
  }

  if (!IsPatchPrimitiveType(request.patch_type)) {
    impl_->SetError("EncodeTessPatchMeshDraw: primitive type is not a tessellation patch");
    return false;
  }

  if (request.patch_count == 0U) {
    return true;
  }

  const MeshPipelineKind pso_kind = (request.patch_type == PrimitiveType::kLinePatch)
                                        ? MeshPipelineKind::kTessLine
                                        : MeshPipelineKind::kTessTriQuad;
  id<MTLRenderPipelineState> pso = impl_->GetOrCreateMeshPso(pso_kind, request.target);
  if (pso == nil) {
    return false;
  }

  const ConstantRingSlice params_slice =
      impl_->context->AllocateConstants(sizeof(shaders::TessPatchParams), 256U);
  if (!params_slice.valid()) {
    impl_->SetError("EncodeTessPatchMeshDraw: constant ring exhausted");
    return false;
  }

  std::uint32_t flags = 0U;
  if (request.indexed) {
    flags |= shaders::k_tess_flag_indexed;
  }
  if (request.index_format == IndexFormat::kInt32) {
    flags |= shaders::k_tess_flag_index_32;
  }
  if (request.adaptive_factors_from_guest) {
    flags |= shaders::k_tess_flag_adaptive_guest_factors;
  }
  if (request.has_normal_attr) {
    flags |= shaders::k_tess_flag_has_normal_attr;
  }
  if (request.has_uv_attr) {
    flags |= shaders::k_tess_flag_has_uv_attr;
  }
  if (request.has_color_attr) {
    flags |= shaders::k_tess_flag_has_color_attr;
  }
  if (request.visualize_domain_uv || request.target.output_uv_as_color) {
    flags |= shaders::k_tess_flag_visualize_domain_uv;
  }

  shaders::TessPatchParams params{};
  params.vertex_base_bytes = request.vertex_base_bytes & shaders::k_prim_guest_ram_byte_mask;
  params.vertex_stride_bytes = std::max<std::uint32_t>(request.vertex_stride_bytes, 16U);
  params.vertex_endian = static_cast<std::uint32_t>(request.vertex_endian);
  params.index_base_bytes = request.index_base_bytes & shaders::k_prim_guest_ram_byte_mask;
  params.index_endian = static_cast<std::uint32_t>(request.index_endian);
  params.patch_count = request.patch_count;
  params.control_points_per_patch = request.control_points_per_patch;
  params.base_vertex = request.base_vertex;
  params.patch_topology = PatchTopologyCode(request.patch_type);
  params.tess_mode = static_cast<std::uint32_t>(request.tess_mode);
  params.eval_mode = static_cast<std::uint32_t>(request.eval_mode);
  params.flags = flags;
  params.pos_offset_bytes = request.pos_offset_bytes;
  params.normal_offset_bytes = request.normal_offset_bytes;
  params.uv_offset_bytes = request.uv_offset_bytes;
  params.color_offset_bytes = request.color_offset_bytes;
  params.min_tess_level = request.min_tess_level;
  params.max_tess_level = request.max_tess_level;
  params.uniform_tess_level = request.uniform_tess_level;
  params.phong_alpha = request.phong_alpha;
  params.edge_factors = request.edge_factors;
  params.inside_factor_u = request.inside_factors[0];
  params.inside_factor_v = request.inside_factors[1];
  params.adaptive_factors_base_bytes =
      request.adaptive_factors_base_bytes & shaders::k_prim_guest_ram_byte_mask;
  params.adaptive_factors_endian = static_cast<std::uint32_t>(request.adaptive_factors_endian);
  params.default_color = request.default_color;
  std::memcpy(params_slice.cpu_ptr, &params, sizeof(params));

  const MTLGPUAddress float_consts_addr =
      impl_->ResolveDomainFloatConstantsGpuAddress(request.domain_float_constants);

  auto render_enc = (__bridge id<MTL4RenderCommandEncoder>)mtl4_render_encoder;

  if (barrier_tracker != nullptr) {
    (void)EmitReadBarriersOnEncoder(render_enc, barrier_tracker, ResourceDomain::kGuestRam,
                                    GpuStage::kObject | GpuStage::kMesh);
  }

  [impl_->mesh_arg_table setAddress:static_cast<MTLGPUAddress>(params_slice.gpu_address) atIndex:0];
  [impl_->mesh_arg_table setAddress:impl_->ResolveGuestRamGpuAddress() atIndex:1];
  [impl_->mesh_arg_table setAddress:float_consts_addr atIndex:2];

  [render_enc setRenderPipelineState:pso];
  if (request.target.guest_ps_hash != 0U && request.target.guest_ps_library != nullptr &&
      request.target.guest_ps_entry_name != nullptr) {
    [render_enc setArgumentTable:impl_->mesh_arg_table
                        atStages:(MTLRenderStageObject | MTLRenderStageMesh)];
    [render_enc setArgumentTable:impl_->context->impl()->fragment_argument_table
                        atStages:MTLRenderStageFragment];
  } else {
    [render_enc
        setArgumentTable:impl_->mesh_arg_table
                atStages:(MTLRenderStageObject | MTLRenderStageMesh | MTLRenderStageFragment)];
  }

  [render_enc drawMeshThreadgroups:MTLSizeMake(request.patch_count, 1, 1)
       threadsPerObjectThreadgroup:MTLSizeMake(32, 1, 1)
         threadsPerMeshThreadgroup:MTLSizeMake(64, 1, 1)];

  std::scoped_lock lock(impl_->mutex);
  ++impl_->stats.tess_patch_draws;
  return true;
}

bool MeshPipelineManager::EncodeTessMemexportCompute(const TessMemexportComputeRequest& request,
                                                     Metal4BarrierTracker* barrier_tracker,
                                                     void* mtl4_compute_encoder) {
  if (!impl_->initialized || impl_->context == nullptr || !impl_->context->IsFrameActive()) {
    impl_->SetError("EncodeTessMemexportCompute: manager not initialized or no active frame");
    return false;
  }
  id<MTLComputePipelineState> comp_pso = impl_->EnsureTessMemexportPso();
  if (comp_pso == nil) {
    return false;
  }

  if (!impl_->context->HasGuestRamBuffer()) {
    impl_->SetError("EncodeTessMemexportCompute: zero-copy guestRAMBuffer is required");
    return false;
  }

  if (!IsPatchPrimitiveType(request.patch.patch_type)) {
    impl_->SetError("EncodeTessMemexportCompute: primitive type is not a tessellation patch");
    return false;
  }

  if (request.patch.patch_count == 0U) {
    return true;
  }

  const bool adaptive_guest = (request.patch.tess_mode == TessellationMode::kAdaptive) &&
                              request.patch.adaptive_factors_from_guest;
  const float raw_u = adaptive_guest
                          ? request.patch.max_tess_level
                          : ((request.patch.tess_mode == TessellationMode::kAdaptive)
                                 ? ((request.patch.patch_type == PrimitiveType::kLinePatch)
                                        ? request.patch.edge_factors[0]
                                        : request.patch.inside_factors[0])
                                 : request.patch.uniform_tess_level);
  const float raw_v = adaptive_guest ? request.patch.max_tess_level
                                     : ((request.patch.tess_mode == TessellationMode::kAdaptive)
                                            ? request.patch.inside_factors[1]
                                            : request.patch.uniform_tess_level);
  const std::uint32_t nu =
      ComputeTessFactor(raw_u, request.patch.tess_mode, request.patch.min_tess_level,
                        request.patch.max_tess_level)
          .segments;
  const std::uint32_t nv =
      ComputeTessFactor(raw_v, request.patch.tess_mode, request.patch.min_tess_level,
                        request.patch.max_tess_level)
          .segments;

  std::uint32_t verts_per_patch = nu + 1U;
  if (request.patch.patch_type == PrimitiveType::kTrianglePatch) {
    verts_per_patch = ((nu + 1U) * (nu + 2U)) / 2U;
  } else if (request.patch.patch_type == PrimitiveType::kQuadPatch) {
    verts_per_patch = (nu + 1U) * (nv + 1U);
  }
  if (verts_per_patch == 0U) {
    return true;
  }

  const ConstantRingSlice params_slice =
      impl_->context->AllocateConstants(sizeof(shaders::TessPatchParams), 256U);
  if (!params_slice.valid()) {
    impl_->SetError("EncodeTessMemexportCompute: constant ring exhausted");
    return false;
  }

  std::uint32_t flags = shaders::k_tess_flag_memexport;
  if (request.patch.indexed) {
    flags |= shaders::k_tess_flag_indexed;
  }
  if (request.patch.index_format == IndexFormat::kInt32) {
    flags |= shaders::k_tess_flag_index_32;
  }
  if (request.patch.adaptive_factors_from_guest) {
    flags |= shaders::k_tess_flag_adaptive_guest_factors;
  }
  if (request.patch.has_normal_attr) {
    flags |= shaders::k_tess_flag_has_normal_attr;
  }
  if (request.patch.has_uv_attr) {
    flags |= shaders::k_tess_flag_has_uv_attr;
  }
  if (request.patch.has_color_attr) {
    flags |= shaders::k_tess_flag_has_color_attr;
  }

  shaders::TessPatchParams params{};
  params.vertex_base_bytes = request.patch.vertex_base_bytes & shaders::k_prim_guest_ram_byte_mask;
  params.vertex_stride_bytes = std::max<std::uint32_t>(request.patch.vertex_stride_bytes, 16U);
  params.vertex_endian = static_cast<std::uint32_t>(request.patch.vertex_endian);
  params.index_base_bytes = request.patch.index_base_bytes & shaders::k_prim_guest_ram_byte_mask;
  params.index_endian = static_cast<std::uint32_t>(request.patch.index_endian);
  params.patch_count = request.patch.patch_count;
  params.control_points_per_patch = request.patch.control_points_per_patch;
  params.base_vertex = request.patch.base_vertex;
  params.patch_topology = PatchTopologyCode(request.patch.patch_type);
  params.tess_mode = static_cast<std::uint32_t>(request.patch.tess_mode);
  params.eval_mode = static_cast<std::uint32_t>(request.patch.eval_mode);
  params.flags = flags;
  params.pos_offset_bytes = request.patch.pos_offset_bytes;
  params.normal_offset_bytes = request.patch.normal_offset_bytes;
  params.uv_offset_bytes = request.patch.uv_offset_bytes;
  params.color_offset_bytes = request.patch.color_offset_bytes;
  params.min_tess_level = request.patch.min_tess_level;
  params.max_tess_level = request.patch.max_tess_level;
  params.uniform_tess_level = request.patch.uniform_tess_level;
  params.phong_alpha = request.patch.phong_alpha;
  params.edge_factors = request.patch.edge_factors;
  params.inside_factor_u = request.patch.inside_factors[0];
  params.inside_factor_v = request.patch.inside_factors[1];
  params.adaptive_factors_base_bytes =
      request.patch.adaptive_factors_base_bytes & shaders::k_prim_guest_ram_byte_mask;
  params.adaptive_factors_endian =
      static_cast<std::uint32_t>(request.patch.adaptive_factors_endian);
  params.memexport_base_bytes = request.memexport_base_bytes & shaders::k_prim_guest_ram_byte_mask;
  params.memexport_stride_bytes = std::max<std::uint32_t>(request.memexport_stride_bytes, 16U);
  params.memexport_endian = static_cast<std::uint32_t>(request.memexport_endian);
  params.memexport_max_vertices = request.memexport_max_vertices;
  params.default_color = request.patch.default_color;
  std::memcpy(params_slice.cpu_ptr, &params, sizeof(params));

  const MTLGPUAddress float_consts_addr =
      impl_->ResolveDomainFloatConstantsGpuAddress(request.patch.domain_float_constants);

  id<MTL4ComputeCommandEncoder> comp_enc = nil;
  bool owns_encoder = false;
  if (mtl4_compute_encoder != nullptr) {
    comp_enc = (__bridge id<MTL4ComputeCommandEncoder>)mtl4_compute_encoder;
  } else {
    id<MTL4CommandBuffer> cmd_buf = impl_->context->impl()->ActiveCommandBuffer();
    if (cmd_buf == nil) {
      impl_->SetError("EncodeTessMemexportCompute: active MTL4CommandBuffer is nil");
      return false;
    }
    comp_enc = [cmd_buf computeCommandEncoder];
    if (comp_enc == nil) {
      impl_->SetError("EncodeTessMemexportCompute: failed to create MTL4ComputeCommandEncoder");
      return false;
    }
    owns_encoder = true;
    if (barrier_tracker != nullptr) {
      barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
    }
  }

  if (barrier_tracker != nullptr) {
    (void)EmitReadBarriersOnEncoder(comp_enc, barrier_tracker, ResourceDomain::kGuestRam,
                                    GpuStage::kDispatch);
  }

  [impl_->compute_arg_table setAddress:static_cast<MTLGPUAddress>(params_slice.gpu_address)
                               atIndex:0];
  [impl_->compute_arg_table setAddress:impl_->ResolveGuestRamGpuAddress() atIndex:1];
  [impl_->compute_arg_table setAddress:float_consts_addr atIndex:2];

  [comp_enc setComputePipelineState:comp_pso];
  [comp_enc setArgumentTable:impl_->compute_arg_table];

  const NSUInteger tg_x = std::min<NSUInteger>(verts_per_patch, 64U);
  [comp_enc dispatchThreads:MTLSizeMake(verts_per_patch, request.patch.patch_count, 1)
      threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];

  // Explicit Metal 4.1 producer coherence barrier for zero-copy UMA memexport writes.
  if (barrier_tracker != nullptr) {
    barrier_tracker->RecordWrite(ResourceDomain::kGuestRam, GpuStage::kDispatch,
                                 /*resource_aliased=*/true);
    const BarrierRecord prod_barrier = barrier_tracker->PlanProducerBarrier(
        ResourceDomain::kGuestRam, GpuStage::kDispatch,
        GpuStage::kVertex | GpuStage::kObject | GpuStage::kMesh | GpuStage::kDispatch,
        BarrierVisibility::kDeviceAndAlias);
    EmitBarrierOnEncoder(comp_enc, prod_barrier);
  } else {
    [comp_enc barrierAfterStages:MTLStageDispatch
               beforeQueueStages:(MTLStageVertex | MTLStageObject | MTLStageMesh | MTLStageDispatch)
               visibilityOptions:(MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias)];
  }

  if (owns_encoder) {
    [comp_enc endEncoding];
    if (barrier_tracker != nullptr) {
      barrier_tracker->EndEncoder();
    }
  }

  std::scoped_lock lock(impl_->mutex);
  ++impl_->stats.tess_memexport_dispatches;
  return true;
}

namespace {

template <typename EncodeFn>
bool RenderMeshOffscreenRgba8(Metal4Context* context, std::uint32_t width, std::uint32_t height,
                              std::vector<std::uint8_t>& out_rgba8, std::string* error_out,
                              EncodeFn&& encode_fn) {
  if (context == nullptr || !context->IsInitialized() || context->impl() == nullptr ||
      context->impl()->device == nil || width == 0U || height == 0U) {
    if (error_out != nullptr) {
      *error_out = "RenderMeshOffscreenRgba8: invalid Metal4Context or dimensions";
    }
    return false;
  }

  out_rgba8.assign(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4U, 0U);

  @autoreleasepool {
    id<MTLDevice> device = context->impl()->device;
    MTLTextureDescriptor* tex_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    tex_desc.storageMode = MTLStorageModePrivate;
    tex_desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    tex_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> color_tex = [device newTextureWithDescriptor:tex_desc];
    if (color_tex == nil) {
      if (error_out != nullptr) {
        *error_out = "RenderMeshOffscreenRgba8: failed to allocate offscreen RGBA8 texture";
      }
      return false;
    }

    const NSUInteger tight_bytes_per_row = static_cast<NSUInteger>(width) * 4U;
    const NSUInteger bytes_per_row = ((tight_bytes_per_row + 255U) / 256U) * 256U;
    const NSUInteger readback_len = bytes_per_row * static_cast<NSUInteger>(height);
    id<MTLBuffer> readback_buf =
        [device newBufferWithLength:readback_len
                            options:(MTLResourceStorageModeShared |
                                     MTLResourceHazardTrackingModeUntracked)];
    if (readback_buf == nil) {
      if (error_out != nullptr) {
        *error_out = "RenderMeshOffscreenRgba8: failed to allocate readback buffer";
      }
      return false;
    }
    std::memset(readback_buf.contents, 0, readback_len);

    (void)context->impl()->AddResidentAllocation(color_tex);
    (void)context->impl()->AddResidentAllocation(readback_buf);

    const auto cleanup = [&]() {
      context->impl()->RemoveResidentAllocation(readback_buf);
      context->impl()->RemoveResidentAllocation(color_tex);
    };

    if (!context->BeginFrame()) {
      cleanup();
      if (error_out != nullptr) {
        *error_out = "RenderMeshOffscreenRgba8: BeginFrame failed";
      }
      return false;
    }

    Metal4BarrierTracker tracker;
    tracker.BeginCommandBuffer();

    id<MTL4CommandBuffer> cmd_buf = context->impl()->ActiveCommandBuffer();
    if (cmd_buf == nil) {
      (void)context->EndAndCommitFrame();
      cleanup();
      return false;
    }

    MTL4RenderPassDescriptor* rp = [[MTL4RenderPassDescriptor alloc] init];
    rp.renderTargetWidth = width;
    rp.renderTargetHeight = height;
    rp.supportColorAttachmentMapping = YES;
    rp.colorAttachments[0].texture = color_tex;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);

    id<MTL4RenderCommandEncoder> render_enc =
        [cmd_buf renderCommandEncoderWithDescriptor:rp options:MTL4RenderEncoderOptionNone];
    if (render_enc == nil) {
      (void)context->EndAndCommitFrame();
      cleanup();
      return false;
    }

    MTLLogicalToPhysicalColorAttachmentMap* attach_map =
        [[MTLLogicalToPhysicalColorAttachmentMap alloc] init];
    [attach_map setPhysicalIndex:0 forLogicalIndex:0];
    [render_enc setColorAttachmentMap:attach_map];

    tracker.BeginEncoder(EncoderDomain::kRender);
    [render_enc setViewport:MTLViewport{
                                .originX = 0.0,
                                .originY = 0.0,
                                .width = static_cast<double>(width),
                                .height = static_cast<double>(height),
                                .znear = 0.0,
                                .zfar = 1.0,
                            }];
    [render_enc setScissorRect:MTLScissorRect{.x = 0U, .y = 0U, .width = width, .height = height}];
    [render_enc setCullMode:MTLCullModeNone];

    const bool encoded = encode_fn((__bridge void*)render_enc, &tracker);

    tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
    [render_enc endEncoding];
    tracker.EndEncoder();

    if (encoded) {
      id<MTL4ComputeCommandEncoder> blit_enc = [cmd_buf computeCommandEncoder];
      if (blit_enc != nil) {
        tracker.BeginEncoder(EncoderDomain::kCompute);
        (void)EmitReadBarriersOnEncoder(blit_enc, &tracker, ResourceDomain::kRenderTarget,
                                        GpuStage::kBlit);
        [blit_enc copyFromTexture:color_tex
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(width, height, 1)
                            toBuffer:readback_buf
                   destinationOffset:0
              destinationBytesPerRow:bytes_per_row
            destinationBytesPerImage:readback_len];
        [blit_enc endEncoding];
        tracker.EndEncoder();
      }
    }

    tracker.EndCommandBuffer();
    const std::uint64_t fence = context->EndAndCommitFrame();
    const bool waited = (fence > 0U) && context->WaitForFence(fence, 5000U);

    if (encoded && waited) {
      const auto* src_bytes = static_cast<const std::uint8_t*>(readback_buf.contents);
      for (std::uint32_t row = 0U; row < height; ++row) {
        std::memcpy(out_rgba8.data() + (static_cast<std::size_t>(row) * tight_bytes_per_row),
                    src_bytes + (static_cast<std::size_t>(row) * bytes_per_row),
                    tight_bytes_per_row);
      }
    }

    cleanup();
    return encoded && waited;
  }
}

}  // namespace

bool MeshPipelineManager::RenderRectQuadToRgba8(const RectQuadMeshDrawRequest& request,
                                                std::uint32_t width, std::uint32_t height,
                                                std::vector<std::uint8_t>& out_rgba8) {
  if (!impl_->initialized) {
    impl_->SetError("RenderRectQuadToRgba8: manager not initialized");
    return false;
  }
  RectQuadMeshDrawRequest local_req = request;
  local_req.target.color_format = ColorRenderTargetFormat::k_8_8_8_8;
  local_req.target.sample_count = 1U;
  std::string err;
  const bool ok = RenderMeshOffscreenRgba8(impl_->context, width, height, out_rgba8, &err,
                                           [&](void* enc, Metal4BarrierTracker* tracker) {
                                             return EncodeRectQuadMeshDraw(enc, local_req, tracker);
                                           });
  if (!ok && !err.empty()) {
    impl_->SetError(std::move(err));
  }
  return ok;
}

bool MeshPipelineManager::RenderPointSpriteToRgba8(const PointSpriteMeshDrawRequest& request,
                                                   std::uint32_t width, std::uint32_t height,
                                                   std::vector<std::uint8_t>& out_rgba8) {
  if (!impl_->initialized) {
    impl_->SetError("RenderPointSpriteToRgba8: manager not initialized");
    return false;
  }
  PointSpriteMeshDrawRequest local_req = request;
  local_req.target.color_format = ColorRenderTargetFormat::k_8_8_8_8;
  local_req.target.sample_count = 1U;
  std::string err;
  const bool ok =
      RenderMeshOffscreenRgba8(impl_->context, width, height, out_rgba8, &err,
                               [&](void* enc, Metal4BarrierTracker* tracker) {
                                 return EncodePointSpriteMeshDraw(enc, local_req, tracker);
                               });
  if (!ok && !err.empty()) {
    impl_->SetError(std::move(err));
  }
  return ok;
}

bool MeshPipelineManager::RenderTessPatchToRgba8(const TessPatchMeshDrawRequest& request,
                                                 std::uint32_t width, std::uint32_t height,
                                                 std::vector<std::uint8_t>& out_rgba8) {
  if (!impl_->initialized) {
    impl_->SetError("RenderTessPatchToRgba8: manager not initialized");
    return false;
  }
  TessPatchMeshDrawRequest local_req = request;
  local_req.target.color_format = ColorRenderTargetFormat::k_8_8_8_8;
  local_req.target.sample_count = 1U;
  std::string err;
  const bool ok =
      RenderMeshOffscreenRgba8(impl_->context, width, height, out_rgba8, &err,
                               [&](void* enc, Metal4BarrierTracker* tracker) {
                                 return EncodeTessPatchMeshDraw(enc, local_req, tracker);
                               });
  if (!ok && !err.empty()) {
    impl_->SetError(std::move(err));
  }
  return ok;
}

MeshPipelineStats MeshPipelineManager::Stats() const noexcept {
  std::scoped_lock lock(impl_->mutex);
  return impl_->stats;
}

void MeshPipelineManager::ResetStats() noexcept {
  std::scoped_lock lock(impl_->mutex);
  impl_->stats = MeshPipelineStats{};
}

std::string MeshPipelineManager::LastError() const {
  std::scoped_lock lock(impl_->mutex);
  return impl_->last_error;
}

}  // namespace xello::gpu::metal4
