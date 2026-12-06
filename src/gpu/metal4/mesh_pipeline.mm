// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/metal4/mesh_pipeline.h"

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

// Embedded MSL 4.1 fallback sources for standalone xello-tests execution when neither
// XelloShaders.metallib nor on-disk shaders/primitives/*.metal is discoverable from CWD.
// Mirrors shaders/primitives/{prim_rect_quad_mesh,prim_point_sprite_mesh,tess_patch_mesh}.metal.
// clang-format off
constexpr std::string_view k_embedded_rect_quad_msl = R"XELLO_MSL(
// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe) Object + Mesh Shader Pipeline
// for Xenos kRectangleList (3-vertex parallelogram synthesis across all 3 Xenos
// diagonal conventions) and kQuadList (4-vertex quad -> 2 triangles).
//
// Self-contained (only #include <metal_stdlib>) so it compiles identically offline
// into XelloShaders.metallib and online via MTL4Compiler.
// Host-side parameter/payload structs are mirrored in shaders/primitives/prim_mesh_types.h.

#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Shared Constants & Parameter / Payload Layouts
// =============================================================================

constant uint kGuestRamByteMask = 0x1FFFFFFFu;
constant uint kGuestRamDwordMask = 0x07FFFFFFu;

// Topology codes (0u = kRectangleList, 1u = kQuadList).
constant uint kPrimTopoQuadList = 1u;

// Diagonal conventions (0u = Auto hardware detection).
constant uint kRectDiagV1V2 = 1u;
constant uint kRectDiagV0V2 = 2u;
constant uint kRectDiagV0V1 = 3u;

constant uint kPrimFlagIndexed = 1u << 0u;
constant uint kPrimFlagIndex32 = 1u << 1u;
constant uint kPrimFlagResetEnabled = 1u << 2u;
constant uint kPrimFlagHasColorAttr = 1u << 3u;
constant uint kPrimFlagHasUvAttr = 1u << 4u;
constant uint kPrimFlagHasExtraAttr = 1u << 5u;
constant uint kPrimFlagOutputUvAsColor = 1u << 8u;
constant uint kPrimFlagApplyViewportXform = 1u << 9u;
constant uint kPrimFlagProvokingVtxLast = 1u << 10u;

struct alignas(16) PrimRectQuadParams {
  uint vertex_base_bytes;
  uint vertex_stride_bytes;
  uint vertex_endian;
  uint index_base_bytes;

  uint index_endian;
  uint index_count;
  uint primitive_count;
  int base_vertex;

  uint reset_index;
  uint topology;
  uint diag_convention;
  uint flags;

  uint pos_offset_bytes;
  uint color_offset_bytes;
  uint uv_offset_bytes;
  uint extra_offset_bytes;

  float viewport_width;
  float viewport_height;
  uint reserved_0;
  uint reserved_1;

  float4 default_color;
};

struct alignas(16) RectQuadObjectPayload {
  uint valid_prim_count;
  uint first_prim_id;
  uint reserved_0;
  uint reserved_1;

  uint4 prim_indices[32];
};

// Matches xello::gpu::ucode StageInOut semantic names (interp0..interp3) so translated
// Xenos pixel shaders can bind directly as fragment stages on this mesh pipeline.
struct PrimMeshVertexOut {
  float4 position [[position]];
  float4 interp0 [[user(interp0)]];
  float4 interp1 [[user(interp1)]];
  float4 interp2 [[user(interp2)]];
  float4 interp3 [[user(interp3)]];
};

using RectQuadMeshType = metal::mesh<PrimMeshVertexOut, void, 64, 32, metal::topology::triangle>;

// =============================================================================
// Endian Swap & Zero-Copy Guest RAM Pull Helpers
// =============================================================================

inline uint xenos_swap_u32(uint v, uint endian) {
  switch (endian & 3u) {
    case 1u:  // k8in16
      return ((v & 0x00FF00FFu) << 8u) | ((v >> 8u) & 0x00FF00FFu);
    case 2u:  // k8in32
      return ((v & 0x000000FFu) << 24u) | ((v & 0x0000FF00u) << 8u) | ((v >> 8u) & 0x0000FF00u) |
             ((v >> 24u) & 0x000000FFu);
    case 3u:  // k16in32
      return (v << 16u) | (v >> 16u);
    default:  // kNone
      return v;
  }
}

inline ushort xenos_swap_u16(ushort v, uint endian) {
  const uint e = endian & 3u;
  if (e == 1u || e == 2u) {
    return ushort((uint(v) >> 8u) | ((uint(v) & 0xFFu) << 8u));
  }
  return v;
}

inline uint read_guest_u32(device const uint* guest_ram, uint byte_off, uint endian) {
  const uint dword_idx = ((byte_off & kGuestRamByteMask) >> 2u) & kGuestRamDwordMask;
  return xenos_swap_u32(guest_ram[dword_idx], endian);
}

inline uint read_guest_u16(device const uint* guest_ram, uint byte_off, uint endian) {
  const uint e = endian & 3u;
  const uint raw_masked = byte_off & kGuestRamByteMask;
  const uint masked = (e == 2u || e == 3u) ? (raw_masked ^ 2u) : raw_masked;
  const uint raw_word = guest_ram[(masked >> 2u) & kGuestRamDwordMask];
  const uint shift = ((masked & 2u) != 0u) ? 16u : 0u;
  const ushort val = ushort((raw_word >> shift) & 0xFFFFu);
  return uint(xenos_swap_u16(val, endian));
}

inline float read_guest_f32(device const uint* guest_ram, uint byte_off, uint endian) {
  return as_type<float>(read_guest_u32(guest_ram, byte_off, endian));
}

inline float4 read_guest_f32x4(device const uint* guest_ram, uint byte_off, uint endian) {
  return float4(read_guest_f32(guest_ram, byte_off + 0u, endian),
                read_guest_f32(guest_ram, byte_off + 4u, endian),
                read_guest_f32(guest_ram, byte_off + 8u, endian),
                read_guest_f32(guest_ram, byte_off + 12u, endian));
}

inline uint pull_guest_index(constant PrimRectQuadParams& params, device const uint* guest_ram,
                             uint stream_pos) {
  if ((params.flags & kPrimFlagIndex32) != 0u) {
    return read_guest_u32(guest_ram, params.index_base_bytes + stream_pos * 4u,
                          params.index_endian);
  }
  return read_guest_u16(guest_ram, params.index_base_bytes + stream_pos * 2u, params.index_endian);
}

inline PrimMeshVertexOut pull_guest_vertex(constant PrimRectQuadParams& params,
                                           device const uint* guest_ram, uint vertex_index) {
  const uint vbase = params.vertex_base_bytes + vertex_index * params.vertex_stride_bytes;
  PrimMeshVertexOut out;
  float4 pos = read_guest_f32x4(guest_ram, vbase + params.pos_offset_bytes, params.vertex_endian);
  if ((params.flags & kPrimFlagApplyViewportXform) != 0u) {
    const float inv_w = 2.0f / max(params.viewport_width, 1.0f);
    const float inv_h = 2.0f / max(params.viewport_height, 1.0f);
    pos.x = pos.x * inv_w - 1.0f;
    pos.y = 1.0f - pos.y * inv_h;
    if (fabs(pos.w) < 1e-6f) {
      pos.w = 1.0f;
    }
  }
  out.position = pos;
  out.interp0 =
      ((params.flags & kPrimFlagHasColorAttr) != 0u)
          ? read_guest_f32x4(guest_ram, vbase + params.color_offset_bytes, params.vertex_endian)
          : params.default_color;
  out.interp1 =
      ((params.flags & kPrimFlagHasUvAttr) != 0u)
          ? read_guest_f32x4(guest_ram, vbase + params.uv_offset_bytes, params.vertex_endian)
          : float4(0.0f, 0.0f, 0.0f, 1.0f);
  out.interp2 =
      ((params.flags & kPrimFlagHasExtraAttr) != 0u)
          ? read_guest_f32x4(guest_ram, vbase + params.extra_offset_bytes, params.vertex_endian)
          : float4(0.0f, 0.0f, 0.0f, 1.0f);
  out.interp3 = float4(0.0f, 0.0f, 0.0f, 1.0f);
  return out;
}

inline float2 clip_to_ndc2(float4 c) {
  const float inv_w = (fabs(c.w) > 1e-6f) ? (1.0f / c.w) : 1.0f;
  return c.xy * inv_w;
}

inline uint resolve_rect_diagonal_convention(float4 c0, float4 c1, float4 c2, uint requested,
                                             float2 viewport_scale) {
  if (requested >= kRectDiagV1V2 && requested <= kRectDiagV0V1) {
    return requested;
  }

  const float2 p0 = clip_to_ndc2(c0);
  const float2 p1 = clip_to_ndc2(c1);
  const float2 p2 = clip_to_ndc2(c2);
  constexpr float kEps = 1e-5f;

  // 1. Axis-aligned right-angle corner test (exact Xenos VGT hardware rule for screen quads).
  const bool ra0 = (fabs(p1.x - p0.x) <= kEps && fabs(p2.y - p0.y) <= kEps) ||
                   (fabs(p1.y - p0.y) <= kEps && fabs(p2.x - p0.x) <= kEps);
  if (ra0) {
    return kRectDiagV1V2;
  }
  const bool ra1 = (fabs(p0.x - p1.x) <= kEps && fabs(p2.y - p1.y) <= kEps) ||
                   (fabs(p0.y - p1.y) <= kEps && fabs(p2.x - p1.x) <= kEps);
  if (ra1) {
    return kRectDiagV0V2;
  }
  const bool ra2 = (fabs(p0.x - p2.x) <= kEps && fabs(p1.y - p2.y) <= kEps) ||
                   (fabs(p0.y - p2.y) <= kEps && fabs(p1.x - p2.x) <= kEps);
  if (ra2) {
    return kRectDiagV0V1;
  }

  // 2. Rotated 2D right-angle rectangle (uniform w): pick the unique ~90-degree corner using
  //    minimum |cos(theta)| in aspect-corrected screen space (never longest 2D NDC edge).
  const float max_w = max(1.0f, max(fabs(c0.w), max(fabs(c1.w), fabs(c2.w))));
  const bool w_agrees =
      (fabs(c0.w - c1.w) <= 1e-4f * max_w) && (fabs(c0.w - c2.w) <= 1e-4f * max_w);
  if (w_agrees) {
    const float2 s0 = p0 * viewport_scale;
    const float2 s1 = p1 * viewport_scale;
    const float2 s2 = p2 * viewport_scale;
    const float2 e01 = s1 - s0;
    const float2 e02 = s2 - s0;
    const float2 e12 = s2 - s1;
    const float l01 = length(e01);
    const float l02 = length(e02);
    const float l12 = length(e12);
    if (l01 > 1e-6f && l02 > 1e-6f && l12 > 1e-6f) {
      const float cos0 = fabs(dot(e01, e02)) / (l01 * l02);
      const float cos1 = fabs(dot(-e01, e12)) / (l01 * l12);
      const float cos2 = fabs(dot(-e02, -e12)) / (l02 * l12);
      constexpr float kOrthoTol = 1e-3f;
      if (cos0 <= kOrthoTol && cos0 + kOrthoTol < min(cos1, cos2)) {
        return kRectDiagV1V2;
      }
      if (cos1 <= kOrthoTol && cos1 + kOrthoTol < min(cos0, cos2)) {
        return kRectDiagV0V2;
      }
      if (cos2 <= kOrthoTol && cos2 + kOrthoTol < min(cos0, cos1)) {
        return kRectDiagV0V1;
      }
    }
  }

  // 3. General / sheared / perspective-projected D3DPT_RECTLIST fallback:
  //    Authentic Xenos VGT canonical 3-corner rule places the origin corner at v0 (diagonal v1-v2,
  //    v3 = v1 + v2 - v0), guarding against flipping behind w = 0 for positive-w quads.
  if (c0.w > 1e-6f && c1.w > 1e-6f && c2.w > 1e-6f) {
    if ((c1.w + c2.w - c0.w) > 1e-6f) {
      return kRectDiagV1V2;
    }
    if ((c0.w + c2.w - c1.w) > 1e-6f) {
      return kRectDiagV0V2;
    }
    if ((c0.w + c1.w - c2.w) > 1e-6f) {
      return kRectDiagV0V1;
    }
  }
  return kRectDiagV1V2;
}

inline float4 extrapolate_clip_position(float4 a, float4 b, float4 c) {
  const float4 pos = (a + b) - c;
  if (a.w > 1e-6f && b.w > 1e-6f && c.w > 1e-6f && pos.w <= 1e-6f) {
    const float safe_w = min(a.w, b.w);
    const float3 ndc3 = (a.xyz / a.w) + (b.xyz / b.w) - (c.xyz / c.w);
    return float4(ndc3 * safe_w, safe_w);
  }
  return pos;
}

inline PrimMeshVertexOut extrapolate_vertex(PrimMeshVertexOut a, PrimMeshVertexOut b,
                                            PrimMeshVertexOut c) {
  PrimMeshVertexOut v3;
  v3.position = extrapolate_clip_position(a.position, b.position, c.position);
  v3.interp0 = (a.interp0 + b.interp0) - c.interp0;
  v3.interp1 = (a.interp1 + b.interp1) - c.interp1;
  v3.interp2 = (a.interp2 + b.interp2) - c.interp2;
  v3.interp3 = (a.interp3 + b.interp3) - c.interp3;
  return v3;
}

// =============================================================================
// Object Shader: Pull Indices, Handle Primitive Reset, Compact into [[payload]]
// =============================================================================

[[object]] void prim_rect_quad_object(constant PrimRectQuadParams& params [[buffer(0)]],
                                      device const uint* guest_ram [[buffer(1)]],
                                      object_data RectQuadObjectPayload& payload [[payload]],
                                      mesh_grid_properties out_grid,
                                      uint tg_id [[threadgroup_position_in_grid]],
                                      uint tid [[thread_position_in_threadgroup]]) {
  threadgroup uint tg_valid[32];
  threadgroup uint4 tg_indices[32];

  const uint prim_id = tg_id * 32u + tid;
  const bool is_quad = (params.topology == kPrimTopoQuadList);
  const uint verts_per_prim = is_quad ? 4u : 3u;
  const bool indexed = (params.flags & kPrimFlagIndexed) != 0u;
  const bool reset_ena = (params.flags & kPrimFlagResetEnabled) != 0u;

  bool valid = (prim_id < params.primitive_count);
  uint4 vidx = uint4(0u);

  if (valid) {
    const uint base_stream = prim_id * verts_per_prim;
    if (indexed) {
      if (base_stream + verts_per_prim > params.index_count) {
        valid = false;
      } else {
        const uint r0 = pull_guest_index(params, guest_ram, base_stream + 0u);
        const uint r1 = pull_guest_index(params, guest_ram, base_stream + 1u);
        const uint r2 = pull_guest_index(params, guest_ram, base_stream + 2u);
        const uint r3 = is_quad ? pull_guest_index(params, guest_ram, base_stream + 3u) : 0u;
        if (reset_ena && (r0 == params.reset_index || r1 == params.reset_index ||
                          r2 == params.reset_index || (is_quad && r3 == params.reset_index))) {
          valid = false;
        } else {
          const int bv = params.base_vertex;
          vidx = uint4(uint(max(0, int(r0) + bv)), uint(max(0, int(r1) + bv)),
                       uint(max(0, int(r2) + bv)), is_quad ? uint(max(0, int(r3) + bv)) : 0u);
        }
      }
    } else {
      const int bv = params.base_vertex;
      vidx =
          uint4(uint(max(0, int(base_stream + 0u) + bv)), uint(max(0, int(base_stream + 1u) + bv)),
                uint(max(0, int(base_stream + 2u) + bv)),
                is_quad ? uint(max(0, int(base_stream + 3u) + bv)) : 0u);
    }
  }

  tg_valid[tid] = valid ? 1u : 0u;
  tg_indices[tid] = vidx;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint count = 0u;
    for (uint i = 0u; i < 32u; ++i) {
      if (tg_valid[i] != 0u) {
        payload.prim_indices[count] = tg_indices[i];
        ++count;
      }
    }
    payload.valid_prim_count = count;
    payload.first_prim_id = tg_id * 32u;
    payload.reserved_0 = 0u;
    payload.reserved_1 = 0u;
    const uint mesh_tgs = (count + 15u) / 16u;
    out_grid.set_threadgroups_per_grid(uint3(mesh_tgs, 1u, 1u));
  }
}

// =============================================================================
// Mesh Shader: Synthesize 4th Corner (RectList) or Emit 2 Triangles (QuadList)
// =============================================================================

[[mesh]] void prim_rect_quad_mesh(constant PrimRectQuadParams& params [[buffer(0)]],
                                  device const uint* guest_ram [[buffer(1)]],
                                  const object_data RectQuadObjectPayload& payload [[payload]],
                                  RectQuadMeshType out_mesh,
                                  uint mesh_tg_id [[threadgroup_position_in_grid]],
                                  uint tid [[thread_position_in_threadgroup]]) {
  const uint batch_offset = mesh_tg_id * 16u;
  const uint remaining =
      (payload.valid_prim_count > batch_offset) ? (payload.valid_prim_count - batch_offset) : 0u;
  const uint local_count = min(16u, remaining);

  if (tid == 0u) {
    out_mesh.set_primitive_count(local_count * 2u);
  }

  if (tid >= local_count) {
    return;
  }

  const uint4 idx = payload.prim_indices[batch_offset + tid];
  const PrimMeshVertexOut v0 = pull_guest_vertex(params, guest_ram, idx.x);
  const PrimMeshVertexOut v1 = pull_guest_vertex(params, guest_ram, idx.y);
  const PrimMeshVertexOut v2 = pull_guest_vertex(params, guest_ram, idx.z);

  PrimMeshVertexOut v3;
  uint t0_a = 0u;
  uint t0_b = 1u;
  uint t0_c = 2u;
  uint t1_a = 1u;
  uint t1_b = 3u;
  uint t1_c = 2u;
  const bool prov_last = (params.flags & kPrimFlagProvokingVtxLast) != 0u;

  if (params.topology == kPrimTopoQuadList) {
    v3 = pull_guest_vertex(params, guest_ram, idx.w);
    if (prov_last) {
      // PA_SU_SC_MODE_CNTL::provoking_vtx_last = 1: rotate both triangles cyclically so v3 is
      // Metal's first-vertex [[flat]] provoking vertex on BOTH halves while preserving CW/CCW
      // winding.
      t0_a = 3u;
      t0_b = 0u;
      t0_c = 1u;
      t1_a = 3u;
      t1_b = 1u;
      t1_c = 2u;
    } else {
      // D3D9 default provoking_vtx_last = 0: both triangles share v0 as first vertex.
      t1_a = 0u;
      t1_b = 2u;
      t1_c = 3u;
    }
  } else {
    const uint diag = resolve_rect_diagonal_convention(
        v0.position, v1.position, v2.position, params.diag_convention,
        float2(max(params.viewport_width, 1.0f), max(params.viewport_height, 1.0f)));
    if (diag == kRectDiagV0V2) {
      v3 = extrapolate_vertex(v0, v2, v1);
      if (prov_last) {
        t0_a = 2u;
        t0_b = 0u;
        t0_c = 1u;
        t1_a = 2u;
        t1_b = 3u;
        t1_c = 0u;
      } else {
        t1_a = 0u;
        t1_b = 2u;
        t1_c = 3u;
      }
    } else if (diag == kRectDiagV0V1) {
      v3 = extrapolate_vertex(v0, v1, v2);
      if (prov_last) {
        t0_a = 2u;
        t0_b = 0u;
        t0_c = 3u;
        t1_a = 2u;
        t1_b = 3u;
        t1_c = 1u;
      } else {
        t1_a = 0u;
        t1_b = 3u;
        t1_c = 1u;
      }
    } else {
      // Canonical Xenos diagonal (v1, v2): v3 = v1 + v2 - v0.
      v3 = extrapolate_vertex(v1, v2, v0);
      if (prov_last) {
        t0_a = 2u;
        t0_b = 0u;
        t0_c = 1u;
        t1_a = 2u;
        t1_b = 1u;
        t1_c = 3u;
      } else {
        t1_a = 1u;
        t1_b = 3u;
        t1_c = 2u;
      }
    }
  }

  const uint base_v = tid * 4u;
  out_mesh.set_vertex(base_v + 0u, v0);
  out_mesh.set_vertex(base_v + 1u, v1);
  out_mesh.set_vertex(base_v + 2u, v2);
  out_mesh.set_vertex(base_v + 3u, v3);

  const uint base_i = tid * 6u;
  out_mesh.set_index(base_i + 0u, base_v + t0_a);
  out_mesh.set_index(base_i + 1u, base_v + t0_b);
  out_mesh.set_index(base_i + 2u, base_v + t0_c);
  out_mesh.set_index(base_i + 3u, base_v + t1_a);
  out_mesh.set_index(base_i + 4u, base_v + t1_b);
  out_mesh.set_index(base_i + 5u, base_v + t1_c);
}

// =============================================================================
// Built-In Fragment Shader
// =============================================================================

fragment float4 prim_rect_quad_fragment(PrimMeshVertexOut in [[stage_in]],
                                        constant PrimRectQuadParams& params [[buffer(0)]]) {
  if ((params.flags & kPrimFlagOutputUvAsColor) != 0u) {
    return float4(saturate(in.interp1.xy), 0.0f, 1.0f);
  }
  return in.interp0;
}
)XELLO_MSL";

constexpr std::string_view k_embedded_point_sprite_msl = R"XELLO_MSL(
// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe) Object + Mesh Shader Pipeline
// for Xenos sized kPointList point sprites. Expands each point (using per-vertex psize
// or PA_SU_POINT_SIZE clamped to PA_SU_POINT_MINMAX and scaled by viewport width/height)
// into a 2-triangle screen-aligned quad with exact [0..1] screen-space sprite UVs.
//
// Self-contained (only #include <metal_stdlib>) so it compiles identically offline
// into XelloShaders.metallib and online via MTL4Compiler.
// Host-side parameter/payload structs are mirrored in shaders/primitives/prim_mesh_types.h.

#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Shared Constants & Parameter / Payload Layouts
// =============================================================================

constant uint kGuestRamByteMask = 0x1FFFFFFFu;
constant uint kGuestRamDwordMask = 0x07FFFFFFu;

constant uint kPrimFlagIndexed = 1u << 0u;
constant uint kPrimFlagIndex32 = 1u << 1u;
constant uint kPrimFlagResetEnabled = 1u << 2u;
constant uint kPrimFlagHasColorAttr = 1u << 3u;
constant uint kPrimFlagPerVertexPsize = 1u << 6u;
constant uint kPrimFlagFlipViewportY = 1u << 7u;
constant uint kPrimFlagOutputUvAsColor = 1u << 8u;

struct alignas(16) PrimPointSpriteParams {
  uint vertex_base_bytes;
  uint vertex_stride_bytes;
  uint vertex_endian;
  uint index_base_bytes;

  uint index_endian;
  uint point_count;
  int base_vertex;
  uint reset_index;

  uint pos_offset_bytes;
  uint color_offset_bytes;
  uint psize_offset_bytes;
  uint flags;

  float point_width_px;
  float point_height_px;
  float min_size_px;
  float max_size_px;

  float viewport_width;
  float viewport_height;
  uint reserved_0;
  uint reserved_1;

  float4 default_color;
};

struct alignas(16) PointSpriteObjectPayload {
  uint valid_point_count;
  uint reserved_0;
  uint reserved_1;
  uint reserved_2;

  uint point_vertex_indices[32];
  float point_width_px[32];
  float point_height_px[32];
};

struct PrimMeshVertexOut {
  float4 position [[position]];
  float4 interp0 [[user(interp0)]];  // Color
  float4 interp1 [[user(interp1)]];  // Exact [0..1] screen-space sprite UV in .xy
  float4 interp2 [[user(interp2)]];  // Clamped pixel dimensions (width_px, height_px, 0, 1)
  float4 interp3 [[user(interp3)]];
};

using PointSpriteMeshType = metal::mesh<PrimMeshVertexOut, void, 64, 32, metal::topology::triangle>;

// =============================================================================
// Endian Swap & Zero-Copy Guest RAM Pull Helpers
// =============================================================================

inline uint xenos_swap_u32(uint v, uint endian) {
  switch (endian & 3u) {
    case 1u:
      return ((v & 0x00FF00FFu) << 8u) | ((v >> 8u) & 0x00FF00FFu);
    case 2u:
      return ((v & 0x000000FFu) << 24u) | ((v & 0x0000FF00u) << 8u) | ((v >> 8u) & 0x0000FF00u) |
             ((v >> 24u) & 0x000000FFu);
    case 3u:
      return (v << 16u) | (v >> 16u);
    default:
      return v;
  }
}

inline ushort xenos_swap_u16(ushort v, uint endian) {
  const uint e = endian & 3u;
  if (e == 1u || e == 2u) {
    return ushort((uint(v) >> 8u) | ((uint(v) & 0xFFu) << 8u));
  }
  return v;
}

inline uint read_guest_u32(device const uint* guest_ram, uint byte_off, uint endian) {
  const uint dword_idx = ((byte_off & kGuestRamByteMask) >> 2u) & kGuestRamDwordMask;
  return xenos_swap_u32(guest_ram[dword_idx], endian);
}

inline uint read_guest_u16(device const uint* guest_ram, uint byte_off, uint endian) {
  const uint e = endian & 3u;
  const uint raw_masked = byte_off & kGuestRamByteMask;
  const uint masked = (e == 2u || e == 3u) ? (raw_masked ^ 2u) : raw_masked;
  const uint raw_word = guest_ram[(masked >> 2u) & kGuestRamDwordMask];
  const uint shift = ((masked & 2u) != 0u) ? 16u : 0u;
  const ushort val = ushort((raw_word >> shift) & 0xFFFFu);
  return uint(xenos_swap_u16(val, endian));
}

inline float read_guest_f32(device const uint* guest_ram, uint byte_off, uint endian) {
  return as_type<float>(read_guest_u32(guest_ram, byte_off, endian));
}

inline float4 read_guest_f32x4(device const uint* guest_ram, uint byte_off, uint endian) {
  return float4(read_guest_f32(guest_ram, byte_off + 0u, endian),
                read_guest_f32(guest_ram, byte_off + 4u, endian),
                read_guest_f32(guest_ram, byte_off + 8u, endian),
                read_guest_f32(guest_ram, byte_off + 12u, endian));
}

inline float clamp_point_dim(float raw_px, float min_px, float max_px) {
  const float lo = max(0.0f, min_px);
  const float hi = (max_px >= lo) ? max_px : lo;
  return clamp(raw_px, lo, hi);
}

// =============================================================================
// Object Shader: Fetch Point Indices, Clamp Point Sizes & Compact
// =============================================================================

[[object]] void prim_point_sprite_object(constant PrimPointSpriteParams& params [[buffer(0)]],
                                         device const uint* guest_ram [[buffer(1)]],
                                         object_data PointSpriteObjectPayload& payload [[payload]],
                                         mesh_grid_properties out_grid,
                                         uint tg_id [[threadgroup_position_in_grid]],
                                         uint tid [[thread_position_in_threadgroup]]) {
  threadgroup uint tg_valid[32];
  threadgroup uint tg_vidx[32];
  threadgroup float tg_w[32];
  threadgroup float tg_h[32];

  const uint pt_id = tg_id * 32u + tid;
  const bool indexed = (params.flags & kPrimFlagIndexed) != 0u;
  const bool reset_ena = (params.flags & kPrimFlagResetEnabled) != 0u;

  bool valid = (pt_id < params.point_count);
  uint vidx = 0u;
  float w_px = 0.0f;
  float h_px = 0.0f;

  if (valid) {
    if (indexed) {
      const uint raw_idx =
          ((params.flags & kPrimFlagIndex32) != 0u)
              ? read_guest_u32(guest_ram, params.index_base_bytes + pt_id * 4u, params.index_endian)
              : read_guest_u16(guest_ram, params.index_base_bytes + pt_id * 2u,
                               params.index_endian);
      if (reset_ena && raw_idx == params.reset_index) {
        valid = false;
      } else {
        vidx = uint(max(0, int(raw_idx) + params.base_vertex));
      }
    } else {
      vidx = uint(max(0, int(pt_id) + params.base_vertex));
    }

    if (valid) {
      float raw_w = params.point_width_px;
      float raw_h = params.point_height_px;
      if ((params.flags & kPrimFlagPerVertexPsize) != 0u) {
        const uint psize_addr = params.vertex_base_bytes + vidx * params.vertex_stride_bytes +
                                params.psize_offset_bytes;
        const float psize = read_guest_f32(guest_ram, psize_addr, params.vertex_endian);
        raw_w = psize;
        raw_h = psize;
      }
      w_px = clamp_point_dim(raw_w, params.min_size_px, params.max_size_px);
      h_px = clamp_point_dim(raw_h, params.min_size_px, params.max_size_px);
      if (w_px <= 0.0f || h_px <= 0.0f) {
        valid = false;
      }
    }
  }

  tg_valid[tid] = valid ? 1u : 0u;
  tg_vidx[tid] = vidx;
  tg_w[tid] = w_px;
  tg_h[tid] = h_px;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint count = 0u;
    for (uint i = 0u; i < 32u; ++i) {
      if (tg_valid[i] != 0u) {
        payload.point_vertex_indices[count] = tg_vidx[i];
        payload.point_width_px[count] = tg_w[i];
        payload.point_height_px[count] = tg_h[i];
        ++count;
      }
    }
    payload.valid_point_count = count;
    payload.reserved_0 = 0u;
    payload.reserved_1 = 0u;
    payload.reserved_2 = 0u;
    const uint mesh_tgs = (count + 15u) / 16u;
    out_grid.set_threadgroups_per_grid(uint3(mesh_tgs, 1u, 1u));
  }
}

// =============================================================================
// Mesh Shader: Expand Each Point into a 2-Triangle Screen-Aligned Sprite Quad
// =============================================================================

[[mesh]] void prim_point_sprite_mesh(constant PrimPointSpriteParams& params [[buffer(0)]],
                                     device const uint* guest_ram [[buffer(1)]],
                                     const object_data PointSpriteObjectPayload& payload
                                     [[payload]],
                                     PointSpriteMeshType out_mesh,
                                     uint mesh_tg_id [[threadgroup_position_in_grid]],
                                     uint tid [[thread_position_in_threadgroup]]) {
  const uint batch_offset = mesh_tg_id * 16u;
  const uint remaining =
      (payload.valid_point_count > batch_offset) ? (payload.valid_point_count - batch_offset) : 0u;
  const uint local_count = min(16u, remaining);

  if (tid == 0u) {
    out_mesh.set_primitive_count(local_count * 2u);
  }

  if (tid >= local_count) {
    return;
  }

  const uint vidx = payload.point_vertex_indices[batch_offset + tid];
  const float w_px = payload.point_width_px[batch_offset + tid];
  const float h_px = payload.point_height_px[batch_offset + tid];
  const uint vbase = params.vertex_base_bytes + vidx * params.vertex_stride_bytes;

  float4 center =
      read_guest_f32x4(guest_ram, vbase + params.pos_offset_bytes, params.vertex_endian);
  if (fabs(center.w) < 1e-6f) {
    center.w = 1.0f;
  }
  const float4 color =
      ((params.flags & kPrimFlagHasColorAttr) != 0u)
          ? read_guest_f32x4(guest_ram, vbase + params.color_offset_bytes, params.vertex_endian)
          : params.default_color;

  // Clip-space half-extents:
  //   full pixel width W_px spans (W_px / viewport_width) * 2.0 in NDC,
  //   so half-extent is (W_px / viewport_width) in NDC, scaled by center.w in clip space.
  const float vp_w = max(params.viewport_width, 1.0f);
  const float vp_h = max(params.viewport_height, 1.0f);
  const float half_clip_x = (w_px / vp_w) * center.w;
  const float half_clip_y = (h_px / vp_h) * center.w;
  const float y_sign = ((params.flags & kPrimFlagFlipViewportY) != 0u) ? -1.0f : 1.0f;

  const float4 dims_meta = float4(w_px, h_px, 0.0f, 1.0f);
  PrimMeshVertexOut v0;
  v0.position = center + float4(-half_clip_x, +half_clip_y * y_sign, 0.0f, 0.0f);
  v0.interp0 = color;
  v0.interp1 = float4(0.0f, 0.0f, 0.0f, 1.0f);  // Top-Left UV (0, 0)
  v0.interp2 = dims_meta;
  v0.interp3 = float4(0.0f, 0.0f, 0.0f, 1.0f);

  PrimMeshVertexOut v1;
  v1.position = center + float4(+half_clip_x, +half_clip_y * y_sign, 0.0f, 0.0f);
  v1.interp0 = color;
  v1.interp1 = float4(1.0f, 0.0f, 0.0f, 1.0f);  // Top-Right UV (1, 0)
  v1.interp2 = dims_meta;
  v1.interp3 = float4(0.0f, 0.0f, 0.0f, 1.0f);

  PrimMeshVertexOut v2;
  v2.position = center + float4(-half_clip_x, -half_clip_y * y_sign, 0.0f, 0.0f);
  v2.interp0 = color;
  v2.interp1 = float4(0.0f, 1.0f, 0.0f, 1.0f);  // Bottom-Left UV (0, 1)
  v2.interp2 = dims_meta;
  v2.interp3 = float4(0.0f, 0.0f, 0.0f, 1.0f);

  PrimMeshVertexOut v3;
  v3.position = center + float4(+half_clip_x, -half_clip_y * y_sign, 0.0f, 0.0f);
  v3.interp0 = color;
  v3.interp1 = float4(1.0f, 1.0f, 0.0f, 1.0f);  // Bottom-Right UV (1, 1)
  v3.interp2 = dims_meta;
  v3.interp3 = float4(0.0f, 0.0f, 0.0f, 1.0f);

  const uint base_v = tid * 4u;
  out_mesh.set_vertex(base_v + 0u, v0);
  out_mesh.set_vertex(base_v + 1u, v1);
  out_mesh.set_vertex(base_v + 2u, v2);
  out_mesh.set_vertex(base_v + 3u, v3);

  const uint base_i = tid * 6u;
  out_mesh.set_index(base_i + 0u, base_v + 0u);
  out_mesh.set_index(base_i + 1u, base_v + 1u);
  out_mesh.set_index(base_i + 2u, base_v + 2u);
  out_mesh.set_index(base_i + 3u, base_v + 1u);
  out_mesh.set_index(base_i + 4u, base_v + 3u);
  out_mesh.set_index(base_i + 5u, base_v + 2u);
}

// =============================================================================
// Built-In Fragment Shader
// =============================================================================

fragment float4 prim_point_sprite_fragment(PrimMeshVertexOut in [[stage_in]],
                                           constant PrimPointSpriteParams& params [[buffer(0)]]) {
  if ((params.flags & kPrimFlagOutputUvAsColor) != 0u) {
    return float4(saturate(in.interp1.xy), 0.0f, 1.0f);
  }
  return in.interp0;
}
)XELLO_MSL";

constexpr std::string_view k_embedded_tess_patch_msl_part1 = R"XELLO_MSL(
// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe) Object + Mesh Shader Pipeline
// AND unified MTL4ComputeCommandEncoder memexport fallback for Xenos Hardware
// Tessellation (VGT_HOS_CNTL discrete / continuous / adaptive; triangle, quad, and
// line patches; linear / Phong / cubic Bezier / Xenos domain shader hook).
//
// Zero legacy Metal drawPatches: / setTessellationFactorBuffer: usage.
// Self-contained (only #include <metal_stdlib>) so it compiles identically offline
// into XelloShaders.metallib and online via MTL4Compiler.
// Host-side parameter/payload structs are mirrored in shaders/primitives/prim_mesh_types.h.

#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Shared Constants & Parameter / Payload Layouts
// =============================================================================

constant uint kGuestRamByteMask = 0x1FFFFFFFu;
constant uint kGuestRamDwordMask = 0x07FFFFFFu;

constant uint kTessTileSize = 8u;
constant uint kTessMaxLevel = 16u;

constant uint kTessTopoTriangle = 0u;
constant uint kTessTopoQuad = 1u;
constant uint kTessTopoLine = 2u;

// Tessellation modes (VGT_HOS_CNTL[1:0]: 0u = Discrete, 1u = Continuous, 2u = Adaptive).
constant uint kTessModeDiscrete = 0u;
constant uint kTessModeAdaptive = 2u;

// Domain evaluation modes (0u = Linear, 1u = Phong, 2u = Bezier, 3u = Xenos hook).
constant uint kTessEvalPhong = 1u;
constant uint kTessEvalBezier = 2u;
constant uint kTessEvalXenosHook = 3u;

// TessPatchParams::flags (bit 6 = kTessFlagMemexport).
constant uint kTessFlagIndexed = 1u << 0u;
constant uint kTessFlagIndex32 = 1u << 1u;
constant uint kTessFlagAdaptiveGuestFactors = 1u << 2u;
constant uint kTessFlagHasNormalAttr = 1u << 3u;
constant uint kTessFlagHasUvAttr = 1u << 4u;
constant uint kTessFlagHasColorAttr = 1u << 5u;
constant uint kTessFlagVisualizeDomainUv = 1u << 7u;

struct alignas(16) TessPatchParams {
  uint vertex_base_bytes;
  uint vertex_stride_bytes;
  uint vertex_endian;
  uint index_base_bytes;

  uint index_endian;
  uint patch_count;
  uint control_points_per_patch;
  int base_vertex;

  uint patch_topology;
  uint tess_mode;
  uint eval_mode;
  uint flags;

  uint pos_offset_bytes;
  uint normal_offset_bytes;
  uint uv_offset_bytes;
  uint color_offset_bytes;

  float min_tess_level;
  float max_tess_level;
  float uniform_tess_level;
  float phong_alpha;

  float4 edge_factors;

  float inside_factor_u;
  float inside_factor_v;
  uint adaptive_factors_base_bytes;
  uint adaptive_factors_endian;

  uint memexport_base_bytes;
  uint memexport_stride_bytes;
  uint memexport_endian;
  uint memexport_max_vertices;

  float4 default_color;
};

struct alignas(16) TessPatchObjectPayload {
  uint patch_index;
  uint patch_topology;
  uint tess_mode;
  uint is_adaptive_mismatched;

  uint4 edge_segs;

  uint inside_seg_u;
  uint inside_seg_v;
  uint tiles_u;
  uint tiles_v;

  float4 clamped_edge_factors;

  float clamped_inside_u;
  float clamped_inside_v;
  uint cp_count;
  uint interior_tg_count;

  uint cp_indices[16];

  uint total_mesh_tgs;
  uint reserved_0;
  uint reserved_1;
  uint reserved_2;
};

struct TessControlPoint {
  float4 pos;
  float4 normal;
  float4 uv;
  float4 color;
};

struct PrimMeshVertexOut {
  float4 position [[position]];
  float4 interp0 [[user(interp0)]];  // Evaluated vertex color
  float4 interp1 [[user(interp1)]];  // Evaluated UV / domain (u, v, w, 1)
  float4 interp2 [[user(interp2)]];  // Evaluated normal
  float4 interp3 [[user(interp3)]];  // Raw domain coordinates (u, v, w, patch_id)
};

using TessTriMeshType = metal::mesh<PrimMeshVertexOut, void, 128, 200, metal::topology::triangle>;
using TessLineMeshType = metal::mesh<PrimMeshVertexOut, void, 64, 64, metal::topology::line>;

// =============================================================================
// Endian Swap & Zero-Copy Guest RAM Access Helpers
// =============================================================================

inline uint xenos_swap_u32(uint v, uint endian) {
  switch (endian & 3u) {
    case 1u:
      return ((v & 0x00FF00FFu) << 8u) | ((v >> 8u) & 0x00FF00FFu);
    case 2u:
      return ((v & 0x000000FFu) << 24u) | ((v & 0x0000FF00u) << 8u) | ((v >> 8u) & 0x0000FF00u) |
             ((v >> 24u) & 0x000000FFu);
    case 3u:
      return (v << 16u) | (v >> 16u);
    default:
      return v;
  }
}

inline ushort xenos_swap_u16(ushort v, uint endian) {
  const uint e = endian & 3u;
  if (e == 1u || e == 2u) {
    return ushort((uint(v) >> 8u) | ((uint(v) & 0xFFu) << 8u));
  }
  return v;
}

inline uint read_guest_u32_const(device const uint* guest_ram, uint byte_off, uint endian) {
  const uint dword_idx = ((byte_off & kGuestRamByteMask) >> 2u) & kGuestRamDwordMask;
  return xenos_swap_u32(guest_ram[dword_idx], endian);
}

inline uint read_guest_u32_rw(device uint* guest_ram, uint byte_off, uint endian) {
  const uint dword_idx = ((byte_off & kGuestRamByteMask) >> 2u) & kGuestRamDwordMask;
  return xenos_swap_u32(guest_ram[dword_idx], endian);
}

inline void write_guest_u32(device uint* guest_ram, uint byte_off, uint value, uint endian) {
  const uint dword_idx = ((byte_off & kGuestRamByteMask) >> 2u) & kGuestRamDwordMask;
  guest_ram[dword_idx] = xenos_swap_u32(value, endian);
}

inline void write_guest_f32x4(device uint* guest_ram, uint byte_off, float4 v, uint endian) {
  write_guest_u32(guest_ram, byte_off + 0u, as_type<uint>(v.x), endian);
  write_guest_u32(guest_ram, byte_off + 4u, as_type<uint>(v.y), endian);
  write_guest_u32(guest_ram, byte_off + 8u, as_type<uint>(v.z), endian);
  write_guest_u32(guest_ram, byte_off + 12u, as_type<uint>(v.w), endian);
}

inline uint read_guest_u16_const(device const uint* guest_ram, uint byte_off, uint endian) {
  const uint e = endian & 3u;
  const uint raw_masked = byte_off & kGuestRamByteMask;
  const uint masked = (e == 2u || e == 3u) ? (raw_masked ^ 2u) : raw_masked;
  const uint raw_word = guest_ram[(masked >> 2u) & kGuestRamDwordMask];
  const uint shift = ((masked & 2u) != 0u) ? 16u : 0u;
  return uint(xenos_swap_u16(ushort((raw_word >> shift) & 0xFFFFu), endian));
}

inline uint read_guest_u16_rw(device uint* guest_ram, uint byte_off, uint endian) {
  const uint e = endian & 3u;
  const uint raw_masked = byte_off & kGuestRamByteMask;
  const uint masked = (e == 2u || e == 3u) ? (raw_masked ^ 2u) : raw_masked;
  const uint raw_word = guest_ram[(masked >> 2u) & kGuestRamDwordMask];
  const uint shift = ((masked & 2u) != 0u) ? 16u : 0u;
  return uint(xenos_swap_u16(ushort((raw_word >> shift) & 0xFFFFu), endian));
}

inline float4 read_guest_f32x4_const(device const uint* guest_ram, uint byte_off, uint endian) {
  return float4(as_type<float>(read_guest_u32_const(guest_ram, byte_off + 0u, endian)),
                as_type<float>(read_guest_u32_const(guest_ram, byte_off + 4u, endian)),
                as_type<float>(read_guest_u32_const(guest_ram, byte_off + 8u, endian)),
                as_type<float>(read_guest_u32_const(guest_ram, byte_off + 12u, endian)));
}

inline float4 read_guest_f32x4_rw(device uint* guest_ram, uint byte_off, uint endian) {
  return float4(as_type<float>(read_guest_u32_rw(guest_ram, byte_off + 0u, endian)),
                as_type<float>(read_guest_u32_rw(guest_ram, byte_off + 4u, endian)),
                as_type<float>(read_guest_u32_rw(guest_ram, byte_off + 8u, endian)),
                as_type<float>(read_guest_u32_rw(guest_ram, byte_off + 12u, endian)));
}

inline TessControlPoint load_control_point_const(constant TessPatchParams& params,
                                                 device const uint* guest_ram, uint vidx) {
  const uint vbase = params.vertex_base_bytes + vidx * params.vertex_stride_bytes;
  TessControlPoint cp;
  cp.pos = read_guest_f32x4_const(guest_ram, vbase + params.pos_offset_bytes, params.vertex_endian);
  cp.normal = ((params.flags & kTessFlagHasNormalAttr) != 0u)
                  ? read_guest_f32x4_const(guest_ram, vbase + params.normal_offset_bytes,
                                           params.vertex_endian)
                  : float4(0.0f, 0.0f, 1.0f, 0.0f);
  cp.uv =
      ((params.flags & kTessFlagHasUvAttr) != 0u)
          ? read_guest_f32x4_const(guest_ram, vbase + params.uv_offset_bytes, params.vertex_endian)
          : float4(0.0f, 0.0f, 0.0f, 1.0f);
  cp.color = ((params.flags & kTessFlagHasColorAttr) != 0u)
                 ? read_guest_f32x4_const(guest_ram, vbase + params.color_offset_bytes,
                                          params.vertex_endian)
                 : params.default_color;
  return cp;
}

inline TessControlPoint load_control_point_rw(constant TessPatchParams& params,
                                              device uint* guest_ram, uint vidx) {
  const uint vbase = params.vertex_base_bytes + vidx * params.vertex_stride_bytes;
  TessControlPoint cp;
  cp.pos = read_guest_f32x4_rw(guest_ram, vbase + params.pos_offset_bytes, params.vertex_endian);
  cp.normal =
      ((params.flags & kTessFlagHasNormalAttr) != 0u)
          ? read_guest_f32x4_rw(guest_ram, vbase + params.normal_offset_bytes, params.vertex_endian)
          : float4(0.0f, 0.0f, 1.0f, 0.0f);
  cp.uv = ((params.flags & kTessFlagHasUvAttr) != 0u)
              ? read_guest_f32x4_rw(guest_ram, vbase + params.uv_offset_bytes, params.vertex_endian)
              : float4(0.0f, 0.0f, 0.0f, 1.0f);
  cp.color =
      ((params.flags & kTessFlagHasColorAttr) != 0u)
          ? read_guest_f32x4_rw(guest_ram, vbase + params.color_offset_bytes, params.vertex_endian)
          : params.default_color;
  return cp;
}

// =============================================================================
// Xenos Tessellation Factor & Fractional-Even Spacing Math
// =============================================================================

inline float clamp_tess_factor(float raw_factor, float min_lvl, float max_lvl) {
  const float lo = clamp(min_lvl, 1.0f, float(kTessMaxLevel));
  const float hi = clamp(max_lvl, lo, float(kTessMaxLevel));
  if (isnan(raw_factor) || isinf(raw_factor)) {
    return lo;
  }
  return clamp(raw_factor, lo, hi);
}

inline uint factor_to_segments(float clamped_factor, uint tess_mode) {
  if (tess_mode == kTessModeDiscrete) {
    return clamp(uint(floor(clamped_factor)), 1u, kTessMaxLevel);
  }
  // Continuous & Adaptive modes use C0-continuous symmetric fractional-even partitioning.
  if (clamped_factor <= 1.0f) {
    return 1u;
  }
  const uint half_n = max(1u, uint(ceil(clamped_factor * 0.5f)));
  return clamp(half_n * 2u, 2u, kTessMaxLevel);
}

inline float eval_tess_coord(uint idx, uint segs, float clamped_factor, uint tess_mode) {
  if (segs <= 1u) {
    return (idx == 0u) ? 0.0f : 1.0f;
  }
  if (idx == 0u) {
    return 0.0f;
  }
  if (idx >= segs) {
    return 1.0f;
  }
  if (tess_mode == kTessModeDiscrete || clamped_factor >= float(segs)) {
    return float(idx) / float(segs);
  }
  // Symmetric fractional-even spacing: exact 0.5 midpoint and u(N-i) == 1 - u(i).
  const uint half_n = segs >> 1u;
  if (idx == half_n) {
    return 0.5f;
  }
  if (idx < half_n) {
    return min(0.5f, float(idx) / max(clamped_factor, 1.0f));
  }
  const uint mirror = segs - idx;
  return 1.0f - min(0.5f, float(mirror) / max(clamped_factor, 1.0f));
}

inline uint default_cp_count(uint patch_topology, uint eval_mode) {
  if (eval_mode == kTessEvalBezier) {
    if (patch_topology == kTessTopoTriangle) {
      return 10u;
    }
    if (patch_topology == kTessTopoQuad) {
      return 16u;
    }
    return 4u;
  }
  if (patch_topology == kTessTopoTriangle) {
    return 3u;
  }
  if (patch_topology == kTessTopoQuad) {
    return 4u;
  }
  return 2u;
}

inline float4 cubic_bernstein(float t) {
  const float it = 1.0f - t;
  return float4(it * it * it, 3.0f * t * it * it, 3.0f * t * t * it, t * t * t);
}

inline float3 project_tangent_plane(float3 p, float3 cp_pos, float3 cp_normal) {
  const float len_sq = dot(cp_normal, cp_normal);
  if (len_sq < 1e-8f) {
    return p;
  }
  const float3 n = cp_normal * rsqrt(len_sq);
  return p - dot(p - cp_pos, n) * n;
}

// Evaluates a tessellated domain point from control points in threadgroup or thread memory.
template <typename CpPtr>
inline PrimMeshVertexOut evaluate_domain_vertex(constant TessPatchParams& params,
                                                constant float4* float_consts, CpPtr cp,
                                                uint cp_count, uint patch_topology, uint patch_idx,
                                                float3 dom) {
  float4 pos = float4(0.0f, 0.0f, 0.0f, 1.0f);
  float4 normal = float4(0.0f, 0.0f, 1.0f, 0.0f);
  float4 uv = float4(dom.x, dom.y, dom.z, 1.0f);
  float4 color = params.default_color;

  if (patch_topology == kTessTopoTriangle) {
    const float u = dom.x;
    const float v = dom.y;
    const float w = dom.z;
    if (params.eval_mode == kTessEvalBezier && cp_count >= 10u) {
      const float u2 = u * u;
      const float v2 = v * v;
      const float w2 = w * w;
      pos = (u2 * u) * cp[0].pos + (v2 * v) * cp[1].pos + (w2 * w) * cp[2].pos +
            (3.0f * u2 * v) * cp[3].pos + (3.0f * u * v2) * cp[4].pos +
            (3.0f * v2 * w) * cp[5].pos + (3.0f * v * w2) * cp[6].pos +
            (3.0f * w2 * u) * cp[7].pos + (3.0f * w * u2) * cp[8].pos +
            (6.0f * u * v * w) * cp[9].pos;
      normal = u * cp[0].normal + v * cp[1].normal + w * cp[2].normal;
      uv = u * cp[0].uv + v * cp[1].uv + w * cp[2].uv;
      color = u * cp[0].color + v * cp[1].color + w * cp[2].color;
    } else {
      const float4 p_lin = u * cp[0].pos + v * cp[1].pos + w * cp[2].pos;
      normal = u * cp[0].normal + v * cp[1].normal + w * cp[2].normal;
      uv = u * cp[0].uv + v * cp[1].uv + w * cp[2].uv;
      color = u * cp[0].color + v * cp[1].color + w * cp[2].color;
      if (params.eval_mode == kTessEvalPhong) {
        const float3 p0 = project_tangent_plane(p_lin.xyz, cp[0].pos.xyz, cp[0].normal.xyz);
        const float3 p1 = project_tangent_plane(p_lin.xyz, cp[1].pos.xyz, cp[1].normal.xyz);
        const float3 p2 = project_tangent_plane(p_lin.xyz, cp[2].pos.xyz, cp[2].normal.xyz);
        const float3 p_phong = u * p0 + v * p1 + w * p2;
        pos = float4(mix(p_lin.xyz, p_phong, clamp(params.phong_alpha, 0.0f, 1.0f)), p_lin.w);
      } else {
        pos = p_lin;
      }
    }
  } else if (patch_topology == kTessTopoQuad) {
    const float u = dom.x;
    const float v = dom.y;
    const float iu = 1.0f - u;
    const float iv = 1.0f - v;
    if (params.eval_mode == kTessEvalBezier && cp_count >= 16u) {
      const float4 bu = cubic_bernstein(u);
      const float4 bv = cubic_bernstein(v);
      pos = float4(0.0f);
      for (uint r = 0u; r < 4u; ++r) {
        const float br = bv[r];
        for (uint c = 0u; c < 4u; ++c) {
          pos += (br * bu[c]) * cp[r * 4u + c].pos;
        }
      }
      normal = iu * iv * cp[0].normal + u * iv * cp[3].normal + u * v * cp[15].normal +
               iu * v * cp[12].normal;
      uv = float4(u, v, 0.0f, 1.0f);
      color = iu * iv * cp[0].color + u * iv * cp[3].color + u * v * cp[15].color +
              iu * v * cp[12].color;
    } else {
      // Quad corner ordering: cp[0]=(0,0), cp[1]=(1,0), cp[2]=(1,1), cp[3]=(0,1).
      const float w0 = iu * iv;
      const float w1 = u * iv;
      const float w2 = u * v;
      const float w3 = iu * v;
      const float4 p_lin = w0 * cp[0].pos + w1 * cp[1].pos + w2 * cp[2].pos + w3 * cp[3].pos;
      normal = w0 * cp[0].normal + w1 * cp[1].normal + w2 * cp[2].normal + w3 * cp[3].normal;
      uv = w0 * cp[0].uv + w1 * cp[1].uv + w2 * cp[2].uv + w3 * cp[3].uv;
      color = w0 * cp[0].color + w1 * cp[1].color + w2 * cp[2].color + w3 * cp[3].color;
      if (params.eval_mode == kTessEvalPhong) {
        const float3 p0 = project_tangent_plane(p_lin.xyz, cp[0].pos.xyz, cp[0].normal.xyz);
        const float3 p1 = project_tangent_plane(p_lin.xyz, cp[1].pos.xyz, cp[1].normal.xyz);
        const float3 p2 = project_tangent_plane(p_lin.xyz, cp[2].pos.xyz, cp[2].normal.xyz);
        const float3 p3 = project_tangent_plane(p_lin.xyz, cp[3].pos.xyz, cp[3].normal.xyz);
        const float3 p_phong = w0 * p0 + w1 * p1 + w2 * p2 + w3 * p3;
        pos = float4(mix(p_lin.xyz, p_phong, clamp(params.phong_alpha, 0.0f, 1.0f)), p_lin.w);
      } else {
        pos = p_lin;
      }
    }
  } else {
    // Line patch (u in [0..1]).
    const float u = dom.x;
    const float iu = 1.0f - u;
    if (params.eval_mode == kTessEvalBezier && cp_count >= 4u) {
      const float4 b = cubic_bernstein(u);
      pos = b.x * cp[0].pos + b.y * cp[1].pos + b.z * cp[2].pos + b.w * cp[3].pos;
      normal = iu * cp[0].normal + u * cp[3].normal;
      uv = float4(u, 0.0f, 0.0f, 1.0f);
      color = iu * cp[0].color + u * cp[3].color;
    } else if (params.eval_mode == kTessEvalBezier && cp_count == 3u) {
      pos = (iu * iu) * cp[0].pos + (2.0f * iu * u) * cp[1].pos + (u * u) * cp[2].pos;
      normal = iu * cp[0].normal + u * cp[2].normal;
      uv = float4(u, 0.0f, 0.0f, 1.0f);
      color = iu * cp[0].color + u * cp[2].color;
    } else {
      pos = iu * cp[0].pos + u * cp[1].pos;
      normal = iu * cp[0].normal + u * cp[1].normal;
      uv = iu * cp[0].uv + u * cp[1].uv;
      color = iu * cp[0].color + u * cp[1].color;
    }
  }

  // Optional Xenos translated domain-shader transform hook (float_consts[0..3] = MVP rows,
  // float_consts[4].x = normal displacement scale).
  if (params.eval_mode == kTessEvalXenosHook) {
    const float disp = float_consts[4].x;
    if (fabs(disp) > 1e-6f) {
      const float nlen_sq = dot(normal.xyz, normal.xyz);
      const float3 nunit =
          (nlen_sq > 1e-8f) ? (normal.xyz * rsqrt(nlen_sq)) : float3(0.0f, 0.0f, 1.0f);
      pos.xyz += nunit * disp;
    }
    const float4 r0 = float_consts[0];
    const float4 r1 = float_consts[1];
    const float4 r2 = float_consts[2];
    const float4 r3 = float_consts[3];
    if (dot(r0, r0) + dot(r1, r1) + dot(r2, r2) + dot(r3, r3) > 1e-8f) {
      pos = float4(dot(r0, pos), dot(r1, pos), dot(r2, pos), dot(r3, pos));
    }
  }

  PrimMeshVertexOut out;
  out.position = pos;
  out.interp0 = color;
  out.interp1 =
      ((params.flags & kTessFlagHasUvAttr) != 0u) ? uv : float4(dom.x, dom.y, dom.z, 1.0f);
  out.interp2 = normal;
  out.interp3 = float4(dom.x, dom.y, dom.z, float(patch_idx));
  return out;
}

// =============================================================================
// Object Shader: Compute Tessellation Factors, Control Points & Mesh Grid Size
// =============================================================================

[[object]] void tess_patch_object(constant TessPatchParams& params [[buffer(0)]],
                                  device const uint* guest_ram [[buffer(1)]],
                                  object_data TessPatchObjectPayload& payload [[payload]],
                                  mesh_grid_properties out_grid,
                                  uint patch_id [[threadgroup_position_in_grid]],
                                  uint tid [[thread_position_in_threadgroup]]) {
  if (patch_id >= params.patch_count) {
    if (tid == 0u) {
      payload.total_mesh_tgs = 0u;
      out_grid.set_threadgroups_per_grid(uint3(0u, 1u, 1u));
    }
    return;
  }

  const uint cp_count = clamp((params.control_points_per_patch != 0u)
                                  ? params.control_points_per_patch
                                  : default_cp_count(params.patch_topology, params.eval_mode),
                              1u, 16u);

  if (tid < cp_count) {
    const uint stream_pos = patch_id * cp_count + tid;
    uint vidx = stream_pos;
    if ((params.flags & kTessFlagIndexed) != 0u) {
      const uint raw_idx =
          ((params.flags & kTessFlagIndex32) != 0u)
              ? read_guest_u32_const(guest_ram, params.index_base_bytes + stream_pos * 4u,
                                     params.index_endian)
              : read_guest_u16_const(guest_ram, params.index_base_bytes + stream_pos * 2u,
                                     params.index_endian);
      vidx = uint(max(0, int(raw_idx) + params.base_vertex));
    } else {
      vidx = uint(max(0, int(stream_pos) + params.base_vertex));
    }
    payload.cp_indices[tid] = vidx;
  } else if (tid < 16u) {
    payload.cp_indices[tid] = 0u;
  }

  threadgroup_barrier(mem_flags::mem_none);

  if (tid == 0u) {
    float4 raw_edges = float4(params.uniform_tess_level);
    float raw_in_u = params.uniform_tess_level;
    float raw_in_v = params.uniform_tess_level;

    if (params.tess_mode == kTessModeAdaptive) {
      if ((params.flags & kTessFlagAdaptiveGuestFactors) != 0u) {
        // Per-patch adaptive factors packed as 6 floats (24 bytes) in guest RAM:
        // [edge0, edge1, edge2, edge3, inside_u, inside_v].
        const uint fbase = params.adaptive_factors_base_bytes + patch_id * 24u;
        raw_edges = read_guest_f32x4_const(guest_ram, fbase, params.adaptive_factors_endian);
        raw_in_u = as_type<float>(
            read_guest_u32_const(guest_ram, fbase + 16u, params.adaptive_factors_endian));
        raw_in_v = as_type<float>(
            read_guest_u32_const(guest_ram, fbase + 20u, params.adaptive_factors_endian));
      } else {
        raw_edges = params.edge_factors;
        raw_in_u = params.inside_factor_u;
        raw_in_v = params.inside_factor_v;
      }
    }

    const float4 ce =
        float4(clamp_tess_factor(raw_edges.x, params.min_tess_level, params.max_tess_level),
               clamp_tess_factor(raw_edges.y, params.min_tess_level, params.max_tess_level),
               clamp_tess_factor(raw_edges.z, params.min_tess_level, params.max_tess_level),
               clamp_tess_factor(raw_edges.w, params.min_tess_level, params.max_tess_level));
    const float ci_u = clamp_tess_factor(raw_in_u, params.min_tess_level, params.max_tess_level);
    const float ci_v = clamp_tess_factor(raw_in_v, params.min_tess_level, params.max_tess_level);

    const uint4 es = uint4(
        factor_to_segments(ce.x, params.tess_mode), factor_to_segments(ce.y, params.tess_mode),
        factor_to_segments(ce.z, params.tess_mode), factor_to_segments(ce.w, params.tess_mode));
    const uint in_u = factor_to_segments(ci_u, params.tess_mode);
    const uint in_v = factor_to_segments(ci_v, params.tess_mode);

    uint mismatched = 0u;
    uint tiles_u = 1u;
    uint tiles_v = 1u;
    uint interior_tgs = 0u;
    uint total_tgs = 1u;

    if (params.patch_topology == kTessTopoQuad) {
      const bool uniform_quad =
          (es.x == es.z) && (es.y == es.w) && (in_u == es.x) && (in_v == es.y);
      if (uniform_quad) {
        mismatched = 0u;
        tiles_u = (in_u + kTessTileSize - 1u) / kTessTileSize;
        tiles_v = (in_v + kTessTileSize - 1u) / kTessTileSize;
        interior_tgs = tiles_u * tiles_v;
        total_tgs = interior_tgs;
      } else {
        mismatched = 1u;
        if (in_u <= 1u || in_v <= 1u) {
          tiles_u = 0u;
          tiles_v = 0u;
          interior_tgs = 0u;
          total_tgs = 1u;  // Center-fanned adaptive quad
        } else {
          const uint inner_quads_u = (in_u > 2u) ? (in_u - 2u) : 0u;
          const uint inner_quads_v = (in_v > 2u) ? (in_v - 2u) : 0u;
          tiles_u =
              (inner_quads_u > 0u) ? ((inner_quads_u + kTessTileSize - 1u) / kTessTileSize) : 0u;
          tiles_v =
              (inner_quads_v > 0u) ? ((inner_quads_v + kTessTileSize - 1u) / kTessTileSize) : 0u;
          interior_tgs = tiles_u * tiles_v;
          total_tgs = interior_tgs + 4u;  // 4 watertight border-strip zippers
        }
      }
    } else if (params.patch_topology == kTessTopoTriangle) {
      const bool uniform_tri = (es.x == es.y) && (es.y == es.z) && (in_u == es.x);
      if (uniform_tri) {
        mismatched = 0u;
        tiles_u = (in_u + kTessTileSize - 1u) / kTessTileSize;
        tiles_v = 1u;
        interior_tgs = tiles_u;
        total_tgs = interior_tgs;
      } else {
        mismatched = 1u;
        if (in_u <= 2u) {
          tiles_u = 0u;
          tiles_v = 0u;
          interior_tgs = 0u;
          total_tgs = 1u;  // Center-fanned adaptive triangle
        } else {
          const uint m = in_u - 3u;
          tiles_u = (m > 0u) ? ((m + kTessTileSize - 1u) / kTessTileSize) : 0u;
          tiles_v = 1u;
          interior_tgs = tiles_u;
          total_tgs = interior_tgs + 3u;  // 3 watertight border-strip zippers
        }
      }
    } else {
      // Line patch: 1 mesh threadgroup emits up to 16 segments.
      mismatched = 0u;
      tiles_u = 1u;
      tiles_v = 1u;
      interior_tgs = 1u;
      total_tgs = 1u;
    }

    payload.patch_index = patch_id;
    payload.patch_topology = params.patch_topology;
    payload.tess_mode = params.tess_mode;
    payload.is_adaptive_mismatched = mismatched;
    payload.edge_segs = es;
    payload.inside_seg_u = in_u;
    payload.inside_seg_v = in_v;
    payload.tiles_u = tiles_u;
    payload.tiles_v = tiles_v;
)XELLO_MSL";

constexpr std::string_view k_embedded_tess_patch_msl_part2 = R"XELLO_MSL(
    payload.clamped_edge_factors = ce;
    payload.clamped_inside_u = ci_u;
    payload.clamped_inside_v = ci_v;
    payload.cp_count = cp_count;
    payload.interior_tg_count = interior_tgs;
    payload.total_mesh_tgs = total_tgs;
    payload.reserved_0 = 0u;
    payload.reserved_1 = 0u;
    payload.reserved_2 = 0u;

    out_grid.set_threadgroups_per_grid(uint3(total_tgs, 1u, 1u));
  }
}

// =============================================================================
// Mesh Shader (Triangles & Quads): Domain Evaluation + Tiled / Adaptive Emission
// =============================================================================

[[mesh]] void tess_patch_tri_mesh(constant TessPatchParams& params [[buffer(0)]],
                                  device const uint* guest_ram [[buffer(1)]],
                                  constant float4* float_consts [[buffer(2)]],
                                  const object_data TessPatchObjectPayload& payload [[payload]],
                                  TessTriMeshType out_mesh,
                                  uint mesh_tg_id [[threadgroup_position_in_grid]],
                                  uint tid [[thread_position_in_threadgroup]]) {
  threadgroup TessControlPoint tg_cp[16];
  if (tid < payload.cp_count) {
    tg_cp[tid] = load_control_point_const(params, guest_ram, payload.cp_indices[tid]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (mesh_tg_id >= payload.total_mesh_tgs) {
    if (tid == 0u) {
      out_mesh.set_primitive_count(0u);
    }
    return;
  }

  // ---------------------------------------------------------------------------
  // Case 1: Quad Patch (Uniform Tiled OR Adaptive Interior + 4 Border Zippers)
  // ---------------------------------------------------------------------------
  if (payload.patch_topology == kTessTopoQuad) {
    if (payload.is_adaptive_mismatched == 0u) {
      const uint tile_x = mesh_tg_id % payload.tiles_u;
      const uint tile_y = mesh_tg_id / payload.tiles_u;
      const uint u0 = tile_x * kTessTileSize;
      const uint v0 = tile_y * kTessTileSize;
      const uint q_u = min(kTessTileSize, payload.inside_seg_u - u0);
      const uint q_v = min(kTessTileSize, payload.inside_seg_v - v0);
      const uint v_w = q_u + 1u;
      const uint v_h = q_v + 1u;
      const uint v_count = v_w * v_h;
      const uint p_count = q_u * q_v * 2u;

      if (tid == 0u) {
        out_mesh.set_primitive_count(p_count);
      }

      for (uint vi = tid; vi < v_count; vi += 64u) {
        const uint lu = vi % v_w;
        const uint lv = vi / v_w;
        const float u = eval_tess_coord(u0 + lu, payload.inside_seg_u, payload.clamped_inside_u,
                                        payload.tess_mode);
        const float v = eval_tess_coord(v0 + lv, payload.inside_seg_v, payload.clamped_inside_v,
                                        payload.tess_mode);
        out_mesh.set_vertex(
            vi, evaluate_domain_vertex(params, float_consts, &tg_cp[0], payload.cp_count,
                                       kTessTopoQuad, payload.patch_index, float3(u, v, 0.0f)));
      }

      for (uint qi = tid; qi < q_u * q_v; qi += 64u) {
        const uint lu = qi % q_u;
        const uint lv = qi / q_u;
        const uint i00 = lv * v_w + lu;
        const uint i10 = i00 + 1u;
        const uint i01 = i00 + v_w;
        const uint i11 = i01 + 1u;
        const uint base_i = qi * 6u;
        out_mesh.set_index(base_i + 0u, i00);
        out_mesh.set_index(base_i + 1u, i10);
        out_mesh.set_index(base_i + 2u, i11);
        out_mesh.set_index(base_i + 3u, i00);
        out_mesh.set_index(base_i + 4u, i11);
        out_mesh.set_index(base_i + 5u, i01);
      }
      return;
    }

    // Adaptive Quad: Center-fan when inside_u <= 1 || inside_v <= 1
    if (payload.inside_seg_u <= 1u || payload.inside_seg_v <= 1u) {
      const uint n0 = payload.edge_segs.x;  // bottom v=0
      const uint n1 = payload.edge_segs.y;  // right  u=1
      const uint n2 = payload.edge_segs.z;  // top    v=1
      const uint n3 = payload.edge_segs.w;  // left   u=0
      const uint ring_verts = n0 + n1 + n2 + n3;
      const uint total_verts = ring_verts + 1u;  // vertex 0 = center (0.5, 0.5)
      if (tid == 0u) {
        out_mesh.set_primitive_count(ring_verts);
      }
      for (uint vi = tid; vi < total_verts; vi += 64u) {
        float2 uv = float2(0.5f, 0.5f);
        if (vi > 0u) {
          const uint r = vi - 1u;
          if (r < n0) {
            uv = float2(eval_tess_coord(r, n0, payload.clamped_edge_factors.x, payload.tess_mode),
                        0.0f);
          } else if (r < n0 + n1) {
            uv = float2(1.0f, eval_tess_coord(r - n0, n1, payload.clamped_edge_factors.y,
                                              payload.tess_mode));
          } else if (r < n0 + n1 + n2) {
            uv = float2(1.0f - eval_tess_coord(r - n0 - n1, n2, payload.clamped_edge_factors.z,
                                               payload.tess_mode),
                        1.0f);
          } else {
            uv = float2(0.0f,
                        1.0f - eval_tess_coord(r - n0 - n1 - n2, n3, payload.clamped_edge_factors.w,
                                               payload.tess_mode));
          }
        }
        out_mesh.set_vertex(vi, evaluate_domain_vertex(
                                    params, float_consts, &tg_cp[0], payload.cp_count,
                                    kTessTopoQuad, payload.patch_index, float3(uv.x, uv.y, 0.0f)));
      }
      for (uint pi = tid; pi < ring_verts; pi += 64u) {
        const uint a = 1u + pi;
        const uint b = 1u + ((pi + 1u) % ring_verts);
        out_mesh.set_index(pi * 3u + 0u, 0u);
        out_mesh.set_index(pi * 3u + 1u, a);
        out_mesh.set_index(pi * 3u + 2u, b);
      }
      return;
    }

    // Adaptive Quad: Interior tiles (mesh_tg_id < interior_tg_count)
    if (mesh_tg_id < payload.interior_tg_count) {
      const uint tile_x = mesh_tg_id % payload.tiles_u;
      const uint tile_y = mesh_tg_id / payload.tiles_u;
      const uint inner_quads_u = payload.inside_seg_u - 2u;
      const uint inner_quads_v = payload.inside_seg_v - 2u;
      const uint u0 = tile_x * kTessTileSize;
      const uint v0 = tile_y * kTessTileSize;
      const uint q_u = min(kTessTileSize, inner_quads_u - u0);
      const uint q_v = min(kTessTileSize, inner_quads_v - v0);
      const uint v_w = q_u + 1u;
      const uint v_h = q_v + 1u;
      const uint v_count = v_w * v_h;
      const uint p_count = q_u * q_v * 2u;

      if (tid == 0u) {
        out_mesh.set_primitive_count(p_count);
      }

      for (uint vi = tid; vi < v_count; vi += 64u) {
        const uint lu = vi % v_w;
        const uint lv = vi / v_w;
        const float u = eval_tess_coord(1u + u0 + lu, payload.inside_seg_u,
                                        payload.clamped_inside_u, payload.tess_mode);
        const float v = eval_tess_coord(1u + v0 + lv, payload.inside_seg_v,
                                        payload.clamped_inside_v, payload.tess_mode);
        out_mesh.set_vertex(
            vi, evaluate_domain_vertex(params, float_consts, &tg_cp[0], payload.cp_count,
                                       kTessTopoQuad, payload.patch_index, float3(u, v, 0.0f)));
      }

      for (uint qi = tid; qi < q_u * q_v; qi += 64u) {
        const uint lu = qi % q_u;
        const uint lv = qi / q_u;
        const uint i00 = lv * v_w + lu;
        const uint i10 = i00 + 1u;
        const uint i01 = i00 + v_w;
        const uint i11 = i01 + 1u;
        const uint base_i = qi * 6u;
        out_mesh.set_index(base_i + 0u, i00);
        out_mesh.set_index(base_i + 1u, i10);
        out_mesh.set_index(base_i + 2u, i11);
        out_mesh.set_index(base_i + 3u, i00);
        out_mesh.set_index(base_i + 4u, i11);
        out_mesh.set_index(base_i + 5u, i01);
      }
      return;
    }

    // Adaptive Quad: 4 watertight border-strip zippers (side 0=bottom, 1=right, 2=top, 3=left)
    const uint side = mesh_tg_id - payload.interior_tg_count;
    const uint n_outer = payload.edge_segs[side];
    const float f_outer = payload.clamped_edge_factors[side];
    const uint m_inner =
        ((side & 1u) == 0u) ? (payload.inside_seg_u - 2u) : (payload.inside_seg_v - 2u);
    const uint v_count = (n_outer + 1u) + (m_inner + 1u);
    const uint p_count = n_outer + m_inner;

    if (tid == 0u) {
      out_mesh.set_primitive_count(p_count);
    }

    const float u_in_lo =
        eval_tess_coord(1u, payload.inside_seg_u, payload.clamped_inside_u, payload.tess_mode);
    const float u_in_hi = eval_tess_coord(payload.inside_seg_u - 1u, payload.inside_seg_u,
                                          payload.clamped_inside_u, payload.tess_mode);
    const float v_in_lo =
        eval_tess_coord(1u, payload.inside_seg_v, payload.clamped_inside_v, payload.tess_mode);
    const float v_in_hi = eval_tess_coord(payload.inside_seg_v - 1u, payload.inside_seg_v,
                                          payload.clamped_inside_v, payload.tess_mode);

    for (uint vi = tid; vi < v_count; vi += 64u) {
      float2 uv = float2(0.0f);
      if (vi <= n_outer) {
        const float t = eval_tess_coord(vi, n_outer, f_outer, payload.tess_mode);
        if (side == 0u) {
          uv = float2(t, 0.0f);
        } else if (side == 1u) {
          uv = float2(1.0f, t);
        } else if (side == 2u) {
          uv = float2(1.0f - t, 1.0f);
        } else {
          uv = float2(0.0f, 1.0f - t);
        }
      } else {
        const uint k = vi - (n_outer + 1u);
        if (side == 0u) {
          uv = float2(eval_tess_coord(1u + k, payload.inside_seg_u, payload.clamped_inside_u,
                                      payload.tess_mode),
                      v_in_lo);
        } else if (side == 1u) {
          uv = float2(u_in_hi, eval_tess_coord(1u + k, payload.inside_seg_v,
                                               payload.clamped_inside_v, payload.tess_mode));
        } else if (side == 2u) {
          uv = float2(eval_tess_coord(payload.inside_seg_u - 1u - k, payload.inside_seg_u,
                                      payload.clamped_inside_u, payload.tess_mode),
                      v_in_hi);
        } else {
          uv = float2(u_in_lo, eval_tess_coord(payload.inside_seg_v - 1u - k, payload.inside_seg_v,
                                               payload.clamped_inside_v, payload.tess_mode));
        }
      }
      out_mesh.set_vertex(
          vi, evaluate_domain_vertex(params, float_consts, &tg_cp[0], payload.cp_count,
                                     kTessTopoQuad, payload.patch_index, float3(uv.x, uv.y, 0.0f)));
    }

    if (tid == 0u) {
      const uint inner_base = n_outer + 1u;
      uint oi = 0u;
      uint ii = 0u;
      uint pi = 0u;
      while (oi < n_outer || ii < m_inner) {
        const bool step_outer =
            (ii >= m_inner) ||
            (oi < n_outer && ((oi + 1u) * (m_inner + 1u) <= (ii + 1u) * (n_outer + 1u)));
        if (step_outer) {
          out_mesh.set_index(pi * 3u + 0u, oi);
          out_mesh.set_index(pi * 3u + 1u, oi + 1u);
          out_mesh.set_index(pi * 3u + 2u, inner_base + ii);
          ++oi;
        } else {
          out_mesh.set_index(pi * 3u + 0u, oi);
          out_mesh.set_index(pi * 3u + 1u, inner_base + ii + 1u);
          out_mesh.set_index(pi * 3u + 2u, inner_base + ii);
          ++ii;
        }
        ++pi;
      }
    }
    return;
  }

  // ---------------------------------------------------------------------------
  // Case 2: Triangle Patch (Uniform Row-Bands OR Adaptive Inner + 3 Zippers)
  // ---------------------------------------------------------------------------
  const bool emit_tri_band = (payload.is_adaptive_mismatched == 0u) ||
                             (payload.inside_seg_u >= 3u && mesh_tg_id < payload.interior_tg_count);

  if (emit_tri_band) {
    const bool is_uniform = (payload.is_adaptive_mismatched == 0u);
    const uint n_order = is_uniform ? payload.inside_seg_u : (payload.inside_seg_u - 3u);
    const float band_factor = is_uniform ? payload.clamped_inside_u : float(n_order);
    const uint band_mode = is_uniform ? payload.tess_mode : kTessModeDiscrete;
    const float inv_ni = 1.0f / float(max(payload.inside_seg_u, 1u));
    const float major = 1.0f - 2.0f * inv_ni;
    const float3 corner_a = is_uniform ? float3(1.0f, 0.0f, 0.0f) : float3(major, inv_ni, inv_ni);
    const float3 corner_b = is_uniform ? float3(0.0f, 1.0f, 0.0f) : float3(inv_ni, major, inv_ni);
    const float3 corner_c = is_uniform ? float3(0.0f, 0.0f, 1.0f) : float3(inv_ni, inv_ni, major);

    const uint row_start = mesh_tg_id * kTessTileSize;
    const uint row_end = min(n_order, row_start + kTessTileSize);
    const uint num_rows = row_end - row_start;
    uint row_offsets[10];
    uint v_total = 0u;
    for (uint r = 0u; r <= num_rows; ++r) {
      row_offsets[r] = v_total;
      v_total += (n_order - (row_start + r) + 1u);
    }
    uint p_total = 0u;
    for (uint r = 0u; r < num_rows; ++r) {
      const uint k = n_order - (row_start + r);
      p_total += (2u * k - 1u);
    }

    if (tid == 0u) {
      out_mesh.set_primitive_count(p_total);
    }

    for (uint vi = tid; vi < v_total; vi += 64u) {
      uint lr = 0u;
      while (lr < num_rows && vi >= row_offsets[lr + 1u]) {
        ++lr;
      }
      const uint r = row_start + lr;
      const uint c = vi - row_offsets[lr];
      const uint a_idx = (n_order >= (r + c)) ? (n_order - r - c) : 0u;
      const float w_raw = eval_tess_coord(r, n_order, band_factor, band_mode);
      const float v_raw = eval_tess_coord(c, n_order, band_factor, band_mode);
      const float u_raw = eval_tess_coord(a_idx, n_order, band_factor, band_mode);
      const float sum = max(u_raw + v_raw + w_raw, 1e-6f);
      const float3 dom =
          (u_raw / sum) * corner_a + (v_raw / sum) * corner_b + (w_raw / sum) * corner_c;
      out_mesh.set_vertex(vi,
                          evaluate_domain_vertex(params, float_consts, &tg_cp[0], payload.cp_count,
                                                 kTessTopoTriangle, payload.patch_index, dom));
    }

    if (tid == 0u) {
      uint pi = 0u;
      for (uint lr = 0u; lr < num_rows; ++lr) {
        const uint r = row_start + lr;
        const uint k = n_order - r;
        const uint cur_row = row_offsets[lr];
        const uint nxt_row = row_offsets[lr + 1u];
        for (uint c = 0u; c < k; ++c) {
          out_mesh.set_index(pi * 3u + 0u, cur_row + c);
          out_mesh.set_index(pi * 3u + 1u, cur_row + c + 1u);
          out_mesh.set_index(pi * 3u + 2u, nxt_row + c);
          ++pi;
          if (c + 1u < k) {
            out_mesh.set_index(pi * 3u + 0u, cur_row + c + 1u);
            out_mesh.set_index(pi * 3u + 1u, nxt_row + c + 1u);
            out_mesh.set_index(pi * 3u + 2u, nxt_row + c);
            ++pi;
          }
        }
      }
    }
    return;
  }

  // Adaptive Triangle: Center-fan when inside_seg_u <= 2
  if (payload.inside_seg_u <= 2u) {
    const uint n0 = payload.edge_segs.x;  // A -> B
    const uint n1 = payload.edge_segs.y;  // B -> C
    const uint n2 = payload.edge_segs.z;  // C -> A
    const uint ring_verts = n0 + n1 + n2;
    const uint total_verts = ring_verts + 1u;
    if (tid == 0u) {
      out_mesh.set_primitive_count(ring_verts);
    }
    for (uint vi = tid; vi < total_verts; vi += 64u) {
      float3 dom = float3(1.0f / 3.0f);
      if (vi > 0u) {
        const uint r = vi - 1u;
        if (r < n0) {
          const float t = eval_tess_coord(r, n0, payload.clamped_edge_factors.x, payload.tess_mode);
          dom = float3(1.0f - t, t, 0.0f);
        } else if (r < n0 + n1) {
          const float t =
              eval_tess_coord(r - n0, n1, payload.clamped_edge_factors.y, payload.tess_mode);
          dom = float3(0.0f, 1.0f - t, t);
        } else {
          const float t =
              eval_tess_coord(r - n0 - n1, n2, payload.clamped_edge_factors.z, payload.tess_mode);
          dom = float3(t, 0.0f, 1.0f - t);
        }
      }
      out_mesh.set_vertex(vi,
                          evaluate_domain_vertex(params, float_consts, &tg_cp[0], payload.cp_count,
                                                 kTessTopoTriangle, payload.patch_index, dom));
    }
    for (uint pi = tid; pi < ring_verts; pi += 64u) {
      const uint a = 1u + pi;
      const uint b = 1u + ((pi + 1u) % ring_verts);
      out_mesh.set_index(pi * 3u + 0u, 0u);
      out_mesh.set_index(pi * 3u + 1u, a);
      out_mesh.set_index(pi * 3u + 2u, b);
    }
    return;
  }

  // Adaptive Triangle: 3 watertight border-strip zippers (edge 0: A->B, 1: B->C, 2: C->A)
  const float inv_ni = 1.0f / float(payload.inside_seg_u);
  const float major = 1.0f - 2.0f * inv_ni;
  const float3 in_a = float3(major, inv_ni, inv_ni);
  const float3 in_b = float3(inv_ni, major, inv_ni);
  const float3 in_c = float3(inv_ni, inv_ni, major);
  const uint m_inner = payload.inside_seg_u - 3u;
  const uint side = mesh_tg_id - payload.interior_tg_count;
  const uint n_outer = payload.edge_segs[side];
  const float f_outer = payload.clamped_edge_factors[side];
  const uint v_count = (n_outer + 1u) + (m_inner + 1u);
  const uint p_count = n_outer + m_inner;

  if (tid == 0u) {
    out_mesh.set_primitive_count(p_count);
  }

  float3 out_s = float3(1.0f, 0.0f, 0.0f);
  float3 out_e = float3(0.0f, 1.0f, 0.0f);
  float3 in_s = in_a;
  float3 in_e = in_b;
  if (side == 1u) {
    out_s = float3(0.0f, 1.0f, 0.0f);
    out_e = float3(0.0f, 0.0f, 1.0f);
    in_s = in_b;
    in_e = in_c;
  } else if (side == 2u) {
    out_s = float3(0.0f, 0.0f, 1.0f);
    out_e = float3(1.0f, 0.0f, 0.0f);
    in_s = in_c;
    in_e = in_a;
  }

  for (uint vi = tid; vi < v_count; vi += 64u) {
    float3 dom;
    if (vi <= n_outer) {
      const float t = eval_tess_coord(vi, n_outer, f_outer, payload.tess_mode);
      dom = mix(out_s, out_e, t);
    } else {
      const uint k = vi - (n_outer + 1u);
      const float t = (m_inner > 0u) ? (float(k) / float(m_inner)) : 0.0f;
      dom = mix(in_s, in_e, t);
    }
    out_mesh.set_vertex(vi,
                        evaluate_domain_vertex(params, float_consts, &tg_cp[0], payload.cp_count,
                                               kTessTopoTriangle, payload.patch_index, dom));
  }

  if (tid == 0u) {
    const uint inner_base = n_outer + 1u;
    uint oi = 0u;
    uint ii = 0u;
    uint pi = 0u;
    while (oi < n_outer || ii < m_inner) {
      const bool step_outer =
          (ii >= m_inner) ||
          (oi < n_outer && ((oi + 1u) * (m_inner + 1u) <= (ii + 1u) * (n_outer + 1u)));
      if (step_outer) {
        out_mesh.set_index(pi * 3u + 0u, oi);
        out_mesh.set_index(pi * 3u + 1u, oi + 1u);
        out_mesh.set_index(pi * 3u + 2u, inner_base + ii);
        ++oi;
      } else {
        out_mesh.set_index(pi * 3u + 0u, oi);
        out_mesh.set_index(pi * 3u + 1u, inner_base + ii + 1u);
        out_mesh.set_index(pi * 3u + 2u, inner_base + ii);
        ++ii;
      }
      ++pi;
    }
  }
}

// =============================================================================
// Mesh Shader (Lines): kLinePatch Tessellation
// =============================================================================

[[mesh]] void tess_patch_line_mesh(constant TessPatchParams& params [[buffer(0)]],
                                   device const uint* guest_ram [[buffer(1)]],
                                   constant float4* float_consts [[buffer(2)]],
                                   const object_data TessPatchObjectPayload& payload [[payload]],
                                   TessLineMeshType out_mesh,
                                   uint mesh_tg_id [[threadgroup_position_in_grid]],
                                   uint tid [[thread_position_in_threadgroup]]) {
  threadgroup TessControlPoint tg_cp[16];
  if (tid < payload.cp_count) {
    tg_cp[tid] = load_control_point_const(params, guest_ram, payload.cp_indices[tid]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (mesh_tg_id >= payload.total_mesh_tgs) {
    if (tid == 0u) {
      out_mesh.set_primitive_count(0u);
    }
    return;
  }

  const uint segs = clamp(payload.edge_segs.x, 1u, kTessMaxLevel);
  const uint v_count = segs + 1u;

  if (tid == 0u) {
    out_mesh.set_primitive_count(segs);
  }

  for (uint vi = tid; vi < v_count; vi += 64u) {
    const float u = eval_tess_coord(vi, segs, payload.clamped_edge_factors.x, payload.tess_mode);
    out_mesh.set_vertex(
        vi, evaluate_domain_vertex(params, float_consts, &tg_cp[0], payload.cp_count, kTessTopoLine,
                                   payload.patch_index, float3(u, 0.0f, 0.0f)));
  }

  for (uint si = tid; si < segs; si += 64u) {
    out_mesh.set_index(si * 2u + 0u, si);
    out_mesh.set_index(si * 2u + 1u, si + 1u);
  }
}

// =============================================================================
// Built-In Fragment Shader
// =============================================================================

fragment float4 tess_patch_fragment(PrimMeshVertexOut in [[stage_in]],
                                    constant TessPatchParams& params [[buffer(0)]]) {
  if ((params.flags & kTessFlagVisualizeDomainUv) != 0u) {
    return float4(saturate(in.interp3.xyz), 1.0f);
  }
  return in.interp0;
}

// =============================================================================
// Unified MTL4ComputeCommandEncoder Fallback: Tessellation + Memexport
// =============================================================================
// Dispatched when Xenos hardware tessellation pairs with rasterization-disabled
// memexport: evaluates tessellated vertices and writes endian-swapped records
// directly into zero-copy 512 MiB UMA guestRAMBuffer.

kernel void tess_memexport_kernel(constant TessPatchParams& params [[buffer(0)]],
                                  device uint* guest_ram [[buffer(1)]],
                                  constant float4* float_consts [[buffer(2)]],
                                  uint2 gid [[thread_position_in_grid]]) {
  const uint local_vtx = gid.x;
  const uint patch_id = gid.y;
  if (patch_id >= params.patch_count) {
    return;
  }

  float raw_u =
      (params.tess_mode == kTessModeAdaptive) ? params.inside_factor_u : params.uniform_tess_level;
  float raw_v =
      (params.tess_mode == kTessModeAdaptive) ? params.inside_factor_v : params.uniform_tess_level;
  if (params.tess_mode == kTessModeAdaptive) {
    if ((params.flags & kTessFlagAdaptiveGuestFactors) != 0u) {
      const uint fbase = params.adaptive_factors_base_bytes + patch_id * 24u;
      if (params.patch_topology == kTessTopoLine) {
        raw_u =
            as_type<float>(read_guest_u32_rw(guest_ram, fbase + 0u, params.adaptive_factors_endian));
        raw_v = raw_u;
      } else {
        raw_u = as_type<float>(
            read_guest_u32_rw(guest_ram, fbase + 16u, params.adaptive_factors_endian));
        raw_v = as_type<float>(
            read_guest_u32_rw(guest_ram, fbase + 20u, params.adaptive_factors_endian));
      }
    } else if (params.patch_topology == kTessTopoLine) {
      raw_u = params.edge_factors.x;
      raw_v = raw_u;
    }
  }
  const float cu = clamp_tess_factor(raw_u, params.min_tess_level, params.max_tess_level);
  const float cv = clamp_tess_factor(raw_v, params.min_tess_level, params.max_tess_level);
  const uint nu = factor_to_segments(cu, params.tess_mode);
  const uint nv = factor_to_segments(cv, params.tess_mode);

  uint verts_per_patch = 0u;
  float3 dom = float3(0.0f);

  if (params.patch_topology == kTessTopoTriangle) {
    verts_per_patch = ((nu + 1u) * (nu + 2u)) / 2u;
    if (local_vtx >= verts_per_patch) {
      return;
    }
    // Recover triangular (row, col) from linear vertex index.
    uint row = 0u;
    uint rem = local_vtx;
    while (row <= nu && rem >= (nu - row + 1u)) {
      rem -= (nu - row + 1u);
      ++row;
    }
    const uint col = rem;
    const uint a_idx = (nu >= (row + col)) ? (nu - row - col) : 0u;
    const float w_raw = eval_tess_coord(row, nu, cu, params.tess_mode);
    const float v_raw = eval_tess_coord(col, nu, cu, params.tess_mode);
    const float u_raw = eval_tess_coord(a_idx, nu, cu, params.tess_mode);
    const float sum = max(u_raw + v_raw + w_raw, 1e-6f);
    dom = float3(u_raw / sum, v_raw / sum, w_raw / sum);
  } else if (params.patch_topology == kTessTopoQuad) {
    verts_per_patch = (nu + 1u) * (nv + 1u);
    if (local_vtx >= verts_per_patch) {
      return;
    }
    const uint iu = local_vtx % (nu + 1u);
    const uint iv = local_vtx / (nu + 1u);
    dom = float3(eval_tess_coord(iu, nu, cu, params.tess_mode),
                 eval_tess_coord(iv, nv, cv, params.tess_mode), 0.0f);
  } else {
    verts_per_patch = nu + 1u;
    if (local_vtx >= verts_per_patch) {
      return;
    }
    dom = float3(eval_tess_coord(local_vtx, nu, cu, params.tess_mode), 0.0f, 0.0f);
  }

  const uint global_out_vtx = patch_id * verts_per_patch + local_vtx;
  if (params.memexport_max_vertices != 0u && global_out_vtx >= params.memexport_max_vertices) {
    return;
  }

  const uint cp_count = clamp((params.control_points_per_patch != 0u)
                                  ? params.control_points_per_patch
                                  : default_cp_count(params.patch_topology, params.eval_mode),
                              1u, 16u);
  TessControlPoint cp[16];
  for (uint i = 0u; i < cp_count; ++i) {
    const uint stream_pos = patch_id * cp_count + i;
    uint vidx = stream_pos;
    if ((params.flags & kTessFlagIndexed) != 0u) {
      const uint raw_idx =
          ((params.flags & kTessFlagIndex32) != 0u)
              ? read_guest_u32_rw(guest_ram, params.index_base_bytes + stream_pos * 4u,
                                  params.index_endian)
              : read_guest_u16_rw(guest_ram, params.index_base_bytes + stream_pos * 2u,
                                  params.index_endian);
      vidx = uint(max(0, int(raw_idx) + params.base_vertex));
    } else {
      vidx = uint(max(0, int(stream_pos) + params.base_vertex));
    }
    cp[i] = load_control_point_rw(params, guest_ram, vidx);
  }

  const PrimMeshVertexOut evaluated = evaluate_domain_vertex(params, float_consts, &cp[0], cp_count,
                                                             params.patch_topology, patch_id, dom);

  const uint stride = max(params.memexport_stride_bytes, 16u);
  const uint dst_byte_off = params.memexport_base_bytes + global_out_vtx * stride;
  write_guest_f32x4(guest_ram, dst_byte_off, evaluated.position, params.memexport_endian);
  if (stride >= 32u) {
    write_guest_f32x4(guest_ram, dst_byte_off + 16u, evaluated.interp0, params.memexport_endian);
  }
  if (stride >= 48u) {
    write_guest_f32x4(guest_ram, dst_byte_off + 32u, evaluated.interp1, params.memexport_endian);
  }
  if (stride >= 64u) {
    write_guest_f32x4(guest_ram, dst_byte_off + 48u, evaluated.interp2, params.memexport_endian);
  }
}
)XELLO_MSL";
// clang-format on

[[nodiscard]] std::string MakeEmbeddedTessPatchMsl() {
  std::string out;
  out.reserve(k_embedded_tess_patch_msl_part1.size() + k_embedded_tess_patch_msl_part2.size());
  out.append(k_embedded_tess_patch_msl_part1);
  out.append(k_embedded_tess_patch_msl_part2);
  return out;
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

      ++stats.embedded_fallback_compilations;
      return lib;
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
          lib = rect_quad_library;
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
          lib = point_sprite_library;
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
          lib = tess_patch_library;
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
          lib = tess_patch_library;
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

    impl_->rect_quad_library = impl_->LoadOrCompilePrimitiveLibrary(
        "primitives/prim_rect_quad_mesh.metal",
        @[ @"prim_rect_quad_object", @"prim_rect_quad_mesh", @"prim_rect_quad_fragment" ],
        k_embedded_rect_quad_msl, @"Xello-PrimRectQuadMesh");
    if (impl_->rect_quad_library == nil) {
      Shutdown();
      return false;
    }

    impl_->point_sprite_library = impl_->LoadOrCompilePrimitiveLibrary(
        "primitives/prim_point_sprite_mesh.metal",
        @[ @"prim_point_sprite_object", @"prim_point_sprite_mesh", @"prim_point_sprite_fragment" ],
        k_embedded_point_sprite_msl, @"Xello-PrimPointSpriteMesh");
    if (impl_->point_sprite_library == nil) {
      Shutdown();
      return false;
    }

    const std::string embedded_tess = MakeEmbeddedTessPatchMsl();
    impl_->tess_patch_library = impl_->LoadOrCompilePrimitiveLibrary(
        "primitives/tess_patch_mesh.metal",
        @[
          @"tess_patch_object", @"tess_patch_tri_mesh", @"tess_patch_line_mesh",
          @"tess_patch_fragment", @"tess_memexport_kernel"
        ],
        embedded_tess, @"Xello-TessPatchMesh");
    if (impl_->tess_patch_library == nil) {
      Shutdown();
      return false;
    }

    // Build unified MTL4ComputeCommandEncoder tessellation + memexport PSO.
    MTL4LibraryFunctionDescriptor* comp_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
    comp_fn.library = impl_->tess_patch_library;
    comp_fn.name = @"tess_memexport_kernel";

    MTL4ComputePipelineDescriptor* compute_desc = [[MTL4ComputePipelineDescriptor alloc] init];
    compute_desc.label = @"Xello-ComputePSO-TessMemexport";
    compute_desc.computeFunctionDescriptor = comp_fn;

    impl_->tess_memexport_pso = [impl_->compiler newComputePipelineStateWithDescriptor:compute_desc
                                                                   compilerTaskOptions:nil
                                                                                 error:&error];
    if (impl_->tess_memexport_pso == nil) {
      const std::string err_str = (error != nil && error.localizedDescription != nil)
                                      ? std::string([error.localizedDescription UTF8String])
                                      : "unknown compute PSO error";
      impl_->SetError("MeshPipelineManager: tess_memexport_kernel PSO build failed: " + err_str);
      Shutdown();
      return false;
    }
    ++impl_->stats.compute_pso_compilations;

    impl_->initialized = true;

    if (config.prewarm_default_psos) {
      const MeshPipelineTargetDesc default_target{};
      (void)impl_->GetOrCreateMeshPso(MeshPipelineKind::kRectQuad, default_target);
      (void)impl_->GetOrCreateMeshPso(MeshPipelineKind::kPointSprite, default_target);
      (void)impl_->GetOrCreateMeshPso(MeshPipelineKind::kTessTriQuad, default_target);
      (void)impl_->GetOrCreateMeshPso(MeshPipelineKind::kTessLine, default_target);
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
    const BarrierRecord read_barrier = barrier_tracker->PlanReadBarrier(
        ResourceDomain::kGuestRam, GpuStage::kObject | GpuStage::kMesh);
    EmitBarrierOnEncoder(render_enc, read_barrier);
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
    const BarrierRecord read_barrier = barrier_tracker->PlanReadBarrier(
        ResourceDomain::kGuestRam, GpuStage::kObject | GpuStage::kMesh);
    EmitBarrierOnEncoder(render_enc, read_barrier);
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
    const BarrierRecord read_barrier = barrier_tracker->PlanReadBarrier(
        ResourceDomain::kGuestRam, GpuStage::kObject | GpuStage::kMesh);
    EmitBarrierOnEncoder(render_enc, read_barrier);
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
  if (!impl_->initialized || impl_->context == nullptr || !impl_->context->IsFrameActive() ||
      impl_->tess_memexport_pso == nil) {
    impl_->SetError("EncodeTessMemexportCompute: manager not initialized or no active frame");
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
    const BarrierRecord read_barrier =
        barrier_tracker->PlanReadBarrier(ResourceDomain::kGuestRam, GpuStage::kDispatch);
    EmitBarrierOnEncoder(comp_enc, read_barrier);
  }

  [impl_->compute_arg_table setAddress:static_cast<MTLGPUAddress>(params_slice.gpu_address)
                               atIndex:0];
  [impl_->compute_arg_table setAddress:impl_->ResolveGuestRamGpuAddress() atIndex:1];
  [impl_->compute_arg_table setAddress:float_consts_addr atIndex:2];

  [comp_enc setComputePipelineState:impl_->tess_memexport_pso];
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
        const BarrierRecord copy_barrier =
            tracker.PlanReadBarrier(ResourceDomain::kRenderTarget, GpuStage::kBlit);
        EmitBarrierOnEncoder(blit_enc, copy_barrier);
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
