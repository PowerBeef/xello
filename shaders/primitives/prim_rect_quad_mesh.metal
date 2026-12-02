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
  return uint(xenos_swap_u16(val, e));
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
