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
