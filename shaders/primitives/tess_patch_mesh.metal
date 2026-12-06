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
  return uint(xenos_swap_u16(ushort((raw_word >> shift) & 0xFFFFu), e));
}

inline uint read_guest_u16_rw(device uint* guest_ram, uint byte_off, uint endian) {
  const uint e = endian & 3u;
  const uint raw_masked = byte_off & kGuestRamByteMask;
  const uint masked = (e == 2u || e == 3u) ? (raw_masked ^ 2u) : raw_masked;
  const uint raw_word = guest_ram[(masked >> 2u) & kGuestRamDwordMask];
  const uint shift = ((masked & 2u) != 0u) ? 16u : 0u;
  return uint(xenos_swap_u16(ushort((raw_word >> shift) & 0xFFFFu), e));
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
        raw_u = as_type<float>(
            read_guest_u32_rw(guest_ram, fbase + 0u, params.adaptive_factors_endian));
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
