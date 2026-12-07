// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "msl4_emit_internal.h"

#include <cstddef>
#include <cstdint>
#include <format>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace xello::gpu::ucode::detail {

void EmitMeshCallableHelpers(std::ostringstream& out, bool emit_ucp) {
  out << "struct XelloMeshDrawParams {\n";
  out << "  uint primitive_kind;\n";
  out << "  uint flags;\n";
  out << "  uint index_base_bytes;\n";
  out << "  uint index_endian;\n";
  out << "  uint index_count;\n";
  out << "  uint primitive_count;\n";
  out << "  uint reset_index;\n";
  out << "  uint padding0;\n";
  out << "  float2 point_size_px;\n";
  out << "  float2 point_minmax_px;\n";
  out << "  float2 viewport_size_px;\n";
  out << "  uint2 padding1;\n";
  out << "};\n\n";

  out << "inline uint xenos_mesh_swap_u32(uint v, uint endian) {\n";
  out << "  const uint e = endian & 3u;\n";
  out << "  if (e == 2u) {\n";
  out << "    return ((v & 0x000000FFu) << 24u) | ((v & 0x0000FF00u) << 8u) |\n";
  out << "           ((v & 0x00FF0000u) >> 8u) | ((v & 0xFF000000u) >> 24u);\n";
  out << "  }\n";
  out << "  if (e == 1u) {\n";
  out << "    return ((v & 0x00FF00FFu) << 8u) | ((v & 0xFF00FF00u) >> 8u);\n";
  out << "  }\n";
  out << "  if (e == 3u) {\n";
  out << "    return (v << 16u) | (v >> 16u);\n";
  out << "  }\n";
  out << "  return v;\n";
  out << "}\n\n";

  out << "inline uint xenos_mesh_fetch_index(device const uint* ram,\n";
  out << "                                   device const uint* imm_indices,\n";
  out << "                                   constant XelloMeshDrawParams& mp,\n";
  out << "                                   uint elem_idx) {\n";
  out << "  const bool use_imm = (mp.flags & 8u) != 0u;\n";
  out << "  device const uint* src = use_imm ? imm_indices : ram;\n";
  out << "  if ((mp.flags & 2u) != 0u) {\n";
  out << "    const uint raw_off = mp.index_base_bytes + elem_idx * 4u;\n";
  out << "    const uint byte_off = use_imm ? raw_off : (raw_off & 0x1FFFFFFFu);\n";
  out << "    const uint word_idx = use_imm ? (byte_off >> 2u) : ((byte_off >> 2u) & "
         "0x07FFFFFFu);\n";
  out << "    return xenos_mesh_swap_u32(src[word_idx], mp.index_endian);\n";
  out << "  }\n";
  out << "  const uint raw_off = mp.index_base_bytes + elem_idx * 2u;\n";
  out << "  const uint masked_off = use_imm ? raw_off : (raw_off & 0x1FFFFFFFu);\n";
  out << "  const uint e = mp.index_endian & 3u;\n";
  out << "  const uint byte_off = (e == 2u || e == 3u) ? (masked_off ^ 2u) : masked_off;\n";
  out << "  const uint word_idx = use_imm ? (byte_off >> 2u) : ((byte_off >> 2u) & 0x07FFFFFFu);\n";
  out << "  const uint raw_word = src[word_idx];\n";
  out << "  const uint shift = ((byte_off & 2u) != 0u) ? 16u : 0u;\n";
  out << "  const uint v16 = (raw_word >> shift) & 0xFFFFu;\n";
  out << "  if (e == 1u || e == 2u) {\n";
  out << "    return ((v16 >> 8u) | ((v16 & 0xFFu) << 8u)) & 0xFFFFu;\n";
  out << "  }\n";
  out << "  return v16;\n";
  out << "}\n\n";

  out << "inline float2 xenos_mesh_clip_to_ndc2(float4 c) {\n";
  out << "  const float inv_w = (fabs(c.w) > 1e-6f) ? (1.0f / c.w) : 1.0f;\n";
  out << "  return c.xy * inv_w;\n";
  out << "}\n\n";

  // Returns 0 for diagonal (v1,v2) [v3=v1+v2-v0], 1 for (v0,v2) [v3=v0+v2-v1],
  // 2 for (v0,v1) [v3=v0+v1-v2]. Matches authentic Xenos VGT D3DPT_RECTLIST rules.
  out << "inline uint xenos_mesh_resolve_rect_diag(float4 c0, float4 c1, float4 c2,\n";
  out << "                                         float2 viewport_scale) {\n";
  out << "  const float2 p0 = xenos_mesh_clip_to_ndc2(c0);\n";
  out << "  const float2 p1 = xenos_mesh_clip_to_ndc2(c1);\n";
  out << "  const float2 p2 = xenos_mesh_clip_to_ndc2(c2);\n";
  out << "  constexpr float kEps = 1e-5f;\n";
  out << "  if ((fabs(p1.x - p0.x) <= kEps && fabs(p2.y - p0.y) <= kEps) ||\n";
  out << "      (fabs(p1.y - p0.y) <= kEps && fabs(p2.x - p0.x) <= kEps)) {\n";
  out << "    return 0u;\n";
  out << "  }\n";
  out << "  if ((fabs(p0.x - p1.x) <= kEps && fabs(p2.y - p1.y) <= kEps) ||\n";
  out << "      (fabs(p0.y - p1.y) <= kEps && fabs(p2.x - p1.x) <= kEps)) {\n";
  out << "    return 1u;\n";
  out << "  }\n";
  out << "  if ((fabs(p0.x - p2.x) <= kEps && fabs(p1.y - p2.y) <= kEps) ||\n";
  out << "      (fabs(p0.y - p2.y) <= kEps && fabs(p1.x - p2.x) <= kEps)) {\n";
  out << "    return 2u;\n";
  out << "  }\n";
  out << "  const float max_w = max(1.0f, max(fabs(c0.w), max(fabs(c1.w), fabs(c2.w))));\n";
  out << "  const bool w_agrees =\n";
  out << "      (fabs(c0.w - c1.w) <= 1e-4f * max_w) && (fabs(c0.w - c2.w) <= 1e-4f * max_w);\n";
  out << "  if (w_agrees) {\n";
  out << "    const float2 s0 = p0 * viewport_scale;\n";
  out << "    const float2 s1 = p1 * viewport_scale;\n";
  out << "    const float2 s2 = p2 * viewport_scale;\n";
  out << "    const float2 e01 = s1 - s0;\n";
  out << "    const float2 e02 = s2 - s0;\n";
  out << "    const float2 e12 = s2 - s1;\n";
  out << "    const float l01 = length(e01);\n";
  out << "    const float l02 = length(e02);\n";
  out << "    const float l12 = length(e12);\n";
  out << "    if (l01 > 1e-6f && l02 > 1e-6f && l12 > 1e-6f) {\n";
  out << "      const float cos0 = fabs(dot(e01, e02)) / (l01 * l02);\n";
  out << "      const float cos1 = fabs(dot(-e01, e12)) / (l01 * l12);\n";
  out << "      const float cos2 = fabs(dot(-e02, -e12)) / (l02 * l12);\n";
  out << "      constexpr float kOrthoTol = 1e-3f;\n";
  out << "      if (cos0 <= kOrthoTol && cos0 + kOrthoTol < min(cos1, cos2)) {\n";
  out << "        return 0u;\n";
  out << "      }\n";
  out << "      if (cos1 <= kOrthoTol && cos1 + kOrthoTol < min(cos0, cos2)) {\n";
  out << "        return 1u;\n";
  out << "      }\n";
  out << "      if (cos2 <= kOrthoTol && cos2 + kOrthoTol < min(cos0, cos1)) {\n";
  out << "        return 2u;\n";
  out << "      }\n";
  out << "    }\n";
  out << "  }\n";
  out << "  if (c0.w > 1e-6f && c1.w > 1e-6f && c2.w > 1e-6f) {\n";
  out << "    if ((c1.w + c2.w - c0.w) > 1e-6f) {\n";
  out << "      return 0u;\n";
  out << "    }\n";
  out << "    if ((c0.w + c2.w - c1.w) > 1e-6f) {\n";
  out << "      return 1u;\n";
  out << "    }\n";
  out << "    if ((c0.w + c1.w - c2.w) > 1e-6f) {\n";
  out << "      return 2u;\n";
  out << "    }\n";
  out << "  }\n";
  out << "  return 0u;\n";
  out << "}\n\n";

  out << "inline XelloVsEvalOut xenos_mesh_extrapolate_vertex(XelloVsEvalOut a,\n";
  out << "                                                    XelloVsEvalOut b,\n";
  out << "                                                    XelloVsEvalOut c) {\n";
  out << "  XelloVsEvalOut v;\n";
  out << "  float4 pos = (a.position + b.position) - c.position;\n";
  out << "  if (a.position.w > 1e-6f && b.position.w > 1e-6f && c.position.w > 1e-6f &&\n";
  out << "      pos.w <= 1e-6f) {\n";
  out << "    const float safe_w = min(a.position.w, b.position.w);\n";
  out << "    const float3 ndc3 = (a.position.xyz / a.position.w) +\n";
  out << "                        (b.position.xyz / b.position.w) -\n";
  out << "                        (c.position.xyz / c.position.w);\n";
  out << "    pos = float4(ndc3 * safe_w, safe_w);\n";
  out << "  }\n";
  out << "  v.position = pos;\n";
  out << "  v.point_size = (a.point_size + b.point_size) - c.point_size;\n";
  for (std::uint32_t i = 0U; i < max_interpolators; ++i) {
    out << std::format("  v.interp{0} = (a.interp{0} + b.interp{0}) - c.interp{0};\n", i);
  }
  if (emit_ucp) {
    out << "  for (uint ci = 0u; ci < 6u; ++ci) {\n";
    out << "    v.clip_dist[ci] = (a.clip_dist[ci] + b.clip_dist[ci]) - c.clip_dist[ci];\n";
    out << "  }\n";
  }
  out << "  return v;\n";
  out << "}\n\n";

  out << "inline StageInOut xenos_mesh_to_stage_out(XelloVsEvalOut v, float2 point_coord) {\n";
  out << "  StageInOut s;\n";
  out << "  s.position = v.position;\n";
  for (std::uint32_t i = 0U; i < max_interpolators; ++i) {
    out << std::format("  s.interp{0} = v.interp{0};\n", i);
  }
  if (emit_ucp) {
    out << "  for (uint ci = 0u; ci < 6u; ++ci) {\n";
    out << "    s.clip_dist[ci] = v.clip_dist[ci];\n";
    out << "  }\n";
  }
  out << "  s.point_coord = point_coord;\n";
  out << "  return s;\n";
  out << "}\n\n";

  out << "inline XelloVsEvalOut xenos_mesh_apply_flat_provoking(XelloVsEvalOut ev,\n";
  out << "                                                      XelloVsEvalOut prov,\n";
  out << "                                                      uint flat_mask) {\n";
  out << "  if (flat_mask == 0u) {\n";
  out << "    return ev;\n";
  out << "  }\n";
  for (std::uint32_t i = 0U; i < max_interpolators; ++i) {
    out << std::format(
        "  if ((flat_mask & (1u << {0}u)) != 0u) {{ ev.interp{0} = prov.interp{0}; }}\n", i);
  }
  out << "  return ev;\n";
  out << "}\n\n";
}

void EmitTessDomainHelpers(std::ostringstream& out, bool emit_mesh_harness, bool emit_ucp) {
  out << "constant uint kXenosTessTileSize = 4u;\n";
  out << "constant uint kXenosTessMaxLevel = 16u;\n";
  out << "constant uint kXenosTessTopoTriangle = 0u;\n";
  out << "constant uint kXenosTessTopoQuad = 1u;\n";
  out << "constant uint kXenosTessTopoLine = 2u;\n";
  out << "constant uint kXenosTessModeDiscrete = 0u;\n";
  out << "constant uint kXenosTessModeAdaptive = 2u;\n";
  out << "constant uint kXenosTessFlagIndexed = 1u << 0u;\n";
  out << "constant uint kXenosTessFlagIndex32 = 1u << 1u;\n";
  out << "constant uint kXenosTessFlagAdaptiveGuestFactors = 1u << 2u;\n";
  out << "constant uint kXenosTessFlagImmediateData = 1u << 3u;\n";
  out << "constant uint kXenosTessFlagPatchIndexFromIb = 1u << 4u;\n";
  out << "constant uint kXenosTessFlagCpIndexedPatches = 1u << 5u;\n\n";

  out << "struct alignas(16) XelloTessDrawParams {\n";
  out << "  uint patch_topology;\n";
  out << "  uint tess_mode;\n";
  out << "  uint patch_count;\n";
  out << "  uint flags;\n";
  out << "  uint index_base_bytes;\n";
  out << "  uint index_endian;\n";
  out << "  uint index_count;\n";
  out << "  int base_vertex;\n";
  out << "  float min_tess_level;\n";
  out << "  float max_tess_level;\n";
  out << "  float uniform_tess_level;\n";
  out << "  uint adaptive_factors_stride_floats;\n";
  out << "  float4 edge_factors;\n";
  out << "  float inside_factor_u;\n";
  out << "  float inside_factor_v;\n";
  out << "  uint adaptive_factors_base_bytes;\n";
  out << "  uint adaptive_factors_endian;\n";
  out << "};\n\n";

  if (emit_mesh_harness) {
    out << "struct alignas(16) XelloTessObjectPayload {\n";
    out << "  uint patch_index;\n";
    out << "  uint patch_topology;\n";
    out << "  uint tess_mode;\n";
    out << "  uint is_adaptive_mismatched;\n";
    out << "  uint4 edge_segs;\n";
    out << "  uint inside_seg_u;\n";
    out << "  uint inside_seg_v;\n";
    out << "  uint tiles_u;\n";
    out << "  uint tiles_v;\n";
    out << "  float4 clamped_edge_factors;\n";
    out << "  float clamped_inside_u;\n";
    out << "  float clamped_inside_v;\n";
    out << "  uint interior_tg_count;\n";
    out << "  uint total_mesh_tgs;\n";
    out << "  uint4 cp_indices;\n";
    out << "  uint is_cp_indexed;\n";
    out << "  uint pad0;\n";
    out << "  uint pad1;\n";
    out << "  uint pad2;\n";
    out << "};\n\n";
  }

  out << "inline uint xenos_tess_swap_u32(uint v, uint endian) {\n";
  out << "  const uint e = endian & 3u;\n";
  out << "  if (e == 2u) {\n";
  out << "    return ((v & 0x000000FFu) << 24u) | ((v & 0x0000FF00u) << 8u) |\n";
  out << "           ((v & 0x00FF0000u) >> 8u) | ((v & 0xFF000000u) >> 24u);\n";
  out << "  }\n";
  out << "  if (e == 1u) {\n";
  out << "    return ((v & 0x00FF00FFu) << 8u) | ((v & 0xFF00FF00u) >> 8u);\n";
  out << "  }\n";
  out << "  if (e == 3u) {\n";
  out << "    return (v << 16u) | (v >> 16u);\n";
  out << "  }\n";
  out << "  return v;\n";
  out << "}\n\n";

  out << "inline uint xenos_tess_read_u32(device const uint* ram,\n";
  out << "                                device const uint* imm,\n";
  out << "                                bool use_imm, uint byte_off, uint endian) {\n";
  out << "  device const uint* src = use_imm ? imm : ram;\n";
  out << "  const uint masked = use_imm ? byte_off : (byte_off & 0x1FFFFFFFu);\n";
  out << "  const uint word_idx = use_imm ? (masked >> 2u) : ((masked >> 2u) & 0x07FFFFFFu);\n";
  out << "  return xenos_tess_swap_u32(src[word_idx], endian);\n";
  out << "}\n\n";

  out << "inline uint xenos_tess_fetch_index(device const uint* ram,\n";
  out << "                                   device const uint* imm,\n";
  out << "                                   constant XelloTessDrawParams& tp,\n";
  out << "                                   uint elem_idx) {\n";
  out << "  const bool use_imm = (tp.flags & kXenosTessFlagImmediateData) != 0u;\n";
  out << "  if (tp.index_count != 0u && elem_idx >= tp.index_count) {\n";
  out << "    return 0u;\n";
  out << "  }\n";
  out << "  if ((tp.flags & kXenosTessFlagIndex32) != 0u) {\n";
  out << "    return xenos_tess_read_u32(ram, imm, use_imm,\n";
  out << "                               tp.index_base_bytes + elem_idx * 4u, tp.index_endian);\n";
  out << "  }\n";
  out << "  device const uint* src = use_imm ? imm : ram;\n";
  out << "  const uint raw_off = tp.index_base_bytes + elem_idx * 2u;\n";
  out << "  const uint masked_off = use_imm ? raw_off : (raw_off & 0x1FFFFFFFu);\n";
  out << "  const uint e = tp.index_endian & 3u;\n";
  out << "  const uint byte_off = (e == 2u || e == 3u) ? (masked_off ^ 2u) : masked_off;\n";
  out << "  const uint word_idx = use_imm ? (byte_off >> 2u) : ((byte_off >> 2u) & 0x07FFFFFFu);\n";
  out << "  const uint raw_word = src[word_idx];\n";
  out << "  const uint shift = ((byte_off & 2u) != 0u) ? 16u : 0u;\n";
  out << "  const uint v16 = (raw_word >> shift) & 0xFFFFu;\n";
  out << "  if (e == 1u || e == 2u) {\n";
  out << "    return ((v16 >> 8u) | ((v16 & 0xFFu) << 8u)) & 0xFFFFu;\n";
  out << "  }\n";
  out << "  return v16;\n";
  out << "}\n\n";

  out << "inline void xenos_tess_resolve_patch_indices(device const uint* ram,\n";
  out << "                                             device const uint* imm,\n";
  out << "                                             constant XelloTessDrawParams& tp,\n";
  out << "                                             uint patch_id,\n";
  out << "                                             thread uint& out_patch_index,\n";
  out << "                                             thread uint4& out_cp_indices,\n";
  out << "                                             thread uint& out_is_cp_indexed) {\n";
  out << "  out_patch_index = uint(max(0, int(patch_id) + tp.base_vertex));\n";
  out << "  out_cp_indices = uint4(0u);\n";
  out << "  out_is_cp_indexed = 0u;\n";
  out << "  if ((tp.flags & kXenosTessFlagCpIndexedPatches) != 0u) {\n";
  out << "    out_is_cp_indexed = 1u;\n";
  out << "    const uint cp_count = (tp.patch_topology == kXenosTessTopoQuad)\n";
  out << "                              ? 4u\n";
  out << "                              : ((tp.patch_topology == kXenosTessTopoLine) ? 2u : 3u);\n";
  out << "    const bool use_ib = (tp.flags & kXenosTessFlagIndexed) != 0u;\n";
  out << "    for (uint k = 0u; k < cp_count; ++k) {\n";
  out << "      const uint stream_idx = patch_id * cp_count + k;\n";
  out << "      const uint raw_idx = use_ib ? xenos_tess_fetch_index(ram, imm, tp, stream_idx) : "
         "stream_idx;\n";
  out << "      out_cp_indices[k] = uint(max(0, int(raw_idx) + tp.base_vertex));\n";
  out << "    }\n";
  out << "    out_patch_index = out_cp_indices.x;\n";
  out << "  } else if ((tp.flags & kXenosTessFlagPatchIndexFromIb) != 0u) {\n";
  out << "    const uint raw_idx = xenos_tess_fetch_index(ram, imm, tp, patch_id);\n";
  out << "    out_patch_index = uint(max(0, int(raw_idx) + tp.base_vertex));\n";
  out << "  }\n";
  out << "}\n\n";

  out << "inline float3 xenos_tess_build_domain_r0(uint patch_topology,\n";
  out << "                                         uint patch_index,\n";
  out << "                                         uint is_cp_indexed,\n";
  out << "                                         float3 domain_uvw) {\n";
  out << "  if (is_cp_indexed == 0u && patch_topology == kXenosTessTopoQuad) {\n";
  out << "    const float u_sym = (domain_uvw.x > 0.5f) ? (1.0f - domain_uvw.x) : domain_uvw.x;\n";
  out << "    const float v_sym = (domain_uvw.y > 0.5f) ? (1.0f - domain_uvw.y) : domain_uvw.y;\n";
  out << "    return float3(float(patch_index), u_sym, v_sym);\n";
  out << "  }\n";
  out << "  return domain_uvw;\n";
  out << "}\n\n";

  out << "inline float4 xenos_tess_build_domain_indices(uint patch_topology,\n";
  out << "                                              uint patch_index,\n";
  out << "                                              uint4 cp_indices,\n";
  out << "                                              uint is_cp_indexed,\n";
  out << "                                              float3 domain_uvw) {\n";
  out << "  if (is_cp_indexed != 0u) {\n";
  out << "    return float4(cp_indices);\n";
  out << "  }\n";
  out << "  if (patch_topology == kXenosTessTopoQuad) {\n";
  out << "    const uint quad_id = (domain_uvw.y > 0.5f) ? ((domain_uvw.x > 0.5f) ? 2u : 3u)\n";
  out << "                                               : ((domain_uvw.x > 0.5f) ? 1u : 0u);\n";
  out << "    return float4(float(quad_id), 0.0f, 0.0f, 0.0f);\n";
  out << "  }\n";
  out << "  return float4(float(patch_index), 0.0f, 0.0f, 0.0f);\n";
  out << "}\n\n";

  out << "inline bool xenos_tess_adaptive_patch_culled(uint patch_topology, float4 raw_edges) {\n";
  out << "  if (patch_topology == kXenosTessTopoLine) {\n";
  out << "    return isnan(raw_edges.x) || (raw_edges.x <= 0.0f);\n";
  out << "  }\n";
  out << "  if (patch_topology == kXenosTessTopoTriangle) {\n";
  out << "    return isnan(raw_edges.x) || (raw_edges.x <= 0.0f) ||\n";
  out << "           isnan(raw_edges.y) || (raw_edges.y <= 0.0f) ||\n";
  out << "           isnan(raw_edges.z) || (raw_edges.z <= 0.0f);\n";
  out << "  }\n";
  out << "  return isnan(raw_edges.x) || (raw_edges.x <= 0.0f) ||\n";
  out << "         isnan(raw_edges.y) || (raw_edges.y <= 0.0f) ||\n";
  out << "         isnan(raw_edges.z) || (raw_edges.z <= 0.0f) ||\n";
  out << "         isnan(raw_edges.w) || (raw_edges.w <= 0.0f);\n";
  out << "}\n\n";

  out << "inline float xenos_tess_clamp_factor(float raw_f, float min_lvl, float max_lvl) {\n";
  out << "  const float lo = clamp(min_lvl, 1.0f, float(kXenosTessMaxLevel));\n";
  out << "  const float hi = clamp(max_lvl, lo, float(kXenosTessMaxLevel));\n";
  out << "  if (isnan(raw_f) || isinf(raw_f)) {\n";
  out << "    return lo;\n";
  out << "  }\n";
  out << "  return clamp(raw_f, lo, hi);\n";
  out << "}\n\n";

  out << "inline uint xenos_tess_factor_to_segments(float clamped_f, uint tess_mode) {\n";
  out << "  if (tess_mode == kXenosTessModeDiscrete) {\n";
  out << "    return clamp(uint(floor(clamped_f)), 1u, kXenosTessMaxLevel);\n";
  out << "  }\n";
  out << "  if (clamped_f <= 1.0f) {\n";
  out << "    return 1u;\n";
  out << "  }\n";
  out << "  const uint half_n = max(1u, uint(ceil(clamped_f * 0.5f)));\n";
  out << "  return clamp(half_n * 2u, 2u, kXenosTessMaxLevel);\n";
  out << "}\n\n";

  out << "inline float xenos_tess_eval_coord(uint idx, uint segs, float clamped_f,\n";
  out << "                                   uint tess_mode) {\n";
  out << "  if (segs <= 1u) {\n";
  out << "    return (idx == 0u) ? 0.0f : 1.0f;\n";
  out << "  }\n";
  out << "  if (idx == 0u) {\n";
  out << "    return 0.0f;\n";
  out << "  }\n";
  out << "  if (idx >= segs) {\n";
  out << "    return 1.0f;\n";
  out << "  }\n";
  out << "  if (tess_mode == kXenosTessModeDiscrete || clamped_f >= float(segs)) {\n";
  out << "    return float(idx) / float(segs);\n";
  out << "  }\n";
  out << "  const uint half_n = segs >> 1u;\n";
  out << "  if (idx == half_n) {\n";
  out << "    return 0.5f;\n";
  out << "  }\n";
  out << "  if (idx < half_n) {\n";
  out << "    return min(0.5f, float(idx) / max(clamped_f, 1.0f));\n";
  out << "  }\n";
  out << "  const uint mirror = segs - idx;\n";
  out << "  return 1.0f - min(0.5f, float(mirror) / max(clamped_f, 1.0f));\n";
  out << "}\n\n";

  out << "inline void xenos_tess_read_adaptive_factors(device const uint* ram,\n";
  out << "                                             device const uint* imm,\n";
  out << "                                             constant XelloTessDrawParams& tp,\n";
  out << "                                             uint patch_id,\n";
  out << "                                             thread float4& out_edges,\n";
  out << "                                             thread float& out_in_u,\n";
  out << "                                             thread float& out_in_v) {\n";
  out << "  const bool use_imm = (tp.flags & kXenosTessFlagImmediateData) != 0u;\n";
  out << "  const uint stride = max(tp.adaptive_factors_stride_floats, 1u);\n";
  out << "  const uint fbase = tp.adaptive_factors_base_bytes + patch_id * stride * 4u;\n";
  out << "  const uint e = tp.adaptive_factors_endian;\n";
  out << "  const float f0 = as_type<float>(xenos_tess_read_u32(ram, imm, use_imm, fbase + 0u, "
         "e));\n";
  out << "  if (stride == 1u) {\n";
  out << "    out_edges = float4(f0);\n";
  out << "    out_in_u = f0;\n";
  out << "    out_in_v = f0;\n";
  out << "    return;\n";
  out << "  }\n";
  out << "  const float f1 = as_type<float>(xenos_tess_read_u32(ram, imm, use_imm, fbase + 4u, "
         "e));\n";
  out << "  if (stride == 2u) {\n";
  out << "    out_edges = float4(f0, f1, f0, f1);\n";
  out << "    out_in_u = f0;\n";
  out << "    out_in_v = f1;\n";
  out << "    return;\n";
  out << "  }\n";
  out << "  const float f2 = as_type<float>(xenos_tess_read_u32(ram, imm, use_imm, fbase + 8u, "
         "e));\n";
  out << "  if (stride == 3u) {\n";
  out << "    out_edges = float4(f0, f1, f2, 1.0f);\n";
  out << "    const float avg = (f0 + f1 + f2) * (1.0f / 3.0f);\n";
  out << "    out_in_u = avg;\n";
  out << "    out_in_v = avg;\n";
  out << "    return;\n";
  out << "  }\n";
  out << "  const float f3 = as_type<float>(xenos_tess_read_u32(ram, imm, use_imm, fbase + 12u, "
         "e));\n";
  out << "  out_edges = float4(f0, f1, f2, f3);\n";
  out << "  if (stride >= 6u) {\n";
  out << "    out_in_u = as_type<float>(xenos_tess_read_u32(ram, imm, use_imm, fbase + 16u, e));\n";
  out << "    out_in_v = as_type<float>(xenos_tess_read_u32(ram, imm, use_imm, fbase + 20u, e));\n";
  out << "  } else {\n";
  out << "    out_in_u = 0.5f * (f0 + f2);\n";
  out << "    out_in_v = 0.5f * (f1 + f3);\n";
  out << "  }\n";
  out << "}\n\n";

  if (emit_mesh_harness) {
    out << "inline StageInOut xenos_tess_to_stage_out(XelloDomainVertexOut v) {\n";
    out << "  StageInOut s;\n";
    out << "  s.position = v.position;\n";
    for (std::uint32_t i = 0U; i < max_interpolators; ++i) {
      out << std::format("  s.interp{0} = v.interp{0};\n", i);
    }
    if (emit_ucp) {
      out << "  for (uint ci = 0u; ci < 6u; ++ci) {\n";
      out << "    s.clip_dist[ci] = v.clip_dist[ci];\n";
      out << "  }\n";
    }
    out << "  return s;\n";
    out << "}\n\n";
  }
}

void EmitMeshCallableEntry(const EmitterContext& ctx, std::string_view entry,
                           std::ostringstream& out) {
  const ShaderMetadata& meta = ctx.module.metadata;
  const EmitOptions& options = ctx.options;
  const bool memexport_active = ctx.memexport_active;
  out << '\n';
  out << std::format("[[mesh]] void {}(\n", entry);
  out << "    XelloMeshOutput m,\n";
  out << "    uint lid [[thread_index_in_threadgroup]],\n";
  out << "    uint prim_id [[threadgroup_position_in_grid]],\n";
  out << std::format("    constant XelloSystemConstants& sys [[buffer({})]],\n",
                     system_constants_buffer_index);
  out << std::format("    constant float4* float_consts [[buffer({})]],\n",
                     float_constants_buffer_index);
  out << std::format("    constant XelloFetchConstants& fetch_consts [[buffer({})]],\n",
                     fetch_constants_buffer_index);
  out << std::format("    device {}uint* guest_ram [[buffer({})]],\n",
                     memexport_active ? "" : "const ", guest_ram_buffer_index);

  std::vector<std::string> m_decls;
  std::string eval_args = "vid, sys, float_consts, fetch_consts, guest_ram";
  for (const auto& tb : meta.texture_bindings) {
    m_decls.push_back(std::format("    {} tex_{} [[texture({})]]", TextureTypeMsl(tb.dimension),
                                  tb.fetch_slot, texture_binding_base + tb.fetch_slot));
    eval_args += std::format(", tex_{}", tb.fetch_slot);
  }
  for (const std::uint32_t vf_slot : ctx.used_rgb_vfetch_slots) {
    m_decls.push_back(
        std::format("    texture_buffer<float, access::read> vfetch_rgb_{} [[texture({})]]",
                    vf_slot, vfetch_texture_buffer_base + vf_slot));
    eval_args += std::format(", vfetch_rgb_{}", vf_slot);
  }
  for (const std::uint32_t smp_slot : ctx.used_samplers) {
    m_decls.push_back(std::format("    sampler smp_{} [[sampler({})]]", smp_slot,
                                  sampler_binding_base + smp_slot));
    eval_args += std::format(", smp_{}", smp_slot);
  }
  out << std::format("    constant XelloMeshDrawParams& mesh_params [[buffer({})]],\n",
                     mesh_draw_params_buffer_index);
  out << std::format("    device const uint* mesh_immediate_indices [[buffer({})]]{}\n",
                     mesh_immediate_indices_buffer_index, !m_decls.empty() ? "," : ") {");
  for (std::size_t i = 0U; i < m_decls.size(); ++i) {
    out << m_decls[i] << ((i + 1U < m_decls.size()) ? ",\n" : ") {\n");
  }

  out << "  threadgroup XelloVsEvalOut tg_verts[4];\n";
  out << "  threadgroup uint tg_lane_skip[4];\n";
  out << "  const uint lane = lid & 3u;\n";
  out << "  const bool prim_valid = (prim_id < mesh_params.primitive_count);\n";
  out << "  const uint kind = mesh_params.primitive_kind;\n";
  out << "  const uint verts_per_prim = (kind == 0u) ? 3u : ((kind == 1u) ? 4u : 1u);\n";
  out << "  const bool is_indexed = (mesh_params.flags & 1u) != 0u;\n";
  out << "  const bool is_index32 = (mesh_params.flags & 2u) != 0u;\n";
  out << "  const bool reset_ena = (mesh_params.flags & 4u) != 0u;\n";
  out << "  const uint effective_reset = is_index32 ? mesh_params.reset_index\n";
  out << "                                          : (mesh_params.reset_index & 0xFFFFu);\n";
  out << "  const uint base_elem = prim_id * verts_per_prim;\n";
  out << "  const bool lane_active = prim_valid && (lane < verts_per_prim);\n";
  out << "  uint lane_skip = prim_valid ? 0u : 1u;\n";
  out << "  uint vid = 0u;\n";
  out << "  if (lane_active) {\n";
  out << "    const uint elem_idx = base_elem + lane;\n";
  out << "    if (elem_idx >= mesh_params.index_count) {\n";
  out << "      lane_skip = 1u;\n";
  out << "    } else {\n";
  out << "      vid = is_indexed ? xenos_mesh_fetch_index(guest_ram, mesh_immediate_indices, "
         "mesh_params, elem_idx) : elem_idx;\n";
  out << "      if (reset_ena && vid == effective_reset) {\n";
  out << "        lane_skip = 1u;\n";
  out << "      }\n";
  out << "    }\n";
  out << "  }\n";
  out << "  tg_lane_skip[lane] = lane_skip;\n";
  out << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
  out << "  if ((tg_lane_skip[0] | tg_lane_skip[1] | tg_lane_skip[2] | tg_lane_skip[3]) != "
         "0u) {\n";
  out << "    if (lane == 0u) {\n";
  out << "      m.set_primitive_count(0u);\n";
  out << "    }\n";
  out << "    return;\n";
  out << "  }\n";
  out << "  if (lane_active) {\n";
  out << std::format("    tg_verts[lane] = {}({});\n", mesh_vs_eval_function_name, eval_args);
  out << "  }\n";
  out << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
  out << std::format(
      "  const bool prov_last = {} || ((mesh_params.flags & {}u) != 0u) ||\n"
      "                         ((sys.d3d9_state_flags & {}u) != 0u);\n",
      options.provoking_vtx_last ? "true" : "false", mesh_flag_provoking_vtx_last,
      d3d9_flag_provoking_vtx_last);
  out << std::format("  const uint flat_mask = ((sys.d3d9_state_flags >> {}u) | {}u) & {}u;\n",
                     d3d9_flat_interp_shift,
                     static_cast<std::uint32_t>(options.interpolator_flat_mask),
                     static_cast<std::uint32_t>(meta.interpolator_mask));
  out << "  if (kind == 0u) {\n";
  out << "    const uint diag = xenos_mesh_resolve_rect_diag(\n";
  out << "        tg_verts[0].position, tg_verts[1].position, tg_verts[2].position,\n";
  out << "        max(mesh_params.viewport_size_px, float2(1.0f)));\n";
  out << "    XelloVsEvalOut ev;\n";
  out << "    if (lane < 3u) {\n";
  out << "      ev = tg_verts[lane];\n";
  out << "    } else if (diag == 1u) {\n";
  out << "      ev = xenos_mesh_extrapolate_vertex(tg_verts[0], tg_verts[2], tg_verts[1]);\n";
  out << "    } else if (diag == 2u) {\n";
  out << "      ev = xenos_mesh_extrapolate_vertex(tg_verts[0], tg_verts[1], tg_verts[2]);\n";
  out << "    } else {\n";
  out << "      ev = xenos_mesh_extrapolate_vertex(tg_verts[1], tg_verts[2], tg_verts[0]);\n";
  out << "    }\n";
  out << "    ev = xenos_mesh_apply_flat_provoking(ev, tg_verts[prov_last ? 2u : 0u], "
         "flat_mask);\n";
  out << "    m.set_vertex(lane, xenos_mesh_to_stage_out(ev, float2(0.0f)));\n";
  out << "    if (lane == 0u) {\n";
  out << "      m.set_primitive_count(2u);\n";
  out << "      if (diag == 1u) {\n";
  out << "        if (prov_last) {\n";
  out << "          m.set_index(0u, 2u);\n";
  out << "          m.set_index(1u, 0u);\n";
  out << "          m.set_index(2u, 1u);\n";
  out << "          m.set_index(3u, 2u);\n";
  out << "          m.set_index(4u, 3u);\n";
  out << "          m.set_index(5u, 0u);\n";
  out << "        } else {\n";
  out << "          m.set_index(0u, 0u);\n";
  out << "          m.set_index(1u, 1u);\n";
  out << "          m.set_index(2u, 2u);\n";
  out << "          m.set_index(3u, 0u);\n";
  out << "          m.set_index(4u, 2u);\n";
  out << "          m.set_index(5u, 3u);\n";
  out << "        }\n";
  out << "      } else if (diag == 2u) {\n";
  out << "        if (prov_last) {\n";
  out << "          m.set_index(0u, 2u);\n";
  out << "          m.set_index(1u, 0u);\n";
  out << "          m.set_index(2u, 3u);\n";
  out << "          m.set_index(3u, 2u);\n";
  out << "          m.set_index(4u, 3u);\n";
  out << "          m.set_index(5u, 1u);\n";
  out << "        } else {\n";
  out << "          m.set_index(0u, 0u);\n";
  out << "          m.set_index(1u, 1u);\n";
  out << "          m.set_index(2u, 2u);\n";
  out << "          m.set_index(3u, 0u);\n";
  out << "          m.set_index(4u, 3u);\n";
  out << "          m.set_index(5u, 1u);\n";
  out << "        }\n";
  out << "      } else if (prov_last) {\n";
  out << "        m.set_index(0u, 2u);\n";
  out << "        m.set_index(1u, 0u);\n";
  out << "        m.set_index(2u, 1u);\n";
  out << "        m.set_index(3u, 2u);\n";
  out << "        m.set_index(4u, 1u);\n";
  out << "        m.set_index(5u, 3u);\n";
  out << "      } else {\n";
  out << "        m.set_index(0u, 0u);\n";
  out << "        m.set_index(1u, 1u);\n";
  out << "        m.set_index(2u, 2u);\n";
  out << "        m.set_index(3u, 1u);\n";
  out << "        m.set_index(4u, 3u);\n";
  out << "        m.set_index(5u, 2u);\n";
  out << "      }\n";
  out << "    }\n";
  out << "  } else if (kind == 1u) {\n";
  out << "    XelloVsEvalOut ev = xenos_mesh_apply_flat_provoking(\n";
  out << "        tg_verts[lane], tg_verts[prov_last ? 3u : 0u], flat_mask);\n";
  out << "    m.set_vertex(lane, xenos_mesh_to_stage_out(ev, float2(0.0f)));\n";
  out << "    if (lane == 0u) {\n";
  out << "      m.set_primitive_count(2u);\n";
  out << "      if (prov_last) {\n";
  out << "        m.set_index(0u, 3u);\n";
  out << "        m.set_index(1u, 0u);\n";
  out << "        m.set_index(2u, 1u);\n";
  out << "        m.set_index(3u, 3u);\n";
  out << "        m.set_index(4u, 1u);\n";
  out << "        m.set_index(5u, 2u);\n";
  out << "      } else {\n";
  out << "        m.set_index(0u, 0u);\n";
  out << "        m.set_index(1u, 1u);\n";
  out << "        m.set_index(2u, 2u);\n";
  out << "        m.set_index(3u, 0u);\n";
  out << "        m.set_index(4u, 2u);\n";
  out << "        m.set_index(5u, 3u);\n";
  out << "      }\n";
  out << "    }\n";
  out << "  } else {\n";
  out << "    XelloVsEvalOut ev = tg_verts[0];\n";
  if (meta.writes_point_size) {
    out << "    float2 size_px = (ev.point_size > 0.0f) ? float2(ev.point_size)\n";
    out << "                                            : mesh_params.point_size_px;\n";
  } else {
    out << "    float2 size_px = mesh_params.point_size_px;\n";
  }
  out << "    size_px = clamp(size_px, float2(mesh_params.point_minmax_px.x),\n";
  out << "                    float2(mesh_params.point_minmax_px.y));\n";
  out << "    float2 half_clip = (size_px / max(mesh_params.viewport_size_px, float2(1.0f))) *\n";
  out << "                       ev.position.w;\n";
  out << "    float sx = ((lane & 1u) != 0u) ? 1.0f : -1.0f;\n";
  out << "    float sy = ((lane & 2u) != 0u) ? -1.0f : 1.0f;\n";
  out << "    ev.position.xy += float2(sx * half_clip.x, sy * half_clip.y);\n";
  out << "    float2 pcoord = float2(((lane & 1u) != 0u) ? 1.0f : 0.0f,\n";
  out << "                           ((lane & 2u) != 0u) ? 1.0f : 0.0f);\n";
  out << "    m.set_vertex(lane, xenos_mesh_to_stage_out(ev, pcoord));\n";
  out << "    if (lane == 0u) {\n";
  out << "      m.set_primitive_count(2u);\n";
  out << "      m.set_index(0u, 0u);\n";
  out << "      m.set_index(1u, 1u);\n";
  out << "      m.set_index(2u, 2u);\n";
  out << "      m.set_index(3u, 1u);\n";
  out << "      m.set_index(4u, 3u);\n";
  out << "      m.set_index(5u, 2u);\n";
  out << "    }\n";
  out << "  }\n";
  out << "}\n";
}

void EmitTessMeshEntries(const EmitterContext& ctx, std::string_view entry,
                         std::string_view domain_fn_name, std::ostringstream& out) {
  const ShaderMetadata& meta = ctx.module.metadata;
  const bool memexport_active = ctx.memexport_active;
  std::vector<std::string> tm_decls;
  std::string tm_args = "dom_r0, dom_idx, sys, float_consts, fetch_consts, guest_ram";
  for (const auto& tb : meta.texture_bindings) {
    tm_decls.push_back(std::format("    {} tex_{} [[texture({})]]", TextureTypeMsl(tb.dimension),
                                   tb.fetch_slot, texture_binding_base + tb.fetch_slot));
    tm_args += std::format(", tex_{}", tb.fetch_slot);
  }
  for (const std::uint32_t vf_slot : ctx.used_rgb_vfetch_slots) {
    tm_decls.push_back(
        std::format("    texture_buffer<float, access::read> vfetch_rgb_{} [[texture({})]]",
                    vf_slot, vfetch_texture_buffer_base + vf_slot));
    tm_args += std::format(", vfetch_rgb_{}", vf_slot);
  }
  for (const std::uint32_t smp_slot : ctx.used_samplers) {
    tm_decls.push_back(std::format("    sampler smp_{} [[sampler({})]]", smp_slot,
                                   sampler_binding_base + smp_slot));
    tm_args += std::format(", smp_{}", smp_slot);
  }

  // 1. Object Shader: resolve patch_index & discrete/continuous/adaptive tess factors -> payload.
  out << '\n';
  out << std::format("[[object]] void {}(\n", tess_object_entry_point_name);
  out << std::format("    device const uint* guest_ram [[buffer({})]],\n", guest_ram_buffer_index);
  out << std::format("    constant XelloTessDrawParams& tess_params [[buffer({})]],\n",
                     tess_draw_params_buffer_index);
  out << std::format("    device const uint* tess_immediate_data [[buffer({})]],\n",
                     tess_immediate_buffer_index);
  out << "    object_data XelloTessObjectPayload& payload [[payload]],\n";
  out << "    mesh_grid_properties out_grid,\n";
  out << "    uint patch_id [[threadgroup_position_in_grid]],\n";
  out << "    uint tid [[thread_position_in_threadgroup]]) {\n";
  out << "  if (tid != 0u) {\n";
  out << "    return;\n";
  out << "  }\n";
  out << "  if (patch_id >= tess_params.patch_count) {\n";
  out << "    payload.total_mesh_tgs = 0u;\n";
  out << "    out_grid.set_threadgroups_per_grid(uint3(0u, 1u, 1u));\n";
  out << "    return;\n";
  out << "  }\n";
  out << "  uint resolved_patch_idx = 0u;\n";
  out << "  uint4 resolved_cp_indices = uint4(0u);\n";
  out << "  uint is_cp_indexed = 0u;\n";
  out << "  xenos_tess_resolve_patch_indices(guest_ram, tess_immediate_data, tess_params,\n";
  out << "                                   patch_id, resolved_patch_idx, "
         "resolved_cp_indices,\n";
  out << "                                   is_cp_indexed);\n";
  out << "  float4 raw_edges = float4(tess_params.uniform_tess_level);\n";
  out << "  float raw_in_u = tess_params.uniform_tess_level;\n";
  out << "  float raw_in_v = tess_params.uniform_tess_level;\n";
  out << "  if (tess_params.tess_mode == kXenosTessModeAdaptive) {\n";
  out << "    if ((tess_params.flags & kXenosTessFlagAdaptiveGuestFactors) != 0u) {\n";
  out << "      xenos_tess_read_adaptive_factors(guest_ram, tess_immediate_data, tess_params,\n";
  out << "                                       patch_id, raw_edges, raw_in_u, raw_in_v);\n";
  out << "    } else {\n";
  out << "      raw_edges = tess_params.edge_factors;\n";
  out << "      raw_in_u = tess_params.inside_factor_u;\n";
  out << "      raw_in_v = tess_params.inside_factor_v;\n";
  out << "    }\n";
  out << "    if (xenos_tess_adaptive_patch_culled(tess_params.patch_topology, raw_edges)) {\n";
  out << "      payload.total_mesh_tgs = 0u;\n";
  out << "      out_grid.set_threadgroups_per_grid(uint3(0u, 1u, 1u));\n";
  out << "      return;\n";
  out << "    }\n";
  out << "  }\n";
  out << "  const float4 ce = float4(\n";
  out << "      xenos_tess_clamp_factor(raw_edges.x, tess_params.min_tess_level, "
         "tess_params.max_tess_level),\n";
  out << "      xenos_tess_clamp_factor(raw_edges.y, tess_params.min_tess_level, "
         "tess_params.max_tess_level),\n";
  out << "      xenos_tess_clamp_factor(raw_edges.z, tess_params.min_tess_level, "
         "tess_params.max_tess_level),\n";
  out << "      xenos_tess_clamp_factor(raw_edges.w, tess_params.min_tess_level, "
         "tess_params.max_tess_level));\n";
  out << "  const float ci_u = xenos_tess_clamp_factor(raw_in_u, tess_params.min_tess_level, "
         "tess_params.max_tess_level);\n";
  out << "  const float ci_v = xenos_tess_clamp_factor(raw_in_v, tess_params.min_tess_level, "
         "tess_params.max_tess_level);\n";
  out << "  const uint4 es = uint4(\n";
  out << "      xenos_tess_factor_to_segments(ce.x, tess_params.tess_mode),\n";
  out << "      xenos_tess_factor_to_segments(ce.y, tess_params.tess_mode),\n";
  out << "      xenos_tess_factor_to_segments(ce.z, tess_params.tess_mode),\n";
  out << "      xenos_tess_factor_to_segments(ce.w, tess_params.tess_mode));\n";
  out << "  const uint in_u = xenos_tess_factor_to_segments(ci_u, tess_params.tess_mode);\n";
  out << "  const uint in_v = xenos_tess_factor_to_segments(ci_v, tess_params.tess_mode);\n";
  out << "  uint mismatched = 0u;\n";
  out << "  uint tiles_u = 1u;\n";
  out << "  uint tiles_v = 1u;\n";
  out << "  uint interior_tgs = 0u;\n";
  out << "  uint total_tgs = 1u;\n";
  out << "  if (tess_params.patch_topology == kXenosTessTopoQuad) {\n";
  out << "    const bool uniform_quad = (es.x == es.z) && (es.y == es.w) && (in_u == es.x) && "
         "(in_v == es.y);\n";
  out << "    if (uniform_quad) {\n";
  out << "      mismatched = 0u;\n";
  out << "      tiles_u = (in_u + kXenosTessTileSize - 1u) / kXenosTessTileSize;\n";
  out << "      tiles_v = (in_v + kXenosTessTileSize - 1u) / kXenosTessTileSize;\n";
  out << "      interior_tgs = tiles_u * tiles_v;\n";
  out << "      total_tgs = interior_tgs;\n";
  out << "    } else {\n";
  out << "      mismatched = 1u;\n";
  out << "      if (in_u <= 1u || in_v <= 1u) {\n";
  out << "        tiles_u = 0u;\n";
  out << "        tiles_v = 0u;\n";
  out << "        interior_tgs = 0u;\n";
  out << "        total_tgs = 4u;\n";
  out << "      } else {\n";
  out << "        const uint inner_u = (in_u > 2u) ? (in_u - 2u) : 0u;\n";
  out << "        const uint inner_v = (in_v > 2u) ? (in_v - 2u) : 0u;\n";
  out << "        tiles_u = (inner_u > 0u) ? ((inner_u + kXenosTessTileSize - 1u) / "
         "kXenosTessTileSize) : 0u;\n";
  out << "        tiles_v = (inner_v > 0u) ? ((inner_v + kXenosTessTileSize - 1u) / "
         "kXenosTessTileSize) : 0u;\n";
  out << "        interior_tgs = tiles_u * tiles_v;\n";
  out << "        total_tgs = interior_tgs + 4u;\n";
  out << "      }\n";
  out << "    }\n";
  out << "  } else if (tess_params.patch_topology == kXenosTessTopoTriangle) {\n";
  out << "    const bool uniform_tri = (es.x == es.y) && (es.y == es.z) && (in_u == es.x);\n";
  out << "    if (uniform_tri) {\n";
  out << "      mismatched = 0u;\n";
  out << "      tiles_u = in_u;\n";
  out << "      tiles_v = 1u;\n";
  out << "      interior_tgs = in_u;\n";
  out << "      total_tgs = in_u;\n";
  out << "    } else {\n";
  out << "      mismatched = 1u;\n";
  out << "      if (in_u <= 2u) {\n";
  out << "        tiles_u = 0u;\n";
  out << "        tiles_v = 0u;\n";
  out << "        interior_tgs = 0u;\n";
  out << "        total_tgs = 3u;\n";
  out << "      } else {\n";
  out << "        const uint m = in_u - 3u;\n";
  out << "        tiles_u = m;\n";
  out << "        tiles_v = 1u;\n";
  out << "        interior_tgs = m;\n";
  out << "        total_tgs = interior_tgs + 3u;\n";
  out << "      }\n";
  out << "    }\n";
  out << "  } else {\n";
  out << "    mismatched = 0u;\n";
  out << "    tiles_u = 1u;\n";
  out << "    tiles_v = 1u;\n";
  out << "    interior_tgs = 1u;\n";
  out << "    total_tgs = 1u;\n";
  out << "  }\n";
  out << "  payload.patch_index = resolved_patch_idx;\n";
  out << "  payload.patch_topology = tess_params.patch_topology;\n";
  out << "  payload.tess_mode = tess_params.tess_mode;\n";
  out << "  payload.is_adaptive_mismatched = mismatched;\n";
  out << "  payload.edge_segs = es;\n";
  out << "  payload.inside_seg_u = in_u;\n";
  out << "  payload.inside_seg_v = in_v;\n";
  out << "  payload.tiles_u = tiles_u;\n";
  out << "  payload.tiles_v = tiles_v;\n";
  out << "  payload.clamped_edge_factors = ce;\n";
  out << "  payload.clamped_inside_u = ci_u;\n";
  out << "  payload.clamped_inside_v = ci_v;\n";
  out << "  payload.interior_tg_count = interior_tgs;\n";
  out << "  payload.total_mesh_tgs = total_tgs;\n";
  out << "  payload.cp_indices = resolved_cp_indices;\n";
  out << "  payload.is_cp_indexed = is_cp_indexed;\n";
  out << "  payload.pad0 = 0u;\n";
  out << "  payload.pad1 = 0u;\n";
  out << "  payload.pad2 = 0u;\n";
  out << "  out_grid.set_threadgroups_per_grid(uint3(total_tgs, 1u, 1u));\n";
  out << "}\n\n";

  // 2. Mesh Shader (Triangles & Quads): evaluates guest xenos_domain_eval() -> all 16 interps.
  out << std::format("[[mesh]] void {}(\n", entry);
  out << "    XelloTessTriMeshOutput out_mesh,\n";
  out << "    const object_data XelloTessObjectPayload& payload [[payload]],\n";
  out << "    uint mesh_tg_id [[threadgroup_position_in_grid]],\n";
  out << "    uint tid [[thread_position_in_threadgroup]],\n";
  out << std::format("    constant XelloSystemConstants& sys [[buffer({})]],\n",
                     system_constants_buffer_index);
  out << std::format("    constant float4* float_consts [[buffer({})]],\n",
                     float_constants_buffer_index);
  out << std::format("    constant XelloFetchConstants& fetch_consts [[buffer({})]],\n",
                     fetch_constants_buffer_index);
  out << std::format("    device {}uint* guest_ram [[buffer({})]]{}\n",
                     memexport_active ? "" : "const ", guest_ram_buffer_index,
                     !tm_decls.empty() ? "," : ") {");
  for (std::size_t i = 0U; i < tm_decls.size(); ++i) {
    out << tm_decls[i] << ((i + 1U < tm_decls.size()) ? ",\n" : ") {\n");
  }
  out << "  if (mesh_tg_id >= payload.total_mesh_tgs) {\n";
  out << "    if (tid == 0u) { out_mesh.set_primitive_count(0u); }\n";
  out << "    return;\n";
  out << "  }\n";
  out << "  if (payload.patch_topology == kXenosTessTopoQuad) {\n";
  out << "    if (payload.is_adaptive_mismatched == 0u) {\n";
  out << "      const uint tile_x = mesh_tg_id % payload.tiles_u;\n";
  out << "      const uint tile_y = mesh_tg_id / payload.tiles_u;\n";
  out << "      const uint u0 = tile_x * kXenosTessTileSize;\n";
  out << "      const uint v0 = tile_y * kXenosTessTileSize;\n";
  out << "      const uint q_u = min(kXenosTessTileSize, payload.inside_seg_u - u0);\n";
  out << "      const uint q_v = min(kXenosTessTileSize, payload.inside_seg_v - v0);\n";
  out << "      const uint v_w = q_u + 1u;\n";
  out << "      const uint v_h = q_v + 1u;\n";
  out << "      const uint v_count = v_w * v_h;\n";
  out << "      const uint p_count = q_u * q_v * 2u;\n";
  out << "      if (tid == 0u) { out_mesh.set_primitive_count(p_count); }\n";
  out << "      for (uint vi = tid; vi < v_count; vi += 32u) {\n";
  out << "        const uint lu = vi % v_w;\n";
  out << "        const uint lv = vi / v_w;\n";
  out << "        const float u = xenos_tess_eval_coord(u0 + lu, payload.inside_seg_u, "
         "payload.clamped_inside_u, payload.tess_mode);\n";
  out << "        const float v = xenos_tess_eval_coord(v0 + lv, payload.inside_seg_v, "
         "payload.clamped_inside_v, payload.tess_mode);\n";
  out << "        const float3 dom = float3(u, v, 0.0f);\n";
  out << "        const float3 dom_r0 = xenos_tess_build_domain_r0(\n";
  out << "            payload.patch_topology, payload.patch_index, payload.is_cp_indexed, dom);\n";
  out << "        const float4 dom_idx = xenos_tess_build_domain_indices(\n";
  out << "            payload.patch_topology, payload.patch_index, payload.cp_indices,\n";
  out << "            payload.is_cp_indexed, dom);\n";
  out << std::format("        out_mesh.set_vertex(vi, xenos_tess_to_stage_out({}({})));\n",
                     domain_fn_name, tm_args);
  out << "      }\n";
  out << "      for (uint qi = tid; qi < q_u * q_v; qi += 32u) {\n";
  out << "        const uint lu = qi % q_u;\n";
  out << "        const uint lv = qi / q_u;\n";
  out << "        const uint i00 = lv * v_w + lu;\n";
  out << "        const uint i10 = i00 + 1u;\n";
  out << "        const uint i01 = i00 + v_w;\n";
  out << "        const uint i11 = i01 + 1u;\n";
  out << "        const uint base_i = qi * 6u;\n";
  out << "        out_mesh.set_index(base_i + 0u, i00);\n";
  out << "        out_mesh.set_index(base_i + 1u, i10);\n";
  out << "        out_mesh.set_index(base_i + 2u, i11);\n";
  out << "        out_mesh.set_index(base_i + 3u, i00);\n";
  out << "        out_mesh.set_index(base_i + 4u, i11);\n";
  out << "        out_mesh.set_index(base_i + 5u, i01);\n";
  out << "      }\n";
  out << "      return;\n";
  out << "    }\n";
  // Adaptive Quad: Center-fan split into 4 Mesh TGs (1 per side, <=18 verts, <=16 tris)
  out << "    if (payload.inside_seg_u <= 1u || payload.inside_seg_v <= 1u) {\n";
  out << "      const uint side = mesh_tg_id & 3u;\n";
  out << "      const uint n_edge = payload.edge_segs[side];\n";
  out << "      const float f_edge = payload.clamped_edge_factors[side];\n";
  out << "      const uint v_count = n_edge + 2u;\n";
  out << "      if (tid == 0u) { out_mesh.set_primitive_count(n_edge); }\n";
  out << "      for (uint vi = tid; vi < v_count; vi += 32u) {\n";
  out << "        float2 uv = float2(0.5f, 0.5f);\n";
  out << "        if (vi > 0u) {\n";
  out << "          const float t = xenos_tess_eval_coord(vi - 1u, n_edge, f_edge, "
         "payload.tess_mode);\n";
  out << "          if (side == 0u) { uv = float2(t, 0.0f); }\n";
  out << "          else if (side == 1u) { uv = float2(1.0f, t); }\n";
  out << "          else if (side == 2u) { uv = float2(1.0f - t, 1.0f); }\n";
  out << "          else { uv = float2(0.0f, 1.0f - t); }\n";
  out << "        }\n";
  out << "        const float3 dom = float3(uv.x, uv.y, 0.0f);\n";
  out << "        const float3 dom_r0 = xenos_tess_build_domain_r0(\n";
  out << "            payload.patch_topology, payload.patch_index, payload.is_cp_indexed, dom);\n";
  out << "        const float4 dom_idx = xenos_tess_build_domain_indices(\n";
  out << "            payload.patch_topology, payload.patch_index, payload.cp_indices,\n";
  out << "            payload.is_cp_indexed, dom);\n";
  out << std::format("        out_mesh.set_vertex(vi, xenos_tess_to_stage_out({}({})));\n",
                     domain_fn_name, tm_args);
  out << "      }\n";
  out << "      for (uint pi = tid; pi < n_edge; pi += 32u) {\n";
  out << "        out_mesh.set_index(pi * 3u + 0u, 0u);\n";
  out << "        out_mesh.set_index(pi * 3u + 1u, 1u + pi);\n";
  out << "        out_mesh.set_index(pi * 3u + 2u, 2u + pi);\n";
  out << "      }\n";
  out << "      return;\n";
  out << "    }\n";
  // Adaptive Quad: Interior 4x4 tiles
  out << "    if (mesh_tg_id < payload.interior_tg_count) {\n";
  out << "      const uint tile_x = mesh_tg_id % payload.tiles_u;\n";
  out << "      const uint tile_y = mesh_tg_id / payload.tiles_u;\n";
  out << "      const uint inner_u = payload.inside_seg_u - 2u;\n";
  out << "      const uint inner_v = payload.inside_seg_v - 2u;\n";
  out << "      const uint u0 = tile_x * kXenosTessTileSize;\n";
  out << "      const uint v0 = tile_y * kXenosTessTileSize;\n";
  out << "      const uint q_u = min(kXenosTessTileSize, inner_u - u0);\n";
  out << "      const uint q_v = min(kXenosTessTileSize, inner_v - v0);\n";
  out << "      const uint v_w = q_u + 1u;\n";
  out << "      const uint v_h = q_v + 1u;\n";
  out << "      const uint v_count = v_w * v_h;\n";
  out << "      const uint p_count = q_u * q_v * 2u;\n";
  out << "      if (tid == 0u) { out_mesh.set_primitive_count(p_count); }\n";
  out << "      for (uint vi = tid; vi < v_count; vi += 32u) {\n";
  out << "        const uint lu = vi % v_w;\n";
  out << "        const uint lv = vi / v_w;\n";
  out << "        const float u = xenos_tess_eval_coord(1u + u0 + lu, payload.inside_seg_u, "
         "payload.clamped_inside_u, payload.tess_mode);\n";
  out << "        const float v = xenos_tess_eval_coord(1u + v0 + lv, payload.inside_seg_v, "
         "payload.clamped_inside_v, payload.tess_mode);\n";
  out << "        const float3 dom = float3(u, v, 0.0f);\n";
  out << "        const float3 dom_r0 = xenos_tess_build_domain_r0(\n";
  out << "            payload.patch_topology, payload.patch_index, payload.is_cp_indexed, dom);\n";
  out << "        const float4 dom_idx = xenos_tess_build_domain_indices(\n";
  out << "            payload.patch_topology, payload.patch_index, payload.cp_indices,\n";
  out << "            payload.is_cp_indexed, dom);\n";
  out << std::format("        out_mesh.set_vertex(vi, xenos_tess_to_stage_out({}({})));\n",
                     domain_fn_name, tm_args);
  out << "      }\n";
  out << "      for (uint qi = tid; qi < q_u * q_v; qi += 32u) {\n";
  out << "        const uint lu = qi % q_u;\n";
  out << "        const uint lv = qi / q_u;\n";
  out << "        const uint i00 = lv * v_w + lu;\n";
  out << "        const uint i10 = i00 + 1u;\n";
  out << "        const uint i01 = i00 + v_w;\n";
  out << "        const uint i11 = i01 + 1u;\n";
  out << "        const uint base_i = qi * 6u;\n";
  out << "        out_mesh.set_index(base_i + 0u, i00);\n";
  out << "        out_mesh.set_index(base_i + 1u, i10);\n";
  out << "        out_mesh.set_index(base_i + 2u, i11);\n";
  out << "        out_mesh.set_index(base_i + 3u, i00);\n";
  out << "        out_mesh.set_index(base_i + 4u, i11);\n";
  out << "        out_mesh.set_index(base_i + 5u, i01);\n";
  out << "      }\n";
  out << "      return;\n";
  out << "    }\n";
  // Adaptive Quad: 4 watertight border zippers
  out << "    const uint side = mesh_tg_id - payload.interior_tg_count;\n";
  out << "    const uint n_outer = payload.edge_segs[side];\n";
  out << "    const float f_outer = payload.clamped_edge_factors[side];\n";
  out << "    const uint m_inner = ((side & 1u) == 0u) ? (payload.inside_seg_u - 2u) : "
         "(payload.inside_seg_v - 2u);\n";
  out << "    const uint v_count = (n_outer + 1u) + (m_inner + 1u);\n";
  out << "    const uint p_count = n_outer + m_inner;\n";
  out << "    if (tid == 0u) { out_mesh.set_primitive_count(p_count); }\n";
  out << "    const float u_in_lo = xenos_tess_eval_coord(1u, payload.inside_seg_u, "
         "payload.clamped_inside_u, payload.tess_mode);\n";
  out << "    const float u_in_hi = xenos_tess_eval_coord(payload.inside_seg_u - 1u, "
         "payload.inside_seg_u, payload.clamped_inside_u, payload.tess_mode);\n";
  out << "    const float v_in_lo = xenos_tess_eval_coord(1u, payload.inside_seg_v, "
         "payload.clamped_inside_v, payload.tess_mode);\n";
  out << "    const float v_in_hi = xenos_tess_eval_coord(payload.inside_seg_v - 1u, "
         "payload.inside_seg_v, payload.clamped_inside_v, payload.tess_mode);\n";
  out << "    for (uint vi = tid; vi < v_count; vi += 32u) {\n";
  out << "      float2 uv = float2(0.0f);\n";
  out << "      if (vi <= n_outer) {\n";
  out << "        const float t = xenos_tess_eval_coord(vi, n_outer, f_outer, "
         "payload.tess_mode);\n";
  out << "        if (side == 0u) { uv = float2(t, 0.0f); }\n";
  out << "        else if (side == 1u) { uv = float2(1.0f, t); }\n";
  out << "        else if (side == 2u) { uv = float2(1.0f - t, 1.0f); }\n";
  out << "        else { uv = float2(0.0f, 1.0f - t); }\n";
  out << "      } else {\n";
  out << "        const uint k = vi - (n_outer + 1u);\n";
  out << "        if (side == 0u) {\n";
  out << "          uv = float2(xenos_tess_eval_coord(1u + k, payload.inside_seg_u, "
         "payload.clamped_inside_u, payload.tess_mode), v_in_lo);\n";
  out << "        } else if (side == 1u) {\n";
  out << "          uv = float2(u_in_hi, xenos_tess_eval_coord(1u + k, payload.inside_seg_v, "
         "payload.clamped_inside_v, payload.tess_mode));\n";
  out << "        } else if (side == 2u) {\n";
  out << "          uv = float2(xenos_tess_eval_coord(payload.inside_seg_u - 1u - k, "
         "payload.inside_seg_u, payload.clamped_inside_u, payload.tess_mode), v_in_hi);\n";
  out << "        } else {\n";
  out << "          uv = float2(u_in_lo, xenos_tess_eval_coord(payload.inside_seg_v - 1u - k, "
         "payload.inside_seg_v, payload.clamped_inside_v, payload.tess_mode));\n";
  out << "        }\n";
  out << "      }\n";
  out << "      const float3 dom = float3(uv.x, uv.y, 0.0f);\n";
  out << "      const float3 dom_r0 = xenos_tess_build_domain_r0(\n";
  out << "          payload.patch_topology, payload.patch_index, payload.is_cp_indexed, dom);\n";
  out << "      const float4 dom_idx = xenos_tess_build_domain_indices(\n";
  out << "          payload.patch_topology, payload.patch_index, payload.cp_indices,\n";
  out << "          payload.is_cp_indexed, dom);\n";
  out << std::format("      out_mesh.set_vertex(vi, xenos_tess_to_stage_out({}({})));\n",
                     domain_fn_name, tm_args);
  out << "    }\n";
  out << "    if (tid == 0u) {\n";
  out << "      const uint inner_base = n_outer + 1u;\n";
  out << "      uint oi = 0u;\n";
  out << "      uint ii = 0u;\n";
  out << "      uint pi = 0u;\n";
  out << "      while (oi < n_outer || ii < m_inner) {\n";
  out << "        const bool step_outer = (ii >= m_inner) ||\n";
  out << "            (oi < n_outer && ((oi + 1u) * (m_inner + 1u) <= (ii + 1u) * (n_outer + "
         "1u)));\n";
  out << "        if (step_outer) {\n";
  out << "          out_mesh.set_index(pi * 3u + 0u, oi);\n";
  out << "          out_mesh.set_index(pi * 3u + 1u, oi + 1u);\n";
  out << "          out_mesh.set_index(pi * 3u + 2u, inner_base + ii);\n";
  out << "          ++oi;\n";
  out << "        } else {\n";
  out << "          out_mesh.set_index(pi * 3u + 0u, oi);\n";
  out << "          out_mesh.set_index(pi * 3u + 1u, inner_base + ii + 1u);\n";
  out << "          out_mesh.set_index(pi * 3u + 2u, inner_base + ii);\n";
  out << "          ++ii;\n";
  out << "        }\n";
  out << "        ++pi;\n";
  out << "      }\n";
  out << "    }\n";
  out << "    return;\n";
  out << "  }\n";
  // Case 2: Triangle Patch (1-row uniform/inner bands, 3-TG adaptive center-fan, or 3 zippers)
  out << "  const bool emit_tri_band = (payload.is_adaptive_mismatched == 0u) ||\n";
  out << "      (payload.inside_seg_u >= 3u && mesh_tg_id < payload.interior_tg_count);\n";
  out << "  if (emit_tri_band) {\n";
  out << "    const bool is_uniform = (payload.is_adaptive_mismatched == 0u);\n";
  out << "    const uint n_order = is_uniform ? payload.inside_seg_u : (payload.inside_seg_u - "
         "3u);\n";
  out << "    const float band_factor = is_uniform ? payload.clamped_inside_u : "
         "float(n_order);\n";
  out << "    const uint band_mode = is_uniform ? payload.tess_mode : kXenosTessModeDiscrete;\n";
  out << "    const float inv_ni = 1.0f / float(max(payload.inside_seg_u, 1u));\n";
  out << "    const float major = 1.0f - 2.0f * inv_ni;\n";
  out << "    const float3 corner_a = is_uniform ? float3(1.0f, 0.0f, 0.0f) : float3(major, "
         "inv_ni, inv_ni);\n";
  out << "    const float3 corner_b = is_uniform ? float3(0.0f, 1.0f, 0.0f) : float3(inv_ni, "
         "major, inv_ni);\n";
  out << "    const float3 corner_c = is_uniform ? float3(0.0f, 0.0f, 1.0f) : float3(inv_ni, "
         "inv_ni, major);\n";
  out << "    const uint r0 = mesh_tg_id;\n";
  out << "    const uint k = n_order - r0;\n";
  out << "    const uint v_total = 2u * k + 1u;\n";
  out << "    const uint p_total = 2u * k - 1u;\n";
  out << "    if (tid == 0u) { out_mesh.set_primitive_count(p_total); }\n";
  out << "    for (uint vi = tid; vi < v_total; vi += 32u) {\n";
  out << "      const bool is_next = (vi >= (k + 1u));\n";
  out << "      const uint r = is_next ? (r0 + 1u) : r0;\n";
  out << "      const uint c = is_next ? (vi - (k + 1u)) : vi;\n";
  out << "      const uint a_idx = (n_order >= (r + c)) ? (n_order - r - c) : 0u;\n";
  out << "      const float w_raw = xenos_tess_eval_coord(r, n_order, band_factor, band_mode);\n";
  out << "      const float v_raw = xenos_tess_eval_coord(c, n_order, band_factor, band_mode);\n";
  out << "      const float u_raw = xenos_tess_eval_coord(a_idx, n_order, band_factor, "
         "band_mode);\n";
  out << "      const float sum = max(u_raw + v_raw + w_raw, 1e-6f);\n";
  out << "      const float3 dom = (u_raw / sum) * corner_a + (v_raw / sum) * corner_b + (w_raw "
         "/ "
         "sum) * corner_c;\n";
  out << "      const float3 dom_r0 = xenos_tess_build_domain_r0(\n";
  out << "          payload.patch_topology, payload.patch_index, payload.is_cp_indexed, dom);\n";
  out << "      const float4 dom_idx = xenos_tess_build_domain_indices(\n";
  out << "          payload.patch_topology, payload.patch_index, payload.cp_indices,\n";
  out << "          payload.is_cp_indexed, dom);\n";
  out << std::format("      out_mesh.set_vertex(vi, xenos_tess_to_stage_out({}({})));\n",
                     domain_fn_name, tm_args);
  out << "    }\n";
  out << "    const uint nxt_row = k + 1u;\n";
  out << "    for (uint c = tid; c < k; c += 32u) {\n";
  out << "      const uint p0 = c * 2u;\n";
  out << "      out_mesh.set_index(p0 * 3u + 0u, c);\n";
  out << "      out_mesh.set_index(p0 * 3u + 1u, c + 1u);\n";
  out << "      out_mesh.set_index(p0 * 3u + 2u, nxt_row + c);\n";
  out << "      if (c + 1u < k) {\n";
  out << "        const uint p1 = p0 + 1u;\n";
  out << "        out_mesh.set_index(p1 * 3u + 0u, c + 1u);\n";
  out << "        out_mesh.set_index(p1 * 3u + 1u, nxt_row + c + 1u);\n";
  out << "        out_mesh.set_index(p1 * 3u + 2u, nxt_row + c);\n";
  out << "      }\n";
  out << "    }\n";
  out << "    return;\n";
  out << "  }\n";
  // Adaptive Triangle: Center-fan split into 3 Mesh TGs (1 per side, <=18 verts, <=16 tris)
  out << "  if (payload.inside_seg_u <= 2u) {\n";
  out << "    const uint side = mesh_tg_id;\n";
  out << "    const uint n_edge = payload.edge_segs[side];\n";
  out << "    const float f_edge = payload.clamped_edge_factors[side];\n";
  out << "    const uint v_count = n_edge + 2u;\n";
  out << "    if (tid == 0u) { out_mesh.set_primitive_count(n_edge); }\n";
  out << "    for (uint vi = tid; vi < v_count; vi += 32u) {\n";
  out << "      float3 dom = float3(1.0f / 3.0f);\n";
  out << "      if (vi > 0u) {\n";
  out << "        const float t = xenos_tess_eval_coord(vi - 1u, n_edge, f_edge, "
         "payload.tess_mode);\n";
  out << "        if (side == 0u) { dom = float3(1.0f - t, t, 0.0f); }\n";
  out << "        else if (side == 1u) { dom = float3(0.0f, 1.0f - t, t); }\n";
  out << "        else { dom = float3(t, 0.0f, 1.0f - t); }\n";
  out << "      }\n";
  out << "      const float3 dom_r0 = xenos_tess_build_domain_r0(\n";
  out << "          payload.patch_topology, payload.patch_index, payload.is_cp_indexed, dom);\n";
  out << "      const float4 dom_idx = xenos_tess_build_domain_indices(\n";
  out << "          payload.patch_topology, payload.patch_index, payload.cp_indices,\n";
  out << "          payload.is_cp_indexed, dom);\n";
  out << std::format("      out_mesh.set_vertex(vi, xenos_tess_to_stage_out({}({})));\n",
                     domain_fn_name, tm_args);
  out << "    }\n";
  out << "    for (uint pi = tid; pi < n_edge; pi += 32u) {\n";
  out << "      out_mesh.set_index(pi * 3u + 0u, 0u);\n";
  out << "      out_mesh.set_index(pi * 3u + 1u, 1u + pi);\n";
  out << "      out_mesh.set_index(pi * 3u + 2u, 2u + pi);\n";
  out << "    }\n";
  out << "    return;\n";
  out << "  }\n";
  // Adaptive Triangle: 3 watertight border zippers
  out << "  const float inv_ni = 1.0f / float(payload.inside_seg_u);\n";
  out << "  const float major = 1.0f - 2.0f * inv_ni;\n";
  out << "  const float3 in_a = float3(major, inv_ni, inv_ni);\n";
  out << "  const float3 in_b = float3(inv_ni, major, inv_ni);\n";
  out << "  const float3 in_c = float3(inv_ni, inv_ni, major);\n";
  out << "  const uint m_inner = payload.inside_seg_u - 3u;\n";
  out << "  const uint side = mesh_tg_id - payload.interior_tg_count;\n";
  out << "  const uint n_outer = payload.edge_segs[side];\n";
  out << "  const float f_outer = payload.clamped_edge_factors[side];\n";
  out << "  const uint v_count = (n_outer + 1u) + (m_inner + 1u);\n";
  out << "  const uint p_count = n_outer + m_inner;\n";
  out << "  if (tid == 0u) { out_mesh.set_primitive_count(p_count); }\n";
  out << "  float3 out_s = float3(1.0f, 0.0f, 0.0f);\n";
  out << "  float3 out_e = float3(0.0f, 1.0f, 0.0f);\n";
  out << "  float3 in_s = in_a;\n";
  out << "  float3 in_e = in_b;\n";
  out << "  if (side == 1u) {\n";
  out << "    out_s = float3(0.0f, 1.0f, 0.0f);\n";
  out << "    out_e = float3(0.0f, 0.0f, 1.0f);\n";
  out << "    in_s = in_b;\n";
  out << "    in_e = in_c;\n";
  out << "  } else if (side == 2u) {\n";
  out << "    out_s = float3(0.0f, 0.0f, 1.0f);\n";
  out << "    out_e = float3(1.0f, 0.0f, 0.0f);\n";
  out << "    in_s = in_c;\n";
  out << "    in_e = in_a;\n";
  out << "  }\n";
  out << "  for (uint vi = tid; vi < v_count; vi += 32u) {\n";
  out << "    float3 dom;\n";
  out << "    if (vi <= n_outer) {\n";
  out << "      const float t = xenos_tess_eval_coord(vi, n_outer, f_outer, "
         "payload.tess_mode);\n";
  out << "      dom = mix(out_s, out_e, t);\n";
  out << "    } else {\n";
  out << "      const uint k = vi - (n_outer + 1u);\n";
  out << "      const float t = (m_inner > 0u) ? (float(k) / float(m_inner)) : 0.0f;\n";
  out << "      dom = mix(in_s, in_e, t);\n";
  out << "    }\n";
  out << "    const float3 dom_r0 = xenos_tess_build_domain_r0(\n";
  out << "        payload.patch_topology, payload.patch_index, payload.is_cp_indexed, dom);\n";
  out << "    const float4 dom_idx = xenos_tess_build_domain_indices(\n";
  out << "        payload.patch_topology, payload.patch_index, payload.cp_indices,\n";
  out << "        payload.is_cp_indexed, dom);\n";
  out << std::format("    out_mesh.set_vertex(vi, xenos_tess_to_stage_out({}({})));\n",
                     domain_fn_name, tm_args);
  out << "  }\n";
  out << "  if (tid == 0u) {\n";
  out << "    const uint inner_base = n_outer + 1u;\n";
  out << "    uint oi = 0u;\n";
  out << "    uint ii = 0u;\n";
  out << "    uint pi = 0u;\n";
  out << "    while (oi < n_outer || ii < m_inner) {\n";
  out << "      const bool step_outer = (ii >= m_inner) ||\n";
  out << "          (oi < n_outer && ((oi + 1u) * (m_inner + 1u) <= (ii + 1u) * (n_outer + "
         "1u)));\n";
  out << "      if (step_outer) {\n";
  out << "        out_mesh.set_index(pi * 3u + 0u, oi);\n";
  out << "        out_mesh.set_index(pi * 3u + 1u, oi + 1u);\n";
  out << "        out_mesh.set_index(pi * 3u + 2u, inner_base + ii);\n";
  out << "        ++oi;\n";
  out << "      } else {\n";
  out << "        out_mesh.set_index(pi * 3u + 0u, oi);\n";
  out << "        out_mesh.set_index(pi * 3u + 1u, inner_base + ii + 1u);\n";
  out << "        out_mesh.set_index(pi * 3u + 2u, inner_base + ii);\n";
  out << "        ++ii;\n";
  out << "      }\n";
  out << "      ++pi;\n";
  out << "    }\n";
  out << "  }\n";
  out << "}\n\n";

  // 3. Mesh Shader (Lines): kLinePatch tessellation calling guest xenos_domain_eval().
  out << std::format("[[mesh]] void {}(\n", tess_line_mesh_entry_point_name);
  out << "    XelloTessLineMeshOutput out_mesh,\n";
  out << "    const object_data XelloTessObjectPayload& payload [[payload]],\n";
  out << "    uint mesh_tg_id [[threadgroup_position_in_grid]],\n";
  out << "    uint tid [[thread_position_in_threadgroup]],\n";
  out << std::format("    constant XelloSystemConstants& sys [[buffer({})]],\n",
                     system_constants_buffer_index);
  out << std::format("    constant float4* float_consts [[buffer({})]],\n",
                     float_constants_buffer_index);
  out << std::format("    constant XelloFetchConstants& fetch_consts [[buffer({})]],\n",
                     fetch_constants_buffer_index);
  out << std::format("    device {}uint* guest_ram [[buffer({})]]{}\n",
                     memexport_active ? "" : "const ", guest_ram_buffer_index,
                     !tm_decls.empty() ? "," : ") {");
  for (std::size_t i = 0U; i < tm_decls.size(); ++i) {
    out << tm_decls[i] << ((i + 1U < tm_decls.size()) ? ",\n" : ") {\n");
  }
  out << "  if (mesh_tg_id >= payload.total_mesh_tgs) {\n";
  out << "    if (tid == 0u) { out_mesh.set_primitive_count(0u); }\n";
  out << "    return;\n";
  out << "  }\n";
  out << "  const uint segs = clamp(payload.edge_segs.x, 1u, kXenosTessMaxLevel);\n";
  out << "  const uint v_count = segs + 1u;\n";
  out << "  if (tid == 0u) { out_mesh.set_primitive_count(segs); }\n";
  out << "  for (uint vi = tid; vi < v_count; vi += 32u) {\n";
  out << "    const float u = xenos_tess_eval_coord(vi, segs, payload.clamped_edge_factors.x, "
         "payload.tess_mode);\n";
  out << "    const float3 dom = float3(u, 0.0f, 0.0f);\n";
  out << "    const float3 dom_r0 = xenos_tess_build_domain_r0(\n";
  out << "        payload.patch_topology, payload.patch_index, payload.is_cp_indexed, dom);\n";
  out << "    const float4 dom_idx = xenos_tess_build_domain_indices(\n";
  out << "        payload.patch_topology, payload.patch_index, payload.cp_indices,\n";
  out << "        payload.is_cp_indexed, dom);\n";
  out << std::format("    out_mesh.set_vertex(vi, xenos_tess_to_stage_out({}({})));\n",
                     domain_fn_name, tm_args);
  out << "  }\n";
  out << "  for (uint si = tid; si < segs; si += 32u) {\n";
  out << "    out_mesh.set_index(si * 2u + 0u, si);\n";
  out << "    out_mesh.set_index(si * 2u + 1u, si + 1u);\n";
  out << "  }\n";
  out << "}\n";
}

void EmitTessComputeEntry(const EmitterContext& ctx, std::string_view entry,
                          std::string_view domain_fn_name, std::ostringstream& out) {
  const ShaderMetadata& meta = ctx.module.metadata;
  const bool memexport_active = ctx.memexport_active;
  out << '\n';
  out << std::format("kernel void {}(\n", entry);
  out << "    uint2 gid [[thread_position_in_grid]],\n";
  out << std::format("    constant XelloSystemConstants& sys [[buffer({})]],\n",
                     system_constants_buffer_index);
  out << std::format("    constant float4* float_consts [[buffer({})]],\n",
                     float_constants_buffer_index);
  out << std::format("    constant XelloFetchConstants& fetch_consts [[buffer({})]],\n",
                     fetch_constants_buffer_index);
  out << std::format("    device {}uint* guest_ram [[buffer({})]],\n",
                     memexport_active ? "" : "const ", guest_ram_buffer_index);
  out << std::format("    constant XelloTessDrawParams& tess_params [[buffer({})]],\n",
                     tess_draw_params_buffer_index);
  std::vector<std::string> k_decls;
  std::string k_args = "dom_r0, dom_idx, sys, float_consts, fetch_consts, guest_ram";
  for (const auto& tb : meta.texture_bindings) {
    k_decls.push_back(std::format("    {} tex_{} [[texture({})]]", TextureTypeMsl(tb.dimension),
                                  tb.fetch_slot, texture_binding_base + tb.fetch_slot));
    k_args += std::format(", tex_{}", tb.fetch_slot);
  }
  for (const std::uint32_t vf_slot : ctx.used_rgb_vfetch_slots) {
    k_decls.push_back(
        std::format("    texture_buffer<float, access::read> vfetch_rgb_{} [[texture({})]]",
                    vf_slot, vfetch_texture_buffer_base + vf_slot));
    k_args += std::format(", vfetch_rgb_{}", vf_slot);
  }
  for (const std::uint32_t smp_slot : ctx.used_samplers) {
    k_decls.push_back(std::format("    sampler smp_{} [[sampler({})]]", smp_slot,
                                  sampler_binding_base + smp_slot));
    k_args += std::format(", smp_{}", smp_slot);
  }
  out << std::format("    device const uint* tess_immediate_data [[buffer({})]]{}\n",
                     tess_immediate_buffer_index, !k_decls.empty() ? "," : ") {");
  for (std::size_t i = 0U; i < k_decls.size(); ++i) {
    out << k_decls[i] << ((i + 1U < k_decls.size()) ? ",\n" : ") {\n");
  }
  out << "  const uint local_vtx = gid.x;\n";
  out << "  const uint patch_id = gid.y;\n";
  out << "  if (patch_id >= tess_params.patch_count) {\n";
  out << "    return;\n";
  out << "  }\n";
  out << "  float4 raw_edges = float4(tess_params.uniform_tess_level);\n";
  out << "  float raw_u = tess_params.uniform_tess_level;\n";
  out << "  float raw_v = tess_params.uniform_tess_level;\n";
  out << "  if (tess_params.tess_mode == kXenosTessModeAdaptive) {\n";
  out << "    if ((tess_params.flags & kXenosTessFlagAdaptiveGuestFactors) != 0u) {\n";
  out << "      xenos_tess_read_adaptive_factors(guest_ram, tess_immediate_data, tess_params,\n";
  out << "                                       patch_id, raw_edges, raw_u, raw_v);\n";
  out << "    } else {\n";
  out << "      raw_edges = tess_params.edge_factors;\n";
  out << "      raw_u = tess_params.inside_factor_u;\n";
  out << "      raw_v = tess_params.inside_factor_v;\n";
  out << "    }\n";
  out << "    if (xenos_tess_adaptive_patch_culled(tess_params.patch_topology, raw_edges)) {\n";
  out << "      return;\n";
  out << "    }\n";
  out << "  }\n";
  out << "  const float cu = xenos_tess_clamp_factor(\n";
  out << "      (tess_params.patch_topology == 2u && tess_params.tess_mode == "
         "kXenosTessModeAdaptive)\n";
  out << "          ? raw_edges.x : raw_u,\n";
  out << "      tess_params.min_tess_level, tess_params.max_tess_level);\n";
  out << "  const float cv = xenos_tess_clamp_factor(raw_v, tess_params.min_tess_level,\n";
  out << "                                           tess_params.max_tess_level);\n";
  out << "  const uint nu = xenos_tess_factor_to_segments(cu, tess_params.tess_mode);\n";
  out << "  const uint nv = xenos_tess_factor_to_segments(cv, tess_params.tess_mode);\n";
  out << "  float3 dom = float3(0.0f);\n";
  out << "  if (tess_params.patch_topology == kXenosTessTopoTriangle) {\n";
  out << "    const uint verts_per_patch = ((nu + 1u) * (nu + 2u)) / 2u;\n";
  out << "    if (local_vtx >= verts_per_patch) { return; }\n";
  out << "    uint row = 0u;\n";
  out << "    uint rem = local_vtx;\n";
  out << "    while (row <= nu && rem >= (nu - row + 1u)) {\n";
  out << "      rem -= (nu - row + 1u);\n";
  out << "      ++row;\n";
  out << "    }\n";
  out << "    const uint col = rem;\n";
  out << "    const uint a_idx = (nu >= (row + col)) ? (nu - row - col) : 0u;\n";
  out << "    const float w_raw = xenos_tess_eval_coord(row, nu, cu, tess_params.tess_mode);\n";
  out << "    const float v_raw = xenos_tess_eval_coord(col, nu, cu, tess_params.tess_mode);\n";
  out << "    const float u_raw = xenos_tess_eval_coord(a_idx, nu, cu, tess_params.tess_mode);\n";
  out << "    const float sum = max(u_raw + v_raw + w_raw, 1e-6f);\n";
  out << "    dom = float3(u_raw / sum, v_raw / sum, w_raw / sum);\n";
  out << "  } else if (tess_params.patch_topology == kXenosTessTopoQuad) {\n";
  out << "    const uint verts_per_patch = (nu + 1u) * (nv + 1u);\n";
  out << "    if (local_vtx >= verts_per_patch) { return; }\n";
  out << "    const uint iu = local_vtx % (nu + 1u);\n";
  out << "    const uint iv = local_vtx / (nu + 1u);\n";
  out << "    dom = float3(xenos_tess_eval_coord(iu, nu, cu, tess_params.tess_mode),\n";
  out << "                 xenos_tess_eval_coord(iv, nv, cv, tess_params.tess_mode), 0.0f);\n";
  out << "  } else {\n";
  out << "    const uint verts_per_patch = nu + 1u;\n";
  out << "    if (local_vtx >= verts_per_patch) { return; }\n";
  out << "    dom = float3(xenos_tess_eval_coord(local_vtx, nu, cu, tess_params.tess_mode), "
         "0.0f, "
         "0.0f);\n";
  out << "  }\n";
  out << "  uint patch_index = 0u;\n";
  out << "  uint4 cp_indices = uint4(0u);\n";
  out << "  uint is_cp_indexed = 0u;\n";
  out << "  xenos_tess_resolve_patch_indices(guest_ram, tess_immediate_data, tess_params,\n";
  out << "                                   patch_id, patch_index, cp_indices, "
         "is_cp_indexed);\n";
  out << "  const float3 dom_r0 = xenos_tess_build_domain_r0(\n";
  out << "      tess_params.patch_topology, patch_index, is_cp_indexed, dom);\n";
  out << "  const float4 dom_idx = xenos_tess_build_domain_indices(\n";
  out << "      tess_params.patch_topology, patch_index, cp_indices, is_cp_indexed, dom);\n";
  out << std::format("  (void){}({});\n", domain_fn_name, k_args);
  out << "}\n";
}

}  // namespace xello::gpu::ucode::detail
