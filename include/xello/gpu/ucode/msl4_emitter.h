// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/gpu/ucode/ucode_analyzer.h"
#include "xello/gpu/ucode/ucode_decoder.h"
#include "xello/gpu/ucode/ucode_ir.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xello::gpu {
class RegisterFile;
}  // namespace xello::gpu

namespace xello::gpu::ucode {

// =============================================================================
// Canonical Metal 4.1 Bindless Argument-Table Contract (Shared with metal4!)
// =============================================================================
//
// Buffer bindings in MTL4ArgumentTable (vertex, fragment, mesh & compute stages):
//   [[buffer(0)]] constant XelloSystemConstants& sys    (400 bytes, 16-byte aligned)
//   [[buffer(1)]] constant float4* float_consts          (256 x float4 per stage)
//   [[buffer(2)]] constant XelloFetchConstants& fetch_consts (1344 bytes: vfetch + tfetch +
//   memexport)
//   [[buffer(3)]] device [const] uint32_t* guest_ram     (zero-copy 512 MiB UMA buffer;
//                                                         automatically non-const when memexport
//                                                         active)
//   [[buffer(4)]] constant XelloRovOmParams& rov_params (Tier-B ROV fragment shaders only, 128 B)
//   [[buffer(5)]] device uint32_t* edram_rov_buffer [[raster_order_group(0)]]
//                                                        (Tier-B ROV 10 MiB raw eDRAM buffer)
//   [[buffer(6)]] constant XelloMeshDrawParams& mesh_params (GAP-07 mesh VS entry only, 64 B)
//                 OR constant XelloTessDrawParams& tess_params (guest tessellation Object/CS, 80 B)
//   [[buffer(7)]] device const uint32_t* mesh_immediate_indices / tess_immediate_data
//
// Texture & Sampler bindings in MTL4ArgumentTable / MTLTextureViewPool:
//   [[texture(0..31)]]   texture1d / texture2d / texture3d / texturecube
//                        (only declared for texture slots actually used by the shader)
//   [[texture(32..127)]] Optional Phase 5 read-only texture_buffer<float, access::read>
//                        views for packed 3-component Metal 4.1 RGB8/16/32* vfetch streams
//                        (slot = vfetch_texture_buffer_base + vfetch_slot)
//   [[sampler(0..15)]]   sampler (slot = texture_fetch_slot & 15, only used slots declared)
//
inline constexpr std::uint32_t system_constants_buffer_index = 0U;
inline constexpr std::uint32_t float_constants_buffer_index = 1U;
inline constexpr std::uint32_t fetch_constants_buffer_index = 2U;
inline constexpr std::uint32_t guest_ram_buffer_index = 3U;
inline constexpr std::uint32_t rov_om_params_buffer_index = 4U;
inline constexpr std::uint32_t rov_edram_buffer_index = 5U;
// Tier-B ROV fragment-stage atomic occlusion sample counter (uint64 slot; unused in VS/Mesh).
inline constexpr std::uint32_t rov_occlusion_buffer_index = 6U;

inline constexpr std::uint32_t texture_binding_base = 0U;
inline constexpr std::uint32_t max_texture_bindings = 32U;
inline constexpr std::uint32_t vfetch_texture_buffer_base = 32U;
inline constexpr std::uint32_t sampler_binding_base = 0U;
inline constexpr std::uint32_t max_sampler_bindings = 16U;

// Bit 15 in XelloSystemConstantsLayout::edram_blend_control[i] enables programmable Tile Memory
// blending in pixel shaders emitted with a non-kNone EdramBlendMode and
// enable_programmable_blend_read == true. Bits [4:0]/[7:5]/[12:8] encode color src/op/dst and
// bits [20:16]/[23:21]/[28:24] encode alpha src/op/dst (matching Xenos RB_BLENDCONTROL).
inline constexpr std::uint32_t edram_blend_control_enable_bit = 1U << 15U;

// Packs Xenos RB_BLENDCONTROL fields into XelloSystemConstantsLayout::edram_blend_control[i].
[[nodiscard]] constexpr std::uint32_t PackEdramBlendControl(
    bool blend_enabled, std::uint8_t color_src_blend, std::uint8_t color_comb_fcn,
    std::uint8_t color_dest_blend, std::uint8_t alpha_src_blend, std::uint8_t alpha_comb_fcn,
    std::uint8_t alpha_dest_blend) noexcept {
  return (static_cast<std::uint32_t>(color_src_blend & 0x1FU) << 0U) |
         (static_cast<std::uint32_t>(color_comb_fcn & 0x7U) << 5U) |
         (static_cast<std::uint32_t>(color_dest_blend & 0x1FU) << 8U) |
         (blend_enabled ? edram_blend_control_enable_bit : 0U) |
         (static_cast<std::uint32_t>(alpha_src_blend & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(alpha_comb_fcn & 0x7U) << 21U) |
         (static_cast<std::uint32_t>(alpha_dest_blend & 0x1FU) << 24U);
}

// Per-render-target Apple Silicon Programmable Blending & Xenos eDRAM quantization mode.
enum class EdramBlendMode : std::uint8_t {
  kNone = 0U,              // Standard fixed-function hardware blending
  k7e3ClampQuantize = 1U,  // Xenos 7e3 FP10: clamp [0, 31.875], 7-bit mantissa + 2-bit alpha
  kPwlGamma = 2U,          // Xenos 4-segment PWL linear <-> gamma curve blending & encode
  k16Expand = 3U,          // Xenos EDRAM 16_16 / 16_16_16_16_EXPAND signed [-32, 32] quantize
};

// Describes a packed 3-component vertex stream bound as a Metal 4.1 read-only
// texture_buffer<float, access::read> at [[texture(vfetch_texture_buffer_base + fetch_slot)]].
struct RgbVFetchBinding {
  std::uint32_t fetch_slot = 0U;
  std::uint32_t texture_index = 0U;
  VertexFormat format = VertexFormat::kUndefined;
  std::uint8_t stride_dwords = 0U;
  std::int32_t offset_dwords = 0;
  bool is_signed = false;
  bool is_normalized = true;
  bool uses_computed_index = false;

  [[nodiscard]] constexpr bool operator==(const RgbVFetchBinding&) const noexcept = default;
};

// Host/GPU shared layout for [[buffer(0)]] XelloSystemConstants (16-byte aligned).
//
// VS epilogue contract (applied by every translated vertex shader / mesh callable, in order,
// after the guest writes oPos; ALL viewport, window-offset, half-pixel, dx_clip_space_def and
// reversed-Z math is folded by the host into ndc_xy_* / ndc_z_*):
//   if (d3d9_state_flags & d3d9_flag_vtx_w_reciprocal) pos.w   = 1 / pos.w;  // VTX_W0_FMT == 0
//   if (d3d9_state_flags & d3d9_flag_vtx_xy_fmt)       pos.xy *= pos.w;      // XY pre-divided
//   if (d3d9_state_flags & d3d9_flag_vtx_z_fmt)        pos.z  *= pos.w;      // Z pre-divided
//   pos.xy = pos.xy * ndc_xy_scale + ndc_xy_offset * pos.w;
//   pos.z  = pos.z  * ndc_z_scale  + ndc_z_offset  * pos.w;
// PS prologue (param_gen): r[param_gen_pos] = { VPOS.x | facing sign bit, VPOS.y, sprite.s,
// sprite.t } with VPOS = stage_in.position.xy - (pix_center == D3D ? 0.5 : 0.0) - window_offset.
// PS epilogue (Tier-A): alpha test of color0.a vs alpha_test_ref when d3d9_flag_alpha_test_enable.
struct alignas(16) XelloSystemConstantsLayout {
  // Raw signed PA_CL_VPORT_{X,Y,Z}{SCALE,OFFSET} (informational; not applied by the emitter).
  std::array<float, 4U> viewport_scale = {1.0F, 1.0F, 1.0F, 1.0F};
  std::array<float, 4U> viewport_offset = {0.0F, 0.0F, 0.0F, 0.0F};
  float ndc_z_scale = 1.0F;
  float ndc_z_offset = 0.0F;
  // VGT_INDX_OFFSET (D3D BaseVertexIndex); applied exactly once in the VS prologue (r0.x).
  // Metal draws MUST pass baseVertex:0 / vertexStart:0.
  std::int32_t vfetch_base_vertex = 0;
  float alpha_test_ref = 0.0F;
  // Host-defined (legacy) per-draw pixel offset; not consumed by emitted MSL.
  std::array<float, 2U> pixel_pos_offset = {0.0F, 0.0F};
  // Reserved alignment padding (previously single-RT edram_format_flags & lossy RGBA8 blend color;
  // replaced by per-RT edram_blend_control[4] at offset 384 and FP32 blend_constant at offset 368).
  std::uint32_t reserved_0 = 0U;
  std::uint32_t padding_0 = 0U;
  // 256 bool constants packed into 8 x uint32_t (bit i => bool constant i).
  std::array<std::uint32_t, 8U> bool_constants = {};
  // 32 loop constants (bits[7:0]=count, bits[15:8]=start, bits[23:16]=step [signed]).
  std::array<std::uint32_t, 32U> loop_constants = {};
  // ---- D3D9 / Xenos fixed-function state (offset 224) ----
  // d3d9_flag_* bitmask (see PackD3D9StateFlags). 0 = alpha test off, D3D pixel center,
  // XY/Z divided by W in hardware, shader exports W (not 1/W).
  std::uint32_t d3d9_state_flags = 0U;
  std::uint32_t padding_1 = 0U;
  // Signed clip-space XY transform folded by the host (viewport sign flips, VTE enables, window
  // offset, half-pixel, screen-space -> NDC for pre-transformed vertices).
  std::array<float, 2U> ndc_xy_scale = {1.0F, 1.0F};
  std::array<float, 2U> ndc_xy_offset = {0.0F, 0.0F};
  // Pixels subtracted from the fragment position to recover guest VPOS (= window offset the
  // host actually applied to geometry, else 0).
  std::array<float, 2U> window_offset = {0.0F, 0.0F};
  // ---- D3D9-GAP-10 User Clip Planes & D3D9-GAP-08 BC1-3 PWL Gamma (offset 256) ----
  // 6 x float4 clip-space plane equations PA_CL_UCP_{0..5}_{X,Y,Z,W} (0x2140..0x2157).
  std::array<std::array<float, 4U>, 6U> user_clip_planes = {};
  // Bits [5:0] = PA_CL_CLIP_CNTL::ucp_ena (0 when clip_disable == 1);
  // Bit  [6]   = PA_CL_CLIP_CNTL::ucp_cull_only_ena.
  std::uint32_t user_clip_plane_mask = 0U;
  // Per-texture-slot (bits [31:0]) post-sample Xenos 4-segment PWL gamma-to-linear decode mask
  // for BC1-BC3 textures with SQ_TEX_0 sign_x/y/z == TextureSign::kGamma (3).
  std::uint32_t texture_pwl_gamma_mask = 0U;
  // Signed 8-bit RB_COLOR_INFO::color_exp_bias per RT (byte N = RT N, range [-32, +31]),
  // applied via ldexp(out.colorN, int4(eb)) in the PS epilogue AFTER alpha test & PS memexport.
  std::uint32_t rt_color_exp_bias_packed = 0U;
  std::uint32_t padding_2 = 0U;
  // Unclamped IEEE FP32 RB_BLEND_{RED,GREEN,BLUE,ALPHA} constant blend color for HDR 7e3 /
  // 16_16_16_16_FLOAT / 16_EXPAND programmable Tile Memory blending (offset 368).
  std::array<float, 4U> blend_constant = {0.0F, 0.0F, 0.0F, 0.0F};
  // Per-RT packed RB_BLENDCONTROL words (PackEdramBlendControl) for Tier-A Apple Silicon
  // programmable Tile Memory blending on RT0..RT3 (offset 384; zero cross-RT contamination).
  std::array<std::uint32_t, max_color_targets> edram_blend_control = {0U, 0U, 0U, 0U};
};

[[nodiscard]] constexpr std::uint32_t PackRtColorExpBiases(std::int32_t eb0, std::int32_t eb1 = 0,
                                                           std::int32_t eb2 = 0,
                                                           std::int32_t eb3 = 0) noexcept {
  const auto pack1 = [](std::int32_t v) noexcept -> std::uint32_t {
    return static_cast<std::uint32_t>(static_cast<std::uint8_t>(v));
  };
  return pack1(eb0) | (pack1(eb1) << 8U) | (pack1(eb2) << 16U) | (pack1(eb3) << 24U);
}

static_assert(sizeof(XelloSystemConstantsLayout) == 400U,
              "XelloSystemConstantsLayout size must match MSL struct layout (400 bytes).");
static_assert(offsetof(XelloSystemConstantsLayout, bool_constants) == 64U);
static_assert(offsetof(XelloSystemConstantsLayout, loop_constants) == 96U);
static_assert(offsetof(XelloSystemConstantsLayout, d3d9_state_flags) == 224U);
static_assert(offsetof(XelloSystemConstantsLayout, ndc_xy_scale) == 232U);
static_assert(offsetof(XelloSystemConstantsLayout, ndc_xy_offset) == 240U);
static_assert(offsetof(XelloSystemConstantsLayout, window_offset) == 248U);
static_assert(offsetof(XelloSystemConstantsLayout, user_clip_planes) == 256U);
static_assert(offsetof(XelloSystemConstantsLayout, user_clip_plane_mask) == 352U);
static_assert(offsetof(XelloSystemConstantsLayout, texture_pwl_gamma_mask) == 356U);
static_assert(offsetof(XelloSystemConstantsLayout, rt_color_exp_bias_packed) == 360U);
static_assert(offsetof(XelloSystemConstantsLayout, blend_constant) == 368U);
static_assert(offsetof(XelloSystemConstantsLayout, edram_blend_control) == 384U);

// XelloSystemConstantsLayout::d3d9_state_flags bits.
inline constexpr std::uint32_t d3d9_flag_alpha_test_enable = 1U << 0U;  // RB_COLORCONTROL b3
inline constexpr std::uint32_t d3d9_flag_alpha_func_shift = 1U;         // RB_COLORCONTROL [2:0]
inline constexpr std::uint32_t d3d9_flag_alpha_func_mask = 0x7U << 1U;  // Xenos CompareFunction
inline constexpr std::uint32_t d3d9_flag_pix_center_ogl = 1U << 4U;     // PA_SU_VTX_CNTL b0
inline constexpr std::uint32_t d3d9_flag_vtx_xy_fmt = 1U << 5U;         // PA_CL_VTE_CNTL b8
inline constexpr std::uint32_t d3d9_flag_vtx_z_fmt = 1U << 6U;          // PA_CL_VTE_CNTL b9
inline constexpr std::uint32_t d3d9_flag_vtx_w_reciprocal = 1U << 7U;   // !PA_CL_VTE_CNTL b10
// Informational (already folded into ndc_z_* / ndc_xy_offset by the host; never re-applied).
inline constexpr std::uint32_t d3d9_flag_dx_clip_space_def = 1U << 8U;         // PA_CL_CLIP_CNTL
inline constexpr std::uint32_t d3d9_flag_half_pixel_offset_enable = 1U << 9U;  // gpu CVar
inline constexpr std::uint32_t d3d9_flag_provoking_vtx_last = 1U << 10U;  // PA_SU_SC_MODE_CNTL b19
inline constexpr std::uint32_t d3d9_flat_interp_shift = 16U;  // [31:16] flat interpolator mask

[[nodiscard]] constexpr std::uint32_t PackD3D9StateFlags(
    bool alpha_test_enable, std::uint32_t alpha_func, bool pix_center_ogl, bool vtx_xy_fmt,
    bool vtx_z_fmt, bool vtx_w0_fmt, bool dx_clip_space_def, bool half_pixel_offset_enable,
    bool provoking_vtx_last = false, std::uint16_t flat_interp_mask = 0U) noexcept {
  return (alpha_test_enable ? d3d9_flag_alpha_test_enable : 0U) |
         ((alpha_func & 0x7U) << d3d9_flag_alpha_func_shift) |
         (pix_center_ogl ? d3d9_flag_pix_center_ogl : 0U) |
         (vtx_xy_fmt ? d3d9_flag_vtx_xy_fmt : 0U) | (vtx_z_fmt ? d3d9_flag_vtx_z_fmt : 0U) |
         (vtx_w0_fmt ? 0U : d3d9_flag_vtx_w_reciprocal) |
         (dx_clip_space_def ? d3d9_flag_dx_clip_space_def : 0U) |
         (half_pixel_offset_enable ? d3d9_flag_half_pixel_offset_enable : 0U) |
         (provoking_vtx_last ? d3d9_flag_provoking_vtx_last : 0U) |
         (static_cast<std::uint32_t>(flat_interp_mask) << d3d9_flat_interp_shift);
}

// Packs d3d9_state_flags straight from the guest register file (RB_COLORCONTROL alpha test,
// PA_SU_VTX_CNTL pixel center, PA_CL_VTE_CNTL vertex formats, PA_CL_CLIP_CNTL clip space).
[[nodiscard]] std::uint32_t PackD3D9StateFlags(const RegisterFile& regs,
                                               bool half_pixel_offset_enable) noexcept;

// Populates XelloSystemConstantsLayout::user_clip_planes and user_clip_plane_mask directly from
// PA_CL_UCP_{0..5}_{X,Y,Z,W} and PA_CL_CLIP_CNTL in the guest register file.
void PopulateUserClipPlanes(const RegisterFile& regs, XelloSystemConstantsLayout* out) noexcept;

// Per-interpolator (16 bits) MSL qualification masks derived from SQ_INTERPOLATOR_CNTL +
// SQ_CONTEXT_MISC + RB_SURFACE_INFO.
struct InterpolatorQualifierMasks {
  std::uint16_t flat_mask = 0U;
  std::uint16_t centroid_mask = 0U;

  [[nodiscard]] constexpr bool operator==(const InterpolatorQualifierMasks&) const noexcept =
      default;
};

[[nodiscard]] InterpolatorQualifierMasks ComputeInterpolatorQualifierMasks(
    const RegisterFile& regs) noexcept;

// =============================================================================
// GAP-07 Mesh Callable VS Contract ([[buffer(6)]] XelloMeshDrawParams)
// =============================================================================
// EmitOptions::emit_mesh_callable_vs emits `inline XelloVsEvalOut xenos_vs_eval_vertex(...)`
// (the complete guest VS + epilogue) plus
//   [[mesh]] void xenos_vs_mesh_main(XelloMeshOutput m,
//       uint lid [[thread_index_in_threadgroup]], uint prim_id [[threadgroup_position_in_grid]],
//       buffers 0..3 (as the VS), constant XelloMeshDrawParams& mesh_params [[buffer(6)]],
//       <same texture/sampler bindings as the VS>)
// Dispatch: drawMeshThreadgroups:(primitive_count,1,1) threadsPerObjectThreadgroup:(1,1,1)
// threadsPerMeshThreadgroup:(4,1,1), no object stage, maxTotalThreadsPerMeshThreadgroup = 4.
// Output vertices carry [[position]], every VS interpolator (`[[user(interpN)]]`) and
// `float2 point_coord [[user(xello_point_coord)]]` (point-sprite (s,t), else 0).
inline constexpr std::uint32_t mesh_draw_params_buffer_index = 6U;
inline constexpr std::uint32_t mesh_immediate_indices_buffer_index = 7U;
inline constexpr std::uint32_t mesh_threads_per_threadgroup = 4U;

inline constexpr std::uint32_t mesh_kind_rectangle_list = 0U;  // 3 verts/prim, v3 extrapolated
inline constexpr std::uint32_t mesh_kind_quad_list = 1U;       // 4 verts/prim
inline constexpr std::uint32_t mesh_kind_point_list = 2U;      // 1 vert/prim, sprite expansion

inline constexpr std::uint32_t mesh_flag_indexed = 1U << 0U;
inline constexpr std::uint32_t mesh_flag_index32 = 1U << 1U;
inline constexpr std::uint32_t mesh_flag_reset_enabled = 1U << 2U;
inline constexpr std::uint32_t mesh_flag_immediate_indices = 1U << 3U;
inline constexpr std::uint32_t mesh_flag_provoking_vtx_last = 1U << 4U;

struct alignas(16) XelloMeshDrawParamsLayout {
  std::uint32_t primitive_kind = mesh_kind_rectangle_list;  // mesh_kind_*
  std::uint32_t flags = 0U;                                 // mesh_flag_*
  std::uint32_t index_base_bytes = 0U;  // Guest physical byte address of the index buffer
  std::uint32_t index_endian = 0U;      // Xenos Endian of the index buffer (0..3)
  std::uint32_t index_count = 0U;       // Valid indices (guards OOB primitive fetch)
  std::uint32_t primitive_count = 0U;
  std::uint32_t reset_index = 0xFFFFFFFFU;  // Primitive containing it is skipped when enabled
  std::uint32_t padding0 = 0U;
  std::array<float, 2U> point_size_px = {1.0F, 1.0F};       // PA_SU_POINT_SIZE (diameter, w/h)
  std::array<float, 2U> point_minmax_px = {0.0F, 4096.0F};  // PA_SU_POINT_MINMAX (diameter)
  std::array<float, 2U> viewport_size_px = {1.0F, 1.0F};    // Bound MTLViewport extent
  std::array<std::uint32_t, 2U> padding1 = {0U, 0U};
};

static_assert(sizeof(XelloMeshDrawParamsLayout) == 64U,
              "XelloMeshDrawParamsLayout size must match MSL struct layout (64 bytes).");

// =============================================================================
// Guest Domain-Shader Hardware Tessellation Contract ([[buffer(6)]] XelloTessDrawParams)
// =============================================================================
// EmitOptions::emit_tess_mesh_vs emits `inline XelloDomainVertexOut xenos_domain_eval(...)` plus
// an Object shader (`xenos_tess_object_main`) and Mesh shaders (`xenos_tess_tri_mesh_main` /
// `xenos_tess_line_mesh_main`) driving MTL4MeshRenderPipelineDescriptor directly with the guest's
// translated PS (all 16 StageInOut interpolators + optional clip_dist[6], Tier-A and Tier-B ROV).
// Combined `tessellation_domain_mode && compute_memexport_mode` emits `xenos_domain_eval(...)`
// plus a 2D compute kernel (`gid = (local_vtx, patch_id)`) reading XelloTessDrawParams (including
// per-patch adaptive factors from guest RAM) for rasterization-disabled tessellation + memexport.
inline constexpr std::uint32_t tess_draw_params_buffer_index = 6U;
inline constexpr std::uint32_t tess_immediate_buffer_index = 7U;
inline constexpr std::uint32_t tess_object_threads_per_threadgroup = 1U;
inline constexpr std::uint32_t tess_mesh_threads_per_threadgroup = 32U;
inline constexpr std::uint32_t tess_max_mesh_grid_tgs = 64U;

inline constexpr std::uint32_t tess_topo_triangle = 0U;
inline constexpr std::uint32_t tess_topo_quad = 1U;
inline constexpr std::uint32_t tess_topo_line = 2U;

inline constexpr std::uint32_t tess_mode_discrete = 0U;
inline constexpr std::uint32_t tess_mode_continuous = 1U;
inline constexpr std::uint32_t tess_mode_adaptive = 2U;

inline constexpr std::uint32_t tess_flag_indexed = 1U << 0U;
inline constexpr std::uint32_t tess_flag_index32 = 1U << 1U;
inline constexpr std::uint32_t tess_flag_adaptive_guest_factors = 1U << 2U;
inline constexpr std::uint32_t tess_flag_immediate_data = 1U << 3U;
inline constexpr std::uint32_t tess_flag_patch_index_from_ib = 1U << 4U;
inline constexpr std::uint32_t tess_flag_cp_indexed_patches = 1U << 5U;

struct alignas(16) XelloTessDrawParamsLayout {
  std::uint32_t patch_topology = tess_topo_triangle;  // tess_topo_*
  std::uint32_t tess_mode = tess_mode_discrete;       // VGT_HOS_CNTL[1:0]
  std::uint32_t patch_count = 0U;
  std::uint32_t flags = 0U;  // tess_flag_*

  std::uint32_t index_base_bytes = 0U;  // Guest physical byte offset of index buffer
  std::uint32_t index_endian = 0U;      // Endian (0..3) of index buffer
  std::uint32_t index_count = 0U;       // Valid element count in index/adaptive buffer
  std::int32_t base_vertex = 0;         // VGT_INDX_OFFSET

  float min_tess_level = 1.0F;                        // VGT_HOS_MIN_TESS_LEVEL
  float max_tess_level = 16.0F;                       // VGT_HOS_MAX_TESS_LEVEL
  float uniform_tess_level = 1.0F;                    // Discrete/Continuous uniform factor
  std::uint32_t adaptive_factors_stride_floats = 6U;  // 1, 2, 3, 4, or 6 floats per patch

  std::array<float, 4U> edge_factors = {1.0F, 1.0F, 1.0F, 1.0F};

  float inside_factor_u = 1.0F;
  float inside_factor_v = 1.0F;
  std::uint32_t adaptive_factors_base_bytes = 0U;  // Guest physical byte offset of factor buffer
  std::uint32_t adaptive_factors_endian = 0U;      // Endian (0..3) of factor buffer
};

static_assert(sizeof(XelloTessDrawParamsLayout) == 80U,
              "XelloTessDrawParamsLayout size must match MSL struct layout (80 bytes).");

struct alignas(16) XelloTessObjectPayloadLayout {
  std::uint32_t patch_index = 0U;
  std::uint32_t patch_topology = tess_topo_triangle;
  std::uint32_t tess_mode = tess_mode_discrete;
  std::uint32_t is_adaptive_mismatched = 0U;

  std::array<std::uint32_t, 4U> edge_segs = {1U, 1U, 1U, 1U};

  std::uint32_t inside_seg_u = 1U;
  std::uint32_t inside_seg_v = 1U;
  std::uint32_t tiles_u = 1U;
  std::uint32_t tiles_v = 1U;

  std::array<float, 4U> clamped_edge_factors = {1.0F, 1.0F, 1.0F, 1.0F};

  float clamped_inside_u = 1.0F;
  float clamped_inside_v = 1.0F;
  std::uint32_t interior_tg_count = 1U;
  std::uint32_t total_mesh_tgs = 1U;

  // Authentic ATI Xenos R500 CP-indexed patch indices (up to 4 CPs per patch in r[1]).
  std::array<std::uint32_t, 4U> cp_indices = {0U, 0U, 0U, 0U};
  std::uint32_t is_cp_indexed = 0U;
  std::uint32_t pad0 = 0U;
  std::uint32_t pad1 = 0U;
  std::uint32_t pad2 = 0U;
};

static_assert(sizeof(XelloTessObjectPayloadLayout) == 112U,
              "XelloTessObjectPayloadLayout size must match MSL struct layout (112 bytes).");

// 6-bit Xenos memexport element formats (matching Xenos ColorFormat / VertexFormat codes).
enum class MemExportFormat : std::uint8_t {
  kUndefined = 0x00U,
  k_8_8_8_8 = 0x06U,
  k_2_10_10_10 = 0x07U,
  k_10_11_11 = 0x10U,
  k_11_11_10 = 0x11U,
  k_16_16 = 0x19U,
  k_16_16_16_16 = 0x1AU,
  k_16_16_FLOAT = 0x1FU,
  k_16_16_16_16_FLOAT = 0x20U,
  k_32_FLOAT = 0x24U,
  k_32_32_FLOAT = 0x25U,
  k_32_32_32_32_FLOAT = 0x26U,
  k_32_32_32_FLOAT = 0x39U,
};

[[nodiscard]] constexpr std::uint32_t MemExportFormatDwordCount(MemExportFormat fmt) noexcept {
  switch (fmt) {
    case MemExportFormat::k_8_8_8_8:
    case MemExportFormat::k_2_10_10_10:
    case MemExportFormat::k_10_11_11:
    case MemExportFormat::k_11_11_10:
    case MemExportFormat::k_16_16:
    case MemExportFormat::k_16_16_FLOAT:
    case MemExportFormat::k_32_FLOAT:
      return 1U;
    case MemExportFormat::k_16_16_16_16:
    case MemExportFormat::k_16_16_16_16_FLOAT:
    case MemExportFormat::k_32_32_FLOAT:
      return 2U;
    case MemExportFormat::k_32_32_32_FLOAT:
      return 3U;
    case MemExportFormat::k_32_32_32_32_FLOAT:
    default:
      return 4U;
  }
}

// High-level descriptor for a Xenos memexport stream packed into
// XelloFetchConstantsLayout::memexport_streams[0..3].
struct MemExportStreamDesc {
  std::uint32_t base_address_bytes =
      0U;                           // Physical byte address in 512 MiB UMA guest RAM (4B aligned)
  std::uint32_t max_elements = 0U;  // Strict element bound (0 disables writes)
  MemExportFormat format = MemExportFormat::k_32_32_32_32_FLOAT;
  Endian endian = Endian::k8in32;
  bool is_signed = false;
  bool is_normalized = true;
  bool swap_rb = false;
  std::uint8_t element_stride_dwords = 0U;  // 0 => tightly packed (MemExportFormatDwordCount)
  std::int8_t exp_adjust = 0;               // Optional power-of-2 scale before packing

  [[nodiscard]] constexpr bool operator==(const MemExportStreamDesc&) const noexcept = default;
};

[[nodiscard]] constexpr std::array<std::uint32_t, 4U> PackMemExportStreamConstant(
    const MemExportStreamDesc& desc) noexcept {
  const std::uint32_t base_dwords = (desc.base_address_bytes >> 2U) & 0x07FFFFFFU;
  const std::uint32_t word_z = (static_cast<std::uint32_t>(desc.format) & 0x3FU) |
                               ((static_cast<std::uint32_t>(desc.endian) & 0x3U) << 6U) |
                               (desc.is_signed ? (1U << 8U) : 0U) |
                               (desc.is_normalized ? (1U << 9U) : 0U) |
                               (desc.swap_rb ? (1U << 10U) : 0U) |
                               (static_cast<std::uint32_t>(desc.element_stride_dwords) << 16U);
  const auto word_w = static_cast<std::uint32_t>(static_cast<std::uint8_t>(desc.exp_adjust));
  return {base_dwords, desc.max_elements, word_z, word_w};
}

// Guest physical byte range dirtied by an active memexport stream, used by Metal4GraphicsSystem
// for Metal4BarrierTracker + DirtyTracker + MTLSharedEvent coherence.
struct MemExportDirtyRange {
  std::uint32_t physical_base_bytes = 0U;
  std::uint32_t size_bytes = 0U;
  std::uint8_t stream_index = 0U;

  [[nodiscard]] constexpr bool operator==(const MemExportDirtyRange&) const noexcept = default;
};

[[nodiscard]] constexpr MemExportDirtyRange ComputeMemExportDirtyRange(
    const std::array<std::uint32_t, 4U>& stream_const, std::uint8_t stream_index) noexcept {
  const std::uint32_t base_dwords = stream_const[0] & 0x07FFFFFFU;
  const std::uint32_t max_elems = stream_const[1];
  if (max_elems == 0U) {
    return MemExportDirtyRange{
        .physical_base_bytes = base_dwords << 2U,
        .size_bytes = 0U,
        .stream_index = stream_index,
    };
  }
  const auto fmt = static_cast<MemExportFormat>(stream_const[2] & 0x3FU);
  const std::uint32_t natural_dwords = MemExportFormatDwordCount(fmt);
  const std::uint32_t explicit_stride = (stream_const[2] >> 16U) & 0xFFU;
  const std::uint32_t stride_dwords = (explicit_stride != 0U) ? explicit_stride : natural_dwords;
  const std::uint64_t base_bytes = static_cast<std::uint64_t>(base_dwords) << 2ULL;
  const std::uint64_t uma_limit = 512ULL * 1024ULL * 1024ULL;
  const std::uint64_t max_bytes = (base_bytes < uma_limit) ? (uma_limit - base_bytes) : 0ULL;
  const std::uint64_t req_bytes =
      static_cast<std::uint64_t>(max_elems) * static_cast<std::uint64_t>(stride_dwords) * 4ULL;
  const std::uint64_t clamped_bytes = (req_bytes < max_bytes) ? req_bytes : max_bytes;
  return MemExportDirtyRange{
      .physical_base_bytes = static_cast<std::uint32_t>(base_bytes),
      .size_bytes = static_cast<std::uint32_t>(clamped_bytes),
      .stream_index = stream_index,
  };
}

// Emitted memexport barrier & coherence metadata for Metal4GraphicsSystem.
struct MemExportEmitInfo {
  bool active = false;                         // Shader emits writable guest_ram scatter-writes
  bool requires_device_alias_barrier = false;  // Emit MTL4VisibilityOptionDevice | ResourceAlias
  bool requires_shared_event_signal = false;   // Signal MTLSharedEvent when CPU reads output
  std::uint8_t stream_mask = 0U;               // Bit N (0..3) => fetch_consts.memexport_streams[N]
  std::uint8_t data_register_mask = 0U;        // Bit M (0..4) => eM0..eM4 written
  std::array<std::int16_t, max_memexport_streams> stream_const_indices = {-1, -1, -1, -1};

  [[nodiscard]] constexpr bool operator==(const MemExportEmitInfo&) const noexcept = default;
};

// Bitmask flags for XelloRovOmParamsLayout::flags (Tier-B Bit-Exact ROV Output-Merger).
inline constexpr std::uint32_t rov_om_flag_depth_column_swap = 1U << 0U;
inline constexpr std::uint32_t rov_om_flag_raw_depth_control = 1U << 1U;
inline constexpr std::uint32_t rov_om_flag_depth_format_20e4 = 1U << 2U;
inline constexpr std::uint32_t rov_om_flag_round_20e4_nearest_even = 1U << 3U;
inline constexpr std::uint32_t rov_om_flag_depth_bounds_enable = 1U << 4U;
inline constexpr std::uint32_t rov_om_flag_alpha_test_enable = 1U << 5U;
inline constexpr std::uint32_t rov_om_flag_alpha_func_shift = 6U;
inline constexpr std::uint32_t rov_om_flag_alpha_func_mask = 0x7U << 6U;
inline constexpr std::uint32_t rov_om_flag_poly_offset_front_enable = 1U << 9U;
inline constexpr std::uint32_t rov_om_flag_poly_offset_back_enable = 1U << 10U;
inline constexpr std::uint32_t rov_om_flag_poly_offset_separate_back = 1U << 11U;
// S6-GPU-04: Increment [[buffer(6)]] atomic occlusion sample counter by passed MSAA samples.
inline constexpr std::uint32_t rov_om_flag_occlusion_query_enable = 1U << 12U;

// Host/GPU shared layout for [[buffer(4)]] XelloRovOmParams (Tier-B Bit-Exact ROV Output-Merger).
struct alignas(16) XelloRovOmParamsLayout {
  // Bits [15:0] = 32-bpp tile pitch; bits [31:16] = optional exact 64-bpp tile pitch (0 => 2x).
  std::uint32_t edram_pitch_tiles = 16U;
  std::uint32_t msaa_samples = 0U;     // 0=1x, 1=2x, 2=4x
  std::uint32_t color_rt_mask = 0x1U;  // 4-bit active RT mask
  // When rov_om_flag_raw_depth_control is set, holds raw 32-bit Xenos RB_DEPTHCONTROL
  // (b0=stencil_en, b1=z_en, b2=z_wr, b[6:4]=z_func, b7=bf_en, b[19:8]=front stencil,
  // b[31:20]=back stencil). Otherwise legacy compact: b0=test, b1=write, b[4:2]=cmp, b5=is_d24fs8.
  std::uint32_t depth_control = 0U;
  std::uint32_t depth_edram_base = 720U;  // Tile base for depth/stencil
  std::array<std::uint32_t, max_color_targets> color_edram_base = {0U, 0U, 0U, 0U};
  std::array<std::uint32_t, max_color_targets> color_formats = {0U, 0U, 0U, 0U};
  std::array<std::uint32_t, max_color_targets> color_write_masks = {0xFU, 0xFU, 0xFU, 0xFU};
  std::array<std::uint32_t, max_color_targets> blend_controls = {0U, 0U, 0U, 0U};
  std::uint32_t reserved_0 = 0U;
  std::uint32_t flags = rov_om_flag_depth_column_swap;  // rov_om_flag_* bitmask
  // Bits [23:0] = raw RB_STENCILREFMASK (ref[7:0], read_mask[15:8], write_mask[23:16]).
  // Bits [31:24] = top 8 bits of 24-bit depth_bounds_min (20e4 or UNORM24).
  std::uint32_t stencil_ref_mask = 0U;
  // Bits [23:0] = raw RB_STENCILREFMASK_BF (ref[7:0], read_mask[15:8], write_mask[23:16]).
  // Bits [31:24] = top 8 bits of 24-bit depth_bounds_max (20e4 or UNORM24).
  std::uint32_t stencil_ref_mask_bf = 0U;
  // Bits [15:0] = low 16 bits of 24-bit depth_bounds_min; [31:16] = low 16 bits of max.
  std::uint32_t depth_bounds_lo16 = 0U;
  // Full IEEE FP32 PA_SU_POLY_OFFSET_{FRONT,BACK}_SCALE (or half2(front, back) when
  // rov_om_flag_poly_offset_separate_back is set).
  float poly_offset_scale = 0.0F;
  // Full IEEE FP32 PA_SU_POLY_OFFSET_{FRONT,BACK}_OFFSET (or half2(front, back) when
  // rov_om_flag_poly_offset_separate_back is set).
  float poly_offset_offset = 0.0F;
  // Unclamped IEEE FP32 RB_BLEND_{RED,GREEN,BLUE,ALPHA} constant blend color (offset 112).
  std::array<float, 4U> blend_constant = {0.0F, 0.0F, 0.0F, 0.0F};

  constexpr void SetStencilRefMask(std::uint32_t front_raw, std::uint32_t back_raw) noexcept {
    stencil_ref_mask = (stencil_ref_mask & 0xFF000000U) | (front_raw & 0x00FFFFFFU);
    stencil_ref_mask_bf = (stencil_ref_mask_bf & 0xFF000000U) | (back_raw & 0x00FFFFFFU);
  }

  constexpr void SetDepthBoundsD24(std::uint32_t min_d24, std::uint32_t max_d24) noexcept {
    const std::uint32_t min_clamped = min_d24 & 0x00FFFFFFU;
    const std::uint32_t max_clamped = max_d24 & 0x00FFFFFFU;
    stencil_ref_mask = (stencil_ref_mask & 0x00FFFFFFU) | ((min_clamped >> 16U) << 24U);
    stencil_ref_mask_bf = (stencil_ref_mask_bf & 0x00FFFFFFU) | ((max_clamped >> 16U) << 24U);
    depth_bounds_lo16 = (min_clamped & 0xFFFFU) | ((max_clamped & 0xFFFFU) << 16U);
  }

  [[nodiscard]] constexpr std::uint32_t DepthBoundsMinD24() const noexcept {
    return ((stencil_ref_mask >> 24U) << 16U) | (depth_bounds_lo16 & 0xFFFFU);
  }

  [[nodiscard]] constexpr std::uint32_t DepthBoundsMaxD24() const noexcept {
    return ((stencil_ref_mask_bf >> 24U) << 16U) | (depth_bounds_lo16 >> 16U);
  }

  constexpr void SetAlphaTest(bool enable, std::uint8_t compare_func) noexcept {
    flags &= ~(rov_om_flag_alpha_test_enable | rov_om_flag_alpha_func_mask);
    if (enable) {
      flags |= rov_om_flag_alpha_test_enable |
               ((static_cast<std::uint32_t>(compare_func) & 0x7U) << rov_om_flag_alpha_func_shift);
    }
  }

  constexpr void SetPolygonOffset(bool front_enable, bool back_enable, float scale,
                                  float offset) noexcept {
    flags &= ~(rov_om_flag_poly_offset_front_enable | rov_om_flag_poly_offset_back_enable |
               rov_om_flag_poly_offset_separate_back);
    if (front_enable) {
      flags |= rov_om_flag_poly_offset_front_enable;
    }
    if (back_enable) {
      flags |= rov_om_flag_poly_offset_back_enable;
    }
    poly_offset_scale = scale;
    poly_offset_offset = offset;
  }

  constexpr void SetEdramPitchTiles(std::uint32_t pitch_32bpp, std::uint32_t pitch_64bpp) noexcept {
    edram_pitch_tiles = (pitch_32bpp & 0xFFFFU) | ((pitch_64bpp & 0xFFFFU) << 16U);
  }
};

static_assert(sizeof(XelloRovOmParamsLayout) == 128U,
              "XelloRovOmParamsLayout size must match MSL struct layout (128 bytes).");
static_assert(offsetof(XelloRovOmParamsLayout, blend_constant) == 112U);

// Host/GPU shared layout for [[buffer(2)]] XelloFetchConstants (16-byte aligned).
// Each vertex fetch entry is a uint2 (offset 0, 768 bytes):
//   x: base_address (physical byte offset into guest_ram, 4-byte aligned)
//   y: bits[29:0] = size_in_dwords, bits[31:30] = Endian mode (0=none, 1=8in16, 2=8in32, 3=16in32)
// Each texture fetch entry is a uint4 (offset 768, 512 bytes):
//   x: width | (height << 16)
//   y: depth | (mip_levels << 16)
//   z: format_flags | (endian << 8) | PackTextureFetchZBiasMask(post_sample_bias_mask4)
//      | (vol_point_override ? texture_fetch_z_vol_point_bit : 0)
//      | PackTextureFetchZExpAdjust(shader_exp_adjust) (bits [22:17] = signed 6-bit exp_adjust)
//   w: PackTextureFetchMetaWord(swizzle12, lod_bias_raw_10bit, clamp_x, clamp_y, clamp_z,
//                               post_sample_pwl_gamma):
//        bits [11:0]  = 12-bit swizzle (TextureFetchConstant::swizzle())
//        bits [21:12] = 10-bit signed 5.5 fixed-point sampler lod_bias_raw (/ 32.0f)
//        bits [24:22] = clamp_x (SQ_TEX_0 [12:10])
//        bits [27:25] = clamp_y (SQ_TEX_0 [15:13])
//        bits [30:28] = clamp_z (SQ_TEX_0 [18:16])
//        bit  [31]    = post-sample Xenos 4-segment PWL gamma-to-linear decode flag (OR'd with
//                       XelloSystemConstantsLayout::texture_pwl_gamma_mask bit slot)
inline constexpr std::uint32_t texture_fetch_z_bias_mask_shift = 12U;
inline constexpr std::uint32_t texture_fetch_z_vol_point_bit = 1U << 16U;
inline constexpr std::uint32_t texture_fetch_z_exp_adjust_shift = 17U;
inline constexpr std::uint32_t texture_fetch_meta_pwl_gamma_bit = 1U << 31U;

[[nodiscard]] constexpr std::uint32_t PackTextureFetchZBiasMask(std::uint32_t mask4) noexcept {
  return (mask4 & 0xFU) << texture_fetch_z_bias_mask_shift;
}

[[nodiscard]] constexpr std::uint32_t PackTextureFetchZExpAdjust(std::int32_t exp_adjust) noexcept {
  return (static_cast<std::uint32_t>(exp_adjust) & 0x3FU) << texture_fetch_z_exp_adjust_shift;
}

[[nodiscard]] constexpr std::uint32_t PackTextureFetchMetaWord(
    std::uint32_t swizzle12, std::int32_t lod_bias_raw_10bit = 0, std::uint32_t clamp_x = 0U,
    std::uint32_t clamp_y = 0U, std::uint32_t clamp_z = 0U,
    bool post_sample_pwl_gamma = false) noexcept {
  return (swizzle12 & 0xFFFU) | ((static_cast<std::uint32_t>(lod_bias_raw_10bit) & 0x3FFU) << 12U) |
         ((clamp_x & 0x7U) << 22U) | ((clamp_y & 0x7U) << 25U) | ((clamp_z & 0x7U) << 28U) |
         (post_sample_pwl_gamma ? texture_fetch_meta_pwl_gamma_bit : 0U);
}
// Each memexport stream entry is a uint4 (offset 1280, 64 bytes; packed via
// PackMemExportStreamConstant):
//   x: base_address_dwords (physical byte offset >> 2, masked to 0x07FFFFFF)
//   y: max_elements (strict bounds guard; 0 disables writes)
//   z: bits[5:0]=MemExportFormat, bits[7:6]=Endian, b8=signed, b9=norm, b10=swap_rb,
//   b[23:16]=stride w: bits[7:0]=signed int8 exp_adjust
struct alignas(16) XelloFetchConstantsLayout {
  std::array<std::array<std::uint32_t, 2U>, max_vertex_fetch_slots> vertex_fetch = {};
  std::array<std::array<std::uint32_t, 4U>, max_texture_fetch_slots> texture_fetch = {};
  std::array<std::array<std::uint32_t, 4U>, max_memexport_streams> memexport_streams = {};
};

static_assert(sizeof(XelloFetchConstantsLayout) == 1344U,
              "XelloFetchConstantsLayout size must match MSL struct layout (1344 bytes).");

struct EmitOptions {
  // Entry point function name. When empty, defaults to "xenos_vs_main" / "xenos_ps_main".
  std::string entry_point_name;

  // Phase 5 hook: when true, emit Metal 4.1 read-only texture_buffer<float, access::read>
  // bindings (MTLPixelFormatRGB8/16/32*) for packed 3-component vfetch streams.
  bool use_rgb_texture_buffers_vfetch = false;

  // Emit [[invariant]] on StageInOut::position for multi-pass Z-prepass depth invariance
  // (paired with MTLCompileOptions.preserveInvariance = YES).
  bool enable_invariant_position = true;

  // Include concise Xenos slot comments in generated MSL 4.1 for debugging / golden inspection.
  bool emit_debug_comments = true;

  // When true, declare all 16 interpolators in StageInOut so arbitrary VS/PS pairs link
  // directly even if the PS consumes a strict subset of VS outputs.
  bool emit_all_interpolators = false;

  // Phase 5 Apple Silicon Programmable Blending ([[color(n)]]) for pixel shaders:
  // Default eDRAM quantization/blend mode applied to every active RT whose bit is set in
  // edram_blend_rt_mask and whose per-RT entry in rt_blend_modes is kNone.
  EdramBlendMode edram_blend_mode = EdramBlendMode::kNone;

  // 4-bit mask (bit N => RT N) selecting which color targets inherit edram_blend_mode.
  std::uint8_t edram_blend_rt_mask = 0xFU;

  // Per-RT eDRAM format quantization/blending overrides (takes precedence over edram_blend_mode).
  std::array<EdramBlendMode, max_color_targets> rt_blend_modes = {
      EdramBlendMode::kNone,
      EdramBlendMode::kNone,
      EdramBlendMode::kNone,
      EdramBlendMode::kNone,
  };

  // When true (default), pixel shaders with a non-kNone EdramBlendMode declare programmable
  // destination color reads (`float4 dst_colorN [[color(N)]]`) so RGBA16Float attachments execute
  // exact Xenos 7e3 / PWL / 16_EXPAND blending directly inside Apple Silicon's on-chip Tile Memory.
  // When false, only output clamping/quantization/PWL encoding is emitted.
  bool enable_programmable_blend_read = true;

  // Phase 7: Enable zero-copy UMA memexport lowering (auto-activated whenever a vertex or pixel
  // shader uses AllocType::kMemory / eA / eM0..eM4). Automatically switches `guest_ram`
  // [[buffer(3)]] to writable `device uint*` and populates EmitResult::memexport_info so
  // Metal4GraphicsSystem emits MTL4VisibilityOptionDevice | ResourceAlias barriers and signals
  // MTLSharedEvent when CPU reads occur.
  bool enable_memexport = true;

  // Phase 7: Emit a rasterization-disabled `vertex void` entry point (`xenos_vs_memexport_main`)
  // for Xenos `EdramMode::kNop` render-pass memexport draws (`rasterizationEnabled = NO`),
  // satisfying Apple Silicon AGX G18G (no return struct, zero writable-resource
  // warnings).
  bool rasterization_disabled_memexport = false;

  // Phase 7: Emit a compute kernel (`kernel void`) entry point for rasterization-disabled vertex
  // memexport / GPU skinning / tessellation+memexport dispatch via MTL4ComputeCommandEncoder.
  bool compute_memexport_mode = false;

  // Phase 7: Emit a callable MSL 4.1 domain-evaluation helper function (`inline
  // XelloDomainVertexOut xenos_domain_eval(...)`) for Xenos hardware tessellation callable from
  // `tess_patch_mesh.metal` or compute tessellation+memexport kernels.
  bool tessellation_domain_mode = false;

  // Phase 7: Emit a Tier-B Bit-Exact ROV fragment shader variant returning `void` that writes
  // RT0..RT3 + depth/kill into `device uint* edram_rov_buffer [[buffer(5), raster_order_group(0)]]`
  // via `xenos_rov_edram_om_commit(...)` instead of hardware `[[color(n)]]` attachments.
  bool rov_edram_mode = false;

  // GAP-07: For vertex shaders, emit the guest VS as a callable `xenos_vs_eval_vertex(...)` plus a
  // complete `[[mesh]] void xenos_vs_mesh_main(...)` entry point that expands Xenos rectangle
  // lists (v3 = va + vb - vc across position and all interpolators), quad lists and sized point
  // sprites (oPts or PA_SU_POINT_SIZE clamped to PA_SU_POINT_MINMAX) for
  // MTL4MeshRenderPipelineDescriptor, linking directly with the guest's translated PS.
  // Implies emit_all_interpolators for the mesh vertex output.
  bool emit_mesh_callable_vs = false;

  // Sprint #11: For vertex shaders, emit the guest domain VS (`inline XelloDomainVertexOut
  // xenos_domain_eval(...)`) together with an Object shader (`xenos_tess_object_main`) and Mesh
  // shaders (`xenos_tess_tri_mesh_main` + `xenos_tess_line_mesh_main`) driving Metal 4.1
  // MTL4MeshRenderPipelineDescriptor across all 16 StageInOut interpolators and linking directly
  // with the guest's translated PS (Tier-A and Tier-B ROV). Implies tessellation_domain_mode and
  // emit_all_interpolators.
  bool emit_tess_mesh_vs = false;

  // D3D9-GAP-03: Pixel shader VPOS/VFACE generation (SQ_PROGRAM_CNTL::param_gen). When true,
  // the PS prologue writes r[param_gen_pos] (SQ_CONTEXT_MISC::param_gen_pos) =
  //   x = |VPOS.x| with the sign bit set for back faces (VFACE), y = VPOS.y,
  //   z/w = point-sprite (s, t) when ps_point_sprite_coord_input, else 0.
  bool param_gen_enable = false;
  std::uint8_t param_gen_pos = 0U;

  // Pixel shaders: declare `float2 point_coord [[user(xello_point_coord)]]` in StageInOut (fed by
  // the GAP-07 mesh point-sprite path) and route it into the param_gen z/w channels.
  bool ps_point_sprite_coord_input = false;

  // D3D9-GAP-05: Tier-A fixed-function alpha test epilogue on non-ROV pixel shaders, gated at
  // runtime by sys.d3d9_state_flags (alpha_test_enable + 3-bit alpha_func vs alpha_test_ref).
  bool emit_alpha_test = true;

  // D3D9-GAP-10: Emit `float clip_dist[6] [[clip_distance]];` on vertex / mesh-callable VS
  // outputs when PA_CL_CLIP_CNTL::ucp_ena != 0 && !clip_disable.
  bool emit_user_clip_planes = false;

  // Per-interpolator (bits [15:0]) MSL qualifier masks derived from SQ_INTERPOLATOR_CNTL +
  // SQ_CONTEXT_MISC (bit i in flat_mask emits [[flat]], taking precedence over centroid_mask
  // which emits [[centroid_perspective]]).
  std::uint16_t interpolator_flat_mask = 0U;
  std::uint16_t interpolator_centroid_mask = 0U;

  // PA_SU_SC_MODE_CNTL::provoking_vtx_last (bit 19): when true (or set dynamically in
  // XelloMeshDrawParams::flags / XelloSystemConstants::d3d9_state_flags), mesh-callable
  // primitive decomposition selects the last vertex of the quad/rect (`v3` / `v2`) as Metal's
  // first-vertex [[flat]] provoking vertex while preserving exact CW/CCW winding.
  bool provoking_vtx_last = false;

  // Tier-A Dual-Source SRC1 blending on RT0: routes guest oC0 -> [[color(0), index(0)]] and
  // oC1 -> [[color(0), index(1)]] (or local src1 when RT0 uses programmable Tile Memory blending).
  bool dual_source_blend_rt0 = false;

  [[nodiscard]] constexpr EdramBlendMode EffectiveEdramBlendMode(
      std::uint32_t rt_index) const noexcept {
    if (rt_index >= max_color_targets || ((edram_blend_rt_mask & (1U << rt_index)) == 0U)) {
      return EdramBlendMode::kNone;
    }
    if (rt_blend_modes[rt_index] != EdramBlendMode::kNone) {
      return rt_blend_modes[rt_index];
    }
    if (edram_blend_mode != EdramBlendMode::kNone) {
      return edram_blend_mode;
    }
    return EdramBlendMode::kNone;
  }
};

using MslEmitOptions = EmitOptions;
using Msl4EmitOptions = EmitOptions;

inline constexpr std::string_view mesh_vs_entry_point_name = "xenos_vs_mesh_main";
inline constexpr std::string_view mesh_vs_eval_function_name = "xenos_vs_eval_vertex";
inline constexpr std::string_view tess_object_entry_point_name = "xenos_tess_object_main";
inline constexpr std::string_view tess_tri_mesh_entry_point_name = "xenos_tess_tri_mesh_main";
inline constexpr std::string_view tess_line_mesh_entry_point_name = "xenos_tess_line_mesh_main";
inline constexpr std::string_view tess_compute_entry_point_name = "xenos_tess_memexport_main";

struct EmitResult {
  bool ok = false;
  std::string msl_source;
  std::string entry_point_name;
  std::vector<RgbVFetchBinding> rgb_vfetch_bindings;
  std::uint8_t programmable_blend_rt_mask = 0U;
  MemExportEmitInfo memexport_info{};
  bool uses_rov_edram = false;
  bool is_tessellation_domain = false;
  bool is_compute_memexport = false;
  bool is_rasterization_disabled_memexport = false;
  bool is_mesh_callable_vs = false;  // entry_point_name == xenos_vs_mesh_main (or override)
  bool is_tess_mesh_vs = false;      // emits xenos_tess_object_main + tri/line mesh shaders
  bool uses_param_gen = false;
  std::vector<std::string> warnings;
  std::string error;
};

struct CompiledShader {
  bool ok = false;
  DecodedShader decoded{};
  ShaderModule ir_module{};
  std::string msl_source;
  std::string entry_point_name;
  std::vector<RgbVFetchBinding> rgb_vfetch_bindings;
  std::uint8_t programmable_blend_rt_mask = 0U;
  MemExportEmitInfo memexport_info{};
  bool uses_rov_edram = false;
  bool is_tessellation_domain = false;
  bool is_compute_memexport = false;
  bool is_rasterization_disabled_memexport = false;
  bool is_mesh_callable_vs = false;
  bool is_tess_mesh_vs = false;
  bool uses_param_gen = false;
  std::vector<std::string> warnings;
  std::string error;
};

// Emits clean, warning-free Metal Shading Language 4.1 (MTLLanguageVersion4_1) directly from
// a structured ShaderModule.
[[nodiscard]] EmitResult EmitMsl4(const ShaderModule& module, const EmitOptions& options = {});

// End-to-end compilation helper: UCODE dwords -> DecodedShader -> SSA IR -> Optimize -> MSL 4.1.
[[nodiscard]] CompiledShader CompileUcodeToMsl4(std::span<const std::uint32_t> dwords,
                                                ShaderType type,
                                                const EmitOptions& emit_options = {},
                                                DecodeOptions decode_options = {},
                                                AnalyzeOptions analyze_options = {});

}  // namespace xello::gpu::ucode
