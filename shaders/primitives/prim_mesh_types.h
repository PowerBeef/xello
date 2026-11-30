// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Shared C++23 / MSL 4.1 POD parameter and object->mesh payload layouts for
// Metal 4.1 Object + Mesh primitive expansion and Xenos hardware tessellation:
//   - shaders/primitives/prim_rect_quad_mesh.metal
//   - shaders/primitives/prim_point_sprite_mesh.metal
//   - shaders/primitives/tess_patch_mesh.metal
//
// Buffer Binding Contract (MTL4ArgumentTable):
//   Object + Mesh stages (MTLRenderStageObject | MTLRenderStageMesh):
//     [[buffer(0)]] constant PrimRectQuadParams / PrimPointSpriteParams / TessPatchParams& params
//     [[buffer(1)]] device const uint* guest_ram   (zero-copy 512 MiB UMA buffer)
//     [[buffer(2)]] constant float4* float_consts  (optional 256 x float4 domain constants)
//   Built-in default Fragment stage (MTLRenderStageFragment):
//     [[buffer(0)]] constant PrimRectQuadParams / PrimPointSpriteParams / TessPatchParams& params
//   Compute Tessellation + Memexport fallback (MTL4ComputeCommandEncoder):
//     [[buffer(0)]] constant TessPatchParams& params
//     [[buffer(1)]] device uint* guest_ram         (read control points & scatter-write memexport)
//     [[buffer(2)]] constant float4* float_consts

#pragma once

#if defined(__METAL_VERSION__)

#include <metal_stdlib>

#define XMETAL_SHADERS_NS_BEGIN
#define XMETAL_SHADERS_NS_END
#define XMETAL_CONSTEXPR constant
#define XMETAL_ALIGN16 alignas(16)
#define XMETAL_U32 uint
#define XMETAL_I32 int
#define XMETAL_F32 float
#define XMETAL_F32X4 metal::float4
#define XMETAL_U32X4 metal::uint4

#else

#include <array>
#include <cstddef>
#include <cstdint>

#define XMETAL_SHADERS_NS_BEGIN namespace xmetal::gpu::shaders {
#define XMETAL_SHADERS_NS_END }
#define XMETAL_CONSTEXPR inline constexpr
#define XMETAL_ALIGN16 alignas(16)
#define XMETAL_U32 std::uint32_t
#define XMETAL_I32 std::int32_t
#define XMETAL_F32 float
#define XMETAL_F32X4 std::array<float, 4U>
#define XMETAL_U32X4 std::array<std::uint32_t, 4U>

#endif

XMETAL_SHADERS_NS_BEGIN

// =============================================================================
// Shared Hardware & Dispatch Limits (Apple9+ / Metal 4.1 Mesh Shader Budgets)
// =============================================================================

XMETAL_CONSTEXPR XMETAL_U32 k_prim_guest_ram_byte_mask = 0x1FFFFFFFU;
XMETAL_CONSTEXPR XMETAL_U32 k_prim_guest_ram_dword_mask = 0x07FFFFFFU;

// Rect/Quad/PointSprite Object & Mesh threadgroup batching limits:
//   - 1 Object TG (32 threads) processes 32 primitives, compacts valid non-reset primitives
//     into [[payload]], and spawns ceil(valid / 16) Mesh TGs (at most 2 Mesh TGs).
//   - 1 Mesh TG handles up to 16 primitives -> 64 vertices (5,120 B) & 32 triangles (<< 16 KiB).
XMETAL_CONSTEXPR XMETAL_U32 k_prim_mesh_prims_per_object_tg = 32U;
XMETAL_CONSTEXPR XMETAL_U32 k_prim_mesh_prims_per_mesh_tg = 16U;
XMETAL_CONSTEXPR XMETAL_U32 k_prim_mesh_max_vertices = 64U;
XMETAL_CONSTEXPR XMETAL_U32 k_prim_mesh_max_primitives = 32U;

// Hardware Tessellation Mesh threadgroup tiling limits:
//   - Quad patches partition into 8x8 sub-tiles (<= 81 vertices, <= 128 triangles per Mesh TG).
//   - Triangle patches partition into 8-row bands (<= 117 vertices, <= 192 triangles per Mesh TG).
//   - Line patches emit up to 16 segments (<= 17 vertices, <= 16 line primitives per Mesh TG).
XMETAL_CONSTEXPR XMETAL_U32 k_tess_tile_size = 8U;
XMETAL_CONSTEXPR XMETAL_U32 k_tess_max_vertices = 128U;
XMETAL_CONSTEXPR XMETAL_U32 k_tess_max_primitives = 200U;
XMETAL_CONSTEXPR XMETAL_U32 k_tess_line_max_vertices = 64U;
XMETAL_CONSTEXPR XMETAL_U32 k_tess_line_max_primitives = 64U;
XMETAL_CONSTEXPR XMETAL_U32 k_tess_max_level = 16U;
XMETAL_CONSTEXPR XMETAL_U32 k_tess_max_control_points = 16U;

// =============================================================================
// Topology, Mode & Flag Bitmasks
// =============================================================================

// PrimRectQuadParams::topology
XMETAL_CONSTEXPR XMETAL_U32 k_prim_topo_rect_list = 0U;
XMETAL_CONSTEXPR XMETAL_U32 k_prim_topo_quad_list = 1U;

// PrimRectQuadParams::diag_convention
XMETAL_CONSTEXPR XMETAL_U32 k_rect_diag_auto = 0U;
XMETAL_CONSTEXPR XMETAL_U32 k_rect_diag_v1_v2 = 1U;  // v3 = v1 + v2 - v0
XMETAL_CONSTEXPR XMETAL_U32 k_rect_diag_v0_v2 = 2U;  // v3 = v0 + v2 - v1
XMETAL_CONSTEXPR XMETAL_U32 k_rect_diag_v0_v1 = 3U;  // v3 = v0 + v1 - v2

// PrimRectQuadParams::flags & PrimPointSpriteParams::flags
XMETAL_CONSTEXPR XMETAL_U32 k_prim_flag_indexed = 1U << 0U;
XMETAL_CONSTEXPR XMETAL_U32 k_prim_flag_index_32 = 1U << 1U;
XMETAL_CONSTEXPR XMETAL_U32 k_prim_flag_reset_enabled = 1U << 2U;
XMETAL_CONSTEXPR XMETAL_U32 k_prim_flag_has_color_attr = 1U << 3U;
XMETAL_CONSTEXPR XMETAL_U32 k_prim_flag_has_uv_attr = 1U << 4U;
XMETAL_CONSTEXPR XMETAL_U32 k_prim_flag_has_extra_attr = 1U << 5U;
XMETAL_CONSTEXPR XMETAL_U32 k_prim_flag_per_vertex_psize = 1U << 6U;
XMETAL_CONSTEXPR XMETAL_U32 k_prim_flag_flip_viewport_y = 1U << 7U;
XMETAL_CONSTEXPR XMETAL_U32 k_prim_flag_output_uv_as_color = 1U << 8U;
XMETAL_CONSTEXPR XMETAL_U32 k_prim_flag_apply_viewport_xform = 1U << 9U;

// TessPatchParams::patch_topology
XMETAL_CONSTEXPR XMETAL_U32 k_tess_topo_triangle = 0U;
XMETAL_CONSTEXPR XMETAL_U32 k_tess_topo_quad = 1U;
XMETAL_CONSTEXPR XMETAL_U32 k_tess_topo_line = 2U;

// TessPatchParams::tess_mode (matches VGT_HOS_CNTL[1:0])
XMETAL_CONSTEXPR XMETAL_U32 k_tess_mode_discrete = 0U;
XMETAL_CONSTEXPR XMETAL_U32 k_tess_mode_continuous = 1U;
XMETAL_CONSTEXPR XMETAL_U32 k_tess_mode_adaptive = 2U;

// TessPatchParams::eval_mode
XMETAL_CONSTEXPR XMETAL_U32 k_tess_eval_linear = 0U;
XMETAL_CONSTEXPR XMETAL_U32 k_tess_eval_phong = 1U;
XMETAL_CONSTEXPR XMETAL_U32 k_tess_eval_bezier = 2U;
XMETAL_CONSTEXPR XMETAL_U32 k_tess_eval_xenos_hook = 3U;

// TessPatchParams::flags
XMETAL_CONSTEXPR XMETAL_U32 k_tess_flag_indexed = 1U << 0U;
XMETAL_CONSTEXPR XMETAL_U32 k_tess_flag_index_32 = 1U << 1U;
XMETAL_CONSTEXPR XMETAL_U32 k_tess_flag_adaptive_guest_factors = 1U << 2U;
XMETAL_CONSTEXPR XMETAL_U32 k_tess_flag_has_normal_attr = 1U << 3U;
XMETAL_CONSTEXPR XMETAL_U32 k_tess_flag_has_uv_attr = 1U << 4U;
XMETAL_CONSTEXPR XMETAL_U32 k_tess_flag_has_color_attr = 1U << 5U;
XMETAL_CONSTEXPR XMETAL_U32 k_tess_flag_memexport = 1U << 6U;
XMETAL_CONSTEXPR XMETAL_U32 k_tess_flag_visualize_domain_uv = 1U << 7U;

// =============================================================================
// Shared Parameter & Object->Mesh Payload Structures (16-Byte Aligned)
// =============================================================================

struct XMETAL_ALIGN16 PrimRectQuadParams {
  XMETAL_U32 vertex_base_bytes;
  XMETAL_U32 vertex_stride_bytes;
  XMETAL_U32 vertex_endian;
  XMETAL_U32 index_base_bytes;

  XMETAL_U32 index_endian;
  XMETAL_U32 index_count;
  XMETAL_U32 primitive_count;
  XMETAL_I32 base_vertex;

  XMETAL_U32 reset_index;
  XMETAL_U32 topology;
  XMETAL_U32 diag_convention;
  XMETAL_U32 flags;

  XMETAL_U32 pos_offset_bytes;
  XMETAL_U32 color_offset_bytes;
  XMETAL_U32 uv_offset_bytes;
  XMETAL_U32 extra_offset_bytes;

  XMETAL_F32 viewport_width;
  XMETAL_F32 viewport_height;
  XMETAL_U32 reserved_0;
  XMETAL_U32 reserved_1;

  XMETAL_F32X4 default_color;
};

struct XMETAL_ALIGN16 RectQuadObjectPayload {
  XMETAL_U32 valid_prim_count;
  XMETAL_U32 first_prim_id;
  XMETAL_U32 reserved_0;
  XMETAL_U32 reserved_1;

  XMETAL_U32X4 prim_indices[32];
};

struct XMETAL_ALIGN16 PrimPointSpriteParams {
  XMETAL_U32 vertex_base_bytes;
  XMETAL_U32 vertex_stride_bytes;
  XMETAL_U32 vertex_endian;
  XMETAL_U32 index_base_bytes;

  XMETAL_U32 index_endian;
  XMETAL_U32 point_count;
  XMETAL_I32 base_vertex;
  XMETAL_U32 reset_index;

  XMETAL_U32 pos_offset_bytes;
  XMETAL_U32 color_offset_bytes;
  XMETAL_U32 psize_offset_bytes;
  XMETAL_U32 flags;

  XMETAL_F32 point_width_px;
  XMETAL_F32 point_height_px;
  XMETAL_F32 min_size_px;
  XMETAL_F32 max_size_px;

  XMETAL_F32 viewport_width;
  XMETAL_F32 viewport_height;
  XMETAL_U32 reserved_0;
  XMETAL_U32 reserved_1;

  XMETAL_F32X4 default_color;
};

struct XMETAL_ALIGN16 PointSpriteObjectPayload {
  XMETAL_U32 valid_point_count;
  XMETAL_U32 reserved_0;
  XMETAL_U32 reserved_1;
  XMETAL_U32 reserved_2;

  XMETAL_U32 point_vertex_indices[32];
  XMETAL_F32 point_width_px[32];
  XMETAL_F32 point_height_px[32];
};

struct XMETAL_ALIGN16 TessPatchParams {
  XMETAL_U32 vertex_base_bytes;
  XMETAL_U32 vertex_stride_bytes;
  XMETAL_U32 vertex_endian;
  XMETAL_U32 index_base_bytes;

  XMETAL_U32 index_endian;
  XMETAL_U32 patch_count;
  XMETAL_U32 control_points_per_patch;
  XMETAL_I32 base_vertex;

  XMETAL_U32 patch_topology;
  XMETAL_U32 tess_mode;
  XMETAL_U32 eval_mode;
  XMETAL_U32 flags;

  XMETAL_U32 pos_offset_bytes;
  XMETAL_U32 normal_offset_bytes;
  XMETAL_U32 uv_offset_bytes;
  XMETAL_U32 color_offset_bytes;

  XMETAL_F32 min_tess_level;
  XMETAL_F32 max_tess_level;
  XMETAL_F32 uniform_tess_level;
  XMETAL_F32 phong_alpha;

  XMETAL_F32X4 edge_factors;

  XMETAL_F32 inside_factor_u;
  XMETAL_F32 inside_factor_v;
  XMETAL_U32 adaptive_factors_base_bytes;
  XMETAL_U32 adaptive_factors_endian;

  XMETAL_U32 memexport_base_bytes;
  XMETAL_U32 memexport_stride_bytes;
  XMETAL_U32 memexport_endian;
  XMETAL_U32 memexport_max_vertices;

  XMETAL_F32X4 default_color;
};

struct XMETAL_ALIGN16 TessPatchObjectPayload {
  XMETAL_U32 patch_index;
  XMETAL_U32 patch_topology;
  XMETAL_U32 tess_mode;
  XMETAL_U32 is_adaptive_mismatched;

  XMETAL_U32X4 edge_segs;

  XMETAL_U32 inside_seg_u;
  XMETAL_U32 inside_seg_v;
  XMETAL_U32 tiles_u;
  XMETAL_U32 tiles_v;

  XMETAL_F32X4 clamped_edge_factors;

  XMETAL_F32 clamped_inside_u;
  XMETAL_F32 clamped_inside_v;
  XMETAL_U32 cp_count;
  XMETAL_U32 interior_tg_count;

  XMETAL_U32 cp_indices[16];

  XMETAL_U32 total_mesh_tgs;
  XMETAL_U32 reserved_0;
  XMETAL_U32 reserved_1;
  XMETAL_U32 reserved_2;
};

#if !defined(__METAL_VERSION__)

static_assert(sizeof(PrimRectQuadParams) == 96U,
              "PrimRectQuadParams must be exactly 96 bytes (16-byte aligned).");
static_assert(alignof(PrimRectQuadParams) == 16U, "PrimRectQuadParams must be 16-byte aligned.");
static_assert(sizeof(RectQuadObjectPayload) == 528U,
              "RectQuadObjectPayload must be exactly 528 bytes (<= 16 KiB payload budget).");
static_assert(alignof(RectQuadObjectPayload) == 16U,
              "RectQuadObjectPayload must be 16-byte aligned.");

static_assert(sizeof(PrimPointSpriteParams) == 96U,
              "PrimPointSpriteParams must be exactly 96 bytes (16-byte aligned).");
static_assert(alignof(PrimPointSpriteParams) == 16U,
              "PrimPointSpriteParams must be 16-byte aligned.");
static_assert(sizeof(PointSpriteObjectPayload) == 400U,
              "PointSpriteObjectPayload must be exactly 400 bytes (<= 16 KiB payload budget).");
static_assert(alignof(PointSpriteObjectPayload) == 16U,
              "PointSpriteObjectPayload must be 16-byte aligned.");

static_assert(sizeof(TessPatchParams) == 144U,
              "TessPatchParams must be exactly 144 bytes (16-byte aligned).");
static_assert(alignof(TessPatchParams) == 16U, "TessPatchParams must be 16-byte aligned.");
static_assert(sizeof(TessPatchObjectPayload) == 160U,
              "TessPatchObjectPayload must be exactly 160 bytes (<= 16 KiB payload budget).");
static_assert(alignof(TessPatchObjectPayload) == 16U,
              "TessPatchObjectPayload must be 16-byte aligned.");

static_assert(sizeof(RectQuadObjectPayload) <= 16384U &&
                  sizeof(PointSpriteObjectPayload) <= 16384U &&
                  sizeof(TessPatchObjectPayload) <= 16384U,
              "All Object->Mesh payloads must fit within Apple9+ 16 KiB payloadMemoryLength.");

#endif

XMETAL_SHADERS_NS_END

#undef XMETAL_SHADERS_NS_BEGIN
#undef XMETAL_SHADERS_NS_END
#undef XMETAL_CONSTEXPR
#undef XMETAL_ALIGN16
#undef XMETAL_U32
#undef XMETAL_I32
#undef XMETAL_F32
#undef XMETAL_F32X4
#undef XMETAL_U32X4
