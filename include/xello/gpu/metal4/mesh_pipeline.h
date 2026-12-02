// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/xenos.h"
#include "xello/gpu/metal4/metal4_barrier_tracker.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace xello::gpu::metal4 {

class Metal4Context;

// =============================================================================
// Pure C++23 Xenos Primitive Expansion & Hardware Tessellation Types
// (ZERO Metal/Objective-C headers exposed in public API)
// =============================================================================

// Matches Xenos VGT_HOS_CNTL[1:0] hardware tessellation mode encoding.
enum class TessellationMode : std::uint8_t {
  kDiscrete = 0U,
  kContinuous = 1U,
  kAdaptive = 2U,
};

// Domain surface evaluation model executed by the Mesh stage (or memexport compute kernel).
enum class TessellationEvalMode : std::uint8_t {
  kLinear = 0U,           // Barycentric / bilinear / linear interpolation
  kPhong = 1U,            // Curved PN / Phong tangent-plane projection
  kBezier = 2U,           // Cubic Bezier line (4 CP), tri (10 CP), or bicubic quad (16 CP)
  kXenosDomainHook = 3U,  // Domain evaluation + float_consts MVP / displacement hook
};

// Xenos kRectangleList parallelogram diagonal synthesis convention.
enum class RectDiagonalMode : std::uint8_t {
  kAuto = 0U,      // Hardware axis-aligned right-angle + longest-edge detection
  kDiagV1V2 = 1U,  // Diagonal (v1, v2) -> v3 = v1 + v2 - v0, tri1 = (1, 3, 2)
  kDiagV0V2 = 2U,  // Diagonal (v0, v2) -> v3 = v0 + v2 - v1, tri1 = (0, 2, 3)
  kDiagV0V1 = 3U,  // Diagonal (v0, v1) -> v3 = v0 + v1 - v2, tri1 = (0, 3, 1)
};

// Result of Xenos VGT_HOS_* tessellation factor clamping & mode quantization.
struct TessFactorResult {
  float clamped_factor = 1.0F;
  std::uint32_t segments = 1U;

  [[nodiscard]] constexpr bool operator==(const TessFactorResult&) const noexcept = default;
};

// Expected tessellated vertex, primitive, and mesh-threadgroup counts for a single patch.
struct TessMeshTopologyCounts {
  std::uint32_t vertex_count = 0U;
  std::uint32_t primitive_count = 0U;
  std::uint32_t mesh_threadgroups = 0U;

  [[nodiscard]] constexpr bool operator==(const TessMeshTopologyCounts&) const noexcept = default;
};

// Result of CPU-side reference kRectangleList 4th-corner synthesis (mirrors GPU Mesh shader).
struct RectSynthesisResult {
  Float4 v3_position{};
  Float4 v3_attribute{};
  RectDiagonalMode resolved_diagonal = RectDiagonalMode::kDiagV1V2;
  std::array<std::uint32_t, 6U> triangle_indices = {0U, 1U, 2U, 1U, 3U, 2U};

  [[nodiscard]] constexpr bool operator==(const RectSynthesisResult&) const noexcept = default;
};

// Result of CPU-side reference sized kPointList sprite expansion (mirrors GPU Mesh shader).
struct PointSpriteExpansionResult {
  float clamped_width_px = 0.0F;
  float clamped_height_px = 0.0F;
  // Corner ordering: [0]=Top-Left, [1]=Top-Right, [2]=Bottom-Left, [3]=Bottom-Right.
  std::array<Float4, 4U> clip_positions{};
  std::array<std::array<float, 2U>, 4U> sprite_uvs = {{
      {0.0F, 0.0F},
      {1.0F, 0.0F},
      {0.0F, 1.0F},
      {1.0F, 1.0F},
  }};
  bool culled = false;

  [[nodiscard]] constexpr bool operator==(const PointSpriteExpansionResult&) const noexcept =
      default;
};

// Target render-pass attachment contract used to key cached MTL4MeshRenderPipelineState PSOs.
struct MeshPipelineTargetDesc {
  ColorRenderTargetFormat color_format = ColorRenderTargetFormat::k_8_8_8_8;
  std::uint8_t sample_count = 1U;
  bool output_uv_as_color = false;
  std::uint8_t write_mask = 0xFU;
  bool alpha_to_coverage = false;
  // Optional guest-translated fragment shader (non-owning bridged id<MTLLibrary>, entry point,
  // and unique PS hash) for D3D9-GAP-07 tessellation draws with active guest PS.
  std::uint64_t guest_ps_hash = 0U;
  void* guest_ps_library = nullptr;
  const char* guest_ps_entry_name = nullptr;

  [[nodiscard]] constexpr bool operator==(const MeshPipelineTargetDesc&) const noexcept = default;
};

// Dispatch request for kRectangleList (incl. k2DCopyRectListV0..V3 / k2DFillRectList) & kQuadList.
struct RectQuadMeshDrawRequest {
  PrimitiveType primitive_type = PrimitiveType::kRectangleList;
  std::uint32_t vertex_base_bytes = 0U;
  std::uint32_t vertex_stride_bytes = 32U;
  Endian vertex_endian = Endian::kNone;

  bool indexed = false;
  IndexFormat index_format = IndexFormat::kInt16;
  std::uint32_t index_base_bytes = 0U;
  Endian index_endian = Endian::kNone;
  std::uint32_t index_count = 0U;
  std::int32_t base_vertex = 0;

  bool reset_enabled = false;
  std::uint32_t reset_index = 0xFFFFU;
  RectDiagonalMode diagonal_mode = RectDiagonalMode::kAuto;
  bool provoking_vtx_last = false;

  std::uint32_t pos_offset_bytes = 0U;
  std::uint32_t color_offset_bytes = 16U;
  std::uint32_t uv_offset_bytes = 32U;
  std::uint32_t extra_offset_bytes = 48U;
  bool has_color_attr = true;
  bool has_uv_attr = false;
  bool has_extra_attr = false;

  bool apply_viewport_transform = false;
  float viewport_width = 1280.0F;
  float viewport_height = 720.0F;
  std::array<float, 4U> default_color = {1.0F, 1.0F, 1.0F, 1.0F};

  MeshPipelineTargetDesc target{};
};

// Dispatch request for sized kPointList point sprites.
struct PointSpriteMeshDrawRequest {
  std::uint32_t vertex_base_bytes = 0U;
  std::uint32_t vertex_stride_bytes = 32U;
  Endian vertex_endian = Endian::kNone;

  bool indexed = false;
  IndexFormat index_format = IndexFormat::kInt16;
  std::uint32_t index_base_bytes = 0U;
  Endian index_endian = Endian::kNone;
  std::uint32_t point_count = 0U;
  std::int32_t base_vertex = 0;

  bool reset_enabled = false;
  std::uint32_t reset_index = 0xFFFFU;

  std::uint32_t pos_offset_bytes = 0U;
  std::uint32_t color_offset_bytes = 16U;
  std::uint32_t psize_offset_bytes = 32U;
  bool has_color_attr = true;
  bool use_per_vertex_psize = false;
  bool flip_y = false;

  float point_width_px = 1.0F;
  float point_height_px = 1.0F;
  float min_size_px = 1.0F;
  float max_size_px = 256.0F;
  float viewport_width = 1280.0F;
  float viewport_height = 720.0F;
  std::array<float, 4U> default_color = {1.0F, 1.0F, 1.0F, 1.0F};

  MeshPipelineTargetDesc target{};
};

// Dispatch request for Xenos hardware tessellation (kTrianglePatch, kQuadPatch, kLinePatch).
struct TessPatchMeshDrawRequest {
  PrimitiveType patch_type = PrimitiveType::kTrianglePatch;
  TessellationMode tess_mode = TessellationMode::kDiscrete;
  TessellationEvalMode eval_mode = TessellationEvalMode::kLinear;

  std::uint32_t vertex_base_bytes = 0U;
  std::uint32_t vertex_stride_bytes = 32U;
  Endian vertex_endian = Endian::kNone;

  bool indexed = false;
  IndexFormat index_format = IndexFormat::kInt16;
  std::uint32_t index_base_bytes = 0U;
  Endian index_endian = Endian::kNone;
  std::uint32_t patch_count = 0U;
  // 0 = auto (3 tri / 4 quad / 2 line; 10 tri / 16 quad / 4 line for Bezier).
  std::uint32_t control_points_per_patch = 0U;
  std::int32_t base_vertex = 0;

  std::uint32_t pos_offset_bytes = 0U;
  std::uint32_t normal_offset_bytes = 16U;
  std::uint32_t uv_offset_bytes = 32U;
  std::uint32_t color_offset_bytes = 16U;
  bool has_normal_attr = false;
  bool has_uv_attr = false;
  bool has_color_attr = true;

  float min_tess_level = 1.0F;
  float max_tess_level = 16.0F;
  float uniform_tess_level = 1.0F;
  float phong_alpha = 0.75F;

  std::array<float, 4U> edge_factors = {1.0F, 1.0F, 1.0F, 1.0F};
  std::array<float, 2U> inside_factors = {1.0F, 1.0F};

  bool adaptive_factors_from_guest = false;
  std::uint32_t adaptive_factors_base_bytes = 0U;
  Endian adaptive_factors_endian = Endian::kNone;

  bool visualize_domain_uv = false;
  std::array<float, 4U> default_color = {1.0F, 1.0F, 1.0F, 1.0F};
  // Optional VS/domain float4 constants for kXenosDomainHook ([0..3]=MVP rows, [4].x=displacement).
  std::span<const Float4> domain_float_constants{};

  MeshPipelineTargetDesc target{};
};

// Dispatch request for rasterization-disabled tessellation + memexport via
// MTL4ComputeCommandEncoder.
struct TessMemexportComputeRequest {
  TessPatchMeshDrawRequest patch{};
  std::uint32_t memexport_base_bytes = 0U;
  std::uint32_t memexport_stride_bytes = 32U;
  Endian memexport_endian = Endian::kNone;
  std::uint32_t memexport_max_vertices = 0U;
};

struct MeshPipelineManagerConfig {
  bool allow_embedded_msl_fallback = true;
  bool prewarm_default_psos = false;
};

struct MeshPipelineStats {
  std::uint64_t rect_quad_draws = 0U;
  std::uint64_t point_sprite_draws = 0U;
  std::uint64_t tess_patch_draws = 0U;
  std::uint64_t tess_memexport_dispatches = 0U;
  std::uint64_t mesh_pso_compilations = 0U;
  std::uint64_t compute_pso_compilations = 0U;
  std::uint64_t embedded_fallback_compilations = 0U;

  [[nodiscard]] constexpr bool operator==(const MeshPipelineStats&) const noexcept = default;
};

// =============================================================================
// Pure CPU-Testable Xenos Primitive & Tessellation Reference Math
// =============================================================================

// Returns true for every Xenos primitive topology natively handled by MeshPipelineManager:
//   - kRectangleList, k2DCopyRectListV0..V3, k2DFillRectList
//   - kQuadList
//   - kPointList (sized point sprites)
//   - kLinePatch, kTrianglePatch, kQuadPatch (hardware tessellation)
[[nodiscard]] bool SupportsPrimitiveType(PrimitiveType type) noexcept;

// Decodes VGT_HOS_CNTL[1:0] into TessellationMode.
[[nodiscard]] TessellationMode DecodeVgtHosTessMode(std::uint32_t vgt_hos_cntl) noexcept;

// Clamps a raw Xenos tessellation factor to [min_tess_level, max_tess_level] (within [1, 16])
// and computes exact segment count for discrete vs continuous/adaptive (fractional-even) modes.
[[nodiscard]] TessFactorResult ComputeTessFactor(float raw_factor, TessellationMode mode,
                                                 float min_tess_level,
                                                 float max_tess_level) noexcept;

// Evaluates exact 1D domain coordinate in [0, 1] for vertex_index in [0..segments] using either
// uniform (discrete) or symmetric C0-continuous fractional-even (continuous/adaptive) spacing.
[[nodiscard]] float EvaluateTessCoord(std::uint32_t vertex_index, std::uint32_t segments,
                                      float clamped_factor, TessellationMode mode) noexcept;

// Computes exact vertex, primitive, and mesh-threadgroup counts for one tessellated patch.
[[nodiscard]] TessMeshTopologyCounts ComputeTessTopologyCounts(
    PrimitiveType patch_type, TessellationMode mode, const std::array<float, 4U>& edge_factors,
    const std::array<float, 2U>& inside_factors, float min_tess_level = 1.0F,
    float max_tess_level = 16.0F) noexcept;

// Synthesizes the 4th parallelogram corner (position + linear attribute) and 2-triangle winding
// across all 3 Xenos kRectangleList diagonal conventions (mirrors prim_rect_quad_mesh.metal).
[[nodiscard]] RectSynthesisResult SynthesizeRectangleListCorner(
    const Float4& p0, const Float4& p1, const Float4& p2, const Float4& a0, const Float4& a1,
    const Float4& a2, RectDiagonalMode mode = RectDiagonalMode::kAuto, float viewport_width = 1.0F,
    float viewport_height = 1.0F) noexcept;

// Decodes Xenos PA_SU_POINT_SIZE (12.4 fixed-point half-height [15:0], half-width [31:16])
// into full pixel diameter {width_px, height_px}.
[[nodiscard]] std::array<float, 2U> DecodeXenosPointSizeRegister(
    std::uint32_t pa_su_point_size) noexcept;

// Decodes Xenos PA_SU_POINT_MINMAX (12.4 fixed-point min half-size [15:0], max half-size [31:16])
// into full pixel diameter bounds {min_px, max_px}.
[[nodiscard]] std::array<float, 2U> DecodeXenosPointMinMaxRegister(
    std::uint32_t pa_su_point_minmax) noexcept;

// Expands a clip-space point center into 4 screen-aligned quad corners + [0..1] sprite UVs
// (mirrors prim_point_sprite_mesh.metal).
[[nodiscard]] PointSpriteExpansionResult ExpandPointSprite(
    const Float4& center_clip, float raw_width_px, float raw_height_px, float min_size_px,
    float max_size_px, float viewport_width, float viewport_height, bool flip_y = false) noexcept;

// =============================================================================
// MeshPipelineManager — Pure Metal 4.1 Object + Mesh + Compute-Memexport Engine
// =============================================================================
// Compiles and caches MTL4MeshRenderPipelineDescriptor PSOs via MTL4Compiler
// (MTLLanguageVersion4_1), looking up XelloShaders.metallib / on-disk shaders/primitives/*.metal
// with automatic embedded MSL 4.1 fallback for standalone xello-tests execution.
// Uses ZERO legacy drawPatches: / setTessellationFactorBuffer: / geometry shader APIs.
class MeshPipelineManager {
 public:
  struct Impl;

  MeshPipelineManager();
  ~MeshPipelineManager();

  MeshPipelineManager(const MeshPipelineManager&) = delete;
  MeshPipelineManager& operator=(const MeshPipelineManager&) = delete;
  MeshPipelineManager(MeshPipelineManager&&) = delete;
  MeshPipelineManager& operator=(MeshPipelineManager&&) = delete;

  [[nodiscard]] bool Initialize(Metal4Context* context,
                                const MeshPipelineManagerConfig& config = {});
  void Shutdown();

  [[nodiscard]] bool IsInitialized() const noexcept;

  // Encodes a kRectangleList (incl. 2D rect variants) or kQuadList Object+Mesh draw onto an
  // active MTL4RenderCommandEncoder (passed as opaque (__bridge void*)id<MTL4RenderCommandEncoder>
  // to keep this header 100% pure C++23).
  [[nodiscard]] bool EncodeRectQuadMeshDraw(void* mtl4_render_encoder,
                                            const RectQuadMeshDrawRequest& request,
                                            Metal4BarrierTracker* barrier_tracker = nullptr);

  // Encodes a sized kPointList point-sprite Object+Mesh draw onto an active
  // MTL4RenderCommandEncoder.
  [[nodiscard]] bool EncodePointSpriteMeshDraw(void* mtl4_render_encoder,
                                               const PointSpriteMeshDrawRequest& request,
                                               Metal4BarrierTracker* barrier_tracker = nullptr);

  // Encodes a Xenos hardware tessellation Object+Mesh draw (triangle, quad, or line patch;
  // discrete, continuous, or adaptive) onto an active MTL4RenderCommandEncoder.
  [[nodiscard]] bool EncodeTessPatchMeshDraw(void* mtl4_render_encoder,
                                             const TessPatchMeshDrawRequest& request,
                                             Metal4BarrierTracker* barrier_tracker = nullptr);

  // Dispatches the unified MTL4ComputeCommandEncoder tessellation + memexport fallback directly
  // into zero-copy 512 MiB guestRAMBuffer. If mtl4_compute_encoder is non-null, encodes onto
  // that encoder; otherwise opens and closes a compute encoder on the active MTL4CommandBuffer.
  [[nodiscard]] bool EncodeTessMemexportCompute(const TessMemexportComputeRequest& request,
                                                Metal4BarrierTracker* barrier_tracker = nullptr,
                                                void* mtl4_compute_encoder = nullptr);

  // Self-contained offscreen Metal 4.1 RGBA8 golden-image helpers for automated validation tests.
  // Each renders into a private RGBA8Unorm target, copies out via MTL4ComputeCommandEncoder,
  // waits on MTLSharedEvent, and writes tightly packed width * height * 4 RGBA8 bytes.
  [[nodiscard]] bool RenderRectQuadToRgba8(const RectQuadMeshDrawRequest& request,
                                           std::uint32_t width, std::uint32_t height,
                                           std::vector<std::uint8_t>& out_rgba8);
  [[nodiscard]] bool RenderPointSpriteToRgba8(const PointSpriteMeshDrawRequest& request,
                                              std::uint32_t width, std::uint32_t height,
                                              std::vector<std::uint8_t>& out_rgba8);
  [[nodiscard]] bool RenderTessPatchToRgba8(const TessPatchMeshDrawRequest& request,
                                            std::uint32_t width, std::uint32_t height,
                                            std::vector<std::uint8_t>& out_rgba8);

  // Convenience static forwarding wrappers for callers scoping through MeshPipelineManager::*.
  [[nodiscard]] static bool SupportsPrimitiveType(PrimitiveType type) noexcept {
    return xello::gpu::metal4::SupportsPrimitiveType(type);
  }
  [[nodiscard]] static TessFactorResult ComputeTessFactor(float raw_factor, TessellationMode mode,
                                                          float min_tess_level,
                                                          float max_tess_level) noexcept {
    return xello::gpu::metal4::ComputeTessFactor(raw_factor, mode, min_tess_level, max_tess_level);
  }

  // Diagnostic & telemetry accessors.
  [[nodiscard]] MeshPipelineStats Stats() const noexcept;
  void ResetStats() noexcept;
  [[nodiscard]] std::string LastError() const;

  // Internal PIMPL accessor for sibling Obj-C++23 translation units in src/gpu/metal4/.
  [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }
  [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }

 private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace xello::gpu::metal4
