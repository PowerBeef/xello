// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/metal4/mesh_pipeline.h"
#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/xenos.h"
#include "xello/gpu/metal4/metal4_barrier_tracker.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/memory/memory.h"

#include "primitives/prim_mesh_types.h"

#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string_view>
#include <vector>

namespace xello::gpu::metal4 {
namespace {

using Catch::Approx;

bool RequireLiveMetal4Device() {
  const auto caps = ProbeMetal4Capabilities();
  if (!caps.has_device) {
    const char* req = std::getenv("XELLO_REQUIRE_GPU");
    if (req != nullptr && std::string_view(req) == "1") {
      FAIL("XELLO_REQUIRE_GPU=1 set, but MTLCreateSystemDefaultDevice() returned nil.");
    }
    return false;
  }
  REQUIRE(caps.supports_apple9);
  REQUIRE(caps.supports_metal4);
  return true;
}

float TriangleSignedArea2D(const Float4& a, const Float4& b, const Float4& c) noexcept {
  const float abx = b.x - a.x;
  const float aby = b.y - a.y;
  const float acx = c.x - a.x;
  const float acy = c.y - a.y;
  return (abx * acy) - (aby * acx);
}

void WriteGuestU32(xello::memory::Memory& mem, std::uint32_t phys_offset, std::uint32_t value,
                   Endian endian) {
  auto* base = static_cast<std::uint8_t*>(mem.physical_ram_backing_rw());
  REQUIRE(base != nullptr);
  const std::uint32_t swapped = GpuEndianSwap32(value, endian);
  std::memcpy(base + (phys_offset & xello::memory::physical_address_mask), &swapped,
              sizeof(swapped));
}

void WriteGuestF32(xello::memory::Memory& mem, std::uint32_t phys_offset, float value,
                   Endian endian) {
  WriteGuestU32(mem, phys_offset, std::bit_cast<std::uint32_t>(value), endian);
}

void WriteGuestFloat4(xello::memory::Memory& mem, std::uint32_t phys_offset, const Float4& v,
                      Endian endian) {
  WriteGuestF32(mem, phys_offset + 0U, v.x, endian);
  WriteGuestF32(mem, phys_offset + 4U, v.y, endian);
  WriteGuestF32(mem, phys_offset + 8U, v.z, endian);
  WriteGuestF32(mem, phys_offset + 12U, v.w, endian);
}

void WriteGuestU16(xello::memory::Memory& mem, std::uint32_t phys_offset, std::uint16_t value,
                   Endian endian) {
  auto* base = static_cast<std::uint8_t*>(mem.physical_ram_backing_rw());
  REQUIRE(base != nullptr);
  const std::uint16_t swapped = GpuEndianSwap16(value, endian);
  std::memcpy(base + (phys_offset & xello::memory::physical_address_mask), &swapped,
              sizeof(swapped));
}

float ReadGuestF32(const xello::memory::Memory& mem, std::uint32_t phys_offset, Endian endian) {
  const auto* base = static_cast<const std::uint8_t*>(mem.physical_ram_backing_rw());
  REQUIRE(base != nullptr);
  std::uint32_t raw = 0U;
  std::memcpy(&raw, base + (phys_offset & xello::memory::physical_address_mask), sizeof(raw));
  return std::bit_cast<float>(GpuEndianSwap32(raw, endian));
}

Float4 ReadGuestFloat4(const xello::memory::Memory& mem, std::uint32_t phys_offset, Endian endian) {
  return Float4{
      .x = ReadGuestF32(mem, phys_offset + 0U, endian),
      .y = ReadGuestF32(mem, phys_offset + 4U, endian),
      .z = ReadGuestF32(mem, phys_offset + 8U, endian),
      .w = ReadGuestF32(mem, phys_offset + 12U, endian),
  };
}

std::array<std::uint8_t, 4U> SampleRgba8(const std::vector<std::uint8_t>& img, std::uint32_t width,
                                         std::uint32_t x, std::uint32_t y) {
  const std::size_t off = (static_cast<std::size_t>(y) * width + x) * 4U;
  return {img[off + 0U], img[off + 1U], img[off + 2U], img[off + 3U]};
}

}  // namespace

// =============================================================================
// 1. Pure Unit Tests (100% Sandbox-Safe, Zero Metal Device Required)
// =============================================================================

TEST_CASE("MeshPipeline POD parameter and payload layouts match Metal 4.1 contracts",
          "[gpu][metal4][mesh]") {
  STATIC_REQUIRE(sizeof(shaders::PrimRectQuadParams) == 96U);
  STATIC_REQUIRE(alignof(shaders::PrimRectQuadParams) == 16U);
  STATIC_REQUIRE(sizeof(shaders::RectQuadObjectPayload) == 528U);
  STATIC_REQUIRE(alignof(shaders::RectQuadObjectPayload) == 16U);

  STATIC_REQUIRE(sizeof(shaders::PrimPointSpriteParams) == 96U);
  STATIC_REQUIRE(alignof(shaders::PrimPointSpriteParams) == 16U);
  STATIC_REQUIRE(sizeof(shaders::PointSpriteObjectPayload) == 400U);
  STATIC_REQUIRE(alignof(shaders::PointSpriteObjectPayload) == 16U);

  STATIC_REQUIRE(sizeof(shaders::TessPatchParams) == 144U);
  STATIC_REQUIRE(alignof(shaders::TessPatchParams) == 16U);
  STATIC_REQUIRE(sizeof(shaders::TessPatchObjectPayload) == 160U);
  STATIC_REQUIRE(alignof(shaders::TessPatchObjectPayload) == 16U);

  STATIC_REQUIRE(offsetof(shaders::PrimRectQuadParams, default_color) == 80U);
  STATIC_REQUIRE(offsetof(shaders::PrimPointSpriteParams, default_color) == 80U);
  STATIC_REQUIRE(offsetof(shaders::TessPatchParams, edge_factors) == 80U);
  STATIC_REQUIRE(offsetof(shaders::TessPatchParams, default_color) == 128U);
  STATIC_REQUIRE(offsetof(shaders::TessPatchObjectPayload, cp_indices) == 80U);

  REQUIRE(sizeof(shaders::RectQuadObjectPayload) <= 16384U);
  REQUIRE(sizeof(shaders::PointSpriteObjectPayload) <= 16384U);
  REQUIRE(sizeof(shaders::TessPatchObjectPayload) <= 16384U);
}

TEST_CASE("MeshPipeline SupportsPrimitiveType classifies Xenos topologies accurately",
          "[gpu][metal4][mesh]") {
  REQUIRE(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kRectangleList));
  REQUIRE(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::k2DCopyRectListV0));
  REQUIRE(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::k2DCopyRectListV1));
  REQUIRE(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::k2DCopyRectListV2));
  REQUIRE(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::k2DCopyRectListV3));
  REQUIRE(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::k2DFillRectList));
  REQUIRE(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kQuadList));
  REQUIRE(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kPointList));
  REQUIRE(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kLinePatch));
  REQUIRE(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kTrianglePatch));
  REQUIRE(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kQuadPatch));

  REQUIRE_FALSE(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kNone));
  REQUIRE_FALSE(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kTriangleList));
  REQUIRE_FALSE(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kTriangleStrip));
  REQUIRE_FALSE(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kTriangleFan));
  REQUIRE_FALSE(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kLineList));
  REQUIRE_FALSE(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kLineStrip));
  REQUIRE_FALSE(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kLineLoop));
  REQUIRE_FALSE(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kQuadStrip));
  REQUIRE_FALSE(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kPolygon));
}

TEST_CASE("Xenos VGT_HOS tessellation factor clamping, modes, and C0 continuous spacing",
          "[gpu][metal4][mesh][tess]") {
  REQUIRE(DecodeVgtHosTessMode(0U) == TessellationMode::kDiscrete);
  REQUIRE(DecodeVgtHosTessMode(1U) == TessellationMode::kContinuous);
  REQUIRE(DecodeVgtHosTessMode(2U) == TessellationMode::kAdaptive);
  REQUIRE(DecodeVgtHosTessMode(0xFFFFFF02U) == TessellationMode::kAdaptive);

  // Discrete mode floors clamped value to integer segments in [1..16].
  const auto d_lo = ComputeTessFactor(0.25F, TessellationMode::kDiscrete, 1.0F, 16.0F);
  REQUIRE(d_lo.clamped_factor == Approx(1.0F));
  REQUIRE(d_lo.segments == 1U);

  const auto d_mid = ComputeTessFactor(3.95F, TessellationMode::kDiscrete, 1.0F, 16.0F);
  REQUIRE(d_mid.clamped_factor == Approx(3.95F));
  REQUIRE(d_mid.segments == 3U);

  const auto d_clamped = ComputeTessFactor(25.0F, TessellationMode::kDiscrete, 2.0F, 8.0F);
  REQUIRE(d_clamped.clamped_factor == Approx(8.0F));
  REQUIRE(d_clamped.segments == 8U);

  const auto d_nan = ComputeTessFactor(std::numeric_limits<float>::quiet_NaN(),
                                       TessellationMode::kDiscrete, 3.0F, 12.0F);
  REQUIRE(d_nan.clamped_factor == Approx(3.0F));
  REQUIRE(d_nan.segments == 3U);

  // Continuous & adaptive modes use fractional-even segment counts.
  REQUIRE(ComputeTessFactor(1.0F, TessellationMode::kContinuous, 1.0F, 16.0F).segments == 1U);
  REQUIRE(ComputeTessFactor(1.05F, TessellationMode::kContinuous, 1.0F, 16.0F).segments == 2U);
  REQUIRE(ComputeTessFactor(2.0F, TessellationMode::kContinuous, 1.0F, 16.0F).segments == 2U);
  REQUIRE(ComputeTessFactor(2.01F, TessellationMode::kContinuous, 1.0F, 16.0F).segments == 4U);
  REQUIRE(ComputeTessFactor(3.0F, TessellationMode::kContinuous, 1.0F, 16.0F).segments == 4U);
  REQUIRE(ComputeTessFactor(4.0F, TessellationMode::kAdaptive, 1.0F, 16.0F).segments == 4U);
  REQUIRE(ComputeTessFactor(4.5F, TessellationMode::kAdaptive, 1.0F, 16.0F).segments == 6U);
  REQUIRE(ComputeTessFactor(15.2F, TessellationMode::kAdaptive, 1.0F, 16.0F).segments == 16U);

  // Verify symmetric fractional-even domain spacing and C0 continuity across T = 2.0 boundary.
  const auto f_just_above_2 = ComputeTessFactor(2.001F, TessellationMode::kContinuous, 1.0F, 16.0F);
  REQUIRE(f_just_above_2.segments == 4U);
  const float u0 = EvaluateTessCoord(0U, f_just_above_2.segments, f_just_above_2.clamped_factor,
                                     TessellationMode::kContinuous);
  const float u1 = EvaluateTessCoord(1U, f_just_above_2.segments, f_just_above_2.clamped_factor,
                                     TessellationMode::kContinuous);
  const float u2 = EvaluateTessCoord(2U, f_just_above_2.segments, f_just_above_2.clamped_factor,
                                     TessellationMode::kContinuous);
  const float u3 = EvaluateTessCoord(3U, f_just_above_2.segments, f_just_above_2.clamped_factor,
                                     TessellationMode::kContinuous);
  const float u4 = EvaluateTessCoord(4U, f_just_above_2.segments, f_just_above_2.clamped_factor,
                                     TessellationMode::kContinuous);
  REQUIRE(u0 == Approx(0.0F));
  REQUIRE(u2 == Approx(0.5F));
  REQUIRE(u4 == Approx(1.0F));
  REQUIRE(u1 == Approx(0.5F).margin(1e-3F));
  REQUIRE(u3 == Approx(1.0F - u1).margin(1e-6F));

  // At exact even integer T = 4.0, fractional-even equals exact uniform quarters.
  for (std::uint32_t i = 0U; i <= 4U; ++i) {
    REQUIRE(EvaluateTessCoord(i, 4U, 4.0F, TessellationMode::kContinuous) ==
            Approx(static_cast<float>(i) * 0.25F));
  }
}

TEST_CASE("Tessellation topology vertex, primitive, and mesh-threadgroup counts",
          "[gpu][metal4][mesh][tess]") {
  // Uniform Triangle Patch (N = 1, 4, 8, 16)
  const auto tri1 = ComputeTessTopologyCounts(PrimitiveType::kTrianglePatch,
                                              TessellationMode::kDiscrete, {1, 1, 1, 1}, {1, 1});
  REQUIRE(tri1 == TessMeshTopologyCounts{3U, 1U, 1U});

  const auto tri4 = ComputeTessTopologyCounts(PrimitiveType::kTrianglePatch,
                                              TessellationMode::kDiscrete, {4, 4, 4, 4}, {4, 4});
  REQUIRE(tri4 == TessMeshTopologyCounts{15U, 16U, 1U});

  const auto tri16 = ComputeTessTopologyCounts(
      PrimitiveType::kTrianglePatch, TessellationMode::kDiscrete, {16, 16, 16, 16}, {16, 16});
  REQUIRE(tri16 == TessMeshTopologyCounts{153U, 256U, 2U});

  // Uniform Quad Patch (N = 1, 8, 16 -> 16x16 splits into 2x2 = 4 8x8 tiles)
  const auto quad1 = ComputeTessTopologyCounts(PrimitiveType::kQuadPatch,
                                               TessellationMode::kDiscrete, {1, 1, 1, 1}, {1, 1});
  REQUIRE(quad1 == TessMeshTopologyCounts{4U, 2U, 1U});

  const auto quad8 = ComputeTessTopologyCounts(PrimitiveType::kQuadPatch,
                                               TessellationMode::kDiscrete, {8, 8, 8, 8}, {8, 8});
  REQUIRE(quad8 == TessMeshTopologyCounts{81U, 128U, 1U});

  const auto quad16 = ComputeTessTopologyCounts(
      PrimitiveType::kQuadPatch, TessellationMode::kDiscrete, {16, 16, 16, 16}, {16, 16});
  REQUIRE(quad16 == TessMeshTopologyCounts{289U, 512U, 4U});

  // Line Patch
  const auto line6 = ComputeTessTopologyCounts(PrimitiveType::kLinePatch,
                                               TessellationMode::kDiscrete, {6, 1, 1, 1}, {1, 1});
  REQUIRE(line6 == TessMeshTopologyCounts{7U, 6U, 1U});

  // Adaptive Triangle Patch with distinct outer edges (2, 4, 6) and inside = 2 (center fan) vs 4
  const auto atri_fan = ComputeTessTopologyCounts(
      PrimitiveType::kTrianglePatch, TessellationMode::kAdaptive, {2, 4, 6, 1}, {2, 2});
  REQUIRE(atri_fan == TessMeshTopologyCounts{13U, 12U, 1U});

  const auto atri_ring = ComputeTessTopologyCounts(
      PrimitiveType::kTrianglePatch, TessellationMode::kAdaptive, {2, 4, 6, 1}, {4, 4});
  REQUIRE(atri_ring == TessMeshTopologyCounts{15U, 16U, 4U});

  // Adaptive Quad Patch with distinct edges (2, 4, 6, 8) and inside = (4, 4)
  const auto aquad = ComputeTessTopologyCounts(PrimitiveType::kQuadPatch,
                                               TessellationMode::kAdaptive, {2, 4, 6, 8}, {4, 4});
  REQUIRE(aquad == TessMeshTopologyCounts{29U, 36U, 5U});
}

TEST_CASE("kRectangleList 4th-corner synthesis handles all 3 Xenos diagonal conventions",
          "[gpu][metal4][mesh][rect]") {
  // Convention 1: v0 = TL (right-angle), v1 = TR, v2 = BL -> diag (v1, v2), v3 = BR = v1 + v2 - v0
  {
    const Float4 p0{-1.0F, 1.0F, 0.0F, 1.0F};
    const Float4 p1{0.0F, 1.0F, 0.0F, 1.0F};
    const Float4 p2{-1.0F, 0.0F, 0.0F, 1.0F};
    const Float4 u0{0.0F, 0.0F, 0.0F, 1.0F};
    const Float4 u1{1.0F, 0.0F, 0.0F, 1.0F};
    const Float4 u2{0.0F, 1.0F, 0.0F, 1.0F};

    const auto res = SynthesizeRectangleListCorner(p0, p1, p2, u0, u1, u2, RectDiagonalMode::kAuto);
    REQUIRE(res.resolved_diagonal == RectDiagonalMode::kDiagV1V2);
    REQUIRE(res.v3_position.x == Approx(0.0F));
    REQUIRE(res.v3_position.y == Approx(0.0F));
    REQUIRE(res.v3_attribute.x == Approx(1.0F));
    REQUIRE(res.v3_attribute.y == Approx(1.0F));

    const std::array<Float4, 4U> pts = {p0, p1, p2, res.v3_position};
    const float a0 = TriangleSignedArea2D(
        pts[res.triangle_indices[0]], pts[res.triangle_indices[1]], pts[res.triangle_indices[2]]);
    const float a1 = TriangleSignedArea2D(
        pts[res.triangle_indices[3]], pts[res.triangle_indices[4]], pts[res.triangle_indices[5]]);
    REQUIRE(a0 == Approx(a1));
  }

  // Convention 2: v0 = BL, v1 = TL (right-angle), v2 = TR -> diag (v0, v2), v3 = BR = v0 + v2 - v1
  {
    const Float4 p0{-1.0F, 0.0F, 0.0F, 1.0F};
    const Float4 p1{-1.0F, 1.0F, 0.0F, 1.0F};
    const Float4 p2{0.0F, 1.0F, 0.0F, 1.0F};
    const Float4 u0{0.0F, 1.0F, 0.0F, 1.0F};
    const Float4 u1{0.0F, 0.0F, 0.0F, 1.0F};
    const Float4 u2{1.0F, 0.0F, 0.0F, 1.0F};

    const auto res = SynthesizeRectangleListCorner(p0, p1, p2, u0, u1, u2, RectDiagonalMode::kAuto);
    REQUIRE(res.resolved_diagonal == RectDiagonalMode::kDiagV0V2);
    REQUIRE(res.v3_position.x == Approx(0.0F));
    REQUIRE(res.v3_position.y == Approx(0.0F));
    REQUIRE(res.v3_attribute.x == Approx(1.0F));
    REQUIRE(res.v3_attribute.y == Approx(1.0F));

    const std::array<Float4, 4U> pts = {p0, p1, p2, res.v3_position};
    const float a0 = TriangleSignedArea2D(
        pts[res.triangle_indices[0]], pts[res.triangle_indices[1]], pts[res.triangle_indices[2]]);
    const float a1 = TriangleSignedArea2D(
        pts[res.triangle_indices[3]], pts[res.triangle_indices[4]], pts[res.triangle_indices[5]]);
    REQUIRE(a0 == Approx(a1));
  }

  // Convention 3: v0 = TL, v1 = BR, v2 = BL (right-angle) -> diag (v0, v1), v3 = TR = v0 + v1 - v2
  {
    const Float4 p0{-1.0F, 1.0F, 0.0F, 1.0F};
    const Float4 p1{0.0F, 0.0F, 0.0F, 1.0F};
    const Float4 p2{-1.0F, 0.0F, 0.0F, 1.0F};
    const Float4 u0{0.0F, 0.0F, 0.0F, 1.0F};
    const Float4 u1{1.0F, 1.0F, 0.0F, 1.0F};
    const Float4 u2{0.0F, 1.0F, 0.0F, 1.0F};

    const auto res = SynthesizeRectangleListCorner(p0, p1, p2, u0, u1, u2, RectDiagonalMode::kAuto);
    REQUIRE(res.resolved_diagonal == RectDiagonalMode::kDiagV0V1);
    REQUIRE(res.v3_position.x == Approx(0.0F));
    REQUIRE(res.v3_position.y == Approx(1.0F));
    REQUIRE(res.v3_attribute.x == Approx(1.0F));
    REQUIRE(res.v3_attribute.y == Approx(0.0F));

    const std::array<Float4, 4U> pts = {p0, p1, p2, res.v3_position};
    const float a0 = TriangleSignedArea2D(
        pts[res.triangle_indices[0]], pts[res.triangle_indices[1]], pts[res.triangle_indices[2]]);
    const float a1 = TriangleSignedArea2D(
        pts[res.triangle_indices[3]], pts[res.triangle_indices[4]], pts[res.triangle_indices[5]]);
    REQUIRE(a0 == Approx(a1));
  }

  // Rotated 45-degree square: longest edge (p0, p2) is automatically identified as diagonal.
  {
    const Float4 p0{0.0F, 1.0F, 0.0F, 1.0F};
    const Float4 p1{1.0F, 0.0F, 0.0F, 1.0F};
    const Float4 p2{0.0F, -1.0F, 0.0F, 1.0F};
    const auto res = SynthesizeRectangleListCorner(p0, p1, p2, p0, p1, p2, RectDiagonalMode::kAuto);
    REQUIRE(res.resolved_diagonal == RectDiagonalMode::kDiagV0V2);
    REQUIRE(res.v3_position.x == Approx(-1.0F));
    REQUIRE(res.v3_position.y == Approx(0.0F));
  }
}

TEST_CASE("Sized kPointList register decoding and viewport-scaled point sprite expansion",
          "[gpu][metal4][mesh][point_sprite]") {
  // PA_SU_POINT_SIZE: 12.4 half-extents -> 16 px wide (16*8=128), 8 px tall (8*8=64).
  const std::uint32_t pa_su_point_size = (128U << 16U) | 64U;
  const auto dims = DecodeXenosPointSizeRegister(pa_su_point_size);
  REQUIRE(dims[0] == Approx(16.0F));
  REQUIRE(dims[1] == Approx(8.0F));

  // PA_SU_POINT_MINMAX: min = 2 px (16), max = 64 px (512).
  const std::uint32_t pa_su_point_minmax = (512U << 16U) | 16U;
  const auto minmax = DecodeXenosPointMinMaxRegister(pa_su_point_minmax);
  REQUIRE(minmax[0] == Approx(2.0F));
  REQUIRE(minmax[1] == Approx(64.0F));

  // Expand 16x16 point sprite centered at (0, 0, 0, 1) on a 64x64 viewport -> NDC [-0.25, +0.25].
  const auto expanded =
      ExpandPointSprite(Float4{0.0F, 0.0F, 0.25F, 1.0F}, 16.0F, 16.0F, 1.0F, 64.0F, 64.0F, 64.0F);
  REQUIRE_FALSE(expanded.culled);
  REQUIRE(expanded.clamped_width_px == Approx(16.0F));
  REQUIRE(expanded.clamped_height_px == Approx(16.0F));

  REQUIRE(expanded.clip_positions[0].x == Approx(-0.25F));  // TL
  REQUIRE(expanded.clip_positions[0].y == Approx(+0.25F));
  REQUIRE(expanded.clip_positions[1].x == Approx(+0.25F));  // TR
  REQUIRE(expanded.clip_positions[1].y == Approx(+0.25F));
  REQUIRE(expanded.clip_positions[2].x == Approx(-0.25F));  // BL
  REQUIRE(expanded.clip_positions[2].y == Approx(-0.25F));
  REQUIRE(expanded.clip_positions[3].x == Approx(+0.25F));  // BR
  REQUIRE(expanded.clip_positions[3].y == Approx(-0.25F));

  // Exact screen-space [0..1] sprite UVs.
  REQUIRE(expanded.sprite_uvs[0] == std::array<float, 2U>{0.0F, 0.0F});
  REQUIRE(expanded.sprite_uvs[1] == std::array<float, 2U>{1.0F, 0.0F});
  REQUIRE(expanded.sprite_uvs[2] == std::array<float, 2U>{0.0F, 1.0F});
  REQUIRE(expanded.sprite_uvs[3] == std::array<float, 2U>{1.0F, 1.0F});

  // Perspective clip scaling (w = 2.0) and clamping to max_size_px.
  const auto clamped =
      ExpandPointSprite(Float4{0.0F, 0.0F, 0.5F, 2.0F}, 200.0F, 200.0F, 2.0F, 32.0F, 64.0F, 64.0F);
  REQUIRE(clamped.clamped_width_px == Approx(32.0F));
  REQUIRE(clamped.clip_positions[1].x == Approx(1.0F));

  // Zero-sized point gets culled.
  const auto zero_pt =
      ExpandPointSprite(Float4{0.0F, 0.0F, 0.0F, 1.0F}, 0.0F, 0.0F, 0.0F, 64.0F, 64.0F, 64.0F);
  REQUIRE(zero_pt.culled);
}

// =============================================================================
// 2. Live Metal 4.1 Golden Pixel & Compute-Memexport Tests
//    (Cleanly skipped in sandbox when no Metal device is available)
// =============================================================================

TEST_CASE("Live Metal 4.1 MTL4MeshRenderPipelineDescriptor golden pixel tests for kRectangleList "
          "and kQuadList",
          "[gpu][metal4][mesh][live]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("No Metal device available in sandbox; live Metal 4.1 golden test skipped.");
  }

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(&mem));

  MeshPipelineManager mgr;
  REQUIRE(mgr.Initialize(&ctx));

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;
  constexpr std::uint32_t k_vbuf = 0x00100000U;
  constexpr std::uint32_t k_ibuf = 0x00104000U;

  // Test 1A: Indexed big-endian kRectangleList covering top-left quadrant [0..32) x [0..32)
  // plus a second primitive containing reset index 0xFFFF (culled in Object shader!).
  WriteGuestFloat4(mem, k_vbuf + 0U * 32U + 0U, Float4{-1.0F, 1.0F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_vbuf + 0U * 32U + 16U, Float4{1.0F, 0.0F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_vbuf + 1U * 32U + 0U, Float4{0.0F, 1.0F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_vbuf + 1U * 32U + 16U, Float4{1.0F, 0.0F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_vbuf + 2U * 32U + 0U, Float4{-1.0F, 0.0F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_vbuf + 2U * 32U + 16U, Float4{1.0F, 0.0F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_vbuf + 3U * 32U + 0U, Float4{0.0F, 0.0F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_vbuf + 3U * 32U + 16U, Float4{0.0F, 0.0F, 1.0F, 1.0F}, Endian::k8in32);

  WriteGuestU16(mem, k_ibuf + 0U, 0U, Endian::k8in16);
  WriteGuestU16(mem, k_ibuf + 2U, 1U, Endian::k8in16);
  WriteGuestU16(mem, k_ibuf + 4U, 2U, Endian::k8in16);
  WriteGuestU16(mem, k_ibuf + 6U, 3U, Endian::k8in16);
  WriteGuestU16(mem, k_ibuf + 8U, 0xFFFFU, Endian::k8in16);
  WriteGuestU16(mem, k_ibuf + 10U, 3U, Endian::k8in16);

  RectQuadMeshDrawRequest rect_req{};
  rect_req.primitive_type = PrimitiveType::kRectangleList;
  rect_req.vertex_base_bytes = k_vbuf;
  rect_req.vertex_stride_bytes = 32U;
  rect_req.vertex_endian = Endian::k8in32;
  rect_req.indexed = true;
  rect_req.index_format = IndexFormat::kInt16;
  rect_req.index_base_bytes = k_ibuf;
  rect_req.index_endian = Endian::k8in16;
  rect_req.index_count = 6U;
  rect_req.reset_enabled = true;
  rect_req.reset_index = 0xFFFFU;
  rect_req.diagonal_mode = RectDiagonalMode::kAuto;

  std::vector<std::uint8_t> rect_img;
  REQUIRE(mgr.RenderRectQuadToRgba8(rect_req, k_w, k_h, rect_img));

  // Inside top-left quadrant (including synthesized 4th corner near (30, 30)!) must be pure red.
  REQUIRE(SampleRgba8(rect_img, k_w, 4U, 4U) == std::array<std::uint8_t, 4U>{255U, 0U, 0U, 255U});
  REQUIRE(SampleRgba8(rect_img, k_w, 30U, 30U) == std::array<std::uint8_t, 4U>{255U, 0U, 0U, 255U});
  // Outside top-left quadrant must remain clear transparent black.
  REQUIRE(SampleRgba8(rect_img, k_w, 48U, 16U) == std::array<std::uint8_t, 4U>{0U, 0U, 0U, 0U});
  REQUIRE(SampleRgba8(rect_img, k_w, 48U, 48U) == std::array<std::uint8_t, 4U>{0U, 0U, 0U, 0U});

  // Test 1B: kQuadList centered green quad covering [16..48) x [16..48) (NDC [-0.5, +0.5]).
  constexpr std::uint32_t k_qbuf = 0x00108000U;
  WriteGuestFloat4(mem, k_qbuf + 0U * 32U + 0U, Float4{-0.5F, 0.5F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_qbuf + 0U * 32U + 16U, Float4{0.0F, 1.0F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_qbuf + 1U * 32U + 0U, Float4{0.5F, 0.5F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_qbuf + 1U * 32U + 16U, Float4{0.0F, 1.0F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_qbuf + 2U * 32U + 0U, Float4{0.5F, -0.5F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_qbuf + 2U * 32U + 16U, Float4{0.0F, 1.0F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_qbuf + 3U * 32U + 0U, Float4{-0.5F, -0.5F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_qbuf + 3U * 32U + 16U, Float4{0.0F, 1.0F, 0.0F, 1.0F}, Endian::k8in32);

  RectQuadMeshDrawRequest quad_req{};
  quad_req.primitive_type = PrimitiveType::kQuadList;
  quad_req.vertex_base_bytes = k_qbuf;
  quad_req.vertex_stride_bytes = 32U;
  quad_req.vertex_endian = Endian::k8in32;
  quad_req.indexed = false;
  quad_req.index_count = 4U;

  std::vector<std::uint8_t> quad_img;
  REQUIRE(mgr.RenderRectQuadToRgba8(quad_req, k_w, k_h, quad_img));

  REQUIRE(SampleRgba8(quad_img, k_w, 32U, 32U) == std::array<std::uint8_t, 4U>{0U, 255U, 0U, 255U});
  REQUIRE(SampleRgba8(quad_img, k_w, 18U, 45U) == std::array<std::uint8_t, 4U>{0U, 255U, 0U, 255U});
  REQUIRE(SampleRgba8(quad_img, k_w, 4U, 4U) == std::array<std::uint8_t, 4U>{0U, 0U, 0U, 0U});
  REQUIRE(SampleRgba8(quad_img, k_w, 60U, 60U) == std::array<std::uint8_t, 4U>{0U, 0U, 0U, 0U});

  REQUIRE(mgr.Stats().rect_quad_draws == 2U);
  mgr.Shutdown();
  ctx.Shutdown();
  mem.Shutdown();
}

TEST_CASE("Live Metal 4.1 sized kPointList point sprite Mesh shader golden pixel and UV test",
          "[gpu][metal4][mesh][point_sprite][live]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("No Metal device available in sandbox; live Metal 4.1 point sprite test skipped.");
  }

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(&mem));

  MeshPipelineManager mgr;
  REQUIRE(mgr.Initialize(&ctx));

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;
  constexpr std::uint32_t k_pbuf = 0x00110000U;

  // Center point with per-vertex psize = 16.0 px -> covers pixels [24..39] x [24..39].
  WriteGuestFloat4(mem, k_pbuf + 0U, Float4{0.0F, 0.0F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_pbuf + 16U, Float4{1.0F, 1.0F, 1.0F, 1.0F}, Endian::k8in32);
  WriteGuestF32(mem, k_pbuf + 32U, 16.0F, Endian::k8in32);

  PointSpriteMeshDrawRequest pt_req{};
  pt_req.vertex_base_bytes = k_pbuf;
  pt_req.vertex_stride_bytes = 48U;
  pt_req.vertex_endian = Endian::k8in32;
  pt_req.point_count = 1U;
  pt_req.psize_offset_bytes = 32U;
  pt_req.use_per_vertex_psize = true;
  pt_req.min_size_px = 1.0F;
  pt_req.max_size_px = 64.0F;
  pt_req.viewport_width = static_cast<float>(k_w);
  pt_req.viewport_height = static_cast<float>(k_h);
  pt_req.target.output_uv_as_color = true;

  std::vector<std::uint8_t> img;
  REQUIRE(mgr.RenderPointSpriteToRgba8(pt_req, k_w, k_h, img));

  // Pixels outside [24..39] must be empty.
  REQUIRE(SampleRgba8(img, k_w, 20U, 32U)[3] == 0U);
  REQUIRE(SampleRgba8(img, k_w, 44U, 32U)[3] == 0U);
  REQUIRE(SampleRgba8(img, k_w, 32U, 20U)[3] == 0U);
  REQUIRE(SampleRgba8(img, k_w, 32U, 44U)[3] == 0U);

  // Verify [0..1] screen-space sprite UV gradient across all 4 quadrants of the 16x16 sprite.
  const auto tl = SampleRgba8(img, k_w, 25U, 25U);
  const auto tr = SampleRgba8(img, k_w, 38U, 25U);
  const auto bl = SampleRgba8(img, k_w, 25U, 38U);
  const auto br = SampleRgba8(img, k_w, 38U, 38U);
  REQUIRE(tl[3] == 255U);
  REQUIRE(tr[3] == 255U);
  REQUIRE(bl[3] == 255U);
  REQUIRE(br[3] == 255U);
  REQUIRE(tl[0] < 48U);
  REQUIRE(tl[1] < 48U);
  REQUIRE(tr[0] > 200U);
  REQUIRE(tr[1] < 48U);
  REQUIRE(bl[0] < 48U);
  REQUIRE(bl[1] > 200U);
  REQUIRE(br[0] > 200U);
  REQUIRE(br[1] > 200U);

  REQUIRE(mgr.Stats().point_sprite_draws == 1U);
  mgr.Shutdown();
  ctx.Shutdown();
  mem.Shutdown();
}

TEST_CASE("Live Metal 4.1 hardware tessellation Mesh shaders (discrete, continuous, adaptive) and "
          "compute memexport round-trip",
          "[gpu][metal4][mesh][tess][live]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("No Metal device available in sandbox; live Metal 4.1 tessellation test skipped.");
  }

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(&mem));

  MeshPipelineManager mgr;
  REQUIRE(mgr.Initialize(&ctx));

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;
  constexpr std::uint32_t k_tri_buf = 0x00120000U;
  constexpr std::uint32_t k_quad_buf = 0x00124000U;
  constexpr std::uint32_t k_memexport_buf = 0x00128000U;

  // Full-screen-spanning triangle patch (covers bottom-left half cleanly).
  WriteGuestFloat4(mem, k_tri_buf + 0U * 32U + 0U, Float4{-1.0F, 1.0F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_tri_buf + 0U * 32U + 16U, Float4{1.0F, 0.5F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_tri_buf + 1U * 32U + 0U, Float4{-1.0F, -1.0F, 0.0F, 1.0F},
                   Endian::k8in32);
  WriteGuestFloat4(mem, k_tri_buf + 1U * 32U + 16U, Float4{1.0F, 0.5F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_tri_buf + 2U * 32U + 0U, Float4{1.0F, -1.0F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_tri_buf + 2U * 32U + 16U, Float4{1.0F, 0.5F, 0.0F, 1.0F}, Endian::k8in32);

  // Full-screen quad patch: cp[0]=(-1,-1), cp[1]=(1,-1), cp[2]=(1,1), cp[3]=(-1,1).
  WriteGuestFloat4(mem, k_quad_buf + 0U * 32U + 0U, Float4{-1.0F, -1.0F, 0.0F, 1.0F},
                   Endian::k8in32);
  WriteGuestFloat4(mem, k_quad_buf + 0U * 32U + 16U, Float4{0.0F, 0.5F, 1.0F, 1.0F},
                   Endian::k8in32);
  WriteGuestFloat4(mem, k_quad_buf + 1U * 32U + 0U, Float4{1.0F, -1.0F, 0.0F, 1.0F},
                   Endian::k8in32);
  WriteGuestFloat4(mem, k_quad_buf + 1U * 32U + 16U, Float4{0.0F, 0.5F, 1.0F, 1.0F},
                   Endian::k8in32);
  WriteGuestFloat4(mem, k_quad_buf + 2U * 32U + 0U, Float4{1.0F, 1.0F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_quad_buf + 2U * 32U + 16U, Float4{0.0F, 0.5F, 1.0F, 1.0F},
                   Endian::k8in32);
  WriteGuestFloat4(mem, k_quad_buf + 3U * 32U + 0U, Float4{-1.0F, 1.0F, 0.0F, 1.0F},
                   Endian::k8in32);
  WriteGuestFloat4(mem, k_quad_buf + 3U * 32U + 16U, Float4{0.0F, 0.5F, 1.0F, 1.0F},
                   Endian::k8in32);

  // Test 3A: Continuous triangle patch (T = 5.5 -> fractional-even 6 segments).
  TessPatchMeshDrawRequest tri_req{};
  tri_req.patch_type = PrimitiveType::kTrianglePatch;
  tri_req.tess_mode = TessellationMode::kContinuous;
  tri_req.eval_mode = TessellationEvalMode::kLinear;
  tri_req.vertex_base_bytes = k_tri_buf;
  tri_req.vertex_stride_bytes = 32U;
  tri_req.vertex_endian = Endian::k8in32;
  tri_req.patch_count = 1U;
  tri_req.uniform_tess_level = 5.5F;

  std::vector<std::uint8_t> tri_img;
  REQUIRE(mgr.RenderTessPatchToRgba8(tri_req, k_w, k_h, tri_img));
  REQUIRE(SampleRgba8(tri_img, k_w, 12U, 52U)[0] == 255U);
  REQUIRE(SampleRgba8(tri_img, k_w, 12U, 52U)[3] == 255U);
  REQUIRE(SampleRgba8(tri_img, k_w, 52U, 12U)[3] == 0U);

  // Test 3B: Adaptive quad patch with mismatched outer edges (2, 4, 6, 8) and inside (6, 6).
  // Every single pixel in the 64x64 viewport must be 100% watertightly covered (ZERO cracks!).
  TessPatchMeshDrawRequest aquad_req{};
  aquad_req.patch_type = PrimitiveType::kQuadPatch;
  aquad_req.tess_mode = TessellationMode::kAdaptive;
  aquad_req.eval_mode = TessellationEvalMode::kLinear;
  aquad_req.vertex_base_bytes = k_quad_buf;
  aquad_req.vertex_stride_bytes = 32U;
  aquad_req.vertex_endian = Endian::k8in32;
  aquad_req.patch_count = 1U;
  aquad_req.edge_factors = {2.0F, 4.0F, 6.0F, 8.0F};
  aquad_req.inside_factors = {6.0F, 6.0F};

  std::vector<std::uint8_t> aquad_img;
  REQUIRE(mgr.RenderTessPatchToRgba8(aquad_req, k_w, k_h, aquad_img));
  std::uint32_t uncovered = 0U;
  for (std::uint32_t y = 0U; y < k_h; ++y) {
    for (std::uint32_t x = 0U; x < k_w; ++x) {
      if (SampleRgba8(aquad_img, k_w, x, y)[3] != 255U) {
        ++uncovered;
      }
    }
  }
  REQUIRE(uncovered == 0U);

  // Test 3C: Continuous quad patch (T = 3.5 -> fractional-even 4x4) + multi-tile discrete quad
  // patch (12x12 -> 4 mesh threadgroups via 8x8 tiling).
  TessPatchMeshDrawRequest cont_quad_req = aquad_req;
  cont_quad_req.tess_mode = TessellationMode::kContinuous;
  cont_quad_req.uniform_tess_level = 3.5F;
  std::vector<std::uint8_t> cont_img;
  REQUIRE(mgr.RenderTessPatchToRgba8(cont_quad_req, k_w, k_h, cont_img));
  REQUIRE(SampleRgba8(cont_img, k_w, 32U, 32U)[2] == 255U);
  REQUIRE(SampleRgba8(cont_img, k_w, 32U, 32U)[3] == 255U);

  TessPatchMeshDrawRequest tiled_quad_req = aquad_req;
  tiled_quad_req.tess_mode = TessellationMode::kDiscrete;
  tiled_quad_req.uniform_tess_level = 12.0F;
  std::vector<std::uint8_t> tiled_img;
  REQUIRE(mgr.RenderTessPatchToRgba8(tiled_quad_req, k_w, k_h, tiled_img));
  std::uint32_t tiled_uncovered = 0U;
  for (std::uint32_t y = 0U; y < k_h; ++y) {
    for (std::uint32_t x = 0U; x < k_w; ++x) {
      if (SampleRgba8(tiled_img, k_w, x, y)[3] != 255U) {
        ++tiled_uncovered;
      }
    }
  }
  REQUIRE(tiled_uncovered == 0U);

  // Test 3D: Compute-memexport fallback (triangle patch discrete N=4 -> 15 vertices written
  // big-endian directly into zero-copy 512 MiB UMA guestRAMBuffer).
  TessMemexportComputeRequest memexp_req{};
  memexp_req.patch.patch_type = PrimitiveType::kTrianglePatch;
  memexp_req.patch.tess_mode = TessellationMode::kDiscrete;
  memexp_req.patch.eval_mode = TessellationEvalMode::kLinear;
  memexp_req.patch.vertex_base_bytes = k_tri_buf;
  memexp_req.patch.vertex_stride_bytes = 32U;
  memexp_req.patch.vertex_endian = Endian::k8in32;
  memexp_req.patch.patch_count = 1U;
  memexp_req.patch.uniform_tess_level = 4.0F;
  memexp_req.memexport_base_bytes = k_memexport_buf;
  memexp_req.memexport_stride_bytes = 32U;
  memexp_req.memexport_endian = Endian::k8in32;
  memexp_req.memexport_max_vertices = 15U;

  Metal4BarrierTracker comp_tracker;
  REQUIRE(ctx.BeginFrame());
  comp_tracker.BeginCommandBuffer();
  REQUIRE(mgr.EncodeTessMemexportCompute(memexp_req, &comp_tracker));
  comp_tracker.EndCommandBuffer();
  const std::uint64_t comp_fence = ctx.EndAndCommitFrame();
  REQUIRE(comp_fence > 0U);
  REQUIRE(ctx.WaitForFence(comp_fence, 5000U));

  // Vertex 0: (row=0, col=0) -> u=1, v=0, w=0 -> cp[0] = (-1, 1, 0, 1)
  const Float4 exp_v0 = ReadGuestFloat4(mem, k_memexport_buf + 0U * 32U, Endian::k8in32);
  REQUIRE(exp_v0.x == Approx(-1.0F));
  REQUIRE(exp_v0.y == Approx(1.0F));
  // Vertex 4: (row=0, col=4) -> u=0, v=1, w=0 -> cp[1] = (-1, -1, 0, 1)
  const Float4 exp_v4 = ReadGuestFloat4(mem, k_memexport_buf + 4U * 32U, Endian::k8in32);
  REQUIRE(exp_v4.x == Approx(-1.0F));
  REQUIRE(exp_v4.y == Approx(-1.0F));
  // Vertex 14: (row=4, col=0) -> u=0, v=0, w=1 -> cp[2] = (1, -1, 0, 1)
  const Float4 exp_v14 = ReadGuestFloat4(mem, k_memexport_buf + 14U * 32U, Endian::k8in32);
  REQUIRE(exp_v14.x == Approx(1.0F));
  REQUIRE(exp_v14.y == Approx(-1.0F));

  REQUIRE(mgr.Stats().tess_patch_draws == 4U);
  REQUIRE(mgr.Stats().tess_memexport_dispatches == 1U);
  mgr.Shutdown();
  ctx.Shutdown();
  mem.Shutdown();
}

TEST_CASE("S7-GPU-01: SynthesizeRectangleListCorner perspective & aspect-ratio rectlist accuracy",
          "[gpu][mesh][s7]") {
  const Float4 uv0{.x = 0.0F, .y = 0.0F, .z = 0.0F, .w = 1.0F};
  const Float4 uv1{.x = 1.0F, .y = 0.0F, .z = 0.0F, .w = 1.0F};
  const Float4 uv2{.x = 0.0F, .y = 1.0F, .z = 0.0F, .w = 1.0F};

  // 1. Strongly foreshortened perspective 3D quad where longest 2D NDC edge is v0-v1 (NOT v1-v2!):
  //    In world space, v0 is origin corner, v1 = v0 + U, v2 = v0 + V, true v3 = v1 + v2 - v0.
  //    With w0 = 1.0, w1 = 2.0, w2 = 4.0:
  //      NDC(v0) = (-0.5, -0.5), NDC(v1) = (0.5, -0.25), NDC(v2) = (-0.1, 0.25).
  //      |p1 - p0|^2 = 1.0625 (LONGEST 2D NDC edge!), |p2 - p1|^2 = 0.61, |p2 - p0|^2 = 0.7225.
  //    Old longest-edge heuristic wrongly picked kDiagV0V1 and computed v3 = v0 + v1 - v2 (w=-1!).
  //    S7-GPU-01 canonical Xenos VGT rule keeps kDiagV1V2 and exact 4D clip-space v3 = v1+v2-v0!
  const Float4 p0{.x = -0.5F, .y = -0.5F, .z = 0.2F, .w = 1.0F};
  const Float4 p1{.x = 1.0F, .y = -0.5F, .z = 0.8F, .w = 2.0F};
  const Float4 p2{.x = -0.4F, .y = 1.0F, .z = 2.4F, .w = 4.0F};
  const RectSynthesisResult persp = SynthesizeRectangleListCorner(
      p0, p1, p2, uv0, uv1, uv2, RectDiagonalMode::kAuto, 1280.0F, 720.0F);
  CHECK(persp.resolved_diagonal == RectDiagonalMode::kDiagV1V2);
  CHECK(persp.v3_position.x == Approx((p1.x + p2.x) - p0.x));
  CHECK(persp.v3_position.y == Approx((p1.y + p2.y) - p0.y));
  CHECK(persp.v3_position.z == Approx((p1.z + p2.z) - p0.z));
  CHECK(persp.v3_position.w == Approx((p1.w + p2.w) - p0.w));
  CHECK(persp.v3_position.w == Approx(5.0F));
  CHECK(persp.v3_attribute.x == Approx(1.0F));
  CHECK(persp.v3_attribute.y == Approx(1.0F));

  // 2. Rotated 2D right-angle quad on 16:9 viewport (1280x720) with right-angle at v1:
  //    Screen-space square rotated 45 deg: s1=(0,0), s0=(100,100), s2=(-100,100).
  //    In NDC (x /= 640, y /= 360), aspect distortion skews angle at v1 unless viewport_scale is
  //    applied! Passing 1280x720 must detect right angle at v1 (kDiagV0V2).
  const Float4 r0{.x = 100.0F / 640.0F, .y = 100.0F / 360.0F, .z = 0.5F, .w = 1.0F};
  const Float4 r1{.x = 0.0F, .y = 0.0F, .z = 0.5F, .w = 1.0F};
  const Float4 r2{.x = -100.0F / 640.0F, .y = 100.0F / 360.0F, .z = 0.5F, .w = 1.0F};
  const RectSynthesisResult rot = SynthesizeRectangleListCorner(
      r0, r1, r2, uv0, uv1, uv2, RectDiagonalMode::kAuto, 1280.0F, 720.0F);
  CHECK(rot.resolved_diagonal == RectDiagonalMode::kDiagV0V2);
  CHECK(rot.v3_position.x == Approx(0.0F).margin(1e-5F));
  CHECK(rot.v3_position.y == Approx(200.0F / 360.0F).margin(1e-5F));

  // 3. Near-horizon w <= 0 safety guard: explicit kDiagV1V2 where p1.w + p2.w - p0.w <= 0
  //    must clamp v3.w positive instead of flipping the 4th corner behind the camera.
  const Float4 h0{.x = 0.0F, .y = 0.0F, .z = 1.0F, .w = 5.0F};
  const Float4 h1{.x = 1.0F, .y = 0.0F, .z = 0.5F, .w = 2.0F};
  const Float4 h2{.x = 0.0F, .y = 1.0F, .z = 0.5F, .w = 2.0F};
  const RectSynthesisResult guarded = SynthesizeRectangleListCorner(
      h0, h1, h2, uv0, uv1, uv2, RectDiagonalMode::kDiagV1V2, 1280.0F, 720.0F);
  CHECK(guarded.v3_position.w > 0.0F);
  CHECK(guarded.v3_position.w == Approx(2.0F));
}

}  // namespace xello::gpu::metal4
