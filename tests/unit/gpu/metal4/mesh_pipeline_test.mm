// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/metal4/mesh_pipeline.h"
#include "xello/base/cvar.h"
#include "xello/gpu/common/command_processor.h"
#include "xello/gpu/common/edram_math.h"
#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/xenos.h"
#include "xello/gpu/metal4/edram_rov.h"
#include "xello/gpu/metal4/metal4_barrier_tracker.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/gpu/ucode/msl4_emitter.h"
#include "xello/gpu/ucode/ucode.h"
#include "xello/gpu/ucode/ucode_decoder.h"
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

namespace {

class TessTestUcodeBuilder {
 public:
  void AddCf(const ucode::ControlFlowInstruction& cf) { cfs_.push_back(cf); }
  std::uint32_t AddAlu(const ucode::AluInstruction& alu) {
    const auto idx = static_cast<std::uint32_t>(body_.size());
    body_.push_back(ucode::EncodeAlu(alu));
    return idx;
  }
  std::uint32_t AddVFetch(const ucode::VertexFetchInstruction& vf) {
    const auto idx = static_cast<std::uint32_t>(body_.size());
    body_.push_back(ucode::EncodeVertexFetch(vf));
    return idx;
  }
  [[nodiscard]] std::vector<std::uint32_t> Build() const {
    std::vector<ucode::ControlFlowInstruction> padded = cfs_;
    if ((padded.size() % 2U) != 0U) {
      padded.push_back(ucode::ControlFlowInstruction{.opcode = ucode::ControlFlowOpcode::kNop});
    }
    const auto cf_slots = static_cast<std::uint32_t>(padded.size() / 2U);
    for (auto& cf : padded) {
      if (ucode::IsControlFlowExec(cf.opcode)) {
        cf.address += cf_slots;
      }
    }
    std::vector<std::uint32_t> out;
    out.reserve((cf_slots + body_.size()) * 3U);
    for (std::size_t i = 0U; i < padded.size(); i += 2U) {
      const ucode::RawInstructionSlot pair = ucode::PackControlFlowPair(
          ucode::EncodeControlFlow(padded[i]), ucode::EncodeControlFlow(padded[i + 1U]));
      out.push_back(pair.dword_0);
      out.push_back(pair.dword_1);
      out.push_back(pair.dword_2);
    }
    for (const auto& slot : body_) {
      out.push_back(slot.dword_0);
      out.push_back(slot.dword_1);
      out.push_back(slot.dword_2);
    }
    return out;
  }

 private:
  std::vector<ucode::ControlFlowInstruction> cfs_;
  std::vector<ucode::RawInstructionSlot> body_;
};

void WriteVsFloat4Const(RegisterFile& regs, std::uint32_t slot, std::array<float, 4U> v) {
  const std::uint32_t base = alu_const_base + (slot * 4U);
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    regs.Write(base + i, std::bit_cast<std::uint32_t>(v[i]));
  }
}

void WritePsFloat4Const(RegisterFile& regs, std::uint32_t slot, std::array<float, 4U> v) {
  const std::uint32_t base = alu_const_base + ((256U + slot) * 4U);
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    regs.Write(base + i, std::bit_cast<std::uint32_t>(v[i]));
  }
}

void WriteVsRaw4Const(RegisterFile& regs, std::uint32_t slot, std::array<std::uint32_t, 4U> w) {
  const std::uint32_t base = alu_const_base + (slot * 4U);
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    regs.Write(base + i, w[i]);
  }
}

void ConfigureTessVfc(RegisterFile& regs, std::uint32_t slot, std::uint32_t phys_addr,
                      std::uint32_t size_dwords, Endian endian) {
  VertexFetchConstant vfc{};
  vfc.words[0] = (phys_addr & ~0x3U) | 0x3U;
  vfc.words[1] = static_cast<std::uint32_t>(endian) | ((size_dwords & 0x00FFFFFFU) << 2U);
  regs.SetVertexFetchConstant(slot, vfc);
}

void ConfigureTessVfc0(RegisterFile& regs, std::uint32_t phys_addr, std::uint32_t size_dwords,
                       Endian endian) {
  ConfigureTessVfc(regs, 0U, phys_addr, size_dwords, endian);
}

// Guest domain VS using authentic ATI Xenos R500 implicit QuadPatch ABI:
//   r0 = (patch_index, u_sym, v_sym, 0) where u_sym/v_sym in [0, 0.5], r1 = (QUADID, 0, 0, 0).
// Reads 48-byte stride patch records (pos_origin + extent + patch_color) via vfetch r0.x,
// reconstructs full (u, v) in [0, 1] using c[2] = (0, 1, 2, 3) + QUADID, computes
// oPos = origin + (u*extent.x, v*extent.y, 0, 0) + c[0], and exports color (modulated by
// c[1] when bool b[0]==true) into interpolator oInterp7 (proving > interp3!).
std::vector<std::uint32_t> BuildGuestDomain48BInterp7VsUcode() {
  constexpr std::uint8_t k_swiz_xxxx =
      ucode::EncodeAluSwizzle({ucode::SwizzleChannel::kX, ucode::SwizzleChannel::kX,
                               ucode::SwizzleChannel::kX, ucode::SwizzleChannel::kX});
  constexpr std::uint8_t k_swiz_yyyy =
      ucode::EncodeAluSwizzle({ucode::SwizzleChannel::kY, ucode::SwizzleChannel::kY,
                               ucode::SwizzleChannel::kY, ucode::SwizzleChannel::kY});
  constexpr std::uint8_t k_swiz_zzzz =
      ucode::EncodeAluSwizzle({ucode::SwizzleChannel::kZ, ucode::SwizzleChannel::kZ,
                               ucode::SwizzleChannel::kZ, ucode::SwizzleChannel::kZ});
  constexpr std::uint8_t k_swiz_wwww =
      ucode::EncodeAluSwizzle({ucode::SwizzleChannel::kW, ucode::SwizzleChannel::kW,
                               ucode::SwizzleChannel::kW, ucode::SwizzleChannel::kW});
  constexpr std::uint8_t k_swiz_yzyz =
      ucode::EncodeAluSwizzle({ucode::SwizzleChannel::kY, ucode::SwizzleChannel::kZ,
                               ucode::SwizzleChannel::kY, ucode::SwizzleChannel::kZ});
  constexpr std::uint8_t k_swiz_zyzy =
      ucode::EncodeAluSwizzle({ucode::SwizzleChannel::kZ, ucode::SwizzleChannel::kY,
                               ucode::SwizzleChannel::kZ, ucode::SwizzleChannel::kY});
  constexpr std::uint8_t k_swiz_zwzw =
      ucode::EncodeAluSwizzle({ucode::SwizzleChannel::kZ, ucode::SwizzleChannel::kW,
                               ucode::SwizzleChannel::kZ, ucode::SwizzleChannel::kW});
  constexpr std::uint8_t k_swiz_xwxw =
      ucode::EncodeAluSwizzle({ucode::SwizzleChannel::kX, ucode::SwizzleChannel::kW,
                               ucode::SwizzleChannel::kX, ucode::SwizzleChannel::kW});
  constexpr std::uint8_t k_swiz_xyxy =
      ucode::EncodeAluSwizzle({ucode::SwizzleChannel::kX, ucode::SwizzleChannel::kY,
                               ucode::SwizzleChannel::kX, ucode::SwizzleChannel::kY});
  const std::uint16_t vf_swiz =
      ucode::EncodeFetchDstSwizzle({ucode::SwizzleChannel::kX, ucode::SwizzleChannel::kY,
                                    ucode::SwizzleChannel::kZ, ucode::SwizzleChannel::kW});
  TessTestUcodeBuilder b;
  const std::uint32_t vf0 = b.AddVFetch(ucode::VertexFetchInstruction{
      .src_reg = 0U,
      .src_swiz = 0U,  // r0.x = QuadPatch INDEX
      .dst_reg = 2U,
      .dst_swiz = vf_swiz,
      .const_index = 0U,
      .const_index_sel = 0U,
      .format = ucode::VertexFormat::k32_32_32_32Float,
      .stride = 12U,  // 48-byte stride!
      .offset = 0,
  });
  (void)b.AddVFetch(ucode::VertexFetchInstruction{
      .src_reg = 0U,
      .src_swiz = 0U,
      .dst_reg = 3U,
      .dst_swiz = vf_swiz,
      .const_index = 0U,
      .const_index_sel = 0U,
      .format = ucode::VertexFormat::k32_32_32_32Float,
      .is_mini_fetch = true,
      .stride = 12U,
      .offset = 4,
  });
  (void)b.AddVFetch(ucode::VertexFetchInstruction{
      .src_reg = 0U,
      .src_swiz = 0U,
      .dst_reg = 4U,
      .dst_swiz = vf_swiz,
      .const_index = 0U,
      .const_index_sel = 0U,
      .format = ucode::VertexFormat::k32_32_32_32Float,
      .is_mini_fetch = true,
      .stride = 12U,
      .offset = 8,
  });

  // Reconstruct full (u, v) in r6.xy from symmetric r0.yz = (u_sym, v_sym) and r1.x = QUADID:
  //   r6.xy = (u_sym, v_sym), r6.zw = (1 - u_sym, 1 - v_sym), r7 = QUADID - (0, 1, 2, 3)
  const std::uint32_t alu_uv = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 6U,
      .vector_write_mask = 0x3U,
      .src_reg = {0U, 0U, 0U},
      .src_swiz = {k_swiz_yzyz, k_swiz_yzyz, 0x00U},
  });
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kAdd,
      .vector_dest = 6U,
      .vector_write_mask = 0xCU,
      .src_reg = {2U, 0U, 0U},
      .src_is_const = {true, false, false},
      .src_swiz = {k_swiz_yyyy, k_swiz_yzyz, 0x00U},
      .src_negate = {false, true, false},
  });
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kAdd,
      .vector_dest = 7U,
      .vector_write_mask = 0xFU,
      .src_reg = {1U, 2U, 0U},
      .src_is_const = {false, true, false},
      .src_swiz = {k_swiz_xxxx, 0x00U, 0x00U},
      .src_negate = {false, true, false},
  });
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kCndEq,
      .vector_dest = 6U,
      .vector_write_mask = 0x3U,
      .src_reg = {7U, 6U, 6U},
      .src_swiz = {k_swiz_yyyy, k_swiz_zyzy, k_swiz_xyxy},
  });
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kCndEq,
      .vector_dest = 6U,
      .vector_write_mask = 0x3U,
      .src_reg = {7U, 6U, 6U},
      .src_swiz = {k_swiz_zzzz, k_swiz_zwzw, k_swiz_xyxy},
  });
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kCndEq,
      .vector_dest = 6U,
      .vector_write_mask = 0x3U,
      .src_reg = {7U, 6U, 6U},
      .src_swiz = {k_swiz_wwww, k_swiz_xwxw, k_swiz_xyxy},
  });

  // r5 = r6 * r3 (extent, zw=0) + r2 (origin) -> (origin.x + u*extent.x, origin.y + v*extent.y,
  // ...)
  const std::uint32_t alu_pos = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMulAdd,
      .vector_dest = 5U,
      .vector_write_mask = 0xFU,
      .src_reg = {6U, 3U, 2U},
      .src_swiz = {0x00U, 0x00U, 0x00U},
  });
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kAdd,
      .vector_dest = static_cast<std::uint8_t>(ucode::export_position),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {5U, 0U, 0U},
      .src_is_const = {false, true, false},
  });

  const std::uint32_t alu_c_true = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMul,
      .vector_dest = 7U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {4U, 1U, 0U},
      .src_is_const = {false, true, false},
  });
  const std::uint32_t alu_c_false = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 7U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {4U, 4U, 0U},
  });

  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec,
      .address = vf0,
      .count = 3U,
      .serialize = 0x15U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec,
      .address = alu_uv,
      .count = 6U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kPosition,
      .alloc_size = 0U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec,
      .address = alu_pos,
      .count = 2U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kInterpolators,
      .alloc_size = 7U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kCondExec,
      .address = alu_c_true,
      .count = 1U,
      .bool_addr = 0U,
      .condition = true,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kCondExecEnd,
      .address = alu_c_false,
      .count = 1U,
      .bool_addr = 0U,
      .condition = false,
  });
  return b.Build();
}

// Guest PS consuming interpolator 7 (r[7], beyond interp0..3!) -> oC0.
std::vector<std::uint32_t> BuildReadInterp7PsUcode() {
  TessTestUcodeBuilder b;
  const std::uint32_t s0 = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {7U, 7U, 0U},
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kInterpolators,
      .alloc_size = 7U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExecEnd,
      .address = s0,
      .count = 1U,
  });
  return b.Build();
}

// Guest domain VS using authentic Xenos implicit QuadPatch ABI:
//   r0 = (patch_index, u_sym, v_sym, 0), r1 = (QUADID, 0, 0, 0).
// Reconstructs (u, v) via c[2] = (0, 1, 2, 3) and exports (u, v, QUADID + 10, patch_index + 0.5)
// via eA/eM0 memexport at slot = u*N + v*N*(N+1)!
std::vector<std::uint32_t> BuildGuestDomainMemExportVsUcode() {
  constexpr std::uint8_t k_swiz_xxxx =
      ucode::EncodeAluSwizzle({ucode::SwizzleChannel::kX, ucode::SwizzleChannel::kX,
                               ucode::SwizzleChannel::kX, ucode::SwizzleChannel::kX});
  constexpr std::uint8_t k_swiz_yyyy =
      ucode::EncodeAluSwizzle({ucode::SwizzleChannel::kY, ucode::SwizzleChannel::kY,
                               ucode::SwizzleChannel::kY, ucode::SwizzleChannel::kY});
  constexpr std::uint8_t k_swiz_zzzz =
      ucode::EncodeAluSwizzle({ucode::SwizzleChannel::kZ, ucode::SwizzleChannel::kZ,
                               ucode::SwizzleChannel::kZ, ucode::SwizzleChannel::kZ});
  constexpr std::uint8_t k_swiz_wwww =
      ucode::EncodeAluSwizzle({ucode::SwizzleChannel::kW, ucode::SwizzleChannel::kW,
                               ucode::SwizzleChannel::kW, ucode::SwizzleChannel::kW});
  constexpr std::uint8_t k_swiz_yzyz =
      ucode::EncodeAluSwizzle({ucode::SwizzleChannel::kY, ucode::SwizzleChannel::kZ,
                               ucode::SwizzleChannel::kY, ucode::SwizzleChannel::kZ});
  constexpr std::uint8_t k_swiz_zyzy =
      ucode::EncodeAluSwizzle({ucode::SwizzleChannel::kZ, ucode::SwizzleChannel::kY,
                               ucode::SwizzleChannel::kZ, ucode::SwizzleChannel::kY});
  constexpr std::uint8_t k_swiz_zwzw =
      ucode::EncodeAluSwizzle({ucode::SwizzleChannel::kZ, ucode::SwizzleChannel::kW,
                               ucode::SwizzleChannel::kZ, ucode::SwizzleChannel::kW});
  constexpr std::uint8_t k_swiz_xwxw =
      ucode::EncodeAluSwizzle({ucode::SwizzleChannel::kX, ucode::SwizzleChannel::kW,
                               ucode::SwizzleChannel::kX, ucode::SwizzleChannel::kW});
  constexpr std::uint8_t k_swiz_xyxy =
      ucode::EncodeAluSwizzle({ucode::SwizzleChannel::kX, ucode::SwizzleChannel::kY,
                               ucode::SwizzleChannel::kX, ucode::SwizzleChannel::kY});

  TessTestUcodeBuilder b;
  // Reconstruct full (u, v) into r6.xy from r0.yz = (u_sym, v_sym) and r1.x = QUADID.
  const std::uint32_t uv0 = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 6U,
      .vector_write_mask = 0x3U,
      .src_reg = {0U, 0U, 0U},
      .src_swiz = {k_swiz_yzyz, k_swiz_yzyz, 0x00U},
  });
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kAdd,
      .vector_dest = 6U,
      .vector_write_mask = 0xCU,
      .src_reg = {2U, 0U, 0U},
      .src_is_const = {true, false, false},
      .src_swiz = {k_swiz_yyyy, k_swiz_yzyz, 0x00U},
      .src_negate = {false, true, false},
  });
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kAdd,
      .vector_dest = 7U,
      .vector_write_mask = 0xFU,
      .src_reg = {1U, 2U, 0U},
      .src_is_const = {false, true, false},
      .src_swiz = {k_swiz_xxxx, 0x00U, 0x00U},
      .src_negate = {false, true, false},
  });
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kCndEq,
      .vector_dest = 6U,
      .vector_write_mask = 0x3U,
      .src_reg = {7U, 6U, 6U},
      .src_swiz = {k_swiz_yyyy, k_swiz_zyzy, k_swiz_xyxy},
  });
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kCndEq,
      .vector_dest = 6U,
      .vector_write_mask = 0x3U,
      .src_reg = {7U, 6U, 6U},
      .src_swiz = {k_swiz_zzzz, k_swiz_zwzw, k_swiz_xyxy},
  });
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kCndEq,
      .vector_dest = 6U,
      .vector_write_mask = 0x3U,
      .src_reg = {7U, 6U, 6U},
      .src_swiz = {k_swiz_wwww, k_swiz_xwxw, k_swiz_xyxy},
  });

  // r2 = r6 * c[0]  -> r2.x = u * N, r2.y = v * N
  const std::uint32_t a0 = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMul,
      .vector_dest = 2U,
      .vector_write_mask = 0xFU,
      .src_reg = {6U, 0U, 0U},
      .src_is_const = {false, true, false},
  });
  // r3 = r2.yyyy * c[0].zzzz + r2.xxxx  -> linear vertex index [0..24]
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMulAdd,
      .vector_dest = 3U,
      .vector_write_mask = 0xFU,
      .src_reg = {2U, 0U, 2U},
      .src_is_const = {false, true, false},
      .src_swiz = {k_swiz_yyyy, k_swiz_zzzz, k_swiz_xxxx},
  });
  // r4.xy = r6.xy + c[1].xy  -> (u + c1.x, v + c1.y)
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kAdd,
      .vector_dest = 4U,
      .vector_write_mask = 0x3U,
      .src_reg = {6U, 1U, 0U},
      .src_is_const = {false, true, false},
  });
  // r4.z = r1.x + c[1].z  -> QUADID + c1.z
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kAdd,
      .vector_dest = 4U,
      .vector_write_mask = 0x4U,
      .src_reg = {1U, 1U, 0U},
      .src_is_const = {false, true, false},
      .src_swiz = {k_swiz_xxxx, 0x00U, 0x00U},
  });
  // r4.w = r0.x + c[1].w  -> patch_index + c1.w
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kAdd,
      .vector_dest = 4U,
      .vector_write_mask = 0x8U,
      .src_reg = {0U, 1U, 0U},
      .src_is_const = {false, true, false},
      .src_swiz = {k_swiz_xxxx, 0x00U, 0x00U},
  });

  const std::uint32_t m0 = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kAdd,
      .vector_dest = static_cast<std::uint8_t>(ucode::export_mem_addr),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {3U, 10U, 0U},
      .src_is_const = {false, true, false},
      .src_swiz = {k_swiz_xxxx, 0x00U, 0x00U},
  });
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = static_cast<std::uint8_t>(ucode::export_mem_data_first),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {4U, 4U, 0U},
  });

  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec,
      .address = uv0,
      .count = 6U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec,
      .address = a0,
      .count = 5U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kMemory,
      .alloc_size = 0U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExecEnd,
      .address = m0,
      .count = 2U,
  });
  return b.Build();
}

// Simple fullscreen VS reading 32B (pos, uv) from vf60 (const_index=20, disjoint from tf0..tf2!)
// -> oPos, oInterp0.
std::vector<std::uint32_t> BuildFullscreenUvVsUcode() {
  const std::uint16_t vf_swiz =
      ucode::EncodeFetchDstSwizzle({ucode::SwizzleChannel::kX, ucode::SwizzleChannel::kY,
                                    ucode::SwizzleChannel::kZ, ucode::SwizzleChannel::kW});
  TessTestUcodeBuilder b;
  const std::uint32_t vf0 = b.AddVFetch(ucode::VertexFetchInstruction{
      .src_reg = 0U,
      .dst_reg = 1U,
      .dst_swiz = vf_swiz,
      .const_index = 20U,
      .const_index_sel = 0U,
      .format = ucode::VertexFormat::k32_32_32_32Float,
      .stride = 8U,
      .offset = 0,
  });
  (void)b.AddVFetch(ucode::VertexFetchInstruction{
      .src_reg = 0U,
      .dst_reg = 2U,
      .dst_swiz = vf_swiz,
      .const_index = 20U,
      .const_index_sel = 0U,
      .format = ucode::VertexFormat::k32_32_32_32Float,
      .is_mini_fetch = true,
      .stride = 8U,
      .offset = 4,
  });
  const std::uint32_t p0 = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = static_cast<std::uint8_t>(ucode::export_position),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
  });
  const std::uint32_t i0 = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {2U, 2U, 0U},
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec,
      .address = vf0,
      .count = 2U,
      .serialize = 0x5U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kPosition,
      .alloc_size = 0U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec,
      .address = p0,
      .count = 1U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kInterpolators,
      .alloc_size = 0U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExecEnd,
      .address = i0,
      .count = 1U,
  });
  return b.Build();
}

}  // namespace

TEST_CASE("Sprint 11: Live Metal 4.1 Guest Domain-Shader Tessellation (xenos_domain_eval + "
          "interp7 PS on Graphics Mesh & Adaptive Compute Memexport)",
          "[gpu][metal4][mesh][tess][sprint11][live]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("No Metal device available in sandbox; live Metal 4.1 guest tessellation test skipped.");
  }

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;
  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_mmio_hooks = false;
  cfg.enable_mesh_pipelines = true;
  cfg.enable_readback_capture = true;
  cfg.edram_rov_config.enable_cpu_readback = true;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&mem));

  RegisterFile& regs = gpu.command_processor()->register_file();

  // Configure 64x64 viewport and color target 0 (RGBA8).
  regs.Write(Register::kPaClVportXScale, std::bit_cast<std::uint32_t>(32.0F));
  regs.Write(Register::kPaClVportXOffset, std::bit_cast<std::uint32_t>(32.0F));
  regs.Write(Register::kPaClVportYScale, std::bit_cast<std::uint32_t>(-32.0F));
  regs.Write(Register::kPaClVportYOffset, std::bit_cast<std::uint32_t>(32.0F));
  regs.Write(Register::kPaClVportZScale, std::bit_cast<std::uint32_t>(1.0F));
  regs.Write(Register::kPaClVportZOffset, std::bit_cast<std::uint32_t>(0.0F));
  regs.Write(Register::kPaClVteCntl, 0x0000043FU);
  regs.Write(Register::kPaScScreenScissorTl, 0U);
  regs.Write(Register::kPaScScreenScissorBr, (k_h << 16U) | k_w);
  regs.Write(Register::kPaScWindowScissorTl, 0U);
  regs.Write(Register::kPaScWindowScissorBr, (k_h << 16U) | k_w);
  regs.Write(Register::kRbColorMask, 0xFU);
  RbSurfaceInfo si{};
  si.set_surface_pitch(80U);
  si.set_msaa_samples(MsaaSamples::k1X);
  regs.Write(Register::kRbSurfaceInfo, si.raw);
  RbColorInfo ci{};
  ci.set_color_base(0U);
  ci.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  regs.Write(Register::kRbColorInfo, ci.raw);
  RbModeControl mc{};
  mc.set_edram_mode(EdramMode::kColorDepth);
  regs.Write(Register::kRbModeControl, mc.raw);

  // 1. Graphics Mesh Tessellation: 48-byte stride guest domain VS + bool const + float const +
  //    guest PS reading interp7 (> interp3!).
  constexpr std::uint32_t k_patch_vb = 0x00200000U;
  constexpr std::uint32_t k_adap_buf = 0x00204000U;
  // Patch 0 (48 bytes): origin=(-1,-1,0.5,1), extent=(2,2,0,0), base_color=(0.8, 1.0, 0.4, 1.0).
  WriteGuestFloat4(mem, k_patch_vb + 0U, Float4{-1.0F, -1.0F, 0.5F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_patch_vb + 16U, Float4{2.0F, 2.0F, 0.0F, 0.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_patch_vb + 32U, Float4{0.8F, 1.0F, 0.4F, 1.0F}, Endian::k8in32);
  ConfigureTessVfc0(regs, k_patch_vb, 12U, Endian::k8in32);

  WriteVsFloat4Const(regs, 0U, {0.0F, 0.0F, 0.0F, 0.0F});
  // b[0] = true multiplies base_color by c[1] = (0.5, 0.5, 1.0, 1.0) -> (0.4, 0.5, 0.4, 1.0)!
  WriteVsFloat4Const(regs, 1U, {0.5F, 0.5F, 1.0F, 1.0F});
  WriteVsFloat4Const(regs, 2U, {0.0F, 1.0F, 2.0F, 3.0F});
  regs.Write(bool_const_base + 0U, 0x1U);

  gpu.OnShaderLoad(ShaderType::kVertex, 0x00100000U, BuildGuestDomain48BInterp7VsUcode());
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00101000U, BuildReadInterp7PsUcode());

  // 1A. Adaptive Quad Patch with mismatched guest RAM edge factors (2, 4, 6, 8) via DMA!
  WriteGuestFloat4(mem, k_adap_buf, Float4{2.0F, 4.0F, 6.0F, 8.0F}, Endian::k8in32);
  regs.Write(Register::kVgtHosCntl, 2U);  // TessellationMode::kAdaptive
  regs.Write(Register::kVgtHosMinTessLevel, std::bit_cast<std::uint32_t>(1.0F));
  regs.Write(Register::kVgtHosMaxTessLevel, std::bit_cast<std::uint32_t>(8.0F));

  DrawCallInfo quad_draw{};
  quad_draw.primitive_type = PrimitiveType::kQuadPatch;
  quad_draw.major_mode = MajorMode::kImplicit;
  quad_draw.index_source = IndexSource::kDma;
  quad_draw.index_format = IndexFormat::kInt32;
  quad_draw.index_endian = Endian::k8in32;
  quad_draw.index_buffer_phys_addr = k_adap_buf;
  quad_draw.index_count = 4U;
  gpu.OnDraw(quad_draw);

  // Swap triggers readback of the rendered 64x64 RGBA8 framebuffer.
  gpu.OnSwap(0U, k_w, k_h);
  std::vector<std::uint8_t> fb;
  std::uint32_t fb_w = 0U;
  std::uint32_t fb_h = 0U;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&fb, &fb_w, &fb_h));
  REQUIRE(fb_w == k_w);
  REQUIRE(fb_h == k_h);

  // Every pixel must be 100% watertightly covered with exact b[0]-modulated interp7 color
  // (0.4, 0.5, 0.4, 1.0) -> ~(102, 128, 102, 255)!
  std::uint32_t bad_px = 0U;
  for (std::uint32_t y = 0U; y < k_h; ++y) {
    for (std::uint32_t x = 0U; x < k_w; ++x) {
      const auto px = SampleRgba8(fb, k_w, x, y);
      if (std::abs(static_cast<int>(px[0]) - 102) > 2 ||
          std::abs(static_cast<int>(px[1]) - 128) > 2 ||
          std::abs(static_cast<int>(px[2]) - 102) > 2 || px[3] != 255U) {
        ++bad_px;
      }
    }
  }
  CHECK(bad_px == 0U);
  CHECK(gpu.Stats().pipelines.compiled_guest_tess_psos >= 1U);

  // 1B. Line Patch (Continuous T = 5.5) compiles & executes xenos_tess_line_mesh_main cleanly!
  regs.Write(Register::kVgtHosCntl, 1U);  // Continuous
  regs.Write(Register::kVgtHosMaxTessLevel, std::bit_cast<std::uint32_t>(5.5F));
  DrawCallInfo line_draw{};
  line_draw.primitive_type = PrimitiveType::kLinePatch;
  line_draw.major_mode = MajorMode::kImplicit;
  line_draw.index_source = IndexSource::kAutoIndex;
  line_draw.index_count = 1U;
  gpu.OnDraw(line_draw);
  gpu.OnFlushPendingWork();
  CHECK(gpu.Stats().pipelines.compiled_guest_tess_psos >= 2U);

  // 2. Guest Domain VS on MTL4ComputeCommandEncoder (EdramMode::kNop + eA/eM0 memexport +
  //    TessellationMode::kAdaptive reading per-patch factors from guest RAM!).
  constexpr std::uint32_t k_cs_out_phys = 0x00210000U;
  constexpr std::uint32_t k_cs_adap_phys = 0x00214000U;
  std::memset(mem.TranslatePhysical(k_cs_out_phys), 0, 25U * 16U);
  // Adaptive quad patch with factor 4.0 on all edges -> inside_u = 4, inside_v = 4 -> 5x5 = 25 vtx!
  WriteGuestFloat4(mem, k_cs_adap_phys, Float4{4.0F, 4.0F, 4.0F, 4.0F}, Endian::k8in32);

  gpu.OnShaderLoad(ShaderType::kVertex, 0x00102000U, BuildGuestDomainMemExportVsUcode());
  WriteVsFloat4Const(regs, 0U, {4.0F, 4.0F, 5.0F, 0.0F});
  WriteVsFloat4Const(regs, 1U, {0.0F, 0.0F, 10.0F, 0.5F});
  WriteVsFloat4Const(regs, 2U, {0.0F, 1.0F, 2.0F, 3.0F});
  const ucode::MemExportStreamDesc cs_stream{
      .base_address_bytes = k_cs_out_phys,
      .max_elements = 25U,
      .format = ucode::MemExportFormat::k_32_32_32_32_FLOAT,
      .endian = ucode::Endian::k8in32,
      .element_stride_dwords = 4U,
  };
  WriteVsRaw4Const(regs, 10U, PackXenosGpuMemExportConstant(cs_stream));

  regs.Write(Register::kVgtHosCntl, 2U);  // Adaptive
  regs.Write(Register::kVgtHosMinTessLevel, std::bit_cast<std::uint32_t>(1.0F));
  regs.Write(Register::kVgtHosMaxTessLevel, std::bit_cast<std::uint32_t>(8.0F));
  mc.set_edram_mode(EdramMode::kNop);
  regs.Write(Register::kRbModeControl, mc.raw);

  DrawCallInfo cs_tess_draw{};
  cs_tess_draw.primitive_type = PrimitiveType::kQuadPatch;
  cs_tess_draw.major_mode = MajorMode::kImplicit;
  cs_tess_draw.index_source = IndexSource::kDma;
  cs_tess_draw.index_format = IndexFormat::kInt32;
  cs_tess_draw.index_endian = Endian::k8in32;
  cs_tess_draw.index_buffer_phys_addr = k_cs_adap_phys;
  cs_tess_draw.index_count = 4U;
  gpu.OnDraw(cs_tess_draw);
  REQUIRE(gpu.FlushMemExportForCpuRead(/*wait_for_gpu=*/true) > 0U);

  CHECK(gpu.Stats().pipelines.compiled_guest_tess_compute_psos >= 1U);
  for (std::uint32_t iv = 0U; iv <= 4U; ++iv) {
    for (std::uint32_t iu = 0U; iu <= 4U; ++iu) {
      const std::uint32_t slot = iv * 5U + iu;
      const float exp_u = static_cast<float>(iu) * 0.25F;
      const float exp_v = static_cast<float>(iv) * 0.25F;
      const float exp_quad_id = static_cast<float>((exp_v > 0.5F) ? ((exp_u > 0.5F) ? 2U : 3U)
                                                                  : ((exp_u > 0.5F) ? 1U : 0U));
      const Float4 got = ReadGuestFloat4(mem, k_cs_out_phys + slot * 16U, Endian::k8in32);
      CHECK(got.x == Approx(exp_u).margin(1e-5F));
      CHECK(got.y == Approx(exp_v).margin(1e-5F));
      CHECK(got.z == Approx(10.0F + exp_quad_id).margin(1e-5F));
      CHECK(got.w == Approx(0.5F).margin(1e-5F));
    }
  }

  // 3. Tier-B ROV Graphics Tessellation: guest domain VS + guest ROV PS reading interp7!
  {
    struct ScopedModeGuard {
      ScopedModeGuard() {
        (void)xello::base::CVarRegistry::Instance().Set<std::string>(
            "gpu.edram_mode", "tier_b", xello::base::CVarSource::kRuntimeOverride);
      }
      ~ScopedModeGuard() {
        (void)xello::base::CVarRegistry::Instance().Set<std::string>(
            "gpu.edram_mode", "auto", xello::base::CVarSource::kRuntimeOverride);
      }
    } rov_guard;

    gpu.OnShaderLoad(ShaderType::kVertex, 0x00100000U, BuildGuestDomain48BInterp7VsUcode());
    gpu.OnShaderLoad(ShaderType::kPixel, 0x00101000U, BuildReadInterp7PsUcode());
    WriteVsFloat4Const(regs, 0U, {0.0F, 0.0F, 0.0F, 0.0F});
    WriteVsFloat4Const(regs, 1U, {0.5F, 0.5F, 1.0F, 1.0F});
    WriteVsFloat4Const(regs, 2U, {0.0F, 1.0F, 2.0F, 3.0F});
    regs.Write(bool_const_base + 0U, 0x1U);
    ConfigureTessVfc0(regs, k_patch_vb, 12U, Endian::k8in32);
    regs.Write(Register::kVgtHosCntl, 0U);  // Discrete
    regs.Write(Register::kVgtHosMaxTessLevel, std::bit_cast<std::uint32_t>(2.0F));
    mc.set_edram_mode(EdramMode::kColorDepth);
    regs.Write(Register::kRbModeControl, mc.raw);

    DrawCallInfo rov_quad{};
    rov_quad.primitive_type = PrimitiveType::kQuadPatch;
    rov_quad.major_mode = MajorMode::kImplicit;
    rov_quad.index_source = IndexSource::kAutoIndex;
    rov_quad.index_count = 1U;
    gpu.OnDraw(rov_quad);
    gpu.OnFlushPendingWork();

    const std::uint32_t sample_off =
        EdramSampleOffsetBytes(0U, 1U, 32U, 32U, 0U, MsaaSamples::k1X, false, false);
    const std::uint32_t raw_px = gpu.edram_rov_engine()->ReadRawEdramWord(sample_off);
    CHECK(gpu.Stats().tier_b_passes >= 1U);
    CHECK(gpu.Stats().pipelines.compiled_rov_psos >= 1U);
    CHECK(std::abs(static_cast<int>(raw_px & 0xFFU) - 102) <= 2);
    CHECK(std::abs(static_cast<int>((raw_px >> 8U) & 0xFFU) - 128) <= 2);
    CHECK(std::abs(static_cast<int>((raw_px >> 16U) & 0xFFU) - 102) <= 2);
    CHECK(((raw_px >> 24U) & 0xFFU) == 255U);
  }

  gpu.Shutdown();
  mem.Shutdown();
}

TEST_CASE("Sprint 11: Live Metal 4.1 Retail Bink 1.9 PS=40d5408bf2f2a312 BT.709 YCbCr-to-RGB "
          "(1280x720 Y + 640x360 768B-pitch Cb/Cr linear k_8)",
          "[gpu][metal4][bink][sprint11][live]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("No Metal device available in sandbox; live Metal 4.1 Bink BT.709 test skipped.");
  }

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  constexpr std::uint32_t k_w = 1280U;
  constexpr std::uint32_t k_h = 720U;
  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_mmio_hooks = false;
  cfg.enable_mesh_pipelines = true;
  cfg.enable_readback_capture = true;
  cfg.edram_rov_config.enable_cpu_readback = true;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&mem));

  RegisterFile& regs = gpu.command_processor()->register_file();
  regs.Write(Register::kPaClVportXScale, std::bit_cast<std::uint32_t>(640.0F));
  regs.Write(Register::kPaClVportXOffset, std::bit_cast<std::uint32_t>(640.0F));
  regs.Write(Register::kPaClVportYScale, std::bit_cast<std::uint32_t>(-360.0F));
  regs.Write(Register::kPaClVportYOffset, std::bit_cast<std::uint32_t>(360.0F));
  regs.Write(Register::kPaClVportZScale, std::bit_cast<std::uint32_t>(1.0F));
  regs.Write(Register::kPaClVportZOffset, std::bit_cast<std::uint32_t>(0.0F));
  regs.Write(Register::kPaClVteCntl, 0x0000043FU);
  regs.Write(Register::kPaScScreenScissorTl, 0U);
  regs.Write(Register::kPaScScreenScissorBr, (k_h << 16U) | k_w);
  regs.Write(Register::kPaScWindowScissorTl, 0U);
  regs.Write(Register::kPaScWindowScissorBr, (k_h << 16U) | k_w);
  regs.Write(Register::kRbColorMask, 0xFU);
  RbSurfaceInfo si{};
  si.set_surface_pitch(1280U);
  si.set_msaa_samples(MsaaSamples::k1X);
  regs.Write(Register::kRbSurfaceInfo, si.raw);
  RbColorInfo ci{};
  ci.set_color_base(0U);
  ci.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  regs.Write(Register::kRbColorInfo, ci.raw);
  RbModeControl mc{};
  mc.set_edram_mode(EdramMode::kColorDepth);
  regs.Write(Register::kRbModeControl, mc.raw);

  // Allocate linear k_8 Y (1280x720, pitch=1280 B = 40 tiles) and Cb/Cr (640x360, pitch=768 B =
  // 24 tiles — exact Viva Pinata Bink 1.9 256-byte-aligned linear pitch!).
  constexpr std::uint32_t k_y_phys = 0x00300000U;
  constexpr std::uint32_t k_cb_phys = 0x00400000U;
  constexpr std::uint32_t k_cr_phys = 0x00480000U;
  constexpr std::uint32_t k_vb_phys = 0x00500000U;

  auto* y_plane = mem.TranslatePhysical(k_y_phys);
  auto* cb_plane = mem.TranslatePhysical(k_cb_phys);
  auto* cr_plane = mem.TranslatePhysical(k_cr_phys);
  std::memset(y_plane, 16, 1280U * 720U);
  std::memset(cb_plane, 128, 768U * 360U);
  std::memset(cr_plane, 128, 768U * 360U);

  // Fill 4 horizontal quadrant test bands (testing highlights, saturated colors, shadows & 768 B
  // row-pitch stride on lower rows y >= 360!).
  struct TestPatch {
    std::uint32_t x0, y0, x1, y1;
    std::uint8_t yv, cbv, crv;
  };
  const std::array<TestPatch, 4U> patches = {{
      {0U, 0U, 640U, 360U, 235U, 128U, 128U},    // Peak broadcast white (no highlight flecks!)
      {640U, 0U, 1280U, 360U, 180U, 90U, 210U},  // Warm bright highlight (orange-red)
      {0U, 360U, 640U, 720U, 140U, 200U, 80U},  // Cool cyan-blue in bottom-left (tests 768 B pitch)
      {640U, 360U, 1280U, 720U, 60U, 110U, 150U},  // Dark shadow in bottom-right
  }};
  for (const auto& p : patches) {
    for (std::uint32_t y = p.y0; y < p.y1; ++y) {
      std::memset(y_plane + y * 1280U + p.x0, p.yv, p.x1 - p.x0);
    }
    for (std::uint32_t cy = p.y0 / 2U; cy < p.y1 / 2U; ++cy) {
      std::memset(cb_plane + cy * 768U + (p.x0 / 2U), p.cbv, (p.x1 - p.x0) / 2U);
      std::memset(cr_plane + cy * 768U + (p.x0 / 2U), p.crv, (p.x1 - p.x0) / 2U);
    }
  }

  // Exact Viva Pinata retail SQ_TEX words (only base_address updated to test buffers):
  //   Y : pitch=40 tiles (1280 B), 1280x720, k_8 linear, swiz=0xA00 (RRR1), clamp=(2,2)
  //   Cb: pitch=24 tiles (768 B),   640x360, k_8 linear, swiz=0xA00 (RRR1), clamp=(2,2)
  //   Cr: pitch=24 tiles (768 B),   640x360, k_8 linear, swiz=0xA00 (RRR1), clamp=(2,2)
  const auto write_tfc = [&](std::uint32_t slot, std::uint32_t phys, std::uint32_t w0_pitch_flags,
                             std::uint32_t w2_size) {
    const std::uint32_t base = fetch_const_base + (slot * 6U);
    regs.Write(base + 0U, w0_pitch_flags);
    regs.Write(base + 1U, (phys & 0xFFFFF000U) | 0x00000002U);  // format = k_8 (0x02)
    regs.Write(base + 2U, w2_size);
    regs.Write(base + 3U, 0x01281400U);  // swiz=0xA00 (RRR1), linear min/mag, mip=point
    regs.Write(base + 4U, 0x00000003U);
    regs.Write(base + 5U, 0x00000200U);  // 2D dimension
  };
  write_tfc(0U, k_y_phys, 0x0A004802U, 0x0059E4FFU);   // 40 tiles, 1280x720
  write_tfc(1U, k_cb_phys, 0x06004802U, 0x002CE27FU);  // 24 tiles (768 B), 640x360
  write_tfc(2U, k_cr_phys, 0x06004802U, 0x002CE27FU);  // 24 tiles (768 B), 640x360

  // Exact 30-dword Viva Pinata Bink 1.9 PS (0x40d5408bf2f2a312) + BT.709 constants c[254]/c[255].
  constexpr std::array<std::uint32_t, 30U> k_viva_bink_ps = {
      0x00000000U, 0x6002C400U, 0x12000095U, 0x00001008U, 0x00002200U, 0x00000000U,
      0x10081001U, 0x1F1FFFF8U, 0x00004000U, 0x10281001U, 0x1F1FFFC7U, 0x00004000U,
      0x10181001U, 0x1F1FFE3FU, 0x00004000U, 0xC8070001U, 0x00C01A00U, 0xA001FE00U,
      0xC8050000U, 0x00C4B000U, 0xA101FE00U, 0x00200000U, 0x00000066U, 0xE2000000U,
      0xC88FC000U, 0x00C1C060U, 0xAB01FF00U, 0x00000000U, 0x00000000U, 0x00000000U,
  };
  WritePsFloat4Const(regs, 254U, {1.164383F, -0.213238F, -0.062500F, -0.500000F});
  WritePsFloat4Const(regs, 255U, {1.792652F, -0.533004F, 2.112418F, 0.000000F});

  // Fullscreen kRectangleList (3 vertices: TL, TR, BL).
  WriteGuestFloat4(mem, k_vb_phys + 0U, Float4{-1.0F, 1.0F, 0.5F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_vb_phys + 16U, Float4{0.0F, 0.0F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_vb_phys + 32U, Float4{1.0F, 1.0F, 0.5F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_vb_phys + 48U, Float4{1.0F, 0.0F, 0.0F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_vb_phys + 64U, Float4{-1.0F, -1.0F, 0.5F, 1.0F}, Endian::k8in32);
  WriteGuestFloat4(mem, k_vb_phys + 80U, Float4{0.0F, 1.0F, 0.0F, 1.0F}, Endian::k8in32);
  ConfigureTessVfc(regs, 60U, k_vb_phys, 24U, Endian::k8in32);

  gpu.OnShaderLoad(ShaderType::kVertex, 0x00108000U, BuildFullscreenUvVsUcode());
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00109000U, k_viva_bink_ps);

  DrawCallInfo rect_draw{};
  rect_draw.primitive_type = PrimitiveType::kRectangleList;
  rect_draw.index_source = IndexSource::kAutoIndex;
  rect_draw.index_count = 3U;
  gpu.OnDraw(rect_draw);
  gpu.OnSwap(0U, k_w, k_h);

  std::vector<std::uint8_t> fb;
  std::uint32_t fb_w = 0U;
  std::uint32_t fb_h = 0U;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&fb, &fb_w, &fb_h));
  REQUIRE(fb_w == k_w);
  REQUIRE(fb_h == k_h);

  for (const auto& p : patches) {
    const float y_f = static_cast<float>(p.yv) / 255.0F - 0.0625F;
    const float cb_f = static_cast<float>(p.cbv) / 255.0F - 0.5F;
    const float cr_f = static_cast<float>(p.crv) / 255.0F - 0.5F;
    const auto to_u8 = [](float v) -> int {
      return static_cast<int>(std::lround(std::clamp(v, 0.0F, 1.0F) * 255.0F));
    };
    const int exp_r = to_u8(1.164383F * y_f + 1.792652F * cr_f);
    const int exp_g = to_u8(1.164383F * y_f - 0.213238F * cb_f - 0.533004F * cr_f);
    const int exp_b = to_u8(1.164383F * y_f + 2.112418F * cb_f);

    // Sample interior of every quadrant (avoiding 2px bilinear seam between quadrants).
    const std::uint32_t sx = (p.x0 + p.x1) / 2U;
    const std::uint32_t sy = (p.y0 + p.y1) / 2U;
    const auto px = SampleRgba8(fb, k_w, sx, sy);
    CHECK(std::abs(static_cast<int>(px[0]) - exp_r) <= 2);
    CHECK(std::abs(static_cast<int>(px[1]) - exp_g) <= 2);
    CHECK(std::abs(static_cast<int>(px[2]) - exp_b) <= 2);
    CHECK(px[3] == 255U);
  }

  gpu.Shutdown();
  mem.Shutdown();
}

}  // namespace xello::gpu::metal4
