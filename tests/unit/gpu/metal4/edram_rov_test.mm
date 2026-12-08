// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/metal4/edram_rov.h"
#include "xello/base/cvar.h"
#include "xello/gpu/common/edram_math.h"
#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/texture_tiling.h"
#include "xello/gpu/common/xenos.h"
#include "xello/gpu/metal4/edram_manager.h"
#include "xello/gpu/metal4/metal4_barrier_tracker.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/memory/memory.h"

#include "edram/edram_rov_types.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace xello::gpu::metal4 {
namespace {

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

EdramSurfaceDesc MakeColorSurface(std::uint32_t base, std::uint32_t pitch_px,
                                  std::uint32_t height_px, ColorRenderTargetFormat fmt,
                                  MsaaSamples msaa = MsaaSamples::k1X,
                                  bool cleared = false) noexcept {
  return EdramSurfaceDesc{
      .active = true,
      .is_depth = false,
      .cleared_before_load = cleared,
      .edram_base = base,
      .pitch_pixels = pitch_px,
      .height_pixels = height_px,
      .msaa_samples = msaa,
      .color_format = fmt,
  };
}

EdramSurfaceDesc MakeDepthSurface(std::uint32_t base, std::uint32_t pitch_px,
                                  std::uint32_t height_px, DepthRenderTargetFormat fmt,
                                  MsaaSamples msaa = MsaaSamples::k1X,
                                  bool cleared = false) noexcept {
  return EdramSurfaceDesc{
      .active = true,
      .is_depth = true,
      .cleared_before_load = cleared,
      .edram_base = base,
      .pitch_pixels = pitch_px,
      .height_pixels = height_px,
      .msaa_samples = msaa,
      .depth_format = fmt,
  };
}

std::array<EdramRovVertexInput, 3U> MakeFullscreenVertex(
    float z, std::array<float, 4U> c0, std::array<float, 4U> c1 = {0.0F, 0.0F, 0.0F, 1.0F},
    std::array<float, 4U> c2 = {0.0F, 0.0F, 0.0F, 1.0F},
    std::array<float, 4U> c3 = {0.0F, 0.0F, 0.0F, 1.0F}) noexcept {
  EdramRovVertexInput v{};
  v.position = {0.0F, 0.0F, z, 1.0F};
  v.color0 = c0;
  v.color1 = c1;
  v.color2 = c2;
  v.color3 = c3;
  return {v, v, v};
}

// Two CCW triangles covering pixel rect [x0, x1) x [y0, y1) inside [0, w) x [0, h).
std::array<EdramRovVertexInput, 6U> MakePixelRectQuad(
    std::uint32_t x0, std::uint32_t y0, std::uint32_t x1, std::uint32_t y1, std::uint32_t surf_w,
    std::uint32_t surf_h, float z, std::array<float, 4U> c0,
    std::array<float, 4U> c1 = {0.0F, 0.0F, 0.0F, 1.0F},
    std::array<float, 4U> c2 = {0.0F, 0.0F, 0.0F, 1.0F},
    std::array<float, 4U> c3 = {0.0F, 0.0F, 0.0F, 1.0F}, bool clockwise = false) noexcept {
  const float ndc_l = (2.0F * static_cast<float>(x0) / static_cast<float>(surf_w)) - 1.0F;
  const float ndc_r = (2.0F * static_cast<float>(x1) / static_cast<float>(surf_w)) - 1.0F;
  // Metal NDC Y=+1 is top (pixel y=0), Y=-1 is bottom (pixel y=surf_h).
  const float ndc_t = 1.0F - (2.0F * static_cast<float>(y0) / static_cast<float>(surf_h));
  const float ndc_b = 1.0F - (2.0F * static_cast<float>(y1) / static_cast<float>(surf_h));

  const auto mk = [&](float x, float y) noexcept {
    return EdramRovVertexInput{
        .position = {x, y, z, 1.0F},
        .color0 = c0,
        .color1 = c1,
        .color2 = c2,
        .color3 = c3,
    };
  };
  const auto tl = mk(ndc_l, ndc_t);
  const auto tr = mk(ndc_r, ndc_t);
  const auto bl = mk(ndc_l, ndc_b);
  const auto br = mk(ndc_r, ndc_b);
  if (clockwise) {
    return {tl, tr, bl, tr, br, bl};
  }
  return {tl, bl, tr, tr, bl, br};
}

std::uint32_t PackUnorm8Rgba(float r, float g, float b, float a) noexcept {
  const auto p = [](float v) noexcept -> std::uint32_t {
    const float c = std::clamp(v, 0.0F, 1.0F);
    return static_cast<std::uint32_t>(std::llrint(c * 255.0F)) & 0xFFU;
  };
  return p(r) | (p(g) << 8U) | (p(b) << 16U) | (p(a) << 24U);
}

std::uint32_t PackPwlGammaRgba(float r, float g, float b, float a) noexcept {
  return PackUnorm8Rgba(LinearToPwlGamma(r), LinearToPwlGamma(g), LinearToPwlGamma(b), a);
}

std::uint64_t PackExpand16Rgba(float r, float g, float b, float a) noexcept {
  const auto r16 = static_cast<std::uint16_t>(FloatToExpand16(r));
  const auto g16 = static_cast<std::uint16_t>(FloatToExpand16(g));
  const auto b16 = static_cast<std::uint16_t>(FloatToExpand16(b));
  const auto a16 = static_cast<std::uint16_t>(FloatToExpand16(a));
  const std::uint32_t lo =
      static_cast<std::uint32_t>(r16) | (static_cast<std::uint32_t>(g16) << 16U);
  const std::uint32_t hi =
      static_cast<std::uint32_t>(b16) | (static_cast<std::uint32_t>(a16) << 16U);
  return static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(hi) << 32U);
}

}  // namespace

// =============================================================================
// 1. Pure C++23 Exact 80x16 Sample Addressing & Depth Column Swap (Always Runs)
// =============================================================================

TEST_CASE("EdramSampleOffsetBytes matches 80x16 MSAA, 32/64bpp & depth column swap bit-for-bit",
          "[gpu][metal4][rov][edram]") {
  // Verify exact bijectivity over one full 5,120-byte tile across all 6 (MSAA x BPP) modes.
  for (const MsaaSamples msaa : {MsaaSamples::k1X, MsaaSamples::k2X, MsaaSamples::k4X}) {
    const std::uint32_t sc = MsaaSampleCount(msaa);
    for (const bool is_64bpp : {false, true}) {
      const EdramTileSize tile = EdramTileDimensions(msaa, is_64bpp);
      std::set<std::uint32_t> color_offsets;
      for (std::uint32_t py = 0U; py < tile.height_px; ++py) {
        for (std::uint32_t px = 0U; px < tile.width_px; ++px) {
          for (std::uint32_t s = 0U; s < sc; ++s) {
            const std::uint32_t off =
                EdramSampleOffsetBytes(0U, 1U, px, py, s, msaa, is_64bpp, false);
            REQUIRE(off < edram_tile_bytes);
            REQUIRE((off % (is_64bpp ? 8U : 4U)) == 0U);
            color_offsets.insert(off);
          }
        }
      }
      const std::size_t expected_samples = is_64bpp ? 640U : 1280U;
      CHECK(color_offsets.size() == expected_samples);
    }
  }

  // Exact depth column swap (0..39 <-> 40..79) across 1x, 2x, and 4x MSAA.
  for (std::uint32_t y = 0U; y < 16U; ++y) {
    for (std::uint32_t x = 0U; x < 80U; ++x) {
      const std::uint32_t d_off = EdramSampleOffsetBytes(0U, 1U, x, y, 0U, MsaaSamples::k1X, false,
                                                         /*is_depth=*/true);
      const std::uint32_t peer_x = (x < 40U) ? (x + 40U) : (x - 40U);
      const std::uint32_t c_off = EdramSampleOffsetBytes(0U, 1U, peer_x, y, 0U, MsaaSamples::k1X,
                                                         false, /*is_depth=*/false);
      REQUIRE(d_off == c_off);
      REQUIRE(d_off == EdramDepthTileOffset(x, y));
    }
  }

  // 4x MSAA depth pixel (5, 3) sample s swaps columns by +40 samples -> 4x color pixel (25, 3)!
  for (std::uint32_t s = 0U; s < 4U; ++s) {
    const std::uint32_t d_4x =
        EdramSampleOffsetBytes(10U, 4U, 5U, 3U, s, MsaaSamples::k4X, false, true);
    const std::uint32_t c_4x =
        EdramSampleOffsetBytes(10U, 4U, 25U, 3U, s, MsaaSamples::k4X, false, false);
    CHECK(d_4x == c_4x);
  }

  // 2,048-tile ring wrap-around stays strictly within 10 MiB.
  const std::uint32_t wrapped =
      EdramSampleOffsetBytes(2040U, 16U, 800U, 0U, 0U, MsaaSamples::k1X, false, false);
  CHECK(wrapped == 2U * edram_tile_bytes);
  CHECK(wrapped < EdramRovEngine::k_raw_edram_size_bytes);
}

// =============================================================================
// 2. Pure C++23 Tier-A <-> Tier-B Escalation Policy, CVar & Barriers (Always Runs)
// =============================================================================

TEST_CASE("EdramTierPolicy automatic Tier-A <-> Tier-B escalation, de-escalation & gpu.edram_mode",
          "[gpu][metal4][rov][edram]") {
  // Verify MSL 4.1 source accessor exposes the ROV shader with raster_order_group(0),
  // function-constant specialized Imageblock entry points, 1x tile shaders, and zero unused
  // `kClearFlagRawDepthWord` constant.
  const std::string_view msl = EdramRovMslSource();
  REQUIRE(!msl.empty());
  CHECK(msl.find("raster_order_group(0)") != std::string_view::npos);
  CHECK(msl.find("edram_rov_om_fragment") != std::string_view::npos);
  CHECK(msl.find("edram_rov_tile_load_1x") != std::string_view::npos);
  CHECK(msl.find("edram_rov_tile_load") != std::string_view::npos);
  CHECK(msl.find("edram_rov_tile_store_1x") != std::string_view::npos);
  CHECK(msl.find("edram_rov_tile_store") != std::string_view::npos);
  CHECK(msl.find("edram_rov_om_imageblock_1x_spec_fragment") != std::string_view::npos);
  CHECK(msl.find("edram_rov_om_imageblock_msaa_spec_fragment") != std::string_view::npos);
  CHECK(msl.find("function_constant(0)") != std::string_view::npos);
  CHECK(msl.find("kClearFlagRawDepthWord") == std::string_view::npos);

  // Register & verify `gpu.edram_mode` CVar defaults and parsing.
  RegisterEdramModeCVar();
  CHECK(ParseEdramModeOverride("auto") == EdramModeOverride::kAuto);
  CHECK(ParseEdramModeOverride("tier_a") == EdramModeOverride::kTierA);
  CHECK(ParseEdramModeOverride("TIER_B") == EdramModeOverride::kTierB);
  CHECK(ParseEdramModeOverride("rov") == EdramModeOverride::kTierB);
  CHECK(ParseEdramModeOverride("tbdr") == EdramModeOverride::kTierA);
  CHECK(ParseEdramModeOverride("unknown_val") == EdramModeOverride::kAuto);
  CHECK(EdramModeOverrideName(EdramModeOverride::kAuto) == "auto");
  CHECK(EdramModeOverrideName(EdramModeOverride::kTierA) == "tier_a");
  CHECK(EdramModeOverrideName(EdramModeOverride::kTierB) == "tier_b");

  auto& cvars = xello::base::CVarRegistry::Instance();
  REQUIRE(
      cvars.Set<std::string>("gpu.edram_mode", "auto", xello::base::CVarSource::kRuntimeOverride));
  CHECK(GetConfiguredEdramModeOverride() == EdramModeOverride::kAuto);

  EdramTierPolicy policy;

  // Pass 1: Clean 1280x720 RT0 [0..719] + Depth [720..1439] -> Tier-A Native TBDR.
  EdramPassDesc pass1{};
  pass1.color_targets[0] = MakeColorSurface(0U, 1280U, 720U, ColorRenderTargetFormat::k_8_8_8_8,
                                            MsaaSamples::k1X, /*cleared=*/true);
  pass1.depth_target = MakeDepthSurface(720U, 1280U, 720U, DepthRenderTargetFormat::kD24FS8,
                                        MsaaSamples::k1X, /*cleared=*/true);
  const EdramTierDecision d1 = policy.BeginRenderPass(pass1);
  CHECK(d1.selected_tier == EdramTier::kTierA_NativeTBDR);
  CHECK(d1.natural_tier == EdramTier::kTierA_NativeTBDR);
  CHECK(d1.escalation_reason == EdramEscalationReason::kNone);
  CHECK(d1.transition == EdramTierTransition::kNone);
  CHECK(!d1.has_intrapass_aliasing);

  // Pass 2: Color reinterprets live depth tiles [720..1439] without clear -> Tier-B ROV +
  // MaterializeTierAToTierB transition across all 720 tiles!
  EdramPassDesc pass2{};
  pass2.color_targets[0] = MakeColorSurface(720U, 1280U, 720U, ColorRenderTargetFormat::k_8_8_8_8,
                                            MsaaSamples::k1X, /*cleared=*/false);
  const EdramTierDecision d2 = policy.BeginRenderPass(pass2);
  CHECK(d2.selected_tier == EdramTier::kTierB_BitExactROV);
  CHECK(HasEscalationReason(d2.escalation_reason, EdramEscalationReason::kColorDepthTileOverlap));
  CHECK(HasEscalationReason(d2.escalation_reason, EdramEscalationReason::kDepthColumnSwapAlias));
  CHECK(d2.transition == EdramTierTransition::kMaterializeTierAToTierB);
  CHECK(d2.sync_tile_count == 720U);
  CHECK(d2.sync_tile_begin == 720U);
  CHECK(d2.sync_tile_end == 1440U);

  // Resolve-clear resets aliased tiles [720..1439] -> subsequent clean pass de-escalates cleanly
  // back to Tier-A Native TBDR!
  policy.NotifyResolveClear(pass2.color_targets[0]);
  const EdramTierDecision d3 = policy.BeginRenderPass(pass1);
  CHECK(d3.selected_tier == EdramTier::kTierA_NativeTBDR);
  CHECK(d3.transition == EdramTierTransition::kNone);
  CHECK(policy.Stats().escalations_to_tier_b == 1U);
  CHECK(policy.Stats().deescalations_to_tier_a == 1U);
  CHECK(policy.Stats().clear_deescalation_events == 1U);

  // Verify remaining escalation triggers: overlapping MRT, format/BPP/MSAA reinterpretation,
  // exact 20e4 equality, and cross-strip predicated partial clear.
  {
    EdramPassDesc mrt_overlap{};
    mrt_overlap.color_targets[0] = MakeColorSurface(
        0U, 640U, 360U, ColorRenderTargetFormat::k_8_8_8_8, MsaaSamples::k1X, true);
    mrt_overlap.color_targets[1] = MakeColorSurface(
        4U, 640U, 360U, ColorRenderTargetFormat::k_8_8_8_8, MsaaSamples::k1X, true);
    const EdramTierDecision dm = policy.EvaluateRenderPass(mrt_overlap);
    CHECK(dm.selected_tier == EdramTier::kTierB_BitExactROV);
    CHECK(HasEscalationReason(dm.escalation_reason, EdramEscalationReason::kOverlappingMrtTiles));
    CHECK(dm.has_intrapass_aliasing);
  }
  {
    EdramPassDesc reint{};
    reint.color_targets[0] = MakeColorSurface(
        0U, 1280U, 720U, ColorRenderTargetFormat::k_2_10_10_10_FLOAT, MsaaSamples::k1X, false);
    const EdramTierDecision dr = policy.EvaluateRenderPass(reint);
    CHECK(dr.selected_tier == EdramTier::kTierB_BitExactROV);
    CHECK(
        HasEscalationReason(dr.escalation_reason, EdramEscalationReason::kFormatReinterpretation));
  }
  {
    EdramPassDesc exact20e4 = pass1;
    exact20e4.requires_exact_20e4_equality = true;
    const EdramTierDecision dz = policy.EvaluateRenderPass(exact20e4);
    CHECK(dz.selected_tier == EdramTier::kTierB_BitExactROV);
    CHECK(HasEscalationReason(dz.escalation_reason, EdramEscalationReason::kExact20e4Equality));
  }
  {
    EdramPassDesc strip_clear = pass1;
    strip_clear.has_predicated_cross_strip_partial_clear = true;
    const EdramTierDecision ds = policy.EvaluateRenderPass(strip_clear);
    CHECK(ds.selected_tier == EdramTier::kTierB_BitExactROV);
    CHECK(
        HasEscalationReason(ds.escalation_reason, EdramEscalationReason::kCrossStripPartialClear));
  }

  // Test `gpu.edram_mode = "tier_b"` forces Tier-B on clean pass, and `"tier_a"` forces Tier-A on
  // aliased pass while preserving natural escalation reason diagnostics.
  REQUIRE(cvars.Set<std::string>("gpu.edram_mode", "tier_b",
                                 xello::base::CVarSource::kRuntimeOverride));
  const EdramTierDecision dfb = policy.BeginRenderPass(pass1);
  CHECK(dfb.selected_tier == EdramTier::kTierB_BitExactROV);
  CHECK(HasEscalationReason(dfb.escalation_reason, EdramEscalationReason::kForcedByProfile));
  CHECK(policy.Stats().tier_b_forced_by_cvar_passes == 1U);

  REQUIRE(cvars.Set<std::string>("gpu.edram_mode", "tier_a",
                                 xello::base::CVarSource::kRuntimeOverride));
  const EdramTierDecision dfa = policy.BeginRenderPass(pass2);
  CHECK(dfa.selected_tier == EdramTier::kTierA_NativeTBDR);
  CHECK(dfa.natural_tier == EdramTier::kTierB_BitExactROV);
  CHECK(HasEscalationReason(dfa.escalation_reason, EdramEscalationReason::kDepthColumnSwapAlias));
  CHECK(dfa.transition == EdramTierTransition::kUnpackTierBToTierA);
  CHECK(policy.Stats().tier_a_forced_by_cvar_passes == 1U);

  // Restore CVar to default "auto".
  REQUIRE(
      cvars.Set<std::string>("gpu.edram_mode", "auto", xello::base::CVarSource::kRuntimeOverride));

  // Verify CanUseImageblockCache legality rules.
  EdramRovDrawRequest clean_req{};
  clean_req.surface_width = 160U;
  clean_req.surface_height = 32U;
  clean_req.rt[0].active = true;
  clean_req.rt[0].edram_base = 0U;
  clean_req.rt[0].color_format = ColorRenderTargetFormat::k_16_16_16_16;  // 64bpp RT0 allowed!
  clean_req.depth.active = true;
  clean_req.depth.edram_base = 64U;
  CHECK(EdramRovEngine::CanUseImageblockCache(clean_req));

  EdramRovDrawRequest aliased_req = clean_req;
  aliased_req.depth.edram_base = 0U;  // Overlaps RT0!
  CHECK(!EdramRovEngine::CanUseImageblockCache(aliased_req));

  EdramRovDrawRequest mrt3_req = clean_req;
  mrt3_req.rt[2].active = true;
  mrt3_req.rt[2].edram_base = 128U;
  CHECK(!EdramRovEngine::CanUseImageblockCache(mrt3_req));

  // Verify RecordTierTransitionBarrier plans explicit Device | ResourceAlias visibility.
  EdramRovEngine uninit_rov;
  const BarrierRecord tr_bar = uninit_rov.RecordTierTransitionBarrier(
      EdramTier::kTierA_NativeTBDR, EdramTier::kTierB_BitExactROV,
      GpuStage::kFragment | GpuStage::kTile, GpuStage::kFragment | GpuStage::kDispatch);
  CHECK(!tr_bar.IsNoOp());
  CHECK(tr_bar.visibility == BarrierVisibility::kDeviceAndAlias);
}

TEST_CASE("BuildImageblockSpecKey packs function constants and canonicalizes inactive state",
          "[gpu][metal4][rov][edram]") {
  // 1. Default empty draw request -> all attachments inactive, zero feature flags.
  EdramRovDrawRequest empty_req{};
  const EdramRovImageblockSpecKey empty_key = BuildImageblockSpecKey(empty_req);
  CHECK(empty_key.sample_count == 1U);
  const auto empty_fc = empty_key.FunctionConstantValues();
  CHECK(empty_fc[shaders::k_edram_rov_fc_rt0_format] ==
        shaders::k_edram_rov_fc_attachment_inactive);
  CHECK(empty_fc[shaders::k_edram_rov_fc_rt1_format] ==
        shaders::k_edram_rov_fc_attachment_inactive);
  CHECK(empty_fc[shaders::k_edram_rov_fc_rt0_blend_control] == 0U);
  CHECK(empty_fc[shaders::k_edram_rov_fc_rt0_write_mask] == 0U);
  CHECK(empty_fc[shaders::k_edram_rov_fc_depth_format] ==
        shaders::k_edram_rov_fc_attachment_inactive);
  CHECK(empty_fc[shaders::k_edram_rov_fc_depth_control] == 0U);
  CHECK(empty_fc[shaders::k_edram_rov_fc_color_control] == 0U);
  CHECK(empty_fc[shaders::k_edram_rov_fc_feature_flags] == 0U);

  // 2. Canonical 720p 7e3 + SrcAlpha/OneMinusSrcAlpha + D24FS8(kAlways) benchmark draw.
  EdramRovDrawRequest bench{};
  bench.rt[0].active = true;
  bench.rt[0].color_format = ColorRenderTargetFormat::k_2_10_10_10_FLOAT;
  bench.rt[0].write_mask = 0xFU;
  bench.rt[0].blend_enabled = true;
  bench.rt[0].src_rgb = RovBlendFactor::kSrcAlpha;
  bench.rt[0].dst_rgb = RovBlendFactor::kOneMinusSrcAlpha;
  bench.rt[0].rgb_op = BlendOp::kAdd;
  bench.rt[0].src_alpha = RovBlendFactor::kZero;
  bench.rt[0].dst_alpha = RovBlendFactor::kZero;
  bench.rt[0].alpha_op = BlendOp::kAdd;
  bench.depth.active = true;
  bench.depth.depth_format = DepthRenderTargetFormat::kD24FS8;
  bench.depth.depth_control.set_z_enable(true);
  bench.depth.depth_control.set_z_write_enable(true);
  bench.depth.depth_control.set_z_func(CompareFunction::kAlways);

  const EdramRovImageblockSpecKey bench_key = BuildImageblockSpecKey(bench);
  const auto bench_fc = bench_key.FunctionConstantValues();
  CHECK(bench_key.sample_count == 1U);
  CHECK(bench_fc[shaders::k_edram_rov_fc_rt0_format] == 3U);
  CHECK(bench_fc[shaders::k_edram_rov_fc_rt1_format] == 0xFFU);
  CHECK(bench_fc[shaders::k_edram_rov_fc_rt0_blend_control] == 0x8706U);
  CHECK(bench_fc[shaders::k_edram_rov_fc_rt0_write_mask] == 0xFU);
  CHECK(bench_fc[shaders::k_edram_rov_fc_depth_format] == 1U);
  CHECK(bench_fc[shaders::k_edram_rov_fc_depth_control] == 0x76U);
  CHECK(bench_fc[shaders::k_edram_rov_fc_color_control] == 0U);
  CHECK(bench_fc[shaders::k_edram_rov_fc_feature_flags] == 0U);

  // 3. Stale disabled state canonicalizes to identical PSO keys (prevents PSO cache bloat).
  EdramRovDrawRequest clean_noblend{};
  clean_noblend.rt[0].active = true;
  clean_noblend.rt[0].color_format = ColorRenderTargetFormat::k_8_8_8_8;
  clean_noblend.depth.active = true;
  clean_noblend.depth.depth_format = DepthRenderTargetFormat::kD24FS8;
  clean_noblend.depth.depth_control.set_z_enable(true);
  clean_noblend.depth.depth_control.set_z_func(CompareFunction::kGreater);

  EdramRovDrawRequest stale_noblend = clean_noblend;
  stale_noblend.rt[0].blend_enabled = false;
  stale_noblend.rt[0].src_rgb = RovBlendFactor::kDstColor;
  stale_noblend.depth.depth_control.set_stencil_enable(false);
  stale_noblend.depth.depth_control.set_stencil_func(CompareFunction::kEqual);
  stale_noblend.depth.depth_control.set_stencil_zpass(StencilOp::kReplace);
  stale_noblend.color_control.set_alpha_test_enable(false);
  stale_noblend.color_control.set_alpha_func(CompareFunction::kGreaterEqual);
  stale_noblend.use_dither_a2c = true;
  CHECK(BuildImageblockSpecKey(clean_noblend) == BuildImageblockSpecKey(stale_noblend));

  // 4. All 6 feature flag bits & MSAA 4x sample count propagate cleanly.
  EdramRovDrawRequest full_feat = bench;
  full_feat.msaa_samples = MsaaSamples::k4X;
  full_feat.rt[0].exp_bias = 2;
  full_feat.rt[1].active = true;
  full_feat.rt[1].color_format = ColorRenderTargetFormat::k_8_8_8_8_GAMMA;
  full_feat.depth.depth_bounds_enable = true;
  full_feat.depth.round_20e4_nearest_even = true;
  full_feat.scissor_enable = true;
  full_feat.window_offset_x = 16;
  full_feat.color_control.set_alpha_to_mask_enable(true);
  full_feat.use_dither_a2c = true;
  const EdramRovImageblockSpecKey feat_key = BuildImageblockSpecKey(full_feat);
  CHECK(feat_key.sample_count == 4U);
  CHECK(feat_key.rt1_format ==
        static_cast<std::uint32_t>(ColorRenderTargetFormat::k_8_8_8_8_GAMMA));
  CHECK(feat_key.feature_flags ==
        (shaders::k_edram_rov_spec_feat_depth_bounds |
         shaders::k_edram_rov_spec_feat_round_20e4_ne | shaders::k_edram_rov_spec_feat_scissor |
         shaders::k_edram_rov_spec_feat_window_offset |
         shaders::k_edram_rov_spec_feat_rt0_exp_bias |
         shaders::k_edram_rov_spec_feat_use_dither_a2c));
}

// =============================================================================
// 3. Live Metal 4.1 Bit-Exact ROV Tests: 7e3, PWL Gamma, Expand16 & Depth Swap
// =============================================================================

TEST_CASE(
    "EdramRovEngine achieves 100% bit-exact 7e3, PWL gamma & Expand16 across Direct & Imageblock",
    "[gpu][metal4][rov][phase7]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(&memory));
  Metal4BarrierTracker tracker;

  EdramRovConfig cfg{};
  cfg.enable_cpu_readback = true;
  cfg.prefer_imageblock_cache = true;
  EdramRovEngine rov;
  REQUIRE(rov.Initialize(ctx, tracker, cfg, &memory));
  CHECK(rov.raw_edram_size_bytes() == EdramRovEngine::k_raw_edram_size_bytes);
  CHECK(rov.raw_edram_buffer_gpu_address() != 0U);
  CHECK(rov.raw_edram_cpu_ptr() != nullptr);

  constexpr std::uint32_t k_w = 80U;
  constexpr std::uint32_t k_h = 16U;

  // Test both Direct 10 MiB ROV ([[raster_order_group(0)]]) and Imageblock-Cached ROV.
  for (const EdramRovExecutionMode mode :
       {EdramRovExecutionMode::kDirectRov, EdramRovExecutionMode::kImageblockCached}) {
    REQUIRE(ctx.BeginFrame());
    tracker.BeginCommandBuffer();

    // 1. Bit-exact 7e3 FP10 HDR (k_2_10_10_10_FLOAT) at edram_base = 0.
    const std::array<float, 4U> hdr_col = {31.875F, 12.25F, 0.125F, 2.0F / 3.0F};
    const auto hdr_verts = MakeFullscreenVertex(0.5F, hdr_col);
    EdramRovDrawRequest hdr_req{};
    hdr_req.surface_width = k_w;
    hdr_req.surface_height = k_h;
    hdr_req.execution_mode = mode;
    hdr_req.fullscreen_triangle = true;
    hdr_req.vertices = hdr_verts;
    hdr_req.rt[0].active = true;
    hdr_req.rt[0].edram_base = 0U;
    hdr_req.rt[0].color_format = ColorRenderTargetFormat::k_2_10_10_10_FLOAT;
    REQUIRE(rov.EncodeRovDraw(hdr_req));

    // 2. Bit-exact 4-segment PWL gamma (k_8_8_8_8_GAMMA) at edram_base = 4:
    //    Write base color linear (0.04, 0.10, 0.30, 1.0), then blend +50% additive with
    //    (0.02, 0.05, 0.40, 0.5) in linear space and verify exact PWL gamma stored bits!
    const std::array<float, 4U> pwl_base = {0.04F, 0.10F, 0.30F, 1.0F};
    const auto pwl_verts0 = MakeFullscreenVertex(0.5F, pwl_base);
    EdramRovDrawRequest pwl_req0{};
    pwl_req0.surface_width = k_w;
    pwl_req0.surface_height = k_h;
    pwl_req0.execution_mode = mode;
    pwl_req0.fullscreen_triangle = true;
    pwl_req0.vertices = pwl_verts0;
    pwl_req0.rt[0].active = true;
    pwl_req0.rt[0].edram_base = 4U;
    pwl_req0.rt[0].color_format = ColorRenderTargetFormat::k_8_8_8_8_GAMMA;
    REQUIRE(rov.EncodeRovDraw(pwl_req0));

    // 3. Bit-exact Signed 16-bit EXPAND ([-32, 32], 64bpp k_16_16_16_16) at edram_base = 8.
    const std::array<float, 4U> exp_col = {-32.0F, -11.5F, 19.25F, 32.0F};
    const auto exp_verts = MakeFullscreenVertex(0.5F, exp_col);
    EdramRovDrawRequest exp_req{};
    exp_req.surface_width = k_w;
    exp_req.surface_height = k_h;
    exp_req.execution_mode = mode;
    exp_req.fullscreen_triangle = true;
    exp_req.vertices = exp_verts;
    exp_req.rt[0].active = true;
    exp_req.rt[0].edram_base = 8U;
    exp_req.rt[0].color_format = ColorRenderTargetFormat::k_16_16_16_16;
    REQUIRE(rov.EncodeRovDraw(exp_req));

    // Resolve 7e3 surface directly into zero-copy guest RAM too.
    constexpr std::uint32_t k_resolve_phys = 0x00200000U;
    EdramRovColorResolveRequest res_req{};
    res_req.edram_base = 0U;
    res_req.src_rt_format = ColorRenderTargetFormat::k_2_10_10_10_FLOAT;
    res_req.dest_base_bytes = k_resolve_phys;
    res_req.dest_pitch_pixels = k_w;
    res_req.rect_width = k_w;
    res_req.rect_height = k_h;
    res_req.dest_format = ColorFormat::k_2_10_10_10_FLOAT;
    res_req.endian = Endian::kNone;
    res_req.sample_select = CopySampleSelect::kSample0;
    REQUIRE(rov.EncodeRovResolveColorToGuest(res_req));

    const std::uint64_t fence = ctx.EndAndCommitFrame();
    tracker.EndCommandBuffer();
    REQUIRE(ctx.WaitForFence(fence, 5000U));

    // Verify 0 bit diffs across all 1,280 pixels for 7e3, PWL gamma, and 64bpp EXPAND16!
    const std::uint32_t expected_7e3 =
        Pack7e3Rgb10A2(Float4{hdr_col[0], hdr_col[1], hdr_col[2], hdr_col[3]}, true);
    const std::uint32_t expected_pwl =
        PackPwlGammaRgba(pwl_base[0], pwl_base[1], pwl_base[2], pwl_base[3]);
    const std::uint64_t expected_exp =
        PackExpand16Rgba(exp_col[0], exp_col[1], exp_col[2], exp_col[3]);

    const auto* guest_u32 =
        reinterpret_cast<const std::uint32_t*>(memory.TranslatePhysical(k_resolve_phys));
    std::uint32_t diff_7e3 = 0U;
    std::uint32_t diff_7e3_guest = 0U;
    std::uint32_t diff_pwl = 0U;
    std::uint32_t diff_exp = 0U;

    for (std::uint32_t y = 0U; y < k_h; ++y) {
      for (std::uint32_t x = 0U; x < k_w; ++x) {
        const std::uint32_t off_7e3 =
            EdramSampleOffsetBytes(0U, 1U, x, y, 0U, MsaaSamples::k1X, false, false);
        if (rov.ReadRawEdramWord(off_7e3) != expected_7e3) {
          ++diff_7e3;
        }
        if (guest_u32[y * k_w + x] != expected_7e3) {
          ++diff_7e3_guest;
        }

        const std::uint32_t off_pwl =
            EdramSampleOffsetBytes(4U, 1U, x, y, 0U, MsaaSamples::k1X, false, false);
        if (rov.ReadRawEdramWord(off_pwl) != expected_pwl) {
          ++diff_pwl;
        }

        const std::uint32_t off_exp =
            EdramSampleOffsetBytes(8U, 2U, x, y, 0U, MsaaSamples::k1X, true, false);
        const std::uint64_t got_exp =
            static_cast<std::uint64_t>(rov.ReadRawEdramWord(off_exp)) |
            (static_cast<std::uint64_t>(rov.ReadRawEdramWord(off_exp + 4U)) << 32U);
        if (got_exp != expected_exp) {
          ++diff_exp;
        }
      }
    }
    CHECK(diff_7e3 == 0U);
    CHECK(diff_7e3_guest == 0U);
    CHECK(diff_pwl == 0U);
    CHECK(diff_exp == 0U);
  }

  CHECK(rov.Stats().specialized_imageblock_draws >= 3U);
  CHECK(rov.Stats().specialized_imageblock_pso_compilations >= 3U);
  CHECK(rov.Stats().last_imageblock_tile_width == shaders::k_edram_rov_imageblock_tile_dim_1x);
  CHECK(rov.Stats().last_imageblock_tile_height == shaders::k_edram_rov_imageblock_tile_dim_1x);

  rov.Shutdown();
  ctx.Shutdown();
}

TEST_CASE("EdramRovEngine achieves 100% bit-exact depth-as-color column swap (0-39 <-> 40-79)",
          "[gpu][metal4][rov][phase7]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(&memory));
  Metal4BarrierTracker tracker;

  EdramRovConfig cfg{};
  cfg.enable_cpu_readback = true;
  EdramRovEngine rov;
  REQUIRE(rov.Initialize(ctx, tracker, cfg, &memory));

  constexpr std::uint32_t k_w = 80U;
  constexpr std::uint32_t k_h = 16U;
  constexpr std::uint32_t k_depth_src_phys = 0x00300000U;
  constexpr std::uint32_t k_color_dst_phys = 0x00320000U;
  constexpr std::uint32_t k_depth_dst_phys = 0x00340000U;

  // Populate 80x16 distinct D24FS8 (20e4 + stencil) words in guest RAM.
  std::vector<std::uint32_t> expected_depth(k_w * k_h);
  auto* src_u32 = reinterpret_cast<std::uint32_t*>(memory.TranslatePhysical(k_depth_src_phys));
  for (std::uint32_t y = 0U; y < k_h; ++y) {
    for (std::uint32_t x = 0U; x < k_w; ++x) {
      const float z =
          0.0001F + (static_cast<float>(x) * 0.012F) + (static_cast<float>(y) * 0.0007F);
      const auto st = static_cast<std::uint8_t>((x * 3U + y * 17U + 5U) & 0xFFU);
      const std::uint32_t w = PackD24FS8(z, st, false);
      expected_depth[y * k_w + x] = w;
      src_u32[y * k_w + x] = GpuEndianSwap32(w, Endian::k8in32);
    }
  }

  REQUIRE(ctx.BeginFrame());
  tracker.BeginCommandBuffer();

  // 1. Upload D24FS8 depth into tile 0 (writes with Xenos 0-39 <-> 40-79 column swap).
  EdramRovDepthTransferRequest up_req{};
  up_req.edram_base = 0U;
  up_req.edram_pitch_tiles = 1U;
  up_req.depth_format = DepthRenderTargetFormat::kD24FS8;
  up_req.guest_base_bytes = k_depth_src_phys;
  up_req.guest_pitch_pixels = k_w;
  up_req.rect_width = k_w;
  up_req.rect_height = k_h;
  up_req.endian = Endian::k8in32;
  up_req.include_stencil = true;
  REQUIRE(rov.EncodeRovUploadDepthFromGuest(up_req));

  // Record explicit Tier-B aliasing transition barrier.
  const BarrierRecord bar =
      rov.RecordTierTransitionBarrier(EdramTier::kTierB_BitExactROV, EdramTier::kTierB_BitExactROV,
                                      GpuStage::kDispatch, GpuStage::kDispatch);
  CHECK(bar.visibility == BarrierVisibility::kDeviceAndAlias);

  // 2. Reinterpret exact same tile 0 as k_8_8_8_8 color & resolve to guest RAM!
  EdramRovColorResolveRequest col_res{};
  col_res.edram_base = 0U;
  col_res.edram_pitch_tiles = 1U;
  col_res.src_rt_format = ColorRenderTargetFormat::k_8_8_8_8;
  col_res.dest_base_bytes = k_color_dst_phys;
  col_res.dest_pitch_pixels = k_w;
  col_res.rect_width = k_w;
  col_res.rect_height = k_h;
  col_res.dest_format = ColorFormat::k_8_8_8_8;
  col_res.endian = Endian::kNone;
  col_res.sample_select = CopySampleSelect::kSample0;
  REQUIRE(rov.EncodeRovResolveColorToGuest(col_res));

  // 3. Also resolve tile 0 back as depth to confirm exact round-trip!
  EdramRovDepthTransferRequest d_res = up_req;
  d_res.guest_base_bytes = k_depth_dst_phys;
  d_res.endian = Endian::kNone;
  REQUIRE(rov.EncodeRovResolveDepthToGuest(d_res));

  const std::uint64_t fence = ctx.EndAndCommitFrame();
  tracker.EndCommandBuffer();
  REQUIRE(ctx.WaitForFence(fence, 5000U));

  const auto* color_out =
      reinterpret_cast<const std::uint32_t*>(memory.TranslatePhysical(k_color_dst_phys));
  const auto* depth_out =
      reinterpret_cast<const std::uint32_t*>(memory.TranslatePhysical(k_depth_dst_phys));

  std::uint32_t column_swap_diffs = 0U;
  std::uint32_t depth_roundtrip_diffs = 0U;
  for (std::uint32_t y = 0U; y < k_h; ++y) {
    for (std::uint32_t x = 0U; x < k_w; ++x) {
      const std::uint32_t peer_x = (x < 40U) ? (x + 40U) : (x - 40U);
      if (color_out[y * k_w + x] != expected_depth[y * k_w + peer_x]) {
        ++column_swap_diffs;
      }
      if (depth_out[y * k_w + x] != expected_depth[y * k_w + x]) {
        ++depth_roundtrip_diffs;
      }
    }
  }
  CHECK(column_swap_diffs == 0U);
  CHECK(depth_roundtrip_diffs == 0U);

  rov.Shutdown();
  ctx.Shutdown();
}

TEST_CASE(
    "EdramRovEngine bit-exact 20e4 reversed-Z, depth bounds, stencil, MRT, dual-source & MSAA",
    "[gpu][metal4][rov][phase7]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(&memory));
  Metal4BarrierTracker tracker;

  EdramRovConfig cfg{};
  cfg.enable_cpu_readback = true;
  EdramRovEngine rov;
  REQUIRE(rov.Initialize(ctx, tracker, cfg, &memory));

  constexpr std::uint32_t k_w = 80U;
  constexpr std::uint32_t k_h = 16U;

  // --- Subtest A: 20e4 Reversed-Z + Depth Bounds + Front/Back Stencil ---
  {
    REQUIRE(ctx.BeginFrame());
    tracker.BeginCommandBuffer();

    // Clear RT0 (base 0) to black and Depth (base 16) to z=0.5 (20e4), stencil=0x10.
    EdramRovClearRequest clr{};
    clr.rect_width = k_w;
    clr.rect_height = k_h;
    clr.clear_color = true;
    clr.color_edram_base = 0U;
    clr.color_format = ColorRenderTargetFormat::k_8_8_8_8;
    clr.clear_color_value = {0.0F, 0.0F, 0.0F, 1.0F};
    clr.clear_depth = true;
    clr.clear_stencil = true;
    clr.depth_edram_base = 16U;
    clr.depth_format = DepthRenderTargetFormat::kD24FS8;
    clr.clear_depth_value = 0.5F;
    clr.clear_stencil_value = 0x10U;
    REQUIRE(rov.EncodeRovClear(clr));

    // Left half [0..40): draw reversed-Z z = 0.75 (> 0.5 -> PASS) with depth bounds [0.4, 0.6]
    // (stored 0.5 is INSIDE bounds -> PASS!), stencil Replace -> 0x42.
    RbDepthControl dc{};
    dc.set_z_enable(true);
    dc.set_z_write_enable(true);
    dc.set_z_func(CompareFunction::kGreater);
    dc.set_stencil_enable(true);
    dc.set_stencil_func(CompareFunction::kEqual);
    dc.set_stencil_fail(StencilOp::kKeep);
    dc.set_stencil_zfail(StencilOp::kKeep);
    dc.set_stencil_zpass(StencilOp::kReplace);

    RbStencilRefMask srm{};
    srm.set_stencil_ref(0x10U);
    srm.set_stencil_mask(0xFFU);
    srm.set_stencil_write_mask(0xFFU);

    // Use Increment Clamp on pass so stencil becomes 0x11 when ref==0x10 matches stored 0x10!
    dc.set_stencil_zpass(StencilOp::kIncrClamp);

    const auto left_quad =
        MakePixelRectQuad(0U, 0U, 40U, k_h, k_w, k_h, 0.75F, {0.2F, 0.8F, 0.4F, 1.0F});
    EdramRovDrawRequest draw1{};
    draw1.surface_width = k_w;
    draw1.surface_height = k_h;
    draw1.vertices = left_quad;
    draw1.rt[0].active = true;
    draw1.rt[0].edram_base = 0U;
    draw1.depth.active = true;
    draw1.depth.edram_base = 16U;
    draw1.depth.depth_format = DepthRenderTargetFormat::kD24FS8;
    draw1.depth.depth_control = dc;
    draw1.depth.stencil_ref_mask = srm;
    draw1.depth.depth_bounds_enable = true;
    draw1.depth.depth_bounds_min = 0.4F;
    draw1.depth.depth_bounds_max = 0.6F;
    REQUIRE(rov.EncodeRovDraw(draw1));

    // Right half [40..80): same z = 0.75, but depth bounds [0.6, 0.9] -> stored 0.5 is OUTSIDE
    // bounds, so fragment MUST be rejected without altering color, depth, OR stencil!
    const auto right_quad =
        MakePixelRectQuad(40U, 0U, 80U, k_h, k_w, k_h, 0.75F, {1.0F, 0.0F, 0.0F, 1.0F});
    EdramRovDrawRequest draw2 = draw1;
    draw2.vertices = right_quad;
    draw2.depth.depth_bounds_min = 0.6F;
    draw2.depth.depth_bounds_max = 0.9F;
    REQUIRE(rov.EncodeRovDraw(draw2));

    const std::uint64_t fence = ctx.EndAndCommitFrame();
    tracker.EndCommandBuffer();
    REQUIRE(ctx.WaitForFence(fence, 5000U));

    const std::uint32_t expected_left_c = PackUnorm8Rgba(0.2F, 0.8F, 0.4F, 1.0F);
    const std::uint32_t expected_right_c = PackUnorm8Rgba(0.0F, 0.0F, 0.0F, 1.0F);
    const std::uint32_t expected_left_ds = PackD24FS8(0.75F, 0x11U, false);
    const std::uint32_t expected_right_ds = PackD24FS8(0.5F, 0x10U, false);

    CHECK(rov.ReadRawEdramWord(EdramSampleOffsetBytes(0U, 1U, 10U, 8U, 0U, MsaaSamples::k1X, false,
                                                      false)) == expected_left_c);
    CHECK(rov.ReadRawEdramWord(EdramSampleOffsetBytes(16U, 1U, 10U, 8U, 0U, MsaaSamples::k1X, false,
                                                      true)) == expected_left_ds);
    CHECK(rov.ReadRawEdramWord(EdramSampleOffsetBytes(0U, 1U, 60U, 8U, 0U, MsaaSamples::k1X, false,
                                                      false)) == expected_right_c);
    CHECK(rov.ReadRawEdramWord(EdramSampleOffsetBytes(16U, 1U, 60U, 8U, 0U, MsaaSamples::k1X, false,
                                                      true)) == expected_right_ds);
  }

  // --- Subtest B: Per-MRT (RT0-RT3) Write Masks + Dual-Source Blending ---
  {
    REQUIRE(ctx.BeginFrame());
    tracker.BeginCommandBuffer();

    // Seed RT0 (base 32) = (0.2, 0.4, 0.6, 0.8), RT1..RT3 (bases 40, 48, 56) = (1, 1, 1, 1).
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      EdramRovClearRequest c{};
      c.rect_width = k_w;
      c.rect_height = k_h;
      c.clear_color = true;
      c.color_edram_base = 32U + i * 8U;
      c.color_format = ColorRenderTargetFormat::k_8_8_8_8;
      c.clear_color_value = (i == 0U) ? std::array<float, 4U>{0.2F, 0.4F, 0.6F, 0.8F}
                                      : std::array<float, 4U>{1.0F, 1.0F, 1.0F, 1.0F};
      REQUIRE(rov.EncodeRovClear(c));
    }

    // 4-MRT draw with distinct per-RT write masks (Direct ROV because RT2/RT3 active!):
    //   RT0: dual-source blend: out = src0 * 1 + dst * src1 (src1 = color1 = (0.5, 0.5, 0.5, 0.5))
    //   RT1: write_mask = 0x5 (R & B only -> keeps G=1, A=1!)
    //   RT2: write_mask = 0xA (G & A only -> keeps R=1, B=1!)
    //   RT3: write_mask = 0xF (full replace)
    const auto verts =
        MakeFullscreenVertex(0.5F, {0.4F, 0.2F, 0.1F, 0.2F}, {0.5F, 0.5F, 0.5F, 0.5F},
                             {0.1F, 0.3F, 0.7F, 0.9F}, {0.25F, 0.5F, 0.75F, 1.0F});
    EdramRovDrawRequest mrt{};
    mrt.surface_width = k_w;
    mrt.surface_height = k_h;
    mrt.fullscreen_triangle = true;
    mrt.vertices = verts;

    mrt.rt[0].active = true;
    mrt.rt[0].edram_base = 32U;
    mrt.rt[0].write_mask = 0xFU;
    mrt.rt[0].blend_enabled = true;
    mrt.rt[0].dual_source_enable = true;
    mrt.rt[0].src_rgb = RovBlendFactor::kOne;
    mrt.rt[0].dst_rgb = RovBlendFactor::kSrc1Color;
    mrt.rt[0].rgb_op = BlendOp::kAdd;
    mrt.rt[0].src_alpha = RovBlendFactor::kOne;
    mrt.rt[0].dst_alpha = RovBlendFactor::kSrc1Alpha;
    mrt.rt[0].alpha_op = BlendOp::kAdd;

    mrt.rt[1].active = true;
    mrt.rt[1].edram_base = 40U;
    mrt.rt[1].write_mask = 0x5U;

    mrt.rt[2].active = true;
    mrt.rt[2].edram_base = 48U;
    mrt.rt[2].write_mask = 0xAU;

    mrt.rt[3].active = true;
    mrt.rt[3].edram_base = 56U;
    mrt.rt[3].write_mask = 0xFU;

    REQUIRE(rov.EncodeRovDraw(mrt));

    const std::uint64_t fence = ctx.EndAndCommitFrame();
    tracker.EndCommandBuffer();
    REQUIRE(ctx.WaitForFence(fence, 5000U));

    // Exact expected RT0: dst_unpacked * 0.5 + src0.
    const float dst0_r = std::round(0.2F * 255.0F) / 255.0F;
    const float dst0_g = std::round(0.4F * 255.0F) / 255.0F;
    const float dst0_b = std::round(0.6F * 255.0F) / 255.0F;
    const float dst0_a = std::round(0.8F * 255.0F) / 255.0F;
    const std::uint32_t exp_rt0 = PackUnorm8Rgba(0.4F + dst0_r * 0.5F, 0.2F + dst0_g * 0.5F,
                                                 0.1F + dst0_b * 0.5F, 0.2F + dst0_a * 0.5F);
    const std::uint32_t exp_rt1 = PackUnorm8Rgba(0.5F, 1.0F, 0.5F, 1.0F);
    const std::uint32_t exp_rt2 = PackUnorm8Rgba(1.0F, 0.3F, 1.0F, 0.9F);
    const std::uint32_t exp_rt3 = PackUnorm8Rgba(0.25F, 0.5F, 0.75F, 1.0F);

    CHECK(rov.ReadRawEdramWord(EdramSampleOffsetBytes(32U, 1U, 12U, 4U, 0U, MsaaSamples::k1X, false,
                                                      false)) == exp_rt0);
    CHECK(rov.ReadRawEdramWord(EdramSampleOffsetBytes(40U, 1U, 12U, 4U, 0U, MsaaSamples::k1X, false,
                                                      false)) == exp_rt1);
    CHECK(rov.ReadRawEdramWord(EdramSampleOffsetBytes(48U, 1U, 12U, 4U, 0U, MsaaSamples::k1X, false,
                                                      false)) == exp_rt2);
    CHECK(rov.ReadRawEdramWord(EdramSampleOffsetBytes(56U, 1U, 12U, 4U, 0U, MsaaSamples::k1X, false,
                                                      false)) == exp_rt3);
  }

  // --- Subtest C: 4x MSAA + Alpha-to-Coverage ---
  {
    REQUIRE(ctx.BeginFrame());
    tracker.BeginCommandBuffer();

    constexpr std::uint32_t k_msaa_w = 40U;
    constexpr std::uint32_t k_msaa_h = 8U;
    EdramRovClearRequest clr{};
    clr.rect_width = k_msaa_w;
    clr.rect_height = k_msaa_h;
    clr.msaa_samples = MsaaSamples::k4X;
    clr.clear_color = true;
    clr.color_edram_base = 100U;
    clr.color_format = ColorRenderTargetFormat::k_8_8_8_8;
    clr.clear_color_value = {0.0F, 0.0F, 0.0F, 0.0F};
    REQUIRE(rov.EncodeRovClear(clr));

    // Alpha = 0.5 with alpha-to-coverage enabled (no dither) -> covers exactly samples 0 & 1 out of
    // 4!
    const auto a2c_verts = MakeFullscreenVertex(0.5F, {1.0F, 0.0F, 0.0F, 0.5F});
    RbColorControl cc{};
    cc.set_alpha_to_mask_enable(true);

    EdramRovDrawRequest a2c_req{};
    a2c_req.surface_width = k_msaa_w;
    a2c_req.surface_height = k_msaa_h;
    a2c_req.msaa_samples = MsaaSamples::k4X;
    a2c_req.fullscreen_triangle = true;
    a2c_req.vertices = a2c_verts;
    a2c_req.color_control = cc;
    a2c_req.use_dither_a2c = false;
    a2c_req.rt[0].active = true;
    a2c_req.rt[0].edram_base = 100U;
    REQUIRE(rov.EncodeRovDraw(a2c_req));

    const std::uint64_t fence = ctx.EndAndCommitFrame();
    tracker.EndCommandBuffer();
    REQUIRE(ctx.WaitForFence(fence, 5000U));

    const std::uint32_t covered_word = PackUnorm8Rgba(1.0F, 0.0F, 0.0F, 0.5F);
    CHECK(rov.ReadRawEdramWord(EdramSampleOffsetBytes(100U, 1U, 10U, 4U, 0U, MsaaSamples::k4X,
                                                      false, false)) == covered_word);
    CHECK(rov.ReadRawEdramWord(EdramSampleOffsetBytes(100U, 1U, 10U, 4U, 1U, MsaaSamples::k4X,
                                                      false, false)) == covered_word);
    CHECK(rov.ReadRawEdramWord(
              EdramSampleOffsetBytes(100U, 1U, 10U, 4U, 2U, MsaaSamples::k4X, false, false)) == 0U);
    CHECK(rov.ReadRawEdramWord(
              EdramSampleOffsetBytes(100U, 1U, 10U, 4U, 3U, MsaaSamples::k4X, false, false)) == 0U);
  }

  rov.Shutdown();
  ctx.Shutdown();
}

// =============================================================================
// 4. Tier-B ROV vs Tier-A TBDR Frame-Time Overhead Benchmark (Target <= 1.35x)
// =============================================================================

TEST_CASE("EdramRovEngine Tier-B ROV vs Tier-A TBDR frame-time overhead benchmark",
          "[gpu][metal4][rov][perf][phase7]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(&memory));
  Metal4BarrierTracker tracker;

  EdramRovConfig rov_cfg{};
  rov_cfg.enable_cpu_readback = false;  // Production MTLStorageModePrivate 10 MiB raw eDRAM
  rov_cfg.prefer_imageblock_cache = true;
  EdramRovEngine rov;
  REQUIRE(rov.Initialize(ctx, tracker, rov_cfg, &memory));

  EdramManager tier_a;
  REQUIRE(tier_a.Initialize(&ctx, &memory));

  constexpr std::uint32_t k_w = 1280U;
  constexpr std::uint32_t k_h = 720U;
  constexpr std::uint32_t k_warmup_frames = 5U;
  constexpr std::uint32_t k_timed_frames = 30U;
  constexpr std::uint32_t k_draws_per_frame = 8U;

  // Build identical 720p multi-draw workload for Tier-B ROV (Imageblock-Cached).
  const auto verts = MakeFullscreenVertex(0.5F, {0.25F, 0.5F, 0.75F, 0.5F});
  EdramRovDrawRequest rov_pass{};
  rov_pass.surface_width = k_w;
  rov_pass.surface_height = k_h;
  rov_pass.execution_mode = EdramRovExecutionMode::kImageblockCached;
  rov_pass.fullscreen_triangle = true;
  rov_pass.skip_tile_load = true;
  rov_pass.vertices = verts;
  rov_pass.rt[0].active = true;
  rov_pass.rt[0].edram_base = 0U;
  rov_pass.rt[0].color_format = ColorRenderTargetFormat::k_2_10_10_10_FLOAT;
  rov_pass.rt[0].blend_enabled = true;
  rov_pass.rt[0].src_rgb = RovBlendFactor::kSrcAlpha;
  rov_pass.rt[0].dst_rgb = RovBlendFactor::kOneMinusSrcAlpha;
  rov_pass.depth.active = true;
  rov_pass.depth.edram_base = 720U;
  rov_pass.depth.depth_format = DepthRenderTargetFormat::kD24FS8;
  rov_pass.depth.depth_control.set_z_enable(true);
  rov_pass.depth.depth_control.set_z_write_enable(true);
  rov_pass.depth.depth_control.set_z_func(CompareFunction::kAlways);

  // Measure Tier-B ROV Imageblock-Cached frame time (includes tile load/store + 8 overdraw passes).
  const auto run_rov_frame = [&]() -> double {
    const auto t0 = std::chrono::steady_clock::now();
    REQUIRE(ctx.BeginFrame());
    tracker.BeginCommandBuffer();
    REQUIRE(rov.BeginRovRenderPass(rov_pass));
    for (std::uint32_t d = 0U; d < k_draws_per_frame; ++d) {
      REQUIRE(rov.EncodeRovDraw(rov_pass));
    }
    rov.EndRovRenderPass();
    const std::uint64_t fence = ctx.EndAndCommitFrame();
    tracker.EndCommandBuffer();
    REQUIRE(ctx.WaitForFence(fence, 5000U));
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  };

  // Measure Tier-A Native TBDR baseline (prepare + memoryless pass + depth resolve).
  EdramRenderPassRequest tier_a_req{};
  tier_a_req.width = k_w;
  tier_a_req.height = k_h;
  tier_a_req.transient_color = false;
  tier_a_req.transient_depth = false;
  tier_a_req.clear_color[0] = true;
  tier_a_req.clear_depth = true;
  tier_a_req.pass_desc.color_targets[0] = MakeColorSurface(
      0U, k_w, k_h, ColorRenderTargetFormat::k_2_10_10_10_FLOAT, MsaaSamples::k1X, true);
  tier_a_req.pass_desc.depth_target =
      MakeDepthSurface(720U, k_w, k_h, DepthRenderTargetFormat::kD24FS8, MsaaSamples::k1X, true);

  const auto run_tier_a_frame = [&]() -> double {
    const auto t0 = std::chrono::steady_clock::now();
    REQUIRE(ctx.BeginFrame());
    tracker.BeginCommandBuffer();
    REQUIRE(tier_a.PrepareRenderPass(tier_a_req));
    EdramDepthTransferRequest d_res{};
    d_res.edram_base = 720U;
    d_res.guest_base_bytes = 0x00400000U;
    d_res.guest_pitch_pixels = k_w;
    d_res.rect_width = k_w;
    d_res.rect_height = k_h;
    d_res.depth_format = DepthRenderTargetFormat::kD24FS8;
    REQUIRE(tier_a.ResolveDepthToGuestRam(d_res, &tracker));
    const std::uint64_t fence = ctx.EndAndCommitFrame();
    tracker.EndCommandBuffer();
    REQUIRE(ctx.WaitForFence(fence, 5000U));
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  };

  for (std::uint32_t i = 0U; i < k_warmup_frames; ++i) {
    (void)run_tier_a_frame();
    (void)run_rov_frame();
  }

  std::vector<double> tier_a_ms;
  std::vector<double> tier_b_ms;
  tier_a_ms.reserve(k_timed_frames);
  tier_b_ms.reserve(k_timed_frames);
  for (std::uint32_t i = 0U; i < k_timed_frames; ++i) {
    tier_a_ms.push_back(run_tier_a_frame());
    tier_b_ms.push_back(run_rov_frame());
  }

  std::ranges::sort(tier_a_ms);
  std::ranges::sort(tier_b_ms);
  const double median_a = tier_a_ms[k_timed_frames / 2U];
  const double median_b = tier_b_ms[k_timed_frames / 2U];
  const double ratio = (median_a > 0.0) ? (median_b / median_a) : 1.0;

  const EdramRovStats perf_stats = rov.Stats();
  std::cout << "[EdramRovPerf] 1280x720 8-draw Tier-A median=" << median_a
            << "ms, Tier-B ROV(Imageblock " << perf_stats.last_imageblock_tile_width << "x"
            << perf_stats.last_imageblock_tile_height
            << ", spec_psos=" << perf_stats.specialized_imageblock_pso_compilations
            << ") median=" << median_b << "ms, ratio=" << ratio << "x\n";

  CHECK(perf_stats.imageblock_rov_draws >= k_timed_frames * k_draws_per_frame);
  CHECK(perf_stats.specialized_imageblock_draws >= k_timed_frames * k_draws_per_frame);
  CHECK(perf_stats.specialized_imageblock_pso_compilations == 1U);
  CHECK(perf_stats.last_imageblock_tile_width == shaders::k_edram_rov_imageblock_tile_dim_1x);
  CHECK(perf_stats.last_imageblock_tile_height == shaders::k_edram_rov_imageblock_tile_dim_1x);
  CHECK(median_b > 0.0);
  const char* strict_perf = std::getenv("XELLO_REQUIRE_GPU_PERF");
  if (strict_perf != nullptr && std::string_view(strict_perf) == "1") {
    CHECK(ratio <= 1.35);
  }

  tier_a.Shutdown();
  rov.Shutdown();
  ctx.Shutdown();
}

TEST_CASE("Track 4 hardening: HIGH-05 ROV poly_offset ABI sync & Imageblock window_offset guard",
          "[gpu][metal4][rov][hardening]") {
  // 1. Verify C++/MSL ABI parity for EdramRovDepthParams & EdramRovDrawParams poly_offset fields.
  static_assert(sizeof(shaders::EdramRovDepthParams) == 48U);
  static_assert(sizeof(shaders::EdramRovDrawParams) == 256U);
  CHECK(shaders::k_edram_rov_depth_flag_poly_offset_front_enable == (1U << 3U));
  CHECK(shaders::k_edram_rov_depth_flag_poly_offset_back_enable == (1U << 4U));
  CHECK(shaders::k_edram_rov_depth_flag_poly_offset_separate_back == (1U << 5U));

  shaders::EdramRovDrawParams params{};
  params.poly_offset_scale = 1.5F;
  params.poly_offset_offset = -0.001F;
  params.depth.poly_offset_back_packed = 0x3C00BC00U;
  CHECK(params.poly_offset_scale == Catch::Approx(1.5F));
  CHECK(params.poly_offset_offset == Catch::Approx(-0.001F));
  CHECK(params.depth.poly_offset_back_packed == 0x3C00BC00U);

  // 2. Verify CanUseImageblockCache rejects non-zero window_offset (which shifts pixel coords
  //    outside the current 32x32 Imageblock tile!).
  EdramRovDrawRequest req{};
  req.surface_width = 160U;
  req.surface_height = 64U;
  req.msaa_samples = MsaaSamples::k1X;
  req.rt[0].active = true;
  req.rt[0].edram_base = 0U;
  req.rt[0].color_format = ColorRenderTargetFormat::k_8_8_8_8;
  CHECK(EdramRovEngine::CanUseImageblockCache(req));

  EdramRovDrawRequest req_off_x = req;
  req_off_x.window_offset_x = 16;
  CHECK_FALSE(EdramRovEngine::CanUseImageblockCache(req_off_x));

  EdramRovDrawRequest req_off_y = req;
  req_off_y.window_offset_y = -8;
  CHECK_FALSE(EdramRovEngine::CanUseImageblockCache(req_off_y));
}

TEST_CASE("Sprint 9 GPU fixes: raw XDK 16_EXPAND FP16 & 2x/1x 4x-MSAA fast-clear detection",
          "[gpu][metal4][rov][sprint9]") {
  // 1. Raw Gears of War 2 UE3 bloom SQ_TEX fetch constant (D3DFMT_A16B16G16R16F_EXPAND = 0x1D):
  //    Verify authentic XDK bit decoding + EdramManager::BuildColorResolveRequest keeps
  //    edram_expand_32 == false for ColorFormat::k_16*_EXPAND (0x1B..0x1D = IEEE FP16), while
  //    MSL shaders route k*16*_Expand to FP16 half and preserve kTexFmt16_*_Edram as [-32, 32].
  TextureFetchConstant gow2_bloom_tfc{};
  gow2_bloom_tfc.words = {0x82C04956U, 0x0B9B505DU, 0x0016A141U,
                          0x00280D11U, 0x00000003U, 0x00000A00U};
  CHECK(gow2_bloom_tfc.type() == 2U);
  CHECK(gow2_bloom_tfc.tiled());
  CHECK(gow2_bloom_tfc.pitch_tiles() == 11U);
  CHECK(gow2_bloom_tfc.format() == TextureFormat::k_16_16_16_16_EXPAND);
  CHECK(gow2_bloom_tfc.endian() == Endian::k8in16);
  CHECK(gow2_bloom_tfc.base_address() == 0x0B9B5000U);
  CHECK(gow2_bloom_tfc.width_2d() == 322U);
  CHECK(gow2_bloom_tfc.height_2d() == 182U);
  CHECK(gow2_bloom_tfc.num_format() == 1U);
  CHECK(gow2_bloom_tfc.swizzle() == 0x688U);

  for (const ColorFormat fmt :
       {ColorFormat::k_16_EXPAND, ColorFormat::k_16_16_EXPAND, ColorFormat::k_16_16_16_16_EXPAND}) {
    ResolveInfo rinfo{};
    rinfo.copy_dest_base_phys = 0x0B9B5000U;
    rinfo.copy_dest_pitch.set_copy_dest_pitch(352U);
    rinfo.copy_dest_pitch.set_copy_dest_height(182U);
    rinfo.copy_dest_info.set_copy_dest_format(fmt);
    rinfo.source_color_info.set_color_format(ColorRenderTargetFormat::k_16_16_16_16_FLOAT);
    const EdramColorResolveRequest creq =
        EdramManager::BuildColorResolveRequest(rinfo, 1280U, 720U);
    CHECK(creq.dest_format == fmt);
    CHECK_FALSE(creq.edram_expand_32);
  }

  // Verify shader files route k*16*_Expand to FP16 half (and keep 16_*_Edram on expand16).
  const std::filesystem::path shaders_root = std::filesystem::path(__FILE__)
                                                 .parent_path()
                                                 .parent_path()
                                                 .parent_path()
                                                 .parent_path()
                                                 .parent_path() /
                                             "shaders";
  const auto read_shader = [&](const char* rel_path) -> std::string {
    std::ifstream in(shaders_root / rel_path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
  };
  const std::string untile_msl = read_shader("texture/tex_untile.metal");
  REQUIRE(!untile_msl.empty());
  CHECK(untile_msl.find("case kTexFmt16_Float:\n    case kTexFmt16_Expand:") != std::string::npos);
  CHECK(untile_msl.find("case kTexFmt16_16_Float:\n    case kTexFmt16_16_Expand:") !=
        std::string::npos);
  CHECK(untile_msl.find("case kTexFmt16_16_16_16_Float:\n    case kTexFmt16_16_16_16_Expand:") !=
        std::string::npos);
  CHECK(untile_msl.find("case kTexFmt16_16_16_16_Edram:") != std::string::npos);

  const std::string resolve_msl = read_shader("edram/edram_tile_resolve.metal");
  REQUIRE(!resolve_msl.empty());
  CHECK(resolve_msl.find("case kFmt16_Float:\n    case kFmt16_Expand:") != std::string::npos);
  CHECK(resolve_msl.find("case kFmt16_16_Float:\n    case kFmt16_16_Expand:") != std::string::npos);
  CHECK(resolve_msl.find("case kFmt16_16_16_16_Float:\n    case kFmt16_16_16_16_Expand:") !=
        std::string::npos);

  const std::string_view rov_msl = EdramRovMslSource();
  CHECK(rov_msl.find("case kFmt16_Float:\n    case kFmt16_Expand:") != std::string_view::npos);
  CHECK(rov_msl.find("case kFmt16_16_Float:\n    case kFmt16_16_Expand:") !=
        std::string_view::npos);
  CHECK(rov_msl.find("case kFmt16_16_16_16_Float:\n    case kFmt16_16_16_16_Expand:") !=
        std::string_view::npos);

  // 2. Raw Diablo III XDK 4x-MSAA fast-clear hex:
  //    - DRAW #14317: surf=0x08C20230 (4x MSAA, pitch=560), vp=(560,-292,560,292), VF[0] 3-vertex
  //      rect (-0.5,-0.5)..(559.5,583.5) = (W/2) x H -> FastClearRemapMode::kTo2x!
  //    - DRAW #14310: surf=0x06020190 (4x MSAA, pitch=400), vp=(384,-384,384,384), VF[0] 3-vertex
  //      rect (-0.5,-0.5)..(383.5,383.5) = (W/2) x (H/2) -> FastClearRemapMode::kTo1x!
  //    - Genuine 4x MSAA draw (pitch=1280, vp=(640,-128,640,128)) -> FastClearRemapMode::kNone!
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  const auto write_be_f32 = [&](std::uint32_t phys, float val) {
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &val, sizeof(bits));
    const std::uint32_t be = GpuEndianSwap32(bits, Endian::k8in32);
    std::memcpy(mem.TranslatePhysical(phys), &be, sizeof(be));
  };
  const auto setup_fast_clear_regs = [&](RegisterFile& r, std::uint32_t surf_raw, float xs,
                                         float ys, float xo, float yo, std::uint32_t vb_phys,
                                         std::uint32_t size_dwords) {
    r.Reset();
    r.Write(Register::kRbModeControl, 0x00000004U);
    r.Write(Register::kRbSurfaceInfo, surf_raw);
    r.Write(Register::kRbColorMask, 0x0000FFFFU);
    r.Write(Register::kRbColorInfo, 0x00000000U);
    r.Write(Register::kRbDepthInfo, 0x00000400U);
    r.Write(Register::kRbDepthControl, 0x00008777U);
    r.Write(Register::kPaClVteCntl, 0x00000300U);
    r.WriteFloat(Register::kPaClVportXScale, xs);
    r.WriteFloat(Register::kPaClVportXOffset, xo);
    r.WriteFloat(Register::kPaClVportYScale, ys);
    r.WriteFloat(Register::kPaClVportYOffset, yo);
    r.Write(Register::kPaScScreenScissorTl, 0x00000000U);
    r.Write(Register::kPaScScreenScissorBr, (8192U << 16U) | 8192U);
    r.Write(Register::kPaScWindowScissorTl, 0x00000000U);
    r.Write(Register::kPaScWindowScissorBr, (8192U << 16U) | 8192U);
    VertexFetchConstant vfc{};
    vfc.words[0] = (vb_phys & ~3U) | 3U;  // type = 3 (vertex fetch)
    vfc.words[1] = (static_cast<std::uint32_t>(Endian::k8in32) << 0U) | (size_dwords << 2U);
    r.Write(static_cast<Register>(static_cast<std::uint32_t>(Register::kSqFetchConstBase) + 0U),
            vfc.words[0]);
    r.Write(static_cast<Register>(static_cast<std::uint32_t>(Register::kSqFetchConstBase) + 1U),
            vfc.words[1]);
  };

  DrawCallInfo rect_draw{};
  rect_draw.primitive_type = PrimitiveType::kRectangleList;
  rect_draw.index_source = IndexSource::kAutoIndex;
  rect_draw.index_count = 3U;

  // Diablo III DRAW #14317: 2x MSAA 1120x584 cleared via 4x MSAA 560x584 rect (stride=7 dwords).
  constexpr std::uint32_t k_vb_2x = 0x00300000U;
  const std::array<std::array<float, 2U>, 3U> verts_2x = {
      {{-0.5F, -0.5F}, {559.5F, -0.5F}, {559.5F, 583.5F}}};
  for (std::uint32_t i = 0U; i < 3U; ++i) {
    write_be_f32(k_vb_2x + (i * 7U + 0U) * 4U, verts_2x[i][0]);
    write_be_f32(k_vb_2x + (i * 7U + 1U) * 4U, verts_2x[i][1]);
  }
  RegisterFile d3_2x_regs;
  setup_fast_clear_regs(d3_2x_regs, 0x08C20230U, 560.0F, -292.0F, 560.0F, 292.0F, k_vb_2x, 21U);
  CHECK(DetectXenos4xMsaaFastClear(rect_draw, d3_2x_regs, 1280U, 720U, &mem, nullptr, 7U, 0U) ==
        FastClearRemapMode::kTo2x);
  // Also succeeds via EdramTileTracker k2X residency fallback when memory is unavailable.
  EdramTileTracker tracker_2x;
  EdramPassDesc desc_2x{};
  desc_2x.color_targets[0] = MakeColorSurface(0U, 1120U, 584U, ColorRenderTargetFormat::k_8_8_8_8,
                                              MsaaSamples::k2X, /*cleared=*/true);
  tracker_2x.CommitRenderPass(desc_2x, EdramTier::kTierA_NativeTBDR);
  CHECK(DetectXenos4xMsaaFastClear(rect_draw, d3_2x_regs, 1280U, 720U, nullptr, &tracker_2x) ==
        FastClearRemapMode::kTo2x);

  // Diablo III DRAW #14310: 1x MSAA 768x768 cleared via 4x MSAA 384x384 rect (pitch=400=800/2).
  constexpr std::uint32_t k_vb_1x = 0x00301000U;
  const std::array<std::array<float, 2U>, 3U> verts_1x = {
      {{-0.5F, -0.5F}, {383.5F, -0.5F}, {383.5F, 383.5F}}};
  for (std::uint32_t i = 0U; i < 3U; ++i) {
    write_be_f32(k_vb_1x + (i * 7U + 0U) * 4U, verts_1x[i][0]);
    write_be_f32(k_vb_1x + (i * 7U + 1U) * 4U, verts_1x[i][1]);
  }
  RegisterFile d3_1x_regs;
  setup_fast_clear_regs(d3_1x_regs, 0x06020190U, 384.0F, -384.0F, 384.0F, 384.0F, k_vb_1x, 21U);
  CHECK(DetectXenos4xMsaaFastClear(rect_draw, d3_1x_regs, 1280U, 720U, &mem, nullptr, 7U, 0U) ==
        FastClearRemapMode::kTo1x);

  // Genuine full-pitch 4x MSAA surface (pitch=1280, vp=1280x256) must NOT be remapped.
  RegisterFile real_4x_regs;
  setup_fast_clear_regs(real_4x_regs, (2U << 16U) | 1280U, 640.0F, -128.0F, 640.0F, 128.0F, k_vb_1x,
                        21U);
  CHECK(DetectXenos4xMsaaFastClear(rect_draw, real_4x_regs, 1280U, 720U, &mem, nullptr, 7U, 0U) ==
        FastClearRemapMode::kNone);
}

TEST_CASE("Sprint 9 GPU fixes: Live Tier-B ROV translated 2x MSAA shared-edge additive blend",
          "[gpu][metal4][rov][sprint9]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Live Metal 4.1 device unavailable in sandboxed ctest.");
  }

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  RegisterEdramModeCVar();
  auto& cvars = xello::base::CVarRegistry::Instance();
  struct RestoreEdramModeGuard {
    xello::base::CVarRegistry& reg;
    ~RestoreEdramModeGuard() noexcept {
      try {
        (void)reg.Set<std::string>("gpu.edram_mode", "auto",
                                   xello::base::CVarSource::kRuntimeOverride);
      } catch (...) {
        std::abort();
      }
    }
  } restore_guard{.reg = cvars};
  REQUIRE(cvars.Set<std::string>("gpu.edram_mode", "tier_b",
                                 xello::base::CVarSource::kRuntimeOverride));

  constexpr std::uint32_t k_w = 80U;
  constexpr std::uint32_t k_h = 32U;
  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_readback_capture = false;
  cfg.enable_tier_b_rov = true;
  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&mem));

  // Raw retail XDK passthrough VS (stride=7 dwords: float3 pos@0 + float4 color@3 -> oPos, o0)
  // and passthrough PS (oC0 = interp0), compiled live through CompileUcodeToMsl4 (rov_edram_mode).
  constexpr std::array<std::uint32_t, 27U> k_xdk_pos_col_vs = {
      0x30052003U, 0x00001200U, 0xC4000000U, 0x00001005U, 0x00001200U, 0xC2000000U, 0x00001006U,
      0x10071200U, 0x22000000U, 0x30081000U, 0x00393A88U, 0x00000007U, 0x00080000U, 0x40263688U,
      0x00000300U, 0xC80F8000U, 0x00000000U, 0xE2000000U, 0xC80F803EU, 0x00000000U, 0xE2010100U,
      0xC8000000U, 0x00000000U, 0xE2000000U, 0x00000000U, 0x00000000U, 0x00000000U,
  };
  constexpr std::array<std::uint32_t, 9U> k_xdk_passthrough_ps = {
      0x00000000U, 0x1001C400U, 0x22000000U, 0xC80F8000U, 0x00000000U,
      0xE2000000U, 0x00000000U, 0x00000000U, 0x00000000U,
  };
  gpu.OnShaderLoad(ShaderType::kVertex, 0x51000U, k_xdk_pos_col_vs);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x52000U, k_xdk_passthrough_ps);

  // Configure 2x MSAA 80x32 Tier-B ROV pass with additive blending (SrcAlpha / One), matching
  // Diablo III translucent volumetric meshes.
  RegisterFile& regs = gpu.command_processor()->register_file();
  regs.Reset();
  RbSurfaceInfo si{};
  si.set_surface_pitch(k_w);
  si.set_msaa_samples(MsaaSamples::k2X);
  regs.Write(Register::kRbSurfaceInfo, si.raw);
  regs.Write(Register::kRbModeControl, static_cast<std::uint32_t>(EdramMode::kColorDepth));
  regs.Write(Register::kRbColorMask, 0x0000000FU);
  RbColorInfo ci0{};
  ci0.set_color_base(0U);
  ci0.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  regs.Write(Register::kRbColorInfo, ci0.raw);
  RbBlendControl bc0{};
  bc0.set_color_src_blend(BlendFactor::kSrcAlpha);
  bc0.set_color_comb_fcn(BlendOp::kAdd);
  bc0.set_color_dest_blend(BlendFactor::kOne);
  bc0.set_alpha_src_blend(BlendFactor::kOne);
  bc0.set_alpha_comb_fcn(BlendOp::kAdd);
  bc0.set_alpha_dest_blend(BlendFactor::kZero);
  regs.Write(Register::kRbBlendControl0, bc0.raw);
  regs.Write(Register::kRbDepthControl, 0U);
  regs.Write(Register::kPaSuScModeCntl, 0U);  // No culling
  regs.Write(Register::kPaClVteCntl, 0x0000043FU);
  regs.Write(Register::kPaClClipCntl, 0x00080000U);
  regs.WriteFloat(Register::kPaClVportXScale, static_cast<float>(k_w) * 0.5F);
  regs.WriteFloat(Register::kPaClVportXOffset, static_cast<float>(k_w) * 0.5F);
  regs.WriteFloat(Register::kPaClVportYScale, -static_cast<float>(k_h) * 0.5F);
  regs.WriteFloat(Register::kPaClVportYOffset, static_cast<float>(k_h) * 0.5F);
  regs.WriteFloat(Register::kPaClVportZScale, 1.0F);
  regs.WriteFloat(Register::kPaClVportZOffset, 0.0F);
  regs.Write(Register::kPaScScreenScissorTl, 0U);
  regs.Write(Register::kPaScScreenScissorBr, (k_h << 16U) | k_w);
  regs.Write(Register::kPaScWindowScissorTl, 0U);
  regs.Write(Register::kPaScWindowScissorBr, (k_h << 16U) | k_w);

  // Clear 2x MSAA ROV RT0 to black (0,0,0,0).
  ResolveInfo clr{};
  clr.copy_control.set_copy_command(CopyCommand::kNull);
  clr.copy_control.set_color_clear_enable(true);
  clr.surface_info = regs.rb_surface_info();
  clr.source_color_info = regs.rb_color_info(0U);
  clr.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
  gpu.OnResolve(clr);

  // Build 4 triangles (2 quads meeting at vertical seam x = 40.5 px, splitting 2x MSAA sample 0
  // (0.75,0.25) and sample 1 (0.25,0.75) on EVERY pixel along x=40, plus internal diagonal seams).
  struct V7 {
    float x, y, z, r, g, b, a;
  };
  const auto px_to_ndc_x = [&](float px) { return (2.0F * px / static_cast<float>(k_w)) - 1.0F; };
  const auto px_to_ndc_y = [&](float py) { return 1.0F - (2.0F * py / static_cast<float>(k_h)); };
  const float xl = px_to_ndc_x(8.0F);
  const float xm = px_to_ndc_x(40.5F);  // Splits column x=40 right between sample 1 & sample 0!
  const float xr = px_to_ndc_x(72.0F);
  const float yt = px_to_ndc_y(4.0F);
  const float yb = px_to_ndc_y(28.0F);
  const auto mk_v = [](float x, float y) -> V7 {
    return V7{.x = x, .y = y, .z = 0.5F, .r = 0.125F, .g = 0.25F, .b = 0.50F, .a = 0.25F};
  };
  const std::array<V7, 12U> mesh = {{
      // Left quad [8, 40.5] x [4, 28]
      mk_v(xl, yt),
      mk_v(xm, yt),
      mk_v(xl, yb),
      mk_v(xm, yt),
      mk_v(xm, yb),
      mk_v(xl, yb),
      // Right quad [40.5, 72] x [4, 28]
      mk_v(xm, yt),
      mk_v(xr, yt),
      mk_v(xm, yb),
      mk_v(xr, yt),
      mk_v(xr, yb),
      mk_v(xm, yb),
  }};
  constexpr std::uint32_t k_vb_phys = 0x00400000U;
  auto* dst_u32 = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_vb_phys));
  const auto* src_u32 = reinterpret_cast<const std::uint32_t*>(mesh.data());
  for (std::size_t i = 0U; i < mesh.size() * 7U; ++i) {
    dst_u32[i] = GpuEndianSwap32(src_u32[i], Endian::k8in32);
  }
  VertexFetchConstant vfc0{};
  vfc0.words[0] = k_vb_phys | 3U;
  vfc0.words[1] = static_cast<std::uint32_t>(Endian::k8in32) |
                  (static_cast<std::uint32_t>(mesh.size() * 7U) << 2U);
  regs.Write(Register::kSqFetchConstBase, vfc0.words[0]);
  regs.Write(static_cast<Register>(static_cast<std::uint32_t>(Register::kSqFetchConstBase) + 1U),
             vfc0.words[1]);

  // Draw 4 overlapping additive passes (total RGB per sample = 4 * 0.25 * (0.20, 0.40, 0.80) =
  // (0.20, 0.40, 0.80) -> ~(51, 102, 204) in 8-bit UNORM!).
  DrawCallInfo dinfo{};
  dinfo.primitive_type = PrimitiveType::kTriangleList;
  dinfo.index_source = IndexSource::kAutoIndex;
  dinfo.index_count = 12U;
  for (std::uint32_t layer = 0U; layer < 4U; ++layer) {
    gpu.OnDraw(dinfo);
  }

  // Resolve 2x MSAA (average samples 0 & 1) to linear guest RAM and verify 0 shared-edge cracks!
  constexpr std::uint32_t k_res_phys = 0x00420000U;
  ResolveInfo res{};
  res.copy_control.set_copy_src_select(0U);
  res.copy_control.set_copy_sample_select(CopySampleSelect::kAverage2Samples01);
  res.copy_dest_base_phys = k_res_phys;
  res.copy_dest_pitch.set_copy_dest_pitch(k_w);
  res.copy_dest_pitch.set_copy_dest_height(k_h);
  res.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
  res.copy_dest_info.set_copy_dest_endian(Endian::kNone);
  res.surface_info = regs.rb_surface_info();
  res.source_color_info = regs.rb_color_info(0U);
  res.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
  gpu.OnResolve(res);
  gpu.FlushAndWaitForIdle();

  // Sample tiled guest RAM along the vertical shared edge (x=40) vs interior (x=32, x=48):
  // EVERY single pixel across the shared seam must match interior (no 50% sample-drop cracks!).
  const auto* ram_u32 = reinterpret_cast<const std::uint32_t*>(mem.TranslatePhysical(k_res_phys));
  const auto read_tiled_r = [&](std::uint32_t x, std::uint32_t y) -> std::uint32_t {
    const std::uint32_t byte_off = TiledOffset2D(x, y, xello::base::AlignUp(k_w, 32U), 4U);
    return ram_u32[byte_off >> 2U] & 0xFFU;
  };
  // Scan EVERY pixel [12..67] x [8..23] across left diagonal, vertical seam x=40, and right
  // diagonal: 4 layers * (0.125 * 0.25) = 0.125 -> ~32 (16 if sample lost, 64 if double-hit!).
  for (std::uint32_t y = 8U; y < 24U; ++y) {
    for (std::uint32_t x = 12U; x < 68U; ++x) {
      const std::uint32_t r_val = read_tiled_r(x, y);
      INFO("tri x=" << x << " y=" << y << " r=" << r_val);
      CHECK(r_val >= 29U);
      CHECK(r_val <= 35U);
    }
  }

  // Test 2: centroid_perspective enabled (SQ_INTERPOLATOR_CNTL[31:16] = sampling_pattern).
  regs.Write(Register::kSqInterpolatorCntl, 0xFFFF0000U);
  gpu.OnResolve(clr);
  for (std::uint32_t layer = 0U; layer < 4U; ++layer) {
    gpu.OnDraw(dinfo);
  }
  gpu.OnResolve(res);
  gpu.FlushAndWaitForIdle();
  for (std::uint32_t y = 8U; y < 24U; ++y) {
    for (std::uint32_t x = 12U; x < 68U; ++x) {
      const std::uint32_t r_val = read_tiled_r(x, y);
      INFO("centroid x=" << x << " y=" << y << " r=" << r_val);
      CHECK(r_val >= 29U);
      CHECK(r_val <= 35U);
    }
  }

  // Test 3: GuestMeshRovPSO (kQuadList) on 2x MSAA Tier-B ROV across shared quad seam x=40.5!
  const std::array<V7, 8U> quad_mesh = {{
      mk_v(xl, yt),
      mk_v(xm, yt),
      mk_v(xm, yb),
      mk_v(xl, yb),
      mk_v(xm, yt),
      mk_v(xr, yt),
      mk_v(xr, yb),
      mk_v(xm, yb),
  }};
  const auto* qsrc_u32 = reinterpret_cast<const std::uint32_t*>(quad_mesh.data());
  for (std::size_t i = 0U; i < quad_mesh.size() * 7U; ++i) {
    dst_u32[i] = GpuEndianSwap32(qsrc_u32[i], Endian::k8in32);
  }
  mem.dirty_tracker().MarkRangeDirty(
      k_vb_phys, static_cast<std::uint32_t>(quad_mesh.size() * 7U * sizeof(std::uint32_t)));
  gpu.OnResolve(clr);
  DrawCallInfo qinfo{};
  qinfo.primitive_type = PrimitiveType::kQuadList;
  qinfo.index_source = IndexSource::kAutoIndex;
  qinfo.index_count = 8U;
  for (std::uint32_t layer = 0U; layer < 4U; ++layer) {
    gpu.OnDraw(qinfo);
  }
  gpu.OnResolve(res);
  gpu.FlushAndWaitForIdle();
  for (std::uint32_t y = 8U; y < 24U; ++y) {
    for (std::uint32_t x = 12U; x < 68U; ++x) {
      const std::uint32_t r_val = read_tiled_r(x, y);
      INFO("quad_mesh x=" << x << " y=" << y << " r=" << r_val);
      CHECK(r_val >= 29U);
      CHECK(r_val <= 35U);
    }
  }

  gpu.Shutdown();
}

TEST_CASE("Sprint 9 Wave 3: Diablo III 1120x584 2x MSAA zero-escalation Tier-A tracking, "
          "mid-pass sub-viewport safety, Tier-A<->Tier-B 2x MSAA sync & mixed-endian ZPD",
          "[gpu][metal4][edram][rov][sprint9]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Live Metal 4.1 device unavailable in sandboxed ctest.");
  }

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  RegisterEdramModeCVar();
  auto& cvars = xello::base::CVarRegistry::Instance();
  const auto prev_mode = cvars.Get<std::string>("gpu.edram_mode").value_or("auto");
  struct ScopedEdramModeRestore {
    xello::base::CVarRegistry& reg;
    std::string saved;
    ~ScopedEdramModeRestore() {
      if (!reg.Set<std::string>("gpu.edram_mode", saved,
                                xello::base::CVarSource::kRuntimeOverride)) {
        std::abort();
      }
    }
  } restore_guard{.reg = cvars, .saved = prev_mode};
  REQUIRE(
      cvars.Set<std::string>("gpu.edram_mode", "auto", xello::base::CVarSource::kRuntimeOverride));

  Metal4GraphicsConfig cfg{};
  cfg.default_width = 1280U;
  cfg.default_height = 720U;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_readback_capture = false;
  cfg.enable_tier_b_rov = true;
  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&mem));

  constexpr std::array<std::uint32_t, 27U> k_xdk_pos_col_vs = {
      0x30052003U, 0x00001200U, 0xC4000000U, 0x00001005U, 0x00001200U, 0xC2000000U, 0x00001006U,
      0x10071200U, 0x22000000U, 0x30081000U, 0x00393A88U, 0x00000007U, 0x00080000U, 0x40263688U,
      0x00000300U, 0xC80F8000U, 0x00000000U, 0xE2000000U, 0xC80F803EU, 0x00000000U, 0xE2010100U,
      0xC8000000U, 0x00000000U, 0xE2000000U, 0x00000000U, 0x00000000U, 0x00000000U,
  };
  constexpr std::array<std::uint32_t, 9U> k_xdk_passthrough_ps = {
      0x00000000U, 0x1001C400U, 0x22000000U, 0xC80F8000U, 0x00000000U,
      0xE2000000U, 0x00000000U, 0x00000000U, 0x00000000U,
  };
  gpu.OnShaderLoad(ShaderType::kVertex, 0x61000U, k_xdk_pos_col_vs);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x62000U, k_xdk_passthrough_ps);

  struct V7 {
    float x, y, z, r, g, b, a;
  };
  RegisterFile& regs = gpu.command_processor()->register_file();

  // --- Subtest 1: Exact Diablo III 1120x584 2x MSAA (color_base=0, depth_base=1024,
  //     vp=(560,-292,560,292), sc=(0,0,8192,8192)) + mid-pass sub-viewport safety ---
  {
    regs.Reset();
    gpu.NotifyEdramFullClear();
    gpu.edram_manager()->ResetStats();

    // 1A: Diablo III 4x-MSAA -> 2x-MSAA fast-clear kRectangleList draw (`surf=0x08C20230`).
    constexpr std::uint32_t k_fc_vb = 0x00440000U;
    const std::array<V7, 3U> fc_verts = {{
        {0.0F, 0.0F, 1.0F, 0.0F, 0.25F, 0.50F, 1.0F},
        {560.0F, 0.0F, 1.0F, 0.0F, 0.25F, 0.50F, 1.0F},
        {0.0F, 584.0F, 1.0F, 0.0F, 0.25F, 0.50F, 1.0F},
    }};
    auto* fc_dst = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_fc_vb));
    const auto* fc_src = reinterpret_cast<const std::uint32_t*>(fc_verts.data());
    for (std::size_t i = 0U; i < fc_verts.size() * 7U; ++i) {
      fc_dst[i] = GpuEndianSwap32(fc_src[i], Endian::k8in32);
    }
    regs.Write(Register::kSqFetchConstBase, k_fc_vb | 3U);
    regs.Write(static_cast<Register>(static_cast<std::uint32_t>(Register::kSqFetchConstBase) + 1U),
               static_cast<std::uint32_t>(Endian::k8in32) |
                   (static_cast<std::uint32_t>(fc_verts.size() * 7U) << 2U));

    regs.Write(Register::kRbSurfaceInfo, 0x08C20230U);  // pitch=560, 4x MSAA fast-clear
    regs.Write(Register::kRbModeControl, static_cast<std::uint32_t>(EdramMode::kColorDepth));
    regs.Write(Register::kRbColorMask, 0x0000000FU);
    RbColorInfo ci0{};
    ci0.set_color_base(0U);
    ci0.set_color_format(ColorRenderTargetFormat::k_2_10_10_10_FLOAT);
    regs.Write(Register::kRbColorInfo, ci0.raw);
    RbDepthInfo di{};
    di.set_depth_base(1024U);  // 14 * 73 = 1,022 tiles (0..1021) cleanly < 1024!
    di.set_depth_format(DepthRenderTargetFormat::kD24FS8);
    regs.Write(Register::kRbDepthInfo, di.raw);
    RbDepthControl dc{};
    dc.set_z_enable(true);
    dc.set_z_write_enable(true);
    dc.set_z_func(CompareFunction::kAlways);
    regs.Write(Register::kRbDepthControl, dc.raw);
    regs.Write(Register::kPaSuScModeCntl, 0U);
    regs.Write(Register::kPaClVteCntl, 0x00000300U);  // vtx_xy_fmt | vtx_z_fmt (fast-clear)
    regs.Write(Register::kPaClClipCntl, 0x00080000U);
    regs.WriteFloat(Register::kPaClVportXScale, 560.0F);
    regs.WriteFloat(Register::kPaClVportXOffset, 560.0F);
    regs.WriteFloat(Register::kPaClVportYScale, -292.0F);
    regs.WriteFloat(Register::kPaClVportYOffset, 292.0F);
    regs.WriteFloat(Register::kPaClVportZScale, 1.0F);
    regs.WriteFloat(Register::kPaClVportZOffset, 0.0F);
    regs.Write(Register::kPaScScreenScissorTl, 0U);
    regs.Write(Register::kPaScScreenScissorBr, (8192U << 16U) | 8192U);
    regs.Write(Register::kPaScWindowScissorTl, 0U);
    regs.Write(Register::kPaScWindowScissorBr, (8192U << 16U) | 8192U);

    DrawCallInfo fc_draw{};
    fc_draw.primitive_type = PrimitiveType::kRectangleList;
    fc_draw.index_source = IndexSource::kAutoIndex;
    fc_draw.index_count = 3U;
    gpu.OnDraw(fc_draw);

    // 1B: Normal 2x MSAA 3D scene draw (`surf=0x08C10460`, sc=8192x8192, vp=(560,-292,560,292)).
    constexpr std::uint32_t k_scene_vb = 0x00441000U;
    const std::array<V7, 3U> scene_tri = {{
        {-0.5F, 0.5F, 0.5F, 0.75F, 0.50F, 0.25F, 1.0F},
        {0.5F, 0.5F, 0.5F, 0.75F, 0.50F, 0.25F, 1.0F},
        {0.0F, -0.5F, 0.5F, 0.75F, 0.50F, 0.25F, 1.0F},
    }};
    auto* sc_dst = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_scene_vb));
    const auto* sc_src = reinterpret_cast<const std::uint32_t*>(scene_tri.data());
    for (std::size_t i = 0U; i < scene_tri.size() * 7U; ++i) {
      sc_dst[i] = GpuEndianSwap32(sc_src[i], Endian::k8in32);
    }
    regs.Write(Register::kSqFetchConstBase, k_scene_vb | 3U);
    regs.Write(static_cast<Register>(static_cast<std::uint32_t>(Register::kSqFetchConstBase) + 1U),
               static_cast<std::uint32_t>(Endian::k8in32) |
                   (static_cast<std::uint32_t>(scene_tri.size() * 7U) << 2U));

    regs.Write(Register::kRbSurfaceInfo, 0x08C10460U);  // pitch=1120, 2x MSAA
    dc.set_z_func(CompareFunction::kLessEqual);
    regs.Write(Register::kRbDepthControl, dc.raw);
    regs.Write(Register::kPaClVteCntl, 0x0000043FU);  // Full VTE scale/offset enabled

    DrawCallInfo scene_draw{};
    scene_draw.primitive_type = PrimitiveType::kTriangleList;
    scene_draw.index_source = IndexSource::kAutoIndex;
    scene_draw.index_count = 3U;
    gpu.OnDraw(scene_draw);

    const auto stats_after_scene = gpu.edram_manager()->Stats();
    CHECK(stats_after_scene.tier_escalations == 0U);
    CHECK(stats_after_scene.tier_b_passes == 0U);
    CHECK(stats_after_scene.tier_a_passes == 1U);
    CHECK(gpu.edram_manager()->LiveTierASurfaceHeight(0U, false, 1120U, MsaaSamples::k2X) == 584U);

    // 1C: Mid-pass 160x160 top-left portrait sub-viewport must NOT break the active pass or shrink
    //     the live 1120x584 surface height!
    regs.WriteFloat(Register::kPaClVportXScale, 80.0F);
    regs.WriteFloat(Register::kPaClVportXOffset, 80.0F);
    regs.WriteFloat(Register::kPaClVportYScale, -80.0F);
    regs.WriteFloat(Register::kPaClVportYOffset, 80.0F);
    gpu.OnDraw(scene_draw);
    gpu.FlushAndWaitForIdle();

    const auto stats_after_subvp = gpu.edram_manager()->Stats();
    CHECK(stats_after_subvp.tier_escalations == 0U);
    CHECK(stats_after_subvp.tier_b_passes == 0U);
    CHECK(stats_after_subvp.tier_a_passes == 1U);
    CHECK(gpu.edram_manager()->LiveTierASurfaceHeight(0U, false, 1120U, MsaaSamples::k2X) == 584U);
  }

  // --- Subtest 2: Bidirectional Tier-A <-> Tier-B 2x MSAA (7e3 & 8_8_8_8 + D24FS8 + stencil)
  //     per-sample round-trip integrity ---
  for (const ColorRenderTargetFormat rt_fmt :
       {ColorRenderTargetFormat::k_8_8_8_8, ColorRenderTargetFormat::k_2_10_10_10_FLOAT}) {
    constexpr std::uint32_t k_w = 80U;
    constexpr std::uint32_t k_h = 64U;
    regs.Reset();
    gpu.NotifyEdramFullClear();
    gpu.edram_manager()->ResetStats();
    REQUIRE(cvars.Set<std::string>("gpu.edram_mode", "auto",
                                   xello::base::CVarSource::kRuntimeOverride));

    RbSurfaceInfo si{};
    si.set_surface_pitch(k_w);
    si.set_msaa_samples(MsaaSamples::k2X);
    regs.Write(Register::kRbSurfaceInfo, si.raw);
    regs.Write(Register::kRbModeControl, static_cast<std::uint32_t>(EdramMode::kColorDepth));
    regs.Write(Register::kRbColorMask, 0x0000000FU);
    RbColorInfo ci0{};
    ci0.set_color_base(0U);
    ci0.set_color_format(rt_fmt);
    regs.Write(Register::kRbColorInfo, ci0.raw);
    regs.Write(Register::kRbBlendControl0, 0U);  // Opaque writes
    RbDepthInfo di{};
    di.set_depth_base(64U);
    di.set_depth_format(DepthRenderTargetFormat::kD24FS8);
    regs.Write(Register::kRbDepthInfo, di.raw);
    RbDepthControl dc{};
    dc.set_stencil_enable(true);
    dc.set_z_enable(true);
    dc.set_z_write_enable(true);
    dc.set_z_func(CompareFunction::kLess);
    dc.set_stencil_func(CompareFunction::kAlways);
    dc.set_stencil_fail(StencilOp::kKeep);
    dc.set_stencil_zpass(StencilOp::kReplace);
    dc.set_stencil_zfail(StencilOp::kKeep);
    regs.Write(Register::kRbDepthControl, dc.raw);
    RbStencilRefMask srm{};
    srm.set_stencil_ref(0x3CU);
    srm.set_stencil_mask(0xFFU);
    srm.set_stencil_write_mask(0xFFU);
    regs.Write(Register::kRbStencilRefMask, srm.raw);
    regs.Write(Register::kPaSuScModeCntl, 0U);
    regs.Write(Register::kPaClVteCntl, 0x0000043FU);
    regs.Write(Register::kPaClClipCntl, 0x00080000U);
    regs.WriteFloat(Register::kPaClVportXScale, 40.0F);
    regs.WriteFloat(Register::kPaClVportXOffset, 40.0F);
    regs.WriteFloat(Register::kPaClVportYScale, -32.0F);
    regs.WriteFloat(Register::kPaClVportYOffset, 32.0F);
    regs.WriteFloat(Register::kPaClVportZScale, 1.0F);
    regs.WriteFloat(Register::kPaClVportZOffset, 0.0F);
    regs.Write(Register::kPaScScreenScissorTl, 0U);
    regs.Write(Register::kPaScScreenScissorBr, (k_h << 16U) | k_w);
    regs.Write(Register::kPaScWindowScissorTl, 0U);
    regs.Write(Register::kPaScWindowScissorBr, (k_h << 16U) | k_w);

    ResolveInfo clr{};
    clr.copy_control.set_copy_command(CopyCommand::kNull);
    clr.copy_control.set_color_clear_enable(true);
    clr.copy_control.set_depth_clear_enable(true);
    clr.clear_color = 0U;
    clr.depth_clear_value.raw = 0xFFFFFF00U;  // Z=1.0, stencil=0
    clr.surface_info = si;
    clr.source_color_info = ci0;
    clr.source_depth_info = di;
    clr.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
    gpu.OnResolve(clr);

    const auto px_x = [](float px) { return (2.0F * px / 80.0F) - 1.0F; };
    const auto px_y = [](float py) { return 1.0F - (2.0F * py / 64.0F); };
    // With D3D9 pix_center=0 (+0.5 px offset), D3D9 x=40.0 maps to Metal window x=40.5, splitting
    // pixel x=40 cleanly between sample 1 (40.25) and sample 0 (40.75)!
    constexpr std::uint32_t k_sync_vb = 0x00442000U;
    const std::array<V7, 18U> quads = {{
        // Quad A [0..5]: D3D9 [8, 40.0] -> Metal [8.5, 40.5], Z=0.50, RED
        {px_x(8.0F), px_y(4.0F), 0.50F, 1.0F, 0.0F, 0.0F, 1.0F},
        {px_x(40.0F), px_y(4.0F), 0.50F, 1.0F, 0.0F, 0.0F, 1.0F},
        {px_x(8.0F), px_y(28.0F), 0.50F, 1.0F, 0.0F, 0.0F, 1.0F},
        {px_x(40.0F), px_y(4.0F), 0.50F, 1.0F, 0.0F, 0.0F, 1.0F},
        {px_x(40.0F), px_y(28.0F), 0.50F, 1.0F, 0.0F, 0.0F, 1.0F},
        {px_x(8.0F), px_y(28.0F), 0.50F, 1.0F, 0.0F, 0.0F, 1.0F},
        // Quad B [6..11]: D3D9 [40.0, 72] -> Metal [40.5, 72.5], Z=0.25, GREEN
        {px_x(40.0F), px_y(4.0F), 0.25F, 0.0F, 1.0F, 0.0F, 1.0F},
        {px_x(72.0F), px_y(4.0F), 0.25F, 0.0F, 1.0F, 0.0F, 1.0F},
        {px_x(40.0F), px_y(28.0F), 0.25F, 0.0F, 1.0F, 0.0F, 1.0F},
        {px_x(72.0F), px_y(4.0F), 0.25F, 0.0F, 1.0F, 0.0F, 1.0F},
        {px_x(72.0F), px_y(28.0F), 0.25F, 0.0F, 1.0F, 0.0F, 1.0F},
        {px_x(40.0F), px_y(28.0F), 0.25F, 0.0F, 1.0F, 0.0F, 1.0F},
        // Quad C [12..17]: D3D9 [8, 72] -> Metal [8.5, 72.5], Z=0.40, BLUE (64*24=1536 px *
        // 2x=3072)
        {px_x(8.0F), px_y(4.0F), 0.40F, 0.0F, 0.0F, 1.0F, 1.0F},
        {px_x(72.0F), px_y(4.0F), 0.40F, 0.0F, 0.0F, 1.0F, 1.0F},
        {px_x(8.0F), px_y(28.0F), 0.40F, 0.0F, 0.0F, 1.0F, 1.0F},
        {px_x(72.0F), px_y(4.0F), 0.40F, 0.0F, 0.0F, 1.0F, 1.0F},
        {px_x(72.0F), px_y(28.0F), 0.40F, 0.0F, 0.0F, 1.0F, 1.0F},
        {px_x(8.0F), px_y(28.0F), 0.40F, 0.0F, 0.0F, 1.0F, 1.0F},
    }};
    auto* v_dst = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_sync_vb));
    const auto* v_src = reinterpret_cast<const std::uint32_t*>(quads.data());
    for (std::size_t i = 0U; i < quads.size() * 7U; ++i) {
      v_dst[i] = GpuEndianSwap32(v_src[i], Endian::k8in32);
    }
    regs.Write(Register::kSqFetchConstBase, k_sync_vb | 3U);
    regs.Write(static_cast<Register>(static_cast<std::uint32_t>(Register::kSqFetchConstBase) + 1U),
               static_cast<std::uint32_t>(Endian::k8in32) |
                   (static_cast<std::uint32_t>(quads.size() * 7U) << 2U));

    // Step A: Draw Quad A on Tier-A 2x MSAA!
    DrawCallInfo d_a{.primitive_type = PrimitiveType::kTriangleList,
                     .index_source = IndexSource::kAutoIndex,
                     .index_count = 6U,
                     .base_vertex = 0};
    gpu.OnDraw(d_a);

    // Step B: Escalate to Tier-B ROV (`MaterializeTierASurfacesToRov` copies 2x MSAA color+D24FS8+
    // stencil into 10 MiB raw eDRAM) and draw Quad B!
    REQUIRE(cvars.Set<std::string>("gpu.edram_mode", "tier_b",
                                   xello::base::CVarSource::kRuntimeOverride));
    DrawCallInfo d_b = d_a;
    d_b.base_vertex = 6;
    gpu.OnDraw(d_b);

    // Step C: Force back to Tier-A (`UnpackRovToTierASurfaces` unpacks 2x MSAA color+D24FS8+stencil
    // per-sample via `edram_sync_rov_to_tier_a_*_msaa_fs`!) and draw Quad C with stencil == 0x3C!
    REQUIRE(cvars.Set<std::string>("gpu.edram_mode", "tier_a",
                                   xello::base::CVarSource::kRuntimeOverride));
    dc.set_stencil_func(CompareFunction::kEqual);
    dc.set_stencil_zpass(StencilOp::kKeep);
    regs.Write(Register::kRbDepthControl, dc.raw);
    DrawCallInfo d_c = d_a;
    d_c.base_vertex = 12;
    gpu.OnDraw(d_c);

    // Resolve averaged 2x MSAA to guest RAM and verify left=BLUE, right=GREEN, seam(40,16)=50/50!
    constexpr std::uint32_t k_sync_res = 0x00450000U;
    std::memset(mem.TranslatePhysical(k_sync_res), 0, 0x8000U);
    ResolveInfo res{};
    res.copy_control.set_copy_src_select(0U);
    res.copy_control.set_copy_sample_select(CopySampleSelect::kAverage2Samples01);
    res.copy_dest_base_phys = k_sync_res;
    res.copy_dest_pitch.set_copy_dest_pitch(k_w);
    res.copy_dest_pitch.set_copy_dest_height(k_h);
    res.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
    res.copy_dest_info.set_copy_dest_endian(Endian::kNone);
    res.surface_info = si;
    res.source_color_info = ci0;
    res.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
    gpu.OnResolve(res);
    gpu.FlushAndWaitForIdle();

    const auto ed_stats = gpu.edram_manager()->Stats();
    CHECK(ed_stats.tier_a_to_b_materializations >= 1U);
    CHECK(ed_stats.tier_b_to_a_unpacks >= 1U);

    const auto* out_u32 = reinterpret_cast<const std::uint32_t*>(mem.TranslatePhysical(k_sync_res));
    const auto read_rgba = [&](std::uint32_t x, std::uint32_t y) -> std::uint32_t {
      const std::uint32_t off = TiledOffset2D(x, y, xello::base::AlignUp(k_w, 32U), 4U);
      return out_u32[off >> 2U];
    };
    const std::uint32_t left_px = read_rgba(20U, 16U);
    const std::uint32_t right_px = read_rgba(60U, 16U);
    const std::uint32_t seam_px = read_rgba(40U, 16U);
    const std::uint32_t outside_px = read_rgba(2U, 16U);  // stencil == 0 -> Quad C rejected!
    INFO("fmt=" << static_cast<int>(rt_fmt) << " left=0x" << std::hex << left_px << " right=0x"
                << right_px << " seam=0x" << seam_px << " outside=0x" << outside_px);
    // Left (20, 16): BLUE (R=0, G=0, B=255)
    CHECK((left_px & 0xFFU) <= 2U);
    CHECK(((left_px >> 8U) & 0xFFU) <= 2U);
    CHECK(((left_px >> 16U) & 0xFFU) >= 250U);
    // Right (60, 16): GREEN preserved from Tier-B ROV Z=0.25 rejecting Tier-A Z=0.40!
    CHECK((right_px & 0xFFU) <= 2U);
    CHECK(((right_px >> 8U) & 0xFFU) >= 250U);
    CHECK(((right_px >> 16U) & 0xFFU) <= 2U);
    // Seam (40, 16): 1 sample GREEN + 1 sample BLUE -> (0, ~128, ~128)!
    CHECK((seam_px & 0xFFU) <= 2U);
    CHECK(((seam_px >> 8U) & 0xFFU) >= 120U);
    CHECK(((seam_px >> 8U) & 0xFFU) <= 135U);
    CHECK(((seam_px >> 16U) & 0xFFU) >= 120U);
    CHECK(((seam_px >> 16U) & 0xFFU) <= 135U);
    // Outside (2, 16): stencil was 0x00 != 0x3C -> untouched black!
    CHECK((outside_px & 0x00FFFFFFU) == 0U);
  }

  // --- Subtest 3: Live Metal 4.1 64-byte mixed-endian ZPD (Gears of War 2 / Viva Pinata) ---
  {
    REQUIRE(cvars.Set<std::string>("gpu.edram_mode", "tier_b",
                                   xello::base::CVarSource::kRuntimeOverride));
    constexpr std::uint32_t k_q_va = 0xA0460000U;
    constexpr std::uint32_t k_q_phys = 0x00460000U;
    for (std::uint32_t i = 0U; i < 16U; ++i) {
      mem.Write<std::uint32_t>(k_q_va + (i * 4U), 0xCAFE0000U | i);
    }
    mem.Write<std::uint32_t>(k_q_va + 0x10U, pm4_zpd_sentinel);  // BE 0xFFFFFEED
    mem.Write<std::uint32_t>(k_q_va + 0x14U, pm4_zpd_sentinel);  // BE 0xFFFFFEED

    RbDepthControl dc{};
    dc.set_z_enable(true);
    dc.set_z_write_enable(true);
    dc.set_z_func(CompareFunction::kAlways);
    regs.Write(Register::kRbDepthControl, dc.raw);
    regs.Write(Register::kRbSampleCountCtl, 1U);

    gpu.OnEventWriteZpd(0x15U, k_q_phys + 0x20U);  // START block (+0x20..+0x3F)
    DrawCallInfo q_draw{
        .primitive_type = PrimitiveType::kTriangleList,
        .index_source = IndexSource::kAutoIndex,
        .index_count = 6U,
        .base_vertex = 12};  // Quad C [8..72] x [4..28] = 64*24 = 1536 px * 2x = 3072
    gpu.OnDraw(q_draw);
    gpu.OnEventWriteZpd(0x15U, k_q_phys + 0x00U);  // END block (+0x00..+0x1F)
    regs.Write(Register::kRbSampleCountCtl, 0U);

    const std::uint32_t r10_be = mem.Read<std::uint32_t>(k_q_va + 0x10U);
    const std::uint32_t r9_be = mem.Read<std::uint32_t>(k_q_va + 0x14U);
    CHECK_FALSE((r10_be == pm4_zpd_sentinel && r9_be == pm4_zpd_sentinel));
    CHECK(mem.Read<std::uint32_t>(k_q_va + 0x00U) == 0U);
    const std::uint32_t end_a = std::byteswap(r10_be);
    const std::uint32_t end_b = std::byteswap(r9_be);
    const std::uint32_t start_a = std::byteswap(mem.Read<std::uint32_t>(k_q_va + 0x30U));
    const std::uint32_t start_b = std::byteswap(mem.Read<std::uint32_t>(k_q_va + 0x34U));
    const std::uint32_t passed_samples = (end_a + end_b) - (start_a + start_b);
    CHECK(passed_samples == 3072U);
  }

  gpu.Shutdown();
}

TEST_CASE("Sprint 10 GPU Tier-B: DetectXenos4xMsaaFastClear wrap guard & "
          "DetectXenosFullSurfaceOverwrite",
          "[gpu][metal4][rov][sprint10]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  const auto write_be_f32 = [&](std::uint32_t phys, float val) {
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &val, sizeof(bits));
    const std::uint32_t be = GpuEndianSwap32(bits, Endian::k8in32);
    std::memcpy(mem.TranslatePhysical(phys), &be, sizeof(be));
  };

  const auto write_vb_xy = [&](std::uint32_t vb_phys, std::uint32_t stride_dw,
                               std::span<const std::array<float, 2U>> pts) {
    for (std::size_t i = 0U; i < pts.size(); ++i) {
      write_be_f32(vb_phys + static_cast<std::uint32_t>(i * stride_dw) * 4U, pts[i][0]);
      write_be_f32(vb_phys + static_cast<std::uint32_t>(i * stride_dw + 1U) * 4U, pts[i][1]);
    }
  };

  const auto bind_vfc0 = [&](RegisterFile& r, std::uint32_t vb_phys, std::uint32_t size_dw) {
    VertexFetchConstant vfc{};
    vfc.words[0] = (vb_phys & ~3U) | 3U;
    vfc.words[1] = (static_cast<std::uint32_t>(Endian::k8in32) << 0U) | (size_dw << 2U);
    r.Write(static_cast<Register>(static_cast<std::uint32_t>(Register::kSqFetchConstBase) + 0U),
            vfc.words[0]);
    r.Write(static_cast<Register>(static_cast<std::uint32_t>(Register::kSqFetchConstBase) + 1U),
            vfc.words[1]);
  };

  const auto init_base_regs = [&](RegisterFile& r, std::uint32_t surf_raw, float xs, float ys,
                                  float xo, float yo, std::uint32_t vte_raw) {
    r.Reset();
    r.Write(Register::kRbModeControl, 0x00000004U);  // kColorDepth
    r.Write(Register::kRbSurfaceInfo, surf_raw);
    r.Write(Register::kRbColorMask, 0x0000FFFFU);
    r.Write(Register::kRbColorInfo, 0x00000000U);
    r.Write(Register::kRbDepthInfo, 0x000002D0U);      // base=720
    r.Write(Register::kRbBlendControl0, 0x00010001U);  // ONE/ZERO (blend disabled)
    r.Write(Register::kRbDepthControl, 0x00000000U);
    r.Write(Register::kRbColorControl, 0x00000000U);
    r.Write(Register::kPaSuScModeCntl, 0x00000000U);
    r.Write(Register::kPaClVteCntl, vte_raw);
    r.WriteFloat(Register::kPaClVportXScale, xs);
    r.WriteFloat(Register::kPaClVportXOffset, xo);
    r.WriteFloat(Register::kPaClVportYScale, ys);
    r.WriteFloat(Register::kPaClVportYOffset, yo);
    r.Write(Register::kPaScScreenScissorTl, 0x00000000U);
    r.Write(Register::kPaScScreenScissorBr, (8192U << 16U) | 8192U);
    r.Write(Register::kPaScWindowScissorTl, 0x00000000U);
    r.Write(Register::kPaScWindowScissorBr, (8192U << 16U) | 8192U);
  };

  // 1. DetectXenos4xMsaaFastClear tile_tracker fallback guard:
  //    A 1280x720 depth clear at base=720 MUST NOT be misclassified as kTo2x (which would require
  //    1440 tiles and wrap 720+1440=2160 > 2048 into RT0[0..111]!), even if tile 720 previously
  //    held a 2x-MSAA color or depth surface.
  {
    EdramTileTracker tracker;
    EdramPassDesc prev_2x{};
    prev_2x.color_targets[0] = MakeColorSurface(0U, 1120U, 584U, ColorRenderTargetFormat::k_8_8_8_8,
                                                MsaaSamples::k2X, /*cleared=*/true);
    prev_2x.depth_target = MakeDepthSurface(1022U, 1120U, 584U, DepthRenderTargetFormat::kD24FS8,
                                            MsaaSamples::k2X, /*cleared=*/true);
    tracker.CommitRenderPass(prev_2x, EdramTier::kTierA_NativeTBDR);

    RegisterFile depth_1280_regs;
    init_base_regs(depth_1280_regs, (2U << 16U) | 640U, 640.0F, -360.0F, 640.0F, 360.0F,
                   0x00000300U);
    depth_1280_regs.Write(Register::kRbModeControl, 0x00000005U);  // kDepthOnly
    depth_1280_regs.Write(Register::kRbDepthInfo, 720U);
    depth_1280_regs.Write(Register::kRbDepthControl, 0x00008777U);

    DrawCallInfo rect_draw{};
    rect_draw.primitive_type = PrimitiveType::kRectangleList;
    rect_draw.index_source = IndexSource::kAutoIndex;
    rect_draw.index_count = 3U;

    // Tile 720 is kColor32 (role mismatch) AND 720 + 1440 > 2048 (wrap guard) -> MUST be kTo1x!
    CHECK(DetectXenos4xMsaaFastClear(rect_draw, depth_1280_regs, 1280U, 720U, nullptr, &tracker) ==
          FastClearRemapMode::kTo1x);

    // Even if tile 720 is kDepthStencil 2x (from a smaller prior target), 720 + 1440 > 2048 ->
    // MUST still return kTo1x (never wrap modulo 2048)!
    EdramTileTracker wrap_tracker;
    EdramPassDesc prev_d_2x{};
    prev_d_2x.depth_target = MakeDepthSurface(720U, 1120U, 584U, DepthRenderTargetFormat::kD24FS8,
                                              MsaaSamples::k2X, /*cleared=*/true);
    wrap_tracker.CommitRenderPass(prev_d_2x, EdramTier::kTierA_NativeTBDR);
    CHECK(DetectXenos4xMsaaFastClear(rect_draw, depth_1280_regs, 1280U, 720U, nullptr,
                                     &wrap_tracker) == FastClearRemapMode::kTo1x);
  }

  // 2. DetectXenosFullSurfaceOverwrite: 4x-remapped non-80-multiple targets (768x768 pitch=800,
  //    1024x1024 pitch=1040) & 1120x584 kTo2x MUST classify as kScreenSpaceClear!
  {
    DrawCallInfo rect_draw{};
    rect_draw.primitive_type = PrimitiveType::kRectangleList;
    rect_draw.index_source = IndexSource::kAutoIndex;
    rect_draw.index_count = 3U;

    // 768x768 (pitch=800): 4x-remapped half-res rect (-0.5,-0.5)..(383.5,383.5).
    constexpr std::uint32_t k_vb_768 = 0x00310000U;
    const std::array<std::array<float, 2U>, 3U> v768 = {
        {{-0.5F, -0.5F}, {383.5F, -0.5F}, {383.5F, 383.5F}}};
    write_vb_xy(k_vb_768, 4U, v768);
    RegisterFile r768;
    init_base_regs(r768, (2U << 16U) | 400U, 384.0F, -384.0F, 384.0F, 384.0F, 0x00000300U);
    bind_vfc0(r768, k_vb_768, 12U);
    CHECK(DetectXenosFullSurfaceOverwrite(&rect_draw, r768, 1280U, 720U, MsaaSamples::k1X, 800U,
                                          720U, FastClearRemapMode::kTo1x, false, &mem, 0U, 4U,
                                          0U) == FullSurfaceOverwriteKind::kScreenSpaceClear);

    // 1024x1024 (pitch=1040): 4x-remapped half-res rect (-0.5,-0.5)..(511.5,511.5).
    constexpr std::uint32_t k_vb_1024 = 0x00310100U;
    const std::array<std::array<float, 2U>, 3U> v1024 = {
        {{-0.5F, -0.5F}, {511.5F, -0.5F}, {511.5F, 511.5F}}};
    write_vb_xy(k_vb_1024, 4U, v1024);
    RegisterFile r1024;
    init_base_regs(r1024, (2U << 16U) | 520U, 512.0F, -512.0F, 512.0F, 512.0F, 0x00000300U);
    bind_vfc0(r1024, k_vb_1024, 12U);
    CHECK(DetectXenosFullSurfaceOverwrite(&rect_draw, r1024, 1280U, 720U, MsaaSamples::k1X, 1040U,
                                          720U, FastClearRemapMode::kTo1x, false, &mem, 0U, 4U,
                                          0U) == FullSurfaceOverwriteKind::kScreenSpaceClear);

    // 1x-MSAA full-surface screen-space kRectangleList clear (1120x584) -> kScreenSpaceClear.
    constexpr std::uint32_t k_vb_1x_full = 0x00310200U;
    const std::array<std::array<float, 2U>, 3U> v1x_full = {
        {{-0.5F, -0.5F}, {1119.5F, -0.5F}, {1119.5F, 583.5F}}};
    write_vb_xy(k_vb_1x_full, 4U, v1x_full);
    RegisterFile r1x;
    init_base_regs(r1x, 1120U, 560.0F, -292.0F, 560.0F, 292.0F, 0x00000300U);
    bind_vfc0(r1x, k_vb_1x_full, 12U);
    CHECK(DetectXenosFullSurfaceOverwrite(&rect_draw, r1x, 1280U, 720U, MsaaSamples::k1X, 1120U,
                                          584U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                          0U) == FullSurfaceOverwriteKind::kScreenSpaceClear);

    // 1x-MSAA partial edge strip (0..1080 out of 1120) -> MUST be rejected (kNone)!
    constexpr std::uint32_t k_vb_1x_partial = 0x00310300U;
    const std::array<std::array<float, 2U>, 3U> v1x_part = {
        {{-0.5F, -0.5F}, {1079.5F, -0.5F}, {1079.5F, 583.5F}}};
    write_vb_xy(k_vb_1x_partial, 4U, v1x_part);
    bind_vfc0(r1x, k_vb_1x_partial, 12U);
    CHECK(DetectXenosFullSurfaceOverwrite(&rect_draw, r1x, 1280U, 720U, MsaaSamples::k1X, 1120U,
                                          584U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                          0U) == FullSurfaceOverwriteKind::kNone);
  }

  // 3. DetectXenosFullSurfaceOverwrite: Fullscreen opaque post-FX positive & negative guards.
  {
    RegisterFile r_post;
    init_base_regs(r_post, 1280U, 640.0F, -360.0F, 640.0F, 360.0F, 0x0000043FU);

    // 4-vertex NDC kTriangleStrip covering [-1, 1] x [-1, 1] -> kOpaqueFullscreenPostFx!
    constexpr std::uint32_t k_vb_strip = 0x00311000U;
    const std::array<std::array<float, 2U>, 4U> ndc_strip = {
        {{-1.0F, 1.0F}, {1.0F, 1.0F}, {-1.0F, -1.0F}, {1.0F, -1.0F}}};
    write_vb_xy(k_vb_strip, 4U, ndc_strip);
    bind_vfc0(r_post, k_vb_strip, 16U);
    DrawCallInfo strip_draw{};
    strip_draw.primitive_type = PrimitiveType::kTriangleStrip;
    strip_draw.index_source = IndexSource::kAutoIndex;
    strip_draw.index_count = 4U;
    CHECK(DetectXenosFullSurfaceOverwrite(&strip_draw, r_post, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                          720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                          0U) == FullSurfaceOverwriteKind::kOpaqueFullscreenPostFx);

    // 3-vertex oversized fullscreen triangle (-1,-1),(3,-1),(-1,3) -> kOpaqueFullscreenPostFx!
    constexpr std::uint32_t k_vb_tri = 0x00311100U;
    const std::array<std::array<float, 2U>, 3U> ndc_big_tri = {
        {{-1.0F, -1.0F}, {3.0F, -1.0F}, {-1.0F, 3.0F}}};
    write_vb_xy(k_vb_tri, 4U, ndc_big_tri);
    bind_vfc0(r_post, k_vb_tri, 12U);
    DrawCallInfo tri_draw{};
    tri_draw.primitive_type = PrimitiveType::kTriangleList;
    tri_draw.index_source = IndexSource::kAutoIndex;
    tri_draw.index_count = 3U;
    CHECK(DetectXenosFullSurfaceOverwrite(&tri_draw, r_post, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                          720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                          0U) == FullSurfaceOverwriteKind::kOpaqueFullscreenPostFx);

    // Half-screen 3-vertex triangle (-1,-1),(1,-1),(-1,1) -> MUST be rejected (kNone)!
    constexpr std::uint32_t k_vb_half = 0x00311200U;
    const std::array<std::array<float, 2U>, 3U> ndc_half_tri = {
        {{-1.0F, -1.0F}, {1.0F, -1.0F}, {-1.0F, 1.0F}}};
    write_vb_xy(k_vb_half, 4U, ndc_half_tri);
    bind_vfc0(r_post, k_vb_half, 12U);
    CHECK(DetectXenosFullSurfaceOverwrite(&tri_draw, r_post, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                          720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                          0U) == FullSurfaceOverwriteKind::kNone);

    // Bowtie degenerate 4-vertex strip (misses left edge midpoint) -> MUST be rejected (kNone)!
    constexpr std::uint32_t k_vb_bowtie = 0x00311300U;
    const std::array<std::array<float, 2U>, 4U> ndc_bowtie = {
        {{-1.0F, -1.0F}, {1.0F, 1.0F}, {1.0F, -1.0F}, {-1.0F, 1.0F}}};
    write_vb_xy(k_vb_bowtie, 4U, ndc_bowtie);
    bind_vfc0(r_post, k_vb_bowtie, 16U);
    CHECK(DetectXenosFullSurfaceOverwrite(&strip_draw, r_post, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                          720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                          0U) == FullSurfaceOverwriteKind::kNone);

    // HUD sub-quad [0, 0.5] x [0, 0.5] -> MUST be rejected (kNone)!
    constexpr std::uint32_t k_vb_hud = 0x00311400U;
    const std::array<std::array<float, 2U>, 4U> ndc_hud = {
        {{0.0F, 0.5F}, {0.5F, 0.5F}, {0.0F, 0.0F}, {0.5F, 0.0F}}};
    write_vb_xy(k_vb_hud, 4U, ndc_hud);
    bind_vfc0(r_post, k_vb_hud, 16U);
    CHECK(DetectXenosFullSurfaceOverwrite(&strip_draw, r_post, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                          720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                          0U) == FullSurfaceOverwriteKind::kNone);

    // Rebind valid fullscreen strip and test every negative state guard!
    bind_vfc0(r_post, k_vb_strip, 16U);

    // PS uses kill -> rejected.
    CHECK(DetectXenosFullSurfaceOverwrite(&strip_draw, r_post, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                          720U, FastClearRemapMode::kNone, /*ps_uses_kill=*/true,
                                          &mem, 0U, 4U, 0U) == FullSurfaceOverwriteKind::kNone);

    // Blend enabled -> rejected.
    r_post.Write(Register::kRbBlendControl0, 0x07060706U);
    CHECK(DetectXenosFullSurfaceOverwrite(&strip_draw, r_post, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                          720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                          0U) == FullSurfaceOverwriteKind::kNone);
    r_post.Write(Register::kRbBlendControl0, 0x00010001U);

    // Partial color write mask (RGB only = 0x7) -> rejected.
    r_post.Write(Register::kRbColorMask, 0x00000007U);
    CHECK(DetectXenosFullSurfaceOverwrite(&strip_draw, r_post, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                          720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                          0U) == FullSurfaceOverwriteKind::kNone);
    r_post.Write(Register::kRbColorMask, 0x0000FFFFU);

    // Alpha test enabled -> rejected.
    r_post.Write(Register::kRbColorControl, 0x00000008U);
    CHECK(DetectXenosFullSurfaceOverwrite(&strip_draw, r_post, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                          720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                          0U) == FullSurfaceOverwriteKind::kNone);
    r_post.Write(Register::kRbColorControl, 0x00000000U);

    // Depth active -> rejected for kOpaqueFullscreenPostFx.
    r_post.Write(Register::kRbDepthControl, 0x00000002U);
    CHECK(DetectXenosFullSurfaceOverwrite(&strip_draw, r_post, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                          720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                          0U) == FullSurfaceOverwriteKind::kNone);
    r_post.Write(Register::kRbDepthControl, 0x00000000U);

    // Partial scissor -> rejected.
    r_post.Write(Register::kPaScWindowScissorBr, (720U << 16U) | 1200U);
    CHECK(DetectXenosFullSurfaceOverwrite(&strip_draw, r_post, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                          720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                          0U) == FullSurfaceOverwriteKind::kNone);
    r_post.Write(Register::kPaScWindowScissorBr, (8192U << 16U) | 8192U);
  }
}

TEST_CASE("Sprint 10 GPU VBlank QoS 60 Hz pacing & ZPD zero-draw sync skip",
          "[gpu][metal4][rov][sprint10]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Live Metal 4.1 device unavailable in sandboxed ctest.");
  }

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  Metal4GraphicsConfig cfg{};
  cfg.default_width = 160U;
  cfg.default_height = 64U;
  cfg.enable_vblank_thread = true;
  cfg.vblank_interval_us = default_vblank_interval_us;
  cfg.start_command_processor_thread = false;
  cfg.enable_mmio_hooks = false;
  cfg.enable_readback_capture = false;
  cfg.enable_tier_b_rov = true;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&mem));

  // 1. Verify high-precision mach_wait_until + QOS_CLASS_USER_INTERACTIVE VBlank fires cleanly at
  //    ~60 Hz (not coalesced into ~150 ms XNU utility timer windows -> >= 6 ticks in 140 ms).
  const std::uint64_t v0 = gpu.vblank_count();
  std::this_thread::sleep_for(std::chrono::milliseconds(140));
  const std::uint64_t v1 = gpu.vblank_count();
  CHECK((v1 - v0) >= 6U);

  // 2. Verify OnEventWriteZpd skips redundant synchronous GPU drains when zero ZPD-counted draws
  //    ran since the last completed drain, while writing the exact LE 8-dword report + dirty page.
  constexpr std::uint32_t k_zpd_va = 0xA0480000U;
  constexpr std::uint32_t k_zpd_phys = 0x00480000U;
  mem.Write<std::uint32_t>(k_zpd_va + 0x10U, pm4_zpd_sentinel);
  mem.Write<std::uint32_t>(k_zpd_va + 0x14U, pm4_zpd_sentinel);

  gpu.OnEventWriteZpd(0x15U, k_zpd_phys);
  gpu.OnEventWriteZpd(0x15U, k_zpd_phys);

  const Metal4GraphicsStats stats = gpu.Stats();
  CHECK(stats.zpd_events_resolved >= 2U);
  CHECK(stats.zpd_zero_draw_skips >= 2U);
  CHECK(mem.Read<std::uint32_t>(k_zpd_va + 0x10U) == 0U);
  CHECK(mem.Read<std::uint32_t>(k_zpd_va + 0x14U) == 0U);

  // 3. Verify StopVBlankThread() joins promptly (<= 50 ms) thanks to <= 2 ms mach_wait_until
  // slices.
  const auto stop_t0 = std::chrono::steady_clock::now();
  gpu.Shutdown();
  const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - stop_t0)
                           .count();
  CHECK(stop_ms <= 50);
}

TEST_CASE(
    "Sprint #11: resolve pitch clamp, cross-role pending depth clear stencil preservation, and "
    "4x-MSAA 2x2 downsample",
    "[gpu][metal4][rov][edram]") {
  // 1. BuildColorResolveRequest & BuildDepthResolveRequest clamp rect_width to
  //    dest_pitch_pixels - dest_offset_x so wide screen scissors never overflow destination pitch.
  {
    ResolveInfo rinfo{};
    rinfo.surface_info.set_surface_pitch(1280U);
    rinfo.surface_info.set_msaa_samples(MsaaSamples::k1X);
    rinfo.copy_dest_base_phys = 0x00400000U;
    rinfo.copy_dest_pitch.set_copy_dest_pitch(640U);
    rinfo.copy_dest_pitch.set_copy_dest_height(360U);
    rinfo.copy_dest_pixel_offset = (160U & 0x1FFFU);  // dest_offset_x = 160
    rinfo.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = 1280U, .bottom = 360U};
    rinfo.screen_scissor = ScissorRect{.left = 0U, .top = 0U, .right = 8192U, .bottom = 8192U};

    const EdramColorResolveRequest creq =
        EdramManager::BuildColorResolveRequest(rinfo, 1280U, 720U);
    CHECK(creq.dest_offset_x == 160U);
    CHECK(creq.rect_width == 480U);  // Clamped to 640 - 160!

    const EdramDepthTransferRequest dreq =
        EdramManager::BuildDepthResolveRequest(rinfo, 1280U, 720U);
    CHECK(dreq.guest_offset_x == 160U);
    CHECK(dreq.rect_width == 480U);
  }

  if (!RequireLiveMetal4Device()) {
    return;
  }

  // 2. Live Apple M6 Metal 4.1 cross-role pending depth clear + color-aliased stencil pattern:
  //    - Depth resolve-clear of d(b=0, depth=0.0, stencil=0) queues pending_depth_clears[0].
  //    - Cross-role color draw binds c0(b=0, k_8_8_8_8, write_mask=1 [R = byte 0 = stencil!])
  //      and writes R = 0x40/255 (= 64) across [0..80, 0..32] (leaving depth bytes = 0x000000).
  //    - Subsequent geometry draw binds c0(b=64), d(a=1, b=0, stencil_func=EQUAL, ref=0x40):
  //      MUST NOT let stale pending_depth_clears[0] wipe out the written stencil byte 0x40!
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  Metal4GraphicsConfig cfg{};
  cfg.default_width = 160U;
  cfg.default_height = 64U;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_mmio_hooks = false;
  cfg.enable_readback_capture = false;
  cfg.enable_tier_b_rov = true;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&mem));

  auto& cvars = xello::base::CVarRegistry::Instance();
  const std::string saved_mode = cvars.Get<std::string>("gpu.edram_mode").value_or("auto");
  const auto restore_mode = [&]() {
    (void)cvars.Set<std::string>("gpu.edram_mode", saved_mode,
                                 xello::base::CVarSource::kRuntimeOverride);
  };
  REQUIRE(
      cvars.Set<std::string>("gpu.edram_mode", "auto", xello::base::CVarSource::kRuntimeOverride));

  // Raw XDK passthrough VS (fetches pos3 + col4 at vf0 stride=7) + PS (exports interp0 to oC0).
  constexpr std::array<std::uint32_t, 27U> k_xdk_pos_col_vs = {
      0x30052003U, 0x00001200U, 0xC4000000U, 0x00001005U, 0x00001200U, 0xC2000000U, 0x00001006U,
      0x10071200U, 0x22000000U, 0x30081000U, 0x00393A88U, 0x00000007U, 0x00080000U, 0x40263688U,
      0x00000300U, 0xC80F8000U, 0x00000000U, 0xE2000000U, 0xC80F803EU, 0x00000000U, 0xE2010100U,
      0xC8000000U, 0x00000000U, 0xE2000000U, 0x00000000U, 0x00000000U, 0x00000000U,
  };
  constexpr std::array<std::uint32_t, 9U> k_xdk_passthrough_ps = {
      0x00000000U, 0x1001C400U, 0x22000000U, 0xC80F8000U, 0x00000000U,
      0xE2000000U, 0x00000000U, 0x00000000U, 0x00000000U,
  };
  gpu.OnShaderLoad(ShaderType::kVertex, 0x71000U, k_xdk_pos_col_vs);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x72000U, k_xdk_passthrough_ps);

  struct V7 {
    float x, y, z, r, g, b, a;
  };
  RegisterFile& regs = gpu.command_processor()->register_file();
  regs.Reset();
  gpu.NotifyEdramFullClear();

  constexpr std::uint32_t k_w = 80U;
  constexpr std::uint32_t k_h = 32U;
  RbSurfaceInfo si{};
  si.set_surface_pitch(k_w);
  si.set_msaa_samples(MsaaSamples::k1X);
  regs.Write(Register::kRbSurfaceInfo, si.raw);
  regs.Write(Register::kRbModeControl, static_cast<std::uint32_t>(EdramMode::kColorDepth));
  regs.Write(Register::kPaScWindowScissorTl, 0U);
  regs.Write(Register::kPaScWindowScissorBr, (k_h << 16U) | k_w);
  regs.Write(Register::kPaScScreenScissorTl, 0U);
  regs.Write(Register::kPaScScreenScissorBr, (k_h << 16U) | k_w);
  regs.Write(Register::kPaClVteCntl, 0x0000043FU);
  regs.Write(Register::kPaClClipCntl, 0x00010000U);
  regs.Write(Register::kPaSuScModeCntl, 0x00000000U);
  regs.Write(Register::kPaClVportXScale, std::bit_cast<std::uint32_t>(40.0F));
  regs.Write(Register::kPaClVportXOffset, std::bit_cast<std::uint32_t>(40.0F));
  regs.Write(Register::kPaClVportYScale, std::bit_cast<std::uint32_t>(-16.0F));
  regs.Write(Register::kPaClVportYOffset, std::bit_cast<std::uint32_t>(16.0F));
  regs.Write(Register::kPaClVportZScale, std::bit_cast<std::uint32_t>(1.0F));
  regs.Write(Register::kPaClVportZOffset, std::bit_cast<std::uint32_t>(0.0F));

  RbColorInfo ci_alias{};
  ci_alias.set_color_base(0U);
  ci_alias.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  RbColorInfo ci_out{};
  ci_out.set_color_base(64U);
  ci_out.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  RbDepthInfo di0{};
  di0.set_depth_base(0U);
  di0.set_depth_format(DepthRenderTargetFormat::kD24S8);

  // Step A: Queue deferred depth clear of b=0 (depth=0.0, stencil=0) and color clear of b=64.
  ResolveInfo clr_d{};
  clr_d.copy_control.set_copy_command(CopyCommand::kNull);
  clr_d.copy_control.set_depth_clear_enable(true);
  clr_d.copy_control.set_color_clear_enable(true);
  clr_d.clear_color = 0xFF000000U;
  clr_d.depth_clear_value.raw = 0x00000000U;  // Z=0.0, stencil=0
  clr_d.surface_info = si;
  clr_d.source_color_info = ci_out;
  clr_d.source_depth_info = di0;
  clr_d.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
  gpu.OnResolve(clr_d);

  // Build two fullscreen quads:
  //   Quad 0 [0..5]: R = 64/255 (0x40 = stencil byte!), G=B=A=1.0 (masked out by wm=1!).
  //   Quad 1 [6..11]: Bright GREEN (0, 1, 0, 1) at Z=0.5 (passes Z >= 0.0 AND stencil == 0x40!).
  constexpr std::uint32_t k_vb_phys = 0x00460000U;
  const float r_stencil = 64.0F / 255.0F;
  const std::array<V7, 12U> verts = {{
      {-1.0F, 1.0F, 0.5F, r_stencil, 1.0F, 1.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, r_stencil, 1.0F, 1.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, r_stencil, 1.0F, 1.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, r_stencil, 1.0F, 1.0F, 1.0F},
      {1.0F, -1.0F, 0.5F, r_stencil, 1.0F, 1.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, r_stencil, 1.0F, 1.0F, 1.0F},
      {-1.0F, 1.0F, 0.5F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 0.0F, 1.0F, 0.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, -1.0F, 0.5F, 0.0F, 1.0F, 0.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 0.0F, 1.0F, 0.0F, 1.0F},
  }};
  auto* v_dst = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_vb_phys));
  const auto* v_src = reinterpret_cast<const std::uint32_t*>(verts.data());
  for (std::size_t i = 0U; i < verts.size() * 7U; ++i) {
    v_dst[i] = GpuEndianSwap32(v_src[i], Endian::k8in32);
  }
  regs.Write(Register::kSqFetchConstBase, k_vb_phys | 3U);
  regs.Write(static_cast<Register>(static_cast<std::uint32_t>(Register::kSqFetchConstBase) + 1U),
             static_cast<std::uint32_t>(Endian::k8in32) |
                 (static_cast<std::uint32_t>(verts.size() * 7U) << 2U));

  // Step B: Cross-role color draw to c0(b=0, wm=1) writing stencil=0x40 into cleared depth b=0.
  regs.Write(Register::kRbColorInfo, ci_alias.raw);
  regs.Write(Register::kRbColorMask, 0x00000001U);  // R channel ONLY (= D24S8 stencil byte 0)
  regs.Write(Register::kRbDepthControl, 0x00000000U);
  DrawCallInfo d_stencil{.primitive_type = PrimitiveType::kTriangleList,
                         .index_source = IndexSource::kAutoIndex,
                         .index_count = 6U,
                         .base_vertex = 0};
  gpu.OnDraw(d_stencil);

  // Step C: Geometry draw to c0(b=64) with d(a=1, b=0, z_func=GREATER, stencil_func=EQUAL 0x40).
  regs.Write(Register::kRbColorInfo, ci_out.raw);
  regs.Write(Register::kRbColorMask, 0x0000000FU);
  regs.Write(Register::kRbDepthInfo, di0.raw);
  RbDepthControl dc{};
  dc.set_z_enable(true);
  dc.set_z_write_enable(false);
  dc.set_z_func(CompareFunction::kGreater);  // 0.5 > 0.0 -> passes ONLY if depth bytes stayed 0!
  dc.set_stencil_enable(true);
  dc.set_stencil_func(CompareFunction::kEqual);  // passes ONLY if stencil byte == 0x40 survived!
  dc.set_stencil_fail(StencilOp::kKeep);
  dc.set_stencil_zpass(StencilOp::kKeep);
  dc.set_stencil_zfail(StencilOp::kKeep);
  regs.Write(Register::kRbDepthControl, dc.raw);
  RbStencilRefMask srm{};
  srm.set_stencil_ref(0x40U);
  srm.set_stencil_mask(0xFFU);
  srm.set_stencil_write_mask(0x00U);
  regs.Write(Register::kRbStencilRefMask, srm.raw);
  DrawCallInfo d_geom = d_stencil;
  d_geom.base_vertex = 6;
  gpu.OnDraw(d_geom);

  // Resolve c0(b=64) to guest RAM and verify GREEN (0, 255, 0, 255) rendered cleanly!
  constexpr std::uint32_t k_res_phys = 0x00470000U;
  std::memset(mem.TranslatePhysical(k_res_phys), 0, 0x8000U);
  ResolveInfo res{};
  res.copy_control.set_copy_src_select(0U);
  res.copy_dest_base_phys = k_res_phys;
  res.copy_dest_pitch.set_copy_dest_pitch(k_w);
  res.copy_dest_pitch.set_copy_dest_height(k_h);
  res.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
  res.copy_dest_info.set_copy_dest_endian(Endian::kNone);
  res.surface_info = si;
  res.source_color_info = ci_out;
  res.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
  gpu.OnResolve(res);
  gpu.FlushAndWaitForIdle();

  const auto* out_u32 = reinterpret_cast<const std::uint32_t*>(mem.TranslatePhysical(k_res_phys));
  const std::uint32_t off = TiledOffset2D(40U, 16U, xello::base::AlignUp(k_w, 32U), 4U);
  const std::uint32_t px = out_u32[off >> 2U];
  CHECK((px & 0xFFU) == 0U);
  CHECK(((px >> 8U) & 0xFFU) == 255U);
  CHECK(((px >> 16U) & 0xFFU) == 0U);
  CHECK(((px >> 24U) & 0xFFU) == 255U);

  gpu.Shutdown();
  restore_mode();
}

TEST_CASE("Sprint 13: Tier-A k_2_10_10_10 and k_2_10_10_10_AS_16_16_16_16 share one surface "
          "across pass split and reopen-for-resolve",
          "[gpu][metal4][edram][sprint13]") {
  // CPU-only invariant: canonical 32-bpp eDRAM aliases share identical FormatId() and tile count.
  EdramSurfaceDesc s_base{};
  s_base.active = true;
  s_base.edram_base = 0U;
  s_base.pitch_pixels = 80U;
  s_base.height_pixels = 32U;
  s_base.msaa_samples = MsaaSamples::k1X;
  s_base.color_format = ColorRenderTargetFormat::k_2_10_10_10;
  EdramSurfaceDesc s_as16 = s_base;
  s_as16.color_format = ColorRenderTargetFormat::k_2_10_10_10_AS_16_16_16_16;
  CHECK(s_base.FormatId() == s_as16.FormatId());
  CHECK(s_base.TileCount() == s_as16.TileCount());

  if (!RequireLiveMetal4Device()) {
    SKIP("Live Metal 4.1 device unavailable in sandboxed ctest.");
  }

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  RegisterEdramModeCVar();
  auto& cvars = xello::base::CVarRegistry::Instance();
  const auto prev_mode = cvars.Get<std::string>("gpu.edram_mode").value_or("auto");
  const auto restore_mode = [&]() {
    (void)cvars.Set<std::string>("gpu.edram_mode", prev_mode,
                                 xello::base::CVarSource::kRuntimeOverride);
  };
  REQUIRE(
      cvars.Set<std::string>("gpu.edram_mode", "auto", xello::base::CVarSource::kRuntimeOverride));

  Metal4GraphicsConfig cfg{};
  cfg.default_width = 160U;
  cfg.default_height = 64U;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_mmio_hooks = false;
  cfg.enable_readback_capture = false;
  cfg.enable_tier_b_rov = true;
  cfg.edram_config.prefer_memoryless_transient = false;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&mem));

  constexpr std::array<std::uint32_t, 27U> k_xdk_pos_col_vs = {
      0x30052003U, 0x00001200U, 0xC4000000U, 0x00001005U, 0x00001200U, 0xC2000000U, 0x00001006U,
      0x10071200U, 0x22000000U, 0x30081000U, 0x00393A88U, 0x00000007U, 0x00080000U, 0x40263688U,
      0x00000300U, 0xC80F8000U, 0x00000000U, 0xE2000000U, 0xC80F803EU, 0x00000000U, 0xE2010100U,
      0xC8000000U, 0x00000000U, 0xE2000000U, 0x00000000U, 0x00000000U, 0x00000000U,
  };
  constexpr std::array<std::uint32_t, 9U> k_xdk_passthrough_ps = {
      0x00000000U, 0x1001C400U, 0x22000000U, 0xC80F8000U, 0x00000000U,
      0xE2000000U, 0x00000000U, 0x00000000U, 0x00000000U,
  };
  gpu.OnShaderLoad(ShaderType::kVertex, 0x73000U, k_xdk_pos_col_vs);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x74000U, k_xdk_passthrough_ps);

  struct V7 {
    float x, y, z, r, g, b, a;
  };
  RegisterFile& regs = gpu.command_processor()->register_file();
  regs.Reset();
  gpu.NotifyEdramFullClear();

  constexpr std::uint32_t k_w = 80U;
  constexpr std::uint32_t k_h = 32U;
  RbSurfaceInfo si{};
  si.set_surface_pitch(k_w);
  si.set_msaa_samples(MsaaSamples::k1X);
  regs.Write(Register::kRbSurfaceInfo, si.raw);
  regs.Write(Register::kRbModeControl, static_cast<std::uint32_t>(EdramMode::kColorDepth));
  regs.Write(Register::kRbColorMask, 0x0000000FU);
  regs.Write(Register::kRbDepthControl, 0x00000000U);
  regs.Write(Register::kPaScWindowScissorTl, 0U);
  regs.Write(Register::kPaScWindowScissorBr, (k_h << 16U) | k_w);
  regs.Write(Register::kPaScScreenScissorTl, 0U);
  regs.Write(Register::kPaScScreenScissorBr, (k_h << 16U) | k_w);
  regs.Write(Register::kPaClVteCntl, 0x0000043FU);
  regs.Write(Register::kPaClClipCntl, 0x00010000U);
  regs.Write(Register::kPaSuScModeCntl, 0x00000000U);
  regs.Write(Register::kPaClVportXScale, std::bit_cast<std::uint32_t>(40.0F));
  regs.Write(Register::kPaClVportXOffset, std::bit_cast<std::uint32_t>(40.0F));
  regs.Write(Register::kPaClVportYScale, std::bit_cast<std::uint32_t>(-16.0F));
  regs.Write(Register::kPaClVportYOffset, std::bit_cast<std::uint32_t>(16.0F));
  regs.Write(Register::kPaClVportZScale, std::bit_cast<std::uint32_t>(1.0F));
  regs.Write(Register::kPaClVportZOffset, std::bit_cast<std::uint32_t>(0.0F));

  RbColorInfo ci_base{};
  ci_base.set_color_base(0U);
  ci_base.set_color_format(ColorRenderTargetFormat::k_2_10_10_10);
  RbColorInfo ci_as16{};
  ci_as16.set_color_base(0U);
  ci_as16.set_color_format(ColorRenderTargetFormat::k_2_10_10_10_AS_16_16_16_16);

  // Quad 0 [0..5]: Fullscreen RED (1, 0, 0, 1).
  // Quad 1 [6..11]: Right-half GREEN (0, 1, 0, 1).
  constexpr std::uint32_t k_vb_phys = 0x00480000U;
  const std::array<V7, 12U> verts = {{
      {-1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F},
      {1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F},
      {0.0F, 1.0F, 0.5F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 0.0F, 1.0F, 0.0F, 1.0F},
      {0.0F, -1.0F, 0.5F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, -1.0F, 0.5F, 0.0F, 1.0F, 0.0F, 1.0F},
      {0.0F, -1.0F, 0.5F, 0.0F, 1.0F, 0.0F, 1.0F},
  }};
  auto* v_dst = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_vb_phys));
  const auto* v_src = reinterpret_cast<const std::uint32_t*>(verts.data());
  for (std::size_t i = 0U; i < verts.size() * 7U; ++i) {
    v_dst[i] = GpuEndianSwap32(v_src[i], Endian::k8in32);
  }
  regs.Write(Register::kSqFetchConstBase, k_vb_phys | 3U);
  regs.Write(static_cast<Register>(static_cast<std::uint32_t>(Register::kSqFetchConstBase) + 1U),
             static_cast<std::uint32_t>(Endian::k8in32) |
                 (static_cast<std::uint32_t>(verts.size() * 7U) << 2U));

  // Clear c0(base=0) before drawing.
  ResolveInfo clr{};
  clr.copy_control.set_copy_command(CopyCommand::kNull);
  clr.copy_control.set_color_clear_enable(true);
  clr.clear_color = 0x00000000U;
  clr.surface_info = si;
  clr.source_color_info = ci_base;
  clr.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
  gpu.OnResolve(clr);

  // Pass 1: Draw fullscreen RED with k_2_10_10_10.
  regs.Write(Register::kRbColorInfo, ci_base.raw);
  DrawCallInfo d0{.primitive_type = PrimitiveType::kTriangleList,
                  .index_source = IndexSource::kAutoIndex,
                  .index_count = 6U,
                  .base_vertex = 0};
  gpu.OnDraw(d0);

  // Pass 2: Overlay right-half GREEN with k_2_10_10_10_AS_16_16_16_16 (Fable II UI pattern).
  regs.Write(Register::kRbColorInfo, ci_as16.raw);
  DrawCallInfo d1 = d0;
  d1.base_vertex = 6;
  gpu.OnDraw(d1);

  // Force encoder close so OnResolve exercises ReopenTierARenderEncoderForResolveLocked with
  // source_color_info.color_format() == k_2_10_10_10!
  gpu.OnFlushPendingWork();

  constexpr std::uint32_t k_res_phys = 0x00490000U;
  std::memset(mem.TranslatePhysical(k_res_phys), 0, 0x8000U);
  ResolveInfo res{};
  res.copy_control.set_copy_src_select(0U);
  res.copy_dest_base_phys = k_res_phys;
  res.copy_dest_pitch.set_copy_dest_pitch(k_w);
  res.copy_dest_pitch.set_copy_dest_height(k_h);
  res.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
  res.copy_dest_info.set_copy_dest_endian(Endian::kNone);
  res.surface_info = si;
  res.source_color_info = ci_base;
  res.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
  gpu.OnResolve(res);
  gpu.FlushAndWaitForIdle();

  const auto* out_u32 = reinterpret_cast<const std::uint32_t*>(mem.TranslatePhysical(k_res_phys));
  const std::uint32_t pitch_aligned = xello::base::AlignUp(k_w, 32U);
  const std::uint32_t px_left = out_u32[TiledOffset2D(16U, 16U, pitch_aligned, 4U) >> 2U];
  const std::uint32_t px_right = out_u32[TiledOffset2D(60U, 16U, pitch_aligned, 4U) >> 2U];

  // Left half retains Pass 1 RED (k_2_10_10_10), right half shows Pass 2 GREEN
  // (k_2_10_10_10_AS_16_16_16_16), both stayed in Tier-A with zero ROV escalations!
  CHECK((px_left & 0xFFU) >= 250U);
  CHECK(((px_left >> 8U) & 0xFFU) <= 5U);
  CHECK(((px_left >> 16U) & 0xFFU) <= 5U);

  CHECK((px_right & 0xFFU) <= 5U);
  CHECK(((px_right >> 8U) & 0xFFU) >= 250U);
  CHECK(((px_right >> 16U) & 0xFFU) <= 5U);
  CHECK(gpu.Stats().tier_b_passes == 0U);

  gpu.Shutdown();
  restore_mode();
}

TEST_CASE("Sprint 14 P1-GPU-11: ROV NormalizeRovPolyOffset applies 1/16 PA_SU slope scale",
          "[gpu][metal4][rov][edram][p1_gpu_11]") {
  // 1. Disabled -> all flags/scales/offsets are zero.
  {
    EdramRovDepthState d{};
    d.poly_offset_front_scale = 32.0F;
    d.poly_offset_front_offset = -0.002F;
    const EdramRovNormalizedPolyOffset po = NormalizeRovPolyOffset(d);
    CHECK(po.depth_flags == 0U);
    CHECK(po.scale == 0.0F);
    CHECK(po.offset == 0.0F);
    CHECK(po.back_packed_half2 == 0U);
  }

  // 2. Front-only: raw Xenos PA_SU_POLY_OFFSET_FRONT_SCALE = 32.0 -> 32 / 16 = 2.0 (matching
  //    Tier-A ComputeTierADepthBias and avoiding 16x over-bias in edram_rov_om.metal).
  {
    EdramRovDepthState d{};
    d.poly_offset_front_enable = true;
    d.poly_offset_front_scale = 32.0F;
    d.poly_offset_front_offset = -0.0005F;
    const EdramRovNormalizedPolyOffset po = NormalizeRovPolyOffset(d);
    CHECK(po.depth_flags == shaders::k_edram_rov_depth_flag_poly_offset_front_enable);
    CHECK(po.scale == Catch::Approx(2.0F));
    CHECK(po.offset == Catch::Approx(-0.0005F));
    CHECK(po.back_packed_half2 == 0U);
  }

  // 3. Back-only: uses back scale (divided by 16) and back offset.
  {
    EdramRovDepthState d{};
    d.poly_offset_back_enable = true;
    d.poly_offset_back_scale = -16.0F;
    d.poly_offset_back_offset = 0.001F;
    const EdramRovNormalizedPolyOffset po = NormalizeRovPolyOffset(d);
    CHECK(po.depth_flags == shaders::k_edram_rov_depth_flag_poly_offset_back_enable);
    CHECK(po.scale == Catch::Approx(-1.0F));
    CHECK(po.offset == Catch::Approx(0.001F));
  }

  // 4. Separate front & back: packs normalized back scale (divided by 16) + offset into half2.
  {
    EdramRovDepthState d{};
    d.poly_offset_front_enable = true;
    d.poly_offset_back_enable = true;
    d.poly_offset_separate_back = true;
    d.poly_offset_front_scale = 16.0F;
    d.poly_offset_front_offset = 0.002F;
    d.poly_offset_back_scale = -48.0F;
    d.poly_offset_back_offset = -0.004F;
    const EdramRovNormalizedPolyOffset po = NormalizeRovPolyOffset(d);
    CHECK(po.depth_flags == (shaders::k_edram_rov_depth_flag_poly_offset_front_enable |
                             shaders::k_edram_rov_depth_flag_poly_offset_back_enable |
                             shaders::k_edram_rov_depth_flag_poly_offset_separate_back));
    CHECK(po.scale == Catch::Approx(1.0F));
    CHECK(po.offset == Catch::Approx(0.002F));
    const auto back_scale_h =
        std::bit_cast<_Float16>(static_cast<std::uint16_t>(po.back_packed_half2 & 0xFFFFU));
    const auto back_offset_h = std::bit_cast<_Float16>(
        static_cast<std::uint16_t>((po.back_packed_half2 >> 16U) & 0xFFFFU));
    CHECK(static_cast<float>(back_scale_h) == Catch::Approx(-3.0F));
    CHECK(static_cast<float>(back_offset_h) == Catch::Approx(-0.004F).margin(1e-4F));
  }

  // 5. Non-finite NaN/Inf sanitization.
  {
    EdramRovDepthState d{};
    d.poly_offset_front_enable = true;
    d.poly_offset_front_scale = std::numeric_limits<float>::quiet_NaN();
    d.poly_offset_front_offset = std::numeric_limits<float>::infinity();
    const EdramRovNormalizedPolyOffset po = NormalizeRovPolyOffset(d);
    CHECK(po.scale == 0.0F);
    CHECK(po.offset == 0.0F);
  }
}

TEST_CASE("Sprint 14 Wave 2: Per-reason escalation_reason_counts and tight sync_tile bounds",
          "[gpu][metal4][rov][edram][sprint14]") {
  EdramTierPolicy policy;

  // Helper: clean 160x32 (2x2 = 4 tiles) color surface.
  const auto make_c = [](std::uint32_t base, std::uint32_t w, std::uint32_t h,
                         ColorRenderTargetFormat fmt, bool cleared,
                         MsaaSamples msaa = MsaaSamples::k1X) {
    return EdramSurfaceDesc{
        .active = true,
        .is_depth = false,
        .cleared_before_load = cleared,
        .edram_base = base,
        .pitch_pixels = w,
        .height_pixels = h,
        .msaa_samples = msaa,
        .color_format = fmt,
    };
  };
  const auto make_d = [](std::uint32_t base, std::uint32_t w, std::uint32_t h, bool cleared,
                         MsaaSamples msaa = MsaaSamples::k1X) {
    return EdramSurfaceDesc{
        .active = true,
        .is_depth = true,
        .cleared_before_load = cleared,
        .edram_base = base,
        .pitch_pixels = w,
        .height_pixels = h,
        .msaa_samples = msaa,
        .depth_format = DepthRenderTargetFormat::kD24FS8,
    };
  };

  // Seed Tier-A surface at tiles [320, 324).
  EdramPassDesc seed{};
  seed.color_targets[0] = make_c(320U, 160U, 32U, ColorRenderTargetFormat::k_8_8_8_8, true);
  const EdramTierDecision d_seed = policy.BeginRenderPass(seed, EdramModeOverride::kAuto);
  REQUIRE(d_seed.selected_tier == EdramTier::kTierA_NativeTBDR);
  for (std::uint32_t b = 0U; b < edram_escalation_reason_bit_count; ++b) {
    CHECK(policy.Stats().escalation_reason_counts[b] == 0U);
  }

  // 1. ColorDepthTileOverlap (bit 0) + DepthColumnSwapAlias (bit 4) + tight [320, 324) sync range!
  EdramPassDesc p_cd{};
  p_cd.depth_target = make_d(320U, 160U, 32U, false);
  const EdramTierDecision d_cd = policy.BeginRenderPass(p_cd, EdramModeOverride::kAuto);
  CHECK(d_cd.selected_tier == EdramTier::kTierB_BitExactROV);
  CHECK(d_cd.transition == EdramTierTransition::kMaterializeTierAToTierB);
  CHECK(d_cd.sync_tile_begin == 320U);
  CHECK(d_cd.sync_tile_end == 324U);
  CHECK(d_cd.sync_tile_count == 4U);

  // Clean matching depth pass de-escalates back to Tier-A with tight [320, 324) unpack range!
  const EdramTierDecision d_back = policy.BeginRenderPass(p_cd, EdramModeOverride::kAuto);
  CHECK(d_back.selected_tier == EdramTier::kTierA_NativeTBDR);
  CHECK(d_back.transition == EdramTierTransition::kUnpackTierBToTierA);
  CHECK(d_back.sync_tile_begin == 320U);
  CHECK(d_back.sync_tile_end == 324U);
  CHECK(d_back.sync_tile_count == 4U);

  // 2. FormatReinterpretation (bit 1) + PitchMismatch (bit 2).
  policy.NotifyFullClear();
  (void)policy.BeginRenderPass(seed, EdramModeOverride::kAuto);
  EdramPassDesc p_fmt_pitch{};
  p_fmt_pitch.color_targets[0] =
      make_c(320U, 320U, 32U, ColorRenderTargetFormat::k_8_8_8_8_GAMMA, false);
  CHECK(policy.BeginRenderPass(p_fmt_pitch, EdramModeOverride::kAuto).selected_tier ==
        EdramTier::kTierB_BitExactROV);

  // 3. MidTileAlias (bit 3).
  policy.NotifyFullClear();
  EdramPassDesc p_mid{};
  p_mid.color_targets[0] = make_c(0U, 160U, 32U, ColorRenderTargetFormat::k_8_8_8_8, true);
  p_mid.color_targets[0].subtile_offset_x = 12U;
  CHECK(policy.BeginRenderPass(p_mid, EdramModeOverride::kAuto).selected_tier ==
        EdramTier::kTierB_BitExactROV);

  // 4. ForcedByProfile (bit 5) via mode_override = kTierB.
  policy.NotifyFullClear();
  CHECK(policy.BeginRenderPass(seed, EdramModeOverride::kTierB).selected_tier ==
        EdramTier::kTierB_BitExactROV);

  // 5. OverlappingMrtTiles (bit 6).
  policy.NotifyFullClear();
  EdramPassDesc p_mrt{};
  p_mrt.color_targets[0] = make_c(0U, 160U, 32U, ColorRenderTargetFormat::k_8_8_8_8, true);
  p_mrt.color_targets[1] = make_c(2U, 160U, 32U, ColorRenderTargetFormat::k_8_8_8_8, true);
  CHECK(policy.BeginRenderPass(p_mrt, EdramModeOverride::kAuto).selected_tier ==
        EdramTier::kTierB_BitExactROV);

  // 6. Exact20e4Equality (bit 7), CrossStripPartialClear (bit 8), DualSourceMrtConflict (bit 9).
  policy.NotifyFullClear();
  EdramPassDesc p_flags = seed;
  p_flags.requires_exact_20e4_equality = true;
  p_flags.has_predicated_cross_strip_partial_clear = true;
  p_flags.has_dual_source_mrt_conflict = true;
  CHECK(policy.BeginRenderPass(p_flags, EdramModeOverride::kAuto).selected_tier ==
        EdramTier::kTierB_BitExactROV);

  // Forced Tier-A override on an escalating pass must NOT increment Tier-B reason counts!
  const EdramTierPolicyStats before_forced_a = policy.Stats();
  CHECK(policy.BeginRenderPass(p_flags, EdramModeOverride::kTierA).selected_tier ==
        EdramTier::kTierA_NativeTBDR);
  const EdramTierPolicyStats after_forced_a = policy.Stats();
  CHECK(after_forced_a.escalation_reason_counts == before_forced_a.escalation_reason_counts);

  // Verify every single one of the 10 reason bits recorded exactly 1 hit!
  for (std::uint32_t bit = 0U; bit < edram_escalation_reason_bit_count; ++bit) {
    INFO("bit=" << bit << " (" << EdramEscalationReasonBitName(bit) << ")");
    CHECK(after_forced_a.escalation_reason_counts[bit] == 1U);
  }
}

TEST_CASE("Sprint 14 Wave 2: DetectXenosFullSurfaceOverwrite z_func==kAlways, multi-RT, "
          "RECTLIST/FAN and negative guards",
          "[gpu][metal4][rov][edram][sprint14]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  const auto write_vb_xy = [&](std::uint32_t vb_phys, std::uint32_t stride_dw,
                               std::span<const std::array<float, 2U>> pts) {
    for (std::size_t i = 0U; i < pts.size(); ++i) {
      const std::uint32_t x_be =
          GpuEndianSwap32(std::bit_cast<std::uint32_t>(pts[i][0]), Endian::k8in32);
      const std::uint32_t y_be =
          GpuEndianSwap32(std::bit_cast<std::uint32_t>(pts[i][1]), Endian::k8in32);
      std::memcpy(mem.TranslatePhysical(vb_phys + static_cast<std::uint32_t>(i * stride_dw) * 4U),
                  &x_be, sizeof(x_be));
      std::memcpy(
          mem.TranslatePhysical(vb_phys + static_cast<std::uint32_t>(i * stride_dw + 1U) * 4U),
          &y_be, sizeof(y_be));
    }
  };
  const auto bind_vfc0 = [&](RegisterFile& r, std::uint32_t vb_phys, std::uint32_t size_dw) {
    VertexFetchConstant vfc{};
    vfc.words[0] = (vb_phys & ~3U) | 3U;
    vfc.words[1] = (static_cast<std::uint32_t>(Endian::k8in32) << 0U) | (size_dw << 2U);
    r.Write(Register::kSqFetchConstBase, vfc.words[0]);
    r.Write(static_cast<Register>(static_cast<std::uint32_t>(Register::kSqFetchConstBase) + 1U),
            vfc.words[1]);
  };
  const auto init_ndc_regs = [&](RegisterFile& r) {
    r.Reset();
    r.Write(Register::kRbModeControl, static_cast<std::uint32_t>(EdramMode::kColorDepth));
    r.Write(Register::kRbSurfaceInfo, 1280U);
    r.Write(Register::kRbColorMask, 0x0000000FU);
    r.Write(Register::kRbColorInfo, 0U);
    r.Write(Register::kRbDepthInfo, 720U);
    r.Write(Register::kRbBlendControl0, 0x00010001U);
    r.Write(Register::kRbDepthControl, 0U);
    r.Write(Register::kRbColorControl, 0U);
    r.Write(Register::kPaSuScModeCntl, 0U);
    r.Write(Register::kPaClVteCntl, 0x0000043FU);
    r.WriteFloat(Register::kPaClVportXScale, 640.0F);
    r.WriteFloat(Register::kPaClVportXOffset, 640.0F);
    r.WriteFloat(Register::kPaClVportYScale, -360.0F);
    r.WriteFloat(Register::kPaClVportYOffset, 360.0F);
    r.Write(Register::kPaScScreenScissorTl, 0U);
    r.Write(Register::kPaScScreenScissorBr, (720U << 16U) | 1280U);
    r.Write(Register::kPaScWindowScissorTl, 0U);
    r.Write(Register::kPaScWindowScissorBr, (720U << 16U) | 1280U);
  };

  constexpr std::uint32_t k_vb_strip = 0x00330000U;
  const std::array<std::array<float, 2U>, 4U> ndc_strip = {
      {{-1.0F, 1.0F}, {1.0F, 1.0F}, {-1.0F, -1.0F}, {1.0F, -1.0F}}};
  write_vb_xy(k_vb_strip, 4U, ndc_strip);

  DrawCallInfo strip_draw{};
  strip_draw.primitive_type = PrimitiveType::kTriangleStrip;
  strip_draw.index_source = IndexSource::kAutoIndex;
  strip_draw.index_count = 4U;

  RegisterFile regs;
  init_ndc_regs(regs);
  bind_vfc0(regs, k_vb_strip, 16U);

  // 1. z_enable=1 + z_func=kAlways + z_write_enable=1 (fullscreen color+depth clear) -> allowed!
  RbDepthControl dc{};
  dc.set_z_enable(true);
  dc.set_z_write_enable(true);
  dc.set_z_func(CompareFunction::kAlways);
  regs.Write(Register::kRbDepthControl, dc.raw);
  CHECK(DetectXenosFullSurfaceOverwrite(&strip_draw, regs, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                        720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                        0U) == FullSurfaceOverwriteKind::kOpaqueFullscreenPostFx);

  // 2. z_enable=1 + z_func=kAlways + z_write_enable=0 (opaque post-FX with Z always pass) -> ok!
  dc.set_z_write_enable(false);
  regs.Write(Register::kRbDepthControl, dc.raw);
  CHECK(DetectXenosFullSurfaceOverwrite(&strip_draw, regs, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                        720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                        0U) == FullSurfaceOverwriteKind::kOpaqueFullscreenPostFx);

  // 3. Negative guard: z_func != kAlways (kLess / kLessEqual) MUST return kNone!
  dc.set_z_func(CompareFunction::kLessEqual);
  dc.set_z_write_enable(true);
  regs.Write(Register::kRbDepthControl, dc.raw);
  CHECK(DetectXenosFullSurfaceOverwrite(&strip_draw, regs, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                        720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                        0U) == FullSurfaceOverwriteKind::kNone);

  // 4. Depth-only fullscreen NDC clear (kDepthOnly, z_func=kAlways, stencil=kAlways+kReplace 0xFF).
  regs.Write(Register::kRbModeControl, static_cast<std::uint32_t>(EdramMode::kDepthOnly));
  regs.Write(Register::kRbColorMask, 0U);
  dc.set_z_func(CompareFunction::kAlways);
  dc.set_stencil_enable(true);
  dc.set_stencil_func(CompareFunction::kAlways);
  dc.set_stencil_zpass(StencilOp::kReplace);
  regs.Write(Register::kRbDepthControl, dc.raw);
  RbStencilRefMask srm{};
  srm.set_stencil_mask(0xFFU);
  srm.set_stencil_write_mask(0xFFU);
  regs.Write(Register::kRbStencilRefMask, srm.raw);
  CHECK(DetectXenosFullSurfaceOverwrite(&strip_draw, regs, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                        720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                        0U) == FullSurfaceOverwriteKind::kOpaqueFullscreenPostFx);

  // Negative guard: stencil_func != kAlways (kEqual) -> kNone!
  dc.set_stencil_func(CompareFunction::kEqual);
  regs.Write(Register::kRbDepthControl, dc.raw);
  CHECK(DetectXenosFullSurfaceOverwrite(&strip_draw, regs, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                        720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                        0U) == FullSurfaceOverwriteKind::kNone);

  // 5. Multi-RT opaque full writes (RT1-only and RT0..RT2) + negative guards on RT1 blend/mask.
  init_ndc_regs(regs);
  bind_vfc0(regs, k_vb_strip, 16U);
  regs.Write(Register::kRbColorMask, 0x000000F0U);  // RT1 only, opaque
  CHECK(DetectXenosFullSurfaceOverwrite(&strip_draw, regs, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                        720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                        0U) == FullSurfaceOverwriteKind::kOpaqueFullscreenPostFx);
  regs.Write(Register::kRbColorMask, 0x00000FFFU);  // RT0+RT1+RT2 all opaque
  CHECK(DetectXenosFullSurfaceOverwrite(&strip_draw, regs, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                        720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                        0U) == FullSurfaceOverwriteKind::kOpaqueFullscreenPostFx);
  // RT1 blended -> MUST reject!
  regs.Write(Register::kRbBlendControl1, 0x07060706U);
  CHECK(DetectXenosFullSurfaceOverwrite(&strip_draw, regs, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                        720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                        0U) == FullSurfaceOverwriteKind::kNone);
  regs.Write(Register::kRbBlendControl1, 0U);
  // RT1 partial mask (0x7) -> MUST reject!
  regs.Write(Register::kRbColorMask, 0x0000007FU);
  CHECK(DetectXenosFullSurfaceOverwrite(&strip_draw, regs, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                        720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                        0U) == FullSurfaceOverwriteKind::kNone);

  // 6. NDC 3-vertex kRectangleList and 4-vertex kTriangleFan -> kOpaqueFullscreenPostFx;
  //    partial NDC kRectangleList -> kNone!
  init_ndc_regs(regs);
  constexpr std::uint32_t k_vb_rect = 0x00330100U;
  const std::array<std::array<float, 2U>, 3U> ndc_rect = {
      {{-1.0F, 1.0F}, {1.0F, 1.0F}, {1.0F, -1.0F}}};
  write_vb_xy(k_vb_rect, 4U, ndc_rect);
  bind_vfc0(regs, k_vb_rect, 12U);
  DrawCallInfo rect_draw{};
  rect_draw.primitive_type = PrimitiveType::kRectangleList;
  rect_draw.index_source = IndexSource::kAutoIndex;
  rect_draw.index_count = 3U;
  CHECK(DetectXenosFullSurfaceOverwrite(&rect_draw, regs, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                        720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                        0U) == FullSurfaceOverwriteKind::kOpaqueFullscreenPostFx);

  constexpr std::uint32_t k_vb_rect_part = 0x00330180U;
  const std::array<std::array<float, 2U>, 3U> ndc_rect_part = {
      {{-1.0F, 1.0F}, {0.5F, 1.0F}, {0.5F, -1.0F}}};
  write_vb_xy(k_vb_rect_part, 4U, ndc_rect_part);
  bind_vfc0(regs, k_vb_rect_part, 12U);
  CHECK(DetectXenosFullSurfaceOverwrite(&rect_draw, regs, 1280U, 720U, MsaaSamples::k1X, 1280U,
                                        720U, FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                        0U) == FullSurfaceOverwriteKind::kNone);

  constexpr std::uint32_t k_vb_fan = 0x00330200U;
  const std::array<std::array<float, 2U>, 4U> ndc_fan = {
      {{-1.0F, 1.0F}, {1.0F, 1.0F}, {1.0F, -1.0F}, {-1.0F, -1.0F}}};
  write_vb_xy(k_vb_fan, 4U, ndc_fan);
  bind_vfc0(regs, k_vb_fan, 16U);
  DrawCallInfo fan_draw{};
  fan_draw.primitive_type = PrimitiveType::kTriangleFan;
  fan_draw.index_source = IndexSource::kAutoIndex;
  fan_draw.index_count = 4U;
  CHECK(DetectXenosFullSurfaceOverwrite(&fan_draw, regs, 1280U, 720U, MsaaSamples::k1X, 1280U, 720U,
                                        FastClearRemapMode::kNone, false, &mem, 0U, 4U,
                                        0U) == FullSurfaceOverwriteKind::kOpaqueFullscreenPostFx);
}

TEST_CASE("Sprint 14 Wave 2: Live MSAA auto de-escalation, fused unpack, disjoint skip & ROV "
          "pass counters",
          "[gpu][metal4][rov][edram][sprint14]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Live Metal 4.1 device unavailable in sandboxed ctest.");
  }

  auto& cvars = xello::base::CVarRegistry::Instance();
  RegisterEdramModeCVar();
  const auto saved_mode = cvars.Get<std::string>("gpu.edram_mode").value_or("auto");
  const auto restore_mode = [&]() {
    (void)cvars.Set<std::string>("gpu.edram_mode", saved_mode,
                                 xello::base::CVarSource::kRuntimeOverride);
  };
  REQUIRE(
      cvars.Set<std::string>("gpu.edram_mode", "auto", xello::base::CVarSource::kRuntimeOverride));

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(nullptr));
  Metal4BarrierTracker tracker;
  EdramRovEngine rov;
  REQUIRE(rov.Initialize(ctx, tracker, EdramRovConfig{.enable_cpu_readback = false}, nullptr));
  EdramManager mgr;
  REQUIRE(mgr.Initialize(&ctx, nullptr));
  mgr.AttachRovEngine(&rov, &tracker);

  // 1. Verify EdramRovEngine tracks imageblock_cached_passes vs direct_rov_passes.
  REQUIRE(ctx.BeginFrame());
  tracker.BeginCommandBuffer();
  {
    EdramRovDrawRequest ib_req{};
    ib_req.surface_width = 80U;
    ib_req.surface_height = 32U;
    ib_req.msaa_samples = MsaaSamples::k1X;
    ib_req.execution_mode = EdramRovExecutionMode::kImageblockCached;
    ib_req.rt[0].active = true;
    ib_req.rt[0].edram_base = 0U;
    REQUIRE(rov.BeginRovRenderPass(ib_req));
    rov.EndRovRenderPass();

    EdramRovDrawRequest dir_req = ib_req;
    dir_req.execution_mode = EdramRovExecutionMode::kDirectRov;
    REQUIRE(rov.BeginRovRenderPass(dir_req));
    rov.EndRovRenderPass();

    const EdramRovStats rstats = rov.Stats();
    CHECK(rstats.passes_begun == 2U);
    CHECK(rstats.imageblock_cached_passes == 1U);
    CHECK(rstats.direct_rov_passes == 1U);
  }

  // 2. Verify 2x MSAA retention vs cleared auto de-escalation & fused unpack:
  //    Pass A (Tier-A 2x MSAA, Color@0 + Depth@64)
  //    Pass B (forced Tier-B 2x MSAA, Color@0 + Depth@64 -> materializes to Tier-B)
  //    Pass C1 (non-cleared 2x MSAA in auto mode -> stays on Tier-B ROV, preventing ping-pong
  //             unpack/materialize thrashing and cross-sample-count partial-strip aliasing!)
  //    Pass C2 (explicit force_tier_a=true 2x MSAA -> executes fused color+depth MSAA unpack!)
  //    Pass D (forced Tier-B 2x MSAA) -> Pass E (cleared 2x MSAA -> immediate Tier-A, kNone!)
  mgr.ResetTileTracker();
  mgr.ResetStats();
  EdramRenderPassRequest msaa_req{};
  msaa_req.width = 80U;
  msaa_req.height = 32U;
  msaa_req.msaa_samples = MsaaSamples::k2X;
  msaa_req.transient_color = false;
  msaa_req.transient_depth = false;
  msaa_req.enable_depth_stencil = true;
  msaa_req.clear_color[0] = true;
  msaa_req.clear_depth = true;
  msaa_req.clear_stencil = true;
  msaa_req.pass_desc.color_targets[0] = EdramSurfaceDesc{
      .active = true,
      .is_depth = false,
      .cleared_before_load = true,
      .edram_base = 0U,
      .pitch_pixels = 80U,
      .height_pixels = 32U,
      .msaa_samples = MsaaSamples::k2X,
      .color_format = ColorRenderTargetFormat::k_8_8_8_8,
  };
  msaa_req.pass_desc.depth_target = EdramSurfaceDesc{
      .active = true,
      .is_depth = true,
      .cleared_before_load = true,
      .edram_base = 64U,
      .pitch_pixels = 80U,
      .height_pixels = 32U,
      .msaa_samples = MsaaSamples::k2X,
      .depth_format = DepthRenderTargetFormat::kD24FS8,
  };
  EdramActivePassInfo info_a{};
  REQUIRE(mgr.PrepareRenderPass(msaa_req, &info_a));
  CHECK(info_a.executed_tier == EdramTier::kTierA_NativeTBDR);

  // Add a disjoint Tier-A 1x surface at tiles 512..515 and verify a Tier-B pass on 0..67 does NOT
  // needlessly materialize the disjoint surface when raw_edram_cpu_ptr() == nullptr!
  EdramRenderPassRequest disjoint_req{};
  disjoint_req.width = 80U;
  disjoint_req.height = 32U;
  disjoint_req.msaa_samples = MsaaSamples::k1X;
  disjoint_req.transient_color = false;
  disjoint_req.enable_depth_stencil = false;
  disjoint_req.clear_color[0] = true;
  disjoint_req.pass_desc.color_targets[0] = EdramSurfaceDesc{
      .active = true,
      .is_depth = false,
      .cleared_before_load = true,
      .edram_base = 512U,
      .pitch_pixels = 80U,
      .height_pixels = 32U,
      .msaa_samples = MsaaSamples::k1X,
      .color_format = ColorRenderTargetFormat::k_8_8_8_8,
  };
  EdramActivePassInfo info_disjoint{};
  REQUIRE(mgr.PrepareRenderPass(disjoint_req, &info_disjoint));
  CHECK(info_disjoint.executed_tier == EdramTier::kTierA_NativeTBDR);

  EdramRenderPassRequest msaa_tier_b = msaa_req;
  msaa_tier_b.clear_color[0] = false;
  msaa_tier_b.clear_depth = false;
  msaa_tier_b.clear_stencil = false;
  msaa_tier_b.pass_desc.color_targets[0].cleared_before_load = false;
  msaa_tier_b.pass_desc.depth_target.cleared_before_load = false;
  msaa_tier_b.force_tier_b = true;
  EdramActivePassInfo info_b{};
  REQUIRE(mgr.PrepareRenderPass(msaa_tier_b, &info_b));
  CHECK(info_b.executed_tier == EdramTier::kTierB_BitExactROV);
  CHECK(info_b.tier_transition == EdramTierTransition::kMaterializeTierAToTierB);
  // Disjoint Tier-A surface at base=512 must STILL be resident on Tier-A!
  CHECK(mgr.LiveTierASurfaceHeight(512U, false, 80U, MsaaSamples::k1X) == 32U);

  // Non-cleared 2x MSAA pass with live Tier-B tiles retains Tier-B ROV in auto mode (0 ping-pong),
  // while explicit force_tier_a=true cleanly exercises the fused RT0+Depth MSAA unpack!
  EdramRenderPassRequest msaa_resume = msaa_tier_b;
  msaa_resume.force_tier_b = false;
  CHECK(mgr.PredictRenderPassTier(msaa_resume.pass_desc, MsaaSamples::k2X) ==
        EdramTier::kTierB_BitExactROV);
  EdramActivePassInfo info_retain{};
  REQUIRE(mgr.PrepareRenderPass(msaa_resume, &info_retain));
  CHECK(info_retain.executed_tier == EdramTier::kTierB_BitExactROV);

  msaa_resume.force_tier_a = true;
  EdramActivePassInfo info_c{};
  REQUIRE(mgr.PrepareRenderPass(msaa_resume, &info_c));
  CHECK(info_c.executed_tier == EdramTier::kTierA_NativeTBDR);
  CHECK(info_c.tier_transition == EdramTierTransition::kUnpackTierBToTierA);
  CHECK(mgr.Stats().tier_b_to_a_unpacks >= 1U);

  // Escalate once more, then bind a CLEARED 2x MSAA pass -> MUST go straight to Tier-A with kNone!
  REQUIRE(mgr.PrepareRenderPass(msaa_tier_b, &info_b));
  CHECK(info_b.executed_tier == EdramTier::kTierB_BitExactROV);
  const std::uint64_t unpacks_before_clear = mgr.Stats().tier_b_to_a_unpacks;
  CHECK(mgr.PredictRenderPassTier(msaa_req.pass_desc, MsaaSamples::k2X) ==
        EdramTier::kTierA_NativeTBDR);
  EdramActivePassInfo info_cleared{};
  REQUIRE(mgr.PrepareRenderPass(msaa_req, &info_cleared));
  CHECK(info_cleared.executed_tier == EdramTier::kTierA_NativeTBDR);
  CHECK(info_cleared.tier_transition == EdramTierTransition::kNone);
  CHECK(mgr.Stats().tier_b_to_a_unpacks == unpacks_before_clear);

  tracker.EndCommandBuffer();
  const std::uint64_t fence = ctx.EndAndCommitFrame();
  REQUIRE(ctx.WaitForFence(fence, 5000U));

  mgr.Shutdown();
  rov.Shutdown();
  ctx.Shutdown();

  // 3. End-to-end live pixel verification of tight sync_tile_begin..sync_tile_end partial row-band
  //    Tier-B -> Tier-A unpack (both 1x compute+blit y_offset and 2x MSAA MTLLoadActionLoad
  //    scissor-clipped unpack preserve untouched Tier-A rows while unpacking only dirty rows!).
  for (const MsaaSamples msaa : {MsaaSamples::k1X, MsaaSamples::k2X}) {
    xello::memory::Memory mem;
    REQUIRE(mem.Initialize());

    constexpr std::uint32_t k_w = 80U;
    const std::uint32_t k_h = (msaa == MsaaSamples::k1X) ? 64U : 32U;
    const std::uint32_t k_half_h = k_h / 2U;

    Metal4GraphicsConfig cfg{};
    cfg.default_width = k_w;
    cfg.default_height = k_h;
    cfg.enable_vblank_thread = false;
    cfg.start_command_processor_thread = false;
    cfg.enable_mmio_hooks = false;
    cfg.enable_readback_capture = false;
    cfg.enable_tier_b_rov = true;

    Metal4GraphicsSystem gpu(cfg);
    REQUIRE(gpu.Initialize(&mem));
    REQUIRE(cvars.Set<std::string>("gpu.edram_mode", "auto",
                                   xello::base::CVarSource::kRuntimeOverride));

    // Use Metal4GraphicsSystem + EdramManager directly for pixel-exact partial row-band sync
    // verification across both 1x (compute+blit y_offset) and 2x MSAA (MTLLoadActionLoad)!
    auto* gctx = gpu.context();
    auto* gbt = gpu.barrier_tracker();
    auto* gmgr = gpu.edram_manager();
    REQUIRE(gctx != nullptr);
    REQUIRE(gbt != nullptr);
    REQUIRE(gmgr != nullptr);

    // Step A: Clear full 80 x k_h (tiles 0..3) to RED on Tier-A so RED is physically stored in
    // the persistent Tier-A MTLTexture!
    gpu.NotifyEdramFullClear();
    gmgr->ResetStats();
    RbSurfaceInfo si{};
    si.set_surface_pitch(k_w);
    si.set_msaa_samples(msaa);
    RbColorInfo ci_top{};
    ci_top.set_color_base(0U);
    ci_top.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);

    ResolveInfo clr_red{};
    clr_red.copy_control.set_copy_command(CopyCommand::kNull);
    clr_red.copy_control.set_color_clear_enable(true);
    clr_red.clear_color = 0xFF0000FFU;  // R=255, G=0, B=0, A=255
    clr_red.surface_info = si;
    clr_red.source_color_info = ci_top;
    clr_red.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
    gpu.OnResolve(clr_red);

    // Resolve once (triggers Tier-A render pass with MTLLoadActionClear=RED on tiles 0..3!).
    constexpr std::uint32_t k_res_tmp = 0x00480000U;
    ResolveInfo res_full{};
    res_full.copy_control.set_copy_src_select(0U);
    res_full.copy_control.set_copy_sample_select((msaa == MsaaSamples::k2X)
                                                     ? CopySampleSelect::kAverage2Samples01
                                                     : CopySampleSelect::kSample0);
    res_full.copy_dest_base_phys = k_res_tmp;
    res_full.copy_dest_pitch.set_copy_dest_pitch(k_w);
    res_full.copy_dest_pitch.set_copy_dest_height(k_h);
    res_full.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
    res_full.copy_dest_info.set_copy_dest_endian(Endian::kNone);
    res_full.surface_info = si;
    res_full.source_color_info = ci_top;
    res_full.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
    gpu.OnResolve(res_full);
    gpu.FlushAndWaitForIdle();

    // Step B: Overwrite ONLY bottom half (tiles 2..3 = rows [k_half_h, k_h)) in Tier-B ROV with
    // GREEN, leaving tiles 0..1 resident on Tier-A!
    REQUIRE(gctx->BeginFrame());
    gbt->BeginCommandBuffer();
    EdramRenderPassRequest bot_green{};
    bot_green.width = k_w;
    bot_green.height = k_half_h;
    bot_green.msaa_samples = msaa;
    bot_green.transient_color = false;
    bot_green.enable_depth_stencil = false;
    bot_green.force_tier_b = true;
    bot_green.clear_color[0] = true;
    bot_green.clear_color_values[0] = {0.0F, 1.0F, 0.0F, 1.0F};
    bot_green.pass_desc.color_targets[0] = EdramSurfaceDesc{
        .active = true,
        .is_depth = false,
        .cleared_before_load = true,
        .edram_base = 2U,
        .pitch_pixels = k_w,
        .height_pixels = k_half_h,
        .msaa_samples = msaa,
        .color_format = ColorRenderTargetFormat::k_8_8_8_8,
    };
    EdramActivePassInfo step_b{};
    REQUIRE(gmgr->PrepareRenderPass(bot_green, &step_b));
    REQUIRE(step_b.executed_tier == EdramTier::kTierB_BitExactROV);

    // Step C: Resume full 80 x k_h on Tier-A (1x auto, 2x force_tier_a, NOT cleared):
    //   tiles 0..1 are Tier-A (RED), tiles 2..3 are Tier-B (GREEN) -> sync_tile_count == 2!
    //   UnpackRovToTierASurfaces unpacks ONLY rows [k_half_h, k_h) via y_offset!
    EdramRenderPassRequest resume_full{};
    resume_full.width = k_w;
    resume_full.height = k_h;
    resume_full.msaa_samples = msaa;
    resume_full.transient_color = false;
    resume_full.enable_depth_stencil = false;
    resume_full.force_tier_a = (msaa != MsaaSamples::k1X);
    resume_full.clear_color[0] = false;
    resume_full.pass_desc.color_targets[0] = EdramSurfaceDesc{
        .active = true,
        .is_depth = false,
        .cleared_before_load = false,
        .edram_base = 0U,
        .pitch_pixels = k_w,
        .height_pixels = k_h,
        .msaa_samples = msaa,
        .color_format = ColorRenderTargetFormat::k_8_8_8_8,
    };
    EdramActivePassInfo step_c{};
    REQUIRE(gmgr->PrepareRenderPass(resume_full, &step_c));
    CHECK(step_c.executed_tier == EdramTier::kTierA_NativeTBDR);
    CHECK(step_c.tier_transition == EdramTierTransition::kUnpackTierBToTierA);
    CHECK(step_c.sync_tile_count == 2U);
    gbt->EndCommandBuffer();
    const std::uint64_t f_c = gctx->EndAndCommitFrame();
    REQUIRE(gctx->WaitForFence(f_c, 5000U));

    // Resolve full 80 x k_h from Tier-A to guest RAM and verify top=RED, bottom=GREEN!
    constexpr std::uint32_t k_res_out = 0x00490000U;
    std::memset(mem.TranslatePhysical(k_res_out), 0, 0x8000U);
    res_full.copy_dest_base_phys = k_res_out;
    gpu.OnResolve(res_full);
    gpu.FlushAndWaitForIdle();

    const auto* out_u32 = reinterpret_cast<const std::uint32_t*>(mem.TranslatePhysical(k_res_out));
    const std::uint32_t pitch_aligned = xello::base::AlignUp(k_w, 32U);
    const std::uint32_t top_px =
        out_u32[TiledOffset2D(40U, k_half_h / 2U, pitch_aligned, 4U) >> 2U];
    const std::uint32_t bot_px =
        out_u32[TiledOffset2D(40U, k_half_h + (k_half_h / 2U), pitch_aligned, 4U) >> 2U];
    INFO("msaa=" << static_cast<int>(msaa) << " top=0x" << std::hex << top_px << " bot=0x"
                 << bot_px);
    // Top half preserved RED (255, 0, 0) untouched on Tier-A!
    CHECK((top_px & 0xFFU) >= 250U);
    CHECK(((top_px >> 8U) & 0xFFU) <= 5U);
    CHECK(((top_px >> 16U) & 0xFFU) <= 5U);
    // Bottom half unpacked GREEN (0, 255, 0) cleanly from Tier-B via y_offset!
    CHECK((bot_px & 0xFFU) <= 5U);
    CHECK(((bot_px >> 8U) & 0xFFU) >= 250U);
    CHECK(((bot_px >> 16U) & 0xFFU) <= 5U);

    gpu.Shutdown();
  }
  restore_mode();
}

namespace testing {
[[nodiscard]] FullSurfaceOverwriteKind DetectXenosFullSurfaceOverwriteWithMask(
    const DrawCallInfo* info, const RegisterFile& regs, std::uint32_t rt_width,
    std::uint32_t rt_height, MsaaSamples eff_msaa, std::uint32_t eff_pitch_px,
    std::uint32_t eff_edram_h, FastClearRemapMode fast_clear_remap, bool ps_uses_kill,
    const xello::memory::Memory* memory, std::uint32_t vfetch_slot,
    std::uint32_t vfetch_stride_dwords, std::uint32_t vfetch_offset_dwords,
    std::uint8_t active_color_mask) noexcept;
}  // namespace testing

TEST_CASE("Sprint 15: RenderPassContinuation, ROV in-pass span aliasing, MSAA retention & "
          "fullscreen overwrite",
          "[gpu][metal4][edram][rov][sprint15]") {
  // 1. Pure-C++ CanContinueActiveRenderPass matrix (Tier-A + Attachmentless Tier-B ROV).
  {
    RenderPassContinuationState active{};
    active.active_pass_is_rov = false;
    active.active_pass_depth_active = true;
    active.active_sample_count = 1U;
    active.active_color_mask = 0x1U;
    active.active_pitch_px = 1280U;
    active.active_edram_height = 720U;
    active.active_canvas_width = 1280U;
    active.active_canvas_height = 720U;
    active.active_color_bases[0] = 0U;
    active.active_color_formats[0] = ColorRenderTargetFormat::k_8_8_8_8;
    active.active_depth_base = 1000U;
    active.active_depth_format = DepthRenderTargetFormat::kD24FS8;

    RenderPassContinuationRequest req{};
    req.has_active_ps = true;
    req.depth_active = true;
    req.req_samples = 1U;
    req.color_mask = 0x1U;
    req.eff_pitch_px = 1280U;
    req.eff_edram_height = 720U;
    req.color_bases[0] = 0U;
    req.color_formats[0] = ColorRenderTargetFormat::k_8_8_8_8;
    req.depth_base = 1000U;
    req.depth_format = DepthRenderTargetFormat::kD24FS8;

    CHECK(CanContinueActiveRenderPass(active, req));

    // Tier-A depth_active: true -> false keeps open encoder + depth attachment alive!
    RenderPassContinuationRequest no_depth = req;
    no_depth.depth_active = false;
    CHECK(CanContinueActiveRenderPass(active, no_depth));

    // Tier-A color_mask == 0 mid-color-pass (Z/stencil-only draw) keeps open color pass alive!
    RenderPassContinuationRequest z_only = req;
    z_only.color_mask = 0U;
    CHECK(CanContinueActiveRenderPass(active, z_only));

    // Z/stencil-only draw without an active PS must break so depth-only pipeline has no color RTs.
    RenderPassContinuationRequest z_only_no_ps = z_only;
    z_only_no_ps.has_active_ps = false;
    CHECK_FALSE(CanContinueActiveRenderPass(active, z_only_no_ps));

    // Cross-role depth alias against a bound color base must break for Tier-B ROV escalation.
    RenderPassContinuationRequest z_only_alias = z_only;
    z_only_alias.depth_base = 0U;
    CHECK_FALSE(CanContinueActiveRenderPass(active, z_only_alias));

    // Tier-A depth_active: false -> true MUST break to attach depth texture.
    RenderPassContinuationState active_no_depth = active;
    active_no_depth.active_pass_depth_active = false;
    CHECK_FALSE(CanContinueActiveRenderPass(active_no_depth, req));

    // Tier-A color_mask: 0 -> non-zero MUST break to attach color texture.
    RenderPassContinuationState active_depth_only = active;
    active_depth_only.active_color_mask = 0U;
    CHECK_FALSE(CanContinueActiveRenderPass(active_depth_only, req));

    // Dual-source MRT conflict breaks cleanly.
    RenderPassContinuationRequest dual_conflict = req;
    dual_conflict.dual_source_mrt_conflict = true;
    CHECK_FALSE(CanContinueActiveRenderPass(active, dual_conflict));

    // Attachmentless Tier-B ROV continuation across depth_active, color_mask, bases, formats &
    // pitch changes within the open ROV canvas!
    RenderPassContinuationState rov_active = active;
    rov_active.active_pass_is_rov = true;
    rov_active.active_sample_count = 2U;

    RenderPassContinuationRequest rov_req = req;
    rov_req.req_samples = 2U;
    rov_req.depth_active = false;
    rov_req.color_mask = 0x3U;
    rov_req.color_bases[0] = 128U;
    rov_req.color_bases[1] = 384U;
    rov_req.color_formats[0] = ColorRenderTargetFormat::k_16_16_16_16_FLOAT;
    rov_req.color_formats[1] = ColorRenderTargetFormat::k_2_10_10_10_FLOAT;
    rov_req.depth_base = 800U;
    rov_req.eff_pitch_px = 640U;
    rov_req.eff_edram_height = 480U;
    CHECK(CanContinueActiveRenderPass(rov_active, rov_req));

    // Sample count mismatch breaks ROV encoder.
    RenderPassContinuationRequest rov_bad_msaa = rov_req;
    rov_bad_msaa.req_samples = 1U;
    CHECK_FALSE(CanContinueActiveRenderPass(rov_active, rov_bad_msaa));

    // Canvas overflow breaks ROV encoder when the clamped pass canvas must grow, while an
    // unclamped pitch/height that maps to the already-active clamped canvas continues cleanly.
    RenderPassContinuationRequest rov_overflow = rov_req;
    rov_overflow.eff_pitch_px = 1360U;
    CHECK_FALSE(CanContinueActiveRenderPass(rov_active, rov_overflow));
    RenderPassContinuationRequest rov_clamped_fit = rov_overflow;
    rov_clamped_fit.req_canvas_width = 1280U;
    rov_clamped_fit.req_canvas_height = 720U;
    CHECK(CanContinueActiveRenderPass(rov_active, rov_clamped_fit));

    // Fast-clear remap, pending clear conflict, overlapping live Tier-A, CRIT-03 layout alias,
    // and explicit kTierA override all break the ROV encoder cleanly.
    RenderPassContinuationRequest rov_fcr = rov_req;
    rov_fcr.is_fast_clear_remap = true;
    CHECK_FALSE(CanContinueActiveRenderPass(rov_active, rov_fcr));

    RenderPassContinuationRequest rov_clear = rov_req;
    rov_clear.has_pending_clear_conflict = true;
    CHECK_FALSE(CanContinueActiveRenderPass(rov_active, rov_clear));

    RenderPassContinuationRequest rov_tier_a_ovl = rov_req;
    rov_tier_a_ovl.has_overlapping_live_tier_a = true;
    CHECK_FALSE(CanContinueActiveRenderPass(rov_active, rov_tier_a_ovl));

    RenderPassContinuationRequest rov_alias = rov_req;
    rov_alias.has_rov_in_pass_layout_alias = true;
    CHECK_FALSE(CanContinueActiveRenderPass(rov_active, rov_alias));

    RenderPassContinuationRequest rov_force_a = rov_req;
    rov_force_a.mode_override = EdramModeOverride::kTierA;
    CHECK_FALSE(CanContinueActiveRenderPass(rov_active, rov_force_a));
  }

  // 2. RovSpansAliasWithDifferentMapping (CRIT-03 Metal 4.1 TBDR coherence).
  {
    const RovInPassSurfaceSpan c0{.edram_base = 0U,
                                  .tile_count = 640U,
                                  .pitch_tiles = 16U,
                                  .is_depth = false,
                                  .is_64bpp = false};
    const RovInPassSurfaceSpan c0_same = c0;
    const RovInPassSurfaceSpan c1_disjoint{.edram_base = 640U,
                                           .tile_count = 640U,
                                           .pitch_tiles = 8U,
                                           .is_depth = true,
                                           .is_64bpp = true};
    const RovInPassSurfaceSpan d0_colswap{.edram_base = 0U,
                                          .tile_count = 640U,
                                          .pitch_tiles = 16U,
                                          .is_depth = true,
                                          .is_64bpp = false};
    const RovInPassSurfaceSpan c0_pitch8{.edram_base = 0U,
                                         .tile_count = 320U,
                                         .pitch_tiles = 8U,
                                         .is_depth = false,
                                         .is_64bpp = false};
    const RovInPassSurfaceSpan c0_64bpp{.edram_base = 0U,
                                        .tile_count = 640U,
                                        .pitch_tiles = 16U,
                                        .is_depth = false,
                                        .is_64bpp = true};
    const RovInPassSurfaceSpan c0_shifted{.edram_base = 160U,
                                          .tile_count = 320U,
                                          .pitch_tiles = 16U,
                                          .is_depth = false,
                                          .is_64bpp = false};
    const RovInPassSurfaceSpan wrap_a{.edram_base = 2040U,
                                      .tile_count = 16U,
                                      .pitch_tiles = 4U,
                                      .is_depth = false,
                                      .is_64bpp = false};
    const RovInPassSurfaceSpan wrap_b{.edram_base = 4U,
                                      .tile_count = 8U,
                                      .pitch_tiles = 4U,
                                      .is_depth = false,
                                      .is_64bpp = false};

    const auto one = [](const RovInPassSurfaceSpan& sp) noexcept {
      return std::span<const RovInPassSurfaceSpan>(&sp, 1U);
    };
    CHECK_FALSE(RovSpansAliasWithDifferentMapping(one(c0), c0_same));
    CHECK_FALSE(RovSpansAliasWithDifferentMapping(one(c0), c1_disjoint));
    CHECK(RovSpansAliasWithDifferentMapping(one(c0), d0_colswap));
    CHECK(RovSpansAliasWithDifferentMapping(one(c0), c0_pitch8));
    CHECK(RovSpansAliasWithDifferentMapping(one(c0), c0_64bpp));
    CHECK(RovSpansAliasWithDifferentMapping(one(c0), c0_shifted));
    CHECK(RovSpansAliasWithDifferentMapping(one(wrap_a), wrap_b));

    // Repeating an already-active surface from a simultaneous {color, depth} pair whose
    // conservative predicated-tiling spans overlap must NOT self-alias and split every draw,
    // while introducing a genuinely new cross-role alias at the depth base MUST still split.
    const RovInPassSurfaceSpan mcla_c0{.edram_base = 0U,
                                       .tile_count = 1440U,
                                       .pitch_tiles = 16U,
                                       .is_depth = false,
                                       .is_64bpp = false};
    const RovInPassSurfaceSpan mcla_ds{.edram_base = 1024U,
                                       .tile_count = 720U,
                                       .pitch_tiles = 16U,
                                       .is_depth = true,
                                       .is_64bpp = false};
    const std::array<RovInPassSurfaceSpan, 2U> simultaneous_pair = {mcla_c0, mcla_ds};
    CHECK_FALSE(RovSpansAliasWithDifferentMapping(simultaneous_pair, mcla_c0));
    CHECK_FALSE(RovSpansAliasWithDifferentMapping(simultaneous_pair, mcla_ds));
    const RovInPassSurfaceSpan new_color_at_depth{.edram_base = 1024U,
                                                  .tile_count = 720U,
                                                  .pitch_tiles = 16U,
                                                  .is_depth = false,
                                                  .is_64bpp = false};
    CHECK(RovSpansAliasWithDifferentMapping(simultaneous_pair, new_color_at_depth));
  }

  // 3. EdramTierPolicy MSAA Tier-B auto-retention (no misleading kForcedByProfile) &
  //    RecordInPassRovSurfaceUsage (zero extra tier_b_passes).
  {
    EdramTierPolicy policy;
    EdramPassDesc p_msaa{};
    p_msaa.color_targets[0] = EdramSurfaceDesc{
        .active = true,
        .is_depth = false,
        .cleared_before_load = false,
        .edram_base = 0U,
        .pitch_pixels = 1280U,
        .height_pixels = 360U,
        .msaa_samples = MsaaSamples::k2X,
        .color_format = ColorRenderTargetFormat::k_8_8_8_8,
    };

    // Establish surface on Tier-B first.
    const EdramTierDecision d0 = policy.BeginRenderPass(p_msaa, EdramModeOverride::kTierB);
    REQUIRE(d0.selected_tier == EdramTier::kTierB_BitExactROV);
    const EdramTierPolicyStats before = policy.Stats();

    // Auto-retain MSAA Tier-B without stamping kForcedByProfile or tier_b_forced_by_cvar_passes!
    const EdramTierDecision d_ret = policy.BeginRenderPass(p_msaa, EdramModeOverride::kAuto,
                                                           /*retain_tier_b_if_resident=*/true);
    CHECK(d_ret.selected_tier == EdramTier::kTierB_BitExactROV);
    CHECK(d_ret.escalation_reason == EdramEscalationReason::kNone);
    CHECK(policy.Stats().tier_b_forced_by_cvar_passes == before.tier_b_forced_by_cvar_passes);
    CHECK(policy.Stats().tier_b_passes == before.tier_b_passes + 1U);

    // Explicit kTierA override must still win over retain_tier_b_if_resident.
    const EdramTierDecision d_force_a = policy.EvaluateRenderPass(
        p_msaa, EdramModeOverride::kTierA, /*retain_tier_b_if_resident=*/true);
    CHECK(d_force_a.selected_tier == EdramTier::kTierA_NativeTBDR);

    // RecordInPassRovSurfaceUsage updates EdramTileTracker without incrementing tier_b_passes.
    EdramPassDesc p_disjoint{};
    p_disjoint.color_targets[0] = EdramSurfaceDesc{
        .active = true,
        .is_depth = false,
        .cleared_before_load = false,
        .edram_base = 1200U,
        .pitch_pixels = 320U,
        .height_pixels = 64U,
        .msaa_samples = MsaaSamples::k2X,
        .color_format = ColorRenderTargetFormat::k_8_8_8_8,
    };
    policy.RecordInPassRovSurfaceUsage(p_disjoint);
    CHECK(policy.Stats().tier_b_passes == before.tier_b_passes + 1U);
    CHECK(policy.tile_tracker().tile(1200U).resident_tier == EdramTier::kTierB_BitExactROV);
  }

  // 4. DetectXenosFullSurfaceOverwriteWithMask: inactive RT stale blend filtering & screen-space
  //    viewport bypass on sub-HD 1152x640 (pitch 1200).
  {
    xello::memory::Memory mem;
    REQUIRE(mem.Initialize());
    RegisterFile regs;

    // 4a. NDC fullscreen triangle strip with stale blend on inactive RT1.
    constexpr std::uint32_t k_vb_ndc = 0x00410000U;
    const std::array<float, 8U> ndc_quad = {
        -1.0F, 1.0F, 1.0F, 1.0F, -1.0F, -1.0F, 1.0F, -1.0F,
    };
    auto* dst = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_vb_ndc));
    for (std::size_t i = 0U; i < ndc_quad.size(); ++i) {
      dst[i] = GpuEndianSwap32(std::bit_cast<std::uint32_t>(ndc_quad[i]), Endian::k8in32);
    }
    regs.Write(Register::kSqFetchConstBase, k_vb_ndc | 3U);
    regs.Write(static_cast<Register>(static_cast<std::uint32_t>(Register::kSqFetchConstBase) + 1U),
               static_cast<std::uint32_t>(Endian::k8in32) | (8U << 2U));

    RbModeControl mc{};
    mc.set_edram_mode(EdramMode::kColorDepth);
    regs.Write(Register::kRbModeControl, mc.raw);
    regs.Write(Register::kRbColorMask, 0x0000FFFFU);      // All 4 RTs write-masked
    regs.Write(Register::kRbBlendControl0, 0x00000000U);  // RT0 opaque
    RbBlendControl bc1{};
    bc1.set_color_src_blend(BlendFactor::kSrcAlpha);
    bc1.set_color_dest_blend(BlendFactor::kOneMinusSrcAlpha);
    regs.Write(Register::kRbBlendControl1, bc1.raw);  // Stale alpha blend on inactive RT1!
    regs.Write(Register::kRbDepthControl, 0x00000000U);
    regs.Write(Register::kRbColorControl, 0x00000000U);

    PaClVteCntl vte{};
    vte.set_vport_x_scale_ena(true);
    vte.set_vport_x_offset_ena(true);
    vte.set_vport_y_scale_ena(true);
    vte.set_vport_y_offset_ena(true);
    regs.Write(Register::kPaClVteCntl, vte.raw);
    regs.Write(Register::kPaClVportXScale, std::bit_cast<std::uint32_t>(640.0F));
    regs.Write(Register::kPaClVportXOffset, std::bit_cast<std::uint32_t>(640.0F));
    regs.Write(Register::kPaClVportYScale, std::bit_cast<std::uint32_t>(-360.0F));
    regs.Write(Register::kPaClVportYOffset, std::bit_cast<std::uint32_t>(360.0F));
    regs.Write(Register::kPaScWindowScissorTl, 0U);
    regs.Write(Register::kPaScWindowScissorBr, (720U << 16U) | 1280U);
    regs.Write(Register::kPaScScreenScissorTl, 0U);
    regs.Write(Register::kPaScScreenScissorBr, (720U << 16U) | 1280U);

    DrawCallInfo strip{};
    strip.primitive_type = PrimitiveType::kTriangleStrip;
    strip.index_source = IndexSource::kAutoIndex;
    strip.index_count = 4U;

    // Mask=0x1 (RT0 active only): ignores stale RT1 blend -> detects fullscreen opaque post-FX!
    CHECK(testing::DetectXenosFullSurfaceOverwriteWithMask(
              &strip, regs, 1280U, 720U, MsaaSamples::k1X, 1280U, 720U, FastClearRemapMode::kNone,
              /*ps_uses_kill=*/false, &mem, 0U, 2U, 0U,
              /*active_color_mask=*/0x1U) == FullSurfaceOverwriteKind::kOpaqueFullscreenPostFx);
    // Mask=0x3 (RT0+RT1 active): honors RT1 blend -> returns kNone!
    CHECK(testing::DetectXenosFullSurfaceOverwriteWithMask(
              &strip, regs, 1280U, 720U, MsaaSamples::k1X, 1280U, 720U, FastClearRemapMode::kNone,
              /*ps_uses_kill=*/false, &mem, 0U, 2U, 0U,
              /*active_color_mask=*/0x3U) == FullSurfaceOverwriteKind::kNone);

    // 4b. Pre-transformed screen-space fullscreen quad on 1152x640 (pitch 1200) with stale 0
    //     viewport registers.
    constexpr std::uint32_t k_vb_ss = 0x00411000U;
    const std::array<float, 8U> ss_quad = {
        0.0F, 0.0F, 1152.0F, 0.0F, 0.0F, 640.0F, 1152.0F, 640.0F,
    };
    auto* ss_dst = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_vb_ss));
    for (std::size_t i = 0U; i < ss_quad.size(); ++i) {
      ss_dst[i] = GpuEndianSwap32(std::bit_cast<std::uint32_t>(ss_quad[i]), Endian::k8in32);
    }
    regs.Write(Register::kSqFetchConstBase, k_vb_ss | 3U);
    PaClVteCntl vte_ss{};
    vte_ss.set_vtx_xy_fmt(true);
    vte_ss.set_vport_x_scale_ena(false);
    vte_ss.set_vport_y_scale_ena(false);
    regs.Write(Register::kPaClVteCntl, vte_ss.raw);
    regs.Write(Register::kPaClVportXScale, 0U);
    regs.Write(Register::kPaClVportYScale, 0U);
    regs.Write(Register::kPaScWindowScissorBr, (640U << 16U) | 1152U);
    regs.Write(Register::kPaScScreenScissorBr, (640U << 16U) | 1152U);

    CHECK(testing::DetectXenosFullSurfaceOverwriteWithMask(
              &strip, regs, 1152U, 640U, MsaaSamples::k1X, 1200U, 640U, FastClearRemapMode::kNone,
              /*ps_uses_kill=*/false, &mem, 0U, 2U, 0U,
              /*active_color_mask=*/0x1U) == FullSurfaceOverwriteKind::kOpaqueFullscreenPostFx);

    // Partial scissor rejects overwrite cleanly.
    regs.Write(Register::kPaScWindowScissorBr, (640U << 16U) | 600U);
    CHECK(testing::DetectXenosFullSurfaceOverwriteWithMask(
              &strip, regs, 1152U, 640U, MsaaSamples::k1X, 1200U, 640U, FastClearRemapMode::kNone,
              /*ps_uses_kill=*/false, &mem, 0U, 2U, 0U,
              /*active_color_mask=*/0x1U) == FullSurfaceOverwriteKind::kNone);
  }
}

TEST_CASE("Sprint 15: Sub-HD 1152x640 dual-7e3 HDR eDRAM tile math & resolve contract "
          "(Halo 3/ODST prep)",
          "[gpu][metal4][edram][halo3_prep][sprint15]") {
  // 1152x640 1x MSAA 32-bpp tile geometry:
  //   tile = 80x16 px -> pitch_tiles = ceil(1152/80) = 15 (1200 px aligned),
  //   height_tiles = ceil(640/16) = 40 -> 600 tiles per surface.
  const EdramTileSize tile_1x_32 = EdramTileDimensions(MsaaSamples::k1X, /*is_64bpp=*/false);
  CHECK(tile_1x_32.width_px == 80U);
  CHECK(tile_1x_32.height_px == 16U);
  CHECK(EdramSurfacePitchTiles(1152U, MsaaSamples::k1X, false) == 15U);
  CHECK(EdramSurfacePitchTiles(1200U, MsaaSamples::k1X, false) == 15U);
  CHECK(EdramSurfaceHeightTiles(640U, MsaaSamples::k1X, false) == 40U);

  // Pitfall #14: BOTH 7e3 formats (k_2_10_10_10_FLOAT and k_2_10_10_10_FLOAT_AS_16_16_16_16) are
  // 32-bpp in 10 MiB Xenos eDRAM (600 tiles each, identical canonical FormatId).
  CHECK_FALSE(IsColorRenderTargetFormat64Bpp(ColorRenderTargetFormat::k_2_10_10_10_FLOAT));
  CHECK_FALSE(
      IsColorRenderTargetFormat64Bpp(ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16));

  EdramSurfaceDesc rt0_7e3{};
  rt0_7e3.active = true;
  rt0_7e3.edram_base = 0U;
  rt0_7e3.pitch_pixels = 1200U;
  rt0_7e3.height_pixels = 640U;
  rt0_7e3.msaa_samples = MsaaSamples::k1X;
  rt0_7e3.color_format = ColorRenderTargetFormat::k_2_10_10_10_FLOAT;

  EdramSurfaceDesc rt1_7e3_as16 = rt0_7e3;
  rt1_7e3_as16.edram_base = 600U;
  rt1_7e3_as16.color_format = ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16;

  EdramSurfaceDesc depth_20e4{};
  depth_20e4.active = true;
  depth_20e4.is_depth = true;
  depth_20e4.edram_base = 1200U;
  depth_20e4.pitch_pixels = 1200U;
  depth_20e4.height_pixels = 640U;
  depth_20e4.msaa_samples = MsaaSamples::k1X;
  depth_20e4.depth_format = DepthRenderTargetFormat::kD24FS8;

  CHECK(rt0_7e3.TileCount() == 600U);
  CHECK(rt1_7e3_as16.TileCount() == 600U);
  CHECK(depth_20e4.TileCount() == 600U);
  CHECK(rt0_7e3.FormatId() == rt1_7e3_as16.FormatId());
  CHECK(rt0_7e3.TileCount() + rt1_7e3_as16.TileCount() + depth_20e4.TileCount() == 1800U);
  CHECK(1800U <= edram_tile_count);

  // Dual-7e3 MRT (RT0 [0..599] + RT1 [600..1199]) + D24FS8 [1200..1799] must stay 100% on
  // Tier-A Native TBDR with ZERO tile overlap and ZERO Tier-B escalations.
  EdramTierPolicy policy;
  EdramPassDesc dual_7e3_pass{};
  dual_7e3_pass.color_targets[0] = rt0_7e3;
  dual_7e3_pass.color_targets[1] = rt1_7e3_as16;
  dual_7e3_pass.depth_target = depth_20e4;

  const EdramTierDecision dec = policy.BeginRenderPass(dual_7e3_pass, EdramModeOverride::kAuto);
  CHECK(dec.selected_tier == EdramTier::kTierA_NativeTBDR);
  CHECK(dec.escalation_reason == EdramEscalationReason::kNone);
  CHECK_FALSE(dec.has_intrapass_aliasing);
  CHECK(policy.Stats().tier_a_passes == 1U);
  CHECK(policy.Stats().tier_b_passes == 0U);

  // BuildColorResolveRequest contract for 1152x640 dual-7e3 exposure-biased resolves (+3 / -3).
  for (const std::int32_t bias : {3, -3}) {
    ResolveInfo rinfo{};
    rinfo.copy_control.set_copy_src_select(0U);
    rinfo.copy_dest_base_phys = 0x01000000U;
    rinfo.copy_dest_pitch.set_copy_dest_pitch(1152U);
    rinfo.copy_dest_pitch.set_copy_dest_height(640U);
    rinfo.copy_dest_info.set_copy_dest_format(ColorFormat::k_2_10_10_10_FLOAT);
    rinfo.copy_dest_info.set_copy_dest_endian(Endian::k8in32);
    rinfo.copy_dest_info.set_copy_dest_exp_bias(bias);
    rinfo.surface_info.set_surface_pitch(1200U);
    rinfo.surface_info.set_msaa_samples(MsaaSamples::k1X);
    rinfo.source_color_info.set_color_base(0U);
    rinfo.source_color_info.set_color_format(ColorRenderTargetFormat::k_2_10_10_10_FLOAT);
    rinfo.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = 1152U, .bottom = 640U};

    const EdramColorResolveRequest creq =
        EdramManager::BuildColorResolveRequest(rinfo, /*rt_width=*/1280U, /*rt_height=*/720U);
    CHECK(creq.rect_x == 0U);
    CHECK(creq.rect_y == 0U);
    CHECK(creq.rect_width == 1152U);
    CHECK(creq.rect_height == 640U);
    CHECK(creq.dest_pitch_pixels == 1152U);
    CHECK(creq.src_rt_format == ColorRenderTargetFormat::k_2_10_10_10_FLOAT);
    CHECK(creq.dest_format == ColorFormat::k_2_10_10_10_FLOAT);
    CHECK(creq.exp_bias == bias);
  }
}

TEST_CASE("Sprint 15: Live Metal 4.1 Tier-A depth_active/color_mask==0 & Tier-B ROV continuation",
          "[gpu][metal4][edram][rov][sprint15]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Live Metal 4.1 device unavailable in sandboxed ctest.");
  }

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  RegisterEdramModeCVar();
  auto& cvars = xello::base::CVarRegistry::Instance();
  const auto prev_mode = cvars.Get<std::string>("gpu.edram_mode").value_or("auto");
  const auto restore_mode = [&]() {
    (void)cvars.Set<std::string>("gpu.edram_mode", prev_mode,
                                 xello::base::CVarSource::kRuntimeOverride);
  };

  constexpr std::array<std::uint32_t, 27U> k_xdk_pos_col_vs = {
      0x30052003U, 0x00001200U, 0xC4000000U, 0x00001005U, 0x00001200U, 0xC2000000U, 0x00001006U,
      0x10071200U, 0x22000000U, 0x30081000U, 0x00393A88U, 0x00000007U, 0x00080000U, 0x40263688U,
      0x00000300U, 0xC80F8000U, 0x00000000U, 0xE2000000U, 0xC80F803EU, 0x00000000U, 0xE2010100U,
      0xC8000000U, 0x00000000U, 0xE2000000U, 0x00000000U, 0x00000000U, 0x00000000U,
  };
  constexpr std::array<std::uint32_t, 9U> k_xdk_passthrough_ps = {
      0x00000000U, 0x1001C400U, 0x22000000U, 0xC80F8000U, 0x00000000U,
      0xE2000000U, 0x00000000U, 0x00000000U, 0x00000000U,
  };

  struct V7 {
    float x, y, z, r, g, b, a;
  };
  constexpr std::uint32_t k_w = 80U;
  constexpr std::uint32_t k_h = 32U;

  // Upload 3 fullscreen quads: Quad 0 = RED (Z=0.5), Quad 1 = GREEN (Z=0.9), Quad 2 = BLUE (Z=0.2).
  constexpr std::uint32_t k_vb_phys = 0x00462000U;
  const auto make_v7 = [](float x, float y, float z, float r, float g, float b,
                          float a) noexcept -> V7 {
    return V7{.x = x, .y = y, .z = z, .r = r, .g = g, .b = b, .a = a};
  };
  const std::array<V7, 18U> verts = {{
      // Quad 0: RED at Z=0.5
      make_v7(-1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F),
      make_v7(1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F),
      make_v7(-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F),
      make_v7(1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F),
      make_v7(1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F),
      make_v7(-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F),
      // Quad 1: GREEN at Z=0.9 (farther than 0.5 — only overwrites RED if depth test is disabled!)
      make_v7(-1.0F, 1.0F, 0.9F, 0.0F, 1.0F, 0.0F, 1.0F),
      make_v7(1.0F, 1.0F, 0.9F, 0.0F, 1.0F, 0.0F, 1.0F),
      make_v7(-1.0F, -1.0F, 0.9F, 0.0F, 1.0F, 0.0F, 1.0F),
      make_v7(1.0F, 1.0F, 0.9F, 0.0F, 1.0F, 0.0F, 1.0F),
      make_v7(1.0F, -1.0F, 0.9F, 0.0F, 1.0F, 0.0F, 1.0F),
      make_v7(-1.0F, -1.0F, 0.9F, 0.0F, 1.0F, 0.0F, 1.0F),
      // Quad 2: BLUE at Z=0.2 (used for kDepthOnly Z-write on Tier-A + 2nd ROV RT)
      make_v7(-1.0F, 1.0F, 0.2F, 0.0F, 0.0F, 1.0F, 1.0F),
      make_v7(1.0F, 1.0F, 0.2F, 0.0F, 0.0F, 1.0F, 1.0F),
      make_v7(-1.0F, -1.0F, 0.2F, 0.0F, 0.0F, 1.0F, 1.0F),
      make_v7(1.0F, 1.0F, 0.2F, 0.0F, 0.0F, 1.0F, 1.0F),
      make_v7(1.0F, -1.0F, 0.2F, 0.0F, 0.0F, 1.0F, 1.0F),
      make_v7(-1.0F, -1.0F, 0.2F, 0.0F, 0.0F, 1.0F, 1.0F),
  }};
  auto* v_dst = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_vb_phys));
  const auto* v_src = reinterpret_cast<const std::uint32_t*>(verts.data());
  for (std::size_t i = 0U; i < verts.size() * 7U; ++i) {
    v_dst[i] = GpuEndianSwap32(v_src[i], Endian::k8in32);
  }

  const auto configure_common_regs = [&](RegisterFile& regs, RbSurfaceInfo si) {
    regs.Write(Register::kRbSurfaceInfo, si.raw);
    regs.Write(Register::kSqFetchConstBase, k_vb_phys | 3U);
    regs.Write(static_cast<Register>(static_cast<std::uint32_t>(Register::kSqFetchConstBase) + 1U),
               static_cast<std::uint32_t>(Endian::k8in32) |
                   (static_cast<std::uint32_t>(verts.size() * 7U) << 2U));
    PaClVteCntl vte{};
    vte.set_vport_x_scale_ena(true);
    vte.set_vport_x_offset_ena(true);
    vte.set_vport_y_scale_ena(true);
    vte.set_vport_y_offset_ena(true);
    vte.set_vport_z_scale_ena(true);
    vte.set_vport_z_offset_ena(true);
    regs.Write(Register::kPaClVteCntl, vte.raw);
    regs.Write(Register::kPaClVportXScale,
               std::bit_cast<std::uint32_t>(static_cast<float>(k_w) * 0.5F));
    regs.Write(Register::kPaClVportXOffset,
               std::bit_cast<std::uint32_t>(static_cast<float>(k_w) * 0.5F));
    regs.Write(Register::kPaClVportYScale,
               std::bit_cast<std::uint32_t>(-static_cast<float>(k_h) * 0.5F));
    regs.Write(Register::kPaClVportYOffset,
               std::bit_cast<std::uint32_t>(static_cast<float>(k_h) * 0.5F));
    regs.Write(Register::kPaClVportZScale, std::bit_cast<std::uint32_t>(1.0F));
    regs.Write(Register::kPaClVportZOffset, std::bit_cast<std::uint32_t>(0.0F));
    regs.Write(Register::kPaScWindowScissorTl, 0U);
    regs.Write(Register::kPaScWindowScissorBr, (k_h << 16U) | k_w);
    regs.Write(Register::kPaScScreenScissorTl, 0U);
    regs.Write(Register::kPaScScreenScissorBr, (k_h << 16U) | k_w);
  };

  // Part A: Tier-A depth_active: true -> false & kDepthOnly mid-color-pass keep 1 single pass!
  {
    REQUIRE(cvars.Set<std::string>("gpu.edram_mode", "auto",
                                   xello::base::CVarSource::kRuntimeOverride));
    Metal4GraphicsConfig cfg{};
    cfg.default_width = k_w;
    cfg.default_height = k_h;
    cfg.enable_vblank_thread = false;
    cfg.start_command_processor_thread = false;
    cfg.enable_mmio_hooks = false;
    cfg.enable_readback_capture = false;
    cfg.enable_tier_b_rov = true;
    cfg.edram_config.prefer_memoryless_transient = false;

    Metal4GraphicsSystem gpu(cfg);
    REQUIRE(gpu.Initialize(&mem));
    gpu.OnShaderLoad(ShaderType::kVertex, 0x00100000U, k_xdk_pos_col_vs);
    gpu.OnShaderLoad(ShaderType::kPixel, 0x00101000U, k_xdk_passthrough_ps);

    RegisterFile& regs = gpu.command_processor()->register_file();
    RbSurfaceInfo si{};
    si.set_surface_pitch(k_w);
    si.set_msaa_samples(MsaaSamples::k1X);
    configure_common_regs(regs, si);

    RbColorInfo ci0{};
    ci0.set_color_base(0U);
    ci0.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
    RbDepthInfo di0{};
    di0.set_depth_base(64U);
    di0.set_depth_format(DepthRenderTargetFormat::kD24S8);
    regs.Write(Register::kRbColorInfo, ci0.raw);
    regs.Write(Register::kRbDepthInfo, di0.raw);
    regs.Write(Register::kRbColorMask, 0x0000000FU);

    RbModeControl mc{};
    mc.set_edram_mode(EdramMode::kColorDepth);
    regs.Write(Register::kRbModeControl, mc.raw);

    // Draw 1: depth_active = true (LESS, write Z=0.5), draws RED.
    RbDepthControl dc{};
    dc.set_z_enable(true);
    dc.set_z_write_enable(true);
    dc.set_z_func(CompareFunction::kLessEqual);
    regs.Write(Register::kRbDepthControl, dc.raw);
    gpu.OnDraw(DrawCallInfo{.primitive_type = PrimitiveType::kTriangleList,
                            .index_source = IndexSource::kAutoIndex,
                            .index_count = 6U,
                            .base_vertex = 0});
    const std::uint64_t passes_after_d1 = gpu.Stats().tier_a_passes;
    REQUIRE(passes_after_d1 == 1U);

    // Draw 2: depth_active = false, draws GREEN at Z=0.9 (must pass via no-op DSS, ZERO pass
    // break!).
    regs.Write(Register::kRbDepthControl, 0x00000000U);
    gpu.OnDraw(DrawCallInfo{.primitive_type = PrimitiveType::kTriangleList,
                            .index_source = IndexSource::kAutoIndex,
                            .index_count = 6U,
                            .base_vertex = 6});
    CHECK(gpu.Stats().tier_a_passes == passes_after_d1);

    // Draw 3: kDepthOnly (color_mask == 0 effective) with BLUE quad at Z=0.2 (must NOT clobber
    // GREEN color attachment, and ZERO pass break!).
    mc.set_edram_mode(EdramMode::kDepthOnly);
    regs.Write(Register::kRbModeControl, mc.raw);
    regs.Write(Register::kRbDepthControl, dc.raw);
    gpu.OnDraw(DrawCallInfo{.primitive_type = PrimitiveType::kTriangleList,
                            .index_source = IndexSource::kAutoIndex,
                            .index_count = 6U,
                            .base_vertex = 12});
    CHECK(gpu.Stats().tier_a_passes == passes_after_d1);

    constexpr std::uint32_t k_res_a = 0x00472000U;
    std::memset(mem.TranslatePhysical(k_res_a), 0, 0x8000U);
    ResolveInfo res{};
    res.copy_control.set_copy_src_select(0U);
    res.copy_dest_base_phys = k_res_a;
    res.copy_dest_pitch.set_copy_dest_pitch(k_w);
    res.copy_dest_pitch.set_copy_dest_height(k_h);
    res.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
    res.copy_dest_info.set_copy_dest_endian(Endian::kNone);
    res.surface_info = si;
    res.source_color_info = ci0;
    res.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
    gpu.OnResolve(res);
    gpu.FlushAndWaitForIdle();

    const auto* out_u32 = reinterpret_cast<const std::uint32_t*>(mem.TranslatePhysical(k_res_a));
    const std::uint32_t off = TiledOffset2D(40U, 16U, xello::base::AlignUp(k_w, 32U), 4U);
    const std::uint32_t px = out_u32[off >> 2U];
    CHECK((px & 0xFFU) <= 5U);
    CHECK(((px >> 8U) & 0xFFU) >= 250U);
    CHECK(((px >> 16U) & 0xFFU) <= 5U);
    gpu.Shutdown();
  }

  // Part B: Attachmentless Tier-B ROV continuation across color_base + depth_active keeps 1 pass!
  {
    REQUIRE(cvars.Set<std::string>("gpu.edram_mode", "tier_b",
                                   xello::base::CVarSource::kRuntimeOverride));
    Metal4GraphicsConfig cfg{};
    cfg.default_width = k_w;
    cfg.default_height = k_h;
    cfg.enable_vblank_thread = false;
    cfg.start_command_processor_thread = false;
    cfg.enable_mmio_hooks = false;
    cfg.enable_readback_capture = false;
    cfg.enable_tier_b_rov = true;
    cfg.edram_config.prefer_memoryless_transient = false;

    Metal4GraphicsSystem gpu(cfg);
    REQUIRE(gpu.Initialize(&mem));
    gpu.OnShaderLoad(ShaderType::kVertex, 0x00100000U, k_xdk_pos_col_vs);
    gpu.OnShaderLoad(ShaderType::kPixel, 0x00101000U, k_xdk_passthrough_ps);

    RegisterFile& regs = gpu.command_processor()->register_file();
    RbSurfaceInfo si{};
    si.set_surface_pitch(k_w);
    si.set_msaa_samples(MsaaSamples::k1X);
    configure_common_regs(regs, si);

    RbModeControl mc{};
    mc.set_edram_mode(EdramMode::kColorDepth);
    regs.Write(Register::kRbModeControl, mc.raw);
    regs.Write(Register::kRbColorMask, 0x0000000FU);

    RbColorInfo ci_a{};
    ci_a.set_color_base(0U);
    ci_a.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
    RbColorInfo ci_b{};
    ci_b.set_color_base(128U);
    ci_b.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
    RbDepthInfo di0{};
    di0.set_depth_base(64U);
    di0.set_depth_format(DepthRenderTargetFormat::kD24S8);

    // Draw 1: c0(b=0) + depth(b=64, depth_active=true) -> RED.
    regs.Write(Register::kRbColorInfo, ci_a.raw);
    regs.Write(Register::kRbDepthInfo, di0.raw);
    RbDepthControl dc{};
    dc.set_z_enable(true);
    dc.set_z_write_enable(true);
    dc.set_z_func(CompareFunction::kAlways);
    regs.Write(Register::kRbDepthControl, dc.raw);
    gpu.OnDraw(DrawCallInfo{.primitive_type = PrimitiveType::kTriangleList,
                            .index_source = IndexSource::kAutoIndex,
                            .index_count = 6U,
                            .base_vertex = 0});
    const std::uint64_t rov_passes_after_d1 = gpu.Stats().tier_b_passes;
    REQUIRE(rov_passes_after_d1 == 1U);

    // Draw 2: disjoint c0(b=128) + depth_active=false -> BLUE in the SAME attachmentless ROV pass!
    regs.Write(Register::kRbColorInfo, ci_b.raw);
    regs.Write(Register::kRbDepthControl, 0x00000000U);
    gpu.OnDraw(DrawCallInfo{.primitive_type = PrimitiveType::kTriangleList,
                            .index_source = IndexSource::kAutoIndex,
                            .index_count = 6U,
                            .base_vertex = 12});
    CHECK(gpu.Stats().tier_b_passes == rov_passes_after_d1);

    constexpr std::uint32_t k_res_b0 = 0x00474000U;
    constexpr std::uint32_t k_res_b1 = 0x00478000U;
    std::memset(mem.TranslatePhysical(k_res_b0), 0, 0x8000U);
    std::memset(mem.TranslatePhysical(k_res_b1), 0, 0x8000U);

    ResolveInfo res{};
    res.copy_control.set_copy_src_select(0U);
    res.copy_dest_pitch.set_copy_dest_pitch(k_w);
    res.copy_dest_pitch.set_copy_dest_height(k_h);
    res.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
    res.copy_dest_info.set_copy_dest_endian(Endian::kNone);
    res.surface_info = si;
    res.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};

    res.copy_dest_base_phys = k_res_b0;
    res.source_color_info = ci_a;
    gpu.OnResolve(res);

    res.copy_dest_base_phys = k_res_b1;
    res.source_color_info = ci_b;
    gpu.OnResolve(res);
    gpu.FlushAndWaitForIdle();

    const std::uint32_t off = TiledOffset2D(40U, 16U, xello::base::AlignUp(k_w, 32U), 4U);
    const std::uint32_t px_a =
        reinterpret_cast<const std::uint32_t*>(mem.TranslatePhysical(k_res_b0))[off >> 2U];
    const std::uint32_t px_b =
        reinterpret_cast<const std::uint32_t*>(mem.TranslatePhysical(k_res_b1))[off >> 2U];
    CHECK((px_a & 0xFFU) >= 250U);
    CHECK(((px_a >> 8U) & 0xFFU) <= 5U);
    CHECK(((px_b >> 16U) & 0xFFU) >= 250U);
    CHECK((px_b & 0xFFU) <= 5U);
    gpu.Shutdown();
  }

  restore_mode();
}

TEST_CASE("Retrospective S15: Multi-draw ROV continuation upper-bound pass invariant (Pitfall #48)",
          "[gpu][metal4][rov][edram][rov_continuation]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Live Metal 4.1 device unavailable in sandboxed ctest.");
  }

  auto& cvars = xello::base::CVarRegistry::Instance();
  RegisterEdramModeCVar();
  const auto saved_mode = cvars.Get<std::string>("gpu.edram_mode").value_or("auto");
  const auto restore_mode = [&]() {
    (void)cvars.Set<std::string>("gpu.edram_mode", saved_mode,
                                 xello::base::CVarSource::kRuntimeOverride);
  };

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  // Same proven retail XDK vertex/pixel shaders (pos + RGBA) used by Sprint 15 continuation tests.
  constexpr std::array<std::uint32_t, 27U> k_xdk_pos_col_vs = {
      0x30052003U, 0x00001200U, 0xC4000000U, 0x00001005U, 0x00001200U, 0xC2000000U, 0x00001006U,
      0x10071200U, 0x22000000U, 0x30081000U, 0x00393A88U, 0x00000007U, 0x00080000U, 0x40263688U,
      0x00000300U, 0xC80F8000U, 0x00000000U, 0xE2000000U, 0xC80F803EU, 0x00000000U, 0xE2010100U,
      0xC8000000U, 0x00000000U, 0xE2000000U, 0x00000000U, 0x00000000U, 0x00000000U,
  };
  constexpr std::array<std::uint32_t, 9U> k_xdk_passthrough_ps = {
      0x00000000U, 0x1001C400U, 0x22000000U, 0xC80F8000U, 0x00000000U,
      0xE2000000U, 0x00000000U, 0x00000000U, 0x00000000U,
  };

  constexpr std::uint32_t k_w = 160U;
  constexpr std::uint32_t k_h = 64U;
  constexpr std::uint32_t k_vb_phys = 0x00480000U;
  struct Vert7 {
    float x, y, z, r, g, b, a;
  };
  const auto make_v7 = [](float x, float y, float z, float r, float g, float b, float a) {
    return Vert7{x, y, z, r, g, b, a};
  };
  const std::array<Vert7, 12U> verts = {{
      // Quad 0: RED
      make_v7(-1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F),
      make_v7(1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F),
      make_v7(-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F),
      make_v7(1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F),
      make_v7(1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F),
      make_v7(-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F),
      // Quad 1: GREEN
      make_v7(-1.0F, 1.0F, 0.4F, 0.0F, 1.0F, 0.0F, 1.0F),
      make_v7(1.0F, 1.0F, 0.4F, 0.0F, 1.0F, 0.0F, 1.0F),
      make_v7(-1.0F, -1.0F, 0.4F, 0.0F, 1.0F, 0.0F, 1.0F),
      make_v7(1.0F, 1.0F, 0.4F, 0.0F, 1.0F, 0.0F, 1.0F),
      make_v7(1.0F, -1.0F, 0.4F, 0.0F, 1.0F, 0.0F, 1.0F),
      make_v7(-1.0F, -1.0F, 0.4F, 0.0F, 1.0F, 0.0F, 1.0F),
  }};
  auto* v_dst = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_vb_phys));
  const auto* v_src = reinterpret_cast<const std::uint32_t*>(verts.data());
  for (std::size_t i = 0U; i < verts.size() * 7U; ++i) {
    v_dst[i] = GpuEndianSwap32(v_src[i], Endian::k8in32);
  }

  REQUIRE(cvars.Set<std::string>("gpu.edram_mode", "tier_b",
                                 xello::base::CVarSource::kRuntimeOverride));
  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_mmio_hooks = false;
  cfg.enable_readback_capture = false;
  cfg.enable_tier_b_rov = true;
  cfg.edram_config.prefer_memoryless_transient = false;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&mem));
  gpu.OnShaderLoad(ShaderType::kVertex, 0x00100000U, k_xdk_pos_col_vs);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00101000U, k_xdk_passthrough_ps);

  RegisterFile& regs = gpu.command_processor()->register_file();
  regs.Write(Register::kSqFetchConstBase, k_vb_phys | 3U);
  regs.Write(static_cast<Register>(static_cast<std::uint32_t>(Register::kSqFetchConstBase) + 1U),
             static_cast<std::uint32_t>(Endian::k8in32) |
                 (static_cast<std::uint32_t>(verts.size() * 7U) << 2U));
  PaClVteCntl vte{};
  vte.set_vport_x_scale_ena(true);
  vte.set_vport_x_offset_ena(true);
  vte.set_vport_y_scale_ena(true);
  vte.set_vport_y_offset_ena(true);
  vte.set_vport_z_scale_ena(true);
  vte.set_vport_z_offset_ena(true);
  regs.Write(Register::kPaClVteCntl, vte.raw);
  regs.Write(Register::kPaClVportXScale,
             std::bit_cast<std::uint32_t>(static_cast<float>(k_w) * 0.5F));
  regs.Write(Register::kPaClVportXOffset,
             std::bit_cast<std::uint32_t>(static_cast<float>(k_w) * 0.5F));
  regs.Write(Register::kPaClVportYScale,
             std::bit_cast<std::uint32_t>(-static_cast<float>(k_h) * 0.5F));
  regs.Write(Register::kPaClVportYOffset,
             std::bit_cast<std::uint32_t>(static_cast<float>(k_h) * 0.5F));
  regs.Write(Register::kPaClVportZScale, std::bit_cast<std::uint32_t>(1.0F));
  regs.Write(Register::kPaClVportZOffset, std::bit_cast<std::uint32_t>(0.0F));
  regs.Write(Register::kPaScWindowScissorTl, 0U);
  regs.Write(Register::kPaScWindowScissorBr, (k_h << 16U) | k_w);
  regs.Write(Register::kPaScScreenScissorTl, 0U);
  regs.Write(Register::kPaScScreenScissorBr, (k_h << 16U) | k_w);

  // Predicated-tiling style surface pitch (1280 > active canvas width 160) + 2x MSAA, with
  // color@0 and depth@160 whose conservative spans overlap AND an unconsumed pending color clear
  // parked at interior tile edram_base=32 (reproducing the exact MCLA / Viva Pinata Pitfall #48
  // encoder-thrash conditions!).
  RbSurfaceInfo si{};
  si.set_surface_pitch(1280U);
  si.set_msaa_samples(MsaaSamples::k2X);
  regs.Write(Register::kRbSurfaceInfo, si.raw);

  RbColorInfo ci_interior{};
  ci_interior.set_color_base(32U);
  ci_interior.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  {
    ResolveInfo seed_clear{};
    seed_clear.copy_control.set_copy_src_select(0U);
    seed_clear.copy_control.set_color_clear_enable(true);
    seed_clear.copy_dest_base_phys = 0x00490000U;
    seed_clear.copy_dest_pitch.set_copy_dest_pitch(k_w);
    seed_clear.copy_dest_pitch.set_copy_dest_height(k_h);
    seed_clear.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
    seed_clear.copy_dest_info.set_copy_dest_endian(Endian::kNone);
    seed_clear.surface_info = si;
    seed_clear.source_color_info = ci_interior;
    seed_clear.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
    gpu.OnResolve(seed_clear);
  }

  RbColorInfo ci0{};
  ci0.set_color_base(0U);
  ci0.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  RbDepthInfo di0{};
  di0.set_depth_base(160U);
  di0.set_depth_format(DepthRenderTargetFormat::kD24FS8);
  regs.Write(Register::kRbColorInfo, ci0.raw);
  regs.Write(Register::kRbDepthInfo, di0.raw);
  regs.Write(Register::kRbColorMask, 0x0000000FU);
  RbModeControl mc{};
  mc.set_edram_mode(EdramMode::kColorDepth);
  regs.Write(Register::kRbModeControl, mc.raw);

  RbDepthControl dc_on{};
  dc_on.set_z_enable(true);
  dc_on.set_z_write_enable(true);
  dc_on.set_z_func(CompareFunction::kAlways);

  // Execute 32 consecutive draws toggling depth-active + quad color. Must NOT thrash into 32
  // separate ROV render passes!
  const std::uint64_t passes_before_32 = gpu.Stats().tier_b_passes;
  for (int i = 0; i < 32; ++i) {
    regs.Write(Register::kRbDepthControl, (i % 2 == 0) ? dc_on.raw : 0x00000000U);
    gpu.OnDraw(DrawCallInfo{.primitive_type = PrimitiveType::kTriangleList,
                            .index_source = IndexSource::kAutoIndex,
                            .index_count = 6U,
                            .base_vertex = (i % 2 == 0) ? 0 : 6});
  }
  const std::uint64_t passes_for_32_draws = gpu.Stats().tier_b_passes - passes_before_32;
  CHECK(passes_for_32_draws == 1U);

  // Now queue an exact-base color clear on edram_base=0 and run 16 more draws: must open exactly
  // ONE new ROV pass to consume the exact-base clear, then continue all 16 draws in that pass.
  constexpr std::uint32_t k_res_phys = 0x00494000U;
  std::memset(mem.TranslatePhysical(k_res_phys), 0, 0x10000U);
  {
    ResolveInfo res_and_clear{};
    res_and_clear.copy_control.set_copy_src_select(0U);
    res_and_clear.copy_control.set_color_clear_enable(true);
    res_and_clear.copy_dest_base_phys = k_res_phys;
    res_and_clear.copy_dest_pitch.set_copy_dest_pitch(k_w);
    res_and_clear.copy_dest_pitch.set_copy_dest_height(k_h);
    res_and_clear.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
    res_and_clear.copy_dest_info.set_copy_dest_endian(Endian::kNone);
    res_and_clear.surface_info = si;
    res_and_clear.source_color_info = ci0;
    res_and_clear.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
    gpu.OnResolve(res_and_clear);
  }

  const std::uint64_t passes_before_16 = gpu.Stats().tier_b_passes;
  for (int i = 0; i < 16; ++i) {
    regs.Write(Register::kRbDepthControl, dc_on.raw);
    gpu.OnDraw(DrawCallInfo{.primitive_type = PrimitiveType::kTriangleList,
                            .index_source = IndexSource::kAutoIndex,
                            .index_count = 6U,
                            .base_vertex = 6});
  }
  const std::uint64_t passes_for_16_draws = gpu.Stats().tier_b_passes - passes_before_16;
  CHECK(passes_for_16_draws == 1U);

  // Resolve final GREEN output and verify both pixel accuracy and bounded total ROV passes.
  {
    ResolveInfo final_res{};
    final_res.copy_control.set_copy_src_select(0U);
    final_res.copy_dest_base_phys = k_res_phys;
    final_res.copy_dest_pitch.set_copy_dest_pitch(k_w);
    final_res.copy_dest_pitch.set_copy_dest_height(k_h);
    final_res.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
    final_res.copy_dest_info.set_copy_dest_endian(Endian::kNone);
    final_res.surface_info = si;
    final_res.source_color_info = ci0;
    final_res.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
    gpu.OnResolve(final_res);
  }
  gpu.FlushAndWaitForIdle();

  const std::uint32_t off = TiledOffset2D(40U, 16U, xello::base::AlignUp(k_w, 32U), 4U);
  const std::uint32_t px =
      reinterpret_cast<const std::uint32_t*>(mem.TranslatePhysical(k_res_phys))[off >> 2U];
  CHECK((px & 0xFFU) <= 5U);
  CHECK(((px >> 8U) & 0xFFU) >= 250U);
  CHECK(((px >> 16U) & 0xFFU) <= 5U);

  gpu.Shutdown();
  restore_mode();
}

namespace testing {

void ByteSwapCopyDwordsForTest(std::uint8_t* dst, const std::uint8_t* src, std::size_t byte_len,
                               Endian endian) noexcept;

struct RgbVFetchPolicyTestSummary {
  bool passed = false;
  std::uint32_t cache_hits = 0U;
  std::uint32_t cache_misses = 0U;
  std::uint32_t false_sharing_hits = 0U;
  std::uint32_t true_mutations = 0U;
  std::uint32_t in_place_reuploads = 0U;
  std::uint32_t retired_replacements = 0U;
  std::uint32_t demotions = 0U;
  std::uint32_t promotions = 0U;
  std::uint32_t lru_evictions = 0U;
  bool lru_skipped_current_frame = false;
  bool lru_preferred_retired = false;
};

[[nodiscard]] RgbVFetchPolicyTestSummary RunRgbVFetchCachePolicyTest(xello::memory::Memory& memory);
[[nodiscard]] bool VerifyEdramTileBitmaskHelpersForTest() noexcept;

}  // namespace testing

TEST_CASE("Sprint 16 Wave 1: NEON ByteSwapCopyDwords bit-exactness across all Xenos endians",
          "[gpu][metal4][edram][rgb_vfetch]") {
  constexpr std::array<Endian, 4U> k_endians = {
      Endian::kNone,
      Endian::k8in16,
      Endian::k8in32,
      Endian::k16in32,
  };
  constexpr std::array<std::size_t, 15U> k_lengths = {
      0U, 1U, 2U, 3U, 4U, 7U, 12U, 15U, 16U, 17U, 20U, 31U, 32U, 67U, 256U,
  };

  std::array<std::uint8_t, 272U> src_buf{};
  for (std::size_t i = 0U; i < src_buf.size(); ++i) {
    src_buf[i] = static_cast<std::uint8_t>((i * 37U + 13U) & 0xFFU);
  }

  for (const Endian endian : k_endians) {
    for (const std::size_t len : k_lengths) {
      for (const std::size_t unalign : {std::size_t{0U}, std::size_t{1U}, std::size_t{3U}}) {
        std::array<std::uint8_t, 272U> got{};
        std::array<std::uint8_t, 272U> ref{};
        got.fill(0xCDU);
        ref.fill(0xCDU);

        const std::uint8_t* src = src_buf.data() + unalign;
        testing::ByteSwapCopyDwordsForTest(got.data() + unalign, src, len, endian);

        const std::size_t full_dwords = len / 4U;
        for (std::size_t w = 0U; w < full_dwords; ++w) {
          std::uint32_t raw = 0U;
          std::memcpy(&raw, src + (w * 4U), sizeof(raw));
          const std::uint32_t swapped = GpuEndianSwap32(raw, endian);
          std::memcpy(ref.data() + unalign + (w * 4U), &swapped, sizeof(swapped));
        }
        const std::size_t rem_off = full_dwords * 4U;
        if (rem_off < len) {
          std::uint32_t tail = 0U;
          std::memcpy(&tail, src + rem_off, len - rem_off);
          const std::uint32_t swapped = GpuEndianSwap32(tail, endian);
          std::memcpy(ref.data() + unalign + rem_off, &swapped, len - rem_off);
        }

        REQUIRE(std::memcmp(got.data(), ref.data(), got.size()) == 0);
      }
    }
  }
}

TEST_CASE("Sprint 16 Wave 1: rgbVFetchCache dirty-page invalidation, FEAT_CRC32 false-sharing "
          "skip, dynamic ring bypass hysteresis, and fence-aware O(1) LRU eviction",
          "[gpu][metal4][edram][rgb_vfetch]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  const testing::RgbVFetchPolicyTestSummary res = testing::RunRgbVFetchCachePolicyTest(mem);
  CHECK(res.passed);
  CHECK(res.cache_hits >= 2U);
  CHECK(res.false_sharing_hits == 1U);
  CHECK(res.true_mutations == 3U);
  CHECK(res.retired_replacements == 1U);
  CHECK(res.in_place_reuploads == 1U);
  CHECK(res.demotions == 1U);
  CHECK(res.promotions == 1U);
  CHECK(res.lru_skipped_current_frame);
  CHECK(res.lru_preferred_retired);
  CHECK(res.lru_evictions >= 1U);
}

TEST_CASE("Sprint 16 Wave 1: eDRAM 2048-bit word-level tile bitmask overlap & containment parity",
          "[gpu][metal4][edram][rov_continuation]") {
  REQUIRE(testing::VerifyEdramTileBitmaskHelpersForTest());
}

TEST_CASE("Sprint 16 Wave 1: Live GPU rgbVFetchCache persistent reuse & dirty-page invalidation",
          "[gpu][metal4][edram][rgb_vfetch]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Live Metal 4.1 device unavailable in sandboxed ctest.");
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
  cfg.enable_readback_capture = true;
  cfg.enable_rgb_vfetch_texture_buffers = true;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&mem));

  // Proven retail XDK vertex/pixel shaders adjusted to stride=6 dwords (2 x FMT_32_32_32_FLOAT at
  // offsets 0 and 3 -> stride % 3 == 0, triggering native RGB32Float texture_buffer vfetch).
  constexpr std::array<std::uint32_t, 27U> k_xdk_pos_col_vs = {
      0x30052003U, 0x00001200U, 0xC4000000U, 0x00001005U, 0x00001200U, 0xC2000000U, 0x00001006U,
      0x10071200U, 0x22000000U, 0x30081000U, 0x00393A88U, 0x00000006U, 0x00080000U, 0x40393A88U,
      0x00000300U, 0xC80F8000U, 0x00000000U, 0xE2000000U, 0xC80F803EU, 0x00000000U, 0xE2010100U,
      0xC8000000U, 0x00000000U, 0xE2000000U, 0x00000000U, 0x00000000U, 0x00000000U,
  };
  constexpr std::array<std::uint32_t, 9U> k_xdk_passthrough_ps = {
      0x00000000U, 0x1001C400U, 0x22000000U, 0xC80F8000U, 0x00000000U,
      0xE2000000U, 0x00000000U, 0x00000000U, 0x00000000U,
  };

  gpu.OnShaderLoad(ShaderType::kVertex, 0x00110000U, k_xdk_pos_col_vs);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00111000U, k_xdk_passthrough_ps);

  constexpr std::uint32_t k_vb_phys = 0x00600000U;
  auto write_be_fullscreen_tri = [&](float r, float g, float b) {
    const std::array<float, 18U> verts = {
        -1.0F, 3.0F,  0.5F, r, g, b,  // v0
        -1.0F, -1.0F, 0.5F, r, g, b,  // v1
        3.0F,  -1.0F, 0.5F, r, g, b,  // v2
    };
    auto* dst = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_vb_phys));
    for (std::size_t i = 0U; i < verts.size(); ++i) {
      dst[i] = GpuEndianSwap32(std::bit_cast<std::uint32_t>(verts[i]), Endian::k8in32);
    }
    mem.dirty_tracker().MarkRangeDirty(k_vb_phys,
                                       static_cast<std::uint32_t>(verts.size() * sizeof(float)));
  };

  auto& regs = gpu.command_processor()->register_file();
  PaClVteCntl vte{};
  vte.set_vport_x_scale_ena(true);
  vte.set_vport_x_offset_ena(true);
  vte.set_vport_y_scale_ena(true);
  vte.set_vport_y_offset_ena(true);
  vte.set_vport_z_scale_ena(true);
  vte.set_vport_z_offset_ena(true);
  regs.Write(Register::kPaClVteCntl, vte.raw);
  regs.Write(Register::kPaClVportXScale,
             std::bit_cast<std::uint32_t>(static_cast<float>(k_w) * 0.5F));
  regs.Write(Register::kPaClVportXOffset,
             std::bit_cast<std::uint32_t>(static_cast<float>(k_w) * 0.5F));
  regs.Write(Register::kPaClVportYScale,
             std::bit_cast<std::uint32_t>(-static_cast<float>(k_h) * 0.5F));
  regs.Write(Register::kPaClVportYOffset,
             std::bit_cast<std::uint32_t>(static_cast<float>(k_h) * 0.5F));
  regs.Write(Register::kPaClVportZScale, std::bit_cast<std::uint32_t>(1.0F));
  regs.Write(Register::kPaClVportZOffset, std::bit_cast<std::uint32_t>(0.0F));
  regs.Write(Register::kPaScWindowScissorTl, 0U);
  regs.Write(Register::kPaScWindowScissorBr, (k_h << 16U) | k_w);
  regs.Write(Register::kPaScScreenScissorTl, 0U);
  regs.Write(Register::kPaScScreenScissorBr, (k_h << 16U) | k_w);

  RbModeControl mc{};
  mc.set_edram_mode(EdramMode::kColorDepth);
  regs.Write(Register::kRbModeControl, mc.raw);
  RbSurfaceInfo si{};
  si.set_surface_pitch(k_w);
  si.set_msaa_samples(MsaaSamples::k1X);
  regs.Write(Register::kRbSurfaceInfo, si.raw);
  RbColorInfo ci{};
  ci.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  regs.Write(Register::kRbColorInfo, ci.raw);
  regs.Write(Register::kRbColorMask, 0xFU);

  VertexFetchConstant vfc{};
  vfc.words[0] = k_vb_phys | 3U;
  vfc.words[1] = static_cast<std::uint32_t>(Endian::k8in32) | (18U << 2U);
  regs.Write(Register::kSqFetchConstBase, vfc.words[0]);
  regs.Write(static_cast<Register>(static_cast<std::uint32_t>(Register::kSqFetchConstBase) + 1U),
             vfc.words[1]);

  DrawCallInfo draw{};
  draw.primitive_type = PrimitiveType::kTriangleList;
  draw.index_source = IndexSource::kAutoIndex;
  draw.index_count = 3U;

  // Phase 1: 12 consecutive identical RED draws -> persistent cache hit reuse, 0 transient burn.
  write_be_fullscreen_tri(1.0F, 0.0F, 0.0F);
  for (int i = 0; i < 12; ++i) {
    gpu.OnDraw(draw);
  }
  (void)gpu.Swap(0U, k_w, k_h);
  std::vector<std::uint8_t> rgba;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  const std::size_t center_idx = (static_cast<std::size_t>(k_h / 2U) * k_w + (k_w / 2U)) * 4U;
  CHECK(rgba[center_idx + 0U] >= 250U);
  CHECK(rgba[center_idx + 1U] <= 5U);
  CHECK(rgba[center_idx + 2U] <= 5U);
  CHECK(gpu.Stats().rgb_vfetch_views_stamped >= 12U);

  // Phase 2: Mutate the same physical VB to GREEN + MarkRangeDirty -> cache invalidates cleanly.
  write_be_fullscreen_tri(0.0F, 1.0F, 0.0F);
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(rgba[center_idx + 0U] <= 5U);
  CHECK(rgba[center_idx + 1U] >= 250U);
  CHECK(rgba[center_idx + 2U] <= 5U);

  // Phase 3: False sharing on the same 4 KiB page -> GREEN remains intact via FEAT_CRC32 match.
  std::memset(mem.TranslatePhysical(k_vb_phys + 0x800U), 0xA5, 64U);
  mem.dirty_tracker().MarkRangeDirty(k_vb_phys + 0x800U, 64U);
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(rgba[center_idx + 0U] <= 5U);
  CHECK(rgba[center_idx + 1U] >= 250U);
  CHECK(rgba[center_idx + 2U] <= 5U);

  gpu.Shutdown();
}

}  // namespace xello::gpu::metal4
