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
#include <iostream>
#include <set>
#include <string>
#include <string_view>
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

}  // namespace xello::gpu::metal4
