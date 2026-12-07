// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/cvar.h"
#include "xello/gpu/metal4/display_link.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/gpu/metal4/metalfx_presenter.h"

#include "presentation/present_types.h"

#import <CoreGraphics/CoreGraphics.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <thread>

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

}  // namespace

// =============================================================================
// 1. Pure Unit Tests (100% Sandbox-Safe, Zero Metal Device Required)
// =============================================================================

TEST_CASE("Presentation shader POD parameter layouts match MSL 4.1 contracts",
          "[gpu][metal4][metalfx][display]") {
  STATIC_REQUIRE(sizeof(shaders::PresentBlitParams) == 64U);
  STATIC_REQUIRE(alignof(shaders::PresentBlitParams) == 16U);
  STATIC_REQUIRE(offsetof(shaders::PresentBlitParams, sdr_white_nits) == 16U);
  STATIC_REQUIRE(offsetof(shaders::PresentBlitParams, uv_offset_x) == 32U);
  STATIC_REQUIRE(offsetof(shaders::PresentBlitParams, src_width) == 48U);
}

TEST_CASE("MetalFX CVars register defaults and support typed overrides",
          "[gpu][metal4][metalfx][cvar]") {
  auto& reg = xello::base::CVarRegistry::Instance();
  reg.ResetForTesting();

  RegisterMetalFxCVars();

  const MetalFxCVarSettings defaults = GetMetalFxCVarSettings();
  REQUIRE(defaults.upscaler == "spatial");
  REQUIRE_FALSE(defaults.frame_interpolation);
  REQUIRE(defaults.hdr_edr);
  REQUIRE(defaults.target_fps == 120);

  REQUIRE(ParseUpscalerMode("spatial") == UpscalerMode::kSpatial);
  REQUIRE(ParseUpscalerMode("temporal") == UpscalerMode::kTemporal);
  REQUIRE(ParseUpscalerMode("none") == UpscalerMode::kNone);
  REQUIRE(ParseUpscalerMode("unknown_value") == UpscalerMode::kSpatial);
  REQUIRE(UpscalerModeName(UpscalerMode::kSpatial) == "spatial");
  REQUIRE(UpscalerModeName(UpscalerMode::kTemporal) == "temporal");
  REQUIRE(UpscalerModeName(UpscalerMode::kNone) == "none");

  // Override via registry and confirm propagation.
  REQUIRE(reg.Set<std::string>("gpu.upscaler", "temporal"));
  REQUIRE(reg.Set<bool>("gpu.frame_interpolation", true));
  REQUIRE(reg.Set<bool>("gpu.hdr_edr", false));
  REQUIRE(reg.Set<std::int64_t>("gpu.target_fps", 60));

  const MetalFxCVarSettings updated = GetMetalFxCVarSettings();
  REQUIRE(updated.upscaler == "temporal");
  REQUIRE(updated.frame_interpolation);
  REQUIRE_FALSE(updated.hdr_edr);
  REQUIRE(updated.target_fps == 60);

  // Restore clean default state for sibling tests.
  reg.ResetForTesting();
  RegisterMetalFxCVars();
}

TEST_CASE("FrameRateRangeConfig clamps 30/60/120 Hz ProMotion VRR ranges cleanly",
          "[gpu][metal4][display]") {
  const auto r30 = FrameRateRangeConfig::ClampedForTargetFps(30U, 30.0F, 120.0F);
  REQUIRE(r30.IsValid());
  REQUIRE(r30.minimum_hz == Approx(30.0F));
  REQUIRE(r30.maximum_hz == Approx(120.0F));
  REQUIRE(r30.preferred_hz == Approx(30.0F));

  const auto r60 = FrameRateRangeConfig::ClampedForTargetFps(60U, 30.0F, 120.0F);
  REQUIRE(r60.IsValid());
  REQUIRE(r60.minimum_hz == Approx(30.0F));
  REQUIRE(r60.maximum_hz == Approx(120.0F));
  REQUIRE(r60.preferred_hz == Approx(60.0F));

  const auto r120 = FrameRateRangeConfig::ClampedForTargetFps(120U, 30.0F, 120.0F);
  REQUIRE(r120.IsValid());
  REQUIRE(r120.minimum_hz == Approx(30.0F));
  REQUIRE(r120.maximum_hz == Approx(120.0F));
  REQUIRE(r120.preferred_hz == Approx(120.0F));

  // Uncapped (target_fps = 0) selects maximum display rate.
  const auto runcapped = FrameRateRangeConfig::ClampedForTargetFps(0U, 30.0F, 120.0F);
  REQUIRE(runcapped.IsValid());
  REQUIRE(runcapped.preferred_hz == Approx(120.0F));

  // Target above display max clamps cleanly to display max.
  const auto r240 = FrameRateRangeConfig::ClampedForTargetFps(240U, 30.0F, 120.0F);
  REQUIRE(r240.IsValid());
  REQUIRE(r240.preferred_hz == Approx(120.0F));

  // Low target (24 Hz) adjusts floor so min <= preferred <= max always holds.
  const auto r24 = FrameRateRangeConfig::ClampedForTargetFps(24U, 30.0F, 120.0F);
  REQUIRE(r24.IsValid());
  REQUIRE(r24.minimum_hz == Approx(24.0F));
  REQUIRE(r24.preferred_hz == Approx(24.0F));
  REQUIRE(r24.maximum_hz == Approx(120.0F));

  // Degenerate/NaN inputs sanitize cleanly.
  const auto san =
      FrameRateRangeConfig::Sanitize(std::numeric_limits<float>::quiet_NaN(), 60.0F, 999.0F);
  REQUIRE(san.IsValid());
  REQUIRE(san.minimum_hz <= san.preferred_hz);
  REQUIRE(san.preferred_hz <= san.maximum_hz);
}

TEST_CASE("EDR/HDR DisplayLayerConfig resolution selects RGBA16Float/BGR10_XR or SDR fallback",
          "[gpu][metal4][display][edr]") {
  // 1. XDR display (headroom > 1.0) + HDR requested -> RGBA16Float + Extended Linear Display P3.
  DisplayLayerConfig xdr_cfg{};
  xdr_cfg.request_hdr_edr = true;
  xdr_cfg.display_max_edr_headroom = 4.0F;
  xdr_cfg.prefer_bgr10_xr = false;
  xdr_cfg.metadata_kind = EdrMetadataKind::kHdr10;

  const auto xdr_res = ResolveDisplayLayerConfig(xdr_cfg);
  REQUIRE(xdr_res.edr_active);
  REQUIRE(xdr_res.pixel_format == EdrPixelFormat::kRgba16Float);
  REQUIRE(xdr_res.color_space == EdrColorSpace::kExtendedLinearDisplayP3);
  REQUIRE(xdr_res.metadata_kind == EdrMetadataKind::kHdr10);
  REQUIRE(xdr_res.effective_max_edr_headroom == Approx(4.0F));

  // 2. BGR10_XR + HLG metadata option (forced EDR for testing on SDR display).
  DisplayLayerConfig bgr10_cfg{};
  bgr10_cfg.request_hdr_edr = true;
  bgr10_cfg.force_edr_for_testing = true;
  bgr10_cfg.prefer_bgr10_xr = true;
  bgr10_cfg.display_max_edr_headroom = 1.0F;
  bgr10_cfg.metadata_kind = EdrMetadataKind::kHlg;

  const auto bgr10_res = ResolveDisplayLayerConfig(bgr10_cfg);
  REQUIRE(bgr10_res.edr_active);
  REQUIRE(bgr10_res.pixel_format == EdrPixelFormat::kBgr10Xr);
  REQUIRE(bgr10_res.color_space == EdrColorSpace::kExtendedLinearDisplayP3);
  REQUIRE(bgr10_res.metadata_kind == EdrMetadataKind::kHlg);
  REQUIRE(bgr10_res.effective_max_edr_headroom >= 2.0F);

  // 3. SDR display (headroom == 1.0, not forced) -> clean BGRA8Unorm + Display P3 fallback.
  DisplayLayerConfig sdr_cfg{};
  sdr_cfg.request_hdr_edr = true;
  sdr_cfg.force_edr_for_testing = false;
  sdr_cfg.display_max_edr_headroom = 1.0F;
  sdr_cfg.sdr_prefer_display_p3 = true;

  const auto sdr_res = ResolveDisplayLayerConfig(sdr_cfg);
  REQUIRE_FALSE(sdr_res.edr_active);
  REQUIRE(sdr_res.pixel_format == EdrPixelFormat::kBgra8Unorm);
  REQUIRE(sdr_res.color_space == EdrColorSpace::kDisplayP3);
  REQUIRE(sdr_res.metadata_kind == EdrMetadataKind::kNone);

  // 4. Explicit SDR sRGB fallback + drawable count clamped to [2, 3].
  DisplayLayerConfig srgb_cfg{};
  srgb_cfg.request_hdr_edr = false;
  srgb_cfg.display_max_edr_headroom = 8.0F;
  srgb_cfg.sdr_prefer_display_p3 = false;
  srgb_cfg.max_drawable_count = 99U;

  const auto srgb_res = ResolveDisplayLayerConfig(srgb_cfg);
  REQUIRE_FALSE(srgb_res.edr_active);
  REQUIRE(srgb_res.pixel_format == EdrPixelFormat::kBgra8Unorm);
  REQUIRE(srgb_res.color_space == EdrColorSpace::kSrgb);
  REQUIRE(srgb_res.max_drawable_count == 3U);

  // 5. Real CAMetalLayer property application (works cleanly even inside sandbox!).
  @autoreleasepool {
    CAMetalLayer* layer = [CAMetalLayer layer];
    const auto applied_edr =
        ConfigureMetalLayerForPresentation((__bridge void*)layer, nullptr, xdr_cfg);
    REQUIRE(applied_edr.edr_active);
    REQUIRE(layer.wantsExtendedDynamicRangeContent == YES);
    REQUIRE(layer.pixelFormat == MTLPixelFormatRGBA16Float);
    if ([CAEDRMetadata isAvailable]) {
      CAEDRMetadata* probe_meta = [CAEDRMetadata HDR10MetadataWithMinLuminance:0.005F
                                                                  maxLuminance:1000.0F
                                                            opticalOutputScale:100.0F];
      if (probe_meta != nil) {
        REQUIRE(layer.EDRMetadata != nil);
      }
    }
    REQUIRE(layer.colorspace != nullptr);
    CFStringRef cs_name = CGColorSpaceGetName(layer.colorspace);
    REQUIRE(cs_name != nullptr);
    REQUIRE(CFEqual(cs_name, kCGColorSpaceExtendedLinearDisplayP3));

    const auto applied_sdr =
        ConfigureMetalLayerForPresentation((__bridge void*)layer, nullptr, sdr_cfg);
    REQUIRE_FALSE(applied_sdr.edr_active);
    REQUIRE(layer.wantsExtendedDynamicRangeContent == NO);
    REQUIRE(layer.pixelFormat == MTLPixelFormatBGRA8Unorm);
    REQUIRE(layer.EDRMetadata == nil);
  }
}

TEST_CASE("Metal4DisplayLink headless lifecycle, presentation order contract & synthetic pacing",
          "[gpu][metal4][display]") {
  const auto timed_order = ExpectedMetal4PresentationOrder(/*has_target_timestamp=*/true);
  REQUIRE(timed_order[0] == PresentationStep::kWaitForDrawable);
  REQUIRE(timed_order[1] == PresentationStep::kCommitCommandBuffer);
  REQUIRE(timed_order[2] == PresentationStep::kSignalDrawable);
  REQUIRE(timed_order[3] == PresentationStep::kPresentAtTime);

  const auto immediate_order = ExpectedMetal4PresentationOrder(/*has_target_timestamp=*/false);
  REQUIRE(immediate_order[3] == PresentationStep::kPresentImmediate);

  Metal4DisplayLink link;
  DisplayLinkConfig link_cfg{};
  link_cfg.frame_rate_range = FrameRateRangeConfig::ClampedForTargetFps(120U);
  link_cfg.preferred_frame_latency = 2.0F;
  DisplayLayerConfig layer_cfg{};
  layer_cfg.request_hdr_edr = true;
  layer_cfg.force_edr_for_testing = true;

  // Headless attach (nullptr CAMetalLayer) must succeed cleanly without touching hardware.
  REQUIRE(link.AttachToMetalLayer(nullptr, nullptr, link_cfg, layer_cfg));
  REQUIRE_FALSE(link.HasAttachedLayer());
  REQUIRE_FALSE(link.IsRunning());
  REQUIRE(link.LayerConfig().edr_active);
  REQUIRE(link.FrameRateRange().preferred_hz == Approx(120.0F));

  std::uint64_t delivered_frames = 0U;
  double last_pres_ts = 0.0;
  link.SetCallback([&](const DisplayLinkUpdate& upd) {
    ++delivered_frames;
    last_pres_ts = upd.target_presentation_timestamp_s;
  });

  DisplayLinkUpdate u1{};
  u1.target_timestamp_s = 10.000;
  u1.target_presentation_timestamp_s = 10.008333;
  u1.drawable_width = 3840U;
  u1.drawable_height = 2160U;
  u1.max_edr_headroom = 4.0F;
  link.DispatchSyntheticUpdateForTesting(u1);

  DisplayLinkUpdate u2 = u1;
  u2.target_timestamp_s = 10.008333;
  u2.target_presentation_timestamp_s = 10.016666;
  link.DispatchSyntheticUpdateForTesting(u2);

  REQUIRE(delivered_frames == 2U);
  REQUIRE(last_pres_ts == Approx(10.016666));
  const auto st = link.Stats();
  REQUIRE(st.callbacks_delivered == 2U);
  REQUIRE(st.last_frame_interval_ms == Approx(8.333).margin(0.01));

  // Headless present safely increments skipped counter without crashing.
  const auto skip_res = link.PresentFrame(nullptr, nullptr, 10.016666);
  REQUIRE_FALSE(skip_res.ok);
  REQUIRE(link.Stats().skipped_headless_presents == 1U);

  link.Detach();
}

TEST_CASE("MetalFX descriptor validation & Metal 4.1 subrectangle bounds math",
          "[gpu][metal4][metalfx]") {
  // Spatial descriptor checks (including sub-720p Halo 3 / GTA IV 1152x640 -> 4K).
  SpatialScalerDesc sp{};
  sp.input_width = 1152U;
  sp.input_height = 640U;
  sp.output_width = 3840U;
  sp.output_height = 2160U;
  std::string err;
  REQUIRE(sp.Validate(&err));

  SpatialScalerDesc bad_sp = sp;
  bad_sp.output_width = 640U;  // Output < input rejected.
  REQUIRE_FALSE(bad_sp.Validate(&err));

  // Temporal descriptor & subrectangle offsets checks.
  TemporalScalerDesc td{};
  td.input_width = 1280U;
  td.input_height = 720U;
  td.output_width = 2560U;
  td.output_height = 1440U;
  td.input_content_properties_enabled = true;
  td.input_content_min_scale = 1.0F;
  td.input_content_max_scale = 3.0F;
  td.reactive_mask_enabled = true;
  REQUIRE(td.Validate(&err));

  TemporalFrameParams tp{};
  tp.input_content_width = 1152U;
  tp.input_content_height = 640U;
  tp.color_offset = {64U, 40U};
  tp.depth_offset = {64U, 40U};
  tp.motion_offset = {64U, 40U};
  tp.reactive_mask_offset = {64U, 40U};
  tp.output_offset = {128U, 64U};
  tp.output_texture_width = 2688U;
  tp.output_texture_height = 1504U;
  REQUIRE(tp.ValidateAgainst(td, &err));

  // Out-of-bounds color subrectangle must fail cleanly.
  TemporalFrameParams bad_tp = tp;
  bad_tp.color_offset = {200U, 40U};  // 200 + 1152 = 1352 > 1280
  REQUIRE_FALSE(bad_tp.ValidateAgainst(td, &err));

  // Out-of-bounds output offset must fail cleanly.
  TemporalFrameParams bad_out_tp = tp;
  bad_out_tp.output_texture_width = 2560U;  // 128 + 2560 > 2560
  REQUIRE_FALSE(bad_out_tp.ValidateAgainst(td, &err));

  // Frame interpolator descriptor + caveat string checks.
  FrameInterpolatorDesc fi{};
  fi.input_width = 1280U;
  fi.input_height = 720U;
  fi.output_width = 1280U;
  fi.output_height = 720U;
  fi.requires_prev_color_texture = false;  // Metal 4.1 default in Xello
  REQUIRE(fi.Validate(&err));

  FrameInterpolatorParams fip{};
  fip.content_width = 1152U;
  fip.content_height = 640U;
  fip.depth_offset = {32U, 16U};
  fip.motion_offset = {32U, 16U};
  fip.delta_time_s = 1.0F / 30.0F;
  REQUIRE(fip.ValidateAgainst(fi, &err));

  FrameInterpolatorParams bad_fip = fip;
  bad_fip.delta_time_s = 0.0F;
  REQUIRE_FALSE(bad_fip.ValidateAgainst(fi, &err));

  const auto caveat = MetalFxPresenter::FrameInterpolationCaveat();
  REQUIRE_FALSE(caveat.empty());
  REQUIRE(caveat.find("HUD") != std::string_view::npos);
  REQUIRE(caveat.find("motion vectors") != std::string_view::npos);
}

// =============================================================================
// 2. Live Metal 4.1 & MetalFX 4.1 GPU Tests (Skip Cleanly in Sandbox, Run on M6)
// =============================================================================

TEST_CASE("Live MetalFX 4.1 SpatialScaler 720p->4K verify and < 1.2 ms KPI benchmark",
          "[gpu][metal4][metalfx][live]") {
  if (!RequireLiveMetal4Device()) {
    SUCCEED("No live Metal 4.1 device available inside sandbox; skipping live GPU test.");
    return;
  }

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(nullptr));

  MetalFxPresenter presenter;
  REQUIRE(presenter.Initialize(&ctx));
  REQUIRE(presenter.Capabilities().supports_spatial_mtl4fx);

  // Verify sub-720p (1152x640 Halo 3 / GTA IV) -> 4K upscale in HDR mode.
  const auto verify =
      presenter.VerifySpatialUpscale(1152U, 640U, 3840U, 2160U, SpatialColorProcessingMode::kHdr);
  INFO("Spatial verify error: " << verify.error_message);
  REQUIRE(verify.ok);
  REQUIRE(verify.sample_center_r > 1.0F);  // HDR peak preserved through spatial HDR mode

  // Benchmark 1280x720 -> 3840x2160 GPU pass against < 1.2 ms Apple M6 KPI.
  const auto bench =
      presenter.BenchmarkSpatial720pTo4KMs(3U, 12U, SpatialColorProcessingMode::kHdr);
  INFO("Spatial 720p->4K median=" << bench.median_gpu_ms << " ms, min=" << bench.min_gpu_ms
                                  << " ms, p95=" << bench.p95_gpu_ms
                                  << " ms, err=" << bench.error_message);
  REQUIRE(bench.ok);
  REQUIRE(bench.median_gpu_ms > 0.0);
  REQUIRE(bench.meets_kpi);

  // Apple10+ Neural Accelerator research probe remains strictly off default path.
  const auto probe_default = presenter.ProbeNeuralOpticalFlowResearch(false);
  REQUIRE_FALSE(probe_default.enabled);
  if (presenter.supports_neural_accelerators()) {
    REQUIRE(probe_default.hardware_supported);
    REQUIRE(probe_default.fp8_e4m3_descriptor_valid);
    REQUIRE(probe_default.fp4_e2m1_descriptor_valid);
    REQUIRE(probe_default.ue8m0_scales_plane_configured);
  }

  presenter.Shutdown();
  ctx.Shutdown();
}

TEST_CASE("Live MetalFX 4.1 TemporalScaler with Metal 4.1 subrectangle offsets",
          "[gpu][metal4][metalfx][live]") {
  if (!RequireLiveMetal4Device()) {
    SUCCEED("No live Metal 4.1 device available inside sandbox; skipping live GPU test.");
    return;
  }

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(nullptr));

  MetalFxPresenter presenter;
  REQUIRE(presenter.Initialize(&ctx));
  if (!presenter.Capabilities().supports_temporal_mtl4fx) {
    SUCCEED("Device does not advertise MTL4FXTemporalScaler support.");
    presenter.Shutdown();
    ctx.Shutdown();
    return;
  }

  TemporalScalerDesc td{};
  td.input_width = 640U;
  td.input_height = 360U;
  td.output_width = 1280U;
  td.output_height = 720U;
  td.color_format = PresentPixelFormat::kRgba16Float;
  td.depth_format = PresentPixelFormat::kDepth32Float;
  td.motion_format = PresentPixelFormat::kRg16Float;
  td.output_format = PresentPixelFormat::kRgba16Float;
  td.input_content_properties_enabled = true;
  td.input_content_min_scale = 1.0F;
  td.input_content_max_scale = 3.0F;
  td.jittered_motion_vectors_enabled = true;
  td.reactive_mask_enabled = true;

  TemporalFrameParams tp{};
  tp.input_content_width = 576U;
  tp.input_content_height = 320U;
  tp.color_offset = {32U, 16U};
  tp.depth_offset = {32U, 16U};
  tp.motion_offset = {32U, 16U};
  tp.reactive_mask_offset = {32U, 16U};
  tp.output_offset = {32U, 16U};
  tp.output_texture_width = 1312U;
  tp.output_texture_height = 736U;
  tp.jitter_offset_x = 0.25F;
  tp.jitter_offset_y = -0.25F;
  tp.reset = true;

  const auto verify = presenter.VerifyTemporalUpscale(td, tp);
  INFO("Temporal verify error: " << verify.error_message);
  REQUIRE(verify.ok);
  REQUIRE(verify.peak_luminance > 0.05F);

  presenter.Shutdown();
  ctx.Shutdown();
}

TEST_CASE("Live MetalFX 4.1 FrameInterpolator with requiresPrevColorTexture = NO",
          "[gpu][metal4][metalfx][live]") {
  if (!RequireLiveMetal4Device()) {
    SUCCEED("No live Metal 4.1 device available inside sandbox; skipping live GPU test.");
    return;
  }

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(nullptr));

  MetalFxPresenter presenter;
  REQUIRE(presenter.Initialize(&ctx));
  if (!presenter.Capabilities().supports_frame_interpolator_mtl4fx) {
    SUCCEED("Device does not advertise MTL4FXFrameInterpolator support.");
    presenter.Shutdown();
    ctx.Shutdown();
    return;
  }

  FrameInterpolatorDesc fi{};
  fi.input_width = 640U;
  fi.input_height = 360U;
  fi.output_width = 640U;
  fi.output_height = 360U;
  fi.color_format = PresentPixelFormat::kRgba16Float;
  fi.output_format = PresentPixelFormat::kRgba16Float;
  fi.depth_format = PresentPixelFormat::kDepth32Float;
  fi.motion_format = PresentPixelFormat::kRg16Float;
  fi.requires_prev_color_texture = false;  // Metal 4.1 internal prev-color management!

  FrameInterpolatorParams fip{};
  fip.content_width = 640U;
  fip.content_height = 360U;
  fip.delta_time_s = 1.0F / 30.0F;
  fip.near_plane = 0.1F;
  fip.far_plane = 500.0F;
  fip.field_of_view_deg = 60.0F;
  fip.aspect_ratio = 16.0F / 9.0F;
  fip.depth_reversed = true;

  const auto verify = presenter.VerifyFrameInterpolation(fi, fip);
  INFO("FrameInterpolator verify error: " << verify.error_message);
  REQUIRE(verify.ok);
  REQUIRE(verify.peak_luminance > 0.05F);

  presenter.Shutdown();
  ctx.Shutdown();
}

TEST_CASE("Live EDR present_blit preserves linear RGBA16Float and Xenos 7e3 peaks > 1.0",
          "[gpu][metal4][edr][live]") {
  if (!RequireLiveMetal4Device()) {
    SUCCEED("No live Metal 4.1 device available inside sandbox; skipping live GPU test.");
    return;
  }

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(nullptr));

  MetalFxPresenter presenter;
  REQUIRE(presenter.Initialize(&ctx));

  // 1. Direct linear RGBA16Float peak 3.5 -> Extended Linear Display P3 RGBA16Float (> 1.0!).
  const auto edr_linear =
      presenter.VerifyEdrPresentBlit(/*peak_input_value=*/3.5F, /*edr_headroom=*/4.0F,
                                     /*test_7e3_decode=*/false);
  INFO("EDR linear verify error: " << edr_linear.error_message);
  REQUIRE(edr_linear.ok);
  REQUIRE(edr_linear.sample_center_r > 2.5F);
  REQUIRE(edr_linear.peak_luminance > 2.5F);

  // 2. Xenos 7e3 encoded RGB10A2Unorm peak 6.0 -> decoded linear HDR preserved > 1.0!
  const auto edr_7e3 =
      presenter.VerifyEdrPresentBlit(/*peak_input_value=*/6.0F, /*edr_headroom=*/8.0F,
                                     /*test_7e3_decode=*/true);
  INFO("EDR 7e3 verify error: " << edr_7e3.error_message);
  REQUIRE(edr_7e3.ok);
  REQUIRE(edr_7e3.sample_center_r > 4.0F);
  REQUIRE(edr_7e3.peak_luminance > 4.0F);

  presenter.Shutdown();
  ctx.Shutdown();
}

TEST_CASE("Track 4 hardening: CRIT-07 DisplayLink lifecycle & HIGH-04 Presenter Config() locking",
          "[gpu][metal4][metalfx][hardening]") {
  // HIGH-04: MetalFxPresenter::Config() returns a by-value snapshot safely under concurrent writes.
  {
    MetalFxPresenter presenter;
    std::atomic<bool> stop{false};
    std::thread writer([&]() {
      for (std::uint32_t i = 0U; i < 400U; ++i) {
        MetalFxPresenterConfig cfg{};
        cfg.upscaler_mode = (i % 2U == 0U) ? UpscalerMode::kSpatial : UpscalerMode::kTemporal;
        cfg.enable_hdr_edr = (i % 3U != 0U);
        presenter.SetConfig(cfg);
      }
      stop.store(true, std::memory_order_release);
    });

    std::uint32_t reads = 0U;
    while (!stop.load(std::memory_order_acquire)) {
      const MetalFxPresenterConfig snap = presenter.Config();
      CHECK((snap.upscaler_mode == UpscalerMode::kSpatial ||
             snap.upscaler_mode == UpscalerMode::kTemporal));
      ++reads;
    }
    writer.join();
    CHECK(reads > 0U);
  }

  // CRIT-07: Rapid attach/callback/detach/destroy cycles with synchronized shared/weak bridge
  // guard must never UAF or deadlock.
  {
    std::atomic<std::uint32_t> callbacks{0U};
    for (int cycle = 0; cycle < 8; ++cycle) {
      Metal4DisplayLink link;
      REQUIRE(link.AttachToMetalLayer(nullptr, nullptr));
      link.SetCallback([&](const DisplayLinkUpdate& /*u*/) {
        callbacks.fetch_add(1U, std::memory_order_relaxed);
      });
      DisplayLinkUpdate upd{};
      upd.target_timestamp_s = 1.0 + static_cast<double>(cycle) * 0.016;
      upd.target_presentation_timestamp_s = upd.target_timestamp_s + 0.008;
      link.DispatchSyntheticUpdateForTesting(upd);
      link.SetPaused(true);
      link.Detach();
    }
    CHECK(callbacks.load(std::memory_order_acquire) == 8U);
  }
}

TEST_CASE(
    "Sprint 12: Live CAMetalDisplayLink ReconfigureLayer never throws setMaximumDrawableCount",
    "[gpu][metal4][metalfx][live]") {
  if (!RequireLiveMetal4Device()) {
    SUCCEED("No live Metal 4.1 device available inside sandbox; skipping live GPU test.");
    return;
  }

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(nullptr));

  @autoreleasepool {
    CAMetalLayer* layer = [CAMetalLayer layer];
    layer.bounds = CGRectMake(0.0, 0.0, 640.0, 360.0);
    layer.drawableSize = CGSizeMake(640.0, 360.0);

    Metal4DisplayLink link;
    DisplayLayerConfig attach_cfg{};
    attach_cfg.request_hdr_edr = false;
    attach_cfg.display_max_edr_headroom = 1.0F;
    attach_cfg.max_drawable_count = 3U;

    REQUIRE(link.AttachToMetalLayer((__bridge void*)layer, &ctx, DisplayLinkConfig{}, attach_cfg));

    // Reproduces MetalViewportNSView.viewDidMoveToWindow() -> attachLayerIfNeeded() ->
    // notifyBackingPropertiesChanged() -> ReconfigureLayer() while CAMetalDisplayLink is active.
    DisplayLayerConfig reconfig_sdr{};
    reconfig_sdr.request_hdr_edr = false;
    reconfig_sdr.display_max_edr_headroom = 1.0F;
    reconfig_sdr.max_drawable_count = 3U;
    const auto resolved_sdr = link.ReconfigureLayer(reconfig_sdr);
    CHECK(!resolved_sdr.edr_active);

    DisplayLayerConfig reconfig_edr{};
    reconfig_edr.request_hdr_edr = true;
    reconfig_edr.display_max_edr_headroom = 2.0F;
    reconfig_edr.max_drawable_count = 2U;  // Explicitly differs while display link is attached.
    const auto resolved_edr = link.ReconfigureLayer(reconfig_edr);
    CHECK(resolved_edr.edr_active);
    CHECK(layer.wantsExtendedDynamicRangeContent == YES);

    link.Detach();
  }

  ctx.Shutdown();
}

TEST_CASE("Sprint 14 P1-GPU-09 & P2-GPU-14: DisplayLink VRR lock helpers, SpatialScaler "
          "per-format cache, and zero-alloc PresentBlit descriptor reuse",
          "[gpu][metal4][metalfx][p1_gpu_09][p2_gpu_14]") {
  // 1. Headless/sandbox-safe Metal4DisplayLink VRR lock & thread-safe state accessors.
  {
    Metal4DisplayLink link;
    REQUIRE(link.AttachToMetalLayer(nullptr, nullptr));
    link.SetTargetFps(60U);
    CHECK(link.ConfiguredTargetFps() == 60U);
    CHECK_FALSE(link.HasActiveDisplayLinkRunLoop());
    CHECK(link.EffectiveEdrHeadroom() >= 1.0F);

    std::uint64_t guarded_counter = 0U;
    {
      auto lock = link.LockVrrPresentState();
      CHECK(lock.owns_lock());
      // Calling DisplayLink methods while holding VrrPresentMutex must never deadlock.
      CHECK(link.ConfiguredTargetFps() == 60U);
      CHECK(link.EffectiveEdrHeadroom() >= 1.0F);
      ++guarded_counter;
    }
    const std::uint64_t result = link.WithVrrPresentLock([&]() {
      ++guarded_counter;
      return guarded_counter;
    });
    CHECK(result == 2U);
    link.Detach();
  }

  // 2. Live Metal 4.1 verification: alternating RGBA8Unorm readback & RGBA16Float EDR spatial
  //    scaler descriptors must hit the per-format cache with 0 ping-pong recreations.
  if (!RequireLiveMetal4Device()) {
    return;
  }

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(nullptr));

  MetalFxPresenter presenter;
  REQUIRE(presenter.Initialize(&ctx));
  if (!presenter.Capabilities().supports_spatial_mtl4fx) {
    presenter.Shutdown();
    ctx.Shutdown();
    return;
  }

  SpatialScalerDesc rgba8_desc{};
  rgba8_desc.input_width = 640U;
  rgba8_desc.input_height = 360U;
  rgba8_desc.output_width = 1280U;
  rgba8_desc.output_height = 720U;
  rgba8_desc.color_format = PresentPixelFormat::kRgba8Unorm;
  rgba8_desc.output_format = PresentPixelFormat::kRgba8Unorm;
  rgba8_desc.color_processing_mode = SpatialColorProcessingMode::kPerceptual;

  SpatialScalerDesc edr16_desc = rgba8_desc;
  edr16_desc.color_format = PresentPixelFormat::kRgba16Float;
  edr16_desc.output_format = PresentPixelFormat::kRgba16Float;
  edr16_desc.color_processing_mode = SpatialColorProcessingMode::kHdr;

  std::string err;
  REQUIRE(presenter.EnsureSpatialScaler(rgba8_desc, &err));
  REQUIRE(presenter.EnsureSpatialScaler(edr16_desc, &err));
  CHECK(presenter.SpatialScalerCacheSize() == 2U);
  CHECK(presenter.Stats().scaler_recreations == 2U);

  // Alternate 20 times between RGBA8Unorm readback and RGBA16Float EDR -> 0 extra recreations!
  for (int i = 0; i < 20; ++i) {
    REQUIRE(presenter.EnsureSpatialScaler((i % 2 == 0) ? rgba8_desc : edr16_desc, &err));
  }
  CHECK(presenter.SpatialScalerCacheSize() == 2U);
  CHECK(presenter.Stats().scaler_recreations == 2U);

  // Verify pre-allocated MTL4RenderPassDescriptor reuse across repeated PresentBlit calls.
  const MetalFxVerifyResult edr_a = presenter.VerifyEdrPresentBlit(2.5F, 4.0F, false);
  REQUIRE(edr_a.ok);
  const MetalFxVerifyResult edr_b = presenter.VerifyEdrPresentBlit(3.0F, 4.0F, false);
  REQUIRE(edr_b.ok);
  CHECK(presenter.Stats().present_blits_encoded >= 2U);

  presenter.Shutdown();
  ctx.Shutdown();
}

}  // namespace xello::gpu::metal4
