// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/cvar.h"
#include "xello/gpu/metal4/display_link.h"
#include "xello/gpu/metal4/metal4_barrier_tracker.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/gpu/metal4/metalfx_presenter.h"
#include "xello/gpu/metal4/neural_optical_flow.h"
#include "xello/runtime/emulator.h"
#include "xello/runtime/telemetry.h"
#include "xello/runtime/title_profile.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include <dispatch/dispatch.h>
#include <malloc/malloc.h>
#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <print>
#include <string>
#include <string_view>
#include <vector>

namespace xello::gpu::metal4 {
namespace {

using Catch::Approx;

bool IsGpuValidationActive() noexcept {
  auto is_set = [](const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::string_view(v) != "0";
  };
  return is_set("MTL_SHADER_VALIDATION") || is_set("MTL_DEBUG_LAYER") ||
         is_set("METAL_CAPTURE_ENABLED");
}

bool RequireLiveMetal4Apple10Device() {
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
  return caps.supports_apple10;
}

[[nodiscard]] std::size_t AlignUp256(std::size_t v) noexcept {
  return (v + 255U) & ~std::size_t{255U};
}

[[nodiscard]] std::uint16_t FloatToHalfBits(float v) noexcept {
  return std::bit_cast<std::uint16_t>(static_cast<_Float16>(v));
}

[[nodiscard]] float HalfBitsToFloat(std::uint16_t bits) noexcept {
  return static_cast<float>(std::bit_cast<_Float16>(bits));
}

// Smooth multi-frequency textured scene pattern with rich spatial gradients at all pyramid levels
// (ideal for testing sub-pixel optical flow recovery and analytical midpoint SSIM).
[[nodiscard]] float EvalRichSceneLuma(float x, float y) noexcept {
  const float f1 = 0.22F * std::sin(x * 0.045F) * std::cos(y * 0.041F);
  const float f2 = 0.16F * std::sin((x * 0.097F) + (y * 0.073F));
  const float f3 = 0.12F * std::cos((x * 0.153F) - (y * 0.131F));
  const float f4 = 0.08F * std::sin(x * 0.241F) * std::sin(y * 0.219F);
  // Add localized textured blocks so coarse L2 matching has unambiguous 2D corner structure.
  const float bx = std::sin(x * 0.019F + 0.7F);
  const float by = std::cos(y * 0.023F - 0.4F);
  const float f5 = 0.14F * bx * by;
  return std::clamp(0.48F + f1 + f2 + f3 + f4 + f5, 0.05F, 0.95F);
}

void FillSyntheticSceneRgba16F(void* dst_bytes, std::size_t row_bytes, std::uint32_t width,
                               std::uint32_t height, float shift_x, float shift_y,
                               bool draw_static_hud, bool invert_scene_cut = false) {
  auto* base = static_cast<std::uint8_t*>(dst_bytes);
  // Static HUD box in upper-right quadrant (with high-contrast inner crossbars/border).
  const std::uint32_t hud_x0 = (width * 3U) / 4U;
  const std::uint32_t hud_x1 = std::min(width - 16U, hud_x0 + 96U);
  const std::uint32_t hud_y0 = 24U;
  const std::uint32_t hud_y1 = std::min(height - 16U, hud_y0 + 64U);

  for (std::uint32_t y = 0U; y < height; ++y) {
    auto* row = reinterpret_cast<std::uint16_t*>(base + (static_cast<std::size_t>(y) * row_bytes));
    for (std::uint32_t x = 0U; x < width; ++x) {
      float r = 0.0F;
      float g = 0.0F;
      float b = 0.0F;
      if (invert_scene_cut) {
        // Hard scene cut: bright near-white flash + opposite luma histogram distribution.
        const float flash = 0.92F + 0.06F * std::sin(static_cast<float>(x) * 0.11F);
        r = flash;
        g = flash * 0.96F;
        b = flash * 0.88F;
      } else {
        // An object moving by (+shift_x, +shift_y) places prev(x - shift_x, y - shift_y) at (x, y).
        const float sx = static_cast<float>(x) - shift_x;
        const float sy = static_cast<float>(y) - shift_y;
        const float luma = EvalRichSceneLuma(sx, sy);
        r = std::clamp(luma * 1.05F, 0.02F, 0.98F);
        g = std::clamp(luma * 0.98F, 0.02F, 0.98F);
        b = std::clamp(luma * 0.92F, 0.02F, 0.98F);
      }

      if (draw_static_hud && x >= hud_x0 && x < hud_x1 && y >= hud_y0 && y < hud_y1) {
        const bool on_border =
            (x < hud_x0 + 4U || x + 4U >= hud_x1 || y < hud_y0 + 4U || y + 4U >= hud_y1);
        const bool on_stripe = (((x - hud_x0) / 8U + (y - hud_y0) / 8U) & 1U) == 0U;
        const float hud_val = on_border ? 0.98F : (on_stripe ? 0.92F : 0.06F);
        r = hud_val;
        g = hud_val;
        b = hud_val;
      }

      row[(x * 4U) + 0U] = FloatToHalfBits(r);
      row[(x * 4U) + 1U] = FloatToHalfBits(g);
      row[(x * 4U) + 2U] = FloatToHalfBits(b);
      row[(x * 4U) + 3U] = FloatToHalfBits(1.0F);
    }
  }
}

[[nodiscard]] double ComputeMeanSsim(const std::vector<float>& img_a,
                                     const std::vector<float>& img_b, std::uint32_t width,
                                     std::uint32_t height, std::uint32_t margin) noexcept {
  constexpr double k_c1 = 0.01 * 0.01;
  constexpr double k_c2 = 0.03 * 0.03;
  constexpr std::uint32_t k_win = 8U;

  double ssim_sum = 0.0;
  std::uint64_t count = 0U;
  for (std::uint32_t y0 = margin; y0 + k_win <= height - margin; y0 += k_win) {
    for (std::uint32_t x0 = margin; x0 + k_win <= width - margin; x0 += k_win) {
      double mean_a = 0.0;
      double mean_b = 0.0;
      for (std::uint32_t dy = 0U; dy < k_win; ++dy) {
        for (std::uint32_t dx = 0U; dx < k_win; ++dx) {
          const std::size_t idx =
              (static_cast<std::size_t>(y0 + dy) * width) + static_cast<std::size_t>(x0 + dx);
          mean_a += static_cast<double>(img_a[idx]);
          mean_b += static_cast<double>(img_b[idx]);
        }
      }
      const auto n = static_cast<double>(k_win * k_win);
      mean_a /= n;
      mean_b /= n;

      double var_a = 0.0;
      double var_b = 0.0;
      double cov_ab = 0.0;
      for (std::uint32_t dy = 0U; dy < k_win; ++dy) {
        for (std::uint32_t dx = 0U; dx < k_win; ++dx) {
          const std::size_t idx =
              (static_cast<std::size_t>(y0 + dy) * width) + static_cast<std::size_t>(x0 + dx);
          const double da = static_cast<double>(img_a[idx]) - mean_a;
          const double db = static_cast<double>(img_b[idx]) - mean_b;
          var_a += da * da;
          var_b += db * db;
          cov_ab += da * db;
        }
      }
      var_a /= (n - 1.0);
      var_b /= (n - 1.0);
      cov_ab /= (n - 1.0);

      const double num = (2.0 * mean_a * mean_b + k_c1) * (2.0 * cov_ab + k_c2);
      const double den = (mean_a * mean_a + mean_b * mean_b + k_c1) * (var_a + var_b + k_c2);
      ssim_sum += (den > 0.0) ? (num / den) : 1.0;
      ++count;
    }
  }
  return (count > 0U) ? (ssim_sum / static_cast<double>(count)) : 0.0;
}

using MallocLoggerFn = void (*)(std::uint32_t type, std::uintptr_t arg1, std::uintptr_t arg2,
                                std::uintptr_t arg3, std::uintptr_t result,
                                std::uint32_t num_hot_frames_to_skip);
extern "C" MallocLoggerFn malloc_logger;

struct ScopedThreadAllocCounter {
  static inline std::atomic<pthread_t> target_thread{nullptr};
  static inline std::atomic<std::uint64_t> alloc_count{0U};
  static inline MallocLoggerFn prev_logger = nullptr;

  static void Hook(std::uint32_t type, std::uintptr_t arg1, std::uintptr_t arg2,
                   std::uintptr_t arg3, std::uintptr_t result, std::uint32_t skip) {
    if (prev_logger != nullptr) {
      prev_logger(type, arg1, arg2, arg3, result, skip);
    }
    // MALLOC_LOG_TYPE_ALLOCATE == 2
    if ((type & 2U) != 0U && pthread_self() == target_thread.load(std::memory_order_relaxed)) {
      alloc_count.fetch_add(1U, std::memory_order_relaxed);
    }
  }

  ScopedThreadAllocCounter() {
    alloc_count.store(0U, std::memory_order_relaxed);
    target_thread.store(pthread_self(), std::memory_order_release);
    prev_logger = malloc_logger;
    malloc_logger = &Hook;
  }

  ~ScopedThreadAllocCounter() {
    malloc_logger = prev_logger;
    target_thread.store(nullptr, std::memory_order_release);
  }

  [[nodiscard]] std::uint64_t Count() const noexcept {
    return alloc_count.load(std::memory_order_acquire);
  }
};

[[nodiscard]] bool CommitAndTimeCommandBuffer(Metal4Context& ctx, id<MTL4CommandBuffer> cb,
                                              double* out_gpu_ms) {
  return NeuralOpticalFlowEstimator::CommitAndTimeCommandBufferForTesting(&ctx, (__bridge void*)cb,
                                                                          out_gpu_ms);
}

}  // namespace

// =============================================================================
// 1. Sandbox-Safe Contract Tests (CVar, Telemetry, TitleProfile, Emulator, VRR)
// =============================================================================

TEST_CASE("Sprint 12 gpu.neural_optical_flow CVar, TitleProfile, Telemetry & Emulator contract",
          "[gpu][metal4][runtime][sprint12][neural_flow]") {
  auto& reg = xello::base::CVarRegistry::Instance();
  reg.ResetForTesting();

  RegisterMetalFxCVars();
  const MetalFxCVarSettings defaults = GetMetalFxCVarSettings();
  REQUIRE_FALSE(defaults.neural_optical_flow);
  REQUIRE_FALSE(defaults.frame_interpolation);
  REQUIRE(defaults.upscaler == "spatial");

  REQUIRE(reg.Set<bool>("gpu.neural_optical_flow", true));
  REQUIRE(GetMetalFxCVarSettings().neural_optical_flow);

  // Verify TitleProfile override handling for gpu.neural_optical_flow.
  const auto prof_res = xello::runtime::TitleProfile::ParseFromString(R"TOML(
title_name = "Neural Flow Test Title"
title_id = "4D5307E6"
[cvars.gpu]
neural_optical_flow = true
upscaler = "temporal"
)TOML");
  REQUIRE(prof_res.ok);

  xello::runtime::HostCapabilityProbe m6_probe{};
  m6_probe.has_metal4_gpu = true;
  m6_probe.supports_apple9 = true;
  m6_probe.supports_apple10 = true;
  m6_probe.supports_apple11 = true;
  m6_probe.supports_metal4 = true;
  m6_probe.supports_metalfx4 = true;
  m6_probe.unified_memory_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
  m6_probe.super_cores = 2U;
  m6_probe.performance_cores = 4U;
  m6_probe.efficiency_cores = 6U;

  const auto tier_no_prof = xello::runtime::RecommendHostTierDefaults(m6_probe);
  REQUIRE_FALSE(tier_no_prof.neural_optical_flow);
  REQUIRE(tier_no_prof.supports_neural_accelerators);

  const auto tier_with_prof =
      xello::runtime::RecommendHostTierDefaults(m6_probe, nullptr, &prof_res.profile);
  REQUIRE(tier_with_prof.neural_optical_flow);
  REQUIRE(tier_with_prof.neural_optical_flow_overridden);

  // Verify Emulator Set/IsNeuralOpticalFlowEnabled & TelemetrySnapshot JSON schema.
  reg.ResetForTesting();
  RegisterMetalFxCVars();

  xello::runtime::Emulator emu;
  xello::runtime::EmulatorConfig ecfg{};
  ecfg.gpu_backend = xello::runtime::GpuBackendKind::kNull;
  ecfg.audio_backend = xello::runtime::AudioBackendKind::kNull;
  ecfg.input_backend = xello::runtime::InputBackendKind::kNull;
  ecfg.network_backend = xello::runtime::NetworkBackendKind::kNull;
  ecfg.enable_aot_cache = false;
  ecfg.enable_vblank_thread = false;
  ecfg.enable_audio_pump = false;
  REQUIRE(emu.Initialize(ecfg));
  REQUIRE_FALSE(emu.IsNeuralOpticalFlowEnabled());

  emu.SetNeuralOpticalFlowEnabled(true);
  REQUIRE(emu.IsNeuralOpticalFlowEnabled());

  const xello::runtime::TelemetrySnapshot snap = emu.CaptureTelemetry();
  CHECK(snap.neural_optical_flow_enabled);
  CHECK_FALSE(snap.neural_optical_flow_active);
  CHECK(snap.metalfx_optical_flow_passes == 0U);
  CHECK(snap.metalfx_last_optical_flow_gpu_ms == Approx(0.0));

  const std::string json = xello::runtime::FormatTelemetryJson(snap);
  CHECK(json.find("\"neural_optical_flow_enabled\":true") != std::string::npos);
  CHECK(json.find("\"neural_optical_flow_active\":false") != std::string::npos);
  CHECK(json.find("\"metalfx_optical_flow_passes\":0") != std::string::npos);
  CHECK(json.find("\"metalfx_last_optical_flow_gpu_ms\":0.000") != std::string::npos);

  // Verify SyncRuntimeCVarsToSubsystems pulls gpu.neural_optical_flow.
  REQUIRE(
      reg.Set<bool>("gpu.neural_optical_flow", false, xello::base::CVarSource::kRuntimeOverride));
  emu.SyncRuntimeCVarsToSubsystems();
  CHECK_FALSE(emu.IsNeuralOpticalFlowEnabled());

  emu.Shutdown();
  reg.ResetForTesting();
  RegisterMetalFxCVars();
}

TEST_CASE("Sprint 12 ProMotion VRR frame-interpolation cadence paces 30->60 Hz and 60->120 Hz",
          "[gpu][metal4][display][sprint12]") {
  const auto r30_off = FrameRateRangeConfig::ForFrameInterpolation(30U, false, 30.0F, 120.0F);
  REQUIRE(r30_off.preferred_hz == Approx(30.0F));

  const auto r30_on = FrameRateRangeConfig::ForFrameInterpolation(30U, true, 30.0F, 120.0F);
  REQUIRE(r30_on.IsValid());
  REQUIRE(r30_on.preferred_hz == Approx(60.0F));

  const auto r60_on = FrameRateRangeConfig::ForFrameInterpolation(60U, true, 30.0F, 120.0F);
  REQUIRE(r60_on.IsValid());
  REQUIRE(r60_on.preferred_hz == Approx(120.0F));

  const auto r120_on = FrameRateRangeConfig::ForFrameInterpolation(120U, true, 30.0F, 120.0F);
  REQUIRE(r120_on.IsValid());
  REQUIRE(r120_on.preferred_hz == Approx(120.0F));

  Metal4DisplayLink link;
  link.SetTargetFps(30U);
  REQUIRE(link.FrameRateRange().preferred_hz == Approx(30.0F));
  link.SetFrameInterpolationPacing(true);
  REQUIRE(link.IsFrameInterpolationPacingEnabled());
  REQUIRE(link.FrameRateRange().preferred_hz == Approx(60.0F));
  link.SetFrameInterpolationPacing(false);
  REQUIRE_FALSE(link.IsFrameInterpolationPacingEnabled());
  REQUIRE(link.FrameRateRange().preferred_hz == Approx(30.0F));
}

// =============================================================================
// 2. Live Apple M5/M6 (Apple10+) Metal 4.1 Neural Optical Flow Tests & KPIs
// =============================================================================

TEST_CASE("Sprint 12 Apple9 zero-cost bypass hook works deterministically on live Metal 4.1 host",
          "[gpu][metal4][sprint12][neural_flow]") {
  if (!RequireLiveMetal4Apple10Device()) {
    SKIP("Live Apple10+ Metal 4.1 device not available in sandbox");
  }

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(nullptr));

  NeuralOpticalFlowEstimator estimator;
  NeuralOpticalFlowConfig cfg{};
  cfg.force_disable_neural_accelerators = true;
  REQUIRE(estimator.Initialize(&ctx, cfg));

  CHECK_FALSE(estimator.IsHardwareSupported());
  CHECK_FALSE(estimator.IsActive());
  CHECK(estimator.MotionTextureHandle() == nullptr);
  CHECK(estimator.ReactiveMaskTextureHandle() == nullptr);

  const auto ml_probe = estimator.ProbeMlEncoderCapabilities();
  CHECK(ml_probe.has_device);
  CHECK_FALSE(ml_probe.supports_apple10);
  CHECK_FALSE(ml_probe.ml_command_encoder_available);

  // Zero-cost bypass does not touch GPU resources or command buffers.
  const auto res = estimator.Encode(nullptr, nullptr);
  CHECK(res.ok);
  CHECK(res.bypassed);
  CHECK(res.should_reset_history);
  CHECK(res.motion_texture == nullptr);
  CHECK(res.reactive_mask_texture == nullptr);
  CHECK(estimator.Stats().bypassed_apple9_calls == 1U);
  CHECK(estimator.Stats().passes_encoded == 0U);
  CHECK(estimator.Stats().resolution_reallocations == 0U);

  estimator.Shutdown();
  ctx.Shutdown();
}

TEST_CASE("Sprint 12 MTL4MachineLearningCommandEncoder & 64B stride ML tensor capability probe",
          "[gpu][metal4][sprint12][neural_flow]") {
  if (!RequireLiveMetal4Apple10Device()) {
    SKIP("Live Apple10+ Metal 4.1 device not available in sandbox");
  }

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(nullptr));

  NeuralOpticalFlowEstimator estimator;
  REQUIRE(estimator.Initialize(&ctx));
  REQUIRE(estimator.IsHardwareSupported());
  REQUIRE(estimator.IsActive());

  const MlEncoderCapabilityProbe probe = estimator.ProbeMlEncoderCapabilities();
  INFO("ML encoder probe: " << probe.status_summary);
  CHECK(probe.has_device);
  CHECK(probe.supports_apple10);
  CHECK(probe.ml_command_encoder_available);
  CHECK(probe.ml_tensor_64b_stride_valid);
  CHECK(probe.intermediates_heap_allocatable);
  CHECK_FALSE(probe.optional_package_loaded);

  // Verify non-existent optional .mtlpackage fails cleanly without crashing or leaking.
  std::string err;
  CHECK_FALSE(
      estimator.LoadOptionalMlPackage("/tmp/nonexistent_xello_optflow.mtlpackage", "main", &err));
  CHECK_FALSE(err.empty());
  CHECK_FALSE(estimator.HasLoadedMlPackage());

  estimator.Shutdown();
  ctx.Shutdown();
}

TEST_CASE("Sprint 12 MXFP8 & MXFP4 neural optical flow recovers (+8,-4), HUD mask & scene cut",
          "[gpu][metal4][sprint12][neural_flow]") {
  if (!RequireLiveMetal4Apple10Device()) {
    SKIP("Live Apple10+ Metal 4.1 device not available in sandbox");
  }

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(nullptr));
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  REQUIRE(device != nil);

  constexpr std::uint32_t k_w = 512U;
  constexpr std::uint32_t k_h = 288U;
  constexpr float k_shift_x = 8.0F;
  constexpr float k_shift_y = -4.0F;
  // MTLFXFrameInterpolator backward convention: moving (+8, -4) -> motion vector (-8, +4).
  constexpr float k_expected_mv_x = -k_shift_x;
  constexpr float k_expected_mv_y = -k_shift_y;

  const std::size_t color_row = AlignUp256(static_cast<std::size_t>(k_w) * 8U);
  const std::size_t mv_row = AlignUp256(static_cast<std::size_t>(k_w) * 4U);
  const std::size_t react_row = AlignUp256(static_cast<std::size_t>(k_w));

  @autoreleasepool {
    MTLTextureDescriptor* ctd =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                           width:k_w
                                                          height:k_h
                                                       mipmapped:NO];
    ctd.storageMode = MTLStorageModePrivate;
    ctd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    ctd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;

    id<MTLTexture> tex_f0 = [device newTextureWithDescriptor:ctd];
    id<MTLTexture> tex_f1 = [device newTextureWithDescriptor:ctd];
    id<MTLTexture> tex_cut = [device newTextureWithDescriptor:ctd];
    REQUIRE(tex_f0 != nil);
    REQUIRE(tex_f1 != nil);
    REQUIRE(tex_cut != nil);

    constexpr MTLResourceOptions k_shared =
        MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    id<MTLBuffer> up_f0 = [device newBufferWithLength:(color_row * k_h) options:k_shared];
    id<MTLBuffer> up_f1 = [device newBufferWithLength:(color_row * k_h) options:k_shared];
    id<MTLBuffer> up_cut = [device newBufferWithLength:(color_row * k_h) options:k_shared];
    id<MTLBuffer> rb_mv = [device newBufferWithLength:(mv_row * k_h) options:k_shared];
    id<MTLBuffer> rb_react = [device newBufferWithLength:(react_row * k_h) options:k_shared];
    REQUIRE(up_f0 != nil);
    REQUIRE(up_f1 != nil);
    REQUIRE(up_cut != nil);
    REQUIRE(rb_mv != nil);
    REQUIRE(rb_react != nil);

    FillSyntheticSceneRgba16F(up_f0.contents, color_row, k_w, k_h, 0.0F, 0.0F,
                              /*draw_static_hud=*/true, /*invert_scene_cut=*/false);
    FillSyntheticSceneRgba16F(up_f1.contents, color_row, k_w, k_h, k_shift_x, k_shift_y,
                              /*draw_static_hud=*/true, /*invert_scene_cut=*/false);
    FillSyntheticSceneRgba16F(up_cut.contents, color_row, k_w, k_h, 0.0F, 0.0F,
                              /*draw_static_hud=*/false, /*invert_scene_cut=*/true);

    MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
    rsd.initialCapacity = 10U;
    NSError* rs_err = nil;
    id<MTLResidencySet> local_rs = [device newResidencySetWithDescriptor:rsd error:&rs_err];
    REQUIRE(local_rs != nil);
    for (id<MTLAllocation> a in
         @[ tex_f0, tex_f1, tex_cut, up_f0, up_f1, up_cut, rb_mv, rb_react ]) {
      [local_rs addAllocation:a];
    }
    [local_rs commit];

    id<MTL4CommandAllocator> alloc = [device newCommandAllocator];
    id<MTL4CommandBuffer> cb = [device newCommandBuffer];
    REQUIRE(alloc != nil);
    REQUIRE(cb != nil);

    // Upload all 3 synthetic frames once.
    [alloc reset];
    [cb beginCommandBufferWithAllocator:alloc];
    [cb useResidencySet:local_rs];
    id<MTL4ComputeCommandEncoder> up_enc = [cb computeCommandEncoder];
    auto upload_tex = [&](id<MTLBuffer> buf, id<MTLTexture> tex) {
      [up_enc copyFromBuffer:buf
                 sourceOffset:0
            sourceBytesPerRow:color_row
          sourceBytesPerImage:(color_row * k_h)
                   sourceSize:MTLSizeMake(k_w, k_h, 1)
                    toTexture:tex
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
    };
    upload_tex(up_f0, tex_f0);
    upload_tex(up_f1, tex_f1);
    upload_tex(up_cut, tex_cut);
    [up_enc endEncoding];
    [cb endCommandBuffer];
    REQUIRE(CommitAndTimeCommandBuffer(ctx, cb, nullptr));

    auto verify_precision = [&](NeuralFlowPrecision precision, float max_err_px) {
      NeuralOpticalFlowEstimator estimator;
      NeuralOpticalFlowConfig cfg{};
      cfg.precision = precision;
      REQUIRE(estimator.Initialize(&ctx, cfg));
      REQUIRE(estimator.EnsureResources(k_w, k_h));

      // Frame 0 (history seed -> reset).
      [alloc reset];
      [cb beginCommandBufferWithAllocator:alloc];
      [cb useResidencySet:local_rs];
      const auto r0 = estimator.Encode((__bridge void*)cb, (__bridge void*)tex_f0,
                                       /*force_reset_history=*/true);
      REQUIRE(r0.ok);
      REQUIRE_FALSE(r0.bypassed);
      REQUIRE(r0.should_reset_history);
      [cb endCommandBuffer];
      REQUIRE(CommitAndTimeCommandBuffer(ctx, cb, nullptr));

      // Frame 1 (translated by +8, -4 with static HUD overlay).
      [alloc reset];
      [cb beginCommandBufferWithAllocator:alloc];
      [cb useResidencySet:local_rs];
      const auto r1 = estimator.Encode((__bridge void*)cb, (__bridge void*)tex_f1,
                                       /*force_reset_history=*/false);
      REQUIRE(r1.ok);
      REQUIRE(r1.motion_texture != nullptr);
      REQUIRE(r1.reactive_mask_texture != nullptr);

      id<MTL4ComputeCommandEncoder> rb_enc = [cb computeCommandEncoder];
      [rb_enc barrierAfterQueueStages:MTLStageDispatch
                         beforeStages:MTLStageBlit
                    visibilityOptions:MTL4VisibilityOptionDevice];
      [rb_enc copyFromTexture:(__bridge id<MTLTexture>)r1.motion_texture
                       sourceSlice:0
                       sourceLevel:0
                      sourceOrigin:MTLOriginMake(0, 0, 0)
                        sourceSize:MTLSizeMake(k_w, k_h, 1)
                          toBuffer:rb_mv
                 destinationOffset:0
            destinationBytesPerRow:mv_row
          destinationBytesPerImage:(mv_row * k_h)];
      [rb_enc copyFromTexture:(__bridge id<MTLTexture>)r1.reactive_mask_texture
                       sourceSlice:0
                       sourceLevel:0
                      sourceOrigin:MTLOriginMake(0, 0, 0)
                        sourceSize:MTLSizeMake(k_w, k_h, 1)
                          toBuffer:rb_react
                 destinationOffset:0
            destinationBytesPerRow:react_row
          destinationBytesPerImage:(react_row * k_h)];
      [rb_enc endEncoding];
      [cb endCommandBuffer];
      REQUIRE(CommitAndTimeCommandBuffer(ctx, cb, nullptr));

      const auto sc1 = estimator.ReadLastSceneCutStatus();
      CHECK_FALSE(sc1.should_reset_history);
      CHECK(sc1.l1_delta < cfg.scene_cut_threshold);

      // Evaluate interior moving background region (left half, away from borders and HUD).
      double sum_mv_x = 0.0;
      double sum_mv_y = 0.0;
      double sum_err_x = 0.0;
      double sum_err_y = 0.0;
      double sum_bg_reactive = 0.0;
      std::uint64_t bg_count = 0U;

      const auto* mv_base = static_cast<const std::uint8_t*>(rb_mv.contents);
      const auto* react_base = static_cast<const std::uint8_t*>(rb_react.contents);
      for (std::uint32_t y = 40U; y < k_h - 40U; ++y) {
        const auto* mv_p = reinterpret_cast<const std::uint16_t*>(
            mv_base + (static_cast<std::size_t>(y) * mv_row));
        const auto* react_p = react_base + (static_cast<std::size_t>(y) * react_row);
        for (std::uint32_t x = 40U; x < k_w / 2U; ++x) {
          const float vx = HalfBitsToFloat(mv_p[(x * 2U) + 0U]);
          const float vy = HalfBitsToFloat(mv_p[(x * 2U) + 1U]);
          sum_mv_x += vx;
          sum_mv_y += vy;
          sum_err_x += std::fabs(vx - k_expected_mv_x);
          sum_err_y += std::fabs(vy - k_expected_mv_y);
          sum_bg_reactive += static_cast<double>(react_p[x]) / 255.0;
          ++bg_count;
        }
      }
      REQUIRE(bg_count > 0U);
      const double mean_vx = sum_mv_x / static_cast<double>(bg_count);
      const double mean_vy = sum_mv_y / static_cast<double>(bg_count);
      const double mae_x = sum_err_x / static_cast<double>(bg_count);
      const double mae_y = sum_err_y / static_cast<double>(bg_count);
      const double mean_bg_react = sum_bg_reactive / static_cast<double>(bg_count);

      INFO("Precision=" << NeuralFlowPrecisionName(precision) << " mean_mv=(" << mean_vx << ", "
                        << mean_vy << ") mae=(" << mae_x << ", " << mae_y
                        << ") bg_react=" << mean_bg_react);
      CHECK(mean_vx == Approx(k_expected_mv_x).margin(max_err_px));
      CHECK(mean_vy == Approx(k_expected_mv_y).margin(max_err_px));
      CHECK(mae_x < max_err_px);
      CHECK(mae_y < max_err_px);
      CHECK(mean_bg_react < 0.15);

      // Verify static HUD overlay pixels (upper-right box) are strongly flagged in reactive mask.
      const std::uint32_t hud_x0 = (k_w * 3U) / 4U;
      const std::uint32_t hud_x1 = std::min(k_w - 16U, hud_x0 + 96U);
      const std::uint32_t hud_y0 = 24U;
      const std::uint32_t hud_y1 = std::min(k_h - 16U, hud_y0 + 64U);
      std::uint64_t hud_flagged = 0U;
      std::uint64_t hud_total = 0U;
      double hud_react_max = 0.0;
      for (std::uint32_t y = hud_y0 + 4U; y < hud_y1 - 4U; ++y) {
        const auto* react_p = react_base + (static_cast<std::size_t>(y) * react_row);
        for (std::uint32_t x = hud_x0 + 4U; x < hud_x1 - 4U; ++x) {
          const double rval = static_cast<double>(react_p[x]) / 255.0;
          hud_react_max = std::max(hud_react_max, rval);
          if (rval >= 0.5) {
            ++hud_flagged;
          }
          ++hud_total;
        }
      }
      REQUIRE(hud_total > 0U);
      const double hud_flag_ratio =
          static_cast<double>(hud_flagged) / static_cast<double>(hud_total);
      INFO("HUD reactive max=" << hud_react_max << " flagged_ratio=" << hud_flag_ratio);
      CHECK(hud_react_max > 0.85);
      CHECK(hud_flag_ratio > 0.25);

      // Frame 2: Hard scene cut -> should_reset_history == true & zeroed motion.
      [alloc reset];
      [cb beginCommandBufferWithAllocator:alloc];
      [cb useResidencySet:local_rs];
      const auto r2 = estimator.Encode((__bridge void*)cb, (__bridge void*)tex_cut,
                                       /*force_reset_history=*/false);
      REQUIRE(r2.ok);
      id<MTL4ComputeCommandEncoder> rb_cut = [cb computeCommandEncoder];
      [rb_cut barrierAfterQueueStages:MTLStageDispatch
                         beforeStages:MTLStageBlit
                    visibilityOptions:MTL4VisibilityOptionDevice];
      [rb_cut copyFromTexture:(__bridge id<MTLTexture>)r2.motion_texture
                       sourceSlice:0
                       sourceLevel:0
                      sourceOrigin:MTLOriginMake(k_w / 2U, k_h / 2U, 0)
                        sourceSize:MTLSizeMake(1, 1, 1)
                          toBuffer:rb_mv
                 destinationOffset:0
            destinationBytesPerRow:mv_row
          destinationBytesPerImage:mv_row];
      [rb_cut copyFromTexture:(__bridge id<MTLTexture>)r2.reactive_mask_texture
                       sourceSlice:0
                       sourceLevel:0
                      sourceOrigin:MTLOriginMake(k_w / 2U, k_h / 2U, 0)
                        sourceSize:MTLSizeMake(1, 1, 1)
                          toBuffer:rb_react
                 destinationOffset:0
            destinationBytesPerRow:react_row
          destinationBytesPerImage:react_row];
      [rb_cut endEncoding];
      [cb endCommandBuffer];
      REQUIRE(CommitAndTimeCommandBuffer(ctx, cb, nullptr));

      const auto sc2 = estimator.ReadLastSceneCutStatus();
      INFO("Scene-cut L1 delta=" << sc2.l1_delta);
      CHECK(sc2.should_reset_history);
      CHECK(sc2.l1_delta >= cfg.scene_cut_threshold);
      const auto* cut_mv = static_cast<const std::uint16_t*>(rb_mv.contents);
      CHECK(HalfBitsToFloat(cut_mv[0]) == Approx(0.0F).margin(1e-4F));
      CHECK(HalfBitsToFloat(cut_mv[1]) == Approx(0.0F).margin(1e-4F));
      CHECK(static_cast<const std::uint8_t*>(rb_react.contents)[0] == 255U);

      estimator.Shutdown();
    };

    verify_precision(NeuralFlowPrecision::kMxFp8, 0.50F);
    verify_precision(NeuralFlowPrecision::kMxFp4, 0.75F);
  }

  ctx.Shutdown();
}

TEST_CASE("Sprint 12 Neural Optical Flow -> MTL4FXFrameInterpolator midpoint SSIM & TemporalScaler",
          "[gpu][metal4][metalfx][sprint12][neural_flow]") {
  if (!RequireLiveMetal4Apple10Device()) {
    SKIP("Live Apple10+ Metal 4.1 device not available in sandbox");
  }

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(nullptr));
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  REQUIRE(device != nil);

  MetalFxPresenter presenter;
  REQUIRE(presenter.Initialize(&ctx));
  REQUIRE(presenter.Capabilities().supports_frame_interpolator_mtl4fx);
  REQUIRE(presenter.Capabilities().supports_temporal_mtl4fx);

  NeuralOpticalFlowEstimator estimator;
  REQUIRE(estimator.Initialize(&ctx));

  constexpr std::uint32_t k_w = 640U;
  constexpr std::uint32_t k_h = 360U;
  constexpr float k_shift_x = 8.0F;
  constexpr float k_shift_y = -4.0F;

  const std::size_t color_row = AlignUp256(static_cast<std::size_t>(k_w) * 8U);
  const std::size_t depth_row = AlignUp256(static_cast<std::size_t>(k_w) * 4U);

  @autoreleasepool {
    auto make_priv = [&](MTLPixelFormat fmt, std::uint32_t w, std::uint32_t h,
                         MTLTextureUsage usage) -> id<MTLTexture> {
      MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                    width:w
                                                                                   height:h
                                                                                mipmapped:NO];
      td.storageMode = MTLStorageModePrivate;
      td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
      td.usage = usage;
      return [device newTextureWithDescriptor:td];
    };

    constexpr MTLTextureUsage k_rw =
        MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    id<MTLTexture> tex_f0 = make_priv(MTLPixelFormatRGBA16Float, k_w, k_h, k_rw);
    id<MTLTexture> tex_f1 = make_priv(MTLPixelFormatRGBA16Float, k_w, k_h, k_rw);
    id<MTLTexture> tex_f2 = make_priv(MTLPixelFormatRGBA16Float, k_w, k_h, k_rw);
    id<MTLTexture> tex_depth = make_priv(MTLPixelFormatDepth32Float, k_w, k_h,
                                         MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget);
    id<MTLTexture> tex_interp = make_priv(MTLPixelFormatRGBA16Float, k_w, k_h, k_rw);
    id<MTLTexture> tex_temporal = make_priv(MTLPixelFormatRGBA16Float, k_w * 2U, k_h * 2U, k_rw);
    REQUIRE(tex_f0 != nil);
    REQUIRE(tex_f1 != nil);
    REQUIRE(tex_f2 != nil);
    REQUIRE(tex_depth != nil);
    REQUIRE(tex_interp != nil);
    REQUIRE(tex_temporal != nil);

    constexpr MTLResourceOptions k_shared =
        MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    id<MTLBuffer> up_f0 = [device newBufferWithLength:(color_row * k_h) options:k_shared];
    id<MTLBuffer> up_f1 = [device newBufferWithLength:(color_row * k_h) options:k_shared];
    id<MTLBuffer> up_f2 = [device newBufferWithLength:(color_row * k_h) options:k_shared];
    id<MTLBuffer> up_depth = [device newBufferWithLength:(depth_row * k_h) options:k_shared];
    id<MTLBuffer> rb_interp = [device newBufferWithLength:(color_row * k_h) options:k_shared];
    id<MTLBuffer> rb_temp = [device newBufferWithLength:256U options:k_shared];
    REQUIRE(up_f0 != nil);
    REQUIRE(up_f1 != nil);
    REQUIRE(up_f2 != nil);
    REQUIRE(up_depth != nil);
    REQUIRE(rb_interp != nil);
    REQUIRE(rb_temp != nil);

    FillSyntheticSceneRgba16F(up_f0.contents, color_row, k_w, k_h, 0.0F, 0.0F,
                              /*draw_static_hud=*/false);
    FillSyntheticSceneRgba16F(up_f1.contents, color_row, k_w, k_h, k_shift_x, k_shift_y,
                              /*draw_static_hud=*/false);
    FillSyntheticSceneRgba16F(up_f2.contents, color_row, k_w, k_h, 2.0F * k_shift_x,
                              2.0F * k_shift_y, /*draw_static_hud=*/false);
    for (std::uint32_t y = 0U; y < k_h; ++y) {
      auto* row = reinterpret_cast<float*>(static_cast<std::uint8_t*>(up_depth.contents) +
                                           (static_cast<std::size_t>(y) * depth_row));
      std::fill(row, row + k_w, 0.5F);
    }

    MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
    rsd.initialCapacity = 16U;
    NSError* rs_err = nil;
    id<MTLResidencySet> local_rs = [device newResidencySetWithDescriptor:rsd error:&rs_err];
    REQUIRE(local_rs != nil);
    for (id<MTLAllocation> a in @[
           tex_f0, tex_f1, tex_f2, tex_depth, tex_interp, tex_temporal, up_f0, up_f1, up_f2,
           up_depth, rb_interp, rb_temp
         ]) {
      [local_rs addAllocation:a];
    }
    [local_rs commit];

    FrameInterpolatorDesc idesc{};
    idesc.input_width = k_w;
    idesc.input_height = k_h;
    idesc.output_width = k_w;
    idesc.output_height = k_h;
    idesc.color_format = PresentPixelFormat::kRgba16Float;
    idesc.output_format = PresentPixelFormat::kRgba16Float;
    idesc.depth_format = PresentPixelFormat::kDepth32Float;
    idesc.motion_format = PresentPixelFormat::kRg16Float;
    idesc.requires_prev_color_texture = false;
    REQUIRE(presenter.EnsureFrameInterpolator(idesc));

    TemporalScalerDesc tdesc{};
    tdesc.input_width = k_w;
    tdesc.input_height = k_h;
    tdesc.output_width = k_w * 2U;
    tdesc.output_height = k_h * 2U;
    tdesc.color_format = PresentPixelFormat::kRgba16Float;
    tdesc.depth_format = PresentPixelFormat::kDepth32Float;
    tdesc.motion_format = PresentPixelFormat::kRg16Float;
    tdesc.output_format = PresentPixelFormat::kRgba16Float;
    tdesc.reactive_mask_format = PresentPixelFormat::kR8Unorm;
    tdesc.reactive_mask_enabled = true;
    tdesc.input_content_min_scale = 1.0F;
    tdesc.input_content_max_scale = 3.0F;
    REQUIRE(presenter.EnsureTemporalScaler(tdesc));

    id<MTL4CommandAllocator> alloc = [device newCommandAllocator];
    id<MTL4CommandBuffer> cb = [device newCommandBuffer];

    // Upload inputs once.
    [alloc reset];
    [cb beginCommandBufferWithAllocator:alloc];
    [cb useResidencySet:local_rs];
    id<MTL4ComputeCommandEncoder> up_enc = [cb computeCommandEncoder];
    [up_enc copyFromBuffer:up_f0
               sourceOffset:0
          sourceBytesPerRow:color_row
        sourceBytesPerImage:(color_row * k_h)
                 sourceSize:MTLSizeMake(k_w, k_h, 1)
                  toTexture:tex_f0
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
    [up_enc copyFromBuffer:up_f1
               sourceOffset:0
          sourceBytesPerRow:color_row
        sourceBytesPerImage:(color_row * k_h)
                 sourceSize:MTLSizeMake(k_w, k_h, 1)
                  toTexture:tex_f1
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
    [up_enc copyFromBuffer:up_f2
               sourceOffset:0
          sourceBytesPerRow:color_row
        sourceBytesPerImage:(color_row * k_h)
                 sourceSize:MTLSizeMake(k_w, k_h, 1)
                  toTexture:tex_f2
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
    [up_enc copyFromBuffer:up_depth
               sourceOffset:0
          sourceBytesPerRow:depth_row
        sourceBytesPerImage:(depth_row * k_h)
                 sourceSize:MTLSizeMake(k_w, k_h, 1)
                  toTexture:tex_depth
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
    [up_enc endEncoding];
    [cb endCommandBuffer];
    REQUIRE(CommitAndTimeCommandBuffer(ctx, cb, nullptr));

    // Frame 0: seed both neural optical flow and MTL4FXFrameInterpolator history.
    {
      Metal4BarrierTracker tracker;
      tracker.BeginCommandBuffer();
      [alloc reset];
      [cb beginCommandBufferWithAllocator:alloc];
      [cb useResidencySet:local_rs];

      const auto f0 = estimator.Encode((__bridge void*)cb, (__bridge void*)tex_f0, true, &tracker);
      REQUIRE(f0.ok);

      FrameInterpolatorParams ip0{};
      ip0.motion_vector_scale_x = 1.0F;
      ip0.motion_vector_scale_y = 1.0F;
      ip0.should_reset_history = true;
      ip0.depth_reversed = true;
      REQUIRE(presenter.EncodeFrameInterpolation(
          (__bridge void*)cb, (__bridge void*)tex_f0, nullptr, (__bridge void*)tex_depth,
          f0.motion_texture, nullptr, nullptr, (__bridge void*)tex_interp, ip0, &tracker));

      TemporalFrameParams tp0{};
      tp0.motion_vector_scale_x = 1.0F;
      tp0.motion_vector_scale_y = 1.0F;
      tp0.reset = true;
      REQUIRE(presenter.EncodeTemporalUpscale(
          (__bridge void*)cb, (__bridge void*)tex_f0, (__bridge void*)tex_depth, f0.motion_texture,
          f0.reactive_mask_texture, (__bridge void*)tex_temporal, tp0, &tracker));

      tracker.EndCommandBuffer();
      [cb endCommandBuffer];
      REQUIRE(CommitAndTimeCommandBuffer(ctx, cb, nullptr));
    }

    // Frame 1: neural optical flow -> MTL4FXFrameInterpolator (mid-frame) + MTL4FXTemporalScaler.
    {
      Metal4BarrierTracker tracker;
      tracker.BeginCommandBuffer();
      [alloc reset];
      [cb beginCommandBufferWithAllocator:alloc];
      [cb useResidencySet:local_rs];

      const auto f1 = estimator.Encode((__bridge void*)cb, (__bridge void*)tex_f1, false, &tracker);
      REQUIRE(f1.ok);

      FrameInterpolatorParams ip1{};
      ip1.motion_vector_scale_x = 1.0F;
      ip1.motion_vector_scale_y = 1.0F;
      ip1.should_reset_history = false;
      ip1.depth_reversed = true;
      REQUIRE(presenter.EncodeFrameInterpolation(
          (__bridge void*)cb, (__bridge void*)tex_f1, nullptr, (__bridge void*)tex_depth,
          f1.motion_texture, nullptr, nullptr, (__bridge void*)tex_interp, ip1, &tracker));

      TemporalFrameParams tp1{};
      tp1.motion_vector_scale_x = 1.0F;
      tp1.motion_vector_scale_y = 1.0F;
      tp1.reset = false;
      REQUIRE(presenter.EncodeTemporalUpscale(
          (__bridge void*)cb, (__bridge void*)tex_f1, (__bridge void*)tex_depth, f1.motion_texture,
          f1.reactive_mask_texture, (__bridge void*)tex_temporal, tp1, &tracker));

      id<MTL4ComputeCommandEncoder> rb_enc = [cb computeCommandEncoder];
      [rb_enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageFragment)
                         beforeStages:MTLStageBlit
                    visibilityOptions:MTL4VisibilityOptionDevice];
      [rb_enc copyFromTexture:tex_interp
                       sourceSlice:0
                       sourceLevel:0
                      sourceOrigin:MTLOriginMake(0, 0, 0)
                        sourceSize:MTLSizeMake(k_w, k_h, 1)
                          toBuffer:rb_interp
                 destinationOffset:0
            destinationBytesPerRow:color_row
          destinationBytesPerImage:(color_row * k_h)];
      [rb_enc copyFromTexture:tex_temporal
                       sourceSlice:0
                       sourceLevel:0
                      sourceOrigin:MTLOriginMake(k_w, k_h, 0)
                        sourceSize:MTLSizeMake(1, 1, 1)
                          toBuffer:rb_temp
                 destinationOffset:0
            destinationBytesPerRow:256U
          destinationBytesPerImage:256U];
      [rb_enc endEncoding];

      tracker.EndCommandBuffer();
      [cb endCommandBuffer];
      REQUIRE(CommitAndTimeCommandBuffer(ctx, cb, nullptr));
    }

    auto eval_rgb_luma = [](float sx, float sy) {
      const float l = EvalRichSceneLuma(sx, sy);
      const float gr = std::clamp(l * 1.05F, 0.02F, 0.98F);
      const float gg = std::clamp(l * 0.98F, 0.02F, 0.98F);
      const float gb = std::clamp(l * 0.92F, 0.02F, 0.98F);
      return (0.2126F * gr) + (0.7152F * gg) + (0.0722F * gb);
    };

    std::vector<float> f1_out_luma(static_cast<std::size_t>(k_w) * k_h, 0.0F);
    std::vector<float> gt_f1_luma(static_cast<std::size_t>(k_w) * k_h, 0.0F);
    std::vector<float> gt_f2_luma(static_cast<std::size_t>(k_w) * k_h, 0.0F);
    std::vector<float> gt_mid_luma(static_cast<std::size_t>(k_w) * k_h, 0.0F);
    const auto* f1_base = static_cast<const std::uint8_t*>(rb_interp.contents);
    for (std::uint32_t y = 0U; y < k_h; ++y) {
      const auto* row = reinterpret_cast<const std::uint16_t*>(
          f1_base + (static_cast<std::size_t>(y) * color_row));
      for (std::uint32_t x = 0U; x < k_w; ++x) {
        const float r = HalfBitsToFloat(row[(x * 4U) + 0U]);
        const float g = HalfBitsToFloat(row[(x * 4U) + 1U]);
        const float b = HalfBitsToFloat(row[(x * 4U) + 2U]);
        const std::size_t idx = (static_cast<std::size_t>(y) * k_w) + x;
        f1_out_luma[idx] = (0.2126F * r) + (0.7152F * g) + (0.0722F * b);
        gt_f1_luma[idx] =
            eval_rgb_luma(static_cast<float>(x) - k_shift_x, static_cast<float>(y) - k_shift_y);
        gt_f2_luma[idx] = eval_rgb_luma(static_cast<float>(x) - (2.0F * k_shift_x),
                                        static_cast<float>(y) - (2.0F * k_shift_y));
        gt_mid_luma[idx] = eval_rgb_luma(static_cast<float>(x) - (1.5F * k_shift_x),
                                         static_cast<float>(y) - (1.5F * k_shift_y));
      }
    }
    // Verify 2-frame priming cadence with requiresPrevColorTexture == NO: Frame 1 outputs F1
    // passthrough while populating internal history (live presenter skips mid-frame insertion on
    // Frame 0 and Frame 1, enabling synthesized midpoints starting on Frame 2).
    const double f1_passthrough_ssim =
        ComputeMeanSsim(f1_out_luma, gt_f1_luma, k_w, k_h, /*margin=*/24U);
    INFO("Frame 1 priming passthrough SSIM vs F1 = " << f1_passthrough_ssim);
    CHECK(f1_passthrough_ssim > 0.99);

    // Frame 2 (shift +16,-8; midpoint between F1 and F2 is +12,-6): verify steady-state
    // synthesized midpoint frame after 2-frame warmup with requiresPrevColorTexture == NO.
    {
      Metal4BarrierTracker tracker;
      tracker.BeginCommandBuffer();
      [alloc reset];
      [cb beginCommandBufferWithAllocator:alloc];
      [cb useResidencySet:local_rs];

      const auto f2 = estimator.Encode((__bridge void*)cb, (__bridge void*)tex_f2, false, &tracker);
      REQUIRE(f2.ok);

      FrameInterpolatorParams ip2{};
      ip2.motion_vector_scale_x = 1.0F;
      ip2.motion_vector_scale_y = 1.0F;
      ip2.should_reset_history = false;
      ip2.depth_reversed = true;
      REQUIRE(presenter.EncodeFrameInterpolation(
          (__bridge void*)cb, (__bridge void*)tex_f2, nullptr, (__bridge void*)tex_depth,
          f2.motion_texture, nullptr, nullptr, (__bridge void*)tex_interp, ip2, &tracker));

      id<MTL4ComputeCommandEncoder> rb_enc = [cb computeCommandEncoder];
      [rb_enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageFragment)
                         beforeStages:MTLStageBlit
                    visibilityOptions:MTL4VisibilityOptionDevice];
      [rb_enc copyFromTexture:tex_interp
                       sourceSlice:0
                       sourceLevel:0
                      sourceOrigin:MTLOriginMake(0, 0, 0)
                        sourceSize:MTLSizeMake(k_w, k_h, 1)
                          toBuffer:rb_interp
                 destinationOffset:0
            destinationBytesPerRow:color_row
          destinationBytesPerImage:(color_row * k_h)];
      [rb_enc endEncoding];

      tracker.EndCommandBuffer();
      [cb endCommandBuffer];
      REQUIRE(CommitAndTimeCommandBuffer(ctx, cb, nullptr));
    }

    // Compare Frame 2 interpolated mid-frame against F1, F2, and exact midpoint (+12, -6).
    std::vector<float> interp_luma(static_cast<std::size_t>(k_w) * k_h, 0.0F);
    const auto* out_base = static_cast<const std::uint8_t*>(rb_interp.contents);
    for (std::uint32_t y = 0U; y < k_h; ++y) {
      const auto* row = reinterpret_cast<const std::uint16_t*>(
          out_base + (static_cast<std::size_t>(y) * color_row));
      for (std::uint32_t x = 0U; x < k_w; ++x) {
        const float r = HalfBitsToFloat(row[(x * 4U) + 0U]);
        const float g = HalfBitsToFloat(row[(x * 4U) + 1U]);
        const float b = HalfBitsToFloat(row[(x * 4U) + 2U]);
        const std::size_t idx = (static_cast<std::size_t>(y) * k_w) + x;
        interp_luma[idx] = (0.2126F * r) + (0.7152F * g) + (0.0722F * b);
      }
    }

    const double ssim = ComputeMeanSsim(interp_luma, gt_mid_luma, k_w, k_h, /*margin=*/24U);
    const double ssim_f1 = ComputeMeanSsim(interp_luma, gt_f1_luma, k_w, k_h, /*margin=*/24U);
    const double ssim_f2 = ComputeMeanSsim(interp_luma, gt_f2_luma, k_w, k_h, /*margin=*/24U);
    std::println(
        "[sprint12] MTL4FXFrameInterpolator F1_prime={:.4f} | F2 SSIM: vs_mid={:.4f} vs_f1={:.4f} "
        "vs_f2={:.4f}",
        f1_passthrough_ssim, ssim, ssim_f1, ssim_f2);
    INFO("Interpolated midpoint SSIM = " << ssim << " (vs_f1=" << ssim_f1 << ", vs_f2=" << ssim_f2
                                         << ")");
    CHECK(ssim >= 0.90);
    CHECK(ssim > ssim_f1 + 0.15);
    CHECK(ssim > ssim_f2 + 0.15);

    // Verify MTL4FXTemporalScaler output center sample is valid and non-black.
    const auto* tpx = static_cast<const std::uint16_t*>(rb_temp.contents);
    const float tr = HalfBitsToFloat(tpx[0]);
    const float tg = HalfBitsToFloat(tpx[1]);
    const float tb = HalfBitsToFloat(tpx[2]);
    CHECK(std::isfinite(tr));
    CHECK(std::isfinite(tg));
    CHECK(std::isfinite(tb));
    CHECK(std::max({tr, tg, tb}) > 0.05F);
  }

  estimator.Shutdown();
  presenter.Shutdown();
  ctx.Shutdown();
}

TEST_CASE("Sprint 12 720p Apple M6 GPU latency KPI (<1.0ms flow, <2.0ms combined, 0 warm allocs)",
          "[gpu][metal4][metalfx][sprint12][neural_flow][kpi]") {
  if (!RequireLiveMetal4Apple10Device()) {
    SKIP("Live Apple10+ Metal 4.1 device not available in sandbox");
  }

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(nullptr));
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  REQUIRE(device != nil);

  MetalFxPresenter presenter;
  REQUIRE(presenter.Initialize(&ctx));

  NeuralOpticalFlowEstimator estimator;
  REQUIRE(estimator.Initialize(&ctx));

  constexpr std::uint32_t k_w = 1280U;
  constexpr std::uint32_t k_h = 720U;
  REQUIRE(estimator.EnsureResources(k_w, k_h));
  const std::uint64_t allocs_after_init = estimator.Stats().resolution_reallocations;
  REQUIRE(allocs_after_init == 1U);

  const std::size_t color_row = AlignUp256(static_cast<std::size_t>(k_w) * 8U);
  const std::size_t depth_row = AlignUp256(static_cast<std::size_t>(k_w) * 4U);

  @autoreleasepool {
    auto make_priv = [&](MTLPixelFormat fmt, MTLTextureUsage usage) -> id<MTLTexture> {
      MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                    width:k_w
                                                                                   height:k_h
                                                                                mipmapped:NO];
      td.storageMode = MTLStorageModePrivate;
      td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
      td.usage = usage;
      return [device newTextureWithDescriptor:td];
    };

    constexpr MTLTextureUsage k_rw =
        MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    id<MTLTexture> tex_f0 = make_priv(MTLPixelFormatRGBA16Float, k_rw);
    id<MTLTexture> tex_f1 = make_priv(MTLPixelFormatRGBA16Float, k_rw);
    id<MTLTexture> tex_depth = make_priv(MTLPixelFormatDepth32Float,
                                         MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget);
    id<MTLTexture> tex_interp = make_priv(MTLPixelFormatRGBA16Float, k_rw);
    REQUIRE(tex_f0 != nil);
    REQUIRE(tex_f1 != nil);
    REQUIRE(tex_depth != nil);
    REQUIRE(tex_interp != nil);

    constexpr MTLResourceOptions k_shared =
        MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    id<MTLBuffer> up_f0 = [device newBufferWithLength:(color_row * k_h) options:k_shared];
    id<MTLBuffer> up_f1 = [device newBufferWithLength:(color_row * k_h) options:k_shared];
    id<MTLBuffer> up_depth = [device newBufferWithLength:(depth_row * k_h) options:k_shared];
    FillSyntheticSceneRgba16F(up_f0.contents, color_row, k_w, k_h, 0.0F, 0.0F, true);
    FillSyntheticSceneRgba16F(up_f1.contents, color_row, k_w, k_h, 8.0F, -4.0F, true);
    for (std::uint32_t y = 0U; y < k_h; ++y) {
      auto* row = reinterpret_cast<float*>(static_cast<std::uint8_t*>(up_depth.contents) +
                                           (static_cast<std::size_t>(y) * depth_row));
      std::fill(row, row + k_w, 0.5F);
    }

    MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
    rsd.initialCapacity = 8U;
    NSError* rs_err = nil;
    id<MTLResidencySet> local_rs = [device newResidencySetWithDescriptor:rsd error:&rs_err];
    REQUIRE(local_rs != nil);
    for (id<MTLAllocation> a in
         @[ tex_f0, tex_f1, tex_depth, tex_interp, up_f0, up_f1, up_depth ]) {
      [local_rs addAllocation:a];
    }
    [local_rs commit];

    FrameInterpolatorDesc idesc{};
    idesc.input_width = k_w;
    idesc.input_height = k_h;
    idesc.output_width = k_w;
    idesc.output_height = k_h;
    idesc.color_format = PresentPixelFormat::kRgba16Float;
    idesc.output_format = PresentPixelFormat::kRgba16Float;
    idesc.depth_format = PresentPixelFormat::kDepth32Float;
    idesc.motion_format = PresentPixelFormat::kRg16Float;
    idesc.requires_prev_color_texture = false;
    REQUIRE(presenter.EnsureFrameInterpolator(idesc));

    id<MTL4CommandAllocator> alloc = [device newCommandAllocator];
    id<MTL4CommandBuffer> cb = [device newCommandBuffer];

    // Upload inputs once.
    [alloc reset];
    [cb beginCommandBufferWithAllocator:alloc];
    [cb useResidencySet:local_rs];
    id<MTL4ComputeCommandEncoder> up_enc = [cb computeCommandEncoder];
    [up_enc copyFromBuffer:up_f0
               sourceOffset:0
          sourceBytesPerRow:color_row
        sourceBytesPerImage:(color_row * k_h)
                 sourceSize:MTLSizeMake(k_w, k_h, 1)
                  toTexture:tex_f0
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
    [up_enc copyFromBuffer:up_f1
               sourceOffset:0
          sourceBytesPerRow:color_row
        sourceBytesPerImage:(color_row * k_h)
                 sourceSize:MTLSizeMake(k_w, k_h, 1)
                  toTexture:tex_f1
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
    [up_enc copyFromBuffer:up_depth
               sourceOffset:0
          sourceBytesPerRow:depth_row
        sourceBytesPerImage:(depth_row * k_h)
                 sourceSize:MTLSizeMake(k_w, k_h, 1)
                  toTexture:tex_depth
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
    [up_enc endEncoding];
    [cb endCommandBuffer];
    REQUIRE(CommitAndTimeCommandBuffer(ctx, cb, nullptr));

    // Seed Frame 0 history.
    [alloc reset];
    [cb beginCommandBufferWithAllocator:alloc];
    [cb useResidencySet:local_rs];
    const auto seed = estimator.Encode((__bridge void*)cb, (__bridge void*)tex_f0, true);
    REQUIRE(seed.ok);
    FrameInterpolatorParams ip_seed{};
    ip_seed.should_reset_history = true;
    REQUIRE(presenter.EncodeFrameInterpolation(
        (__bridge void*)cb, (__bridge void*)tex_f0, nullptr, (__bridge void*)tex_depth,
        seed.motion_texture, nullptr, nullptr, (__bridge void*)tex_interp, ip_seed));
    [cb endCommandBuffer];
    REQUIRE(CommitAndTimeCommandBuffer(ctx, cb, nullptr));

    // Warmup >= 4 commits x 8 batched encodes per AGENTS.md §4 #6 to lock active GPU DVFS state.
    constexpr std::uint32_t k_warmup_commits = 4U;
    constexpr std::uint32_t k_warmup_batch = 8U;
    constexpr std::uint32_t k_timed_commits = 12U;
    constexpr std::uint32_t k_timed_batch = 4U;

    for (std::uint32_t w = 0U; w < k_warmup_commits; ++w) {
      [alloc reset];
      [cb beginCommandBufferWithAllocator:alloc];
      [cb useResidencySet:local_rs];
      for (std::uint32_t b = 0U; b < k_warmup_batch; ++b) {
        id<MTLTexture> src = ((b & 1U) == 0U) ? tex_f0 : tex_f1;
        const auto r = estimator.Encode((__bridge void*)cb, (__bridge void*)src, false);
        REQUIRE(r.ok);
      }
      [cb endCommandBuffer];
      REQUIRE(CommitAndTimeCommandBuffer(ctx, cb, nullptr));
    }

    // Measure 720p optical-flow-only GPU time (MXFP8) & verify 0 warm allocations.
    std::vector<double> flow_samples_ms;
    flow_samples_ms.reserve(k_timed_commits);
    const std::size_t device_alloc_before = device.currentAllocatedSize;
    std::uint64_t warm_encode_heap_allocs = 0U;
    for (std::uint32_t t = 0U; t < k_timed_commits; ++t) {
      [alloc reset];
      [cb beginCommandBufferWithAllocator:alloc];
      [cb useResidencySet:local_rs];
      for (std::uint32_t b = 0U; b < k_timed_batch; ++b) {
        id<MTLTexture> src = ((b & 1U) == 0U) ? tex_f0 : tex_f1;
        ScopedThreadAllocCounter alloc_guard;
        const auto r = estimator.Encode((__bridge void*)cb, (__bridge void*)src, false);
        warm_encode_heap_allocs += alloc_guard.Count();
        REQUIRE(r.ok);
      }
      [cb endCommandBuffer];
      double batch_ms = 0.0;
      REQUIRE(CommitAndTimeCommandBuffer(ctx, cb, &batch_ms));
      flow_samples_ms.push_back(batch_ms / static_cast<double>(k_timed_batch));
    }
    const std::size_t device_alloc_after = device.currentAllocatedSize;

    // Measure baseline Metal.framework [cb computeCommandEncoder] allocs vs estimator.Encode.
    std::uint64_t baseline_enc_allocs = 0U;
    for (std::uint32_t t = 0U; t < k_timed_commits; ++t) {
      [alloc reset];
      [cb beginCommandBufferWithAllocator:alloc];
      [cb useResidencySet:local_rs];
      for (std::uint32_t b = 0U; b < k_timed_batch; ++b) {
        ScopedThreadAllocCounter alloc_guard;
        @autoreleasepool {
          id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e endEncoding];
        }
        baseline_enc_allocs += alloc_guard.Count();
      }
      [cb endCommandBuffer];
    }

    // Verify 0 warm GPU & Obj-C/CPU heap allocations across timed steady-state loop.
    std::println("[sprint12][alloc] warm_encode={} baseline_mtl4_enc={}", warm_encode_heap_allocs,
                 baseline_enc_allocs);
    INFO("warm_encode_heap_allocs=" << warm_encode_heap_allocs
                                    << " baseline_mtl4_enc=" << baseline_enc_allocs);
    CHECK(estimator.Stats().resolution_reallocations == allocs_after_init);
    CHECK(device_alloc_after == device_alloc_before);
    CHECK(warm_encode_heap_allocs == baseline_enc_allocs);

    // Warmup + measure combined 720p optical flow + MTL4FXFrameInterpolator GPU time.
    FrameInterpolatorParams ip_run{};
    ip_run.motion_vector_scale_x = 1.0F;
    ip_run.motion_vector_scale_y = 1.0F;
    ip_run.should_reset_history = false;
    ip_run.depth_reversed = true;

    for (std::uint32_t w = 0U; w < k_warmup_commits; ++w) {
      [alloc reset];
      [cb beginCommandBufferWithAllocator:alloc];
      [cb useResidencySet:local_rs];
      for (std::uint32_t b = 0U; b < k_warmup_batch; ++b) {
        id<MTLTexture> src = ((b & 1U) == 0U) ? tex_f0 : tex_f1;
        const auto r = estimator.Encode((__bridge void*)cb, (__bridge void*)src, false);
        REQUIRE(r.ok);
        REQUIRE(presenter.EncodeFrameInterpolation(
            (__bridge void*)cb, (__bridge void*)src, nullptr, (__bridge void*)tex_depth,
            r.motion_texture, nullptr, nullptr, (__bridge void*)tex_interp, ip_run));
      }
      [cb endCommandBuffer];
      REQUIRE(CommitAndTimeCommandBuffer(ctx, cb, nullptr));
    }

    std::vector<double> combined_samples_ms;
    combined_samples_ms.reserve(k_timed_commits);
    for (std::uint32_t t = 0U; t < k_timed_commits; ++t) {
      [alloc reset];
      [cb beginCommandBufferWithAllocator:alloc];
      [cb useResidencySet:local_rs];
      for (std::uint32_t b = 0U; b < k_timed_batch; ++b) {
        id<MTLTexture> src = ((b & 1U) == 0U) ? tex_f0 : tex_f1;
        const auto r = estimator.Encode((__bridge void*)cb, (__bridge void*)src, false);
        REQUIRE(r.ok);
        REQUIRE(presenter.EncodeFrameInterpolation(
            (__bridge void*)cb, (__bridge void*)src, nullptr, (__bridge void*)tex_depth,
            r.motion_texture, nullptr, nullptr, (__bridge void*)tex_interp, ip_run));
      }
      [cb endCommandBuffer];
      double batch_ms = 0.0;
      REQUIRE(CommitAndTimeCommandBuffer(ctx, cb, &batch_ms));
      combined_samples_ms.push_back(batch_ms / static_cast<double>(k_timed_batch));
    }

    std::ranges::sort(flow_samples_ms);
    std::ranges::sort(combined_samples_ms);
    const double median_flow_ms = flow_samples_ms[flow_samples_ms.size() / 2U];
    const double min_flow_ms = flow_samples_ms.front();
    const double median_combined_ms = combined_samples_ms[combined_samples_ms.size() / 2U];
    const double min_combined_ms = combined_samples_ms.front();

    std::println("[sprint12][KPI] 720p MXFP8 optical flow: median={:.3f} ms (min={:.3f} ms) | "
                 "combined flow+MTL4FXFrameInterpolator: median={:.3f} ms (min={:.3f} ms)",
                 median_flow_ms, min_flow_ms, median_combined_ms, min_combined_ms);

    INFO("720p optical flow median=" << median_flow_ms << " ms, min=" << min_flow_ms << " ms");
    INFO("720p combined flow+interp median=" << median_combined_ms << " ms, min=" << min_combined_ms
                                             << " ms");

    if (!IsGpuValidationActive()) {
      CHECK(median_flow_ms < 1.0);
      CHECK(median_combined_ms < 2.0);
    }
  }

  estimator.Shutdown();
  presenter.Shutdown();
  ctx.Shutdown();
}

TEST_CASE("Sprint 12 live Metal4GraphicsSystem neural optical flow & interpolation wiring",
          "[gpu][metal4][metalfx][sprint12][neural_flow]") {
  if (!RequireLiveMetal4Apple10Device()) {
    SKIP("Live Apple10+ Metal 4.1 device not available in sandbox");
  }

  Metal4GraphicsSystem gfx;
  REQUIRE(gfx.Initialize(nullptr));

  // Default disabled state: zero optical flow activity.
  CHECK_FALSE(gfx.IsNeuralOpticalFlowEnabled());
  CHECK_FALSE(gfx.IsNeuralOpticalFlowActive());
  CHECK(gfx.Stats().metalfx_optical_flow_passes == 0U);

  // Enable neural optical flow + temporal upscaler + frame interpolation on Apple10+.
  gfx.SetUpscalerMode(UpscalerMode::kTemporal);
  gfx.SetNeuralOpticalFlowEnabled(true);
  gfx.SetFrameInterpolationEnabled(true);
  CHECK(gfx.IsNeuralOpticalFlowEnabled());
  CHECK(gfx.IsNeuralOpticalFlowActive());
  CHECK(gfx.IsFrameInterpolationEnabled());

  // Disable again cleanly.
  gfx.SetFrameInterpolationEnabled(false);
  gfx.SetNeuralOpticalFlowEnabled(false);
  CHECK_FALSE(gfx.IsNeuralOpticalFlowEnabled());
  CHECK_FALSE(gfx.IsNeuralOpticalFlowActive());

  gfx.Shutdown();
}

TEST_CASE("Sprint 14 P2-GPU-16: Metal4BarrierTracker Compute -> Optional ML -> Present handoff",
          "[gpu][metal4][sprint12][neural_flow][p2_gpu_16]") {
  // Verify Metal4BarrierTracker cleanly sequences the compute optical-flow encoder, optional
  // ML-encoder handoff, and downstream MetalFX/Present consumer with no dangling active encoder.
  Metal4BarrierTracker tracker;
  tracker.Reset();

  // 1. Upstream compute optical flow pass closes its encoder after recording writes.
  tracker.BeginEncoder(EncoderDomain::kCompute);
  tracker.RecordWrite(ResourceDomain::kTextureCache, GpuStage::kDispatch, false);
  tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kDispatch, false);
  tracker.EndEncoder();

  // 2. Optional ML encoder consumes compute outputs and records its own writes cleanly.
  tracker.BeginEncoder(EncoderDomain::kCompute);
  std::array<BarrierRecord, 2U> tex_recs{};
  std::array<BarrierRecord, 2U> rt_recs{};
  const std::size_t tex_cnt =
      tracker.PlanReadBarriers(ResourceDomain::kTextureCache, GpuStage::kDispatch, false, tex_recs);
  const std::size_t rt_cnt =
      tracker.PlanReadBarriers(ResourceDomain::kRenderTarget, GpuStage::kDispatch, false, rt_recs);
  CHECK(tex_cnt >= 1U);
  CHECK(rt_cnt >= 1U);
  CHECK(tex_recs[0].kind == BarrierKind::kConsumerQueue);
  CHECK(rt_recs[0].kind == BarrierKind::kConsumerQueue);
  tracker.RecordWrite(ResourceDomain::kTextureCache, GpuStage::kDispatch, false);
  tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kDispatch, false);
  tracker.EndEncoder();

  // 3. Downstream Present / MetalFX render pass sees the dirty render-target/texture state.
  tracker.BeginEncoder(EncoderDomain::kRender);
  std::array<BarrierRecord, 2U> present_recs{};
  const std::size_t present_cnt = tracker.PlanReadBarriers(
      ResourceDomain::kRenderTarget, GpuStage::kFragment, false, present_recs);
  CHECK(present_cnt >= 1U);
  CHECK(present_recs[0].kind == BarrierKind::kConsumerQueue);
  tracker.EndEncoder();
}

}  // namespace xello::gpu::metal4
