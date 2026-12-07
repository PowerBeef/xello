// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

namespace xello::gpu::metal4 {

class Metal4Context;

// =============================================================================
// 120 Hz ProMotion VRR Frame-Rate Range & Native EDR/HDR Layer Configuration
// (Pure C++23 Header — ZERO QuartzCore / Metal / CoreGraphics / Obj-C Headers)
// =============================================================================

struct FrameRateRangeConfig {
  float minimum_hz = 30.0F;
  float maximum_hz = 120.0F;
  float preferred_hz = 120.0F;

  [[nodiscard]] constexpr bool operator==(const FrameRateRangeConfig&) const noexcept = default;

  [[nodiscard]] bool IsValid() const noexcept;

  // Normalizes & clamps a target FPS into a valid CAFrameRateRange for ProMotion VRR
  // (e.g. 30/60/120 Hz). target_fps == 0 selects maximum display rate (uncapped VRR).
  [[nodiscard]] static FrameRateRangeConfig ClampedForTargetFps(
      std::uint32_t target_fps, float min_vrr_hz = 30.0F, float max_display_hz = 120.0F) noexcept;

  // Computes the ProMotion VRR cadence for opt-in frame interpolation (30 -> 60 Hz, 60 -> 120 Hz)
  // while preserving exact ClampedForTargetFps behavior when interpolation is disabled.
  [[nodiscard]] static FrameRateRangeConfig ForFrameInterpolation(
      std::uint32_t target_fps, bool frame_interpolation_enabled, float min_vrr_hz = 30.0F,
      float max_display_hz = 120.0F) noexcept;

  // Normalizes arbitrary min/max/preferred values into a monotonic finite range.
  [[nodiscard]] static FrameRateRangeConfig Sanitize(float minimum_hz, float maximum_hz,
                                                     float preferred_hz) noexcept;
};

enum class EdrPixelFormat : std::uint8_t {
  kBgra8Unorm = 0U,
  kRgba16Float = 1U,
  kBgr10Xr = 2U,
};

enum class EdrColorSpace : std::uint8_t {
  kSrgb = 0U,
  kDisplayP3 = 1U,
  kExtendedLinearDisplayP3 = 2U,
};

enum class EdrMetadataKind : std::uint8_t {
  kNone = 0U,
  kHdr10 = 1U,
  kHlg = 2U,
};

[[nodiscard]] constexpr std::string_view EdrPixelFormatName(EdrPixelFormat fmt) noexcept {
  switch (fmt) {
    case EdrPixelFormat::kBgra8Unorm:
      return "BGRA8Unorm";
    case EdrPixelFormat::kRgba16Float:
      return "RGBA16Float";
    case EdrPixelFormat::kBgr10Xr:
      return "BGR10_XR";
  }
  return "BGRA8Unorm";
}

[[nodiscard]] constexpr std::string_view EdrColorSpaceName(EdrColorSpace cs) noexcept {
  switch (cs) {
    case EdrColorSpace::kSrgb:
      return "sRGB";
    case EdrColorSpace::kDisplayP3:
      return "DisplayP3";
    case EdrColorSpace::kExtendedLinearDisplayP3:
      return "ExtendedLinearDisplayP3";
  }
  return "DisplayP3";
}

struct DisplayLayerConfig {
  bool request_hdr_edr = true;
  bool force_edr_for_testing = false;
  bool prefer_bgr10_xr = false;  // false -> RGBA16Float, true -> BGR10_XR
  bool sdr_prefer_display_p3 = true;
  float display_max_edr_headroom = 1.0F;
  EdrMetadataKind metadata_kind = EdrMetadataKind::kHdr10;
  float hdr10_min_luminance_nits = 0.005F;
  float hdr10_max_luminance_nits = 1000.0F;
  float hdr10_optical_output_scale = 100.0F;
  std::uint32_t max_drawable_count = 3U;  // Clamped to [2, 3]
  bool display_sync_enabled = true;
  bool framebuffer_only = true;
};

struct ResolvedDisplayLayerConfig {
  bool edr_active = false;
  EdrPixelFormat pixel_format = EdrPixelFormat::kBgra8Unorm;
  EdrColorSpace color_space = EdrColorSpace::kDisplayP3;
  EdrMetadataKind metadata_kind = EdrMetadataKind::kNone;
  float effective_max_edr_headroom = 1.0F;
  float hdr10_min_luminance_nits = 0.005F;
  float hdr10_max_luminance_nits = 1000.0F;
  float hdr10_optical_output_scale = 100.0F;
  std::uint32_t max_drawable_count = 3U;
  bool display_sync_enabled = true;
  bool framebuffer_only = true;

  [[nodiscard]] constexpr bool operator==(const ResolvedDisplayLayerConfig&) const noexcept =
      default;
};

// Pure C++23 EDR/SDR layer decision logic (100% sandbox-testable without CAMetalLayer).
[[nodiscard]] ResolvedDisplayLayerConfig ResolveDisplayLayerConfig(
    const DisplayLayerConfig& config) noexcept;

// Configures a CAMetalLayer (opaque void* bridged CAMetalLayer*) for native EDR/HDR or SDR
// presentation and attaches its Metal 4 residency set when context is initialized.
// Safe to call with ca_metal_layer == nullptr (headless mode: returns resolved config cleanly).
[[nodiscard]] ResolvedDisplayLayerConfig ConfigureMetalLayerForPresentation(
    void* ca_metal_layer, Metal4Context* context, const DisplayLayerConfig& config);

// Queries the active main screen's EDR headroom cleanly without requiring AppKit link dependency.
// Returns 1.0F on SDR displays or headless/sandbox environments.
[[nodiscard]] float QuerySystemMaxEdrHeadroom() noexcept;

// =============================================================================
// Verified Metal 4 Presentation Order & CAMetalDisplayLink Pacing
// =============================================================================

enum class PresentationStep : std::uint8_t {
  kNone = 0U,
  kWaitForDrawable = 1U,
  kCommitCommandBuffer = 2U,
  kSignalDrawable = 3U,
  kPresentAtTime = 4U,
  kPresentImmediate = 5U,
};

[[nodiscard]] constexpr std::array<PresentationStep, 4U> ExpectedMetal4PresentationOrder(
    bool has_target_timestamp) noexcept {
  return {
      PresentationStep::kWaitForDrawable,
      PresentationStep::kCommitCommandBuffer,
      PresentationStep::kSignalDrawable,
      has_target_timestamp ? PresentationStep::kPresentAtTime : PresentationStep::kPresentImmediate,
  };
}

struct DisplayLinkConfig {
  FrameRateRangeConfig frame_rate_range{};
  float preferred_frame_latency = 2.0F;  // Clamped to [1.0, 3.0]
  bool start_paused = false;
  bool use_common_run_loop_modes = true;
};

// Payload delivered to the C++ VBlank/Present callback on each CAMetalDisplayLink tick.
struct DisplayLinkUpdate {
  void* drawable_handle = nullptr;          // Bridged id<CAMetalDrawable> (non-owning)
  void* drawable_texture_handle = nullptr;  // Bridged id<MTLTexture> (non-owning)
  double target_timestamp_s = 0.0;
  double target_presentation_timestamp_s = 0.0;
  std::uint32_t drawable_width = 0U;
  std::uint32_t drawable_height = 0U;
  float max_edr_headroom = 1.0F;
  std::uint64_t frame_index = 0U;
};

using DisplayLinkCallback = std::function<void(const DisplayLinkUpdate&)>;

struct PresentResult {
  bool ok = false;
  bool used_present_at_time = false;
  double target_presentation_timestamp_s = 0.0;
  double gpu_duration_ms = 0.0;
  std::uint64_t submitted_fence = 0U;
  std::array<PresentationStep, 4U> executed_steps{};
  std::string error_message;
};

struct DisplayLinkStats {
  std::uint64_t callbacks_delivered = 0U;
  std::uint64_t frames_presented = 0U;
  std::uint64_t present_at_time_count = 0U;
  std::uint64_t present_immediate_count = 0U;
  std::uint64_t skipped_headless_presents = 0U;
  double last_target_timestamp_s = 0.0;
  double last_target_presentation_timestamp_s = 0.0;
  double last_frame_interval_ms = 0.0;
};

// Executes the verified Metal 4 presentation order on context's MTL4CommandQueue:
//   1. [mtl4_queue waitForDrawable:drawable]
//   2. [mtl4_queue commit:&cmd_buf count:1 options:opts]
//   3. [mtl4_queue signalDrawable:drawable]
//   4. [drawable presentAtTime:target_presentation_timestamp_s] (or [drawable present] if <= 0)
// The command buffer must already have had endCommandBuffer called prior to PresentDrawable.
[[nodiscard]] PresentResult PresentDrawable(Metal4Context* context, void* mtl4_command_buffer,
                                            void* ca_metal_drawable,
                                            double target_presentation_timestamp_s = 0.0);

// Wraps macOS CAMetalDisplayLink for 120 Hz ProMotion VRR VBlank pacing and native EDR/HDR
// CAMetalLayer management. Headless/offscreen safe when no CAMetalLayer is attached.
class Metal4DisplayLink {
 public:
  struct Impl;

  Metal4DisplayLink();
  ~Metal4DisplayLink();

  Metal4DisplayLink(const Metal4DisplayLink&) = delete;
  Metal4DisplayLink& operator=(const Metal4DisplayLink&) = delete;
  Metal4DisplayLink(Metal4DisplayLink&&) = delete;
  Metal4DisplayLink& operator=(Metal4DisplayLink&&) = delete;

  // Attaches to an opaque CAMetalLayer* (or runs in headless mode when ca_metal_layer == nullptr).
  [[nodiscard]] bool AttachToMetalLayer(void* ca_metal_layer, Metal4Context* context,
                                        const DisplayLinkConfig& link_config = {},
                                        const DisplayLayerConfig& layer_config = {});
  void Detach();

  void SetCallback(DisplayLinkCallback callback);
  void SetPaused(bool paused);
  [[nodiscard]] bool IsPaused() const noexcept;

  void SetFrameRateRange(const FrameRateRangeConfig& range);
  [[nodiscard]] FrameRateRangeConfig FrameRateRange() const noexcept;

  void SetTargetFps(std::uint32_t target_fps, float min_vrr_hz = 30.0F,
                    float max_display_hz = 120.0F);
  void SetFrameInterpolationPacing(bool enabled);
  [[nodiscard]] bool IsFrameInterpolationPacingEnabled() const noexcept;

  void SetPreferredFrameLatency(float latency);
  [[nodiscard]] float PreferredFrameLatency() const noexcept;

  [[nodiscard]] ResolvedDisplayLayerConfig ReconfigureLayer(const DisplayLayerConfig& layer_config);
  [[nodiscard]] ResolvedDisplayLayerConfig LayerConfig() const noexcept;

  // Updates the attached CAMetalLayer's drawableSize on the main thread when resolution_scale or
  // base render target dimensions change (preserving Retina bounds * contentsScale at scale == 1
  // unless an explicit >1x scale override is active).
  void UpdateDrawableSize(std::uint32_t target_width, std::uint32_t target_height,
                          bool keep_layer_backing_at_1x = true);

  [[nodiscard]] bool HasAttachedLayer() const noexcept;
  [[nodiscard]] bool IsRunning() const noexcept;
  [[nodiscard]] DisplayLinkStats Stats() const noexcept;

  // [P1-GPU-09] Thread-safe VRR presentation / frame-interpolation state synchronization helpers
  // for coordinating CP-thread swaps with CAMetalDisplayLink ticks (distinct from DisplayLink's
  // internal state/stats mutexes so callers may safely invoke DisplayLink methods while locked).
  [[nodiscard]] std::mutex& VrrPresentMutex() const noexcept;
  [[nodiscard]] std::unique_lock<std::mutex> LockVrrPresentState() const;

  template <typename Fn>
  decltype(auto) WithVrrPresentLock(Fn&& fn) const {
    std::scoped_lock lock(VrrPresentMutex());
    return std::forward<Fn>(fn)();
  }

  // Thread-safe accessors for VRR & EDR coordination.
  [[nodiscard]] float EffectiveEdrHeadroom() const noexcept;
  [[nodiscard]] std::uint32_t ConfiguredTargetFps() const noexcept;
  [[nodiscard]] bool HasActiveDisplayLinkRunLoop() const noexcept;

  // Convenience wrapper forwarding to PresentDrawable and updating presentation stats.
  [[nodiscard]] PresentResult PresentFrame(void* mtl4_command_buffer, void* ca_metal_drawable,
                                           double target_presentation_timestamp_s = 0.0);

  // Delivers a synthetic DisplayLinkUpdate through the registered callback (for headless unit
  // tests and deterministic pacing verification).
  void DispatchSyntheticUpdateForTesting(const DisplayLinkUpdate& update);

  [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }
  [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }

 private:
  std::shared_ptr<Impl> impl_;
};

}  // namespace xello::gpu::metal4
