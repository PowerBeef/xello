// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/gpu/metal4/display_link.h"

#include "metal4_internal.h"
#include "xmetal/base/logging.h"
#include "xmetal/base/profiling.h"
#include "xmetal/gpu/metal4/metal4_context.h"

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>

// Forward-declare Obj-C delegate bridge in global scope before namespace xmetal::gpu::metal4.
namespace xmetal::gpu::metal4 {
struct DisplayLinkDelegateBridge {
  virtual ~DisplayLinkDelegateBridge() = default;
  virtual void HandleDisplayLinkUpdate(CAMetalDisplayLinkUpdate* update) = 0;
};
}  // namespace xmetal::gpu::metal4

@interface XMetalDisplayLinkDelegateProxy : NSObject <CAMetalDisplayLinkDelegate>
- (instancetype)initWithOwner:(xmetal::gpu::metal4::DisplayLinkDelegateBridge*)owner;
- (void)clearOwner;
@end

@implementation XMetalDisplayLinkDelegateProxy {
  std::mutex _owner_mutex;
  xmetal::gpu::metal4::DisplayLinkDelegateBridge* _owner;
}

- (instancetype)initWithOwner:(xmetal::gpu::metal4::DisplayLinkDelegateBridge*)owner {
  self = [super init];
  if (self != nil) {
    _owner = owner;
  }
  return self;
}

- (void)clearOwner {
  std::scoped_lock lock(_owner_mutex);
  _owner = nullptr;
}

- (void)metalDisplayLink:(CAMetalDisplayLink*)link needsUpdate:(CAMetalDisplayLinkUpdate*)update {
  (void)link;
  xmetal::gpu::metal4::DisplayLinkDelegateBridge* target = nullptr;
  {
    std::scoped_lock lock(_owner_mutex);
    target = _owner;
  }
  if (target != nullptr) {
    target->HandleDisplayLinkUpdate(update);
  }
}

@end

namespace xmetal::gpu::metal4 {

namespace {

constexpr float k_min_supported_hz = 1.0F;
constexpr float k_max_supported_hz = 240.0F;
constexpr float k_min_frame_latency = 1.0F;
constexpr float k_max_frame_latency = 3.0F;

[[nodiscard]] MTLPixelFormat ToMtlLayerPixelFormat(EdrPixelFormat fmt) noexcept {
  switch (fmt) {
    case EdrPixelFormat::kBgra8Unorm:
      return MTLPixelFormatBGRA8Unorm;
    case EdrPixelFormat::kRgba16Float:
      return MTLPixelFormatRGBA16Float;
    case EdrPixelFormat::kBgr10Xr:
      return MTLPixelFormatBGR10_XR;
  }
  return MTLPixelFormatBGRA8Unorm;
}

[[nodiscard]] CFStringRef ToCgColorSpaceName(EdrColorSpace cs) noexcept {
  switch (cs) {
    case EdrColorSpace::kSrgb:
      return kCGColorSpaceSRGB;
    case EdrColorSpace::kDisplayP3:
      return kCGColorSpaceDisplayP3;
    case EdrColorSpace::kExtendedLinearDisplayP3:
      return kCGColorSpaceExtendedLinearDisplayP3;
  }
  return kCGColorSpaceDisplayP3;
}

[[nodiscard]] float SanitizePositiveFinite(float val, float fallback) noexcept {
  if (!std::isfinite(val) || val <= 0.0F) {
    return fallback;
  }
  return val;
}

}  // namespace

// =============================================================================
// FrameRateRangeConfig
// =============================================================================

bool FrameRateRangeConfig::IsValid() const noexcept {
  return std::isfinite(minimum_hz) && std::isfinite(maximum_hz) && std::isfinite(preferred_hz) &&
         minimum_hz >= k_min_supported_hz && maximum_hz >= minimum_hz &&
         maximum_hz <= k_max_supported_hz && preferred_hz >= minimum_hz &&
         preferred_hz <= maximum_hz;
}

FrameRateRangeConfig FrameRateRangeConfig::Sanitize(float minimum_hz, float maximum_hz,
                                                    float preferred_hz) noexcept {
  const float raw_min =
      std::clamp(SanitizePositiveFinite(minimum_hz, 30.0F), k_min_supported_hz, k_max_supported_hz);
  const float raw_max = std::clamp(SanitizePositiveFinite(maximum_hz, 120.0F), k_min_supported_hz,
                                   k_max_supported_hz);
  const float lo = std::min(raw_min, raw_max);
  const float hi = std::max(raw_min, raw_max);
  const float pref = std::clamp(SanitizePositiveFinite(preferred_hz, hi), lo, hi);
  return FrameRateRangeConfig{
      .minimum_hz = lo,
      .maximum_hz = hi,
      .preferred_hz = pref,
  };
}

FrameRateRangeConfig FrameRateRangeConfig::ClampedForTargetFps(std::uint32_t target_fps,
                                                               float min_vrr_hz,
                                                               float max_display_hz) noexcept {
  const float hi = std::clamp(SanitizePositiveFinite(max_display_hz, 120.0F), k_min_supported_hz,
                              k_max_supported_hz);
  const float lo = std::clamp(SanitizePositiveFinite(min_vrr_hz, 30.0F), k_min_supported_hz, hi);
  if (target_fps == 0U) {
    return FrameRateRangeConfig{
        .minimum_hz = lo,
        .maximum_hz = hi,
        .preferred_hz = hi,
    };
  }
  const float desired = static_cast<float>(target_fps);
  // If target FPS is below the nominal VRR floor (e.g., 24 Hz), lower the floor cleanly so
  // minimum <= preferred <= maximum always holds.
  const float eff_lo = std::clamp(std::min(lo, desired), k_min_supported_hz, hi);
  const float eff_pref = std::clamp(desired, eff_lo, hi);
  return FrameRateRangeConfig{
      .minimum_hz = eff_lo,
      .maximum_hz = hi,
      .preferred_hz = eff_pref,
  };
}

// =============================================================================
// Native EDR / HDR Layer Configuration
// =============================================================================

float QuerySystemMaxEdrHeadroom() noexcept {
  @autoreleasepool {
    // Dynamically probe NSScreen if AppKit is loaded (X-Metal.app), avoiding any hard AppKit link
    // dependency in headless xmetal-cli / xmetal-tests targets.
    Class ns_screen_cls = NSClassFromString(@"NSScreen");
    if (ns_screen_cls == Nil) {
      return 1.0F;
    }
    SEL main_sel = NSSelectorFromString(@"mainScreen");
    if (![ns_screen_cls respondsToSelector:main_sel]) {
      return 1.0F;
    }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Warc-performSelector-leaks"
    id main_screen = [ns_screen_cls performSelector:main_sel];
#pragma clang diagnostic pop
    if (main_screen == nil) {
      return 1.0F;
    }
    id headroom_obj = [main_screen valueForKey:@"maximumExtendedDynamicRangeColorComponentValue"];
    if ([headroom_obj isKindOfClass:[NSNumber class]]) {
      const float val = [static_cast<NSNumber*>(headroom_obj) floatValue];
      if (std::isfinite(val) && val >= 1.0F) {
        return val;
      }
    }
  }
  return 1.0F;
}

ResolvedDisplayLayerConfig ResolveDisplayLayerConfig(const DisplayLayerConfig& config) noexcept {
  ResolvedDisplayLayerConfig out{};
  out.max_drawable_count = std::clamp<std::uint32_t>(config.max_drawable_count, 2U, 3U);
  out.display_sync_enabled = config.display_sync_enabled;
  out.framebuffer_only = config.framebuffer_only;

  const float headroom =
      (std::isfinite(config.display_max_edr_headroom) && config.display_max_edr_headroom >= 1.0F)
          ? config.display_max_edr_headroom
          : 1.0F;
  const bool enable_edr =
      config.request_hdr_edr && (headroom > 1.0F || config.force_edr_for_testing);

  if (enable_edr) {
    out.edr_active = true;
    out.pixel_format =
        config.prefer_bgr10_xr ? EdrPixelFormat::kBgr10Xr : EdrPixelFormat::kRgba16Float;
    out.color_space = EdrColorSpace::kExtendedLinearDisplayP3;
    out.metadata_kind = (config.metadata_kind != EdrMetadataKind::kNone) ? config.metadata_kind
                                                                         : EdrMetadataKind::kHdr10;
    out.effective_max_edr_headroom =
        (headroom > 1.0F) ? headroom : (config.force_edr_for_testing ? 2.0F : 1.0F);
    out.hdr10_min_luminance_nits =
        std::clamp(SanitizePositiveFinite(config.hdr10_min_luminance_nits, 0.005F), 0.0001F, 10.0F);
    out.hdr10_max_luminance_nits =
        std::clamp(SanitizePositiveFinite(config.hdr10_max_luminance_nits, 1000.0F),
                   out.hdr10_min_luminance_nits + 1.0F, 10000.0F);
    out.hdr10_optical_output_scale = std::clamp(
        SanitizePositiveFinite(config.hdr10_optical_output_scale, 100.0F), 10.0F, 10000.0F);
  } else {
    out.edr_active = false;
    out.pixel_format = EdrPixelFormat::kBgra8Unorm;
    out.color_space =
        config.sdr_prefer_display_p3 ? EdrColorSpace::kDisplayP3 : EdrColorSpace::kSrgb;
    out.metadata_kind = EdrMetadataKind::kNone;
    out.effective_max_edr_headroom = 1.0F;
    out.hdr10_min_luminance_nits = 0.0F;
    out.hdr10_max_luminance_nits = 100.0F;
    out.hdr10_optical_output_scale = 100.0F;
  }

  return out;
}

ResolvedDisplayLayerConfig ConfigureMetalLayerForPresentation(void* ca_metal_layer,
                                                              Metal4Context* context,
                                                              const DisplayLayerConfig& config) {
  const ResolvedDisplayLayerConfig resolved = ResolveDisplayLayerConfig(config);
  if (ca_metal_layer == nullptr) {
    return resolved;
  }

  @autoreleasepool {
    CAMetalLayer* layer = (__bridge CAMetalLayer*)ca_metal_layer;
    if (context != nullptr && context->IsInitialized() && context->impl() != nullptr &&
        context->impl()->device != nil) {
      layer.device = context->impl()->device;
    }

    layer.maximumDrawableCount = resolved.max_drawable_count;
    layer.displaySyncEnabled = resolved.display_sync_enabled ? YES : NO;
    layer.framebufferOnly = resolved.framebuffer_only ? YES : NO;
    layer.wantsExtendedDynamicRangeContent = resolved.edr_active ? YES : NO;
    layer.pixelFormat = ToMtlLayerPixelFormat(resolved.pixel_format);

    CGColorSpaceRef cs = CGColorSpaceCreateWithName(ToCgColorSpaceName(resolved.color_space));
    if (cs != nullptr) {
      layer.colorspace = cs;
      CGColorSpaceRelease(cs);
    }

    if (resolved.edr_active && [CAEDRMetadata isAvailable]) {
      if (resolved.metadata_kind == EdrMetadataKind::kHlg) {
        layer.EDRMetadata = [CAEDRMetadata HLGMetadata];
      } else {
        layer.EDRMetadata =
            [CAEDRMetadata HDR10MetadataWithMinLuminance:resolved.hdr10_min_luminance_nits
                                            maxLuminance:resolved.hdr10_max_luminance_nits
                                      opticalOutputScale:resolved.hdr10_optical_output_scale];
      }
    } else {
      layer.EDRMetadata = nil;
    }

    XMETAL_LOG_INFO(xmetal::base::LogCategory::kGpu,
                    "Configured CAMetalLayer (edr={}, format={}, colorspace={}, headroom={:.2f})",
                    resolved.edr_active, EdrPixelFormatName(resolved.pixel_format),
                    EdrColorSpaceName(resolved.color_space), resolved.effective_max_edr_headroom);
  }
  return resolved;
}

// =============================================================================
// Verified Metal 4 Presentation Order
// =============================================================================

PresentResult PresentDrawable(Metal4Context* context, void* mtl4_command_buffer,
                              void* ca_metal_drawable, double target_presentation_timestamp_s) {
  PresentResult result{};
  result.target_presentation_timestamp_s = target_presentation_timestamp_s;

  if (context == nullptr || !context->IsInitialized() || context->impl() == nullptr ||
      context->impl()->command_queue == nil) {
    result.error_message = "PresentDrawable requires an initialized Metal4Context";
    return result;
  }
  if (mtl4_command_buffer == nullptr) {
    result.error_message = "PresentDrawable received null MTL4CommandBuffer";
    return result;
  }
  if (ca_metal_drawable == nullptr) {
    result.error_message = "PresentDrawable received null CAMetalDrawable (headless mode)";
    return result;
  }

  @autoreleasepool {
    id<MTL4CommandQueue> queue = context->impl()->command_queue;
    id<MTL4CommandBuffer> cmd_buf = (__bridge id<MTL4CommandBuffer>)mtl4_command_buffer;
    id<CAMetalDrawable> drawable = (__bridge id<CAMetalDrawable>)ca_metal_drawable;

    MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
      if (feedback.error != nil) {
        XMETAL_LOG_ERROR(xmetal::base::LogCategory::kGpu, "PresentDrawable GPU feedback error: {}",
                         feedback.error.localizedDescription.UTF8String);
      }
    }];

    // Verified Metal 4 Presentation Order:
    //   1. waitForDrawable
    //   2. commit:count:options:
    //   3. signalDrawable
    //   4. presentAtTime (when target_presentation_timestamp_s > 0) or present
    [queue waitForDrawable:drawable];
    result.executed_steps[0] = PresentationStep::kWaitForDrawable;

    id<MTL4CommandBuffer> cbs[1] = {cmd_buf};
    [queue commit:cbs count:1 options:opts];
    result.executed_steps[1] = PresentationStep::kCommitCommandBuffer;

    [queue signalDrawable:drawable];
    result.executed_steps[2] = PresentationStep::kSignalDrawable;

    if (std::isfinite(target_presentation_timestamp_s) && target_presentation_timestamp_s > 0.0) {
      [drawable presentAtTime:target_presentation_timestamp_s];
      result.used_present_at_time = true;
      result.executed_steps[3] = PresentationStep::kPresentAtTime;
    } else {
      [drawable present];
      result.used_present_at_time = false;
      result.executed_steps[3] = PresentationStep::kPresentImmediate;
    }

    result.ok = true;
  }
  return result;
}

// =============================================================================
// Metal4DisplayLink::Impl
// =============================================================================

struct Metal4DisplayLink::Impl final : public DisplayLinkDelegateBridge {
  Metal4Context* context = nullptr;
  CAMetalLayer* layer = nil;
  id<MTLResidencySet> attached_layer_residency_set = nil;
  CAMetalDisplayLink* display_link = nil;
  XMetalDisplayLinkDelegateProxy* proxy = nil;

  DisplayLinkConfig link_config{};
  ResolvedDisplayLayerConfig resolved_layer_config{};
  bool attached = false;
  bool paused = false;

  mutable std::mutex callback_mutex;
  DisplayLinkCallback callback;

  mutable std::mutex stats_mutex;
  DisplayLinkStats stats{};
  std::uint64_t next_frame_index = 1U;

  void DeliverUpdate(DisplayLinkUpdate update) {
    DisplayLinkCallback cb_copy;
    {
      std::scoped_lock lock(callback_mutex);
      cb_copy = callback;
    }
    {
      std::scoped_lock lock(stats_mutex);
      if (update.frame_index == 0U) {
        update.frame_index = next_frame_index++;
      } else {
        next_frame_index = std::max(next_frame_index, update.frame_index + 1U);
      }
      if (stats.last_target_timestamp_s > 0.0 &&
          update.target_timestamp_s > stats.last_target_timestamp_s) {
        stats.last_frame_interval_ms =
            (update.target_timestamp_s - stats.last_target_timestamp_s) * 1000.0;
      }
      stats.last_target_timestamp_s = update.target_timestamp_s;
      stats.last_target_presentation_timestamp_s = update.target_presentation_timestamp_s;
      ++stats.callbacks_delivered;
    }
    if (cb_copy) {
      cb_copy(update);
    }
  }

  void HandleDisplayLinkUpdate(CAMetalDisplayLinkUpdate* update) override {
    if (update == nil) {
      return;
    }
    @autoreleasepool {
      id<CAMetalDrawable> drawable = update.drawable;
      id<MTLTexture> tex = (drawable != nil) ? drawable.texture : nil;
      DisplayLinkUpdate payload{};
      payload.drawable_handle = (__bridge void*)drawable;
      payload.drawable_texture_handle = (__bridge void*)tex;
      payload.target_timestamp_s = update.targetTimestamp;
      payload.target_presentation_timestamp_s = update.targetPresentationTimestamp;
      payload.drawable_width = (tex != nil) ? static_cast<std::uint32_t>(tex.width) : 0U;
      payload.drawable_height = (tex != nil) ? static_cast<std::uint32_t>(tex.height) : 0U;
      payload.max_edr_headroom = resolved_layer_config.effective_max_edr_headroom;
      DeliverUpdate(payload);
    }
  }
};

// =============================================================================
// Metal4DisplayLink Public Interface
// =============================================================================

Metal4DisplayLink::Metal4DisplayLink() : impl_(std::make_unique<Impl>()) {}

Metal4DisplayLink::~Metal4DisplayLink() { Detach(); }

bool Metal4DisplayLink::AttachToMetalLayer(void* ca_metal_layer, Metal4Context* context,
                                           const DisplayLinkConfig& link_config,
                                           const DisplayLayerConfig& layer_config) {
  Detach();

  impl_->context = context;
  impl_->link_config = link_config;
  impl_->link_config.frame_rate_range = FrameRateRangeConfig::Sanitize(
      link_config.frame_rate_range.minimum_hz, link_config.frame_rate_range.maximum_hz,
      link_config.frame_rate_range.preferred_hz);
  impl_->link_config.preferred_frame_latency =
      std::clamp(SanitizePositiveFinite(link_config.preferred_frame_latency, 2.0F),
                 k_min_frame_latency, k_max_frame_latency);
  impl_->paused = link_config.start_paused;

  impl_->resolved_layer_config =
      ConfigureMetalLayerForPresentation(ca_metal_layer, context, layer_config);

  // Headless/offscreen safe: gracefully skip CAMetalDisplayLink creation when no layer is provided.
  if (ca_metal_layer == nullptr) {
    impl_->attached = false;
    return true;
  }

  @autoreleasepool {
    CAMetalLayer* layer = (__bridge CAMetalLayer*)ca_metal_layer;
    impl_->layer = layer;

    // Attach CAMetalLayer's Metal 4 residency set so presented drawables are always resident.
    if (context != nullptr && context->IsInitialized() && context->impl() != nullptr &&
        context->impl()->command_queue != nil && layer.device != nil) {
      id<MTLResidencySet> layer_rs = layer.residencySet;
      if (layer_rs != nil) {
        [context->impl()->command_queue addResidencySet:layer_rs];
        impl_->attached_layer_residency_set = layer_rs;
      }
    }

    CAMetalDisplayLink* link = [[CAMetalDisplayLink alloc] initWithMetalLayer:layer];
    if (link == nil) {
      XMETAL_LOG_ERROR(xmetal::base::LogCategory::kGpu,
                       "CAMetalDisplayLink initWithMetalLayer returned nil");
      Detach();
      return false;
    }

    XMetalDisplayLinkDelegateProxy* proxy =
        [[XMetalDisplayLinkDelegateProxy alloc] initWithOwner:impl_.get()];
    link.delegate = proxy;
    link.preferredFrameRateRange =
        CAFrameRateRangeMake(impl_->link_config.frame_rate_range.minimum_hz,
                             impl_->link_config.frame_rate_range.maximum_hz,
                             impl_->link_config.frame_rate_range.preferred_hz);
    link.preferredFrameLatency = impl_->link_config.preferred_frame_latency;
    link.paused = impl_->paused ? YES : NO;

    NSRunLoopMode mode =
        impl_->link_config.use_common_run_loop_modes ? NSRunLoopCommonModes : NSDefaultRunLoopMode;
    [link addToRunLoop:[NSRunLoop mainRunLoop] forMode:mode];

    impl_->proxy = proxy;
    impl_->display_link = link;
    impl_->attached = true;

    XMETAL_LOG_INFO(xmetal::base::LogCategory::kGpu,
                    "Attached CAMetalDisplayLink (min={:.0f} Hz, max={:.0f} Hz, pref={:.0f} Hz, "
                    "latency={:.1f})",
                    impl_->link_config.frame_rate_range.minimum_hz,
                    impl_->link_config.frame_rate_range.maximum_hz,
                    impl_->link_config.frame_rate_range.preferred_hz,
                    impl_->link_config.preferred_frame_latency);
  }
  return true;
}

void Metal4DisplayLink::Detach() {
  @autoreleasepool {
    if (impl_->proxy != nil) {
      [impl_->proxy clearOwner];
    }
    if (impl_->display_link != nil) {
      impl_->display_link.paused = YES;
      impl_->display_link.delegate = nil;
      [impl_->display_link invalidate];
      impl_->display_link = nil;
    }
    impl_->proxy = nil;

    if (impl_->attached_layer_residency_set != nil && impl_->context != nullptr &&
        impl_->context->IsInitialized() && impl_->context->impl() != nullptr &&
        impl_->context->impl()->command_queue != nil) {
      [impl_->context->impl()->command_queue
          removeResidencySet:impl_->attached_layer_residency_set];
    }
    impl_->attached_layer_residency_set = nil;
    impl_->layer = nil;
    impl_->context = nullptr;
    impl_->attached = false;
  }
}

void Metal4DisplayLink::SetCallback(DisplayLinkCallback callback) {
  std::scoped_lock lock(impl_->callback_mutex);
  impl_->callback = std::move(callback);
}

void Metal4DisplayLink::SetPaused(bool paused) {
  impl_->paused = paused;
  if (impl_->display_link != nil) {
    impl_->display_link.paused = paused ? YES : NO;
  }
}

bool Metal4DisplayLink::IsPaused() const noexcept { return impl_->paused; }

void Metal4DisplayLink::SetFrameRateRange(const FrameRateRangeConfig& range) {
  const FrameRateRangeConfig sanitized =
      FrameRateRangeConfig::Sanitize(range.minimum_hz, range.maximum_hz, range.preferred_hz);
  impl_->link_config.frame_rate_range = sanitized;
  if (impl_->display_link != nil) {
    impl_->display_link.preferredFrameRateRange =
        CAFrameRateRangeMake(sanitized.minimum_hz, sanitized.maximum_hz, sanitized.preferred_hz);
  }
}

FrameRateRangeConfig Metal4DisplayLink::FrameRateRange() const noexcept {
  return impl_->link_config.frame_rate_range;
}

void Metal4DisplayLink::SetTargetFps(std::uint32_t target_fps, float min_vrr_hz,
                                     float max_display_hz) {
  SetFrameRateRange(
      FrameRateRangeConfig::ClampedForTargetFps(target_fps, min_vrr_hz, max_display_hz));
}

void Metal4DisplayLink::SetPreferredFrameLatency(float latency) {
  const float clamped =
      std::clamp(SanitizePositiveFinite(latency, 2.0F), k_min_frame_latency, k_max_frame_latency);
  impl_->link_config.preferred_frame_latency = clamped;
  if (impl_->display_link != nil) {
    impl_->display_link.preferredFrameLatency = clamped;
  }
}

float Metal4DisplayLink::PreferredFrameLatency() const noexcept {
  return impl_->link_config.preferred_frame_latency;
}

ResolvedDisplayLayerConfig Metal4DisplayLink::ReconfigureLayer(
    const DisplayLayerConfig& layer_config) {
  impl_->resolved_layer_config = ConfigureMetalLayerForPresentation((__bridge void*)impl_->layer,
                                                                    impl_->context, layer_config);
  return impl_->resolved_layer_config;
}

ResolvedDisplayLayerConfig Metal4DisplayLink::LayerConfig() const noexcept {
  return impl_->resolved_layer_config;
}

bool Metal4DisplayLink::HasAttachedLayer() const noexcept { return impl_->attached; }

bool Metal4DisplayLink::IsRunning() const noexcept { return impl_->attached && !impl_->paused; }

DisplayLinkStats Metal4DisplayLink::Stats() const noexcept {
  std::scoped_lock lock(impl_->stats_mutex);
  return impl_->stats;
}

PresentResult Metal4DisplayLink::PresentFrame(void* mtl4_command_buffer, void* ca_metal_drawable,
                                              double target_presentation_timestamp_s) {
  if (ca_metal_drawable == nullptr) {
    {
      std::scoped_lock lock(impl_->stats_mutex);
      ++impl_->stats.skipped_headless_presents;
    }
    PresentResult res{};
    res.ok = false;
    res.error_message = "No drawable attached (headless presentation skipped)";
    return res;
  }

  PresentResult res = PresentDrawable(impl_->context, mtl4_command_buffer, ca_metal_drawable,
                                      target_presentation_timestamp_s);
  if (res.ok) {
    std::scoped_lock lock(impl_->stats_mutex);
    ++impl_->stats.frames_presented;
    if (res.used_present_at_time) {
      ++impl_->stats.present_at_time_count;
    } else {
      ++impl_->stats.present_immediate_count;
    }
  }
  return res;
}

void Metal4DisplayLink::DispatchSyntheticUpdateForTesting(const DisplayLinkUpdate& update) {
  impl_->DeliverUpdate(update);
}

}  // namespace xmetal::gpu::metal4
