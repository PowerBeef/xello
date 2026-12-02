// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/metal4/display_link.h"

#include "metal4_internal.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/gpu/metal4/metal4_context.h"

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <mutex>

// Forward-declare Obj-C delegate bridge in global scope before namespace xello::gpu::metal4.
namespace xello::gpu::metal4 {
struct DisplayLinkDelegateBridge {
  virtual ~DisplayLinkDelegateBridge() = default;
  virtual void HandleDisplayLinkUpdate(CAMetalDisplayLinkUpdate* update) = 0;
};
}  // namespace xello::gpu::metal4

@interface XelloDisplayLinkDelegateProxy : NSObject <CAMetalDisplayLinkDelegate>
- (instancetype)initWithOwner:(std::weak_ptr<xello::gpu::metal4::DisplayLinkDelegateBridge>)owner;
- (void)clearOwner;
@end

@implementation XelloDisplayLinkDelegateProxy {
  std::mutex _owner_mutex;
  std::weak_ptr<xello::gpu::metal4::DisplayLinkDelegateBridge> _owner;
}

- (instancetype)initWithOwner:(std::weak_ptr<xello::gpu::metal4::DisplayLinkDelegateBridge>)owner {
  self = [super init];
  if (self != nil) {
    _owner = std::move(owner);
  }
  return self;
}

- (void)clearOwner {
  std::scoped_lock lock(_owner_mutex);
  _owner.reset();
}

- (void)metalDisplayLink:(CAMetalDisplayLink*)link needsUpdate:(CAMetalDisplayLinkUpdate*)update {
  (void)link;
  std::shared_ptr<xello::gpu::metal4::DisplayLinkDelegateBridge> target;
  {
    std::scoped_lock lock(_owner_mutex);
    target = _owner.lock();
  }
  if (target) {
    target->HandleDisplayLinkUpdate(update);
  }
}

@end

namespace xello::gpu::metal4 {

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

std::atomic<float> g_cached_max_edr_headroom{1.0F};

[[nodiscard]] bool IsAppKitMainLoopRunning() noexcept {
  Class ns_app_cls = NSClassFromString(@"NSApplication");
  if (ns_app_cls == Nil) {
    return false;
  }
  SEL shared_sel = NSSelectorFromString(@"sharedApplication");
  if (![ns_app_cls respondsToSelector:shared_sel]) {
    return false;
  }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Warc-performSelector-leaks"
  id shared_app = [ns_app_cls performSelector:shared_sel];
#pragma clang diagnostic pop
  if (shared_app == nil) {
    return false;
  }
  id running_obj = [shared_app valueForKey:@"running"];
  return [running_obj isKindOfClass:[NSNumber class]] &&
         ([static_cast<NSNumber*>(running_obj) boolValue] == YES);
}

// S6-APP-02: Executes AppKit/CoreAnimation mutations inline when already on the main thread or in
// headless CLI/unit-test runs (where no AppKit RunLoop is active), and dispatches asynchronously
// onto dispatch_get_main_queue() from background threads while AppKit is live (zero dispatch_sync
// deadlocks!).
void DispatchOnMainThreadIfAppKitActive(dispatch_block_t block) {
  if ([NSThread isMainThread] || !IsAppKitMainLoopRunning()) {
    block();
    return;
  }
  dispatch_async(dispatch_get_main_queue(), block);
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
  const auto desired = static_cast<float>(target_fps);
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
  if (![NSThread isMainThread] && IsAppKitMainLoopRunning()) {
    // S6-APP-02: Never touch AppKit NSScreen off-main-thread or block on dispatch_sync.
    return g_cached_max_edr_headroom.load(std::memory_order_acquire);
  }
  @autoreleasepool {
    // Dynamically probe NSScreen if AppKit is loaded (Xello.app), avoiding any hard AppKit link
    // dependency in headless xello-cli / xello-tests targets.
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
        g_cached_max_edr_headroom.store(val, std::memory_order_release);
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
    auto* layer = (__bridge CAMetalLayer*)ca_metal_layer;
    id<MTLDevice> device =
        (context != nullptr && context->IsInitialized() && context->impl() != nullptr)
            ? context->impl()->device
            : nil;
    DispatchOnMainThreadIfAppKitActive(^{
      if (device != nil) {
        layer.device = device;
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
    });

    XELLO_LOG_INFO(xello::base::LogCategory::kGpu,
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
    auto* ctx_impl = context->impl();
    ctx_impl->FlushResidencySetIfDirty();

    id<MTL4CommandQueue> queue = ctx_impl->command_queue;
    auto cmd_buf = (__bridge id<MTL4CommandBuffer>)mtl4_command_buffer;
    auto drawable = (__bridge id<CAMetalDrawable>)ca_metal_drawable;

    MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
      if (feedback.error != nil) {
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu, "PresentDrawable GPU feedback error: {}",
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
    ctx_impl->stat_command_buffers_committed.fetch_add(1U, std::memory_order_relaxed);

    [queue signalDrawable:drawable];
    result.executed_steps[2] = PresentationStep::kSignalDrawable;

    // Synchronize the presented commit through Metal4Context's MTLSharedEvent & slot fence state
    // machine so BeginFrame never resets an in-flight command allocator.
    const std::uint64_t fence = context->SignalFence();
    if (ctx_impl->frame_active &&
        cmd_buf == ctx_impl->command_buffers[ctx_impl->current_frame_slot]) {
      const std::uint32_t slot = ctx_impl->current_frame_slot;
      ctx_impl->slot_fences[slot] = fence;
      ctx_impl->frame_active = false;
      {
        std::scoped_lock lock(ctx_impl->retirement_mutex);
        for (auto& entry : ctx_impl->deferred_retirements) {
          if (entry.retire_after_active_frame) {
            entry.retire_fence = std::max(entry.retire_fence, fence);
            entry.retire_after_active_frame = false;
          }
        }
      }
      if (ctx_impl->capture_triggered_for_current_frame) {
        context->EndGpuTraceCapture();
        ctx_impl->capture_triggered_for_current_frame = false;
      }
      ctx_impl->current_frame_slot = (slot + 1U) % Metal4Context::max_frames_in_flight;
      ++ctx_impl->frame_counter;
    }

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
  XelloDisplayLinkDelegateProxy* proxy = nil;

  DisplayLinkConfig link_config{};
  ResolvedDisplayLayerConfig resolved_layer_config{};
  std::atomic<float> effective_edr_headroom{1.0F};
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
      payload.max_edr_headroom = effective_edr_headroom.load(std::memory_order_acquire);
      DeliverUpdate(payload);
    }
  }
};

// =============================================================================
// Metal4DisplayLink Public Interface
// =============================================================================

Metal4DisplayLink::Metal4DisplayLink() : impl_(std::make_shared<Impl>()) {}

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
  impl_->effective_edr_headroom.store(impl_->resolved_layer_config.effective_max_edr_headroom,
                                      std::memory_order_release);

  // Headless/offscreen safe: gracefully skip CAMetalDisplayLink creation when no layer is provided.
  if (ca_metal_layer == nullptr) {
    impl_->attached = false;
    return true;
  }

  @autoreleasepool {
    auto* layer = (__bridge CAMetalLayer*)ca_metal_layer;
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
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "CAMetalDisplayLink initWithMetalLayer returned nil");
      Detach();
      return false;
    }

    std::weak_ptr<DisplayLinkDelegateBridge> weak_owner = impl_;
    XelloDisplayLinkDelegateProxy* proxy =
        [[XelloDisplayLinkDelegateProxy alloc] initWithOwner:weak_owner];
    const FrameRateRangeConfig rate_range = impl_->link_config.frame_rate_range;
    const float pref_latency = impl_->link_config.preferred_frame_latency;
    const bool start_paused = impl_->paused;
    const bool use_common_modes = impl_->link_config.use_common_run_loop_modes;
    std::weak_ptr<Impl> weak_impl = impl_;

    impl_->proxy = proxy;
    impl_->display_link = link;
    impl_->attached = true;

    DispatchOnMainThreadIfAppKitActive(^{
      const auto strong_impl = weak_impl.lock();
      if (!strong_impl || strong_impl->display_link != link) {
        return;
      }
      link.delegate = proxy;
      link.preferredFrameRateRange = CAFrameRateRangeMake(
          rate_range.minimum_hz, rate_range.maximum_hz, rate_range.preferred_hz);
      link.preferredFrameLatency = pref_latency;
      link.paused = start_paused ? YES : NO;

      NSRunLoopMode mode = use_common_modes ? NSRunLoopCommonModes : NSDefaultRunLoopMode;
      [link addToRunLoop:[NSRunLoop mainRunLoop] forMode:mode];
    });

    XELLO_LOG_INFO(xello::base::LogCategory::kGpu,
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
    XelloDisplayLinkDelegateProxy* proxy_to_clear = impl_->proxy;
    CAMetalDisplayLink* link_to_invalidate = impl_->display_link;
    impl_->proxy = nil;
    impl_->display_link = nil;

    if (proxy_to_clear != nil) {
      [proxy_to_clear clearOwner];
    }
    if (link_to_invalidate != nil) {
      DispatchOnMainThreadIfAppKitActive(^{
        link_to_invalidate.paused = YES;
        link_to_invalidate.delegate = nil;
        [link_to_invalidate invalidate];
      });
    }

    if (impl_->attached_layer_residency_set != nil && impl_->context != nullptr &&
        impl_->context->IsInitialized() && impl_->context->impl() != nullptr &&
        impl_->context->impl()->command_queue != nil) {
      // Wait for GPU idle before removing the layer's residency set from the queue so in-flight
      // presentation commands never lose drawable residency.
      impl_->context->WaitForIdle(2000U);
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
  CAMetalDisplayLink* link = impl_->display_link;
  if (link != nil) {
    DispatchOnMainThreadIfAppKitActive(^{
      link.paused = paused ? YES : NO;
    });
  }
}

bool Metal4DisplayLink::IsPaused() const noexcept { return impl_->paused; }

void Metal4DisplayLink::SetFrameRateRange(const FrameRateRangeConfig& range) {
  const FrameRateRangeConfig sanitized =
      FrameRateRangeConfig::Sanitize(range.minimum_hz, range.maximum_hz, range.preferred_hz);
  impl_->link_config.frame_rate_range = sanitized;
  CAMetalDisplayLink* link = impl_->display_link;
  if (link != nil) {
    DispatchOnMainThreadIfAppKitActive(^{
      link.preferredFrameRateRange =
          CAFrameRateRangeMake(sanitized.minimum_hz, sanitized.maximum_hz, sanitized.preferred_hz);
    });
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
  CAMetalDisplayLink* link = impl_->display_link;
  if (link != nil) {
    DispatchOnMainThreadIfAppKitActive(^{
      link.preferredFrameLatency = clamped;
    });
  }
}

float Metal4DisplayLink::PreferredFrameLatency() const noexcept {
  return impl_->link_config.preferred_frame_latency;
}

ResolvedDisplayLayerConfig Metal4DisplayLink::ReconfigureLayer(
    const DisplayLayerConfig& layer_config) {
  impl_->resolved_layer_config = ConfigureMetalLayerForPresentation((__bridge void*)impl_->layer,
                                                                    impl_->context, layer_config);
  impl_->effective_edr_headroom.store(impl_->resolved_layer_config.effective_max_edr_headroom,
                                      std::memory_order_release);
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

id<CAMetalDrawable> AcquireNextDrawableInternal(Metal4DisplayLink& display_link,
                                                double* out_target_presentation_ts) {
  if (out_target_presentation_ts != nullptr) {
    *out_target_presentation_ts = 0.0;
  }
  auto* impl = display_link.impl();
  if (impl == nullptr || !impl->attached || impl->layer == nil || impl->context == nullptr ||
      !impl->context->IsInitialized()) {
    return nil;
  }

  // macOS 27 strictly forbids calling -[CAMetalLayer nextDrawable] while a CAMetalDisplayLink is
  // attached (throws CAMetalLayerInvalidOperation). Drawables are delivered exclusively through
  // CAMetalDisplayLinkDelegate -> DisplayLinkCallback when display_link != nil.
  if (impl->display_link != nil) {
    return nil;
  }

  CAMetalLayer* layer = impl->layer;
  if (layer.device == nil) {
    return nil;
  }
  const CGSize sz = layer.drawableSize;
  if (sz.width < 1.0 || sz.height < 1.0) {
    return nil;
  }

  return [layer nextDrawable];
}

void StopDisplayLinkRunLoopInternal(Metal4DisplayLink& display_link) {
  auto* impl = display_link.impl();
  if (impl == nullptr) {
    return;
  }
  @autoreleasepool {
    XelloDisplayLinkDelegateProxy* proxy_to_clear = impl->proxy;
    CAMetalDisplayLink* link_to_invalidate = impl->display_link;
    impl->proxy = nil;
    impl->display_link = nil;

    if (proxy_to_clear != nil) {
      [proxy_to_clear clearOwner];
    }
    if (link_to_invalidate != nil) {
      DispatchOnMainThreadIfAppKitActive(^{
        link_to_invalidate.paused = YES;
        link_to_invalidate.delegate = nil;
        [link_to_invalidate invalidate];
      });
    }
  }
}

}  // namespace xello::gpu::metal4
