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
#include <cstdlib>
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

// Snaps `desired_hz` to an exact integer divisor of `max_display_hz` (on 120 Hz ProMotion:
// 120 / {1,2,3,4,5,...} -> 120 / 60 / 40 / 30 / 24 Hz) without ever exceeding `desired_hz`, so
// 30 FPS physics titles stay strictly locked to their authentic VBlank interval without 3:2
// judder or fast-forward speedup.
[[nodiscard]] float SnapToIntegerDivisorHz(float desired_hz, float max_display_hz) noexcept {
  const float hi = std::clamp(SanitizePositiveFinite(max_display_hz, 120.0F), k_min_supported_hz,
                              k_max_supported_hz);
  const float desired = std::clamp(SanitizePositiveFinite(desired_hz, hi), k_min_supported_hz, hi);
  const float divisor = std::max(1.0F, std::ceil((hi / desired) - 1e-4F));
  return std::clamp(hi / divisor, k_min_supported_hz, hi);
}

[[nodiscard]] CAFrameRateRange MakeLockedCaFrameRateRange(
    const FrameRateRangeConfig& range) noexcept {
  // Clamp live CAMetalDisplayLink maximum to preferred_hz when an explicit integer-divisor cadence
  // (30 / 40 / 60 Hz on a 120 Hz ProMotion panel) is active so CoreAnimation never boosts
  // callbacks to 120 Hz during cursor/UI interaction and speeds up 30 FPS physics titles.
  const float locked_max = std::min(range.maximum_hz, range.preferred_hz);
  const float locked_min = std::min(range.minimum_hz, locked_max);
  return CAFrameRateRangeMake(locked_min, locked_max, range.preferred_hz);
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

void ApplyLayerConfigOnMainThread(CAMetalLayer* layer, id<MTLDevice> device,
                                  const ResolvedDisplayLayerConfig& resolved) {
  if (layer == nil) {
    return;
  }
  if (device != nil && layer.device != device) {
    layer.device = device;
  }

  // QuartzCore throws NSInvalidArgumentException from -[CAMetalLayer setMaximumDrawableCount:]
  // whenever a CAMetalDisplayLink is already attached or drawables have been allocated — even when
  // reassigning the identical count. Only mutate when the value actually differs, and catch any
  // late reconfiguration exception so live display/EDR updates never abort the process.
  if (layer.maximumDrawableCount != resolved.max_drawable_count) {
    @try {
      layer.maximumDrawableCount = resolved.max_drawable_count;
    } @catch (NSException* ex) {
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "CAMetalLayer.maximumDrawableCount unchanged ({} -> {}): {}",
                     static_cast<std::uint32_t>(layer.maximumDrawableCount),
                     resolved.max_drawable_count,
                     ex.reason != nil ? [ex.reason UTF8String] : "NSException");
    }
  }
  const BOOL display_sync = resolved.display_sync_enabled ? YES : NO;
  if (layer.displaySyncEnabled != display_sync) {
    layer.displaySyncEnabled = display_sync;
  }
  const BOOL fb_only = resolved.framebuffer_only ? YES : NO;
  if (layer.framebufferOnly != fb_only) {
    layer.framebufferOnly = fb_only;
  }
  const BOOL wants_edr = resolved.edr_active ? YES : NO;
  if (layer.wantsExtendedDynamicRangeContent != wants_edr) {
    layer.wantsExtendedDynamicRangeContent = wants_edr;
  }
  const MTLPixelFormat target_fmt = ToMtlLayerPixelFormat(resolved.pixel_format);
  if (layer.pixelFormat != target_fmt) {
    layer.pixelFormat = target_fmt;
  }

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
}

void ApplyDrawableSizeOnMainThread(CAMetalLayer* layer, std::uint32_t target_width,
                                   std::uint32_t target_height, bool keep_layer_backing_at_1x,
                                   bool* had_custom_scale_override) {
  if (layer == nil || target_width == 0U || target_height == 0U) {
    return;
  }
  const CGSize bounds_sz = layer.bounds.size;
  const CGFloat contents_scale = (layer.contentsScale > 0.0) ? layer.contentsScale : 1.0;
  const double backing_w = bounds_sz.width * contents_scale;
  const double backing_h = bounds_sz.height * contents_scale;
  if (keep_layer_backing_at_1x) {
    if (backing_w >= 1.0 && backing_h >= 1.0) {
      const double clamped_w = std::clamp(std::round(backing_w), 1.0, 16384.0);
      const double clamped_h = std::clamp(std::round(backing_h), 1.0, 16384.0);
      layer.drawableSize = CGSizeMake(clamped_w, clamped_h);
      if (had_custom_scale_override != nullptr) {
        *had_custom_scale_override = false;
      }
    } else if (had_custom_scale_override != nullptr && *had_custom_scale_override) {
      const double clamped_w = std::clamp(static_cast<double>(target_width), 1.0, 16384.0);
      const double clamped_h = std::clamp(static_cast<double>(target_height), 1.0, 16384.0);
      layer.drawableSize = CGSizeMake(clamped_w, clamped_h);
      *had_custom_scale_override = false;
    } else if (layer.drawableSize.width < 1.0 || layer.drawableSize.height < 1.0) {
      const double clamped_w = std::clamp(static_cast<double>(target_width), 1.0, 16384.0);
      const double clamped_h = std::clamp(static_cast<double>(target_height), 1.0, 16384.0);
      layer.drawableSize = CGSizeMake(clamped_w, clamped_h);
    }
  } else {
    const double clamped_w = std::clamp(static_cast<double>(target_width), 1.0, 16384.0);
    const double clamped_h = std::clamp(static_cast<double>(target_height), 1.0, 16384.0);
    layer.drawableSize = CGSizeMake(clamped_w, clamped_h);
    if (had_custom_scale_override != nullptr) {
      *had_custom_scale_override = true;
    }
  }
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
  const float snapped = SnapToIntegerDivisorHz(static_cast<float>(target_fps), hi);
  // If snapped target FPS is below the nominal VRR floor (e.g., 24 Hz), lower the floor cleanly so
  // minimum <= preferred <= maximum always holds.
  const float eff_lo = std::clamp(std::min(lo, snapped), k_min_supported_hz, hi);
  const float eff_pref = std::clamp(snapped, eff_lo, hi);
  return FrameRateRangeConfig{
      .minimum_hz = eff_lo,
      .maximum_hz = hi,
      .preferred_hz = eff_pref,
  };
}

FrameRateRangeConfig FrameRateRangeConfig::ForFrameInterpolation(std::uint32_t target_fps,
                                                                 bool frame_interpolation_enabled,
                                                                 float min_vrr_hz,
                                                                 float max_display_hz) noexcept {
  if (!frame_interpolation_enabled || target_fps == 0U) {
    return ClampedForTargetFps(target_fps, min_vrr_hz, max_display_hz);
  }
  const float hi = std::clamp(SanitizePositiveFinite(max_display_hz, 120.0F), k_min_supported_hz,
                              k_max_supported_hz);
  const auto max_hz_u32 = static_cast<std::uint32_t>(std::lround(hi));
  const std::uint32_t doubled = (target_fps > (max_hz_u32 / 2U)) ? max_hz_u32 : (target_fps * 2U);
  return ClampedForTargetFps(doubled, min_vrr_hz, hi);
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
      ApplyLayerConfigOnMainThread(layer, device, resolved);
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

    id<MTL4CommandQueue> queue = ctx_impl->command_queue;
    auto cmd_buf = (__bridge id<MTL4CommandBuffer>)mtl4_command_buffer;
    auto drawable = (__bridge id<CAMetalDrawable>)ca_metal_drawable;

    static const bool k_debug_commit_feedback = []() noexcept {
      const char* env = std::getenv("XELLO_METAL4_COMMIT_FEEDBACK");
      return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();

    MTL4CommitOptions* opts = nil;
    if (ctx_impl->capture_active || k_debug_commit_feedback) {
      opts = [[MTL4CommitOptions alloc] init];
      [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
        @autoreleasepool {
          if (feedback.error != nil) {
            XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                            "PresentDrawable GPU feedback error: {}",
                            feedback.error.localizedDescription.UTF8String);
          }
        }
      }];
    }

    // Verified Metal 4 Presentation Order (serialized with concurrent queue submissions so
    // waitForDrawable -> commit -> signalDrawable -> signalEvent stay strictly monotonic):
    //   1. waitForDrawable
    //   2. commit:count: (0 warm Obj-C allocs; commit:count:options: only during capture/debug)
    //   3. signalDrawable
    //   4. signalEvent (monotonic MTLSharedEvent fence)
    //   5. presentAtTime (when target_presentation_timestamp_s > 0) or present
    std::uint64_t fence = 0U;
    {
      // [P1-GPU-09] Flush pending residency mutations atomically inside queue_submit_mutex right
      // before [queue commit:] so cross-thread residency commits never race presentation submits.
      std::scoped_lock qlock(ctx_impl->queue_submit_mutex);
      if (ctx_impl->residency_dirty.load(std::memory_order_acquire)) {
        std::scoped_lock rlock(ctx_impl->residency_mutex);
        if (ctx_impl->residency_set != nil &&
            ctx_impl->residency_dirty.exchange(false, std::memory_order_acq_rel)) {
          [ctx_impl->residency_set commit];
          ctx_impl->stat_resident_allocations.store(
              static_cast<std::uint64_t>(ctx_impl->residency_set.allocationCount),
              std::memory_order_release);
        }
      }

      [queue waitForDrawable:drawable];
      result.executed_steps[0] = PresentationStep::kWaitForDrawable;

      id<MTL4CommandBuffer> cbs[1] = {cmd_buf};
      if (opts != nil) {
        [queue commit:cbs count:1 options:opts];
      } else {
        [queue commit:cbs count:1];
      }
      result.executed_steps[1] = PresentationStep::kCommitCommandBuffer;
      ctx_impl->stat_command_buffers_committed.fetch_add(1U, std::memory_order_relaxed);

      [queue signalDrawable:drawable];
      result.executed_steps[2] = PresentationStep::kSignalDrawable;

      fence = ctx_impl->SignalFenceLocked();
    }
    result.submitted_fence = fence;

    // Synchronize the presented commit through Metal4Context's MTLSharedEvent & slot fence state
    // machine so BeginFrame never resets an in-flight command allocator.
    if (ctx_impl->frame_active.load(std::memory_order_acquire)) {
      const std::uint32_t slot = ctx_impl->current_frame_slot.load(std::memory_order_acquire);
      if (slot < Metal4Context::max_frames_in_flight &&
          cmd_buf == ctx_impl->command_buffers[slot]) {
        ctx_impl->slot_fences[slot] = fence;
        ctx_impl->frame_active.store(false, std::memory_order_release);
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
        ctx_impl->current_frame_slot.store((slot + 1U) % Metal4Context::max_frames_in_flight,
                                           std::memory_order_release);
        ++ctx_impl->frame_counter;
      }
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
  mutable std::mutex state_mutex;
  Metal4Context* context = nullptr;
  CAMetalLayer* layer = nil;
  id<MTLResidencySet> attached_layer_residency_set = nil;
  CAMetalDisplayLink* display_link = nil;
  XelloDisplayLinkDelegateProxy* proxy = nil;

  DisplayLinkConfig link_config{};
  ResolvedDisplayLayerConfig resolved_layer_config{};
  std::uint32_t configured_target_fps = 120U;
  float configured_min_vrr_hz = 30.0F;
  float configured_max_display_hz = 120.0F;
  bool frame_interpolation_pacing = false;
  std::uint32_t desired_drawable_width = 0U;
  std::uint32_t desired_drawable_height = 0U;
  bool keep_layer_backing_at_1x = true;
  bool had_custom_scale_override = false;

  std::atomic<float> effective_edr_headroom{1.0F};
  std::atomic<std::uint64_t> attach_generation{0U};
  std::atomic<bool> attached{false};
  std::atomic<bool> paused{false};
  std::atomic<bool> display_link_active{false};

  mutable std::mutex callback_mutex;
  DisplayLinkCallback callback;

  mutable std::mutex stats_mutex;
  DisplayLinkStats stats{};
  std::uint64_t next_frame_index = 1U;
  double last_presented_timestamp_s = 0.0;

  // Dedicated caller-facing VRR present / interpolation synchronization mutex (strictly outside
  // state_mutex / callback_mutex / stats_mutex so holding it across DisplayLink calls cannot invert
  // lock order).
  mutable std::mutex vrr_present_mutex;

  void DeliverUpdate(DisplayLinkUpdate update) {
    DisplayLinkCallback cb_copy;
    FrameRateRangeConfig active_range{};
    {
      std::scoped_lock lock(state_mutex);
      active_range = link_config.frame_rate_range;
    }
    {
      std::scoped_lock lock(callback_mutex);
      cb_copy = callback;
    }

    const bool cadence_locked = (active_range.preferred_hz >= k_min_supported_hz) &&
                                (active_range.preferred_hz < active_range.maximum_hz - 0.5F);
    const double locked_period_s =
        cadence_locked ? (1.0 / static_cast<double>(active_range.preferred_hz)) : 0.0;
    const double display_tick_s = (active_range.maximum_hz >= k_min_supported_hz)
                                      ? (1.0 / static_cast<double>(active_range.maximum_hz))
                                      : (1.0 / 120.0);
    const double jitter_tolerance_s = 0.25 * display_tick_s;

    {
      std::scoped_lock lock(stats_mutex);
      // Enforce integer-divisor VRR cadence gate when locked (e.g. 30 / 40 / 60 Hz on a 120 Hz
      // ProMotion display) so premature 120 Hz system wakeups never fast-forward VdSwap pacing.
      if (cadence_locked && stats.last_target_timestamp_s > 0.0 &&
          update.target_timestamp_s > stats.last_target_timestamp_s) {
        const double dt_s = update.target_timestamp_s - stats.last_target_timestamp_s;
        if (dt_s + jitter_tolerance_s < locked_period_s) {
          return;
        }
      }

      if (cadence_locked && stats.last_target_presentation_timestamp_s > 0.0 &&
          update.target_presentation_timestamp_s > 0.0 &&
          update.target_presentation_timestamp_s + jitter_tolerance_s <
              stats.last_target_presentation_timestamp_s + locked_period_s) {
        update.target_presentation_timestamp_s =
            stats.last_target_presentation_timestamp_s + locked_period_s;
      }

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

  const std::uint64_t gen = impl_->attach_generation.fetch_add(1U, std::memory_order_acq_rel) + 1U;
  DisplayLinkConfig sanitized_link = link_config;
  sanitized_link.frame_rate_range = FrameRateRangeConfig::Sanitize(
      link_config.frame_rate_range.minimum_hz, link_config.frame_rate_range.maximum_hz,
      link_config.frame_rate_range.preferred_hz);
  sanitized_link.preferred_frame_latency =
      std::clamp(SanitizePositiveFinite(link_config.preferred_frame_latency, 2.0F),
                 k_min_frame_latency, k_max_frame_latency);
  const ResolvedDisplayLayerConfig resolved = ResolveDisplayLayerConfig(layer_config);

  std::uint32_t desired_w = 0U;
  std::uint32_t desired_h = 0U;
  bool keep_1x = true;
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->context = context;
    impl_->link_config = sanitized_link;
    impl_->resolved_layer_config = resolved;
    impl_->had_custom_scale_override = false;
    desired_w = impl_->desired_drawable_width;
    desired_h = impl_->desired_drawable_height;
    keep_1x = impl_->keep_layer_backing_at_1x;
    impl_->layer = (ca_metal_layer != nullptr) ? (__bridge CAMetalLayer*)ca_metal_layer : nil;
  }
  {
    std::scoped_lock slock(impl_->stats_mutex);
    impl_->last_presented_timestamp_s = 0.0;
  }
  impl_->paused.store(sanitized_link.start_paused, std::memory_order_release);
  impl_->effective_edr_headroom.store(resolved.effective_max_edr_headroom,
                                      std::memory_order_release);

  // Headless/offscreen safe: gracefully skip CAMetalDisplayLink creation when no layer is provided.
  if (ca_metal_layer == nullptr) {
    impl_->attached.store(false, std::memory_order_release);
    impl_->display_link_active.store(false, std::memory_order_release);
    return true;
  }

  @autoreleasepool {
    auto* layer = (__bridge CAMetalLayer*)ca_metal_layer;
    id<MTLDevice> device =
        (context != nullptr && context->IsInitialized() && context->impl() != nullptr)
            ? context->impl()->device
            : nil;
    const FrameRateRangeConfig rate_range = sanitized_link.frame_rate_range;
    const float pref_latency = sanitized_link.preferred_frame_latency;
    const bool start_paused = sanitized_link.start_paused;
    const bool use_common_modes = sanitized_link.use_common_run_loop_modes;
    std::weak_ptr<Impl> weak_impl = impl_;

    impl_->attached.store(true, std::memory_order_release);
    impl_->display_link_active.store(true, std::memory_order_release);

    __block bool inline_init_failed = false;

    // S7-GPU-04: Configure layer.device, attach layer.residencySet, and construct/register
    // CAMetalDisplayLink atomically inside ONE main-thread block guarded by attach_generation so
    // layer.device is always set before residencySet/initWithMetalLayer and Detach cancels stale
    // async attaches cleanly.
    DispatchOnMainThreadIfAppKitActive(^{
      const auto strong_impl = weak_impl.lock();
      if (!strong_impl || strong_impl->attach_generation.load(std::memory_order_acquire) != gen) {
        return;
      }

      ApplyLayerConfigOnMainThread(layer, device, resolved);
      if (desired_w > 0U && desired_h > 0U) {
        bool override_flag = false;
        {
          std::scoped_lock lock(strong_impl->state_mutex);
          override_flag = strong_impl->had_custom_scale_override;
        }
        ApplyDrawableSizeOnMainThread(layer, desired_w, desired_h, keep_1x, &override_flag);
        {
          std::scoped_lock lock(strong_impl->state_mutex);
          strong_impl->had_custom_scale_override = override_flag;
        }
      }

      id<MTLResidencySet> layer_rs = nil;
      if (context != nullptr && context->IsInitialized() && context->impl() != nullptr &&
          context->impl()->command_queue != nil && layer.device != nil) {
        layer_rs = layer.residencySet;
        if (layer_rs != nil) {
          context->impl()->AddQueueResidencySet(layer_rs);
        }
      }

      CAMetalDisplayLink* link = [[CAMetalDisplayLink alloc] initWithMetalLayer:layer];
      if (link == nil) {
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "CAMetalDisplayLink initWithMetalLayer returned nil");
        if (layer_rs != nil && context != nullptr && context->impl() != nullptr) {
          context->impl()->RemoveQueueResidencySet(layer_rs);
        }
        inline_init_failed = true;
        return;
      }

      std::weak_ptr<DisplayLinkDelegateBridge> weak_owner = strong_impl;
      XelloDisplayLinkDelegateProxy* proxy =
          [[XelloDisplayLinkDelegateProxy alloc] initWithOwner:weak_owner];

      bool cancelled = false;
      {
        std::scoped_lock lock(strong_impl->state_mutex);
        if (strong_impl->attach_generation.load(std::memory_order_acquire) != gen) {
          cancelled = true;
        } else {
          strong_impl->attached_layer_residency_set = layer_rs;
          strong_impl->proxy = proxy;
          strong_impl->display_link = link;
        }
      }
      if (cancelled) {
        [proxy clearOwner];
        link.paused = YES;
        link.delegate = nil;
        [link invalidate];
        if (layer_rs != nil && context != nullptr && context->impl() != nullptr) {
          context->impl()->RemoveQueueResidencySet(layer_rs);
        }
        return;
      }

      link.delegate = proxy;
      link.preferredFrameRateRange = MakeLockedCaFrameRateRange(rate_range);
      link.preferredFrameLatency = pref_latency;
      link.paused = start_paused ? YES : NO;

      NSRunLoopMode mode = use_common_modes ? NSRunLoopCommonModes : NSDefaultRunLoopMode;
      [link addToRunLoop:[NSRunLoop mainRunLoop] forMode:mode];
    });

    if (inline_init_failed) {
      Detach();
      return false;
    }

    XELLO_LOG_INFO(
        xello::base::LogCategory::kGpu,
        "Configured CAMetalLayer (edr={}, format={}, colorspace={}, headroom={:.2f}) & "
        "Attached CAMetalDisplayLink (min={:.0f} Hz, max={:.0f} Hz, pref={:.0f} Hz, "
        "latency={:.1f})",
        resolved.edr_active, EdrPixelFormatName(resolved.pixel_format),
        EdrColorSpaceName(resolved.color_space), resolved.effective_max_edr_headroom,
        sanitized_link.frame_rate_range.minimum_hz, sanitized_link.frame_rate_range.maximum_hz,
        sanitized_link.frame_rate_range.preferred_hz, sanitized_link.preferred_frame_latency);
  }
  return true;
}

void Metal4DisplayLink::Detach() {
  // Bump generation FIRST so any pending async main-thread AttachToMetalLayer block aborts cleanly.
  impl_->attach_generation.fetch_add(1U, std::memory_order_acq_rel);
  impl_->attached.store(false, std::memory_order_release);
  impl_->display_link_active.store(false, std::memory_order_release);
  {
    std::scoped_lock slock(impl_->stats_mutex);
    impl_->last_presented_timestamp_s = 0.0;
  }

  @autoreleasepool {
    XelloDisplayLinkDelegateProxy* proxy_to_clear = nil;
    CAMetalDisplayLink* link_to_invalidate = nil;
    id<MTLResidencySet> residency_to_remove = nil;
    Metal4Context* ctx = nullptr;
    {
      std::scoped_lock lock(impl_->state_mutex);
      proxy_to_clear = impl_->proxy;
      link_to_invalidate = impl_->display_link;
      residency_to_remove = impl_->attached_layer_residency_set;
      ctx = impl_->context;
      impl_->proxy = nil;
      impl_->display_link = nil;
      impl_->attached_layer_residency_set = nil;
      impl_->layer = nil;
      impl_->context = nullptr;
      impl_->had_custom_scale_override = false;
    }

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

    if (residency_to_remove != nil && ctx != nullptr && ctx->IsInitialized() &&
        ctx->impl() != nullptr && ctx->impl()->command_queue != nil) {
      // Wait for GPU idle before removing the layer's residency set from the queue so in-flight
      // presentation commands never lose drawable residency.
      ctx->WaitForIdle(2000U);
      ctx->impl()->RemoveQueueResidencySet(residency_to_remove);
    }
  }
}

void Metal4DisplayLink::SetCallback(DisplayLinkCallback callback) {
  std::scoped_lock lock(impl_->callback_mutex);
  impl_->callback = std::move(callback);
}

void Metal4DisplayLink::SetPaused(bool paused) {
  impl_->paused.store(paused, std::memory_order_release);
  const std::uint64_t gen = impl_->attach_generation.load(std::memory_order_acquire);
  if (!impl_->attached.load(std::memory_order_acquire)) {
    return;
  }
  std::weak_ptr<Impl> weak_impl = impl_;
  DispatchOnMainThreadIfAppKitActive(^{
    const auto strong_impl = weak_impl.lock();
    if (!strong_impl || strong_impl->attach_generation.load(std::memory_order_acquire) != gen) {
      return;
    }
    CAMetalDisplayLink* link = nil;
    {
      std::scoped_lock lock(strong_impl->state_mutex);
      link = strong_impl->display_link;
    }
    if (link != nil) {
      link.paused = paused ? YES : NO;
    }
  });
}

bool Metal4DisplayLink::IsPaused() const noexcept {
  return impl_->paused.load(std::memory_order_acquire);
}

void Metal4DisplayLink::SetFrameRateRange(const FrameRateRangeConfig& range) {
  const FrameRateRangeConfig sanitized =
      FrameRateRangeConfig::Sanitize(range.minimum_hz, range.maximum_hz, range.preferred_hz);
  const std::uint64_t gen = impl_->attach_generation.load(std::memory_order_acquire);
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->link_config.frame_rate_range = sanitized;
  }
  if (!impl_->attached.load(std::memory_order_acquire)) {
    return;
  }
  std::weak_ptr<Impl> weak_impl = impl_;
  DispatchOnMainThreadIfAppKitActive(^{
    const auto strong_impl = weak_impl.lock();
    if (!strong_impl || strong_impl->attach_generation.load(std::memory_order_acquire) != gen) {
      return;
    }
    CAMetalDisplayLink* link = nil;
    {
      std::scoped_lock lock(strong_impl->state_mutex);
      link = strong_impl->display_link;
    }
    if (link != nil) {
      link.preferredFrameRateRange = MakeLockedCaFrameRateRange(sanitized);
    }
  });
}

FrameRateRangeConfig Metal4DisplayLink::FrameRateRange() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->link_config.frame_rate_range;
}

void Metal4DisplayLink::SetTargetFps(std::uint32_t target_fps, float min_vrr_hz,
                                     float max_display_hz) {
  bool interp_pacing = false;
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->configured_target_fps = target_fps;
    impl_->configured_min_vrr_hz = min_vrr_hz;
    impl_->configured_max_display_hz = max_display_hz;
    interp_pacing = impl_->frame_interpolation_pacing;
  }
  SetFrameRateRange(FrameRateRangeConfig::ForFrameInterpolation(target_fps, interp_pacing,
                                                                min_vrr_hz, max_display_hz));
}

void Metal4DisplayLink::SetFrameInterpolationPacing(bool enabled) {
  std::uint32_t target_fps = 120U;
  float min_hz = 30.0F;
  float max_hz = 120.0F;
  bool changed = false;
  {
    std::scoped_lock lock(impl_->state_mutex);
    changed = (impl_->frame_interpolation_pacing != enabled);
    impl_->frame_interpolation_pacing = enabled;
    target_fps = impl_->configured_target_fps;
    min_hz = impl_->configured_min_vrr_hz;
    max_hz = impl_->configured_max_display_hz;
  }
  if (changed) {
    SetFrameRateRange(
        FrameRateRangeConfig::ForFrameInterpolation(target_fps, enabled, min_hz, max_hz));
  }
}

bool Metal4DisplayLink::IsFrameInterpolationPacingEnabled() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->frame_interpolation_pacing;
}

void Metal4DisplayLink::SetPreferredFrameLatency(float latency) {
  const float clamped =
      std::clamp(SanitizePositiveFinite(latency, 2.0F), k_min_frame_latency, k_max_frame_latency);
  const std::uint64_t gen = impl_->attach_generation.load(std::memory_order_acquire);
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->link_config.preferred_frame_latency = clamped;
  }
  if (!impl_->attached.load(std::memory_order_acquire)) {
    return;
  }
  std::weak_ptr<Impl> weak_impl = impl_;
  DispatchOnMainThreadIfAppKitActive(^{
    const auto strong_impl = weak_impl.lock();
    if (!strong_impl || strong_impl->attach_generation.load(std::memory_order_acquire) != gen) {
      return;
    }
    CAMetalDisplayLink* link = nil;
    {
      std::scoped_lock lock(strong_impl->state_mutex);
      link = strong_impl->display_link;
    }
    if (link != nil) {
      link.preferredFrameLatency = clamped;
    }
  });
}

float Metal4DisplayLink::PreferredFrameLatency() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->link_config.preferred_frame_latency;
}

ResolvedDisplayLayerConfig Metal4DisplayLink::ReconfigureLayer(
    const DisplayLayerConfig& layer_config) {
  CAMetalLayer* layer = nil;
  Metal4Context* ctx = nullptr;
  {
    std::scoped_lock lock(impl_->state_mutex);
    layer = impl_->layer;
    ctx = impl_->context;
  }
  const ResolvedDisplayLayerConfig resolved =
      ConfigureMetalLayerForPresentation((__bridge void*)layer, ctx, layer_config);
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->resolved_layer_config = resolved;
  }
  impl_->effective_edr_headroom.store(resolved.effective_max_edr_headroom,
                                      std::memory_order_release);
  return resolved;
}

ResolvedDisplayLayerConfig Metal4DisplayLink::LayerConfig() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->resolved_layer_config;
}

void Metal4DisplayLink::UpdateDrawableSize(std::uint32_t target_width, std::uint32_t target_height,
                                           bool keep_layer_backing_at_1x) {
  if (target_width == 0U || target_height == 0U) {
    return;
  }
  CAMetalLayer* layer = nil;
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->desired_drawable_width = target_width;
    impl_->desired_drawable_height = target_height;
    impl_->keep_layer_backing_at_1x = keep_layer_backing_at_1x;
    layer = impl_->layer;
  }
  if (layer == nil || !impl_->attached.load(std::memory_order_acquire)) {
    return;
  }
  const std::uint64_t gen = impl_->attach_generation.load(std::memory_order_acquire);
  std::weak_ptr<Impl> weak_impl = impl_;
  DispatchOnMainThreadIfAppKitActive(^{
    const auto strong_impl = weak_impl.lock();
    if (!strong_impl || strong_impl->attach_generation.load(std::memory_order_acquire) != gen) {
      return;
    }
    bool override_flag = false;
    {
      std::scoped_lock lock(strong_impl->state_mutex);
      override_flag = strong_impl->had_custom_scale_override;
    }
    ApplyDrawableSizeOnMainThread(layer, target_width, target_height, keep_layer_backing_at_1x,
                                  &override_flag);
    {
      std::scoped_lock lock(strong_impl->state_mutex);
      strong_impl->had_custom_scale_override = override_flag;
    }
  });
}

bool Metal4DisplayLink::HasAttachedLayer() const noexcept {
  return impl_->attached.load(std::memory_order_acquire);
}

bool Metal4DisplayLink::IsRunning() const noexcept {
  return impl_->attached.load(std::memory_order_acquire) &&
         !impl_->paused.load(std::memory_order_acquire);
}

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

  Metal4Context* ctx = nullptr;
  FrameRateRangeConfig active_range{};
  {
    std::scoped_lock lock(impl_->state_mutex);
    ctx = impl_->context;
    active_range = impl_->link_config.frame_rate_range;
  }

  double effective_present_ts = target_presentation_timestamp_s;
  const bool cadence_locked = (active_range.preferred_hz >= k_min_supported_hz) &&
                              (active_range.preferred_hz < active_range.maximum_hz - 0.5F);
  if (cadence_locked && std::isfinite(effective_present_ts) && effective_present_ts > 0.0) {
    const double locked_period_s = 1.0 / static_cast<double>(active_range.preferred_hz);
    const double display_tick_s = (active_range.maximum_hz >= k_min_supported_hz)
                                      ? (1.0 / static_cast<double>(active_range.maximum_hz))
                                      : (1.0 / 120.0);
    std::scoped_lock slock(impl_->stats_mutex);
    if (impl_->last_presented_timestamp_s > 0.0 &&
        effective_present_ts + (0.25 * display_tick_s) <
            impl_->last_presented_timestamp_s + locked_period_s) {
      effective_present_ts = impl_->last_presented_timestamp_s + locked_period_s;
    }
  }

  PresentResult res =
      PresentDrawable(ctx, mtl4_command_buffer, ca_metal_drawable, effective_present_ts);
  if (res.ok) {
    std::scoped_lock lock(impl_->stats_mutex);
    ++impl_->stats.frames_presented;
    if (res.used_present_at_time) {
      ++impl_->stats.present_at_time_count;
      impl_->last_presented_timestamp_s = res.target_presentation_timestamp_s;
    } else {
      ++impl_->stats.present_immediate_count;
    }
  }
  return res;
}

void Metal4DisplayLink::DispatchSyntheticUpdateForTesting(const DisplayLinkUpdate& update) {
  impl_->DeliverUpdate(update);
}

std::mutex& Metal4DisplayLink::VrrPresentMutex() const noexcept { return impl_->vrr_present_mutex; }

std::unique_lock<std::mutex> Metal4DisplayLink::LockVrrPresentState() const {
  return std::unique_lock<std::mutex>(impl_->vrr_present_mutex);
}

float Metal4DisplayLink::EffectiveEdrHeadroom() const noexcept {
  return impl_->effective_edr_headroom.load(std::memory_order_acquire);
}

std::uint32_t Metal4DisplayLink::ConfiguredTargetFps() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->configured_target_fps;
}

bool Metal4DisplayLink::HasActiveDisplayLinkRunLoop() const noexcept {
  return impl_->display_link_active.load(std::memory_order_acquire);
}

id<CAMetalDrawable> AcquireNextDrawableInternal(Metal4DisplayLink& display_link,
                                                double* out_target_presentation_ts) {
  if (out_target_presentation_ts != nullptr) {
    *out_target_presentation_ts = 0.0;
  }
  auto* impl = display_link.impl();
  if (impl == nullptr || !impl->attached.load(std::memory_order_acquire)) {
    return nil;
  }

  // macOS 27 strictly forbids calling -[CAMetalLayer nextDrawable] while a CAMetalDisplayLink is
  // attached (or pending async main-thread attachment). Drawables are delivered exclusively via
  // CAMetalDisplayLinkDelegate -> DisplayLinkCallback when display_link_active == true.
  if (impl->display_link_active.load(std::memory_order_acquire)) {
    return nil;
  }

  CAMetalLayer* layer = nil;
  Metal4Context* ctx = nullptr;
  {
    std::scoped_lock lock(impl->state_mutex);
    if (impl->display_link != nil) {
      return nil;
    }
    layer = impl->layer;
    ctx = impl->context;
  }
  if (layer == nil || ctx == nullptr || !ctx->IsInitialized()) {
    return nil;
  }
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
  impl->attach_generation.fetch_add(1U, std::memory_order_acq_rel);
  impl->display_link_active.store(false, std::memory_order_release);
  @autoreleasepool {
    XelloDisplayLinkDelegateProxy* proxy_to_clear = nil;
    CAMetalDisplayLink* link_to_invalidate = nil;
    {
      std::scoped_lock lock(impl->state_mutex);
      proxy_to_clear = impl->proxy;
      link_to_invalidate = impl->display_link;
      impl->proxy = nil;
      impl->display_link = nil;
    }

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
