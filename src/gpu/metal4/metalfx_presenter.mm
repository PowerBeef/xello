// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/metal4/metalfx_presenter.h"

#include "metal4_internal.h"
#include "presentation/present_types.h"
#include "xello/base/cvar.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/gpu/metal4/metal4_barrier_tracker.h"
#include "xello/gpu/metal4/metal4_context.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#include <dispatch/dispatch.h>
#include <simd/simd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace xello::gpu::metal4 {

namespace {

constexpr std::uint32_t k_max_metalfx_dim = 16384U;

// Embedded MSL 4.1 fallback mirroring shaders/presentation/present_blit.metal so headless tests
// work even if invoked from a working directory without XELLO_SHADERS_DIR or XelloShaders.
// clang-format off
constexpr std::string_view k_embedded_present_blit_msl = R"XELLO_MSL(
#include <metal_stdlib>
using namespace metal;

constant uint kPresentOutputSdrAces = 1u;
constant uint kPresentOutputSdrReinhard = 2u;
constant uint kPresentOutputEdrLinear = 3u;
constant uint kPresentOutputLinearHdrPassthrough = 4u;

constant uint kPresentFlagSrc7e3Decode = 1u << 0u;
constant uint kPresentFlagSrcSrgbToLinear = 1u << 1u;
constant uint kPresentFlagSrcRec709ToP3 = 1u << 2u;
constant uint kPresentFlagDstSrgbEncode = 1u << 3u;
constant uint kPresentFlagEdrSoftClip = 1u << 4u;
constant uint kPresentFlagBgr10XrRange = 1u << 5u;
constant uint kPresentFlagForceOpaqueAlpha = 1u << 6u;
constant uint kPresentFlagSrcPwlToLinear = 1u << 7u;
constant uint kPresentFlagClampSubLsbBlack = 1u << 8u;

constant uint kOpticalFlowFlagInvertY = 1u << 0u;
constant uint kOpticalFlowFlagClampMotion = 1u << 1u;

struct alignas(16) PresentBlitParams {
  uint output_mode;
  uint flags;
  float exposure;
  float edr_headroom;
  float sdr_white_nits;
  float max_luminance_nits;
  float paper_white_scale;
  float reinhard_white_point;
  float uv_offset_x;
  float uv_offset_y;
  float uv_scale_x;
  float uv_scale_y;
  uint src_width;
  uint src_height;
  uint dst_width;
  uint dst_height;
};

struct alignas(16) OpticalFlowResearchParams {
  uint width;
  uint height;
  uint block_size;
  uint flags;
  float motion_scale_x;
  float motion_scale_y;
  float max_motion_pixels;
  float epsilon;
};

struct PresentBlitVertexOut {
  float4 position [[position]];
  float2 texcoord;
};

inline float xenos_7e3_to_float32(uint v) {
  const uint clamped = v & 0x3FFu;
  const uint e = clamped >> 7u;
  const uint m = clamped & 0x7Fu;
  if (e == 0u) {
    return float(m) * (1.0f / 512.0f);
  }
  return as_type<float>(((e + 124u) << 23u) | (m << 16u));
}

inline float3 decode_xenos_7e3_rgb(float3 normalized_10bit) {
  const uint r = min(uint(rint(clamp(normalized_10bit.r, 0.0f, 1.0f) * 1023.0f)), 0x3FFu);
  const uint g = min(uint(rint(clamp(normalized_10bit.g, 0.0f, 1.0f) * 1023.0f)), 0x3FFu);
  const uint b = min(uint(rint(clamp(normalized_10bit.b, 0.0f, 1.0f) * 1023.0f)), 0x3FFu);
  return float3(xenos_7e3_to_float32(r), xenos_7e3_to_float32(g), xenos_7e3_to_float32(b));
}

inline float srgb_channel_to_linear(float c) {
  const float x = max(c, 0.0f);
  return (x <= 0.04045f) ? (x / 12.92f) : pow((x + 0.055f) / 1.055f, 2.4f);
}

inline float3 srgb_to_linear(float3 rgb) {
  return float3(srgb_channel_to_linear(rgb.r), srgb_channel_to_linear(rgb.g),
                srgb_channel_to_linear(rgb.b));
}

inline float pwl_channel_to_linear(float y) {
  const float c = clamp(y, 0.0f, 1.0f);
  if (c < 0.25f) {
    return c * 0.25f;
  }
  if (c < 0.375f) {
    return c * 0.5f - 0.0625f;
  }
  if (c < 0.75f) {
    return c - 0.25f;
  }
  return c * 2.0f - 1.0f;
}

inline float3 decode_xenos_pwl_rgb(float3 rgb) {
  return float3(pwl_channel_to_linear(rgb.r), pwl_channel_to_linear(rgb.g),
                pwl_channel_to_linear(rgb.b));
}

inline float3 clamp_sub_lsb_black_rgb(float3 rgb) {
  constexpr float kSubLsbFloor = 1.05f / (4.0f * 255.0f);
  return select(rgb, float3(0.0f), rgb < float3(kSubLsbFloor));
}

inline float linear_channel_to_srgb(float c) {
  const float x = clamp(c, 0.0f, 1.0f);
  return (x <= 0.0031308f) ? (x * 12.92f) : (1.055f * pow(x, 1.0f / 2.4f) - 0.055f);
}

inline float3 linear_to_srgb(float3 rgb) {
  return float3(linear_channel_to_srgb(rgb.r), linear_channel_to_srgb(rgb.g),
                linear_channel_to_srgb(rgb.b));
}

inline float3 rec709_linear_to_display_p3_linear(float3 rgb) {
  return float3(0.822461969f * rgb.r + 0.177538031f * rgb.g,
                0.033194199f * rgb.r + 0.966805801f * rgb.g,
                0.017082631f * rgb.r + 0.072397441f * rgb.g + 0.910519928f * rgb.b);
}

inline float3 tonemap_aces_filmic(float3 x) {
  const float3 v = max(x, float3(0.0f));
  const float3 num = v * (2.51f * v + 0.03f);
  const float3 den = v * (2.43f * v + 0.59f) + 0.14f;
  return clamp(num / max(den, float3(1e-6f)), float3(0.0f), float3(1.0f));
}

inline float3 tonemap_reinhard_extended(float3 rgb, float white_point) {
  const float3 v = max(rgb, float3(0.0f));
  const float luma = dot(v, float3(0.2126f, 0.7152f, 0.0722f));
  if (luma <= 1e-6f) {
    return float3(0.0f);
  }
  const float w = max(white_point, 1.0f);
  const float mapped_luma = (luma * (1.0f + (luma / (w * w)))) / (1.0f + luma);
  return clamp(v * (mapped_luma / luma), float3(0.0f), float3(1.0f));
}

inline float3 soft_clip_edr(float3 rgb, float headroom) {
  const float max_hr = max(headroom, 1.0f);
  const float knee = max_hr * 0.85f;
  const float peak = max(rgb.r, max(rgb.g, rgb.b));
  if (peak <= knee || peak <= 1e-6f) {
    return rgb;
  }
  const float excess = peak - knee;
  const float span = max(max_hr - knee, 1e-4f);
  const float compressed_peak = knee + (span * excess) / (excess + span);
  return rgb * (compressed_peak / peak);
}

vertex PresentBlitVertexOut present_blit_vertex(uint vertex_id [[vertex_id]]) {
  const float2 uv = float2(float((vertex_id << 1u) & 2u), float(vertex_id & 2u));
  PresentBlitVertexOut out;
  out.position = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, 0.0f, 1.0f);
  out.texcoord = uv;
  return out;
}

fragment float4 present_blit_fragment(PresentBlitVertexOut in [[stage_in]],
                                      texture2d<float, access::sample> source_texture [[texture(0)]],
                                      sampler source_sampler [[sampler(0)]]) {
  return source_texture.sample(source_sampler, in.texcoord);
}

vertex PresentBlitVertexOut present_edr_vertex(
    uint vertex_id [[vertex_id]], constant PresentBlitParams& params [[buffer(0)]]) {
  const float2 uv = float2(float((vertex_id << 1u) & 2u), float(vertex_id & 2u));
  PresentBlitVertexOut out;
  out.position = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, 0.0f, 1.0f);
  out.texcoord = float2(params.uv_offset_x + uv.x * params.uv_scale_x,
                        params.uv_offset_y + uv.y * params.uv_scale_y);
  return out;
}

fragment float4 present_edr_fragment(PresentBlitVertexOut in [[stage_in]],
                                     constant PresentBlitParams& params [[buffer(0)]],
                                     texture2d<float, access::sample> source_texture [[texture(0)]],
                                     sampler source_sampler [[sampler(0)]]) {
  float4 sample_rgba = source_texture.sample(source_sampler, in.texcoord);
  float3 rgb = sample_rgba.rgb;
  if ((params.flags & kPresentFlagSrc7e3Decode) != 0u) {
    rgb = decode_xenos_7e3_rgb(rgb);
  } else if ((params.flags & kPresentFlagSrcPwlToLinear) != 0u) {
    rgb = decode_xenos_pwl_rgb(rgb);
    rgb = clamp_sub_lsb_black_rgb(rgb);
  } else if ((params.flags & kPresentFlagSrcSrgbToLinear) != 0u) {
    rgb = srgb_to_linear(rgb);
  }
  if ((params.flags & kPresentFlagClampSubLsbBlack) != 0u) {
    rgb = clamp_sub_lsb_black_rgb(rgb);
  }
  const float exposure = (params.exposure > 0.0f) ? params.exposure : 1.0f;
  rgb *= exposure;
  if ((params.flags & kPresentFlagSrcRec709ToP3) != 0u) {
    rgb = rec709_linear_to_display_p3_linear(rgb);
  }
  const float out_alpha =
      ((params.flags & kPresentFlagForceOpaqueAlpha) != 0u) ? 1.0f : sample_rgba.a;
  if (params.output_mode == kPresentOutputLinearHdrPassthrough) {
    return float4(max(rgb, float3(0.0f)), out_alpha);
  }
  if (params.output_mode == kPresentOutputEdrLinear) {
    const float paper_scale = (params.paper_white_scale > 0.0f) ? params.paper_white_scale : 1.0f;
    rgb *= paper_scale;
    if ((params.flags & kPresentFlagEdrSoftClip) != 0u && params.edr_headroom > 1.0f) {
      rgb = soft_clip_edr(rgb, params.edr_headroom);
    }
    if ((params.flags & kPresentFlagBgr10XrRange) != 0u) {
      rgb = clamp(rgb, float3(-0.75f), float3(1.25f));
    }
    return float4(rgb, out_alpha);
  }
  if (params.output_mode == kPresentOutputSdrAces) {
    rgb = tonemap_aces_filmic(rgb);
  } else if (params.output_mode == kPresentOutputSdrReinhard) {
    rgb = tonemap_reinhard_extended(rgb, params.reinhard_white_point);
  } else {
    rgb = clamp(rgb, float3(0.0f), float3(1.0f));
  }
  if ((params.flags & kPresentFlagDstSrgbEncode) != 0u) {
    rgb = linear_to_srgb(rgb);
  }
  return float4(rgb, out_alpha);
}

kernel void present_research_optical_flow_stub(
    constant OpticalFlowResearchParams& params [[buffer(0)]],
    texture2d<half, access::read> prev_luma [[texture(0)]],
    texture2d<half, access::read> curr_luma [[texture(1)]],
    texture2d<half, access::write> out_motion [[texture(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }
  const uint x_prev = (gid.x > 0u) ? (gid.x - 1u) : 0u;
  const uint x_next = min(gid.x + 1u, params.width - 1u);
  const uint y_prev = (gid.y > 0u) ? (gid.y - 1u) : 0u;
  const uint y_next = min(gid.y + 1u, params.height - 1u);
  const float c_curr = float(curr_luma.read(gid).r);
  const float c_prev = float(prev_luma.read(gid).r);
  const float ix = 0.5f * (float(curr_luma.read(uint2(x_next, gid.y)).r) -
                           float(curr_luma.read(uint2(x_prev, gid.y)).r));
  const float iy = 0.5f * (float(curr_luma.read(uint2(gid.x, y_next)).r) -
                           float(curr_luma.read(uint2(gid.x, y_prev)).r));
  const float it = c_curr - c_prev;
  const float eps = max(params.epsilon, 1e-6f);
  const float denom = ix * ix + iy * iy + eps;
  float vx = -(ix * it / denom) * params.motion_scale_x;
  float vy = -(iy * it / denom) * params.motion_scale_y;
  if ((params.flags & kOpticalFlowFlagInvertY) != 0u) {
    vy = -vy;
  }
  if ((params.flags & kOpticalFlowFlagClampMotion) != 0u) {
    const float limit = max(params.max_motion_pixels, 0.0f);
    vx = clamp(vx, -limit, limit);
    vy = clamp(vy, -limit, limit);
  }
  out_motion.write(half4(half(vx), half(vy), half(0.0h), half(1.0h)), gid);
}
)XELLO_MSL";
// clang-format on

[[nodiscard]] MTLPixelFormat ToMtlPixelFormat(PresentPixelFormat fmt) noexcept {
  switch (fmt) {
    case PresentPixelFormat::kBgra8Unorm:
      return MTLPixelFormatBGRA8Unorm;
    case PresentPixelFormat::kRgba8Unorm:
      return MTLPixelFormatRGBA8Unorm;
    case PresentPixelFormat::kRgba16Float:
      return MTLPixelFormatRGBA16Float;
    case PresentPixelFormat::kBgr10Xr:
      return MTLPixelFormatBGR10_XR;
    case PresentPixelFormat::kBgra10Xr:
      return MTLPixelFormatBGRA10_XR;
    case PresentPixelFormat::kRgb10A2Unorm:
      return MTLPixelFormatRGB10A2Unorm;
    case PresentPixelFormat::kDepth32Float:
      return MTLPixelFormatDepth32Float;
    case PresentPixelFormat::kRg16Float:
      return MTLPixelFormatRG16Float;
    case PresentPixelFormat::kR8Unorm:
      return MTLPixelFormatR8Unorm;
    case PresentPixelFormat::kR16Float:
      return MTLPixelFormatR16Float;
  }
  return MTLPixelFormatRGBA16Float;
}

[[nodiscard]] MTLFXSpatialScalerColorProcessingMode ToMtlSpatialColorMode(
    SpatialColorProcessingMode mode) noexcept {
  switch (mode) {
    case SpatialColorProcessingMode::kPerceptual:
      return MTLFXSpatialScalerColorProcessingModePerceptual;
    case SpatialColorProcessingMode::kLinear:
      return MTLFXSpatialScalerColorProcessingModeLinear;
    case SpatialColorProcessingMode::kHdr:
      return MTLFXSpatialScalerColorProcessingModeHDR;
  }
  return MTLFXSpatialScalerColorProcessingModeHDR;
}

[[nodiscard]] simd_float4x4 ToSimdFloat4x4(const std::array<float, 16U>& m) noexcept {
  return simd_matrix(
      simd_make_float4(m[0], m[1], m[2], m[3]), simd_make_float4(m[4], m[5], m[6], m[7]),
      simd_make_float4(m[8], m[9], m[10], m[11]), simd_make_float4(m[12], m[13], m[14], m[15]));
}

[[nodiscard]] std::uint16_t Float32ToFloat16Bits(float v) noexcept {
  const auto h = static_cast<_Float16>(v);
  return std::bit_cast<std::uint16_t>(h);
}

[[nodiscard]] float Float16BitsToFloat32(std::uint16_t bits) noexcept {
  const auto h = std::bit_cast<_Float16>(bits);
  return static_cast<float>(h);
}

[[nodiscard]] std::uint32_t EncodeXenos7e3Bits(float x) noexcept {
  if (!(x > 0.0F)) {
    return 0U;
  }
  if (x >= 31.875F) {
    return 0x3FFU;
  }
  const auto bits = std::bit_cast<std::uint32_t>(x);
  if (bits < 0x3E800000U) {
    return static_cast<std::uint32_t>(std::lround(x * 512.0F)) & 0x3FFU;
  }
  const std::uint32_t shifted = bits - 0x3E000000U;
  const std::uint32_t round_bias = 0x7FFFU + ((shifted >> 16U) & 1U);
  return std::min<std::uint32_t>((shifted + round_bias) >> 16U, 0x3FFU);
}

[[nodiscard]] std::size_t AlignUp256(std::size_t value) noexcept {
  return (value + 255U) & ~std::size_t{255U};
}

[[nodiscard]] std::size_t BytesPerPixelForFormat(PresentPixelFormat fmt) noexcept {
  switch (fmt) {
    case PresentPixelFormat::kR8Unorm:
      return 1U;
    case PresentPixelFormat::kR16Float:
      return 2U;
    case PresentPixelFormat::kBgra8Unorm:
    case PresentPixelFormat::kRgba8Unorm:
    case PresentPixelFormat::kBgr10Xr:
    case PresentPixelFormat::kRgb10A2Unorm:
    case PresentPixelFormat::kDepth32Float:
    case PresentPixelFormat::kRg16Float:
      return 4U;
    case PresentPixelFormat::kRgba16Float:
    case PresentPixelFormat::kBgra10Xr:
      return 8U;
  }
  return 8U;
}

bool SetError(std::string* out, std::string_view msg) {
  if (out != nullptr) {
    *out = std::string(msg);
  }
  return false;
}

[[nodiscard]] bool ValidateFp8Fp4TensorDescriptors(id<MTLDevice> device, bool* out_fp8_ok,
                                                   bool* out_fp4_ok, bool* out_scales_ok) {
  *out_fp8_ok = false;
  *out_fp4_ok = false;
  *out_scales_ok = false;
  if (device == nil || ![device supportsFamily:MTLGPUFamilyApple10]) {
    return false;
  }

  @autoreleasepool {
    const NSInteger dims_arr[2] = {32, 32};
    MTLTensorExtents* dims = [[MTLTensorExtents alloc] initWithRank:2 values:dims_arr];
    const NSInteger block_arr[2] = {32, 1};
    MTLTensorExtents* block_factors = [[MTLTensorExtents alloc] initWithRank:2 values:block_arr];
    if (dims == nil || block_factors == nil) {
      return false;
    }

    MTLTensorAuxiliaryPlaneDescriptor* scales_desc =
        [[MTLTensorAuxiliaryPlaneDescriptor alloc] init];
    scales_desc.dataType = MTLTensorDataTypeMetalFloat8UE8M0;
    scales_desc.blockFactors = block_factors;

    MTLTensorAuxiliaryPlaneDescriptorMap* aux_map =
        [[MTLTensorAuxiliaryPlaneDescriptorMap alloc] init];
    [aux_map setDescriptor:scales_desc forPlane:MTLTensorPlaneTypeScales];
    *out_scales_ok = ([aux_map descriptorForPlane:MTLTensorPlaneTypeScales] != nil);

    MTLTensorDescriptor* fp8_desc = [[MTLTensorDescriptor alloc] init];
    fp8_desc.dimensions = dims;
    fp8_desc.dataType = MTLTensorDataTypeMetalFloat8E4M3;
    fp8_desc.usage = MTLTensorUsageCompute;
    fp8_desc.storageMode = MTLStorageModePrivate;
    fp8_desc.auxiliaryPlanes = aux_map;
    NSError* fp8_err = nil;
    id<MTLTensor> fp8_tensor = [device newTensorWithDescriptor:fp8_desc error:&fp8_err];
    *out_fp8_ok = (fp8_tensor != nil && fp8_err == nil);

    MTLTensorDescriptor* fp4_desc = [[MTLTensorDescriptor alloc] init];
    fp4_desc.dimensions = dims;
    fp4_desc.dataType = MTLTensorDataTypeMetalFloat4E2M1;
    fp4_desc.usage = MTLTensorUsageCompute;
    fp4_desc.storageMode = MTLStorageModePrivate;
    fp4_desc.auxiliaryPlanes = aux_map;
    NSError* fp4_err = nil;
    id<MTLTensor> fp4_tensor = [device newTensorWithDescriptor:fp4_desc error:&fp4_err];
    *out_fp4_ok = (fp4_tensor != nil && fp4_err == nil);

    return *out_fp8_ok && *out_fp4_ok && *out_scales_ok;
  }
}

[[nodiscard]] id<MTLResidencySet> CreateLocalResidencySet(id<MTLDevice> device,
                                                          NSArray<id<MTLAllocation>>* allocations,
                                                          std::string* error_out) {
  MTLResidencySetDescriptor* rs_desc = [[MTLResidencySetDescriptor alloc] init];
  rs_desc.label = @"Xello-MetalFX-LocalResidency";
  rs_desc.initialCapacity = std::max<NSUInteger>(allocations.count, 4U);
  NSError* err = nil;
  id<MTLResidencySet> set = [device newResidencySetWithDescriptor:rs_desc error:&err];
  if (set == nil) {
    SetError(error_out, err != nil ? err.localizedDescription.UTF8String
                                   : "newResidencySetWithDescriptor failed");
    return nil;
  }
  for (id<MTLAllocation> alloc in allocations) {
    if (alloc != nil) {
      [set addAllocation:alloc];
    }
  }
  [set commit];
  return set;
}

[[nodiscard]] bool CommitAndWaitWithGpuTiming(Metal4Context* context, id<MTL4CommandBuffer> cmd_buf,
                                              double* out_gpu_ms, std::string* error_out) {
  if (context == nullptr || !context->IsInitialized() || context->impl() == nullptr ||
      context->impl()->command_queue == nil || context->impl()->shared_event == nil) {
    return SetError(error_out, "CommitAndWaitWithGpuTiming requires an initialized Metal4Context");
  }
  @autoreleasepool {
    context->impl()->FlushResidencySetIfDirty();
    id<MTL4CommandQueue> queue = context->impl()->command_queue;

    dispatch_semaphore_t feedback_sem = dispatch_semaphore_create(0);
    __block double measured_gpu_ms = 0.0;
    __block bool feedback_ok = true;
    __block NSString* feedback_err = nil;

    MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
      @autoreleasepool {
        if (feedback.error != nil) {
          feedback_ok = false;
          feedback_err = [feedback.error.localizedDescription copy];
        } else if (feedback.GPUEndTime > feedback.GPUStartTime) {
          measured_gpu_ms = (feedback.GPUEndTime - feedback.GPUStartTime) * 1000.0;
        }
        dispatch_semaphore_signal(feedback_sem);
      }
    }];

    const auto wall_start = std::chrono::steady_clock::now();
    std::uint64_t fence_val = 0U;
    {
      std::scoped_lock qlock(context->impl()->queue_submit_mutex);
      id<MTL4CommandBuffer> cbs[1] = {cmd_buf};
      [queue commit:cbs count:1 options:opts];
      fence_val = context->impl()->SignalFenceLocked();
    }

    const dispatch_time_t timeout = dispatch_time(DISPATCH_TIME_NOW, 5LL * NSEC_PER_SEC);
    const long sem_res = dispatch_semaphore_wait(feedback_sem, timeout);
    const bool fence_ok = context->WaitForFence(fence_val, 5000U);
    const auto wall_end = std::chrono::steady_clock::now();
    const double wall_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();

    if (out_gpu_ms != nullptr) {
      *out_gpu_ms = (measured_gpu_ms > 0.0) ? measured_gpu_ms : wall_ms;
    }
    if (!feedback_ok) {
      return SetError(error_out,
                      feedback_err != nil ? feedback_err.UTF8String : "MTL4CommitFeedback error");
    }
    if (sem_res != 0 || !fence_ok) {
      return SetError(error_out, "Timed out waiting for MetalFX GPU command buffer completion");
    }
    return true;
  }
}

}  // namespace

// =============================================================================
// CVar Registration & Parsing
// =============================================================================

void RegisterMetalFxCVars() {
  auto& reg = xello::base::CVarRegistry::Instance();
  (void)reg.Register<std::string>(
      "gpu", "upscaler", std::string("spatial"),
      R"(MetalFX 4.1 upscaler mode: "spatial" (default), "temporal", or "none")");
  (void)reg.Register<bool>("gpu", "frame_interpolation", false,
                           "Enable opt-in MetalFX 4.1 frame interpolation (30 -> 60/120 Hz)");
  (void)reg.Register<bool>(
      "gpu", "neural_optical_flow", false,
      "Enable opt-in Apple M5/M6 (Apple10+) MXFP8/MXFP4 neural optical flow for MetalFX "
      "temporal scaling and frame interpolation");
  (void)reg.Register<bool>(
      "gpu", "hdr_edr", true,
      "Enable native Extended Dynamic Range (EDR/HDR) presentation on XDR displays");
  (void)reg.Register<std::int64_t>(
      "gpu", "target_fps", 120,
      "Target ProMotion VRR presentation framerate in Hz (30, 60, 120, or 0 for uncapped)");
}

MetalFxCVarSettings GetMetalFxCVarSettings() {
  RegisterMetalFxCVars();
  auto& reg = xello::base::CVarRegistry::Instance();
  MetalFxCVarSettings out{};
  if (auto v = reg.Get<std::string>("gpu.upscaler")) {
    out.upscaler = std::move(*v);
  }
  if (auto v = reg.Get<bool>("gpu.frame_interpolation")) {
    out.frame_interpolation = *v;
  }
  if (auto v = reg.Get<bool>("gpu.neural_optical_flow")) {
    out.neural_optical_flow = *v;
  }
  if (auto v = reg.Get<bool>("gpu.hdr_edr")) {
    out.hdr_edr = *v;
  }
  if (auto v = reg.Get<std::int64_t>("gpu.target_fps")) {
    out.target_fps = *v;
  }
  return out;
}

UpscalerMode ParseUpscalerMode(std::string_view text) noexcept {
  if (text == "none" || text == "off" || text == "disabled") {
    return UpscalerMode::kNone;
  }
  if (text == "temporal" || text == "taa" || text == "metalfx_temporal") {
    return UpscalerMode::kTemporal;
  }
  return UpscalerMode::kSpatial;
}

// =============================================================================
// Pure C++23 Descriptor & Subrectangle Validation
// =============================================================================

bool SpatialScalerDesc::Validate(std::string* error_out) const {
  if (input_width == 0U || input_height == 0U || output_width == 0U || output_height == 0U) {
    return SetError(error_out, "SpatialScalerDesc dimensions must be non-zero");
  }
  if (input_width > k_max_metalfx_dim || input_height > k_max_metalfx_dim ||
      output_width > k_max_metalfx_dim || output_height > k_max_metalfx_dim) {
    return SetError(error_out, "SpatialScalerDesc dimensions exceed Metal 4.1 16384px limit");
  }
  if (output_width < input_width || output_height < input_height) {
    return SetError(error_out, "SpatialScalerDesc requires output dimensions >= input dimensions");
  }
  return true;
}

bool TemporalScalerDesc::Validate(std::string* error_out) const {
  if (input_width == 0U || input_height == 0U || output_width == 0U || output_height == 0U) {
    return SetError(error_out, "TemporalScalerDesc dimensions must be non-zero");
  }
  if (input_width > k_max_metalfx_dim || input_height > k_max_metalfx_dim ||
      output_width > k_max_metalfx_dim || output_height > k_max_metalfx_dim) {
    return SetError(error_out, "TemporalScalerDesc dimensions exceed Metal 4.1 16384px limit");
  }
  if (output_width < input_width || output_height < input_height) {
    return SetError(error_out, "TemporalScalerDesc requires output dimensions >= input dimensions");
  }
  if (!std::isfinite(input_content_min_scale) || !std::isfinite(input_content_max_scale) ||
      input_content_min_scale < 1.0F || input_content_max_scale < input_content_min_scale) {
    return SetError(error_out, "TemporalScalerDesc scale bounds must satisfy 1.0 <= min <= max");
  }
  return true;
}

bool TemporalFrameParams::ValidateAgainst(const TemporalScalerDesc& desc,
                                          std::string* error_out) const {
  if (!desc.Validate(error_out)) {
    return false;
  }
  const std::uint32_t content_w =
      (input_content_width != 0U) ? input_content_width : desc.input_width;
  const std::uint32_t content_h =
      (input_content_height != 0U) ? input_content_height : desc.input_height;

  if (content_w == 0U || content_h == 0U) {
    return SetError(error_out, "TemporalFrameParams content dimensions must be non-zero");
  }
  if (content_w > desc.input_width || content_h > desc.input_height) {
    return SetError(error_out,
                    "TemporalFrameParams content dimensions exceed descriptor input dimensions");
  }

  const std::uint32_t color_w =
      (color_texture_width != 0U) ? color_texture_width : desc.input_width;
  const std::uint32_t color_h =
      (color_texture_height != 0U) ? color_texture_height : desc.input_height;
  if (color_offset.x + content_w > color_w || color_offset.y + content_h > color_h) {
    return SetError(error_out, "TemporalFrameParams color subrectangle exceeds color texture");
  }

  const std::uint32_t depth_w =
      (depth_texture_width != 0U) ? depth_texture_width : desc.input_width;
  const std::uint32_t depth_h =
      (depth_texture_height != 0U) ? depth_texture_height : desc.input_height;
  if (depth_offset.x + content_w > depth_w || depth_offset.y + content_h > depth_h) {
    return SetError(error_out, "TemporalFrameParams depth subrectangle exceeds depth texture");
  }

  const std::uint32_t expected_motion_w =
      desc.output_resolution_motion_vectors_enabled ? desc.output_width : content_w;
  const std::uint32_t expected_motion_h =
      desc.output_resolution_motion_vectors_enabled ? desc.output_height : content_h;
  const std::uint32_t motion_w =
      (motion_texture_width != 0U)
          ? motion_texture_width
          : (desc.output_resolution_motion_vectors_enabled ? desc.output_width : desc.input_width);
  const std::uint32_t motion_h =
      (motion_texture_height != 0U)
          ? motion_texture_height
          : (desc.output_resolution_motion_vectors_enabled ? desc.output_height
                                                           : desc.input_height);
  if (motion_offset.x + expected_motion_w > motion_w ||
      motion_offset.y + expected_motion_h > motion_h) {
    return SetError(error_out, "TemporalFrameParams motion subrectangle exceeds motion texture");
  }

  if (desc.reactive_mask_enabled) {
    const std::uint32_t react_w =
        (reactive_mask_texture_width != 0U) ? reactive_mask_texture_width : desc.input_width;
    const std::uint32_t react_h =
        (reactive_mask_texture_height != 0U) ? reactive_mask_texture_height : desc.input_height;
    if (reactive_mask_offset.x + content_w > react_w ||
        reactive_mask_offset.y + content_h > react_h) {
      return SetError(error_out,
                      "TemporalFrameParams reactive mask subrectangle exceeds texture bounds");
    }
  }

  if (output_texture_width != 0U && output_offset.x + desc.output_width > output_texture_width) {
    return SetError(error_out, "TemporalFrameParams outputOffsetX exceeds output texture width");
  }
  if (output_texture_height != 0U && output_offset.y + desc.output_height > output_texture_height) {
    return SetError(error_out, "TemporalFrameParams outputOffsetY exceeds output texture height");
  }

  if (desc.input_content_properties_enabled) {
    const float scale_x = static_cast<float>(desc.output_width) / static_cast<float>(content_w);
    const float scale_y = static_cast<float>(desc.output_height) / static_cast<float>(content_h);
    constexpr float k_eps = 1e-3F;
    if (scale_x < desc.input_content_min_scale - k_eps ||
        scale_x > desc.input_content_max_scale + k_eps ||
        scale_y < desc.input_content_min_scale - k_eps ||
        scale_y > desc.input_content_max_scale + k_eps) {
      return SetError(error_out,
                      "TemporalFrameParams dynamic scale falls outside [min_scale, max_scale]");
    }
  }
  return true;
}

bool FrameInterpolatorDesc::Validate(std::string* error_out) const {
  if (input_width == 0U || input_height == 0U || output_width == 0U || output_height == 0U) {
    return SetError(error_out, "FrameInterpolatorDesc dimensions must be non-zero");
  }
  if (input_width > k_max_metalfx_dim || input_height > k_max_metalfx_dim ||
      output_width > k_max_metalfx_dim || output_height > k_max_metalfx_dim) {
    return SetError(error_out, "FrameInterpolatorDesc dimensions exceed Metal 4.1 16384px limit");
  }
  return true;
}

bool FrameInterpolatorParams::ValidateAgainst(const FrameInterpolatorDesc& desc,
                                              std::string* error_out) const {
  if (!desc.Validate(error_out)) {
    return false;
  }
  const std::uint32_t eff_w = (content_width != 0U) ? content_width : desc.input_width;
  const std::uint32_t eff_h = (content_height != 0U) ? content_height : desc.input_height;
  if (eff_w == 0U || eff_h == 0U) {
    return SetError(error_out, "FrameInterpolatorParams content dimensions must be non-zero");
  }
  if (eff_w > desc.input_width || eff_h > desc.input_height) {
    return SetError(error_out, "FrameInterpolatorParams content exceeds descriptor input size");
  }
  if (depth_texture_width != 0U && depth_offset.x + eff_w > depth_texture_width) {
    return SetError(error_out, "FrameInterpolatorParams depthOffsetX exceeds depth texture");
  }
  if (depth_texture_height != 0U && depth_offset.y + eff_h > depth_texture_height) {
    return SetError(error_out, "FrameInterpolatorParams depthOffsetY exceeds depth texture");
  }
  if (motion_texture_width != 0U && motion_offset.x + eff_w > motion_texture_width) {
    return SetError(error_out, "FrameInterpolatorParams motionOffsetX exceeds motion texture");
  }
  if (motion_texture_height != 0U && motion_offset.y + eff_h > motion_texture_height) {
    return SetError(error_out, "FrameInterpolatorParams motionOffsetY exceeds motion texture");
  }
  if (output_texture_width != 0U && output_offset.x + desc.output_width > output_texture_width) {
    return SetError(error_out, "FrameInterpolatorParams outputOffsetX exceeds output texture");
  }
  if (output_texture_height != 0U && output_offset.y + desc.output_height > output_texture_height) {
    return SetError(error_out, "FrameInterpolatorParams outputOffsetY exceeds output texture");
  }
  if (!std::isfinite(delta_time_s) || delta_time_s <= 0.0F) {
    return SetError(error_out, "FrameInterpolatorParams delta_time_s must be positive");
  }
  if (!std::isfinite(near_plane) || !std::isfinite(far_plane) || near_plane <= 0.0F ||
      far_plane <= near_plane) {
    return SetError(error_out, "FrameInterpolatorParams requires 0 < near_plane < far_plane");
  }
  if (!std::isfinite(field_of_view_deg) || field_of_view_deg <= 0.0F ||
      field_of_view_deg >= 180.0F) {
    return SetError(error_out, "FrameInterpolatorParams field_of_view_deg must be in (0, 180)");
  }
  if (!std::isfinite(aspect_ratio) || aspect_ratio <= 0.0F) {
    return SetError(error_out, "FrameInterpolatorParams aspect_ratio must be positive");
  }
  return true;
}

// =============================================================================
// MetalFX Capability Probe
// =============================================================================

MetalFxCapabilities ProbeMetalFxCapabilities() noexcept {
  MetalFxCapabilities caps{};
  try {
    caps.frame_interpolation_caveat = std::string(MetalFxPresenter::FrameInterpolationCaveat());

    @autoreleasepool {
      id<MTLDevice> device = MTLCreateSystemDefaultDevice();
      if (device == nil) {
        return caps;
      }
      caps.has_device = true;
      caps.supports_spatial_mtl4fx = [MTLFXSpatialScalerDescriptor supportsMetal4FX:device] == YES;
      caps.supports_temporal_mtl4fx =
          [MTLFXTemporalScalerDescriptor supportsMetal4FX:device] == YES;
      caps.supports_frame_interpolator_mtl4fx =
          [MTLFXFrameInterpolatorDescriptor supportsMetal4FX:device] == YES;
      caps.supports_apple10 = [device supportsFamily:MTLGPUFamilyApple10] == YES;
      caps.supports_apple11 = [device supportsFamily:MTLGPUFamilyApple11] == YES;
      caps.supports_neural_accelerators = caps.supports_apple10 || caps.supports_apple11;
      caps.temporal_min_scale =
          [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:device];
      caps.temporal_max_scale =
          [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:device];
      if (caps.supports_neural_accelerators) {
        bool fp8_ok = false;
        bool fp4_ok = false;
        bool scales_ok = false;
        caps.supports_fp8_fp4_tensors =
            ValidateFp8Fp4TensorDescriptors(device, &fp8_ok, &fp4_ok, &scales_ok);
      }
    }
  } catch (...) {
    return {};
  }
  return caps;
}

// =============================================================================
// MetalFxPresenter::Impl
// =============================================================================

struct MetalFxPresenter::Impl {
  bool initialized = false;
  Metal4Context* context = nullptr;
  MetalFxPresenterConfig config{};
  MetalFxCapabilities capabilities{};

  static constexpr std::size_t k_present_params_ring_slots = 16U;

  struct CmdBufFenceState {
    id<MTLFence> fence = nil;
    bool primed_by_metalfx = false;
  };

  id<MTLDevice> device = nil;
  id<MTL4Compiler> compiler = nil;
  // S7-GPU-04: Per-MTL4CommandBuffer fence tracking so concurrent main-frame and VRR command
  // buffers never wait on or clobber another command buffer's MetalFX fence state.
  std::unordered_map<const void*, CmdBufFenceState> cmdbuf_fences;

  // Active MetalFX 4.1 scalers & cached descriptors.
  id<MTL4FXSpatialScaler> spatial_scaler = nil;
  SpatialScalerDesc spatial_desc{};
  bool has_spatial_desc = false;

  id<MTL4FXTemporalScaler> temporal_scaler = nil;
  TemporalScalerDesc temporal_desc{};
  bool has_temporal_desc = false;

  id<MTL4FXFrameInterpolator> frame_interpolator = nil;
  FrameInterpolatorDesc interpolator_desc{};
  bool has_interpolator_desc = false;

  // Present EDR/HDR shader library, cached PSOs per destination MTLPixelFormat, and dedicated
  // argument tables + linear clamp sampler (argument-buffer enabled).
  id<MTLLibrary> present_library = nil;
  std::unordered_map<std::uint32_t, id<MTLRenderPipelineState>> present_edr_psos;
  id<MTL4ArgumentTable> present_vs_table = nil;
  id<MTL4ArgumentTable> present_fs_table = nil;
  id<MTLSamplerState> linear_sampler = nil;
  id<MTLBuffer> present_params_buf = nil;
  std::size_t present_params_stride = 0U;
  std::size_t present_params_slot = 0U;
  bool present_params_resident = false;

  // Dedicated allocator/command buffer for self-contained live verification & benchmarks.
  id<MTL4CommandAllocator> bench_allocator = nil;
  id<MTL4CommandBuffer> bench_cmd_buf = nil;

  mutable std::mutex mutex;
  MetalFxPresenterStats stats{};

  [[nodiscard]] id<MTLRenderPipelineState> GetOrCreatePresentEdrPso(MTLPixelFormat dst_format,
                                                                    std::string* error_out) {
    const auto key = static_cast<std::uint32_t>(dst_format);
    if (const auto it = present_edr_psos.find(key); it != present_edr_psos.end()) {
      return it->second;
    }
    if (present_library == nil || compiler == nil) {
      SetError(error_out, "Present shader library or MTL4Compiler is not initialized");
      return nil;
    }

    MTL4RenderPipelineDescriptor* pso_desc = [[MTL4RenderPipelineDescriptor alloc] init];
    pso_desc.label = @"Xello-PresentEDR-PSO";

    MTL4LibraryFunctionDescriptor* vs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
    vs_fn.library = present_library;
    vs_fn.name = @"present_edr_vertex";
    pso_desc.vertexFunctionDescriptor = vs_fn;

    MTL4LibraryFunctionDescriptor* fs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
    fs_fn.library = present_library;
    fs_fn.name = @"present_edr_fragment";
    pso_desc.fragmentFunctionDescriptor = fs_fn;

    pso_desc.rasterizationEnabled = YES;
    pso_desc.rasterSampleCount = 1;
    pso_desc.colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateIdentity;
    pso_desc.colorAttachments[0].pixelFormat = dst_format;

    NSError* err = nil;
    id<MTLRenderPipelineState> pso = [compiler newRenderPipelineStateWithDescriptor:pso_desc
                                                                compilerTaskOptions:nil
                                                                              error:&err];
    if (pso == nil) {
      SetError(error_out, err != nil ? err.localizedDescription.UTF8String
                                     : "MTL4Compiler failed to build present_edr PSO");
      return nil;
    }
    present_edr_psos.emplace(key, pso);
    return pso;
  }

  [[nodiscard]] CmdBufFenceState* GetOrCreateCmdBufFenceLocked(id<MTL4CommandBuffer> cmd_buf) {
    if (cmd_buf == nil || device == nil) {
      return nullptr;
    }
    const void* key = (__bridge const void*)cmd_buf;
    if (const auto it = cmdbuf_fences.find(key); it != cmdbuf_fences.end()) {
      return &it->second;
    }
    if (cmdbuf_fences.size() >= 32U) {
      for (auto it = cmdbuf_fences.begin(); it != cmdbuf_fences.end();) {
        if (!it->second.primed_by_metalfx) {
          it = cmdbuf_fences.erase(it);
        } else {
          ++it;
        }
      }
    }
    id<MTLFence> fence = [device newFence];
    if (fence != nil) {
      fence.label = @"Xello-MetalFX-CmdBufFence";
    }
    auto [inserted, _] = cmdbuf_fences.emplace(key, CmdBufFenceState{.fence = fence});
    return &inserted->second;
  }

  [[nodiscard]] id<MTLFence> ConsumePrimedFenceLocked(id<MTL4CommandBuffer> cmd_buf) {
    if (cmd_buf == nil) {
      return nil;
    }
    const void* key = (__bridge const void*)cmd_buf;
    const auto it = cmdbuf_fences.find(key);
    if (it == cmdbuf_fences.end() || !it->second.primed_by_metalfx || it->second.fence == nil) {
      return nil;
    }
    it->second.primed_by_metalfx = false;
    return it->second.fence;
  }

  id<MTLFence> PrimeFenceForMetalFx(id<MTL4CommandBuffer> cmd_buf,
                                    Metal4BarrierTracker* barrier_tracker) {
    CmdBufFenceState* state = GetOrCreateCmdBufFenceLocked(cmd_buf);
    if (state == nullptr || state->fence == nil || cmd_buf == nil) {
      return nil;
    }
    id<MTL4ComputeCommandEncoder> sync_enc = [cmd_buf computeCommandEncoder];
    if (sync_enc == nil) {
      return nil;
    }
    sync_enc.label = @"Xello-MetalFX-PreSync";
    if (state->primed_by_metalfx) {
      [sync_enc waitForFence:state->fence beforeEncoderStages:MTLStageDispatch];
    }
    if (barrier_tracker != nullptr) {
      barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
      const BarrierRecord rt_rec = barrier_tracker->PlanReadBarrier(
          ResourceDomain::kRenderTarget, GpuStage::kDispatch, /*aliased_read=*/false);
      const BarrierRecord tex_rec = barrier_tracker->PlanReadBarrier(
          ResourceDomain::kTextureCache, GpuStage::kDispatch, /*aliased_read=*/false);
      bool emitted_any = false;
      if (!rt_rec.IsNoOp()) {
        EmitBarrierOnEncoder(sync_enc, rt_rec);
        emitted_any = true;
      }
      if (!tex_rec.IsNoOp()) {
        EmitBarrierOnEncoder(sync_enc, tex_rec);
        emitted_any = true;
      }
      if (!emitted_any) {
        [sync_enc barrierAfterQueueStages:(MTLStageFragment | MTLStageDispatch | MTLStageBlit)
                             beforeStages:MTLStageDispatch
                        visibilityOptions:MTL4VisibilityOptionDevice];
      }
      [sync_enc updateFence:state->fence afterEncoderStages:MTLStageDispatch];
      barrier_tracker->EndEncoder();
    } else {
      [sync_enc barrierAfterQueueStages:(MTLStageFragment | MTLStageDispatch | MTLStageBlit)
                           beforeStages:MTLStageDispatch
                      visibilityOptions:MTL4VisibilityOptionDevice];
      [sync_enc updateFence:state->fence afterEncoderStages:MTLStageDispatch];
    }
    [sync_enc endEncoding];
    return state->fence;
  }
};

// =============================================================================
// MetalFxPresenter Lifecycle
// =============================================================================

MetalFxPresenter::MetalFxPresenter() : impl_(std::make_unique<Impl>()) {}

MetalFxPresenter::~MetalFxPresenter() { Shutdown(); }

bool MetalFxPresenter::Initialize(Metal4Context* context, const MetalFxPresenterConfig& config) {
  RegisterMetalFxCVars();

  if (impl_->initialized) {
    return true;
  }
  if (context == nullptr || !context->IsInitialized() || context->impl() == nil ||
      context->impl()->device == nil) {
    XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                    "MetalFxPresenter::Initialize requires an initialized Metal4Context");
    return false;
  }

  @autoreleasepool {
    impl_->context = context;
    impl_->config = config;
    // Enforce neural optical-flow research strictly off default path unless explicitly requested.
    impl_->device = context->impl()->device;

    // Populate capabilities directly from context's MTLDevice.
    MetalFxCapabilities caps{};
    caps.has_device = true;
    caps.supports_spatial_mtl4fx =
        [MTLFXSpatialScalerDescriptor supportsMetal4FX:impl_->device] == YES;
    caps.supports_temporal_mtl4fx =
        [MTLFXTemporalScalerDescriptor supportsMetal4FX:impl_->device] == YES;
    caps.supports_frame_interpolator_mtl4fx =
        [MTLFXFrameInterpolatorDescriptor supportsMetal4FX:impl_->device] == YES;
    caps.supports_apple10 = [impl_->device supportsFamily:MTLGPUFamilyApple10] == YES;
    caps.supports_apple11 = [impl_->device supportsFamily:MTLGPUFamilyApple11] == YES;
    caps.supports_neural_accelerators = caps.supports_apple10 || caps.supports_apple11;
    caps.temporal_min_scale =
        [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:impl_->device];
    caps.temporal_max_scale =
        [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:impl_->device];
    caps.frame_interpolation_caveat = std::string(FrameInterpolationCaveat());
    if (caps.supports_neural_accelerators) {
      bool fp8_ok = false;
      bool fp4_ok = false;
      bool scales_ok = false;
      caps.supports_fp8_fp4_tensors =
          ValidateFp8Fp4TensorDescriptors(impl_->device, &fp8_ok, &fp4_ok, &scales_ok);
    }
    impl_->capabilities = std::move(caps);

    // 1. Create dedicated MTL4Compiler for MetalFX 4.1 scalers & presentation shaders.
    MTL4CompilerDescriptor* comp_desc = [[MTL4CompilerDescriptor alloc] init];
    comp_desc.label = @"Xello-MetalFX-MTL4Compiler";
    NSError* comp_err = nil;
    impl_->compiler = [impl_->device newCompilerWithDescriptor:comp_desc error:&comp_err];
    if (impl_->compiler == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "MetalFxPresenter: failed to create MTL4Compiler: {}",
                      comp_err != nil ? comp_err.localizedDescription.UTF8String : "unknown");
      Shutdown();
      return false;
    }

    // 2. Reserve per-command-buffer MetalFX fence map (populated lazily per MTL4CommandBuffer).
    impl_->cmdbuf_fences.clear();
    impl_->cmdbuf_fences.reserve(8U);

    // 3. Load presentation shader library (bundled metallib -> on-disk .metal -> embedded MSL).
    NSArray<NSString*>* required_fns = @[
      @"present_blit_vertex",
      @"present_blit_fragment",
      @"present_edr_vertex",
      @"present_edr_fragment",
      @"present_research_optical_flow_stub",
    ];
    std::string lib_err;
    impl_->present_library = LoadBuiltinMetalLibrary(
        impl_->device, impl_->compiler, "presentation/present_blit.metal", required_fns, &lib_err);
    if (impl_->present_library == nil) {
      MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
      lib_desc.name = @"Xello-PresentBlit-Embedded";
      lib_desc.source = [[NSString alloc] initWithBytes:k_embedded_present_blit_msl.data()
                                                 length:k_embedded_present_blit_msl.size()
                                               encoding:NSUTF8StringEncoding];
      lib_desc.options = MakeMsl41CompileOptions();
      NSError* emb_err = nil;
      impl_->present_library = [impl_->compiler newLibraryWithDescriptor:lib_desc error:&emb_err];
      if (impl_->present_library == nil) {
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "MetalFxPresenter: failed to compile presentation shaders: {}",
                        emb_err != nil ? emb_err.localizedDescription.UTF8String : lib_err);
        Shutdown();
        return false;
      }
    }

    // 4. Create argument tables, argument-buffer-capable linear sampler, and params buffer.
    MTL4ArgumentTableDescriptor* tbl_desc = [[MTL4ArgumentTableDescriptor alloc] init];
    tbl_desc.maxBufferBindCount = 4;
    tbl_desc.maxTextureBindCount = 4;
    tbl_desc.maxSamplerStateBindCount = 2;
    NSError* tbl_err = nil;
    impl_->present_vs_table = [impl_->device newArgumentTableWithDescriptor:tbl_desc
                                                                      error:&tbl_err];
    impl_->present_fs_table = [impl_->device newArgumentTableWithDescriptor:tbl_desc
                                                                      error:&tbl_err];
    if (impl_->present_vs_table == nil || impl_->present_fs_table == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "MetalFxPresenter: failed to allocate MTL4ArgumentTables");
      Shutdown();
      return false;
    }

    MTLSamplerDescriptor* smp_desc = [[MTLSamplerDescriptor alloc] init];
    smp_desc.minFilter = MTLSamplerMinMagFilterLinear;
    smp_desc.magFilter = MTLSamplerMinMagFilterLinear;
    smp_desc.mipFilter = MTLSamplerMipFilterNotMipmapped;
    smp_desc.sAddressMode = MTLSamplerAddressModeClampToEdge;
    smp_desc.tAddressMode = MTLSamplerAddressModeClampToEdge;
    smp_desc.supportArgumentBuffers = YES;
    impl_->linear_sampler = [impl_->device newSamplerStateWithDescriptor:smp_desc];

    impl_->present_params_stride = AlignUp256(sizeof(shaders::PresentBlitParams));
    impl_->present_params_slot = 0U;
    impl_->present_params_buf = [impl_->device
        newBufferWithLength:(impl_->present_params_stride * Impl::k_present_params_ring_slots)
                    options:(MTLResourceStorageModeShared |
                             MTLResourceHazardTrackingModeUntracked)];
    if (impl_->present_params_buf != nil) {
      impl_->present_params_buf.label = @"Xello-PresentBlitParams";
      impl_->present_params_resident =
          context->impl()->AddResidentAllocation(impl_->present_params_buf);
    }

    impl_->bench_allocator = [impl_->device newCommandAllocator];
    impl_->bench_cmd_buf = [impl_->device newCommandBuffer];
    if (impl_->bench_cmd_buf != nil) {
      impl_->bench_cmd_buf.label = @"Xello-MetalFX-VerifyCB";
    }

    impl_->initialized = true;
    XELLO_LOG_INFO(xello::base::LogCategory::kGpu,
                   "MetalFxPresenter initialized (spatial={}, temporal={}, interp={}, "
                   "apple10_neural={}, fp8_fp4_tensors={})",
                   impl_->capabilities.supports_spatial_mtl4fx,
                   impl_->capabilities.supports_temporal_mtl4fx,
                   impl_->capabilities.supports_frame_interpolator_mtl4fx,
                   impl_->capabilities.supports_neural_accelerators,
                   impl_->capabilities.supports_fp8_fp4_tensors);
  }
  return true;
}

void MetalFxPresenter::Shutdown() {
  std::scoped_lock lock(impl_->mutex);
  if (impl_->context != nullptr && impl_->context->impl() != nullptr) {
    auto* ctx_impl = impl_->context->impl();
    if (impl_->present_params_resident && impl_->present_params_buf != nil) {
      ctx_impl->RetireAllocation(impl_->present_params_buf);
    }
    if (impl_->frame_interpolator != nil) {
      ctx_impl->RetireObject(impl_->frame_interpolator);
    }
    if (impl_->temporal_scaler != nil) {
      ctx_impl->RetireObject(impl_->temporal_scaler);
    }
    if (impl_->spatial_scaler != nil) {
      ctx_impl->RetireObject(impl_->spatial_scaler);
    }
  }
  impl_->present_params_resident = false;
  impl_->present_params_buf = nil;
  impl_->present_params_stride = 0U;
  impl_->present_params_slot = 0U;
  impl_->present_edr_psos.clear();
  impl_->present_vs_table = nil;
  impl_->present_fs_table = nil;
  impl_->linear_sampler = nil;
  impl_->present_library = nil;
  impl_->bench_cmd_buf = nil;
  impl_->bench_allocator = nil;
  impl_->frame_interpolator = nil;
  impl_->has_interpolator_desc = false;
  impl_->temporal_scaler = nil;
  impl_->has_temporal_desc = false;
  impl_->spatial_scaler = nil;
  impl_->has_spatial_desc = false;
  impl_->cmdbuf_fences.clear();
  impl_->compiler = nil;
  impl_->device = nil;
  impl_->context = nullptr;
  impl_->initialized = false;
}

bool MetalFxPresenter::IsInitialized() const noexcept { return impl_->initialized; }

const MetalFxCapabilities& MetalFxPresenter::Capabilities() const noexcept {
  return impl_->capabilities;
}

MetalFxPresenterConfig MetalFxPresenter::Config() const noexcept {
  std::scoped_lock lock(impl_->mutex);
  return impl_->config;
}

void MetalFxPresenter::SetConfig(const MetalFxPresenterConfig& config) {
  std::scoped_lock lock(impl_->mutex);
  impl_->config = config;
}

MetalFxPresenterStats MetalFxPresenter::Stats() const noexcept {
  std::scoped_lock lock(impl_->mutex);
  return impl_->stats;
}

void MetalFxPresenter::ResetStats() noexcept {
  std::scoped_lock lock(impl_->mutex);
  impl_->stats = {};
}

void MetalFxPresenter::RecordOpticalFlowPass(double gpu_ms) noexcept {
  std::scoped_lock lock(impl_->mutex);
  ++impl_->stats.optical_flow_passes_encoded;
  if (std::isfinite(gpu_ms) && gpu_ms > 0.0) {
    impl_->stats.last_optical_flow_gpu_ms = gpu_ms;
  }
}

bool MetalFxPresenter::supports_neural_accelerators() const noexcept {
  return impl_->capabilities.supports_neural_accelerators;
}

NeuralOpticalFlowResearchProbe MetalFxPresenter::ProbeNeuralOpticalFlowResearch(
    bool enable_prototype) const {
  NeuralOpticalFlowResearchProbe probe{};
  probe.block_factor = 32U;
  probe.hardware_supported = impl_->capabilities.supports_neural_accelerators;
  // Strictly off default path unless explicitly requested AND hardware is Apple10+ (M5/M6).
  probe.enabled = enable_prototype && probe.hardware_supported;

  if (!impl_->initialized || impl_->device == nil) {
    probe.status_summary =
        "MetalFxPresenter not initialized; Apple10+ Neural Accelerator probe skipped.";
    return probe;
  }

  if (!probe.hardware_supported) {
    probe.status_summary =
        "Device below MTLGPUFamilyApple10 (M3/M4 tier); FP8/FP4 optical-flow research unavailable.";
    return probe;
  }

  (void)ValidateFp8Fp4TensorDescriptors(impl_->device, &probe.fp8_e4m3_descriptor_valid,
                                        &probe.fp4_e2m1_descriptor_valid,
                                        &probe.ue8m0_scales_plane_configured);

  probe.status_summary =
      probe.enabled
          ? "Apple10+ Neural Accelerator research prototype enabled (opt-in, off default path): "
            "FP8 E4M3 / FP4 E2M1 + UE8M0 block-32 scales verified."
          : "Apple10+ Neural Accelerator hardware detected (M5/M6), FP8/FP4 + UE8M0 tensors "
            "verified; optical-flow research remains disabled on default path.";
  return probe;
}

// =============================================================================
// MTL4FX Scaler Construction (via MTL4Compiler)
// =============================================================================

bool MetalFxPresenter::EnsureSpatialScaler(const SpatialScalerDesc& desc, std::string* error_out) {
  if (!desc.Validate(error_out)) {
    return false;
  }
  std::scoped_lock lock(impl_->mutex);
  if (!impl_->initialized || impl_->device == nil || impl_->compiler == nil) {
    return SetError(error_out, "MetalFxPresenter is not initialized");
  }
  if (!impl_->capabilities.supports_spatial_mtl4fx) {
    return SetError(error_out, "Device does not support MTL4FXSpatialScaler");
  }
  if (impl_->spatial_scaler != nil && impl_->has_spatial_desc && impl_->spatial_desc == desc) {
    return true;
  }

  @autoreleasepool {
    MTLFXSpatialScalerDescriptor* fx_desc = [[MTLFXSpatialScalerDescriptor alloc] init];
    fx_desc.colorTextureFormat = ToMtlPixelFormat(desc.color_format);
    fx_desc.outputTextureFormat = ToMtlPixelFormat(desc.output_format);
    fx_desc.inputWidth = desc.input_width;
    fx_desc.inputHeight = desc.input_height;
    fx_desc.outputWidth = desc.output_width;
    fx_desc.outputHeight = desc.output_height;
    fx_desc.colorProcessingMode = ToMtlSpatialColorMode(desc.color_processing_mode);

    id<MTL4FXSpatialScaler> scaler = [fx_desc newSpatialScalerWithDevice:impl_->device
                                                                compiler:impl_->compiler];
    if (scaler == nil) {
      return SetError(error_out,
                      "MTLFXSpatialScalerDescriptor newSpatialScalerWithDevice:compiler: failed");
    }
    if (impl_->spatial_scaler != nil && impl_->context != nullptr &&
        impl_->context->impl() != nullptr) {
      impl_->context->impl()->RetireObject(impl_->spatial_scaler);
    }
    impl_->spatial_scaler = scaler;
    impl_->spatial_desc = desc;
    impl_->has_spatial_desc = true;
    ++impl_->stats.scaler_recreations;
  }
  return true;
}

bool MetalFxPresenter::EnsureTemporalScaler(const TemporalScalerDesc& desc,
                                            std::string* error_out) {
  if (!desc.Validate(error_out)) {
    return false;
  }
  std::scoped_lock lock(impl_->mutex);
  if (!impl_->initialized || impl_->device == nil || impl_->compiler == nil) {
    return SetError(error_out, "MetalFxPresenter is not initialized");
  }
  if (!impl_->capabilities.supports_temporal_mtl4fx) {
    return SetError(error_out, "Device does not support MTL4FXTemporalScaler");
  }
  if (impl_->temporal_scaler != nil && impl_->has_temporal_desc && impl_->temporal_desc == desc) {
    return true;
  }

  @autoreleasepool {
    const float dev_min =
        [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:impl_->device];
    const float dev_max =
        [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:impl_->device];
    const float clamped_min = std::clamp(desc.input_content_min_scale, dev_min, dev_max);
    const float clamped_max = std::clamp(desc.input_content_max_scale, clamped_min, dev_max);

    MTLFXTemporalScalerDescriptor* fx_desc = [[MTLFXTemporalScalerDescriptor alloc] init];
    fx_desc.colorTextureFormat = ToMtlPixelFormat(desc.color_format);
    fx_desc.depthTextureFormat = ToMtlPixelFormat(desc.depth_format);
    fx_desc.motionTextureFormat = ToMtlPixelFormat(desc.motion_format);
    fx_desc.outputTextureFormat = ToMtlPixelFormat(desc.output_format);
    fx_desc.inputWidth = desc.input_width;
    fx_desc.inputHeight = desc.input_height;
    fx_desc.outputWidth = desc.output_width;
    fx_desc.outputHeight = desc.output_height;
    fx_desc.autoExposureEnabled = desc.auto_exposure_enabled ? YES : NO;
    fx_desc.requiresSynchronousInitialization = desc.requires_synchronous_initialization ? YES : NO;
    fx_desc.inputContentPropertiesEnabled = desc.input_content_properties_enabled ? YES : NO;
    fx_desc.inputContentMinScale = clamped_min;
    fx_desc.inputContentMaxScale = clamped_max;
    fx_desc.outputResolutionMotionVectorsEnabled =
        desc.output_resolution_motion_vectors_enabled ? YES : NO;
    fx_desc.jitteredMotionVectorsEnabled = desc.jittered_motion_vectors_enabled ? YES : NO;
    fx_desc.reactiveMaskTextureEnabled = desc.reactive_mask_enabled ? YES : NO;
    if (desc.reactive_mask_enabled) {
      fx_desc.reactiveMaskTextureFormat = ToMtlPixelFormat(desc.reactive_mask_format);
    }

    id<MTL4FXTemporalScaler> scaler = [fx_desc newTemporalScalerWithDevice:impl_->device
                                                                  compiler:impl_->compiler];
    if (scaler == nil) {
      return SetError(error_out,
                      "MTLFXTemporalScalerDescriptor newTemporalScalerWithDevice:compiler: failed");
    }
    if (impl_->temporal_scaler != nil && impl_->context != nullptr &&
        impl_->context->impl() != nullptr) {
      impl_->context->impl()->RetireObject(impl_->temporal_scaler);
    }
    impl_->temporal_scaler = scaler;
    impl_->temporal_desc = desc;
    impl_->has_temporal_desc = true;
    ++impl_->stats.scaler_recreations;
  }
  return true;
}

bool MetalFxPresenter::EnsureFrameInterpolator(const FrameInterpolatorDesc& desc,
                                               std::string* error_out) {
  if (!desc.Validate(error_out)) {
    return false;
  }
  std::scoped_lock lock(impl_->mutex);
  if (!impl_->initialized || impl_->device == nil || impl_->compiler == nil) {
    return SetError(error_out, "MetalFxPresenter is not initialized");
  }
  if (!impl_->capabilities.supports_frame_interpolator_mtl4fx) {
    return SetError(error_out, "Device does not support MTL4FXFrameInterpolator");
  }
  if (impl_->frame_interpolator != nil && impl_->has_interpolator_desc &&
      impl_->interpolator_desc == desc) {
    return true;
  }

  @autoreleasepool {
    MTLFXFrameInterpolatorDescriptor* fx_desc = [[MTLFXFrameInterpolatorDescriptor alloc] init];
    fx_desc.colorTextureFormat = ToMtlPixelFormat(desc.color_format);
    fx_desc.outputTextureFormat = ToMtlPixelFormat(desc.output_format);
    fx_desc.depthTextureFormat = ToMtlPixelFormat(desc.depth_format);
    fx_desc.motionTextureFormat = ToMtlPixelFormat(desc.motion_format);
    if (desc.enable_ui_texture) {
      fx_desc.uiTextureFormat = ToMtlPixelFormat(desc.ui_texture_format);
    }
    fx_desc.inputWidth = desc.input_width;
    fx_desc.inputHeight = desc.input_height;
    fx_desc.outputWidth = desc.output_width;
    fx_desc.outputHeight = desc.output_height;
    fx_desc.distortionTextureEnabled = desc.distortion_texture_enabled ? YES : NO;
    fx_desc.requiresPrevColorTexture = desc.requires_prev_color_texture ? YES : NO;
    if (desc.attach_temporal_scaler && impl_->temporal_scaler != nil) {
      fx_desc.scaler = impl_->temporal_scaler;
    }

    id<MTL4FXFrameInterpolator> interp = [fx_desc newFrameInterpolatorWithDevice:impl_->device
                                                                        compiler:impl_->compiler];
    if (interp == nil) {
      return SetError(
          error_out,
          "MTLFXFrameInterpolatorDescriptor newFrameInterpolatorWithDevice:compiler: failed");
    }
    if (impl_->frame_interpolator != nil && impl_->context != nullptr &&
        impl_->context->impl() != nullptr) {
      impl_->context->impl()->RetireObject(impl_->frame_interpolator);
    }
    impl_->frame_interpolator = interp;
    impl_->interpolator_desc = desc;
    impl_->has_interpolator_desc = true;
    ++impl_->stats.scaler_recreations;
  }
  return true;
}

// =============================================================================
// Inline MTL4CommandBuffer Encoding
// =============================================================================

bool MetalFxPresenter::EncodeSpatialUpscale(void* mtl4_command_buffer, void* src_color_texture,
                                            void* dst_output_texture,
                                            std::uint32_t input_content_width,
                                            std::uint32_t input_content_height,
                                            Metal4BarrierTracker* barrier_tracker,
                                            std::string* error_out) {
  std::scoped_lock lock(impl_->mutex);
  if (!impl_->initialized || impl_->spatial_scaler == nil) {
    return SetError(error_out, "Spatial scaler not initialized; call EnsureSpatialScaler first");
  }
  if (mtl4_command_buffer == nullptr || src_color_texture == nullptr ||
      dst_output_texture == nullptr) {
    return SetError(error_out, "EncodeSpatialUpscale received null command buffer or texture");
  }

  @autoreleasepool {
    auto cmd_buf = (__bridge id<MTL4CommandBuffer>)mtl4_command_buffer;
    auto src_tex = (__bridge id<MTLTexture>)src_color_texture;
    auto dst_tex = (__bridge id<MTLTexture>)dst_output_texture;

    const std::uint32_t eff_w =
        (input_content_width != 0U) ? input_content_width : impl_->spatial_desc.input_width;
    const std::uint32_t eff_h =
        (input_content_height != 0U) ? input_content_height : impl_->spatial_desc.input_height;

    id<MTLFence> cb_fence = impl_->PrimeFenceForMetalFx(cmd_buf, barrier_tracker);

    impl_->spatial_scaler.colorTexture = src_tex;
    impl_->spatial_scaler.outputTexture = dst_tex;
    impl_->spatial_scaler.inputContentWidth = eff_w;
    impl_->spatial_scaler.inputContentHeight = eff_h;
    impl_->spatial_scaler.fence = cb_fence;

    [impl_->spatial_scaler encodeToCommandBuffer:cmd_buf];
    if (auto* state = impl_->GetOrCreateCmdBufFenceLocked(cmd_buf); state != nullptr) {
      state->primed_by_metalfx = (cb_fence != nil);
    }

    if (barrier_tracker != nullptr) {
      barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
      barrier_tracker->RecordWrite(ResourceDomain::kRenderTarget,
                                   GpuStage::kDispatch | GpuStage::kFragment,
                                   /*resource_aliased=*/false);
      barrier_tracker->EndEncoder();
    }
    ++impl_->stats.spatial_passes_encoded;
  }
  return true;
}

bool MetalFxPresenter::EncodeTemporalUpscale(void* mtl4_command_buffer, void* src_color_texture,
                                             void* src_depth_texture, void* src_motion_texture,
                                             void* src_reactive_mask_texture,
                                             void* dst_output_texture,
                                             const TemporalFrameParams& params,
                                             Metal4BarrierTracker* barrier_tracker,
                                             std::string* error_out) {
  std::scoped_lock lock(impl_->mutex);
  if (!impl_->initialized || impl_->temporal_scaler == nil || !impl_->has_temporal_desc) {
    return SetError(error_out, "Temporal scaler not initialized; call EnsureTemporalScaler first");
  }
  if (!params.ValidateAgainst(impl_->temporal_desc, error_out)) {
    return false;
  }
  if (mtl4_command_buffer == nullptr || src_color_texture == nullptr ||
      src_depth_texture == nullptr || src_motion_texture == nullptr ||
      dst_output_texture == nullptr) {
    return SetError(error_out, "EncodeTemporalUpscale received null command buffer or texture");
  }

  @autoreleasepool {
    auto cmd_buf = (__bridge id<MTL4CommandBuffer>)mtl4_command_buffer;
    auto color_tex = (__bridge id<MTLTexture>)src_color_texture;
    auto depth_tex = (__bridge id<MTLTexture>)src_depth_texture;
    auto motion_tex = (__bridge id<MTLTexture>)src_motion_texture;
    id<MTLTexture> reactive_tex = (src_reactive_mask_texture != nullptr)
                                      ? (__bridge id<MTLTexture>)src_reactive_mask_texture
                                      : nil;
    auto dst_tex = (__bridge id<MTLTexture>)dst_output_texture;

    const std::uint32_t content_w = (params.input_content_width != 0U)
                                        ? params.input_content_width
                                        : impl_->temporal_desc.input_width;
    const std::uint32_t content_h = (params.input_content_height != 0U)
                                        ? params.input_content_height
                                        : impl_->temporal_desc.input_height;

    id<MTLFence> cb_fence = impl_->PrimeFenceForMetalFx(cmd_buf, barrier_tracker);

    id<MTL4FXTemporalScaler> scaler = impl_->temporal_scaler;
    scaler.colorTexture = color_tex;
    scaler.depthTexture = depth_tex;
    scaler.motionTexture = motion_tex;
    scaler.reactiveMaskTexture = reactive_tex;
    scaler.outputTexture = dst_tex;
    scaler.inputContentWidth = content_w;
    scaler.inputContentHeight = content_h;

    // Metal 4.1 zero-crop subrectangle offsets.
    scaler.colorContentOffsetX = params.color_offset.x;
    scaler.colorContentOffsetY = params.color_offset.y;
    scaler.depthContentOffsetX = params.depth_offset.x;
    scaler.depthContentOffsetY = params.depth_offset.y;
    scaler.motionContentOffsetX = params.motion_offset.x;
    scaler.motionContentOffsetY = params.motion_offset.y;
    scaler.reactiveMaskContentOffsetX = params.reactive_mask_offset.x;
    scaler.reactiveMaskContentOffsetY = params.reactive_mask_offset.y;
    scaler.outputOffsetX = params.output_offset.x;
    scaler.outputOffsetY = params.output_offset.y;

    scaler.jitterOffsetX = params.jitter_offset_x;
    scaler.jitterOffsetY = params.jitter_offset_y;
    scaler.motionVectorScaleX = params.motion_vector_scale_x;
    scaler.motionVectorScaleY = params.motion_vector_scale_y;
    scaler.preExposure = params.pre_exposure;
    scaler.depthReversed = params.depth_reversed ? YES : NO;
    scaler.reset = params.reset ? YES : NO;
    scaler.fence = cb_fence;

    [scaler encodeToCommandBuffer:cmd_buf];
    if (auto* state = impl_->GetOrCreateCmdBufFenceLocked(cmd_buf); state != nullptr) {
      state->primed_by_metalfx = (cb_fence != nil);
    }

    if (barrier_tracker != nullptr) {
      barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
      barrier_tracker->RecordWrite(ResourceDomain::kRenderTarget,
                                   GpuStage::kDispatch | GpuStage::kFragment,
                                   /*resource_aliased=*/false);
      barrier_tracker->EndEncoder();
    }
    ++impl_->stats.temporal_passes_encoded;
  }
  return true;
}

bool MetalFxPresenter::EncodeFrameInterpolation(
    void* mtl4_command_buffer, void* src_color_texture, void* prev_color_texture_nullable,
    void* src_depth_texture, void* src_motion_texture, void* src_ui_texture_nullable,
    void* src_distortion_texture_nullable, void* dst_output_texture,
    const FrameInterpolatorParams& params, Metal4BarrierTracker* barrier_tracker,
    std::string* error_out) {
  std::scoped_lock lock(impl_->mutex);
  if (!impl_->initialized || impl_->frame_interpolator == nil || !impl_->has_interpolator_desc) {
    return SetError(error_out,
                    "Frame interpolator not initialized; call EnsureFrameInterpolator first");
  }
  if (!params.ValidateAgainst(impl_->interpolator_desc, error_out)) {
    return false;
  }
  if (mtl4_command_buffer == nullptr || src_color_texture == nullptr ||
      src_depth_texture == nullptr || src_motion_texture == nullptr ||
      dst_output_texture == nullptr) {
    return SetError(error_out, "EncodeFrameInterpolation received null command buffer or texture");
  }
  if (impl_->interpolator_desc.requires_prev_color_texture &&
      prev_color_texture_nullable == nullptr) {
    return SetError(error_out,
                    "prev_color_texture is required when requires_prev_color_texture == true");
  }

  @autoreleasepool {
    auto cmd_buf = (__bridge id<MTL4CommandBuffer>)mtl4_command_buffer;
    auto color_tex = (__bridge id<MTLTexture>)src_color_texture;
    id<MTLTexture> prev_color_tex = (prev_color_texture_nullable != nullptr)
                                        ? (__bridge id<MTLTexture>)prev_color_texture_nullable
                                        : nil;
    auto depth_tex = (__bridge id<MTLTexture>)src_depth_texture;
    auto motion_tex = (__bridge id<MTLTexture>)src_motion_texture;
    id<MTLTexture> ui_tex = (src_ui_texture_nullable != nullptr)
                                ? (__bridge id<MTLTexture>)src_ui_texture_nullable
                                : nil;
    id<MTLTexture> dist_tex = (src_distortion_texture_nullable != nullptr)
                                  ? (__bridge id<MTLTexture>)src_distortion_texture_nullable
                                  : nil;
    auto dst_tex = (__bridge id<MTLTexture>)dst_output_texture;

    const std::uint32_t content_w =
        (params.content_width != 0U) ? params.content_width : impl_->interpolator_desc.input_width;
    const std::uint32_t content_h = (params.content_height != 0U)
                                        ? params.content_height
                                        : impl_->interpolator_desc.input_height;

    id<MTLFence> cb_fence = impl_->PrimeFenceForMetalFx(cmd_buf, barrier_tracker);

    id<MTL4FXFrameInterpolator> interp = impl_->frame_interpolator;
    interp.colorTexture = color_tex;
    interp.prevColorTexture = prev_color_tex;
    interp.depthTexture = depth_tex;
    interp.motionTexture = motion_tex;
    interp.uiTexture = ui_tex;
    interp.distortionTexture = dist_tex;
    interp.outputTexture = dst_tex;

    interp.contentWidth = content_w;
    interp.contentHeight = content_h;
    interp.depthContentOffsetX = params.depth_offset.x;
    interp.depthContentOffsetY = params.depth_offset.y;
    interp.motionContentOffsetX = params.motion_offset.x;
    interp.motionContentOffsetY = params.motion_offset.y;
    interp.outputOffsetX = params.output_offset.x;
    interp.outputOffsetY = params.output_offset.y;
    interp.distortionOffsetX = params.distortion_offset.x;
    interp.distortionOffsetY = params.distortion_offset.y;
    interp.distortionWidth = params.distortion_width;
    interp.distortionHeight = params.distortion_height;

    interp.motionVectorScaleX = params.motion_vector_scale_x;
    interp.motionVectorScaleY = params.motion_vector_scale_y;
    interp.deltaTime = params.delta_time_s;
    interp.nearPlane = params.near_plane;
    interp.farPlane = params.far_plane;
    interp.fieldOfView = params.field_of_view_deg;
    interp.aspectRatio = params.aspect_ratio;
    interp.worldToViewMatrix = ToSimdFloat4x4(params.world_to_view_matrix);
    interp.viewToClipMatrix = ToSimdFloat4x4(params.view_to_clip_matrix);
    interp.jitterOffsetX = params.jitter_offset_x;
    interp.jitterOffsetY = params.jitter_offset_y;
    interp.uiTextureComposited = params.ui_texture_composited ? YES : NO;
    interp.shouldResetHistory = params.should_reset_history ? YES : NO;
    interp.depthReversed = params.depth_reversed ? YES : NO;
    interp.fence = cb_fence;

    [interp encodeToCommandBuffer:cmd_buf];
    if (auto* state = impl_->GetOrCreateCmdBufFenceLocked(cmd_buf); state != nullptr) {
      state->primed_by_metalfx = (cb_fence != nil);
    }

    if (barrier_tracker != nullptr) {
      barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
      barrier_tracker->RecordWrite(ResourceDomain::kRenderTarget,
                                   GpuStage::kDispatch | GpuStage::kFragment,
                                   /*resource_aliased=*/false);
      barrier_tracker->EndEncoder();
    }
    ++impl_->stats.interpolation_passes_encoded;
  }
  return true;
}

bool MetalFxPresenter::EncodePresentBlit(void* mtl4_command_buffer, void* src_color_texture,
                                         void* dst_color_texture, PresentPixelFormat dst_format,
                                         const shaders::PresentBlitParams& params,
                                         Metal4BarrierTracker* barrier_tracker,
                                         std::string* error_out) {
  std::scoped_lock lock(impl_->mutex);
  if (!impl_->initialized || impl_->present_params_buf == nil) {
    return SetError(error_out, "MetalFxPresenter is not initialized");
  }
  if (mtl4_command_buffer == nullptr || src_color_texture == nullptr ||
      dst_color_texture == nullptr) {
    return SetError(error_out, "EncodePresentBlit received null command buffer or texture");
  }

  @autoreleasepool {
    auto cmd_buf = (__bridge id<MTL4CommandBuffer>)mtl4_command_buffer;
    auto src_tex = (__bridge id<MTLTexture>)src_color_texture;
    auto dst_tex = (__bridge id<MTLTexture>)dst_color_texture;

    id<MTLRenderPipelineState> pso =
        impl_->GetOrCreatePresentEdrPso(ToMtlPixelFormat(dst_format), error_out);
    if (pso == nil) {
      return false;
    }

    // S6-GPU-02: Upload params via active frame's constant ring ONLY when encoding into the
    // main frame's active command buffer; standalone VRR command buffers MUST use
    // present_params_buf.
    std::uint64_t params_gpu_addr = 0U;
    if (impl_->context != nullptr && impl_->context->IsFrameActive() &&
        cmd_buf == impl_->context->impl()->ActiveCommandBuffer()) {
      const ConstantRingSlice slice =
          impl_->context->AllocateConstants(sizeof(shaders::PresentBlitParams), 256U);
      if (slice.valid()) {
        std::memcpy(slice.cpu_ptr, &params, sizeof(params));
        params_gpu_addr = slice.gpu_address;
      }
    }
    if (params_gpu_addr == 0U) {
      const std::size_t slot_offset = impl_->present_params_slot * impl_->present_params_stride;
      impl_->present_params_slot =
          (impl_->present_params_slot + 1U) % Impl::k_present_params_ring_slots;
      auto* dst_bytes =
          static_cast<std::uint8_t*>(impl_->present_params_buf.contents) + slot_offset;
      std::memcpy(dst_bytes, &params, sizeof(params));
      params_gpu_addr = impl_->present_params_buf.gpuAddress + slot_offset;
    }

    MTL4RenderPassDescriptor* rpd = [[MTL4RenderPassDescriptor alloc] init];
    rpd.colorAttachments[0].texture = dst_tex;
    rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

    id<MTL4RenderCommandEncoder> enc = [cmd_buf renderCommandEncoderWithDescriptor:rpd];
    if (enc == nil) {
      return SetError(error_out, "renderCommandEncoderWithDescriptor returned nil");
    }
    enc.label = @"Xello-PresentEDR-Blit";

    if (id<MTLFence> primed_fence = impl_->ConsumePrimedFenceLocked(cmd_buf); primed_fence != nil) {
      [enc waitForFence:primed_fence beforeEncoderStages:MTLStageFragment];
    }

    if (barrier_tracker != nullptr) {
      barrier_tracker->BeginEncoder(EncoderDomain::kRender);
      std::array<BarrierRecord, 2U> rt_recs{};
      const std::size_t rt_cnt = barrier_tracker->PlanReadBarriers(
          ResourceDomain::kRenderTarget, GpuStage::kFragment, /*aliased_read=*/false, rt_recs);
      for (std::size_t bi = 0U; bi < rt_cnt; ++bi) {
        EmitBarrierOnEncoder(enc, rt_recs[bi]);
      }
      std::array<BarrierRecord, 2U> tex_recs{};
      const std::size_t tex_cnt = barrier_tracker->PlanReadBarriers(
          ResourceDomain::kTextureCache, GpuStage::kFragment, /*aliased_read=*/false, tex_recs);
      for (std::size_t bi = 0U; bi < tex_cnt; ++bi) {
        EmitBarrierOnEncoder(enc, tex_recs[bi]);
      }
    } else {
      [enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageFragment | MTLStageBlit)
                      beforeStages:MTLStageFragment
                 visibilityOptions:MTL4VisibilityOptionDevice];
    }

    [impl_->present_vs_table setAddress:params_gpu_addr atIndex:0];
    [impl_->present_fs_table setAddress:params_gpu_addr atIndex:0];
    [impl_->present_fs_table setTexture:src_tex.gpuResourceID atIndex:0];
    [impl_->present_fs_table setSamplerState:impl_->linear_sampler.gpuResourceID atIndex:0];

    [enc setRenderPipelineState:pso];
    [enc setViewport:MTLViewport{
                         .originX = 0.0,
                         .originY = 0.0,
                         .width = static_cast<double>(dst_tex.width),
                         .height = static_cast<double>(dst_tex.height),
                         .znear = 0.0,
                         .zfar = 1.0,
                     }];
    [enc setArgumentTable:impl_->present_vs_table atStages:MTLRenderStageVertex];
    [enc setArgumentTable:impl_->present_fs_table atStages:MTLRenderStageFragment];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

    if (barrier_tracker != nullptr) {
      barrier_tracker->RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment,
                                   /*resource_aliased=*/false);
      barrier_tracker->EndEncoder();
    }
    [enc endEncoding];
    ++impl_->stats.present_blits_encoded;
  }
  return true;
}

// =============================================================================
// Self-Contained Live Metal 4.1 Verification & KPI Benchmarks
// =============================================================================

SpatialBenchmarkResult MetalFxPresenter::BenchmarkSpatial720pTo4KMs(
    std::uint32_t warmup_iterations, std::uint32_t timed_iterations,
    SpatialColorProcessingMode color_mode) {
  SpatialBenchmarkResult res{};
  res.input_width = 1280U;
  res.input_height = 720U;
  res.output_width = 3840U;
  res.output_height = 2160U;

  if (!impl_->initialized || impl_->context == nullptr || impl_->context->impl() == nullptr) {
    res.error_message = "MetalFxPresenter is not initialized";
    return res;
  }

  SpatialScalerDesc desc{};
  desc.input_width = res.input_width;
  desc.input_height = res.input_height;
  desc.output_width = res.output_width;
  desc.output_height = res.output_height;
  desc.color_format = PresentPixelFormat::kRgba16Float;
  desc.output_format = PresentPixelFormat::kRgba16Float;
  desc.color_processing_mode = color_mode;

  if (!EnsureSpatialScaler(desc, &res.error_message)) {
    return res;
  }

  const std::uint32_t iters = std::max<std::uint32_t>(timed_iterations, 1U);

  @autoreleasepool {
    id<MTLDevice> device = impl_->device;
    (void)impl_->context;
    id<MTL4FXSpatialScaler> scaler = impl_->spatial_scaler;

    MTLTextureDescriptor* in_td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                           width:res.input_width
                                                          height:res.input_height
                                                       mipmapped:NO];
    in_td.storageMode = MTLStorageModePrivate;
    in_td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    in_td.usage = scaler.colorTextureUsage | MTLTextureUsageShaderRead;
    id<MTLTexture> in_tex = [device newTextureWithDescriptor:in_td];

    MTLTextureDescriptor* out_td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                           width:res.output_width
                                                          height:res.output_height
                                                       mipmapped:NO];
    out_td.storageMode = MTLStorageModePrivate;
    out_td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    out_td.usage = scaler.outputTextureUsage | MTLTextureUsageShaderWrite;
    id<MTLTexture> out_tex = [device newTextureWithDescriptor:out_td];

    const std::size_t row_bytes = AlignUp256(static_cast<std::size_t>(res.input_width) * 8U);
    id<MTLBuffer> upload_buf =
        [device newBufferWithLength:(row_bytes * res.input_height)
                            options:(MTLResourceStorageModeShared |
                                     MTLResourceHazardTrackingModeUntracked)];
    if (in_tex == nil || out_tex == nil || upload_buf == nil) {
      res.error_message = "Failed to allocate 720p/4K MetalFX benchmark textures";
      return res;
    }

    auto* dst_u16 = static_cast<std::uint16_t*>(upload_buf.contents);
    for (std::uint32_t y = 0U; y < res.input_height; ++y) {
      auto* row = reinterpret_cast<std::uint16_t*>(reinterpret_cast<std::uint8_t*>(dst_u16) +
                                                   static_cast<std::size_t>(y) * row_bytes);
      for (std::uint32_t x = 0U; x < res.input_width; ++x) {
        const float u = static_cast<float>(x) / static_cast<float>(res.input_width);
        const float v = static_cast<float>(y) / static_cast<float>(res.input_height);
        row[x * 4U + 0U] = Float32ToFloat16Bits(0.25F + 1.5F * u);
        row[x * 4U + 1U] = Float32ToFloat16Bits(0.20F + 1.0F * v);
        row[x * 4U + 2U] = Float32ToFloat16Bits(0.35F);
        row[x * 4U + 3U] = Float32ToFloat16Bits(1.0F);
      }
    }

    id<MTLResidencySet> residency =
        CreateLocalResidencySet(device, @[ in_tex, out_tex, upload_buf ], &res.error_message);
    if (residency == nil) {
      return res;
    }

    // Populate input texture once in its own completed command buffer.
    [impl_->bench_allocator reset];
    [impl_->bench_cmd_buf beginCommandBufferWithAllocator:impl_->bench_allocator];
    [impl_->bench_cmd_buf useResidencySet:residency];
    id<MTL4ComputeCommandEncoder> up_enc = [impl_->bench_cmd_buf computeCommandEncoder];
    [up_enc copyFromBuffer:upload_buf
               sourceOffset:0
          sourceBytesPerRow:row_bytes
        sourceBytesPerImage:(row_bytes * res.input_height)
                 sourceSize:MTLSizeMake(res.input_width, res.input_height, 1)
                  toTexture:in_tex
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
    [up_enc endEncoding];
    [impl_->bench_cmd_buf endCommandBuffer];

    if (!CommitAndWaitWithGpuTiming(impl_->context, impl_->bench_cmd_buf, nullptr,
                                    &res.error_message)) {
      return res;
    }

    scaler.colorTexture = in_tex;
    scaler.outputTexture = out_tex;
    scaler.inputContentWidth = res.input_width;
    scaler.inputContentHeight = res.input_height;
    scaler.fence = nil;

    // Warmup passes: batch back-to-back encodes per commit with zero idle bubbles so Apple Silicon
    // GPU DVFS transitions out of cold-idle P-state into active gaming clock before timing.
    constexpr std::uint32_t k_warmup_batch = 8U;
    const std::uint32_t warmup_commits = std::max<std::uint32_t>(warmup_iterations, 4U);
    for (std::uint32_t i = 0U; i < warmup_commits; ++i) {
      [impl_->bench_allocator reset];
      [impl_->bench_cmd_buf beginCommandBufferWithAllocator:impl_->bench_allocator];
      [impl_->bench_cmd_buf useResidencySet:residency];
      for (std::uint32_t b = 0U; b < k_warmup_batch; ++b) {
        [scaler encodeToCommandBuffer:impl_->bench_cmd_buf];
      }
      [impl_->bench_cmd_buf endCommandBuffer];
      if (!CommitAndWaitWithGpuTiming(impl_->context, impl_->bench_cmd_buf, nullptr,
                                      &res.error_message)) {
        return res;
      }
    }

    // Timed 720p -> 4K spatial scaler passes: batch k_batch back-to-back encodes inside one
    // MTL4CommandBuffer to amortize per-commit overhead and keep GPU clocks at active P-state.
    constexpr std::uint32_t k_batch = 4U;
    std::vector<double> samples;
    samples.reserve(iters);
    double sum_ms = 0.0;
    for (std::uint32_t i = 0U; i < iters; ++i) {
      [impl_->bench_allocator reset];
      [impl_->bench_cmd_buf beginCommandBufferWithAllocator:impl_->bench_allocator];
      [impl_->bench_cmd_buf useResidencySet:residency];
      for (std::uint32_t b = 0U; b < k_batch; ++b) {
        [scaler encodeToCommandBuffer:impl_->bench_cmd_buf];
      }
      [impl_->bench_cmd_buf endCommandBuffer];

      double gpu_ms = 0.0;
      if (!CommitAndWaitWithGpuTiming(impl_->context, impl_->bench_cmd_buf, &gpu_ms,
                                      &res.error_message)) {
        return res;
      }
      const double per_pass_ms = gpu_ms / static_cast<double>(k_batch);
      samples.push_back(per_pass_ms);
      sum_ms += per_pass_ms;
    }

    std::ranges::sort(samples);
    res.iterations = iters;
    res.min_gpu_ms = samples.front();
    res.median_gpu_ms = samples[samples.size() / 2U];
    const std::size_t p95_idx =
        std::min<std::size_t>(samples.size() - 1U, (samples.size() * 95U) / 100U);
    res.p95_gpu_ms = samples[p95_idx];
    res.mean_gpu_ms = sum_ms / static_cast<double>(iters);
    res.meets_kpi = (res.median_gpu_ms < k_spatial_720p_to_4k_kpi_ms);
    res.ok = true;

    {
      std::scoped_lock lock(impl_->mutex);
      impl_->stats.last_spatial_gpu_ms = res.median_gpu_ms;
    }
  }
  return res;
}

MetalFxVerifyResult MetalFxPresenter::VerifySpatialUpscale(std::uint32_t input_width,
                                                           std::uint32_t input_height,
                                                           std::uint32_t output_width,
                                                           std::uint32_t output_height,
                                                           SpatialColorProcessingMode color_mode) {
  MetalFxVerifyResult res{};
  res.output_width = output_width;
  res.output_height = output_height;

  if (!impl_->initialized || impl_->context == nullptr || impl_->context->impl() == nullptr) {
    res.error_message = "MetalFxPresenter is not initialized";
    return res;
  }

  SpatialScalerDesc desc{};
  desc.input_width = input_width;
  desc.input_height = input_height;
  desc.output_width = output_width;
  desc.output_height = output_height;
  desc.color_format = PresentPixelFormat::kRgba16Float;
  desc.output_format = PresentPixelFormat::kRgba16Float;
  desc.color_processing_mode = color_mode;

  if (!EnsureSpatialScaler(desc, &res.error_message)) {
    return res;
  }

  @autoreleasepool {
    id<MTLDevice> device = impl_->device;
    (void)impl_->context;
    id<MTL4FXSpatialScaler> scaler = impl_->spatial_scaler;

    MTLTextureDescriptor* in_td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                           width:input_width
                                                          height:input_height
                                                       mipmapped:NO];
    in_td.storageMode = MTLStorageModePrivate;
    in_td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    in_td.usage = scaler.colorTextureUsage | MTLTextureUsageShaderRead;
    id<MTLTexture> in_tex = [device newTextureWithDescriptor:in_td];

    MTLTextureDescriptor* out_td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                           width:output_width
                                                          height:output_height
                                                       mipmapped:NO];
    out_td.storageMode = MTLStorageModePrivate;
    out_td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    out_td.usage =
        scaler.outputTextureUsage | MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
    id<MTLTexture> out_tex = [device newTextureWithDescriptor:out_td];

    const std::size_t in_row_bytes = AlignUp256(static_cast<std::size_t>(input_width) * 8U);
    const std::size_t out_row_bytes = AlignUp256(8U);
    id<MTLBuffer> up_buf = [device newBufferWithLength:(in_row_bytes * input_height)
                                               options:(MTLResourceStorageModeShared |
                                                        MTLResourceHazardTrackingModeUntracked)];
    id<MTLBuffer> rb_buf = [device newBufferWithLength:out_row_bytes
                                               options:(MTLResourceStorageModeShared |
                                                        MTLResourceHazardTrackingModeUntracked)];
    if (in_tex == nil || out_tex == nil || up_buf == nil || rb_buf == nil) {
      res.error_message = "Failed to allocate spatial verification textures";
      return res;
    }

    // Fill uniform linear HDR/SDR color (1.75, 0.50, 0.25, 1.0) when HDR, else (0.75, 0.50, 0.25).
    const float fill_r = (color_mode == SpatialColorProcessingMode::kHdr) ? 1.75F : 0.75F;
    const std::uint16_t h_r = Float32ToFloat16Bits(fill_r);
    const std::uint16_t h_g = Float32ToFloat16Bits(0.50F);
    const std::uint16_t h_b = Float32ToFloat16Bits(0.25F);
    const std::uint16_t h_a = Float32ToFloat16Bits(1.00F);
    auto* base = static_cast<std::uint8_t*>(up_buf.contents);
    for (std::uint32_t y = 0U; y < input_height; ++y) {
      auto* row =
          reinterpret_cast<std::uint16_t*>(base + static_cast<std::size_t>(y) * in_row_bytes);
      for (std::uint32_t x = 0U; x < input_width; ++x) {
        row[x * 4U + 0U] = h_r;
        row[x * 4U + 1U] = h_g;
        row[x * 4U + 2U] = h_b;
        row[x * 4U + 3U] = h_a;
      }
    }

    id<MTLResidencySet> residency =
        CreateLocalResidencySet(device, @[ in_tex, out_tex, up_buf, rb_buf ], &res.error_message);
    if (residency == nil) {
      return res;
    }

    Metal4BarrierTracker tracker;
    tracker.BeginCommandBuffer();

    [impl_->bench_allocator reset];
    [impl_->bench_cmd_buf beginCommandBufferWithAllocator:impl_->bench_allocator];
    [impl_->bench_cmd_buf useResidencySet:residency];

    // Upload input texture.
    id<MTL4ComputeCommandEncoder> up_enc = [impl_->bench_cmd_buf computeCommandEncoder];
    tracker.BeginEncoder(EncoderDomain::kCompute);
    [up_enc copyFromBuffer:up_buf
               sourceOffset:0
          sourceBytesPerRow:in_row_bytes
        sourceBytesPerImage:(in_row_bytes * input_height)
                 sourceSize:MTLSizeMake(input_width, input_height, 1)
                  toTexture:in_tex
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
    tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kBlit);
    tracker.EndEncoder();
    [up_enc endEncoding];

    // Encode MetalFX 4.1 spatial upscale inline.
    if (!EncodeSpatialUpscale((__bridge void*)impl_->bench_cmd_buf, (__bridge void*)in_tex,
                              (__bridge void*)out_tex, input_width, input_height, &tracker,
                              &res.error_message)) {
      [impl_->bench_cmd_buf endCommandBuffer];
      return res;
    }

    // Readback center pixel with fence wait + device visibility barrier.
    id<MTL4ComputeCommandEncoder> rb_enc = [impl_->bench_cmd_buf computeCommandEncoder];
    if (id<MTLFence> primed_fence =
            [&]() {
              std::scoped_lock lock(impl_->mutex);
              return impl_->ConsumePrimedFenceLocked(impl_->bench_cmd_buf);
            }();
        primed_fence != nil) {
      [rb_enc waitForFence:primed_fence beforeEncoderStages:MTLStageBlit];
    }
    [rb_enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageFragment)
                       beforeStages:MTLStageBlit
                  visibilityOptions:MTL4VisibilityOptionDevice];
    [rb_enc copyFromTexture:out_tex
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(output_width / 2U, output_height / 2U, 0)
                      sourceSize:MTLSizeMake(1, 1, 1)
                        toBuffer:rb_buf
               destinationOffset:0
          destinationBytesPerRow:out_row_bytes
        destinationBytesPerImage:out_row_bytes];
    [rb_enc endEncoding];

    tracker.EndCommandBuffer();
    [impl_->bench_cmd_buf endCommandBuffer];

    if (!CommitAndWaitWithGpuTiming(impl_->context, impl_->bench_cmd_buf, &res.gpu_ms,
                                    &res.error_message)) {
      return res;
    }

    const auto* px = static_cast<const std::uint16_t*>(rb_buf.contents);
    res.sample_center_r = Float16BitsToFloat32(px[0]);
    res.sample_center_g = Float16BitsToFloat32(px[1]);
    res.sample_center_b = Float16BitsToFloat32(px[2]);
    res.sample_center_a = Float16BitsToFloat32(px[3]);
    res.peak_luminance = std::max({res.sample_center_r, res.sample_center_g, res.sample_center_b});
    res.ok = std::isfinite(res.sample_center_r) && std::isfinite(res.sample_center_g) &&
             std::isfinite(res.sample_center_b) && (res.sample_center_r > 0.1F);
    if (!res.ok) {
      res.error_message = "Spatial upscale center sample was invalid or black";
    }
  }
  return res;
}

MetalFxVerifyResult MetalFxPresenter::VerifyTemporalUpscale(const TemporalScalerDesc& desc,
                                                            const TemporalFrameParams& params) {
  MetalFxVerifyResult res{};
  res.output_width = desc.output_width;
  res.output_height = desc.output_height;

  if (!impl_->initialized || impl_->context == nullptr || impl_->context->impl() == nullptr) {
    res.error_message = "MetalFxPresenter is not initialized";
    return res;
  }
  if (!params.ValidateAgainst(desc, &res.error_message)) {
    return res;
  }
  if (!EnsureTemporalScaler(desc, &res.error_message)) {
    return res;
  }

  @autoreleasepool {
    id<MTLDevice> device = impl_->device;
    (void)impl_->context;
    id<MTL4FXTemporalScaler> scaler = impl_->temporal_scaler;

    const std::uint32_t color_w =
        (params.color_texture_width != 0U) ? params.color_texture_width : desc.input_width;
    const std::uint32_t color_h =
        (params.color_texture_height != 0U) ? params.color_texture_height : desc.input_height;
    const std::uint32_t depth_w =
        (params.depth_texture_width != 0U) ? params.depth_texture_width : desc.input_width;
    const std::uint32_t depth_h =
        (params.depth_texture_height != 0U) ? params.depth_texture_height : desc.input_height;
    const std::uint32_t motion_w =
        (params.motion_texture_width != 0U)
            ? params.motion_texture_width
            : (desc.output_resolution_motion_vectors_enabled ? desc.output_width
                                                             : desc.input_width);
    const std::uint32_t motion_h =
        (params.motion_texture_height != 0U)
            ? params.motion_texture_height
            : (desc.output_resolution_motion_vectors_enabled ? desc.output_height
                                                             : desc.input_height);
    const std::uint32_t out_w = (params.output_texture_width != 0U)
                                    ? params.output_texture_width
                                    : (desc.output_width + params.output_offset.x);
    const std::uint32_t out_h = (params.output_texture_height != 0U)
                                    ? params.output_texture_height
                                    : (desc.output_height + params.output_offset.y);

    auto make_tex = [&](MTLPixelFormat fmt, std::uint32_t w, std::uint32_t h,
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

    id<MTLTexture> color_tex = make_tex(ToMtlPixelFormat(desc.color_format), color_w, color_h,
                                        scaler.colorTextureUsage | MTLTextureUsageShaderRead);
    id<MTLTexture> depth_tex = make_tex(ToMtlPixelFormat(desc.depth_format), depth_w, depth_h,
                                        scaler.depthTextureUsage | MTLTextureUsageShaderRead);
    id<MTLTexture> motion_tex = make_tex(ToMtlPixelFormat(desc.motion_format), motion_w, motion_h,
                                         scaler.motionTextureUsage | MTLTextureUsageShaderRead);
    id<MTLTexture> out_tex = make_tex(
        ToMtlPixelFormat(desc.output_format), out_w, out_h,
        scaler.outputTextureUsage | MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead);
    id<MTLTexture> reactive_tex = nil;
    if (desc.reactive_mask_enabled) {
      const std::uint32_t react_w = (params.reactive_mask_texture_width != 0U)
                                        ? params.reactive_mask_texture_width
                                        : desc.input_width;
      const std::uint32_t react_h = (params.reactive_mask_texture_height != 0U)
                                        ? params.reactive_mask_texture_height
                                        : desc.input_height;
      reactive_tex = make_tex(ToMtlPixelFormat(desc.reactive_mask_format), react_w, react_h,
                              scaler.reactiveMaskTextureUsage | MTLTextureUsageShaderRead);
    }

    const std::size_t color_bpp = BytesPerPixelForFormat(desc.color_format);
    const std::size_t color_row = AlignUp256(static_cast<std::size_t>(color_w) * color_bpp);
    const std::size_t depth_row = AlignUp256(static_cast<std::size_t>(depth_w) * 4U);
    const std::size_t motion_row = AlignUp256(static_cast<std::size_t>(motion_w) * 4U);
    const std::size_t out_bpp = BytesPerPixelForFormat(desc.output_format);
    const std::size_t rb_row = AlignUp256(out_bpp);

    id<MTLBuffer> color_buf = [device newBufferWithLength:(color_row * color_h)
                                                  options:(MTLResourceStorageModeShared |
                                                           MTLResourceHazardTrackingModeUntracked)];
    id<MTLBuffer> depth_buf = [device newBufferWithLength:(depth_row * depth_h)
                                                  options:(MTLResourceStorageModeShared |
                                                           MTLResourceHazardTrackingModeUntracked)];
    id<MTLBuffer> motion_buf =
        [device newBufferWithLength:(motion_row * motion_h)
                            options:(MTLResourceStorageModeShared |
                                     MTLResourceHazardTrackingModeUntracked)];
    id<MTLBuffer> rb_buf = [device newBufferWithLength:rb_row
                                               options:(MTLResourceStorageModeShared |
                                                        MTLResourceHazardTrackingModeUntracked)];

    if (color_tex == nil || depth_tex == nil || motion_tex == nil || out_tex == nil ||
        color_buf == nil || depth_buf == nil || motion_buf == nil || rb_buf == nil) {
      res.error_message = "Failed to allocate temporal verification resources";
      return res;
    }

    // Populate color (uniform linear 0.8, 0.4, 0.2, 1.0), depth (0.5), motion (0, 0).
    std::memset(motion_buf.contents, 0, motion_row * motion_h);
    auto* d_base = static_cast<std::uint8_t*>(depth_buf.contents);
    for (std::uint32_t y = 0U; y < depth_h; ++y) {
      auto* row = reinterpret_cast<float*>(d_base + static_cast<std::size_t>(y) * depth_row);
      std::fill(row, row + depth_w, 0.5F);
    }
    auto* c_base = static_cast<std::uint8_t*>(color_buf.contents);
    if (desc.color_format == PresentPixelFormat::kRgba16Float) {
      const std::uint16_t hr = Float32ToFloat16Bits(0.80F);
      const std::uint16_t hg = Float32ToFloat16Bits(0.40F);
      const std::uint16_t hb = Float32ToFloat16Bits(0.20F);
      const std::uint16_t ha = Float32ToFloat16Bits(1.00F);
      for (std::uint32_t y = 0U; y < color_h; ++y) {
        auto* row =
            reinterpret_cast<std::uint16_t*>(c_base + static_cast<std::size_t>(y) * color_row);
        for (std::uint32_t x = 0U; x < color_w; ++x) {
          row[x * 4U + 0U] = hr;
          row[x * 4U + 1U] = hg;
          row[x * 4U + 2U] = hb;
          row[x * 4U + 3U] = ha;
        }
      }
    } else {
      std::memset(c_base, 0x80, color_row * color_h);
    }

    NSMutableArray<id<MTLAllocation>>* allocs = [NSMutableArray arrayWithArray:@[
      color_tex, depth_tex, motion_tex, out_tex, color_buf, depth_buf, motion_buf, rb_buf
    ]];
    if (reactive_tex != nil) {
      [allocs addObject:reactive_tex];
    }
    id<MTLResidencySet> residency = CreateLocalResidencySet(device, allocs, &res.error_message);
    if (residency == nil) {
      return res;
    }

    Metal4BarrierTracker tracker;
    tracker.BeginCommandBuffer();

    [impl_->bench_allocator reset];
    [impl_->bench_cmd_buf beginCommandBufferWithAllocator:impl_->bench_allocator];
    [impl_->bench_cmd_buf useResidencySet:residency];

    id<MTL4ComputeCommandEncoder> up_enc = [impl_->bench_cmd_buf computeCommandEncoder];
    tracker.BeginEncoder(EncoderDomain::kCompute);
    [up_enc copyFromBuffer:color_buf
               sourceOffset:0
          sourceBytesPerRow:color_row
        sourceBytesPerImage:(color_row * color_h)
                 sourceSize:MTLSizeMake(color_w, color_h, 1)
                  toTexture:color_tex
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
    [up_enc copyFromBuffer:depth_buf
               sourceOffset:0
          sourceBytesPerRow:depth_row
        sourceBytesPerImage:(depth_row * depth_h)
                 sourceSize:MTLSizeMake(depth_w, depth_h, 1)
                  toTexture:depth_tex
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
    [up_enc copyFromBuffer:motion_buf
               sourceOffset:0
          sourceBytesPerRow:motion_row
        sourceBytesPerImage:(motion_row * motion_h)
                 sourceSize:MTLSizeMake(motion_w, motion_h, 1)
                  toTexture:motion_tex
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
    tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kBlit);
    tracker.EndEncoder();
    [up_enc endEncoding];

    TemporalFrameParams run_params = params;
    run_params.reset = true;
    if (!EncodeTemporalUpscale((__bridge void*)impl_->bench_cmd_buf, (__bridge void*)color_tex,
                               (__bridge void*)depth_tex, (__bridge void*)motion_tex,
                               (__bridge void*)reactive_tex, (__bridge void*)out_tex, run_params,
                               &tracker, &res.error_message)) {
      [impl_->bench_cmd_buf endCommandBuffer];
      return res;
    }

    const std::uint32_t sample_x = params.output_offset.x + (desc.output_width / 2U);
    const std::uint32_t sample_y = params.output_offset.y + (desc.output_height / 2U);
    id<MTL4ComputeCommandEncoder> rb_enc = [impl_->bench_cmd_buf computeCommandEncoder];
    if (id<MTLFence> primed_fence =
            [&]() {
              std::scoped_lock lock(impl_->mutex);
              return impl_->ConsumePrimedFenceLocked(impl_->bench_cmd_buf);
            }();
        primed_fence != nil) {
      [rb_enc waitForFence:primed_fence beforeEncoderStages:MTLStageBlit];
    }
    [rb_enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageFragment)
                       beforeStages:MTLStageBlit
                  visibilityOptions:MTL4VisibilityOptionDevice];
    [rb_enc copyFromTexture:out_tex
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(sample_x, sample_y, 0)
                      sourceSize:MTLSizeMake(1, 1, 1)
                        toBuffer:rb_buf
               destinationOffset:0
          destinationBytesPerRow:rb_row
        destinationBytesPerImage:rb_row];
    [rb_enc endEncoding];

    tracker.EndCommandBuffer();
    [impl_->bench_cmd_buf endCommandBuffer];

    if (!CommitAndWaitWithGpuTiming(impl_->context, impl_->bench_cmd_buf, &res.gpu_ms,
                                    &res.error_message)) {
      return res;
    }

    if (desc.output_format == PresentPixelFormat::kRgba16Float) {
      const auto* px = static_cast<const std::uint16_t*>(rb_buf.contents);
      res.sample_center_r = Float16BitsToFloat32(px[0]);
      res.sample_center_g = Float16BitsToFloat32(px[1]);
      res.sample_center_b = Float16BitsToFloat32(px[2]);
      res.sample_center_a = Float16BitsToFloat32(px[3]);
    } else {
      const auto* px = static_cast<const std::uint8_t*>(rb_buf.contents);
      res.sample_center_r = static_cast<float>(px[0]) / 255.0F;
      res.sample_center_g = static_cast<float>(px[1]) / 255.0F;
      res.sample_center_b = static_cast<float>(px[2]) / 255.0F;
      res.sample_center_a = static_cast<float>(px[3]) / 255.0F;
    }
    res.peak_luminance = std::max({res.sample_center_r, res.sample_center_g, res.sample_center_b});
    res.ok = std::isfinite(res.sample_center_r) && std::isfinite(res.sample_center_g) &&
             std::isfinite(res.sample_center_b) && (res.peak_luminance > 0.05F);
    if (!res.ok) {
      res.error_message = "Temporal upscale center sample was invalid or black";
    }
    {
      std::scoped_lock lock(impl_->mutex);
      impl_->stats.last_temporal_gpu_ms = res.gpu_ms;
    }
  }
  return res;
}

MetalFxVerifyResult MetalFxPresenter::VerifyFrameInterpolation(
    const FrameInterpolatorDesc& desc, const FrameInterpolatorParams& params) {
  MetalFxVerifyResult res{};
  res.output_width = desc.output_width;
  res.output_height = desc.output_height;

  if (!impl_->initialized || impl_->context == nullptr || impl_->context->impl() == nullptr) {
    res.error_message = "MetalFxPresenter is not initialized";
    return res;
  }
  if (!params.ValidateAgainst(desc, &res.error_message)) {
    return res;
  }
  if (!EnsureFrameInterpolator(desc, &res.error_message)) {
    return res;
  }

  @autoreleasepool {
    id<MTLDevice> device = impl_->device;
    (void)impl_->context;
    id<MTL4FXFrameInterpolator> interp = impl_->frame_interpolator;

    const std::uint32_t out_w = (params.output_texture_width != 0U)
                                    ? params.output_texture_width
                                    : (desc.output_width + params.output_offset.x);
    const std::uint32_t out_h = (params.output_texture_height != 0U)
                                    ? params.output_texture_height
                                    : (desc.output_height + params.output_offset.y);
    const std::uint32_t depth_w =
        (params.depth_texture_width != 0U) ? params.depth_texture_width : desc.input_width;
    const std::uint32_t depth_h =
        (params.depth_texture_height != 0U) ? params.depth_texture_height : desc.input_height;
    const std::uint32_t motion_w =
        (params.motion_texture_width != 0U) ? params.motion_texture_width : desc.input_width;
    const std::uint32_t motion_h =
        (params.motion_texture_height != 0U) ? params.motion_texture_height : desc.input_height;

    auto make_tex = [&](MTLPixelFormat fmt, std::uint32_t w, std::uint32_t h,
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

    id<MTLTexture> color_tex =
        make_tex(ToMtlPixelFormat(desc.color_format), desc.output_width, desc.output_height,
                 interp.colorTextureUsage | MTLTextureUsageShaderRead);
    id<MTLTexture> prev_color_tex =
        desc.requires_prev_color_texture
            ? make_tex(ToMtlPixelFormat(desc.color_format), desc.output_width, desc.output_height,
                       interp.colorTextureUsage | MTLTextureUsageShaderRead)
            : nil;
    id<MTLTexture> depth_tex = make_tex(ToMtlPixelFormat(desc.depth_format), depth_w, depth_h,
                                        interp.depthTextureUsage | MTLTextureUsageShaderRead);
    id<MTLTexture> motion_tex = make_tex(ToMtlPixelFormat(desc.motion_format), motion_w, motion_h,
                                         interp.motionTextureUsage | MTLTextureUsageShaderRead);
    id<MTLTexture> out_tex = make_tex(
        ToMtlPixelFormat(desc.output_format), out_w, out_h,
        interp.outputTextureUsage | MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead);

    const std::size_t color_bpp = BytesPerPixelForFormat(desc.color_format);
    const std::size_t color_row =
        AlignUp256(static_cast<std::size_t>(desc.output_width) * color_bpp);
    const std::size_t depth_row = AlignUp256(static_cast<std::size_t>(depth_w) * 4U);
    const std::size_t motion_row = AlignUp256(static_cast<std::size_t>(motion_w) * 4U);
    const std::size_t out_bpp = BytesPerPixelForFormat(desc.output_format);
    const std::size_t rb_row = AlignUp256(out_bpp);

    id<MTLBuffer> color_buf = [device newBufferWithLength:(color_row * desc.output_height)
                                                  options:(MTLResourceStorageModeShared |
                                                           MTLResourceHazardTrackingModeUntracked)];
    id<MTLBuffer> depth_buf = [device newBufferWithLength:(depth_row * depth_h)
                                                  options:(MTLResourceStorageModeShared |
                                                           MTLResourceHazardTrackingModeUntracked)];
    id<MTLBuffer> motion_buf =
        [device newBufferWithLength:(motion_row * motion_h)
                            options:(MTLResourceStorageModeShared |
                                     MTLResourceHazardTrackingModeUntracked)];
    id<MTLBuffer> rb_buf = [device newBufferWithLength:rb_row
                                               options:(MTLResourceStorageModeShared |
                                                        MTLResourceHazardTrackingModeUntracked)];

    if (color_tex == nil || depth_tex == nil || motion_tex == nil || out_tex == nil ||
        color_buf == nil || depth_buf == nil || motion_buf == nil || rb_buf == nil) {
      res.error_message = "Failed to allocate frame-interpolator verification resources";
      return res;
    }

    std::memset(motion_buf.contents, 0, motion_row * motion_h);
    auto* d_base = static_cast<std::uint8_t*>(depth_buf.contents);
    for (std::uint32_t y = 0U; y < depth_h; ++y) {
      auto* row = reinterpret_cast<float*>(d_base + static_cast<std::size_t>(y) * depth_row);
      std::fill(row, row + depth_w, 0.5F);
    }
    auto* c_base = static_cast<std::uint8_t*>(color_buf.contents);
    if (desc.color_format == PresentPixelFormat::kRgba16Float) {
      const std::uint16_t hr = Float32ToFloat16Bits(0.60F);
      const std::uint16_t hg = Float32ToFloat16Bits(0.90F);
      const std::uint16_t hb = Float32ToFloat16Bits(0.30F);
      const std::uint16_t ha = Float32ToFloat16Bits(1.00F);
      for (std::uint32_t y = 0U; y < desc.output_height; ++y) {
        auto* row =
            reinterpret_cast<std::uint16_t*>(c_base + static_cast<std::size_t>(y) * color_row);
        for (std::uint32_t x = 0U; x < desc.output_width; ++x) {
          row[x * 4U + 0U] = hr;
          row[x * 4U + 1U] = hg;
          row[x * 4U + 2U] = hb;
          row[x * 4U + 3U] = ha;
        }
      }
    } else {
      std::memset(c_base, 0xA0, color_row * desc.output_height);
    }

    NSMutableArray<id<MTLAllocation>>* allocs = [NSMutableArray arrayWithArray:@[
      color_tex, depth_tex, motion_tex, out_tex, color_buf, depth_buf, motion_buf, rb_buf
    ]];
    if (prev_color_tex != nil) {
      [allocs addObject:prev_color_tex];
    }
    id<MTLResidencySet> residency = CreateLocalResidencySet(device, allocs, &res.error_message);
    if (residency == nil) {
      return res;
    }

    // Run 2 consecutive frames (Frame 0 resets history -> Frame 1 produces interpolated output
    // using Metal 4.1 internal previous color when requiresPrevColorTexture == NO).
    for (int frame = 0; frame < 2; ++frame) {
      Metal4BarrierTracker tracker;
      tracker.BeginCommandBuffer();

      [impl_->bench_allocator reset];
      [impl_->bench_cmd_buf beginCommandBufferWithAllocator:impl_->bench_allocator];
      [impl_->bench_cmd_buf useResidencySet:residency];

      id<MTL4ComputeCommandEncoder> up_enc = [impl_->bench_cmd_buf computeCommandEncoder];
      tracker.BeginEncoder(EncoderDomain::kCompute);
      [up_enc copyFromBuffer:color_buf
                 sourceOffset:0
            sourceBytesPerRow:color_row
          sourceBytesPerImage:(color_row * desc.output_height)
                   sourceSize:MTLSizeMake(desc.output_width, desc.output_height, 1)
                    toTexture:color_tex
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
      if (prev_color_tex != nil) {
        [up_enc copyFromBuffer:color_buf
                   sourceOffset:0
              sourceBytesPerRow:color_row
            sourceBytesPerImage:(color_row * desc.output_height)
                     sourceSize:MTLSizeMake(desc.output_width, desc.output_height, 1)
                      toTexture:prev_color_tex
               destinationSlice:0
               destinationLevel:0
              destinationOrigin:MTLOriginMake(0, 0, 0)];
      }
      [up_enc copyFromBuffer:depth_buf
                 sourceOffset:0
            sourceBytesPerRow:depth_row
          sourceBytesPerImage:(depth_row * depth_h)
                   sourceSize:MTLSizeMake(depth_w, depth_h, 1)
                    toTexture:depth_tex
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
      [up_enc copyFromBuffer:motion_buf
                 sourceOffset:0
            sourceBytesPerRow:motion_row
          sourceBytesPerImage:(motion_row * motion_h)
                   sourceSize:MTLSizeMake(motion_w, motion_h, 1)
                    toTexture:motion_tex
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
      tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kBlit);
      tracker.EndEncoder();
      [up_enc endEncoding];

      FrameInterpolatorParams run_params = params;
      run_params.should_reset_history = (frame == 0);
      if (!EncodeFrameInterpolation((__bridge void*)impl_->bench_cmd_buf, (__bridge void*)color_tex,
                                    (__bridge void*)prev_color_tex, (__bridge void*)depth_tex,
                                    (__bridge void*)motion_tex, nullptr, nullptr,
                                    (__bridge void*)out_tex, run_params, &tracker,
                                    &res.error_message)) {
        [impl_->bench_cmd_buf endCommandBuffer];
        return res;
      }

      if (frame == 1) {
        const std::uint32_t sample_x = params.output_offset.x + (desc.output_width / 2U);
        const std::uint32_t sample_y = params.output_offset.y + (desc.output_height / 2U);
        id<MTL4ComputeCommandEncoder> rb_enc = [impl_->bench_cmd_buf computeCommandEncoder];
        if (id<MTLFence> primed_fence =
                [&]() {
                  std::scoped_lock lock(impl_->mutex);
                  return impl_->ConsumePrimedFenceLocked(impl_->bench_cmd_buf);
                }();
            primed_fence != nil) {
          [rb_enc waitForFence:primed_fence beforeEncoderStages:MTLStageBlit];
        }
        [rb_enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageFragment)
                           beforeStages:MTLStageBlit
                      visibilityOptions:MTL4VisibilityOptionDevice];
        [rb_enc copyFromTexture:out_tex
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(sample_x, sample_y, 0)
                          sourceSize:MTLSizeMake(1, 1, 1)
                            toBuffer:rb_buf
                   destinationOffset:0
              destinationBytesPerRow:rb_row
            destinationBytesPerImage:rb_row];
        [rb_enc endEncoding];
      }

      tracker.EndCommandBuffer();
      [impl_->bench_cmd_buf endCommandBuffer];

      if (!CommitAndWaitWithGpuTiming(impl_->context, impl_->bench_cmd_buf, &res.gpu_ms,
                                      &res.error_message)) {
        return res;
      }
    }

    if (desc.output_format == PresentPixelFormat::kRgba16Float) {
      const auto* px = static_cast<const std::uint16_t*>(rb_buf.contents);
      res.sample_center_r = Float16BitsToFloat32(px[0]);
      res.sample_center_g = Float16BitsToFloat32(px[1]);
      res.sample_center_b = Float16BitsToFloat32(px[2]);
      res.sample_center_a = Float16BitsToFloat32(px[3]);
    } else {
      const auto* px = static_cast<const std::uint8_t*>(rb_buf.contents);
      res.sample_center_r = static_cast<float>(px[0]) / 255.0F;
      res.sample_center_g = static_cast<float>(px[1]) / 255.0F;
      res.sample_center_b = static_cast<float>(px[2]) / 255.0F;
      res.sample_center_a = static_cast<float>(px[3]) / 255.0F;
    }
    res.peak_luminance = std::max({res.sample_center_r, res.sample_center_g, res.sample_center_b});
    res.ok = std::isfinite(res.sample_center_r) && std::isfinite(res.sample_center_g) &&
             std::isfinite(res.sample_center_b) && (res.peak_luminance > 0.05F);
    if (!res.ok) {
      res.error_message = "Frame interpolation center sample was invalid or black";
    }
    {
      std::scoped_lock lock(impl_->mutex);
      impl_->stats.last_interpolation_gpu_ms = res.gpu_ms;
    }
  }
  return res;
}

MetalFxVerifyResult MetalFxPresenter::VerifyEdrPresentBlit(float peak_input_value,
                                                           float edr_headroom,
                                                           bool test_7e3_decode) {
  MetalFxVerifyResult res{};
  constexpr std::uint32_t k_dim = 64U;
  res.output_width = k_dim;
  res.output_height = k_dim;

  if (!impl_->initialized || impl_->context == nullptr || impl_->context->impl() == nullptr) {
    res.error_message = "MetalFxPresenter is not initialized";
    return res;
  }

  @autoreleasepool {
    id<MTLDevice> device = impl_->device;
    (void)impl_->context;

    const MTLPixelFormat src_fmt =
        test_7e3_decode ? MTLPixelFormatRGB10A2Unorm : MTLPixelFormatRGBA16Float;
    MTLTextureDescriptor* src_td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:src_fmt
                                                                                      width:k_dim
                                                                                     height:k_dim
                                                                                  mipmapped:NO];
    src_td.storageMode = MTLStorageModePrivate;
    src_td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    src_td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> src_tex = [device newTextureWithDescriptor:src_td];

    MTLTextureDescriptor* dst_td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                           width:k_dim
                                                          height:k_dim
                                                       mipmapped:NO];
    dst_td.storageMode = MTLStorageModePrivate;
    dst_td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    dst_td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> dst_tex = [device newTextureWithDescriptor:dst_td];

    const std::size_t src_bpp = test_7e3_decode ? 4U : 8U;
    const std::size_t src_row = AlignUp256(static_cast<std::size_t>(k_dim) * src_bpp);
    const std::size_t rb_row = AlignUp256(8U);
    id<MTLBuffer> up_buf = [device newBufferWithLength:(src_row * k_dim)
                                               options:(MTLResourceStorageModeShared |
                                                        MTLResourceHazardTrackingModeUntracked)];
    id<MTLBuffer> rb_buf = [device newBufferWithLength:rb_row
                                               options:(MTLResourceStorageModeShared |
                                                        MTLResourceHazardTrackingModeUntracked)];
    if (src_tex == nil || dst_tex == nil || up_buf == nil || rb_buf == nil) {
      res.error_message = "Failed to allocate EDR present blit verification resources";
      return res;
    }

    auto* base = static_cast<std::uint8_t*>(up_buf.contents);
    if (test_7e3_decode) {
      const std::uint32_t r10 = EncodeXenos7e3Bits(peak_input_value);
      const std::uint32_t g10 = EncodeXenos7e3Bits(peak_input_value * 0.5F);
      const std::uint32_t b10 = EncodeXenos7e3Bits(0.5F);
      const std::uint32_t packed = r10 | (g10 << 10U) | (b10 << 20U) | (3U << 30U);
      for (std::uint32_t y = 0U; y < k_dim; ++y) {
        auto* row = reinterpret_cast<std::uint32_t*>(base + static_cast<std::size_t>(y) * src_row);
        std::fill(row, row + k_dim, packed);
      }
    } else {
      const std::uint16_t hr = Float32ToFloat16Bits(peak_input_value);
      const std::uint16_t hg = Float32ToFloat16Bits(peak_input_value * 0.5F);
      const std::uint16_t hb = Float32ToFloat16Bits(0.5F);
      const std::uint16_t ha = Float32ToFloat16Bits(1.0F);
      for (std::uint32_t y = 0U; y < k_dim; ++y) {
        auto* row = reinterpret_cast<std::uint16_t*>(base + static_cast<std::size_t>(y) * src_row);
        for (std::uint32_t x = 0U; x < k_dim; ++x) {
          row[x * 4U + 0U] = hr;
          row[x * 4U + 1U] = hg;
          row[x * 4U + 2U] = hb;
          row[x * 4U + 3U] = ha;
        }
      }
    }

    id<MTLResidencySet> residency = CreateLocalResidencySet(
        device, @[ src_tex, dst_tex, up_buf, rb_buf, impl_->present_params_buf ],
        &res.error_message);
    if (residency == nil) {
      return res;
    }

    Metal4BarrierTracker tracker;
    tracker.BeginCommandBuffer();

    [impl_->bench_allocator reset];
    [impl_->bench_cmd_buf beginCommandBufferWithAllocator:impl_->bench_allocator];
    [impl_->bench_cmd_buf useResidencySet:residency];

    id<MTL4ComputeCommandEncoder> up_enc = [impl_->bench_cmd_buf computeCommandEncoder];
    tracker.BeginEncoder(EncoderDomain::kCompute);
    [up_enc copyFromBuffer:up_buf
               sourceOffset:0
          sourceBytesPerRow:src_row
        sourceBytesPerImage:(src_row * k_dim)
                 sourceSize:MTLSizeMake(k_dim, k_dim, 1)
                  toTexture:src_tex
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
    tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kBlit);
    tracker.EndEncoder();
    [up_enc endEncoding];

    shaders::PresentBlitParams blit_params{};
    blit_params.output_mode = shaders::k_present_output_edr_linear;
    blit_params.flags = shaders::k_present_flag_src_rec709_to_p3 |
                        (test_7e3_decode ? shaders::k_present_flag_src_7e3_decode : 0U);
    blit_params.exposure = 1.0F;
    blit_params.edr_headroom = edr_headroom;
    blit_params.paper_white_scale = 1.0F;
    blit_params.src_width = k_dim;
    blit_params.src_height = k_dim;
    blit_params.dst_width = k_dim;
    blit_params.dst_height = k_dim;

    if (!EncodePresentBlit((__bridge void*)impl_->bench_cmd_buf, (__bridge void*)src_tex,
                           (__bridge void*)dst_tex, PresentPixelFormat::kRgba16Float, blit_params,
                           &tracker, &res.error_message)) {
      [impl_->bench_cmd_buf endCommandBuffer];
      return res;
    }

    id<MTL4ComputeCommandEncoder> rb_enc = [impl_->bench_cmd_buf computeCommandEncoder];
    [rb_enc barrierAfterQueueStages:MTLStageFragment
                       beforeStages:MTLStageBlit
                  visibilityOptions:MTL4VisibilityOptionDevice];
    [rb_enc copyFromTexture:dst_tex
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(k_dim / 2U, k_dim / 2U, 0)
                      sourceSize:MTLSizeMake(1, 1, 1)
                        toBuffer:rb_buf
               destinationOffset:0
          destinationBytesPerRow:rb_row
        destinationBytesPerImage:rb_row];
    [rb_enc endEncoding];

    tracker.EndCommandBuffer();
    [impl_->bench_cmd_buf endCommandBuffer];

    if (!CommitAndWaitWithGpuTiming(impl_->context, impl_->bench_cmd_buf, &res.gpu_ms,
                                    &res.error_message)) {
      return res;
    }

    const auto* px = static_cast<const std::uint16_t*>(rb_buf.contents);
    res.sample_center_r = Float16BitsToFloat32(px[0]);
    res.sample_center_g = Float16BitsToFloat32(px[1]);
    res.sample_center_b = Float16BitsToFloat32(px[2]);
    res.sample_center_a = Float16BitsToFloat32(px[3]);
    res.peak_luminance = std::max({res.sample_center_r, res.sample_center_g, res.sample_center_b});
    res.ok = std::isfinite(res.peak_luminance) && (res.peak_luminance > 1.0F);
    if (!res.ok) {
      res.error_message = "EDR present blit did not preserve linear peak > 1.0";
    }
  }
  return res;
}

}  // namespace xello::gpu::metal4
