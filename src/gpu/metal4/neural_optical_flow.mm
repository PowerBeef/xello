// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/metal4/neural_optical_flow.h"

#include "metal4_internal.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/gpu/metal4/metal4_barrier_tracker.h"
#include "xello/gpu/metal4/metal4_context.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <numbers>
#include <string>
#include <string_view>
#include <vector>

namespace xello::gpu::metal4 {

namespace {

constexpr std::uint32_t k_min_flow_dim = 16U;
constexpr std::uint32_t k_max_flow_dim = 8192U;
constexpr std::size_t k_params_ring_slots = 16U;
constexpr std::size_t k_scene_cut_ring_slots = 16U;
constexpr std::size_t k_hist_bins = 64U;
constexpr std::size_t k_hist_bytes = k_hist_bins * sizeof(std::uint32_t);
constexpr std::uint32_t k_feature_dim = 32U;
constexpr std::uint32_t k_row_tile_m = 64U;

struct alignas(16) NeuralFlowParamsPod {
  std::uint32_t l0_width = 0U;
  std::uint32_t l0_height = 0U;
  std::uint32_t l1_width = 0U;
  std::uint32_t l1_height = 0U;

  std::uint32_t l2_width = 0U;
  std::uint32_t l2_height = 0U;
  std::uint32_t l2_rows_padded = 0U;
  std::uint32_t force_reset = 0U;

  float motion_scale_x = 1.0F;
  float motion_scale_y = 1.0F;
  float max_motion_pixels = 32.0F;
  float scene_cut_threshold = 0.42F;

  float hud_grad_low = 0.05F;
  float hud_grad_high = 0.16F;
  float hud_static_low = 0.006F;
  float hud_static_high = 0.028F;
};
static_assert(sizeof(NeuralFlowParamsPod) == 64U);

struct alignas(16) NeuralFlowSceneCutPod {
  float l1_delta = 0.0F;
  std::uint32_t should_reset_history = 1U;
  std::uint32_t total_pixels = 0U;
  std::uint32_t pad0 = 0U;
};
static_assert(sizeof(NeuralFlowSceneCutPod) == 16U);

[[nodiscard]] constexpr std::size_t AlignUp256(std::size_t v) noexcept {
  return (v + 255U) & ~std::size_t{255U};
}

[[nodiscard]] constexpr std::uint32_t AlignUp64(std::uint32_t v) noexcept {
  return (v + 63U) & ~std::uint32_t{63U};
}

bool SetError(std::string* out, std::string_view msg) {
  if (out != nullptr) {
    *out = std::string(msg);
  }
  return false;
}

// Constructs the clean-room 32x32 unit-L2-normalized orthogonal steerable 2D DCT-II +
// multi-scale gradient feature projection matrix used by Apple M5/M6 Neural Accelerators.
// Input vector layout (32 elements):
//   [0..24] : 5x5 zero-mean local luma patch (dy in -2..2, dx in -2..2)
//   [25..31]: Ix, Iy, Ixx, Iyy, Ixy, |grad|, signed DC anchor
void BuildCleanRoomBasisWeights(std::array<float, 32U * 32U>& out_weights) noexcept {
  out_weights.fill(0.0F);
  constexpr float k_pi = std::numbers::pi_v<float>;

  auto fill_dct_row = [&](std::size_t row, int u, int v) {
    float norm_sq = 0.0F;
    for (int py = 0; py < 5; ++py) {
      const float cy =
          std::cos(k_pi * (static_cast<float>(py) + 0.5F) * static_cast<float>(v) / 5.0F);
      for (int px = 0; px < 5; ++px) {
        const float cx =
            std::cos(k_pi * (static_cast<float>(px) + 0.5F) * static_cast<float>(u) / 5.0F);
        const float val = cx * cy;
        out_weights[(row * 32U) + static_cast<std::size_t>((py * 5) + px)] = val;
        norm_sq += val * val;
      }
    }
    const float inv_norm = (norm_sq > 1.0e-8F) ? (1.0F / std::sqrt(norm_sq)) : 1.0F;
    for (std::size_t k = 0U; k < 25U; ++k) {
      out_weights[(row * 32U) + k] *= inv_norm;
    }
  };

  // Channels 0..7 (Stage-A coarse matching core): signed DC anchor, Sobel gradients,
  // and 5 lowest-frequency 2D DCT-II modes for unambiguous coarse-level discrimination.
  out_weights[(0U * 32U) + 31U] = 1.0F;
  out_weights[(1U * 32U) + 25U] = 1.0F;
  out_weights[(2U * 32U) + 26U] = 1.0F;
  constexpr std::array<std::pair<int, int>, 5U> k_core_dct = {{
      {1, 0},
      {0, 1},
      {1, 1},
      {2, 0},
      {0, 2},
  }};
  for (std::size_t i = 0U; i < k_core_dct.size(); ++i) {
    fill_dct_row(3U + i, k_core_dct[i].first, k_core_dct[i].second);
  }

  // Channels 8..15 (Stage-B fine matching): mid-frequency DCT-II + curvature/contrast.
  constexpr std::array<std::pair<int, int>, 7U> k_mid_dct = {{
      {2, 1},
      {1, 2},
      {2, 2},
      {3, 0},
      {0, 3},
      {3, 1},
      {1, 3},
  }};
  for (std::size_t i = 0U; i < k_mid_dct.size(); ++i) {
    fill_dct_row(8U + i, k_mid_dct[i].first, k_mid_dct[i].second);
  }
  out_weights[(15U * 32U) + 27U] = 0.5F;
  out_weights[(15U * 32U) + 28U] = 0.5F;
  out_weights[(15U * 32U) + 30U] = std::sqrt(0.5F);

  // Channels 16..27: remaining 12 2D DCT-II high-frequency modes.
  constexpr std::array<std::pair<int, int>, 12U> k_secondary_modes = {{
      {3, 2},
      {2, 3},
      {4, 0},
      {0, 4},
      {4, 1},
      {1, 4},
      {3, 3},
      {4, 2},
      {2, 4},
      {4, 3},
      {3, 4},
      {4, 4},
  }};
  for (std::size_t i = 0U; i < k_secondary_modes.size(); ++i) {
    fill_dct_row(16U + i, k_secondary_modes[i].first, k_secondary_modes[i].second);
  }

  // Channels 28..31: orthogonal structure tensor / diagonal edge descriptors.
  constexpr float k_inv_sqrt2 = std::numbers::sqrt2_v<float> * 0.5F;
  out_weights[(28U * 32U) + 25U] = k_inv_sqrt2;
  out_weights[(28U * 32U) + 26U] = k_inv_sqrt2;
  out_weights[(29U * 32U) + 25U] = k_inv_sqrt2;
  out_weights[(29U * 32U) + 26U] = -k_inv_sqrt2;
  out_weights[(30U * 32U) + 27U] = k_inv_sqrt2;
  out_weights[(30U * 32U) + 28U] = -k_inv_sqrt2;
  out_weights[(31U * 32U) + 29U] = 1.0F;
}

[[nodiscard]] id<MTLTexture> CreatePrivate2DTexture(id<MTLDevice> device, MTLPixelFormat fmt,
                                                    std::uint32_t w, std::uint32_t h,
                                                    MTLTextureUsage usage, NSString* label) {
  MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                width:w
                                                                               height:h
                                                                            mipmapped:NO];
  td.storageMode = MTLStorageModePrivate;
  td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
  td.usage = usage;
  id<MTLTexture> tex = [device newTextureWithDescriptor:td];
  if (tex != nil && label != nil) {
    tex.label = label;
  }
  return tex;
}

// Creates a multi-plane block-scaled FP8 (E4M3) or FP4 (E2M1) MTLTensor with UE8M0 scales
// (blockFactors = {32, 1}) strictly with MTLTensorUsageCompute (per MacOSX27.2.sdk MTLTensor.h:280,
// multi-plane block-scaled tensors do NOT support MTLTensorUsageMachineLearning).
[[nodiscard]] id<MTLTensor> CreateMultiPlaneMxTensor(id<MTLDevice> device,
                                                     MTLTensorDataType data_type,
                                                     std::uint32_t dim0_k, std::uint32_t dim1_rows,
                                                     NSString* label, std::string* error_out) {
  const NSInteger dims_arr[2] = {static_cast<NSInteger>(dim0_k), static_cast<NSInteger>(dim1_rows)};
  MTLTensorExtents* dims = [[MTLTensorExtents alloc] initWithRank:2 values:dims_arr];
  const NSInteger block_arr[2] = {32, 1};
  MTLTensorExtents* block_factors = [[MTLTensorExtents alloc] initWithRank:2 values:block_arr];
  if (dims == nil || block_factors == nil) {
    SetError(error_out, "Failed to construct MTLTensorExtents for multi-plane MXFP tensor");
    return nil;
  }

  MTLTensorAuxiliaryPlaneDescriptor* scales_desc = [[MTLTensorAuxiliaryPlaneDescriptor alloc] init];
  scales_desc.dataType = MTLTensorDataTypeMetalFloat8UE8M0;
  scales_desc.blockFactors = block_factors;

  MTLTensorAuxiliaryPlaneDescriptorMap* aux_map =
      [[MTLTensorAuxiliaryPlaneDescriptorMap alloc] init];
  [aux_map setDescriptor:scales_desc forPlane:MTLTensorPlaneTypeScales];

  MTLTensorDescriptor* desc = [[MTLTensorDescriptor alloc] init];
  desc.dimensions = dims;
  desc.dataType = data_type;
  desc.usage = MTLTensorUsageCompute;
  desc.storageMode = MTLStorageModePrivate;
  desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;
  desc.auxiliaryPlanes = aux_map;

  NSError* err = nil;
  id<MTLTensor> tensor = [device newTensorWithDescriptor:desc error:&err];
  if (tensor == nil) {
    SetError(error_out, err != nil ? err.localizedDescription.UTF8String
                                   : "newTensorWithDescriptor failed for multi-plane MXFP tensor");
    return nil;
  }
  if (label != nil) {
    tensor.label = label;
  }
  return tensor;
}

// Creates a single-plane Private Float16 MTLBuffer + buffer-backed MTLTensor so mpp::matmul2d can
// write projected descriptors into the MTLTensor and the cost-volume matcher can read vectorized
// `device const half4*` directly from the backing MTLBuffer with zero copies.
[[nodiscard]] bool CreateBackedHalfTensor(id<MTLDevice> device, std::uint32_t cols,
                                          std::uint32_t rows, NSString* label,
                                          __strong id<MTLBuffer>& out_buf,
                                          __strong id<MTLTensor>& out_tensor,
                                          std::string* error_out) {
  const NSInteger dims_arr[2] = {static_cast<NSInteger>(cols), static_cast<NSInteger>(rows)};
  const NSInteger strides_arr[2] = {1, static_cast<NSInteger>(cols)};
  MTLTensorExtents* dims = [[MTLTensorExtents alloc] initWithRank:2 values:dims_arr];
  MTLTensorExtents* strides = [[MTLTensorExtents alloc] initWithRank:2 values:strides_arr];
  if (dims == nil || strides == nil) {
    return SetError(error_out, "Failed to allocate MTLTensorExtents for Float16 descriptor tensor");
  }

  MTLTensorDescriptor* desc = [[MTLTensorDescriptor alloc] init];
  desc.dimensions = dims;
  desc.strides = strides;
  desc.dataType = MTLTensorDataTypeFloat16;
  desc.usage = MTLTensorUsageCompute;
  desc.storageMode = MTLStorageModePrivate;
  desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;

  const MTLSizeAndAlign sa = [device tensorSizeAndAlignWithDescriptor:desc];
  const std::size_t min_bytes =
      static_cast<std::size_t>(cols) * static_cast<std::size_t>(rows) * sizeof(std::uint16_t);
  const std::size_t alloc_bytes = std::max<std::size_t>(sa.size, min_bytes);
  id<MTLBuffer> buf = [device
      newBufferWithLength:alloc_bytes
                  options:(MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked)];
  if (buf == nil) {
    return SetError(error_out, "Failed to allocate backing MTLBuffer for Float16 descriptor");
  }
  if (label != nil) {
    buf.label = label;
  }

  NSError* err = nil;
  id<MTLTensor> tensor = [buf newTensorWithDescriptor:desc offset:0 error:&err];
  if (tensor == nil) {
    return SetError(error_out, err != nil ? err.localizedDescription.UTF8String
                                          : "MTLBuffer newTensorWithDescriptor failed");
  }
  if (label != nil) {
    tensor.label = label;
  }
  out_buf = buf;
  out_tensor = tensor;
  return true;
}

[[nodiscard]] id<MTLComputePipelineState> CompileComputePso(id<MTL4Compiler> compiler,
                                                            id<MTLLibrary> library,
                                                            NSString* fn_name,
                                                            std::string* error_out) {
  MTL4LibraryFunctionDescriptor* fn_desc = [[MTL4LibraryFunctionDescriptor alloc] init];
  fn_desc.library = library;
  fn_desc.name = fn_name;

  MTL4ComputePipelineDescriptor* pso_desc = [[MTL4ComputePipelineDescriptor alloc] init];
  pso_desc.label = fn_name;
  pso_desc.computeFunctionDescriptor = fn_desc;

  NSError* err = nil;
  id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:pso_desc
                                                                compilerTaskOptions:nil
                                                                              error:&err];
  if (pso == nil) {
    SetError(error_out, err != nil ? err.localizedDescription.UTF8String
                                   : "MTL4Compiler failed to build neural optical flow PSO");
  }
  return pso;
}

}  // namespace

// =============================================================================
// NeuralOpticalFlowEstimator::Impl
// =============================================================================

struct NeuralOpticalFlowEstimator::Impl {
  mutable std::mutex mutex;
  bool initialized = false;
  bool raw_device_apple10 = false;
  bool hardware_supported = false;
  NeuralOpticalFlowConfig config{};
  NeuralOpticalFlowStats stats{};

  Metal4Context* context = nullptr;
  id<MTLDevice> device = nil;
  id<MTL4Compiler> compiler = nil;
  id<MTLLibrary> shader_library = nil;

  // Compiled compute pipelines (pre-built once in Initialize).
  id<MTLComputePipelineState> pso_quantize_weights_fp8 = nil;
  id<MTLComputePipelineState> pso_quantize_weights_fp4 = nil;
  id<MTLComputePipelineState> pso_build_pyramid_hist = nil;
  id<MTLComputePipelineState> pso_detect_scene_cut = nil;
  id<MTLComputePipelineState> pso_pack_mxfp8 = nil;
  id<MTLComputePipelineState> pso_pack_mxfp4 = nil;
  id<MTLComputePipelineState> pso_project_mxfp8 = nil;
  id<MTLComputePipelineState> pso_project_mxfp4 = nil;
  id<MTLComputePipelineState> pso_match_l2 = nil;
  id<MTLComputePipelineState> pso_median_l2 = nil;
  id<MTLComputePipelineState> pso_refine_l1 = nil;
  id<MTLComputePipelineState> pso_refine_l0_reactive = nil;

  // Persistent zero-allocation state created once in Initialize.
  id<MTL4ArgumentTable> arg_table = nil;
  id<MTLSamplerState> linear_sampler = nil;
  id<MTLBuffer> params_buf = nil;
  std::size_t params_stride = 0U;
  std::size_t params_slot = 0U;
  id<MTLBuffer> scene_cut_buf = nil;
  std::size_t scene_cut_stride = 0U;
  std::size_t scene_cut_slot = 0U;
  std::size_t last_written_scene_cut_slot = 0U;
  bool has_written_scene_cut = false;
  std::array<id<MTLBuffer>, 2U> hist_buf{};
  id<MTLBuffer> weights_fp32_buf = nil;
  id<MTLTensor> weight_tensor_fp8 = nil;
  id<MTLTensor> weight_tensor_fp4 = nil;
  bool weights_quantized = false;

  // Resolution-dependent resources (reallocated only when dimensions change; retired via
  // Metal4Context DeferredRetirementQueue).
  std::uint32_t l0_width = 0U;
  std::uint32_t l0_height = 0U;
  std::uint32_t l1_width = 0U;
  std::uint32_t l1_height = 0U;
  std::uint32_t l2_width = 0U;
  std::uint32_t l2_height = 0U;
  std::uint32_t l2_rows_padded = 0U;

  std::array<id<MTLTexture>, 2U> luma_l0{};
  std::array<id<MTLTexture>, 2U> luma_l1{};
  std::array<id<MTLTexture>, 2U> luma_l2{};
  id<MTLTexture> flow_l2_raw = nil;
  id<MTLTexture> flow_l2 = nil;
  id<MTLTexture> flow_l1 = nil;
  id<MTLTexture> motion_texture = nil;
  id<MTLTexture> reactive_mask_texture = nil;
  id<MTLTensor> raw_tensor_fp8 = nil;
  id<MTLTensor> raw_tensor_fp4 = nil;
  std::array<id<MTLBuffer>, 2U> desc_buf{};
  std::array<id<MTLTensor>, 2U> desc_tensor{};
  id<MTLResidencySet> flow_residency_set = nil;

  std::uint32_t curr_idx = 0U;
  bool history_valid = false;

  // Optional .mtlpackage MTL4MachineLearningCommandEncoder state.
  id<MTLLibrary> ml_package_library = nil;
  id<MTL4MachineLearningPipelineState> ml_pipeline_state = nil;
  id<MTLHeap> ml_intermediates_heap = nil;
  std::size_t ml_intermediates_heap_size = 0U;
  id<MTL4ArgumentTable> ml_arg_table = nil;
  id<MTLBuffer> ml_input_buf = nil;
  id<MTLTensor> ml_input_tensor = nil;
  id<MTLBuffer> ml_output_buf = nil;
  id<MTLTensor> ml_output_tensor = nil;

  void RetireResolutionResourcesLocked() {
    auto* ctx_impl = (context != nullptr) ? context->impl() : nullptr;
    auto retire_alloc = [ctx_impl](__strong id<MTLAllocation>& alloc) {
      if (alloc != nil) {
        if (ctx_impl != nullptr) {
          ctx_impl->RetireAllocation(alloc);
        }
        alloc = nil;
      }
    };
    auto retire_tex = [ctx_impl](__strong id<MTLTexture>& tex) {
      if (tex != nil) {
        if (ctx_impl != nullptr) {
          ctx_impl->RetireAllocation(tex);
        }
        tex = nil;
      }
    };
    auto retire_buf = [ctx_impl](__strong id<MTLBuffer>& buf) {
      if (buf != nil) {
        if (ctx_impl != nullptr) {
          ctx_impl->RetireAllocation(buf);
        }
        buf = nil;
      }
    };
    auto retire_tensor = [ctx_impl](__strong id<MTLTensor>& tensor) {
      if (tensor != nil) {
        if (ctx_impl != nullptr) {
          ctx_impl->RetireAllocation(tensor);
        }
        tensor = nil;
      }
    };

    for (std::size_t i = 0U; i < 2U; ++i) {
      retire_tex(luma_l0[i]);
      retire_tex(luma_l1[i]);
      retire_tex(luma_l2[i]);
      retire_tensor(desc_tensor[i]);
      retire_buf(desc_buf[i]);
    }
    retire_tex(flow_l2_raw);
    retire_tex(flow_l2);
    retire_tex(flow_l1);
    retire_tex(motion_texture);
    retire_tex(reactive_mask_texture);
    retire_tensor(raw_tensor_fp8);
    retire_tensor(raw_tensor_fp4);

    if (flow_residency_set != nil) {
      if (ctx_impl != nullptr) {
        ctx_impl->RetireObject(flow_residency_set);
      }
      flow_residency_set = nil;
    }
    (void)retire_alloc;

    l0_width = 0U;
    l0_height = 0U;
    l1_width = 0U;
    l1_height = 0U;
    l2_width = 0U;
    l2_height = 0U;
    l2_rows_padded = 0U;
    stats.allocated_width = 0U;
    stats.allocated_height = 0U;
    history_valid = false;
  }

  void RetireOptionalMlResourcesLocked() {
    auto* ctx_impl = (context != nullptr) ? context->impl() : nullptr;
    if (ml_input_tensor != nil) {
      if (ctx_impl != nullptr) {
        ctx_impl->RetireAllocation(ml_input_tensor);
      }
      ml_input_tensor = nil;
    }
    if (ml_input_buf != nil) {
      if (ctx_impl != nullptr) {
        ctx_impl->RetireAllocation(ml_input_buf);
      }
      ml_input_buf = nil;
    }
    if (ml_output_tensor != nil) {
      if (ctx_impl != nullptr) {
        ctx_impl->RetireAllocation(ml_output_tensor);
      }
      ml_output_tensor = nil;
    }
    if (ml_output_buf != nil) {
      if (ctx_impl != nullptr) {
        ctx_impl->RetireAllocation(ml_output_buf);
      }
      ml_output_buf = nil;
    }
    if (ml_intermediates_heap != nil) {
      if (ctx_impl != nullptr) {
        ctx_impl->RetireAllocation(ml_intermediates_heap);
      }
      ml_intermediates_heap = nil;
    }
    if (ml_pipeline_state != nil) {
      if (ctx_impl != nullptr) {
        ctx_impl->RetireObject(ml_pipeline_state);
      }
      ml_pipeline_state = nil;
    }
    ml_arg_table = nil;
    ml_package_library = nil;
    ml_intermediates_heap_size = 0U;
  }

  [[nodiscard]] bool RebuildResidencySetLocked(std::string* error_out) {
    if (device == nil) {
      return SetError(error_out, "MTLDevice is nil");
    }
    NSMutableArray<id<MTLAllocation>>* allocs = [NSMutableArray arrayWithCapacity:32U];
    auto push = [&](id<MTLAllocation> a) {
      if (a != nil) {
        [allocs addObject:a];
      }
    };
    push(params_buf);
    push(scene_cut_buf);
    push(hist_buf[0]);
    push(hist_buf[1]);
    push(weights_fp32_buf);
    push(weight_tensor_fp8);
    push(weight_tensor_fp4);
    for (std::size_t i = 0U; i < 2U; ++i) {
      push(luma_l0[i]);
      push(luma_l1[i]);
      push(luma_l2[i]);
      push(desc_buf[i]);
      push(desc_tensor[i]);
    }
    push(flow_l2_raw);
    push(flow_l2);
    push(flow_l1);
    push(motion_texture);
    push(reactive_mask_texture);
    push(raw_tensor_fp8);
    push(raw_tensor_fp4);
    push(ml_intermediates_heap);
    push(ml_input_buf);
    push(ml_input_tensor);
    push(ml_output_buf);
    push(ml_output_tensor);

    MTLResidencySetDescriptor* rs_desc = [[MTLResidencySetDescriptor alloc] init];
    rs_desc.label = @"Xello-NeuralOpticalFlow-Residency";
    rs_desc.initialCapacity = std::max<NSUInteger>(allocs.count, 8U);
    NSError* err = nil;
    id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:rs_desc error:&err];
    if (rs == nil) {
      return SetError(error_out, err != nil ? err.localizedDescription.UTF8String
                                            : "newResidencySetWithDescriptor failed");
    }
    for (id<MTLAllocation> a in allocs) {
      [rs addAllocation:a];
    }
    [rs commit];

    if (flow_residency_set != nil && context != nullptr && context->impl() != nullptr) {
      context->impl()->RetireObject(flow_residency_set);
    }
    flow_residency_set = rs;
    return true;
  }

  [[nodiscard]] bool EnsureResourcesLocked(std::uint32_t width, std::uint32_t height,
                                           std::string* error_out) {
    if (!initialized) {
      return SetError(error_out, "NeuralOpticalFlowEstimator is not initialized");
    }
    if (!hardware_supported || config.force_disable_neural_accelerators) {
      return true;
    }
    if (width < k_min_flow_dim || height < k_min_flow_dim || width > k_max_flow_dim ||
        height > k_max_flow_dim) {
      return SetError(error_out, "NeuralOpticalFlowEstimator dimensions out of supported range");
    }
    if (l0_width == width && l0_height == height && motion_texture != nil &&
        reactive_mask_texture != nil && flow_residency_set != nil) {
      return true;
    }

    @autoreleasepool {
      RetireResolutionResourcesLocked();

      const std::uint32_t w0 = width;
      const std::uint32_t h0 = height;
      const std::uint32_t w1 = std::max<std::uint32_t>(1U, (w0 + 1U) / 2U);
      const std::uint32_t h1 = std::max<std::uint32_t>(1U, (h0 + 1U) / 2U);
      const std::uint32_t w2 = std::max<std::uint32_t>(1U, (w1 + 1U) / 2U);
      const std::uint32_t h2 = std::max<std::uint32_t>(1U, (h1 + 1U) / 2U);
      const std::uint32_t rows_padded = AlignUp64(w2 * h2);

      constexpr MTLTextureUsage k_rw_usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;

      for (std::size_t i = 0U; i < 2U; ++i) {
        luma_l0[i] =
            CreatePrivate2DTexture(device, MTLPixelFormatR16Float, w0, h0, k_rw_usage,
                                   (i == 0U) ? @"Xello-Flow-LumaL0-0" : @"Xello-Flow-LumaL0-1");
        luma_l1[i] =
            CreatePrivate2DTexture(device, MTLPixelFormatR16Float, w1, h1, k_rw_usage,
                                   (i == 0U) ? @"Xello-Flow-LumaL1-0" : @"Xello-Flow-LumaL1-1");
        luma_l2[i] =
            CreatePrivate2DTexture(device, MTLPixelFormatR16Float, w2, h2, k_rw_usage,
                                   (i == 0U) ? @"Xello-Flow-LumaL2-0" : @"Xello-Flow-LumaL2-1");
        if (luma_l0[i] == nil || luma_l1[i] == nil || luma_l2[i] == nil) {
          RetireResolutionResourcesLocked();
          return SetError(error_out, "Failed to allocate neural optical flow luma pyramid");
        }
        if (!CreateBackedHalfTensor(device, k_feature_dim, rows_padded,
                                    (i == 0U) ? @"Xello-Flow-Desc-0" : @"Xello-Flow-Desc-1",
                                    desc_buf[i], desc_tensor[i], error_out)) {
          RetireResolutionResourcesLocked();
          return false;
        }
      }

      flow_l2_raw = CreatePrivate2DTexture(device, MTLPixelFormatRG16Float, w2, h2, k_rw_usage,
                                           @"Xello-Flow-L2Raw");
      flow_l2 = CreatePrivate2DTexture(device, MTLPixelFormatRG16Float, w2, h2, k_rw_usage,
                                       @"Xello-Flow-L2");
      flow_l1 = CreatePrivate2DTexture(device, MTLPixelFormatRG16Float, w1, h1, k_rw_usage,
                                       @"Xello-Flow-L1");
      motion_texture = CreatePrivate2DTexture(device, MTLPixelFormatRG16Float, w0, h0, k_rw_usage,
                                              @"Xello-Flow-MotionRG16F");
      reactive_mask_texture = CreatePrivate2DTexture(device, MTLPixelFormatR8Unorm, w0, h0,
                                                     k_rw_usage, @"Xello-Flow-ReactiveMaskR8");
      if (flow_l2_raw == nil || flow_l2 == nil || flow_l1 == nil || motion_texture == nil ||
          reactive_mask_texture == nil) {
        RetireResolutionResourcesLocked();
        return SetError(error_out, "Failed to allocate neural optical flow output textures");
      }

      raw_tensor_fp8 =
          CreateMultiPlaneMxTensor(device, MTLTensorDataTypeMetalFloat8E4M3, k_feature_dim,
                                   rows_padded, @"Xello-Flow-RawMXFP8", error_out);
      raw_tensor_fp4 =
          CreateMultiPlaneMxTensor(device, MTLTensorDataTypeMetalFloat4E2M1, k_feature_dim,
                                   rows_padded, @"Xello-Flow-RawMXFP4", error_out);
      if (raw_tensor_fp8 == nil || raw_tensor_fp4 == nil) {
        RetireResolutionResourcesLocked();
        return false;
      }

      // Register output textures in the global Metal4Context residency set so MetalFX / Present
      // command buffers that sample motion_texture / reactive_mask_texture always see them
      // resident.
      if (context != nullptr && context->impl() != nullptr) {
        auto* ctx_impl = context->impl();
        (void)ctx_impl->AddResidentAllocation(motion_texture);
        (void)ctx_impl->AddResidentAllocation(reactive_mask_texture);
        for (std::size_t i = 0U; i < 2U; ++i) {
          (void)ctx_impl->AddResidentAllocation(luma_l0[i]);
          (void)ctx_impl->AddResidentAllocation(luma_l1[i]);
          (void)ctx_impl->AddResidentAllocation(luma_l2[i]);
          (void)ctx_impl->AddResidentAllocation(desc_buf[i]);
          (void)ctx_impl->AddResidentAllocation(desc_tensor[i]);
        }
        (void)ctx_impl->AddResidentAllocation(flow_l2_raw);
        (void)ctx_impl->AddResidentAllocation(flow_l2);
        (void)ctx_impl->AddResidentAllocation(flow_l1);
        (void)ctx_impl->AddResidentAllocation(raw_tensor_fp8);
        (void)ctx_impl->AddResidentAllocation(raw_tensor_fp4);
      }

      if (!RebuildResidencySetLocked(error_out)) {
        RetireResolutionResourcesLocked();
        return false;
      }

      // Zero ping-pong histograms cleanly for the first frame at this resolution.
      for (std::size_t i = 0U; i < 2U; ++i) {
        if (hist_buf[i] != nil) {
          std::memset(hist_buf[i].contents, 0, k_hist_bytes);
        }
      }
      if (scene_cut_buf != nil) {
        for (std::size_t s = 0U; s < k_scene_cut_ring_slots; ++s) {
          auto* pod = reinterpret_cast<NeuralFlowSceneCutPod*>(
              static_cast<std::uint8_t*>(scene_cut_buf.contents) + (s * scene_cut_stride));
          pod->l1_delta = 0.0F;
          pod->should_reset_history = 1U;
          pod->total_pixels = w0 * h0;
          pod->pad0 = 0U;
        }
      }

      l0_width = w0;
      l0_height = h0;
      l1_width = w1;
      l1_height = h1;
      l2_width = w2;
      l2_height = h2;
      l2_rows_padded = rows_padded;
      curr_idx = 0U;
      history_valid = false;
      has_written_scene_cut = false;
      stats.allocated_width = w0;
      stats.allocated_height = h0;
      ++stats.resolution_reallocations;
    }
    return true;
  }

  [[nodiscard]] bool EnsureStaticPipelinesAndWeightsLocked(std::string* error_out) {
    if (shader_library != nil && pso_project_mxfp8 != nil && pso_project_mxfp4 != nil &&
        weight_tensor_fp8 != nil && weight_tensor_fp4 != nil && arg_table != nil) {
      return true;
    }
    if (device == nil || compiler == nil) {
      return SetError(error_out, "MTLDevice or MTL4Compiler is nil");
    }

    @autoreleasepool {
      NSArray<NSString*>* required_fns = @[
        @"flow_quantize_weights_mxfp8",
        @"flow_quantize_weights_mxfp4",
        @"flow_build_pyramid_and_hist",
        @"flow_detect_scene_cut",
        @"flow_pack_mxfp8_l2",
        @"flow_pack_mxfp4_l2",
        @"flow_neural_project_mxfp8",
        @"flow_neural_project_mxfp4",
        @"flow_match_level2",
        @"flow_median_level2",
        @"flow_refine_level1",
        @"flow_refine_level0_reactive",
      ];

      std::string lib_err;
      shader_library = LoadBuiltinMetalLibrary(
          device, compiler, "presentation/neural_optical_flow.metal", required_fns, &lib_err);
      if (shader_library == nil) {
        return SetError(error_out,
                        lib_err.empty() ? "Failed to compile neural_optical_flow.metal" : lib_err);
      }

      pso_quantize_weights_fp8 =
          CompileComputePso(compiler, shader_library, @"flow_quantize_weights_mxfp8", error_out);
      pso_quantize_weights_fp4 =
          CompileComputePso(compiler, shader_library, @"flow_quantize_weights_mxfp4", error_out);
      pso_build_pyramid_hist =
          CompileComputePso(compiler, shader_library, @"flow_build_pyramid_and_hist", error_out);
      pso_detect_scene_cut =
          CompileComputePso(compiler, shader_library, @"flow_detect_scene_cut", error_out);
      pso_pack_mxfp8 =
          CompileComputePso(compiler, shader_library, @"flow_pack_mxfp8_l2", error_out);
      pso_pack_mxfp4 =
          CompileComputePso(compiler, shader_library, @"flow_pack_mxfp4_l2", error_out);
      pso_project_mxfp8 =
          CompileComputePso(compiler, shader_library, @"flow_neural_project_mxfp8", error_out);
      pso_project_mxfp4 =
          CompileComputePso(compiler, shader_library, @"flow_neural_project_mxfp4", error_out);
      pso_match_l2 = CompileComputePso(compiler, shader_library, @"flow_match_level2", error_out);
      pso_median_l2 = CompileComputePso(compiler, shader_library, @"flow_median_level2", error_out);
      pso_refine_l1 = CompileComputePso(compiler, shader_library, @"flow_refine_level1", error_out);
      pso_refine_l0_reactive =
          CompileComputePso(compiler, shader_library, @"flow_refine_level0_reactive", error_out);

      if (pso_quantize_weights_fp8 == nil || pso_quantize_weights_fp4 == nil ||
          pso_build_pyramid_hist == nil || pso_detect_scene_cut == nil || pso_pack_mxfp8 == nil ||
          pso_pack_mxfp4 == nil || pso_project_mxfp8 == nil || pso_project_mxfp4 == nil ||
          pso_match_l2 == nil || pso_median_l2 == nil || pso_refine_l1 == nil ||
          pso_refine_l0_reactive == nil) {
        return false;
      }

      MTL4ArgumentTableDescriptor* tbl_desc = [[MTL4ArgumentTableDescriptor alloc] init];
      tbl_desc.label = @"Xello-NeuralOpticalFlow-ArgTable";
      tbl_desc.maxBufferBindCount = 8U;
      tbl_desc.maxTextureBindCount = 8U;
      tbl_desc.maxSamplerStateBindCount = 2U;
      NSError* tbl_err = nil;
      arg_table = [device newArgumentTableWithDescriptor:tbl_desc error:&tbl_err];
      if (arg_table == nil) {
        return SetError(error_out, tbl_err != nil ? tbl_err.localizedDescription.UTF8String
                                                  : "Failed to allocate MTL4ArgumentTable");
      }

      MTLSamplerDescriptor* smp_desc = [[MTLSamplerDescriptor alloc] init];
      smp_desc.minFilter = MTLSamplerMinMagFilterLinear;
      smp_desc.magFilter = MTLSamplerMinMagFilterLinear;
      smp_desc.mipFilter = MTLSamplerMipFilterNotMipmapped;
      smp_desc.sAddressMode = MTLSamplerAddressModeClampToEdge;
      smp_desc.tAddressMode = MTLSamplerAddressModeClampToEdge;
      smp_desc.supportArgumentBuffers = YES;
      linear_sampler = [device newSamplerStateWithDescriptor:smp_desc];
      if (linear_sampler == nil) {
        return SetError(error_out, "Failed to allocate linear sampler for neural optical flow");
      }

      constexpr MTLResourceOptions k_shared_opts =
          MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
      params_stride = AlignUp256(sizeof(NeuralFlowParamsPod));
      params_slot = 0U;
      params_buf = [device newBufferWithLength:(params_stride * k_params_ring_slots)
                                       options:k_shared_opts];
      scene_cut_stride = AlignUp256(sizeof(NeuralFlowSceneCutPod));
      scene_cut_slot = 0U;
      scene_cut_buf = [device newBufferWithLength:(scene_cut_stride * k_scene_cut_ring_slots)
                                          options:k_shared_opts];
      hist_buf[0] = [device newBufferWithLength:k_hist_bytes options:k_shared_opts];
      hist_buf[1] = [device newBufferWithLength:k_hist_bytes options:k_shared_opts];
      weights_fp32_buf = [device newBufferWithLength:(32U * 32U * sizeof(float))
                                             options:k_shared_opts];
      if (params_buf == nil || scene_cut_buf == nil || hist_buf[0] == nil || hist_buf[1] == nil ||
          weights_fp32_buf == nil) {
        return SetError(error_out, "Failed to allocate static neural optical flow buffers");
      }
      params_buf.label = @"Xello-Flow-ParamsRing";
      scene_cut_buf.label = @"Xello-Flow-SceneCutRing";
      hist_buf[0].label = @"Xello-Flow-Hist-0";
      hist_buf[1].label = @"Xello-Flow-Hist-1";
      weights_fp32_buf.label = @"Xello-Flow-BasisWeightsFP32";

      std::memset(hist_buf[0].contents, 0, k_hist_bytes);
      std::memset(hist_buf[1].contents, 0, k_hist_bytes);
      std::array<float, 32U * 32U> basis{};
      BuildCleanRoomBasisWeights(basis);
      std::memcpy(weights_fp32_buf.contents, basis.data(), basis.size() * sizeof(float));

      weight_tensor_fp8 =
          CreateMultiPlaneMxTensor(device, MTLTensorDataTypeMetalFloat8E4M3, k_feature_dim,
                                   k_feature_dim, @"Xello-Flow-WeightsMXFP8", error_out);
      weight_tensor_fp4 =
          CreateMultiPlaneMxTensor(device, MTLTensorDataTypeMetalFloat4E2M1, k_feature_dim,
                                   k_feature_dim, @"Xello-Flow-WeightsMXFP4", error_out);
      if (weight_tensor_fp8 == nil || weight_tensor_fp4 == nil) {
        return false;
      }

      if (context != nullptr && context->impl() != nullptr) {
        auto* ctx_impl = context->impl();
        (void)ctx_impl->AddResidentAllocation(params_buf);
        (void)ctx_impl->AddResidentAllocation(scene_cut_buf);
        (void)ctx_impl->AddResidentAllocation(hist_buf[0]);
        (void)ctx_impl->AddResidentAllocation(hist_buf[1]);
        (void)ctx_impl->AddResidentAllocation(weights_fp32_buf);
        (void)ctx_impl->AddResidentAllocation(weight_tensor_fp8);
        (void)ctx_impl->AddResidentAllocation(weight_tensor_fp4);
      }

      weights_quantized = false;
    }
    return true;
  }
};

// =============================================================================
// NeuralOpticalFlowEstimator Public API
// =============================================================================

NeuralOpticalFlowEstimator::NeuralOpticalFlowEstimator() : impl_(std::make_unique<Impl>()) {}

NeuralOpticalFlowEstimator::~NeuralOpticalFlowEstimator() { Shutdown(); }

bool NeuralOpticalFlowEstimator::Initialize(Metal4Context* context,
                                            const NeuralOpticalFlowConfig& config) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kGpu, "neural_optical_flow_initialize");
  std::scoped_lock lock(impl_->mutex);
  if (impl_->initialized) {
    return true;
  }
  if (context == nullptr || !context->IsInitialized() || context->impl() == nullptr ||
      context->impl()->device == nil) {
    XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                    "NeuralOpticalFlowEstimator::Initialize requires an initialized Metal4Context");
    return false;
  }

  @autoreleasepool {
    impl_->context = context;
    impl_->device = context->impl()->device;
    impl_->config = config;
    impl_->stats = {};
    impl_->stats.active_precision = config.precision;

    // Runtime-gate strictly on MTLGPUFamilyApple10 (Apple M5/M6 Neural Accelerators).
    impl_->raw_device_apple10 = ([impl_->device supportsFamily:MTLGPUFamilyApple10] == YES);
    impl_->hardware_supported =
        impl_->raw_device_apple10 && !config.force_disable_neural_accelerators;

    if (!impl_->hardware_supported) {
      impl_->initialized = true;
      XELLO_LOG_INFO(xello::base::LogCategory::kGpu,
                     "NeuralOpticalFlowEstimator initialized in zero-cost Apple9 bypass mode "
                     "(device_apple10={}, force_disable={})",
                     impl_->raw_device_apple10, config.force_disable_neural_accelerators);
      return true;
    }

    MTL4CompilerDescriptor* comp_desc = [[MTL4CompilerDescriptor alloc] init];
    comp_desc.label = @"Xello-NeuralOpticalFlow-MTL4Compiler";
    NSError* comp_err = nil;
    impl_->compiler = [impl_->device newCompilerWithDescriptor:comp_desc error:&comp_err];
    if (impl_->compiler == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "NeuralOpticalFlowEstimator: failed to create MTL4Compiler: {}",
                      comp_err != nil ? comp_err.localizedDescription.UTF8String : "unknown");
      impl_->device = nil;
      impl_->context = nullptr;
      return false;
    }

    std::string init_err;
    if (!impl_->EnsureStaticPipelinesAndWeightsLocked(&init_err)) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "NeuralOpticalFlowEstimator: shader/tensor setup failed: {}", init_err);
      impl_->compiler = nil;
      impl_->device = nil;
      impl_->context = nullptr;
      return false;
    }

    impl_->initialized = true;
    XELLO_LOG_INFO(xello::base::LogCategory::kGpu,
                   "NeuralOpticalFlowEstimator initialized (Apple10+ MXFP8/MXFP4 active, "
                   "precision={})",
                   NeuralFlowPrecisionName(config.precision));
  }
  return true;
}

void NeuralOpticalFlowEstimator::Shutdown() {
  std::scoped_lock lock(impl_->mutex);
  if (!impl_->initialized && impl_->device == nil) {
    return;
  }

  @autoreleasepool {
    impl_->RetireResolutionResourcesLocked();
    impl_->RetireOptionalMlResourcesLocked();

    auto* ctx_impl = (impl_->context != nullptr) ? impl_->context->impl() : nullptr;
    auto retire_buf = [ctx_impl](__strong id<MTLBuffer>& buf) {
      if (buf != nil) {
        if (ctx_impl != nullptr) {
          ctx_impl->RetireAllocation(buf);
        }
        buf = nil;
      }
    };
    auto retire_tensor = [ctx_impl](__strong id<MTLTensor>& tensor) {
      if (tensor != nil) {
        if (ctx_impl != nullptr) {
          ctx_impl->RetireAllocation(tensor);
        }
        tensor = nil;
      }
    };

    retire_buf(impl_->params_buf);
    retire_buf(impl_->scene_cut_buf);
    retire_buf(impl_->hist_buf[0]);
    retire_buf(impl_->hist_buf[1]);
    retire_buf(impl_->weights_fp32_buf);
    retire_tensor(impl_->weight_tensor_fp8);
    retire_tensor(impl_->weight_tensor_fp4);

    impl_->pso_quantize_weights_fp8 = nil;
    impl_->pso_quantize_weights_fp4 = nil;
    impl_->pso_build_pyramid_hist = nil;
    impl_->pso_detect_scene_cut = nil;
    impl_->pso_pack_mxfp8 = nil;
    impl_->pso_pack_mxfp4 = nil;
    impl_->pso_project_mxfp8 = nil;
    impl_->pso_project_mxfp4 = nil;
    impl_->pso_match_l2 = nil;
    impl_->pso_median_l2 = nil;
    impl_->pso_refine_l1 = nil;
    impl_->pso_refine_l0_reactive = nil;
    impl_->arg_table = nil;
    impl_->linear_sampler = nil;
    impl_->shader_library = nil;
    impl_->compiler = nil;
    impl_->device = nil;
    impl_->context = nullptr;
    impl_->weights_quantized = false;
    impl_->raw_device_apple10 = false;
    impl_->hardware_supported = false;
    impl_->initialized = false;
  }
}

bool NeuralOpticalFlowEstimator::IsInitialized() const noexcept {
  std::scoped_lock lock(impl_->mutex);
  return impl_->initialized;
}

bool NeuralOpticalFlowEstimator::IsHardwareSupported() const noexcept {
  std::scoped_lock lock(impl_->mutex);
  return impl_->hardware_supported;
}

bool NeuralOpticalFlowEstimator::IsActive() const noexcept {
  std::scoped_lock lock(impl_->mutex);
  return impl_->initialized && impl_->hardware_supported &&
         !impl_->config.force_disable_neural_accelerators;
}

NeuralOpticalFlowConfig NeuralOpticalFlowEstimator::Config() const noexcept {
  std::scoped_lock lock(impl_->mutex);
  return impl_->config;
}

void NeuralOpticalFlowEstimator::SetConfig(const NeuralOpticalFlowConfig& config) {
  std::scoped_lock lock(impl_->mutex);
  const bool precision_changed = (impl_->config.precision != config.precision);
  impl_->config = config;
  impl_->stats.active_precision = config.precision;
  impl_->hardware_supported =
      impl_->raw_device_apple10 && !config.force_disable_neural_accelerators;
  if (precision_changed) {
    impl_->history_valid = false;
  }
  if (impl_->initialized && impl_->hardware_supported && impl_->shader_library == nil &&
      impl_->device != nil) {
    @autoreleasepool {
      if (impl_->compiler == nil) {
        MTL4CompilerDescriptor* comp_desc = [[MTL4CompilerDescriptor alloc] init];
        comp_desc.label = @"Xello-NeuralOpticalFlow-MTL4Compiler";
        NSError* err = nil;
        impl_->compiler = [impl_->device newCompilerWithDescriptor:comp_desc error:&err];
      }
      std::string ignored_err;
      if (impl_->compiler == nil || !impl_->EnsureStaticPipelinesAndWeightsLocked(&ignored_err)) {
        impl_->hardware_supported = false;
      }
    }
  }
}

NeuralOpticalFlowStats NeuralOpticalFlowEstimator::Stats() const noexcept {
  std::scoped_lock lock(impl_->mutex);
  NeuralOpticalFlowStats copy = impl_->stats;
  if (impl_->has_written_scene_cut && impl_->scene_cut_buf != nil) {
    const auto* pod = reinterpret_cast<const NeuralFlowSceneCutPod*>(
        static_cast<const std::uint8_t*>(impl_->scene_cut_buf.contents) +
        (impl_->last_written_scene_cut_slot * impl_->scene_cut_stride));
    copy.last_scene_cut_l1_delta = pod->l1_delta;
    copy.last_should_reset_history = (pod->should_reset_history != 0U);
  }
  return copy;
}

void NeuralOpticalFlowEstimator::ResetStats() noexcept {
  std::scoped_lock lock(impl_->mutex);
  const std::uint32_t w = impl_->stats.allocated_width;
  const std::uint32_t h = impl_->stats.allocated_height;
  const NeuralFlowPrecision prec = impl_->config.precision;
  impl_->stats = {};
  impl_->stats.allocated_width = w;
  impl_->stats.allocated_height = h;
  impl_->stats.active_precision = prec;
}

void NeuralOpticalFlowEstimator::ResetHistory() noexcept {
  std::scoped_lock lock(impl_->mutex);
  impl_->history_valid = false;
}

bool NeuralOpticalFlowEstimator::EnsureResources(std::uint32_t width, std::uint32_t height,
                                                 std::string* error_out) {
  std::scoped_lock lock(impl_->mutex);
  return impl_->EnsureResourcesLocked(width, height, error_out);
}

NeuralOpticalFlowEncodeResult NeuralOpticalFlowEstimator::Encode(
    void* mtl4_command_buffer, void* curr_color_texture, bool force_reset_history,
    Metal4BarrierTracker* barrier_tracker) {
  NeuralOpticalFlowEncodeResult result{};
  std::scoped_lock lock(impl_->mutex);

  if (!impl_->initialized) {
    result.error_message = "NeuralOpticalFlowEstimator is not initialized";
    return result;
  }

  // Zero-cost Apple9 (M3/M4) & test-hook bypass: zero GPU allocations, zero encoder work.
  if (!impl_->hardware_supported || impl_->config.force_disable_neural_accelerators) {
    ++impl_->stats.bypassed_apple9_calls;
    result.ok = true;
    result.bypassed = true;
    result.should_reset_history = true;
    return result;
  }

  if (mtl4_command_buffer == nullptr || curr_color_texture == nullptr) {
    result.error_message = "NeuralOpticalFlowEstimator::Encode received null command buffer or tex";
    return result;
  }

  @autoreleasepool {
    auto cmd_buf = (__bridge id<MTL4CommandBuffer>)mtl4_command_buffer;
    auto src_tex = (__bridge id<MTLTexture>)curr_color_texture;
    const auto w0 = static_cast<std::uint32_t>(src_tex.width);
    const auto h0 = static_cast<std::uint32_t>(src_tex.height);

    // Zero steady-state allocations when dimensions are unchanged.
    if (w0 != impl_->l0_width || h0 != impl_->l0_height || impl_->motion_texture == nil) {
      if (!impl_->EnsureResourcesLocked(w0, h0, &result.error_message)) {
        return result;
      }
    }

    // Harvest 1-frame-pipelined scene-cut telemetry from the previous completed slot (0 stalls).
    bool prior_gpu_scene_cut = false;
    if (impl_->has_written_scene_cut && impl_->scene_cut_buf != nil) {
      const auto* prev_pod = reinterpret_cast<const NeuralFlowSceneCutPod*>(
          static_cast<const std::uint8_t*>(impl_->scene_cut_buf.contents) +
          (impl_->last_written_scene_cut_slot * impl_->scene_cut_stride));
      impl_->stats.last_scene_cut_l1_delta = prev_pod->l1_delta;
      prior_gpu_scene_cut = (prev_pod->should_reset_history != 0U);
      impl_->stats.last_should_reset_history = prior_gpu_scene_cut;
    }

    const bool eff_force_reset = force_reset_history || !impl_->history_valid;
    const std::uint32_t curr = impl_->curr_idx & 1U;
    const std::uint32_t prev = curr ^ 1U;

    // Populate uniform params into the pre-allocated shared ring buffer (0 allocations).
    const std::size_t p_slot = impl_->params_slot;
    impl_->params_slot = (impl_->params_slot + 1U) % k_params_ring_slots;
    const std::size_t p_offset = p_slot * impl_->params_stride;
    auto* params_dst = reinterpret_cast<NeuralFlowParamsPod*>(
        static_cast<std::uint8_t*>(impl_->params_buf.contents) + p_offset);
    params_dst->l0_width = impl_->l0_width;
    params_dst->l0_height = impl_->l0_height;
    params_dst->l1_width = impl_->l1_width;
    params_dst->l1_height = impl_->l1_height;
    params_dst->l2_width = impl_->l2_width;
    params_dst->l2_height = impl_->l2_height;
    params_dst->l2_rows_padded = impl_->l2_rows_padded;
    params_dst->force_reset = eff_force_reset ? 1U : 0U;
    params_dst->motion_scale_x = impl_->config.motion_scale_x;
    params_dst->motion_scale_y = impl_->config.motion_scale_y;
    params_dst->max_motion_pixels = impl_->config.max_motion_pixels;
    params_dst->scene_cut_threshold = impl_->config.scene_cut_threshold;
    params_dst->hud_grad_low = impl_->config.hud_grad_low;
    params_dst->hud_grad_high = impl_->config.hud_grad_high;
    params_dst->hud_static_low = impl_->config.hud_static_low;
    params_dst->hud_static_high = impl_->config.hud_static_high;
    const MTLGPUAddress params_gpu_addr = impl_->params_buf.gpuAddress + p_offset;

    const std::size_t sc_slot = impl_->scene_cut_slot;
    impl_->scene_cut_slot = (impl_->scene_cut_slot + 1U) % k_scene_cut_ring_slots;
    const std::size_t sc_offset = sc_slot * impl_->scene_cut_stride;
    const MTLGPUAddress scene_cut_gpu_addr = impl_->scene_cut_buf.gpuAddress + sc_offset;

    if (impl_->flow_residency_set != nil) {
      [cmd_buf useResidencySet:impl_->flow_residency_set];
    }

    // All 7 compute passes execute inside ONE unified MTL4ComputeCommandEncoder with intra-pass
    // dispatch barriers (zero encoder recreation overhead, zero heap/Obj-C allocations).
    id<MTL4ComputeCommandEncoder> enc = [cmd_buf computeCommandEncoder];
    if (enc == nil) {
      result.error_message = "MTL4CommandBuffer computeCommandEncoder returned nil";
      return result;
    }
    if (impl_->context != nullptr && impl_->context->IsCaptureActive()) {
      enc.label = @"Xello-NeuralOpticalFlow";
    }

    if (barrier_tracker != nullptr) {
      barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
      const std::size_t rt_cnt = EmitReadBarriersOnEncoder(
          enc, barrier_tracker, ResourceDomain::kRenderTarget, GpuStage::kDispatch,
          /*aliased_read=*/false);
      const std::size_t tex_cnt = EmitReadBarriersOnEncoder(
          enc, barrier_tracker, ResourceDomain::kTextureCache, GpuStage::kDispatch,
          /*aliased_read=*/false);
      if (rt_cnt == 0U && tex_cnt == 0U) {
        [enc barrierAfterQueueStages:(MTLStageFragment | MTLStageDispatch | MTLStageBlit)
                        beforeStages:MTLStageDispatch
                   visibilityOptions:MTL4VisibilityOptionDevice];
      }
    } else {
      [enc barrierAfterQueueStages:(MTLStageFragment | MTLStageDispatch | MTLStageBlit)
                      beforeStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];
    }

    id<MTL4ArgumentTable> tbl = impl_->arg_table;
    [enc setArgumentTable:tbl];

    // Pass 0 (one-shot on very first frame): hardware-quantize 32x32 FP32 basis -> MXFP8 & MXFP4.
    if (!impl_->weights_quantized) {
      [tbl setAddress:impl_->weights_fp32_buf.gpuAddress atIndex:0];
      [tbl setResource:impl_->weight_tensor_fp8.gpuResourceID atBufferIndex:1];
      [enc setComputePipelineState:impl_->pso_quantize_weights_fp8];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

      [tbl setResource:impl_->weight_tensor_fp4.gpuResourceID atBufferIndex:1];
      [enc setComputePipelineState:impl_->pso_quantize_weights_fp4];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

      [enc barrierAfterEncoderStages:MTLStageDispatch
                 beforeEncoderStages:MTLStageDispatch
                   visibilityOptions:MTL4VisibilityOptionDevice];
      impl_->weights_quantized = true;
    }

    // Pass 1: Fused L0/L1/L2 luma pyramid + 64-bin luma histogram.
    [tbl setAddress:params_gpu_addr atIndex:0];
    [tbl setAddress:impl_->hist_buf[curr].gpuAddress atIndex:1];
    [tbl setTexture:src_tex.gpuResourceID atIndex:0];
    [tbl setTexture:impl_->luma_l0[curr].gpuResourceID atIndex:1];
    [tbl setTexture:impl_->luma_l1[curr].gpuResourceID atIndex:2];
    [tbl setTexture:impl_->luma_l2[curr].gpuResourceID atIndex:3];
    [enc setComputePipelineState:impl_->pso_build_pyramid_hist];
    [enc dispatchThreadgroups:MTLSizeMake((impl_->l0_width + 15U) / 16U,
                                          (impl_->l0_height + 15U) / 16U, 1U)
        threadsPerThreadgroup:MTLSizeMake(16U, 16U, 1U)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    // Pass 2: Scene-cut L1 histogram distance + clear previous histogram for next frame.
    [tbl setAddress:params_gpu_addr atIndex:0];
    [tbl setAddress:impl_->hist_buf[curr].gpuAddress atIndex:1];
    [tbl setAddress:impl_->hist_buf[prev].gpuAddress atIndex:2];
    [tbl setAddress:scene_cut_gpu_addr atIndex:3];
    [enc setComputePipelineState:impl_->pso_detect_scene_cut];
    [enc dispatchThreadgroups:MTLSizeMake(1U, 1U, 1U)
        threadsPerThreadgroup:MTLSizeMake(64U, 1U, 1U)];

    // Pass 3: Pack L2 local illumination-invariant patch features into MXFP8 or MXFP4 MTLTensor.
    const bool use_fp4 = (impl_->config.precision == NeuralFlowPrecision::kMxFp4);
    id<MTLTensor> raw_tensor = use_fp4 ? impl_->raw_tensor_fp4 : impl_->raw_tensor_fp8;
    id<MTLTensor> weight_tensor = use_fp4 ? impl_->weight_tensor_fp4 : impl_->weight_tensor_fp8;
    id<MTLComputePipelineState> pack_pso = use_fp4 ? impl_->pso_pack_mxfp4 : impl_->pso_pack_mxfp8;
    id<MTLComputePipelineState> proj_pso =
        use_fp4 ? impl_->pso_project_mxfp4 : impl_->pso_project_mxfp8;

    [tbl setAddress:params_gpu_addr atIndex:0];
    [tbl setResource:raw_tensor.gpuResourceID atBufferIndex:1];
    [tbl setTexture:impl_->luma_l2[curr].gpuResourceID atIndex:0];
    [enc setComputePipelineState:pack_pso];
    [enc dispatchThreadgroups:MTLSizeMake(impl_->l2_rows_padded / k_row_tile_m, 1U, 1U)
        threadsPerThreadgroup:MTLSizeMake(k_row_tile_m, 1U, 1U)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    // Pass 4: Apple M5/M6 Neural Accelerator feature projection via mpp::tensor_ops::matmul2d.
    [tbl setResource:raw_tensor.gpuResourceID atBufferIndex:0];
    [tbl setResource:weight_tensor.gpuResourceID atBufferIndex:1];
    [tbl setResource:impl_->desc_tensor[curr].gpuResourceID atBufferIndex:2];
    [enc setComputePipelineState:proj_pso];
    const NSUInteger simd_w = std::max<NSUInteger>(proj_pso.threadExecutionWidth, 32U);
    [enc dispatchThreadgroups:MTLSizeMake(1U, impl_->l2_rows_padded / k_row_tile_m, 1U)
        threadsPerThreadgroup:MTLSizeMake(simd_w * 4U, 1U, 1U)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    // Pass 5: Level-2 coarse-to-fine neural descriptor cost-volume matching.
    [tbl setAddress:params_gpu_addr atIndex:0];
    [tbl setAddress:scene_cut_gpu_addr atIndex:1];
    [tbl setAddress:impl_->desc_buf[curr].gpuAddress atIndex:2];
    [tbl setAddress:impl_->desc_buf[prev].gpuAddress atIndex:3];
    [tbl setTexture:impl_->flow_l2_raw.gpuResourceID atIndex:0];
    [enc setComputePipelineState:impl_->pso_match_l2];
    [enc dispatchThreadgroups:MTLSizeMake((impl_->l2_width + 15U) / 16U,
                                          (impl_->l2_height + 15U) / 16U, 1U)
        threadsPerThreadgroup:MTLSizeMake(16U, 16U, 1U)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    // Pass 6: Level-2 3x3 outlier-rejecting vector median filter.
    [tbl setAddress:params_gpu_addr atIndex:0];
    [tbl setAddress:scene_cut_gpu_addr atIndex:1];
    [tbl setTexture:impl_->flow_l2_raw.gpuResourceID atIndex:0];
    [tbl setTexture:impl_->flow_l2.gpuResourceID atIndex:1];
    [enc setComputePipelineState:impl_->pso_median_l2];
    [enc dispatchThreadgroups:MTLSizeMake((impl_->l2_width + 15U) / 16U,
                                          (impl_->l2_height + 15U) / 16U, 1U)
        threadsPerThreadgroup:MTLSizeMake(16U, 16U, 1U)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    // Pass 7: Level-1 warped symmetric Lucas-Kanade refinement.
    [tbl setAddress:params_gpu_addr atIndex:0];
    [tbl setAddress:scene_cut_gpu_addr atIndex:1];
    [tbl setTexture:impl_->luma_l1[curr].gpuResourceID atIndex:0];
    [tbl setTexture:impl_->luma_l1[prev].gpuResourceID atIndex:1];
    [tbl setTexture:impl_->flow_l2.gpuResourceID atIndex:2];
    [tbl setTexture:impl_->flow_l1.gpuResourceID atIndex:3];
    [tbl setSamplerState:impl_->linear_sampler.gpuResourceID atIndex:0];
    [enc setComputePipelineState:impl_->pso_refine_l1];
    [enc dispatchThreadgroups:MTLSizeMake((impl_->l1_width + 15U) / 16U,
                                          (impl_->l1_height + 15U) / 16U, 1U)
        threadsPerThreadgroup:MTLSizeMake(16U, 16U, 1U)];

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];

    // Pass 8: Level-0 fine LK refinement + R8Unorm static HUD / reactive mask.
    [tbl setAddress:params_gpu_addr atIndex:0];
    [tbl setAddress:scene_cut_gpu_addr atIndex:1];
    [tbl setTexture:impl_->luma_l0[curr].gpuResourceID atIndex:0];
    [tbl setTexture:impl_->luma_l0[prev].gpuResourceID atIndex:1];
    [tbl setTexture:impl_->flow_l1.gpuResourceID atIndex:2];
    [tbl setTexture:impl_->motion_texture.gpuResourceID atIndex:3];
    [tbl setTexture:impl_->reactive_mask_texture.gpuResourceID atIndex:4];
    [tbl setSamplerState:impl_->linear_sampler.gpuResourceID atIndex:0];
    [enc setComputePipelineState:impl_->pso_refine_l0_reactive];
    [enc dispatchThreadgroups:MTLSizeMake((impl_->l0_width + 15U) / 16U,
                                          (impl_->l0_height + 15U) / 16U, 1U)
        threadsPerThreadgroup:MTLSizeMake(16U, 16U, 1U)];

    if (barrier_tracker != nullptr) {
      barrier_tracker->RecordWrite(ResourceDomain::kTextureCache, GpuStage::kDispatch,
                                   /*resource_aliased=*/false);
      barrier_tracker->RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kDispatch,
                                   /*resource_aliased=*/false);
    }
    [enc endEncoding];
    if (barrier_tracker != nullptr) {
      barrier_tracker->EndEncoder();
    }

    // Optional future .mtlpackage network dispatch via MTL4MachineLearningCommandEncoder.
    // [P2-GPU-16] Wire Metal4BarrierTracker and explicit MTLStageMachineLearning barriers around
    // the ML encoder so upstream compute outputs are visible before network execution and ML
    // writes are synchronized before downstream MetalFX / Present passes.
    if (impl_->ml_pipeline_state != nil && impl_->ml_intermediates_heap != nil &&
        impl_->ml_arg_table != nil) {
      id<MTL4MachineLearningCommandEncoder> ml_enc = [cmd_buf machineLearningCommandEncoder];
      if (ml_enc != nil) {
        if (impl_->context != nullptr && impl_->context->IsCaptureActive()) {
          ml_enc.label = @"Xello-NeuralOpticalFlow-OptionalMLPackage";
        }
        if (barrier_tracker != nullptr) {
          barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
          std::array<BarrierRecord, 2U> tex_barriers{};
          std::array<BarrierRecord, 2U> rt_barriers{};
          const std::size_t tex_cnt =
              barrier_tracker->PlanReadBarriers(ResourceDomain::kTextureCache, GpuStage::kDispatch,
                                                /*aliased_read=*/false, tex_barriers);
          const std::size_t rt_cnt =
              barrier_tracker->PlanReadBarriers(ResourceDomain::kRenderTarget, GpuStage::kDispatch,
                                                /*aliased_read=*/false, rt_barriers);
          MTLStages after_stages = 0;
          for (std::size_t bi = 0U; bi < tex_cnt; ++bi) {
            after_stages |= ToMtlStages(tex_barriers[bi].after_stages);
          }
          for (std::size_t bi = 0U; bi < rt_cnt; ++bi) {
            after_stages |= ToMtlStages(rt_barriers[bi].after_stages);
          }
          if (after_stages == 0) {
            after_stages = MTLStageDispatch;
          }
          [ml_enc barrierAfterQueueStages:after_stages
                             beforeStages:MTLStageMachineLearning
                        visibilityOptions:MTL4VisibilityOptionDevice];
        } else {
          [ml_enc barrierAfterQueueStages:MTLStageDispatch
                             beforeStages:MTLStageMachineLearning
                        visibilityOptions:MTL4VisibilityOptionDevice];
        }

        [ml_enc setPipelineState:impl_->ml_pipeline_state];
        [ml_enc setArgumentTable:impl_->ml_arg_table];
        [ml_enc dispatchNetworkWithIntermediatesHeap:impl_->ml_intermediates_heap];

        // Producer barrier so downstream MetalFX / Present passes observe ML network writes.
        [ml_enc barrierAfterStages:MTLStageMachineLearning
                 beforeQueueStages:(MTLStageDispatch | MTLStageFragment | MTLStageBlit)
                 visibilityOptions:MTL4VisibilityOptionDevice];
        if (barrier_tracker != nullptr) {
          barrier_tracker->RecordWrite(ResourceDomain::kTextureCache, GpuStage::kDispatch,
                                       /*resource_aliased=*/false);
          barrier_tracker->RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kDispatch,
                                       /*resource_aliased=*/false);
        }
        [ml_enc endEncoding];
        if (barrier_tracker != nullptr) {
          barrier_tracker->EndEncoder();
        }
        ++impl_->stats.ml_encoder_dispatches;
      }
    }

    impl_->last_written_scene_cut_slot = sc_slot;
    impl_->has_written_scene_cut = true;
    impl_->curr_idx = prev;
    impl_->history_valid = true;
    ++impl_->stats.passes_encoded;
    if (eff_force_reset || prior_gpu_scene_cut) {
      ++impl_->stats.scene_cuts_detected;
    }

    result.ok = true;
    result.bypassed = false;
    result.should_reset_history = eff_force_reset || prior_gpu_scene_cut;
    result.motion_texture = (__bridge void*)impl_->motion_texture;
    result.reactive_mask_texture = (__bridge void*)impl_->reactive_mask_texture;
  }
  return result;
}

NeuralOpticalFlowSceneCutStatus NeuralOpticalFlowEstimator::ReadLastSceneCutStatus()
    const noexcept {
  NeuralOpticalFlowSceneCutStatus status{};
  std::scoped_lock lock(impl_->mutex);
  if (!impl_->has_written_scene_cut || impl_->scene_cut_buf == nil) {
    return status;
  }
  const auto* pod = reinterpret_cast<const NeuralFlowSceneCutPod*>(
      static_cast<const std::uint8_t*>(impl_->scene_cut_buf.contents) +
      (impl_->last_written_scene_cut_slot * impl_->scene_cut_stride));
  status.l1_delta = pod->l1_delta;
  status.should_reset_history = (pod->should_reset_history != 0U);
  status.total_pixels = pod->total_pixels;
  return status;
}

void NeuralOpticalFlowEstimator::RecordCompletedGpuTimeMs(double gpu_ms) noexcept {
  if (!std::isfinite(gpu_ms) || gpu_ms < 0.0) {
    return;
  }
  std::scoped_lock lock(impl_->mutex);
  impl_->stats.last_gpu_ms = gpu_ms;
}

void* NeuralOpticalFlowEstimator::MotionTextureHandle() const noexcept {
  std::scoped_lock lock(impl_->mutex);
  return (__bridge void*)impl_->motion_texture;
}

void* NeuralOpticalFlowEstimator::ReactiveMaskTextureHandle() const noexcept {
  std::scoped_lock lock(impl_->mutex);
  return (__bridge void*)impl_->reactive_mask_texture;
}

// =============================================================================
// Optional MTL4MachineLearningCommandEncoder / .mtlpackage Path
// =============================================================================

bool NeuralOpticalFlowEstimator::LoadOptionalMlPackage(const std::filesystem::path& mtlpackage_path,
                                                       std::string_view function_name,
                                                       std::string* error_out) {
  std::scoped_lock lock(impl_->mutex);
  if (!impl_->initialized || impl_->device == nil) {
    return SetError(error_out, "NeuralOpticalFlowEstimator is not initialized");
  }
  if (!impl_->hardware_supported || impl_->config.force_disable_neural_accelerators) {
    return SetError(error_out, "Apple10+ Neural Accelerators required for ML package loading");
  }
  if (mtlpackage_path.empty() || !std::filesystem::exists(mtlpackage_path)) {
    return SetError(error_out, "Optional .mtlpackage path does not exist");
  }

  @autoreleasepool {
    impl_->RetireOptionalMlResourcesLocked();

    NSString* ns_path = [NSString stringWithUTF8String:mtlpackage_path.c_str()];
    NSURL* pkg_url = [NSURL fileURLWithPath:ns_path];
    NSError* err = nil;
    id<MTLLibrary> lib = [impl_->device newLibraryWithURL:pkg_url error:&err];
    if (lib == nil) {
      return SetError(error_out, err != nil ? err.localizedDescription.UTF8String
                                            : "Failed to load .mtlpackage Metal library");
    }

    MTL4LibraryFunctionDescriptor* fn_desc = [[MTL4LibraryFunctionDescriptor alloc] init];
    fn_desc.library = lib;
    fn_desc.name = [[NSString alloc] initWithBytes:function_name.data()
                                            length:function_name.size()
                                          encoding:NSUTF8StringEncoding];

    MTL4MachineLearningPipelineDescriptor* ml_desc =
        [[MTL4MachineLearningPipelineDescriptor alloc] init];
    ml_desc.label = @"Xello-OptionalOpticalFlow-MLPipeline";
    ml_desc.machineLearningFunctionDescriptor = fn_desc;

    id<MTL4MachineLearningPipelineState> pso =
        [impl_->compiler newMachineLearningPipelineStateWithDescriptor:ml_desc error:&err];
    if (pso == nil) {
      return SetError(error_out, err != nil
                                     ? err.localizedDescription.UTF8String
                                     : "newMachineLearningPipelineStateWithDescriptor failed");
    }

    const std::size_t heap_size = std::max<std::size_t>(pso.intermediatesHeapSize, 65536U);
    MTLHeapDescriptor* heap_desc = [[MTLHeapDescriptor alloc] init];
    heap_desc.type = MTLHeapTypeAutomatic;
    heap_desc.storageMode = MTLStorageModePrivate;
    heap_desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    heap_desc.size = heap_size;
    id<MTLHeap> heap = [impl_->device newHeapWithDescriptor:heap_desc];
    if (heap == nil) {
      return SetError(error_out, "Failed to allocate ML intermediates MTLHeap");
    }
    heap.label = @"Xello-MLPackage-IntermediatesHeap";

    // Allocate single-plane Float16 MTLTensorUsageMachineLearning tensors with 64 B aligned
    // strides[1] (32 elements * 2 bytes = 64 bytes) per MacOSX27.2.sdk MTLTensor.h:244-247.
    const NSInteger dims_arr[2] = {32, 32};
    const NSInteger strides_arr[2] = {1, 32};
    MTLTensorExtents* dims = [[MTLTensorExtents alloc] initWithRank:2 values:dims_arr];
    MTLTensorExtents* strides = [[MTLTensorExtents alloc] initWithRank:2 values:strides_arr];
    MTLTensorDescriptor* td = [[MTLTensorDescriptor alloc] init];
    td.dimensions = dims;
    td.strides = strides;
    td.dataType = MTLTensorDataTypeFloat16;
    td.usage = MTLTensorUsageMachineLearning;
    td.storageMode = MTLStorageModePrivate;
    td.hazardTrackingMode = MTLHazardTrackingModeUntracked;

    const MTLSizeAndAlign sa = [impl_->device tensorSizeAndAlignWithDescriptor:td];
    const std::size_t bytes = std::max<std::size_t>(sa.size, 32U * 32U * sizeof(std::uint16_t));
    constexpr MTLResourceOptions k_priv =
        MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
    id<MTLBuffer> in_buf = [impl_->device newBufferWithLength:bytes options:k_priv];
    id<MTLBuffer> out_buf = [impl_->device newBufferWithLength:bytes options:k_priv];
    id<MTLTensor> in_tensor = [in_buf newTensorWithDescriptor:td offset:0 error:&err];
    id<MTLTensor> out_tensor = [out_buf newTensorWithDescriptor:td offset:0 error:&err];

    MTL4ArgumentTableDescriptor* at_desc = [[MTL4ArgumentTableDescriptor alloc] init];
    at_desc.label = @"Xello-MLPackage-ArgTable";
    at_desc.maxBufferBindCount = 4U;
    id<MTL4ArgumentTable> ml_tbl = [impl_->device newArgumentTableWithDescriptor:at_desc
                                                                           error:&err];
    if (in_tensor == nil || out_tensor == nil || ml_tbl == nil) {
      return SetError(error_out, err != nil ? err.localizedDescription.UTF8String
                                            : "Failed to allocate ML package tensors/arg table");
    }
    [ml_tbl setResource:in_tensor.gpuResourceID atBufferIndex:0];
    [ml_tbl setResource:out_tensor.gpuResourceID atBufferIndex:1];

    impl_->ml_package_library = lib;
    impl_->ml_pipeline_state = pso;
    impl_->ml_intermediates_heap = heap;
    impl_->ml_intermediates_heap_size = heap_size;
    impl_->ml_arg_table = ml_tbl;
    impl_->ml_input_buf = in_buf;
    impl_->ml_input_tensor = in_tensor;
    impl_->ml_output_buf = out_buf;
    impl_->ml_output_tensor = out_tensor;

    if (impl_->context != nullptr && impl_->context->impl() != nullptr) {
      auto* ctx_impl = impl_->context->impl();
      (void)ctx_impl->AddResidentAllocation(heap);
      (void)ctx_impl->AddResidentAllocation(in_buf);
      (void)ctx_impl->AddResidentAllocation(in_tensor);
      (void)ctx_impl->AddResidentAllocation(out_buf);
      (void)ctx_impl->AddResidentAllocation(out_tensor);
    }
    if (impl_->flow_residency_set != nil) {
      (void)impl_->RebuildResidencySetLocked(error_out);
    }
  }
  return true;
}

void NeuralOpticalFlowEstimator::UnloadOptionalMlPackage() {
  std::scoped_lock lock(impl_->mutex);
  @autoreleasepool {
    impl_->RetireOptionalMlResourcesLocked();
  }
}

bool NeuralOpticalFlowEstimator::HasLoadedMlPackage() const noexcept {
  std::scoped_lock lock(impl_->mutex);
  return impl_->ml_pipeline_state != nil;
}

MlEncoderCapabilityProbe NeuralOpticalFlowEstimator::ProbeMlEncoderCapabilities() const {
  MlEncoderCapabilityProbe probe{};
  std::scoped_lock lock(impl_->mutex);
  if (!impl_->initialized || impl_->device == nil) {
    probe.status_summary = "NeuralOpticalFlowEstimator not initialized; ML encoder probe skipped.";
    return probe;
  }

  probe.has_device = true;
  probe.supports_apple10 =
      impl_->raw_device_apple10 && !impl_->config.force_disable_neural_accelerators;
  probe.optional_package_loaded = (impl_->ml_pipeline_state != nil);
  probe.intermediates_heap_size = impl_->ml_intermediates_heap_size;

  if (!probe.supports_apple10) {
    probe.status_summary =
        "Apple9 / neural-accelerator-disabled path: MTL4MachineLearningCommandEncoder bypassed.";
    return probe;
  }

  @autoreleasepool {
    // 1. Verify live MTL4MachineLearningCommandEncoder acquisition on an MTL4CommandBuffer.
    id<MTL4CommandAllocator> scratch_alloc = [impl_->device newCommandAllocator];
    id<MTL4CommandBuffer> scratch_cb = [impl_->device newCommandBuffer];
    if (scratch_alloc != nil && scratch_cb != nil) {
      [scratch_cb beginCommandBufferWithAllocator:scratch_alloc];
      id<MTL4MachineLearningCommandEncoder> ml_enc = [scratch_cb machineLearningCommandEncoder];
      if (ml_enc != nil) {
        probe.ml_command_encoder_available = true;
        [ml_enc endEncoding];
      }
      [scratch_cb endCommandBuffer];
    }

    // 2. Verify single-plane MTLTensorUsageMachineLearning tensor with 64 B aligned strides[1]
    //    (Float16: strides[0] = 1, strides[1] = 32 elements = 64 bytes, strides[i] =
    //    strides[i-1] * dims[i-1] per MacOSX27.2.sdk MTLTensor.h:244-247).
    const NSInteger dims_arr[4] = {32, 8, 8, 1};
    const NSInteger strides_arr[4] = {1, 32, 256, 2048};
    MTLTensorExtents* dims = [[MTLTensorExtents alloc] initWithRank:4 values:dims_arr];
    MTLTensorExtents* strides = [[MTLTensorExtents alloc] initWithRank:4 values:strides_arr];
    MTLTensorDescriptor* ml_td = [[MTLTensorDescriptor alloc] init];
    ml_td.dimensions = dims;
    ml_td.strides = strides;
    ml_td.dataType = MTLTensorDataTypeFloat16;
    ml_td.usage = MTLTensorUsageMachineLearning;
    ml_td.storageMode = MTLStorageModePrivate;
    ml_td.hazardTrackingMode = MTLHazardTrackingModeUntracked;

    const MTLSizeAndAlign sa = [impl_->device tensorSizeAndAlignWithDescriptor:ml_td];
    const std::size_t buf_bytes = std::max<std::size_t>(sa.size, 2048U * sizeof(std::uint16_t));
    id<MTLBuffer> ml_buf =
        [impl_->device newBufferWithLength:buf_bytes
                                   options:(MTLResourceStorageModePrivate |
                                            MTLResourceHazardTrackingModeUntracked)];
    if (ml_buf != nil) {
      NSError* err = nil;
      id<MTLTensor> ml_tensor = [ml_buf newTensorWithDescriptor:ml_td offset:0 error:&err];
      probe.ml_tensor_64b_stride_valid = (ml_tensor != nil && err == nil);
    }

    // 3. Verify private intermediates MTLHeap allocation (used for intermediatesHeapSize).
    MTLHeapDescriptor* heap_desc = [[MTLHeapDescriptor alloc] init];
    heap_desc.type = MTLHeapTypeAutomatic;
    heap_desc.storageMode = MTLStorageModePrivate;
    heap_desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    heap_desc.size = 65536U;
    id<MTLHeap> heap = [impl_->device newHeapWithDescriptor:heap_desc];
    probe.intermediates_heap_allocatable = (heap != nil);

    probe.status_summary =
        (probe.ml_command_encoder_available && probe.ml_tensor_64b_stride_valid &&
         probe.intermediates_heap_allocatable)
            ? "MTL4MachineLearningCommandEncoder, 64 B aligned single-plane ML MTLTensor, and "
              "private intermediates MTLHeap verified ready for optional .mtlpackage models."
            : "MTL4MachineLearningCommandEncoder capability probe partially unavailable on host.";
  }
  return probe;
}

bool NeuralOpticalFlowEstimator::CommitAndTimeCommandBufferForTesting(Metal4Context* context,
                                                                      void* mtl4_command_buffer,
                                                                      double* out_gpu_ms) {
  if (context == nullptr || context->impl() == nullptr || mtl4_command_buffer == nullptr) {
    return false;
  }
  auto* ctx_impl = context->impl();
  if (ctx_impl->command_queue == nil) {
    return false;
  }

  @autoreleasepool {
    auto cb = (__bridge id<MTL4CommandBuffer>)mtl4_command_buffer;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    __block double gpu_ms = 0.0;
    __block bool ok = true;

    MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
      @autoreleasepool {
        if (feedback.error != nil) {
          ok = false;
        } else if (feedback.GPUEndTime > feedback.GPUStartTime) {
          gpu_ms = (feedback.GPUEndTime - feedback.GPUStartTime) * 1000.0;
        }
        dispatch_semaphore_signal(sem);
      }
    }];

    const auto t0 = std::chrono::steady_clock::now();
    {
      std::scoped_lock queue_lock(ctx_impl->queue_submit_mutex);
      id<MTL4CommandBuffer> cbs[1] = {cb};
      [ctx_impl->command_queue commit:cbs count:1 options:opts];
    }
    const std::uint64_t fence = context->SignalFence();

    const long sem_res =
        dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 10LL * NSEC_PER_SEC));
    const bool fence_ok = context->WaitForFence(fence, 10000U);
    const auto t1 = std::chrono::steady_clock::now();
    const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (out_gpu_ms != nullptr) {
      *out_gpu_ms = (gpu_ms > 0.0) ? gpu_ms : wall_ms;
    }
    return ok && (sem_res == 0) && fence_ok;
  }
}

}  // namespace xello::gpu::metal4
