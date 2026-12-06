// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Clean-room 3-level coarse-to-fine MXFP8 / MXFP4 Neural Optical Flow shaders for
// Apple M5/M6 (MTLGPUFamilyApple10+) GPU Neural Accelerators on Metal 4.1.
//
// Pipeline (single MTL4ComputeCommandEncoder with intra-pass dispatch barriers):
//   1. flow_build_pyramid_and_hist : Fused L0/L1/L2 luma pyramid + 64-bin luma histogram
//   2. flow_detect_scene_cut       : L1 histogram delta scene-cut detector & next-hist clear
//   3. flow_pack_mxfp{8,4}_l2      : Pack L2 5x5 illumination-invariant features + UE8M0 scales
//   4. flow_neural_project_mxfp{8,4}: mpp::tensor_ops::matmul2d MXFP8/MXFP4 neural projection
//   5. flow_match_level2           : Coarse-to-fine neural descriptor cost-volume matching
//   6. flow_median_level2          : 3x3 outlier-rejecting vector median filter at L2
//   7. flow_refine_level1          : Warped symmetric Lucas-Kanade refinement at L1 (1/2 res)
//   8. flow_refine_level0_reactive : Fine LK refinement at L0 + R8Unorm static HUD / reactive mask
//
// Motion vector convention (exact MTLFXFrameInterpolator & MTLFXTemporalScaler contract):
//   With motionVectorScaleX = 1.0, motionVectorScaleY = 1.0, pixel (x, y) in curr_frame
//   stores (prev_x - x, prev_y - y), pointing back to its location in prev_frame.

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>

using namespace metal;

#if defined(__HAVE_TENSOR__) && defined(__HAVE_TENSOR_MULTIPLANE__) && \
    defined(__HAVE_METAL_FP8_E4M3_FORMAT_TYPE__) &&                    \
    defined(__HAVE_METAL_FP4_E2M1_FORMAT_TYPE__) &&                    \
    defined(__HAVE_METAL_FP8_UE8M0_FORMAT_TYPE__) &&                   \
    defined(__HAVE_PACKED_NUMERIC_TYPE_PACK_UNPACK__)
#define XELLO_FLOW_HAS_MXFP_TENSORS 1
#else
#define XELLO_FLOW_HAS_MXFP_TENSORS 0
#endif

// =============================================================================
// Shared POD Uniform & Scene-Cut Layouts (must match neural_optical_flow.mm)
// =============================================================================

struct alignas(16) NeuralFlowParams {
  uint l0_width;
  uint l0_height;
  uint l1_width;
  uint l1_height;

  uint l2_width;
  uint l2_height;
  uint l2_rows_padded;
  uint force_reset;

  float motion_scale_x;
  float motion_scale_y;
  float max_motion_pixels;
  float scene_cut_threshold;

  float hud_grad_low;
  float hud_grad_high;
  float hud_static_low;
  float hud_static_high;
};

struct alignas(16) NeuralFlowSceneCutResult {
  float l1_delta;
  uint should_reset_history;
  uint total_pixels;
  uint pad0;
};

// =============================================================================
// Helper Functions
// =============================================================================

inline float compute_perceptual_luma(float3 rgb) {
  const float3 clean = select(float3(0.0f), max(rgb, float3(0.0f)), isfinite(rgb));
  const float y = dot(clean, float3(0.2126f, 0.7152f, 0.0722f));
  // Soft-compress linear HDR values > 1.0 while preserving exact [0, 1] SDR luma response.
  return (y > 1.0f) ? (1.0f - 0.5f / (y + 1.0f)) : y;
}

inline uchar compute_ue8m0_scale_exponent(float amax, float format_max_pow2, thread float& inv_s) {
  const float clamped_max = max(amax, 1.0e-6f);
  const float ratio = clamped_max / format_max_pow2;
  const int raw_exp = int(ceil(log2(ratio))) + 127;
  const int biased_exp = clamp(raw_exp, 1, 254);
  const float scale = ldexp(1.0f, biased_exp - 127);
  inv_s = 1.0f / scale;
  return uchar(biased_exp);
}

inline float median9(thread float v[9]) {
  // Partial selection sort to index 4 (exact median of 9 values, branch-light on AGX).
  for (uint i = 0u; i < 5u; ++i) {
    uint min_idx = i;
    float min_val = v[i];
    for (uint j = i + 1u; j < 9u; ++j) {
      if (v[j] < min_val) {
        min_val = v[j];
        min_idx = j;
      }
    }
    v[min_idx] = v[i];
    v[i] = min_val;
  }
  return v[4];
}

// =============================================================================
// 0. One-Shot Weight Tensor Quantization (FP32 Basis -> Multi-Plane MXFP8 / MXFP4)
// =============================================================================

#if XELLO_FLOW_HAS_MXFP_TENSORS
using MxFp8Tensor2D =
    tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_handle,
           tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>;

using MxFp4Tensor2D =
    tensor<device metal_fp4_e2m1_format, dextents<int32_t, 2>, tensor_handle,
           tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>;

using HalfTensor2D = tensor<device half, dextents<int32_t, 2>, tensor_handle>;

kernel void flow_quantize_weights_mxfp8(device const float* src_weights [[buffer(0)]],
                                        MxFp8Tensor2D dst_weights [[buffer(1)]],
                                        uint row [[thread_position_in_grid]]) {
  if (row >= 32u) {
    return;
  }
  const uint base = row * 32u;
  float vals[32];
  float amax = 0.0f;
  for (uint k = 0u; k < 32u; ++k) {
    const float v = src_weights[base + k];
    vals[k] = v;
    amax = max(amax, fabs(v));
  }
  float inv_scale = 1.0f;
  const uchar exp_byte = compute_ue8m0_scale_exponent(amax, 256.0f, inv_scale);
  dst_weights.set<tensor_plane_scales>(exp_byte, 0, int(row));

  for (uint g = 0u; g < 4u; ++g) {
    const uint k0 = g * 8u;
    vec<half, 8> chunk =
        vec<half, 8>(half(vals[k0 + 0u] * inv_scale), half(vals[k0 + 1u] * inv_scale),
                     half(vals[k0 + 2u] * inv_scale), half(vals[k0 + 3u] * inv_scale),
                     half(vals[k0 + 4u] * inv_scale), half(vals[k0 + 5u] * inv_scale),
                     half(vals[k0 + 6u] * inv_scale), half(vals[k0 + 7u] * inv_scale));
    const auto packed = pack<metal_fp8_e4m3_format>(chunk);
    dst_weights.set<packed_metal_fp8_e4m3<8>>(packed, int(k0), int(row));
  }
}

kernel void flow_quantize_weights_mxfp4(device const float* src_weights [[buffer(0)]],
                                        MxFp4Tensor2D dst_weights [[buffer(1)]],
                                        uint row [[thread_position_in_grid]]) {
  if (row >= 32u) {
    return;
  }
  const uint base = row * 32u;
  float vals[32];
  float amax = 0.0f;
  for (uint k = 0u; k < 32u; ++k) {
    const float v = src_weights[base + k];
    vals[k] = v;
    amax = max(amax, fabs(v));
  }
  float inv_scale = 1.0f;
  const uchar exp_byte = compute_ue8m0_scale_exponent(amax, 4.0f, inv_scale);
  dst_weights.set<tensor_plane_scales>(exp_byte, 0, int(row));

  for (uint g = 0u; g < 4u; ++g) {
    const uint k0 = g * 8u;
    vec<half, 8> chunk =
        vec<half, 8>(half(vals[k0 + 0u] * inv_scale), half(vals[k0 + 1u] * inv_scale),
                     half(vals[k0 + 2u] * inv_scale), half(vals[k0 + 3u] * inv_scale),
                     half(vals[k0 + 4u] * inv_scale), half(vals[k0 + 5u] * inv_scale),
                     half(vals[k0 + 6u] * inv_scale), half(vals[k0 + 7u] * inv_scale));
    const auto packed = pack<metal_fp4_e2m1_format>(chunk);
    dst_weights.set<packed_metal_fp4_e2m1<8>>(packed, int(k0), int(row));
  }
}
#endif  // XELLO_FLOW_HAS_MXFP_TENSORS

// =============================================================================
// 1. Fused L0/L1/L2 Luma Pyramid Extraction + 64-Bin Luma Histogram
// =============================================================================

kernel void flow_build_pyramid_and_hist(constant NeuralFlowParams& params [[buffer(0)]],
                                        device atomic_uint* curr_hist [[buffer(1)]],
                                        texture2d<float, access::read> src_color [[texture(0)]],
                                        texture2d<half, access::write> out_l0 [[texture(1)]],
                                        texture2d<half, access::write> out_l1 [[texture(2)]],
                                        texture2d<half, access::write> out_l2 [[texture(3)]],
                                        uint2 gid [[thread_position_in_grid]],
                                        uint2 lid [[thread_position_in_threadgroup]],
                                        uint lidx [[thread_index_in_threadgroup]]) {
  threadgroup float tg_l0[16][16];
  threadgroup float tg_l1[8][8];
  threadgroup atomic_uint tg_hist[64];

  if (lidx < 64u) {
    atomic_store_explicit(&tg_hist[lidx], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sx = min(gid.x, params.l0_width - 1u);
  const uint sy = min(gid.y, params.l0_height - 1u);
  const bool in_bounds = (gid.x < params.l0_width) && (gid.y < params.l0_height);

  const float y = compute_perceptual_luma(src_color.read(uint2(sx, sy)).rgb);
  tg_l0[lid.y][lid.x] = y;

  if (in_bounds) {
    out_l0.write(half4(half(y), half(0.0h), half(0.0h), half(1.0h)), gid);
    const uint bin = min(uint(clamp(y, 0.0f, 0.999999f) * 64.0f), 63u);
    atomic_fetch_add_explicit(&tg_hist[bin], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Downsample 2x2 -> L1
  if ((lid.x & 1u) == 0u && (lid.y & 1u) == 0u) {
    const float y1 = 0.25f * (tg_l0[lid.y][lid.x] + tg_l0[lid.y][lid.x + 1u] +
                              tg_l0[lid.y + 1u][lid.x] + tg_l0[lid.y + 1u][lid.x + 1u]);
    const uint lx1 = lid.x >> 1u;
    const uint ly1 = lid.y >> 1u;
    tg_l1[ly1][lx1] = y1;
    const uint2 g1 = gid >> 1u;
    if (g1.x < params.l1_width && g1.y < params.l1_height) {
      out_l1.write(half4(half(y1), half(0.0h), half(0.0h), half(1.0h)), g1);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Downsample 2x2 -> L2
  if ((lid.x & 3u) == 0u && (lid.y & 3u) == 0u) {
    const uint lx1 = lid.x >> 1u;
    const uint ly1 = lid.y >> 1u;
    const float y2 = 0.25f * (tg_l1[ly1][lx1] + tg_l1[ly1][lx1 + 1u] + tg_l1[ly1 + 1u][lx1] +
                              tg_l1[ly1 + 1u][lx1 + 1u]);
    const uint2 g2 = gid >> 2u;
    if (g2.x < params.l2_width && g2.y < params.l2_height) {
      out_l2.write(half4(half(y2), half(0.0h), half(0.0h), half(1.0h)), g2);
    }
  }

  // Flush threadgroup 64-bin histogram into global buffer.
  if (lidx < 64u) {
    const uint count = atomic_load_explicit(&tg_hist[lidx], memory_order_relaxed);
    if (count > 0u) {
      atomic_fetch_add_explicit(&curr_hist[lidx], count, memory_order_relaxed);
    }
  }
}

// =============================================================================
// 2. Scene-Cut Detector (64-Bin Histogram L1 Distance + Next-Frame Hist Clear)
// =============================================================================

kernel void flow_detect_scene_cut(constant NeuralFlowParams& params [[buffer(0)]],
                                  device const uint* curr_hist [[buffer(1)]],
                                  device uint* prev_hist [[buffer(2)]],
                                  device NeuralFlowSceneCutResult* out_result [[buffer(3)]],
                                  uint lidx [[thread_index_in_threadgroup]]) {
  threadgroup float tg_diff[64];

  const uint total_px = max(params.l0_width * params.l0_height, 1u);
  const float inv_total = 1.0f / float(total_px);

  float diff = 0.0f;
  if (lidx < 64u) {
    const float c = float(curr_hist[lidx]) * inv_total;
    const float p = float(prev_hist[lidx]) * inv_total;
    diff = fabs(c - p);
    // Clear previous histogram slot now that we've consumed it so next frame starts at zero.
    prev_hist[lidx] = 0u;
  }
  tg_diff[lidx] = diff;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint stride = 32u; stride > 0u; stride >>= 1u) {
    if (lidx < stride) {
      tg_diff[lidx] += tg_diff[lidx + stride];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (lidx == 0u) {
    const float l1 = tg_diff[0];
    const uint cut = (params.force_reset != 0u || l1 >= params.scene_cut_threshold) ? 1u : 0u;
    out_result->l1_delta = l1;
    out_result->should_reset_history = cut;
    out_result->total_pixels = total_px;
    out_result->pad0 = 0u;
  }
}

// =============================================================================
// 3. Level-2 Feature Extraction & MXFP8 / MXFP4 Multi-Plane MTLTensor Packing
// =============================================================================

#if XELLO_FLOW_HAS_MXFP_TENSORS
inline void extract_l2_feature_vector(texture2d<half, access::read> luma_l2, uint w, uint h, uint x,
                                      uint y, thread float out_feat[32]) {
  const int iw = int(w);
  const int ih = int(h);
  const int ix = int(x);
  const int iy = int(y);

  float patch[25];
  float mean = 0.0f;
  for (int dy = -2; dy <= 2; ++dy) {
    const uint sy = uint(clamp(iy + dy, 0, ih - 1));
    for (int dx = -2; dx <= 2; ++dx) {
      const uint sx = uint(clamp(ix + dx, 0, iw - 1));
      const float val = float(luma_l2.read(uint2(sx, sy)).r);
      patch[(dy + 2) * 5 + (dx + 2)] = val;
      mean += val;
    }
  }
  mean *= (1.0f / 25.0f);

  for (uint i = 0u; i < 25u; ++i) {
    out_feat[i] = patch[i] - mean;
  }

  // Sobel gradients, 2nd derivatives, contrast, and signed DC anchor.
  const float p00 = patch[6];
  const float p10 = patch[7];
  const float p20 = patch[8];
  const float p01 = patch[11];
  const float p11 = patch[12];
  const float p21 = patch[13];
  const float p02 = patch[16];
  const float p12 = patch[17];
  const float p22 = patch[18];

  const float gx = 0.25f * ((p20 + 2.0f * p21 + p22) - (p00 + 2.0f * p01 + p02));
  const float gy = 0.25f * ((p02 + 2.0f * p12 + p22) - (p00 + 2.0f * p10 + p20));
  const float gxx = p21 - 2.0f * p11 + p01;
  const float gyy = p12 - 2.0f * p11 + p10;
  const float gxy = 0.25f * (p22 - p02 - p20 + p00);
  const float gmag = sqrt(gx * gx + gy * gy + 1.0e-6f);

  out_feat[25] = gx;
  out_feat[26] = gy;
  out_feat[27] = gxx;
  out_feat[28] = gyy;
  out_feat[29] = gxy;
  out_feat[30] = gmag;
  out_feat[31] = (mean - 0.5f) * 0.5f;
}

kernel void flow_pack_mxfp8_l2(constant NeuralFlowParams& params [[buffer(0)]],
                               MxFp8Tensor2D out_raw [[buffer(1)]],
                               texture2d<half, access::read> luma_l2 [[texture(0)]],
                               uint row [[thread_position_in_grid]]) {
  if (row >= params.l2_rows_padded) {
    return;
  }
  const uint total_l2 = params.l2_width * params.l2_height;
  float feat[32];
  float amax = 0.0f;
  if (row < total_l2) {
    const uint x = row % params.l2_width;
    const uint y = row / params.l2_width;
    extract_l2_feature_vector(luma_l2, params.l2_width, params.l2_height, x, y, feat);
    for (uint k = 0u; k < 32u; ++k) {
      amax = max(amax, fabs(feat[k]));
    }
  } else {
    for (uint k = 0u; k < 32u; ++k) {
      feat[k] = 0.0f;
    }
  }

  float inv_scale = 1.0f;
  const uchar exp_byte = compute_ue8m0_scale_exponent(amax, 256.0f, inv_scale);
  out_raw.set<tensor_plane_scales>(exp_byte, 0, int(row));

  for (uint g = 0u; g < 4u; ++g) {
    const uint k0 = g * 8u;
    vec<half, 8> chunk =
        vec<half, 8>(half(feat[k0 + 0u] * inv_scale), half(feat[k0 + 1u] * inv_scale),
                     half(feat[k0 + 2u] * inv_scale), half(feat[k0 + 3u] * inv_scale),
                     half(feat[k0 + 4u] * inv_scale), half(feat[k0 + 5u] * inv_scale),
                     half(feat[k0 + 6u] * inv_scale), half(feat[k0 + 7u] * inv_scale));
    const auto packed = pack<metal_fp8_e4m3_format>(chunk);
    out_raw.set<packed_metal_fp8_e4m3<8>>(packed, int(k0), int(row));
  }
}

kernel void flow_pack_mxfp4_l2(constant NeuralFlowParams& params [[buffer(0)]],
                               MxFp4Tensor2D out_raw [[buffer(1)]],
                               texture2d<half, access::read> luma_l2 [[texture(0)]],
                               uint row [[thread_position_in_grid]]) {
  if (row >= params.l2_rows_padded) {
    return;
  }
  const uint total_l2 = params.l2_width * params.l2_height;
  float feat[32];
  float amax = 0.0f;
  if (row < total_l2) {
    const uint x = row % params.l2_width;
    const uint y = row / params.l2_width;
    extract_l2_feature_vector(luma_l2, params.l2_width, params.l2_height, x, y, feat);
    for (uint k = 0u; k < 32u; ++k) {
      amax = max(amax, fabs(feat[k]));
    }
  } else {
    for (uint k = 0u; k < 32u; ++k) {
      feat[k] = 0.0f;
    }
  }

  float inv_scale = 1.0f;
  const uchar exp_byte = compute_ue8m0_scale_exponent(amax, 4.0f, inv_scale);
  out_raw.set<tensor_plane_scales>(exp_byte, 0, int(row));

  for (uint g = 0u; g < 4u; ++g) {
    const uint k0 = g * 8u;
    vec<half, 8> chunk =
        vec<half, 8>(half(feat[k0 + 0u] * inv_scale), half(feat[k0 + 1u] * inv_scale),
                     half(feat[k0 + 2u] * inv_scale), half(feat[k0 + 3u] * inv_scale),
                     half(feat[k0 + 4u] * inv_scale), half(feat[k0 + 5u] * inv_scale),
                     half(feat[k0 + 6u] * inv_scale), half(feat[k0 + 7u] * inv_scale));
    const auto packed = pack<metal_fp4_e2m1_format>(chunk);
    out_raw.set<packed_metal_fp4_e2m1<8>>(packed, int(k0), int(row));
  }
}

// =============================================================================
// 4. Apple M5/M6 Neural Accelerator Feature Projection (mpp::tensor_ops::matmul2d)
// =============================================================================

kernel void flow_neural_project_mxfp8(MxFp8Tensor2D raw_features [[buffer(0)]],
                                      MxFp8Tensor2D basis_weights [[buffer(1)]],
                                      HalfTensor2D out_descriptors [[buffer(2)]],
                                      uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      64, 32, 32,
      /*transpose_left=*/false,
      /*transpose_right=*/true,
      /*relaxed_precision=*/false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroups<4>> op;

  const int row_base = int(tgid.y) * 64;
  auto slice_a = raw_features.slice(0, row_base);
  auto slice_b = basis_weights.slice(0, 0);
  auto slice_c = out_descriptors.slice(0, row_base);
  op.run(slice_a, slice_b, slice_c);
}

kernel void flow_neural_project_mxfp4(MxFp4Tensor2D raw_features [[buffer(0)]],
                                      MxFp4Tensor2D basis_weights [[buffer(1)]],
                                      HalfTensor2D out_descriptors [[buffer(2)]],
                                      uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      64, 32, 32,
      /*transpose_left=*/false,
      /*transpose_right=*/true,
      /*relaxed_precision=*/false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroups<4>> op;

  const int row_base = int(tgid.y) * 64;
  auto slice_a = raw_features.slice(0, row_base);
  auto slice_b = basis_weights.slice(0, 0);
  auto slice_c = out_descriptors.slice(0, row_base);
  op.run(slice_a, slice_b, slice_c);
}
#endif  // XELLO_FLOW_HAS_MXFP_TENSORS

// =============================================================================
// 5. Level-2 Coarse-to-Fine Neural Descriptor Cost-Volume Matching
// =============================================================================

inline float descriptor_dist8(half4 c0, half4 c1, device const half4* prev_base, uint prev_row) {
  const uint off = prev_row * 8u;
  const float4 d0 = float4(c0 - prev_base[off + 0u]);
  const float4 d1 = float4(c1 - prev_base[off + 1u]);
  return dot(d0, d0) + dot(d1, d1);
}

inline float descriptor_dist16(half4 c0, half4 c1, half4 c2, half4 c3,
                               device const half4* prev_base, uint prev_row) {
  const uint off = prev_row * 8u;
  const float4 d0 = float4(c0 - prev_base[off + 0u]);
  const float4 d1 = float4(c1 - prev_base[off + 1u]);
  const float4 d2 = float4(c2 - prev_base[off + 2u]);
  const float4 d3 = float4(c3 - prev_base[off + 3u]);
  return dot(d0, d0) + dot(d1, d1) + dot(d2, d2) + dot(d3, d3);
}

kernel void flow_match_level2(constant NeuralFlowParams& params [[buffer(0)]],
                              device const NeuralFlowSceneCutResult* scene_cut [[buffer(1)]],
                              device const half4* curr_desc [[buffer(2)]],
                              device const half4* prev_desc [[buffer(3)]],
                              texture2d<half, access::write> out_flow_l2_raw [[texture(0)]],
                              uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= params.l2_width || gid.y >= params.l2_height) {
    return;
  }
  if (scene_cut->should_reset_history != 0u) {
    out_flow_l2_raw.write(half4(0.0h), gid);
    return;
  }

  const uint w = params.l2_width;
  const uint h = params.l2_height;
  const uint curr_row = gid.y * w + gid.x;
  const uint off = curr_row * 8u;
  const half4 c0 = curr_desc[off + 0u];
  const half4 c1 = curr_desc[off + 1u];
  const half4 c2 = curr_desc[off + 2u];
  const half4 c3 = curr_desc[off + 3u];

  // Zero-texture guard: flat patches stay at zero motion.
  const float energy = dot(float4(c0), float4(c0)) + dot(float4(c1), float4(c1)) +
                       dot(float4(c2), float4(c2)) + dot(float4(c3), float4(c3));
  if (energy < 1.0e-5f) {
    out_flow_l2_raw.write(half4(0.0h), gid);
    return;
  }

  const int ix = int(gid.x);
  const int iy = int(gid.y);
  const int iw = int(w);
  const int ih = int(h);

  // Stage A1: Dense stride-1 search over [-4..+4] at Level 2 (covers +/-16 px at Level 0 with
  // zero odd-offset aliasing!).
  int coarse_dx = 0;
  int coarse_dy = 0;
  float best_coarse = 1.0e30f;
  for (int dy = -4; dy <= 4; ++dy) {
    const int py = iy + dy;
    if (py < 0 || py >= ih) {
      continue;
    }
    const uint row_y = uint(py) * w;
    for (int dx = -4; dx <= 4; ++dx) {
      const int px = ix + dx;
      if (px < 0 || px >= iw) {
        continue;
      }
      const float reg = 1.0e-4f * float(dx * dx + dy * dy);
      const float cost = descriptor_dist8(c0, c1, prev_desc, row_y + uint(px)) + reg;
      if (cost < best_coarse) {
        best_coarse = cost;
        coarse_dx = dx;
        coarse_dy = dy;
      }
    }
  }

  // Stage A2: Outer stride-2 fast-motion ring over [-8..+8] outside [-4..+4] (covers +/-32 px).
  for (int dy = -8; dy <= 8; dy += 2) {
    const int py = iy + dy;
    if (py < 0 || py >= ih) {
      continue;
    }
    const uint row_y = uint(py) * w;
    for (int dx = -8; dx <= 8; dx += 2) {
      if (abs(dx) <= 4 && abs(dy) <= 4) {
        continue;
      }
      const int px = ix + dx;
      if (px < 0 || px >= iw) {
        continue;
      }
      const float reg = 1.0e-4f * float(dx * dx + dy * dy);
      const float cost = descriptor_dist8(c0, c1, prev_desc, row_y + uint(px)) + reg;
      if (cost < best_coarse) {
        best_coarse = cost;
        coarse_dx = dx;
        coarse_dy = dy;
      }
    }
  }

  // Stage B: Full 16-channel 3x3 stride-1 refinement around winning coarse offset.
  int best_dx = coarse_dx;
  int best_dy = coarse_dy;
  float best_fine = 1.0e30f;
  for (int oy = -1; oy <= 1; ++oy) {
    const int dy = coarse_dy + oy;
    const int py = iy + dy;
    if (py < 0 || py >= ih) {
      continue;
    }
    const uint row_y = uint(py) * w;
    for (int ox = -1; ox <= 1; ++ox) {
      const int dx = coarse_dx + ox;
      const int px = ix + dx;
      if (px < 0 || px >= iw) {
        continue;
      }
      const float reg = 2.0e-4f * float(dx * dx + dy * dy);
      const float cost = descriptor_dist16(c0, c1, c2, c3, prev_desc, row_y + uint(px)) + reg;
      if (cost < best_fine) {
        best_fine = cost;
        best_dx = dx;
        best_dy = dy;
      }
    }
  }

  // Sub-pixel 1D parabolic fit in X and Y around (best_dx, best_dy).
  float sub_x = 0.0f;
  float sub_y = 0.0f;
  const int cx = ix + best_dx;
  const int cy = iy + best_dy;
  if (cx > 0 && cx + 1 < iw) {
    const float c_l = descriptor_dist16(c0, c1, c2, c3, prev_desc, uint(cy) * w + uint(cx - 1));
    const float c_c = descriptor_dist16(c0, c1, c2, c3, prev_desc, uint(cy) * w + uint(cx));
    const float c_r = descriptor_dist16(c0, c1, c2, c3, prev_desc, uint(cy) * w + uint(cx + 1));
    const float denom = 2.0f * (c_l - 2.0f * c_c + c_r);
    if (denom > 1.0e-5f) {
      sub_x = clamp((c_l - c_r) / denom, -0.5f, 0.5f);
    }
  }
  if (cy > 0 && cy + 1 < ih) {
    const float c_u = descriptor_dist16(c0, c1, c2, c3, prev_desc, uint(cy - 1) * w + uint(cx));
    const float c_c = descriptor_dist16(c0, c1, c2, c3, prev_desc, uint(cy) * w + uint(cx));
    const float c_d = descriptor_dist16(c0, c1, c2, c3, prev_desc, uint(cy + 1) * w + uint(cx));
    const float denom = 2.0f * (c_u - 2.0f * c_c + c_d);
    if (denom > 1.0e-5f) {
      sub_y = clamp((c_u - c_d) / denom, -0.5f, 0.5f);
    }
  }

  const float max_l2 = params.max_motion_pixels * 0.25f;
  const float fx = clamp(float(best_dx) + sub_x, -max_l2, max_l2);
  const float fy = clamp(float(best_dy) + sub_y, -max_l2, max_l2);
  out_flow_l2_raw.write(half4(half(fx), half(fy), 0.0h, 1.0h), gid);
}

// =============================================================================
// 6. Level-2 3x3 Outlier-Rejecting Vector Median Filter
// =============================================================================

kernel void flow_median_level2(constant NeuralFlowParams& params [[buffer(0)]],
                               device const NeuralFlowSceneCutResult* scene_cut [[buffer(1)]],
                               texture2d<half, access::read> in_flow_l2 [[texture(0)]],
                               texture2d<half, access::write> out_flow_l2 [[texture(1)]],
                               uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= params.l2_width || gid.y >= params.l2_height) {
    return;
  }
  if (scene_cut->should_reset_history != 0u) {
    out_flow_l2.write(half4(0.0h), gid);
    return;
  }

  const int iw = int(params.l2_width);
  const int ih = int(params.l2_height);
  const int ix = int(gid.x);
  const int iy = int(gid.y);

  float vx[9];
  float vy[9];
  uint k = 0u;
  for (int dy = -1; dy <= 1; ++dy) {
    const uint sy = uint(clamp(iy + dy, 0, ih - 1));
    for (int dx = -1; dx <= 1; ++dx) {
      const uint sx = uint(clamp(ix + dx, 0, iw - 1));
      const half2 f = in_flow_l2.read(uint2(sx, sy)).rg;
      vx[k] = float(f.x);
      vy[k] = float(f.y);
      ++k;
    }
  }

  out_flow_l2.write(half4(half(median9(vx)), half(median9(vy)), 0.0h, 1.0h), gid);
}

// =============================================================================
// 7. Threadgroup-Tiled Inverse-Compositional Lucas-Kanade Refinement (L1 & L0)
// =============================================================================

kernel void flow_refine_level1(constant NeuralFlowParams& params [[buffer(0)]],
                               device const NeuralFlowSceneCutResult* scene_cut [[buffer(1)]],
                               texture2d<half, access::sample> curr_l1 [[texture(0)]],
                               texture2d<half, access::sample> prev_l1 [[texture(1)]],
                               texture2d<half, access::sample> coarse_flow_l2 [[texture(2)]],
                               texture2d<half, access::write> out_flow_l1 [[texture(3)]],
                               sampler lin_smp [[sampler(0)]],
                               uint2 gid [[thread_position_in_grid]],
                               uint2 lid [[thread_position_in_threadgroup]],
                               uint2 tgp [[threadgroup_position_in_grid]],
                               uint lidx [[thread_index_in_threadgroup]]) {
  threadgroup half tg_curr[20][20];

  const int iw = int(params.l1_width);
  const int ih = int(params.l1_height);
  const int2 tg_orig = int2(tgp * 16u) - int2(2, 2);

  for (uint idx = lidx; idx < 400u; idx += 256u) {
    const uint ly = idx / 20u;
    const uint lx = idx - ly * 20u;
    const int2 p = clamp(tg_orig + int2(int(lx), int(ly)), int2(0), int2(iw - 1, ih - 1));
    tg_curr[ly][lx] = curr_l1.read(uint2(p)).r;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (gid.x >= params.l1_width || gid.y >= params.l1_height) {
    return;
  }
  if (scene_cut->should_reset_history != 0u) {
    out_flow_l1.write(half4(0.0h), gid);
    return;
  }

  const float2 inv_dim = float2(1.0f / float(params.l1_width), 1.0f / float(params.l1_height));
  const float2 norm_uv = (float2(gid) + 0.5f) * inv_dim;
  float2 uv = float2(coarse_flow_l2.sample(lin_smp, norm_uv).rg) * 2.0f;

  // Precompute current-frame 3x3 patch values, central gradients, and Hessian from threadgroup
  // tile.
  const uint cx_l = lid.x + 2u;
  const uint cy_l = lid.y + 2u;
  float ic_p[9];
  float gx_p[9];
  float gy_p[9];
  float a11 = 1.0e-4f;
  float a12 = 0.0f;
  float a22 = 1.0e-4f;
  uint k = 0u;
  for (int oy = -1; oy <= 1; ++oy) {
    const uint ty = uint(int(cy_l) + oy);
    for (int ox = -1; ox <= 1; ++ox) {
      const uint tx = uint(int(cx_l) + ox);
      const float ic = float(tg_curr[ty][tx]);
      const float gx = 0.5f * (float(tg_curr[ty][tx + 1u]) - float(tg_curr[ty][tx - 1u]));
      const float gy = 0.5f * (float(tg_curr[ty + 1u][tx]) - float(tg_curr[ty - 1u][tx]));
      ic_p[k] = ic;
      gx_p[k] = gx;
      gy_p[k] = gy;
      a11 += gx * gx;
      a12 += gx * gy;
      a22 += gy * gy;
      ++k;
    }
  }

  const float det = a11 * a22 - a12 * a12;
  const float max_l1 = params.max_motion_pixels * 0.5f;
  if (det > 1.0e-7f) {
    const float inv_det = 1.0f / det;
    for (uint iter = 0u; iter < 2u; ++iter) {
      float b1 = 0.0f;
      float b2 = 0.0f;
      uint idx = 0u;
      for (int oy = -1; oy <= 1; ++oy) {
        const float py = float(int(gid.y) + oy) + uv.y + 0.5f;
        for (int ox = -1; ox <= 1; ++ox) {
          const float px = float(int(gid.x) + ox) + uv.x + 0.5f;
          const float ip = float(prev_l1.sample(lin_smp, float2(px, py) * inv_dim).r);
          const float r = ic_p[idx] - ip;
          b1 += gx_p[idx] * r;
          b2 += gy_p[idx] * r;
          ++idx;
        }
      }
      const float du = clamp((a22 * b1 - a12 * b2) * inv_det, -1.5f, 1.5f);
      const float dv = clamp((-a12 * b1 + a11 * b2) * inv_det, -1.5f, 1.5f);
      if (isfinite(du) && isfinite(dv)) {
        uv += float2(du, dv);
      }
    }
  }

  uv = clamp(uv, float2(-max_l1), float2(max_l1));
  out_flow_l1.write(half4(half(uv.x), half(uv.y), 0.0h, 1.0h), gid);
}

// =============================================================================
// 8. Level-0 Fine Refinement + Static HUD Protection / Reactive Mask (R8Unorm)
// =============================================================================

kernel void flow_refine_level0_reactive(
    constant NeuralFlowParams& params [[buffer(0)]],
    device const NeuralFlowSceneCutResult* scene_cut [[buffer(1)]],
    texture2d<half, access::sample> curr_l0 [[texture(0)]],
    texture2d<half, access::sample> prev_l0 [[texture(1)]],
    texture2d<half, access::sample> flow_l1 [[texture(2)]],
    texture2d<half, access::write> out_motion [[texture(3)]],
    texture2d<half, access::write> out_reactive [[texture(4)]], sampler lin_smp [[sampler(0)]],
    uint2 gid [[thread_position_in_grid]], uint2 lid [[thread_position_in_threadgroup]],
    uint2 tgp [[threadgroup_position_in_grid]], uint lidx [[thread_index_in_threadgroup]]) {
  threadgroup half tg_curr[20][20];
  threadgroup half tg_prev_s[18][18];

  const int iw = int(params.l0_width);
  const int ih = int(params.l0_height);
  const int2 tg_orig2 = int2(tgp * 16u) - int2(2, 2);
  const int2 tg_orig1 = int2(tgp * 16u) - int2(1, 1);

  for (uint idx = lidx; idx < 400u; idx += 256u) {
    const uint ly = idx / 20u;
    const uint lx = idx - ly * 20u;
    const int2 p = clamp(tg_orig2 + int2(int(lx), int(ly)), int2(0), int2(iw - 1, ih - 1));
    tg_curr[ly][lx] = curr_l0.read(uint2(p)).r;
  }
  for (uint idx = lidx; idx < 324u; idx += 256u) {
    const uint ly = idx / 18u;
    const uint lx = idx - ly * 18u;
    const int2 p = clamp(tg_orig1 + int2(int(lx), int(ly)), int2(0), int2(iw - 1, ih - 1));
    tg_prev_s[ly][lx] = prev_l0.read(uint2(p)).r;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (gid.x >= params.l0_width || gid.y >= params.l0_height) {
    return;
  }
  if (scene_cut->should_reset_history != 0u) {
    out_motion.write(half4(0.0h), gid);
    out_reactive.write(half4(1.0h, 0.0h, 0.0h, 1.0h), gid);
    return;
  }

  const float2 inv_dim = float2(1.0f / float(params.l0_width), 1.0f / float(params.l0_height));
  const float2 norm_uv = (float2(gid) + 0.5f) * inv_dim;
  float2 mv = float2(flow_l1.sample(lin_smp, norm_uv).rg) * 2.0f;

  // Build 3x3 current patch, gradients, Hessian, Sobel gradient, and static SAD from threadgroup.
  const uint cx2 = lid.x + 2u;
  const uint cy2 = lid.y + 2u;
  const uint cx1 = lid.x + 1u;
  const uint cy1 = lid.y + 1u;

  float p[9];
  float gx_p[9];
  float gy_p[9];
  float a11 = 1.0e-4f;
  float a12 = 0.0f;
  float a22 = 1.0e-4f;
  float sad_static = 0.0f;
  uint k = 0u;
  for (int oy = -1; oy <= 1; ++oy) {
    const uint ty2 = uint(int(cy2) + oy);
    const uint ty1 = uint(int(cy1) + oy);
    for (int ox = -1; ox <= 1; ++ox) {
      const uint tx2 = uint(int(cx2) + ox);
      const uint tx1 = uint(int(cx1) + ox);
      const float yc = float(tg_curr[ty2][tx2]);
      const float yp_s = float(tg_prev_s[ty1][tx1]);
      const float gx = 0.5f * (float(tg_curr[ty2][tx2 + 1u]) - float(tg_curr[ty2][tx2 - 1u]));
      const float gy = 0.5f * (float(tg_curr[ty2 + 1u][tx2]) - float(tg_curr[ty2 - 1u][tx2]));
      p[k] = yc;
      gx_p[k] = gx;
      gy_p[k] = gy;
      a11 += gx * gx;
      a12 += gx * gy;
      a22 += gy * gy;
      sad_static += fabs(yc - yp_s);
      ++k;
    }
  }
  sad_static *= (1.0f / 9.0f);

  // Single high-precision inverse-compositional LK step at L0 (L1 already converged to sub-pixel),
  // reusing the exact same 9 warped prev_l0 fetches for warped SAD (16x fewer texture fetches!).
  float r_p[9];
  float b1 = 0.0f;
  float b2 = 0.0f;
  uint idx = 0u;
  for (int oy = -1; oy <= 1; ++oy) {
    const float py = float(int(gid.y) + oy) + mv.y + 0.5f;
    for (int ox = -1; ox <= 1; ++ox) {
      const float px = float(int(gid.x) + ox) + mv.x + 0.5f;
      const float yp_w = float(prev_l0.sample(lin_smp, float2(px, py) * inv_dim).r);
      const float r = p[idx] - yp_w;
      r_p[idx] = r;
      b1 += gx_p[idx] * r;
      b2 += gy_p[idx] * r;
      ++idx;
    }
  }

  float du = 0.0f;
  float dv = 0.0f;
  const float det = a11 * a22 - a12 * a12;
  if (det > 1.0e-7f) {
    const float inv_det = 1.0f / det;
    const float cand_u = clamp((a22 * b1 - a12 * b2) * inv_det, -1.5f, 1.5f);
    const float cand_v = clamp((-a12 * b1 + a11 * b2) * inv_det, -1.5f, 1.5f);
    if (isfinite(cand_u) && isfinite(cand_v)) {
      du = cand_u;
      dv = cand_v;
      mv += float2(du, dv);
    }
  }
  mv = clamp(mv, float2(-params.max_motion_pixels), float2(params.max_motion_pixels));

  float sad_warped = 0.0f;
  for (uint i = 0u; i < 9u; ++i) {
    sad_warped += fabs(r_p[i] - (gx_p[i] * du + gy_p[i] * dv));
  }
  sad_warped *= (1.0f / 9.0f);

  const float sobel_x = 0.25f * ((p[2] + 2.0f * p[5] + p[8]) - (p[0] + 2.0f * p[3] + p[6]));
  const float sobel_y = 0.25f * ((p[6] + 2.0f * p[7] + p[8]) - (p[0] + 2.0f * p[1] + p[2]));
  const float grad_mag = sqrt(sobel_x * sobel_x + sobel_y * sobel_y);

  // Static HUD / overlay protection: high spatial gradient + low unwarped temporal delta,
  // plus static interior regions where zero-motion beats warped background flow.
  const float grad_score = smoothstep(params.hud_grad_low, params.hud_grad_high, grad_mag);
  const float static_score =
      1.0f - smoothstep(params.hud_static_low, params.hud_static_high, sad_static);
  const float hud_edge = grad_score * static_score;
  const float flow_mag = length(mv);
  const float hud_interior = static_score * smoothstep(0.015f, 0.065f, sad_warped - sad_static) *
                             smoothstep(0.35f, 1.0f, flow_mag);
  const float hud_mask = clamp(max(hud_edge, hud_interior), 0.0f, 1.0f);

  // Disocclusion / non-rigid alpha FX reactive signal when warped residual remains high.
  const float disocclusion = smoothstep(0.08f, 0.26f, sad_warped) * (1.0f - hud_mask);
  const float reactive = clamp(max(hud_mask, disocclusion), 0.0f, 1.0f);

  // Suppress spurious background flow bleed onto strongly detected static HUD overlays.
  if (hud_mask > 0.5f && flow_mag > 0.25f) {
    mv *= (1.0f - smoothstep(0.5f, 0.85f, hud_mask));
  }

  const float out_x = mv.x * params.motion_scale_x;
  const float out_y = mv.y * params.motion_scale_y;
  out_motion.write(half4(half(out_x), half(out_y), 0.0h, 1.0h), gid);
  out_reactive.write(half4(half(reactive), 0.0h, 0.0h, 1.0h), gid);
}
