// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

namespace xello::gpu::metal4 {

class Metal4BarrierTracker;
class Metal4Context;

// =============================================================================
// Pure C++23 Opt-In Apple M5/M6 (Apple10+) Neural Optical Flow Types
// (ZERO Metal / MetalFX / Objective-C Headers Exposed)
// =============================================================================

enum class NeuralFlowPrecision : std::uint8_t {
  kMxFp8 = 0U,  // Multi-plane MTLTensorDataTypeMetalFloat8E4M3 + UE8M0 block-32 scales
  kMxFp4 = 1U,  // Multi-plane MTLTensorDataTypeMetalFloat4E2M1 + UE8M0 block-32 scales
};

[[nodiscard]] constexpr std::string_view NeuralFlowPrecisionName(
    NeuralFlowPrecision precision) noexcept {
  switch (precision) {
    case NeuralFlowPrecision::kMxFp8:
      return "mxfp8";
    case NeuralFlowPrecision::kMxFp4:
      return "mxfp4";
  }
  return "mxfp8";
}

struct NeuralOpticalFlowConfig {
  NeuralFlowPrecision precision = NeuralFlowPrecision::kMxFp8;
  // Matches MTLFXFrameInterpolator / MTLFXTemporalScaler pixel-space convention (scale = 1.0).
  float motion_scale_x = 1.0F;
  float motion_scale_y = 1.0F;
  float max_motion_pixels = 32.0F;
  // L1 luma histogram distance threshold in [0, 2] triggering hard scene-cut history reset.
  float scene_cut_threshold = 0.42F;
  // Static HUD protection / reactive mask thresholds (high spatial gradient + low temporal delta).
  float hud_grad_low = 0.05F;
  float hud_grad_high = 0.16F;
  float hud_static_low = 0.006F;
  float hud_static_high = 0.028F;
  // Deterministic test hook to exercise clean zero-cost Apple9 (M3/M4) bypass on M5/M6 hosts.
  bool force_disable_neural_accelerators = false;
};

struct NeuralOpticalFlowStats {
  std::uint64_t passes_encoded = 0U;
  std::uint64_t scene_cuts_detected = 0U;
  std::uint64_t resolution_reallocations = 0U;
  std::uint64_t bypassed_apple9_calls = 0U;
  std::uint64_t ml_encoder_dispatches = 0U;
  double last_gpu_ms = 0.0;
  float last_scene_cut_l1_delta = 0.0F;
  bool last_should_reset_history = true;
  std::uint32_t allocated_width = 0U;
  std::uint32_t allocated_height = 0U;
  NeuralFlowPrecision active_precision = NeuralFlowPrecision::kMxFp8;
};

struct NeuralOpticalFlowSceneCutStatus {
  float l1_delta = 0.0F;
  bool should_reset_history = true;
  std::uint32_t total_pixels = 0U;
};

struct NeuralOpticalFlowEncodeResult {
  bool ok = false;
  bool bypassed = false;
  bool should_reset_history = true;
  // Non-owning opaque bridged id<MTLTexture> handles (RG16Float motion, R8Unorm reactive mask).
  void* motion_texture = nullptr;
  void* reactive_mask_texture = nullptr;
  std::string error_message;
};

// Capability probe for the optional MTL4MachineLearningCommandEncoder +
// MTL4MachineLearningPipelineState path (single-plane 64 B aligned strides[1] tensors + private
// intermediates MTLHeap for optional future .mtlpackage models).
struct MlEncoderCapabilityProbe {
  bool has_device = false;
  bool supports_apple10 = false;
  bool ml_command_encoder_available = false;
  bool ml_tensor_64b_stride_valid = false;
  bool intermediates_heap_allocatable = false;
  bool optional_package_loaded = false;
  std::size_t intermediates_heap_size = 0U;
  std::string status_summary;
};

// Clean-room BSD-3-Clause 3-level coarse-to-fine MXFP8/MXFP4 Neural Optical Flow estimator
// executing inline on an active MTL4CommandBuffer via MTL4ComputeCommandEncoder +
// mpp::tensor_ops::matmul2d (with optional MTL4MachineLearningCommandEncoder .mtlpackage path).
// Runtime-gated strictly on MTLGPUFamilyApple10+ (M5/M6) with zero-cost bypass on Apple9 (M3/M4).
// Pre-allocates all pyramid textures, multi-plane MTLTensors, and residency sets on resolution
// change (0 warm per-frame heap or Obj-C allocations; retired via DeferredRetirementQueue).
class NeuralOpticalFlowEstimator {
 public:
  struct Impl;

  NeuralOpticalFlowEstimator();
  ~NeuralOpticalFlowEstimator();

  NeuralOpticalFlowEstimator(const NeuralOpticalFlowEstimator&) = delete;
  NeuralOpticalFlowEstimator& operator=(const NeuralOpticalFlowEstimator&) = delete;
  NeuralOpticalFlowEstimator(NeuralOpticalFlowEstimator&&) = delete;
  NeuralOpticalFlowEstimator& operator=(NeuralOpticalFlowEstimator&&) = delete;

  [[nodiscard]] bool Initialize(Metal4Context* context, const NeuralOpticalFlowConfig& config = {});
  void Shutdown();

  [[nodiscard]] bool IsInitialized() const noexcept;
  [[nodiscard]] bool IsHardwareSupported() const noexcept;
  [[nodiscard]] bool IsActive() const noexcept;

  [[nodiscard]] NeuralOpticalFlowConfig Config() const noexcept;
  void SetConfig(const NeuralOpticalFlowConfig& config);
  [[nodiscard]] NeuralOpticalFlowStats Stats() const noexcept;
  void ResetStats() noexcept;

  // Marks temporal history invalid (e.g. on pause/resume, title switch, or resize) so the next
  // Encode() cleanly resets motion & reactive mask without tearing down pre-allocated resources.
  void ResetHistory() noexcept;

  // Pre-allocates or resizes all 3-level pyramid textures, multi-plane MXFP8/MXFP4 MTLTensors,
  // RG16Float motion vector texture, R8Unorm reactive mask texture, and MTLResidencySet entries.
  // No-op when dimensions match existing allocation (0 steady-state allocations).
  [[nodiscard]] bool EnsureResources(std::uint32_t width, std::uint32_t height,
                                     std::string* error_out = nullptr);

  // Encodes the full 3-level MXFP8/MXFP4 optical flow + scene-cut + HUD reactive mask pipeline
  // inline into `mtl4_command_buffer` (opaque bridged id<MTL4CommandBuffer>) for `curr_color_tex`
  // (opaque bridged id<MTLTexture>). On Apple9 or when `force_disable_neural_accelerators` is set,
  // returns cleanly with `result.ok == true && result.bypassed == true` and zero GPU work.
  [[nodiscard]] NeuralOpticalFlowEncodeResult Encode(
      void* mtl4_command_buffer, void* curr_color_texture, bool force_reset_history = false,
      Metal4BarrierTracker* barrier_tracker = nullptr);

  // Reads the most recently written GPU scene-cut status from the shared ring buffer (call after
  // the corresponding command buffer fence has completed for exact synchronous readback, or lock-
  // free on the next frame for zero-stall 1-frame pipelined history reset).
  [[nodiscard]] NeuralOpticalFlowSceneCutStatus ReadLastSceneCutStatus() const noexcept;

  // Updates last observed GPU duration (ms) from MTL4CommitFeedback / telemetry timers.
  void RecordCompletedGpuTimeMs(double gpu_ms) noexcept;

  // Non-owning opaque bridged id<MTLTexture> accessors for the pre-allocated output targets.
  [[nodiscard]] void* MotionTextureHandle() const noexcept;
  [[nodiscard]] void* ReactiveMaskTextureHandle() const noexcept;

  // Optional future .mtlpackage ML model path using MTL4MachineLearningCommandEncoder +
  // MTL4MachineLearningPipelineState (intermediatesHeapSize MTLHeap + single-plane 64 B aligned
  // strides[1] MTLTensorUsageMachineLearning tensors).
  [[nodiscard]] bool LoadOptionalMlPackage(const std::filesystem::path& mtlpackage_path,
                                           std::string_view function_name = "main",
                                           std::string* error_out = nullptr);
  void UnloadOptionalMlPackage();
  [[nodiscard]] bool HasLoadedMlPackage() const noexcept;

  // Probes live MTL4MachineLearningCommandEncoder availability, 64 B stride-aligned single-plane
  // MTLTensorUsageMachineLearning creation, and private intermediates MTLHeap allocation.
  [[nodiscard]] MlEncoderCapabilityProbe ProbeMlEncoderCapabilities() const;

  // Test-only helper: commits an ended MTL4CommandBuffer (opaque bridged id<MTL4CommandBuffer>) on
  // `context`'s MTL4CommandQueue, waits on MTL4CommitFeedback + fence, and returns GPU time (ms).
  [[nodiscard]] static bool CommitAndTimeCommandBufferForTesting(Metal4Context* context,
                                                                 void* mtl4_command_buffer,
                                                                 double* out_gpu_ms);

  // Internal PIMPL accessor for sibling Obj-C++23 translation units in src/gpu/metal4/.
  [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }
  [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }

 private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace xello::gpu::metal4
