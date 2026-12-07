// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace xello::gpu::shaders {
struct PresentBlitParams;
}  // namespace xello::gpu::shaders

namespace xello::gpu::metal4 {

class Metal4BarrierTracker;
class Metal4Context;

// =============================================================================
// MetalFX 4.1 & Presentation CVars
// =============================================================================

struct MetalFxCVarSettings {
  std::string upscaler = "spatial";  // "spatial" | "temporal" | "none"
  bool frame_interpolation = false;
  bool neural_optical_flow = false;
  bool hdr_edr = true;
  std::int64_t target_fps = 120;
};

// Registers Phase 8/Sprint 12 presentation & MetalFX CVars in CVarRegistry::Instance():
//   - gpu.upscaler            ("spatial" | "temporal" | "none", default "spatial")
//   - gpu.frame_interpolation (bool, default false)
//   - gpu.neural_optical_flow (bool, default false; opt-in Apple10+ M5/M6 neural flow)
//   - gpu.hdr_edr             (bool, default true)
//   - gpu.target_fps          (int64, default 120)
// Safe to call idempotently (including after CVarRegistry::ResetForTesting()).
void RegisterMetalFxCVars();

// Reads the current effective CVar settings (registering defaults if absent).
[[nodiscard]] MetalFxCVarSettings GetMetalFxCVarSettings();

// =============================================================================
// Pure C++23 MetalFX 4.1 Types & Descriptors (ZERO Metal / MetalFX / Obj-C Headers)
// =============================================================================

enum class UpscalerMode : std::uint8_t {
  kNone = 0U,
  kSpatial = 1U,
  kTemporal = 2U,
};

[[nodiscard]] UpscalerMode ParseUpscalerMode(std::string_view text) noexcept;

[[nodiscard]] constexpr std::string_view UpscalerModeName(UpscalerMode mode) noexcept {
  switch (mode) {
    case UpscalerMode::kNone:
      return "none";
    case UpscalerMode::kSpatial:
      return "spatial";
    case UpscalerMode::kTemporal:
      return "temporal";
  }
  return "spatial";
}

enum class SpatialColorProcessingMode : std::uint8_t {
  kPerceptual = 0U,
  kLinear = 1U,
  kHdr = 2U,
};

enum class PresentPixelFormat : std::uint8_t {
  kBgra8Unorm = 0U,
  kRgba8Unorm = 1U,
  kRgba16Float = 2U,
  kBgr10Xr = 3U,
  kBgra10Xr = 4U,
  kRgb10A2Unorm = 5U,
  kDepth32Float = 6U,
  kRg16Float = 7U,
  kR8Unorm = 8U,
  kR16Float = 9U,
};

enum class ToneMapMode : std::uint8_t {
  kSdrPassthrough = 0U,
  kSdrAces = 1U,
  kSdrReinhard = 2U,
  kEdrLinear = 3U,
};

struct SubrectOffset {
  std::uint32_t x = 0U;
  std::uint32_t y = 0U;

  [[nodiscard]] constexpr bool operator==(const SubrectOffset&) const noexcept = default;
};

struct SpatialScalerDesc {
  std::uint32_t input_width = 1280U;
  std::uint32_t input_height = 720U;
  std::uint32_t output_width = 3840U;
  std::uint32_t output_height = 2160U;
  PresentPixelFormat color_format = PresentPixelFormat::kRgba16Float;
  PresentPixelFormat output_format = PresentPixelFormat::kRgba16Float;
  SpatialColorProcessingMode color_processing_mode = SpatialColorProcessingMode::kHdr;

  [[nodiscard]] constexpr bool operator==(const SpatialScalerDesc&) const noexcept = default;
  [[nodiscard]] bool Validate(std::string* error_out = nullptr) const;
};

struct TemporalScalerDesc {
  std::uint32_t input_width = 1280U;
  std::uint32_t input_height = 720U;
  std::uint32_t output_width = 3840U;
  std::uint32_t output_height = 2160U;
  PresentPixelFormat color_format = PresentPixelFormat::kRgba16Float;
  PresentPixelFormat depth_format = PresentPixelFormat::kDepth32Float;
  PresentPixelFormat motion_format = PresentPixelFormat::kRg16Float;
  PresentPixelFormat output_format = PresentPixelFormat::kRgba16Float;
  PresentPixelFormat reactive_mask_format = PresentPixelFormat::kR8Unorm;
  bool auto_exposure_enabled = true;
  bool requires_synchronous_initialization = false;
  bool input_content_properties_enabled = true;
  float input_content_min_scale = 1.0F;
  float input_content_max_scale = 3.0F;
  bool output_resolution_motion_vectors_enabled = false;
  bool jittered_motion_vectors_enabled = false;
  bool reactive_mask_enabled = false;

  [[nodiscard]] constexpr bool operator==(const TemporalScalerDesc&) const noexcept = default;
  [[nodiscard]] bool Validate(std::string* error_out = nullptr) const;
};

struct TemporalFrameParams {
  std::uint32_t input_content_width = 0U;   // 0 -> desc.input_width
  std::uint32_t input_content_height = 0U;  // 0 -> desc.input_height

  // Metal 4.1 subrectangle offsets (zero-copy dynamic resolution & cropped atlas sampling).
  SubrectOffset color_offset{};
  SubrectOffset depth_offset{};
  SubrectOffset motion_offset{};
  SubrectOffset reactive_mask_offset{};
  SubrectOffset output_offset{};

  // Optional explicit texture bounds for CPU-side subrectangle validation (0 -> match desc dims).
  std::uint32_t color_texture_width = 0U;
  std::uint32_t color_texture_height = 0U;
  std::uint32_t depth_texture_width = 0U;
  std::uint32_t depth_texture_height = 0U;
  std::uint32_t motion_texture_width = 0U;
  std::uint32_t motion_texture_height = 0U;
  std::uint32_t reactive_mask_texture_width = 0U;
  std::uint32_t reactive_mask_texture_height = 0U;
  std::uint32_t output_texture_width = 0U;
  std::uint32_t output_texture_height = 0U;

  float jitter_offset_x = 0.0F;
  float jitter_offset_y = 0.0F;
  float motion_vector_scale_x = 1.0F;
  float motion_vector_scale_y = 1.0F;
  float pre_exposure = 1.0F;
  bool depth_reversed = true;
  bool reset = false;

  [[nodiscard]] bool ValidateAgainst(const TemporalScalerDesc& desc,
                                     std::string* error_out = nullptr) const;
};

struct FrameInterpolatorDesc {
  std::uint32_t input_width = 1280U;
  std::uint32_t input_height = 720U;
  std::uint32_t output_width = 1280U;
  std::uint32_t output_height = 720U;
  PresentPixelFormat color_format = PresentPixelFormat::kRgba16Float;
  PresentPixelFormat output_format = PresentPixelFormat::kRgba16Float;
  PresentPixelFormat depth_format = PresentPixelFormat::kDepth32Float;
  PresentPixelFormat motion_format = PresentPixelFormat::kRg16Float;
  PresentPixelFormat ui_texture_format = PresentPixelFormat::kRgba8Unorm;
  bool enable_ui_texture = false;
  bool distortion_texture_enabled = false;
  // Metal 4.1 default in Xello: NO (interpolator manages previous color internally).
  bool requires_prev_color_texture = false;
  bool attach_temporal_scaler = false;

  [[nodiscard]] constexpr bool operator==(const FrameInterpolatorDesc&) const noexcept = default;
  [[nodiscard]] bool Validate(std::string* error_out = nullptr) const;
};

struct FrameInterpolatorParams {
  std::uint32_t content_width = 0U;   // 0 -> desc.input_width
  std::uint32_t content_height = 0U;  // 0 -> desc.input_height

  // Metal 4.1 subrectangle offsets.
  SubrectOffset depth_offset{};
  SubrectOffset motion_offset{};
  SubrectOffset output_offset{};
  SubrectOffset distortion_offset{};
  std::uint32_t distortion_width = 0U;   // 0 -> content_width
  std::uint32_t distortion_height = 0U;  // 0 -> content_height

  // Optional explicit backing texture dimensions for subrectangle bounds validation.
  std::uint32_t depth_texture_width = 0U;
  std::uint32_t depth_texture_height = 0U;
  std::uint32_t motion_texture_width = 0U;
  std::uint32_t motion_texture_height = 0U;
  std::uint32_t output_texture_width = 0U;
  std::uint32_t output_texture_height = 0U;

  float motion_vector_scale_x = 1.0F;
  float motion_vector_scale_y = 1.0F;
  float delta_time_s = 1.0F / 30.0F;
  float near_plane = 0.1F;
  float far_plane = 1000.0F;
  float field_of_view_deg = 60.0F;
  float aspect_ratio = 16.0F / 9.0F;

  // Column-major 4x4 camera transforms for Metal 4.1 camera-only depth reprojection.
  // Identity pair indicates "not supplied".
  std::array<float, 16U> world_to_view_matrix = {
      1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F,
      0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F,
  };
  std::array<float, 16U> view_to_clip_matrix = {
      1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F,
      0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F,
  };

  float jitter_offset_x = 0.0F;
  float jitter_offset_y = 0.0F;
  bool ui_texture_composited = false;
  bool should_reset_history = false;
  bool depth_reversed = true;

  [[nodiscard]] bool ValidateAgainst(const FrameInterpolatorDesc& desc,
                                     std::string* error_out = nullptr) const;
};

struct MetalFxCapabilities {
  bool has_device = false;
  bool supports_spatial_mtl4fx = false;
  bool supports_temporal_mtl4fx = false;
  bool supports_frame_interpolator_mtl4fx = false;
  bool supports_apple10 = false;
  bool supports_apple11 = false;
  bool supports_neural_accelerators = false;
  bool supports_fp8_fp4_tensors = false;
  float temporal_min_scale = 1.0F;
  float temporal_max_scale = 3.0F;
  std::string frame_interpolation_caveat;
};

// Strictly off-default-path M5/M6 Apple10+ Neural Accelerator FP8/FP4 optical-flow research probe.
struct NeuralOpticalFlowResearchProbe {
  bool hardware_supported = false;
  bool enabled = false;
  bool fp8_e4m3_descriptor_valid = false;
  bool fp4_e2m1_descriptor_valid = false;
  bool ue8m0_scales_plane_configured = false;
  std::uint32_t block_factor = 32U;
  std::string status_summary;
};

struct MetalFxPresenterConfig {
  UpscalerMode upscaler_mode = UpscalerMode::kSpatial;
  SpatialColorProcessingMode spatial_color_mode = SpatialColorProcessingMode::kHdr;
  bool enable_frame_interpolation = false;
  bool enable_neural_optical_flow = false;
  bool enable_hdr_edr = true;
  ToneMapMode sdr_tone_map = ToneMapMode::kSdrAces;
  // Strictly false on default critical path.
  bool enable_neural_optical_flow_research = false;
};

struct MetalFxPresenterStats {
  std::uint64_t spatial_passes_encoded = 0U;
  std::uint64_t temporal_passes_encoded = 0U;
  std::uint64_t interpolation_passes_encoded = 0U;
  std::uint64_t optical_flow_passes_encoded = 0U;
  std::uint64_t present_blits_encoded = 0U;
  std::uint64_t scaler_recreations = 0U;
  double last_spatial_gpu_ms = 0.0;
  double last_temporal_gpu_ms = 0.0;
  double last_interpolation_gpu_ms = 0.0;
  double last_optical_flow_gpu_ms = 0.0;
};

struct SpatialBenchmarkResult {
  bool ok = false;
  std::uint32_t input_width = 1280U;
  std::uint32_t input_height = 720U;
  std::uint32_t output_width = 3840U;
  std::uint32_t output_height = 2160U;
  std::uint32_t iterations = 0U;
  double median_gpu_ms = 0.0;
  double min_gpu_ms = 0.0;
  double p95_gpu_ms = 0.0;
  double mean_gpu_ms = 0.0;
  bool meets_kpi = false;  // < 1.2 ms KPI on Apple M6
  std::string error_message;
};

struct MetalFxVerifyResult {
  bool ok = false;
  std::uint32_t output_width = 0U;
  std::uint32_t output_height = 0U;
  float sample_center_r = 0.0F;
  float sample_center_g = 0.0F;
  float sample_center_b = 0.0F;
  float sample_center_a = 0.0F;
  float peak_luminance = 0.0F;
  double gpu_ms = 0.0;
  std::string error_message;
};

// Pure Metal 4.1 MetalFX presenter owning MTL4Compiler-built MTL4FXSpatialScaler,
// MTL4FXTemporalScaler, MTL4FXFrameInterpolator, and present_edr render pipelines.
// Pure C++23 PIMPL header: zero Metal/MetalFX/Obj-C types leak to C++ callers.
class MetalFxPresenter {
 public:
  static constexpr double k_spatial_720p_to_4k_kpi_ms = 1.2;

  struct Impl;

  MetalFxPresenter();
  ~MetalFxPresenter();

  MetalFxPresenter(const MetalFxPresenter&) = delete;
  MetalFxPresenter& operator=(const MetalFxPresenter&) = delete;
  MetalFxPresenter(MetalFxPresenter&&) = delete;
  MetalFxPresenter& operator=(MetalFxPresenter&&) = delete;

  [[nodiscard]] bool Initialize(Metal4Context* context, const MetalFxPresenterConfig& config = {});
  void Shutdown();

  [[nodiscard]] bool IsInitialized() const noexcept;
  [[nodiscard]] const MetalFxCapabilities& Capabilities() const noexcept;
  [[nodiscard]] MetalFxPresenterConfig Config() const noexcept;
  void SetConfig(const MetalFxPresenterConfig& config);
  [[nodiscard]] MetalFxPresenterStats Stats() const noexcept;
  void ResetStats() noexcept;
  void RecordOpticalFlowPass(double gpu_ms = 0.0) noexcept;

  // Runtime-detected M5/M6 Apple10+ Neural Accelerator support.
  [[nodiscard]] bool supports_neural_accelerators() const noexcept;

  // User-facing caveat string for opt-in frame interpolation UI settings.
  [[nodiscard]] static constexpr std::string_view FrameInterpolationCaveat() noexcept {
    return "MetalFX Frame Interpolation is opt-in (30 -> 60/120 Hz) using camera-only depth "
           "reprojection when per-object motion vectors are unavailable; fast-moving foreground "
           "objects and static HUD elements may exhibit minor warping.";
  }

  // Probes Apple10+ (M5/M6) FP8 (E4M3) / FP4 (E2M1) + UE8M0 block-scale MTLTensor optical-flow
  // research capability strictly off the default critical path.
  [[nodiscard]] NeuralOpticalFlowResearchProbe ProbeNeuralOpticalFlowResearch(
      bool enable_prototype = false) const;

  // Builds or reuses MTL4Compiler-compiled MetalFX 4.1 scalers.
  // Spatial scalers are cached per SpatialScalerDesc (pixel format / dimensions / color mode) so
  // alternating RGBA8Unorm readback and RGBA16Float EDR passes never thrash scaler allocations.
  [[nodiscard]] bool EnsureSpatialScaler(const SpatialScalerDesc& desc,
                                         std::string* error_out = nullptr);
  [[nodiscard]] std::size_t SpatialScalerCacheSize() const noexcept;
  [[nodiscard]] bool EnsureTemporalScaler(const TemporalScalerDesc& desc,
                                          std::string* error_out = nullptr);
  [[nodiscard]] bool EnsureFrameInterpolator(const FrameInterpolatorDesc& desc,
                                             std::string* error_out = nullptr);

  // Encodes inline into an active MTL4CommandBuffer via encodeToCommandBuffer:.
  // Opaque void* handles correspond to bridged id<MTL4CommandBuffer> and id<MTLTexture>.
  [[nodiscard]] bool EncodeSpatialUpscale(void* mtl4_command_buffer, void* src_color_texture,
                                          void* dst_output_texture,
                                          std::uint32_t input_content_width = 0U,
                                          std::uint32_t input_content_height = 0U,
                                          Metal4BarrierTracker* barrier_tracker = nullptr,
                                          std::string* error_out = nullptr);

  [[nodiscard]] bool EncodeTemporalUpscale(void* mtl4_command_buffer, void* src_color_texture,
                                           void* src_depth_texture, void* src_motion_texture,
                                           void* src_reactive_mask_texture,
                                           void* dst_output_texture,
                                           const TemporalFrameParams& params,
                                           Metal4BarrierTracker* barrier_tracker = nullptr,
                                           std::string* error_out = nullptr);

  [[nodiscard]] bool EncodeFrameInterpolation(
      void* mtl4_command_buffer, void* src_color_texture, void* prev_color_texture_nullable,
      void* src_depth_texture, void* src_motion_texture, void* src_ui_texture_nullable,
      void* src_distortion_texture_nullable, void* dst_output_texture,
      const FrameInterpolatorParams& params, Metal4BarrierTracker* barrier_tracker = nullptr,
      std::string* error_out = nullptr);

  // Encodes native EDR/HDR or SDR tone-mapped full-screen presentation blit into dst_color_texture.
  [[nodiscard]] bool EncodePresentBlit(void* mtl4_command_buffer, void* src_color_texture,
                                       void* dst_color_texture, PresentPixelFormat dst_format,
                                       const shaders::PresentBlitParams& params,
                                       Metal4BarrierTracker* barrier_tracker = nullptr,
                                       std::string* error_out = nullptr);

  // Self-contained live Metal 4.1 verification & KPI benchmark helpers (xello-tests / xello-cli).
  [[nodiscard]] SpatialBenchmarkResult BenchmarkSpatial720pTo4KMs(
      std::uint32_t warmup_iterations = 3U, std::uint32_t timed_iterations = 15U,
      SpatialColorProcessingMode color_mode = SpatialColorProcessingMode::kHdr);

  [[nodiscard]] MetalFxVerifyResult VerifySpatialUpscale(
      std::uint32_t input_width = 1152U, std::uint32_t input_height = 640U,
      std::uint32_t output_width = 3840U, std::uint32_t output_height = 2160U,
      SpatialColorProcessingMode color_mode = SpatialColorProcessingMode::kHdr);

  [[nodiscard]] MetalFxVerifyResult VerifyTemporalUpscale(const TemporalScalerDesc& desc,
                                                          const TemporalFrameParams& params);

  [[nodiscard]] MetalFxVerifyResult VerifyFrameInterpolation(const FrameInterpolatorDesc& desc,
                                                             const FrameInterpolatorParams& params);

  // Verifies native EDR/HDR presentation shader (`present_edr_vertex`/`present_edr_fragment`)
  // preserves peak linear HDR values > 1.0 in RGBA16Float output (optionally testing Xenos 7e3).
  [[nodiscard]] MetalFxVerifyResult VerifyEdrPresentBlit(float peak_input_value = 3.5F,
                                                         float edr_headroom = 4.0F,
                                                         bool test_7e3_decode = false);

  // Internal PIMPL accessor for sibling Obj-C++23 translation units in src/gpu/metal4/.
  [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }
  [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }

 private:
  std::unique_ptr<Impl> impl_;
};

[[nodiscard]] MetalFxCapabilities ProbeMetalFxCapabilities() noexcept;

}  // namespace xello::gpu::metal4
