// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/gpu/common/command_processor.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/gpu/metal4/display_link.h"
#include "xello/gpu/metal4/edram_manager.h"
#include "xello/gpu/metal4/edram_rov.h"
#include "xello/gpu/metal4/mesh_pipeline.h"
#include "xello/gpu/metal4/metal4_barrier_tracker.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/gpu/metal4/metalfx_presenter.h"
#include "xello/gpu/metal4/neural_optical_flow.h"
#include "xello/gpu/metal4/pipeline_cache.h"
#include "xello/gpu/metal4/texture_cache.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace xello::gpu::metal4 {

// Encodes a MemExportStreamDesc into a 4-dword Xenos GPU_MEMEXPORT_STREAM_CONSTANT suitable for
// guest float4 shader constant slots c[k] (0x4B000000 index base in word 0, tag 1 in word 1).
[[nodiscard]] std::array<std::uint32_t, 4U> PackXenosGpuMemExportConstant(
    const ucode::MemExportStreamDesc& desc, std::uint32_t base_elem_index = 0U) noexcept;

// Decodes either a Xenos GPU_MEMEXPORT_STREAM_CONSTANT (0x4B000000 + tag 1) or a pre-packed
// XelloFetchConstantsLayout::memexport_streams entry into the canonical 4-dword shader layout.
[[nodiscard]] std::array<std::uint32_t, 4U> DecodeXenosMemExportStreamConstant(
    const std::array<std::uint32_t, 4U>& raw_const) noexcept;

// Pure C++23 inspection result for Metal 4.1 read-only RGB8*/RGB16*/RGB32* texture-buffer vfetch.
struct RgbVFetchFormatInfo {
  std::uint32_t mtl_pixel_format = 0U;
  std::uint32_t element_bytes = 0U;

  [[nodiscard]] constexpr bool operator==(const RgbVFetchFormatInfo&) const noexcept = default;
};

[[nodiscard]] RgbVFetchFormatInfo InspectRgbVFetchFormat(
    const ucode::RgbVFetchBinding& binding) noexcept;

// Remapping mode for Xbox 360 XDK D3DDevice::Clear 4x-MSAA half-pitch screen-space kRectangleList
// draws onto their underlying 1x MSAA (80x16 px/tile) or 2x MSAA (80x8 px/tile) render targets.
enum class FastClearRemapMode : std::uint8_t {
  kNone = 0U,
  kTo1x = 1U,  // 4x MSAA (W/2) x (H/2) rect clearing 1x MSAA W x H -> remap to 1x (2x X, 2x Y)
  kTo2x = 2U,  // 4x MSAA (W/2) x H     rect clearing 2x MSAA W x H -> remap to 2x (2x X, 1x Y)
};

[[nodiscard]] FastClearRemapMode DetectXenos4xMsaaFastClear(
    const DrawCallInfo& info, const RegisterFile& regs, std::uint32_t rt_width,
    std::uint32_t rt_height, const xello::memory::Memory* memory = nullptr,
    const EdramTileTracker* tile_tracker = nullptr, std::uint32_t vfetch0_stride_dwords = 0U,
    std::uint32_t vfetch0_offset_dwords = 0U) noexcept;

// Classification of draws that unconditionally overwrite 100% of every pixel in an active eDRAM
// surface (`[0..vp_w) x [0..eff_edram_h)`), allowing stale prior-pass tiles to be released cleanly
// without spurious Tier-B ROV escalations while preserving partial/blended/aliased passes.
enum class FullSurfaceOverwriteKind : std::uint8_t {
  kNone = 0U,
  kScreenSpaceClear = 1U,        // 4x-MSAA remapped or 1x/2x-MSAA full-surface kRectangleList clear
  kOpaqueFullscreenPostFx = 2U,  // Fullscreen opaque post-FX quad/triangle overwrite (no Z/S/blend)
};

[[nodiscard]] FullSurfaceOverwriteKind DetectXenosFullSurfaceOverwrite(
    const DrawCallInfo* info, const RegisterFile& regs, std::uint32_t rt_width,
    std::uint32_t rt_height, MsaaSamples eff_msaa, std::uint32_t eff_pitch_px,
    std::uint32_t eff_edram_h, FastClearRemapMode fast_clear_remap, bool ps_uses_kill,
    const xello::memory::Memory* memory = nullptr, std::uint32_t vfetch_slot = 0U,
    std::uint32_t vfetch_stride_dwords = 0U, std::uint32_t vfetch_offset_dwords = 0U) noexcept;

// P0-6: 3-Mode Zero-Copy Apple Silicon UMA GPU-to-CPU readback policy (`gpu.readback_mode`).
enum class ReadbackMode : std::uint8_t {
  kAuto = 0U,  // Resolve per-TitleID profile (defaults to kFast zero-stall UMA resolve)
  kNone = 1U,  // Skip CPU-visible guest RAM resolve sync (fastest when title never reads back)
  kFast =
      2U,  // Resolve straight into shared guestRAMBuffer with 0 CPU stall (async MTLSharedEvent)
  kFull = 3U,  // Resolve into shared guestRAMBuffer + await MTLSharedEvent immediately
};

// Registers CVar `gpu.readback_mode` (default "auto") in CVarRegistry::Instance() (idempotent).
void RegisterReadbackModeCVar();

// D3D9-GAP-03: Registers CVar `gpu.half_pixel_offset` (default true) controlling D3D9 (0,0) ->
// Metal (0.5,0.5) half-pixel alignment when PA_SU_VTX_CNTL::pix_center == 0 (idempotent).
void RegisterHalfPixelOffsetCVar();
[[nodiscard]] bool GetConfiguredHalfPixelOffset() noexcept;

// Registers CVar `gpu.resolution_scale` (default 1, clamped 1..3) idempotently.
void RegisterResolutionScaleCVar();
[[nodiscard]] std::uint32_t GetConfiguredResolutionScale() noexcept;

[[nodiscard]] ReadbackMode ParseReadbackMode(std::string_view value) noexcept;
[[nodiscard]] std::string_view ReadbackModeName(ReadbackMode mode) noexcept;
[[nodiscard]] ReadbackMode GetConfiguredReadbackMode() noexcept;

// Resolves ReadbackMode::kAuto into a concrete baseline execution mode (100% title-agnostic kFast
// zero-stall UMA; under kAuto, OnResolve additionally retires small <= 512x320 non-depth color
// resolves synchronously via MTLSharedEvent for immediate CPU readback visibility).
[[nodiscard]] ReadbackMode ResolveEffectiveReadbackMode(ReadbackMode configured,
                                                        std::uint32_t title_id = 0U) noexcept;

// Configuration for Metal4GraphicsSystem.
struct Metal4GraphicsConfig {
  std::uint32_t default_width = 1280U;
  std::uint32_t default_height = 720U;
  bool enable_vblank_thread = true;
  std::uint32_t vblank_interval_us = default_vblank_interval_us;
  bool start_command_processor_thread = true;
  bool enable_mmio_hooks = true;
  bool enable_async_specialization = true;
  bool enable_readback_capture = true;
  bool enable_rgb_vfetch_texture_buffers = true;
  bool enable_tier_b_rov = true;
  bool enable_mesh_pipelines = true;
  ReadbackMode readback_mode = ReadbackMode::kAuto;
  EdramManagerConfig edram_config{};
  EdramRovConfig edram_rov_config{};
  MeshPipelineManagerConfig mesh_pipeline_config{};
  TextureCacheConfig texture_cache_config{};
  MetalFxPresenterConfig metalfx_config{};
  DisplayLinkConfig display_link_config{};
  DisplayLayerConfig display_layer_config{};
  std::uint32_t title_id = 0U;
  std::filesystem::path shader_cache_dir;
  std::optional<std::uint64_t> capture_frame;
  std::filesystem::path capture_output_path;
  // Optional override for Metal4ContextConfig::constant_ring_bytes (0 = use 64 MiB default).
  std::size_t constant_ring_bytes = 0U;
};

// Host display presentation callback invoked upon frame completion (e.g., Phase 8 SwiftUI view).
using FramePresentCallback =
    std::function<void(std::uint32_t width, std::uint32_t height, std::uint64_t swap_count)>;

struct Metal4GraphicsStats {
  std::uint64_t draws_executed = 0U;
  std::uint64_t indexed_draws_zero_copy = 0U;
  std::uint64_t indexed_draws_staged = 0U;
  std::uint64_t non_indexed_draws = 0U;
  std::uint64_t converted_primitive_draws = 0U;
  std::uint64_t rgb_vfetch_views_stamped = 0U;
  std::uint64_t resolves_executed = 0U;
  std::uint64_t swaps_committed = 0U;
  std::uint64_t memory_writes = 0U;
  std::uint64_t event_writes = 0U;
  std::uint64_t viz_queries_resolved = 0U;
  std::uint64_t zpd_events_resolved = 0U;
  std::uint64_t zpd_zero_draw_skips = 0U;
  std::uint64_t front_and_back_culled_draws = 0U;
  std::uint64_t strip_index_promotions = 0U;
  std::uint64_t constant_ring_flushes = 0U;
  std::uint64_t constant_ring_drops = 0U;
  std::uint64_t index_cache_hits = 0U;
  std::uint64_t index_cache_misses = 0U;
  std::uint64_t shader_loads = 0U;
  // Phase 7 Two-Tier eDRAM, Metal 4.1 Mesh Shader, Tessellation & Zero-Copy UMA memexport telemetry
  std::uint64_t tier_a_passes = 0U;
  std::uint64_t tier_b_passes = 0U;
  std::uint64_t tier_escalations = 0U;
  std::uint64_t tier_deescalations = 0U;
  std::uint64_t mesh_shader_draws = 0U;
  std::uint64_t guest_mesh_shader_draws = 0U;
  std::uint64_t tess_draws = 0U;
  std::uint64_t frontbuffer_swaps_presented = 0U;
  std::uint64_t memexport_draws = 0U;
  std::uint64_t memexport_barriers = 0U;
  std::uint64_t memexport_shared_events = 0U;
  // P0-6: 3-Mode Zero-Copy UMA `gpu.readback_mode` telemetry
  std::uint64_t readback_fast_resolves = 0U;
  std::uint64_t readback_full_resolves = 0U;
  std::uint64_t readback_skipped_resolves = 0U;
  ReadbackMode effective_readback_mode = ReadbackMode::kFast;
  Metal4ContextStats context{};
  BarrierTrackerStats barriers{};
  PipelineCacheStats pipelines{};
  EdramManagerStats edram{};
  EdramRovStats edram_rov{};
  EdramTierPolicyStats edram_tier_policy{};
  MeshPipelineStats mesh_pipeline{};
  TextureCacheStats textures{};
  // Phase 8 MetalFX 4.1, 120 Hz ProMotion VRR & Native EDR/HDR telemetry
  MetalFxPresenterStats metalfx{};
  DisplayLinkStats display_link{};
  UpscalerMode upscaler_mode = UpscalerMode::kSpatial;
  bool frame_interpolation_enabled = false;
  bool neural_optical_flow_enabled = false;
  bool neural_optical_flow_active = false;
  std::uint64_t metalfx_optical_flow_passes = 0U;
  double metalfx_last_optical_flow_gpu_ms = 0.0;
  bool hdr_edr_enabled = true;
  bool hdr_edr_active = false;
  bool supports_neural_accelerators = false;
  bool layer_attached = false;
  std::uint32_t target_fps = 120U;
  float max_edr_headroom = 1.0F;
};

// Native Apple Silicon Metal 4.1 graphics backend implementing BOTH IGraphicsSystem and
// ICommandBackend. Owns CommandProcessor, Metal4Context, Metal4BarrierTracker, PipelineCache,
// EdramManager, and TextureCache.
// Pure C++23 PIMPL header: zero Metal/Obj-C types leak into xello-runtime or xello-cli.
class Metal4GraphicsSystem final : public xello::gpu::IGraphicsSystem,
                                   public xello::gpu::ICommandBackend {
 public:
  struct Impl;

  explicit Metal4GraphicsSystem(Metal4GraphicsConfig config = {});
  ~Metal4GraphicsSystem() override;

  Metal4GraphicsSystem(const Metal4GraphicsSystem&) = delete;
  Metal4GraphicsSystem& operator=(const Metal4GraphicsSystem&) = delete;
  Metal4GraphicsSystem(Metal4GraphicsSystem&&) = delete;
  Metal4GraphicsSystem& operator=(Metal4GraphicsSystem&&) = delete;

  // IGraphicsSystem implementation
  bool Initialize(xello::memory::Memory* memory) override;
  void Shutdown() override;

  bool InitializeEngines(std::uint32_t gpu_write_back_ptr, std::uint32_t rb_base,
                         std::uint32_t rb_log2_size) override;
  bool InitializeRingBuffer(std::uint32_t rb_base, std::uint32_t rb_log2_size) override;
  void EnableReadPointerWriteBack(std::uint32_t ptr, std::uint32_t block_size_log2) override;
  void UpdateWritePointer(std::uint32_t wptr) override;
  [[nodiscard]] std::uint32_t GetReadPointer() const noexcept override;

  SwapEventInfo Swap(std::uint32_t frontbuffer_ptr, std::uint32_t width,
                     std::uint32_t height) override;
  SwapEventInfo SwapSurface(const SwapSurfaceInfo& info) override;
  [[nodiscard]] SwapEventInfo LastSwapInfo() const noexcept override;
  [[nodiscard]] SwapSurfaceInfo LastSwapSurfaceInfo() const noexcept override;

  [[nodiscard]] DisplayMode GetCurrentDisplayMode() const noexcept override;
  void SetDisplayMode(const DisplayMode& mode) override;
  void SetInterruptCallback(VBlankCallback cb) override;

  [[nodiscard]] std::uint64_t swap_count() const noexcept override;
  [[nodiscard]] std::uint64_t vblank_count() const noexcept override;
  [[nodiscard]] std::string_view BackendName() const noexcept override;
  void SetActiveTitleId(std::uint32_t title_id) noexcept override;
  [[nodiscard]] std::uint32_t ActiveTitleId() const noexcept override;
  bool FlushShaderArchiveSync() override;
  void FlushAndWaitForIdle() override;
  void SetResolutionScale(std::uint32_t scale) noexcept override;
  [[nodiscard]] std::uint32_t GetResolutionScale() const noexcept override;

  // ICommandBackend implementation (invoked by owned CommandProcessor)
  void OnShaderLoad(ShaderType type, std::uint32_t guest_addr,
                    std::span<const std::uint32_t> ucode_words) override;
  void OnDraw(const DrawCallInfo& info) override;
  void OnResolve(const ResolveInfo& info) override;
  void OnMemoryWrite(std::uint32_t physical_addr, std::uint64_t value, bool is_64bit,
                     Endian endian) override;
  bool OnDeferredMemoryWrite(std::uint32_t physical_addr, std::span<const std::uint32_t> raw_words,
                             Endian endian) override;
  void OnRingIdle() override;
  void OnEventWrite(std::uint32_t event_type) override;
  void OnVizQuery(const VizQueryInfo& info) override;
  void OnEventWriteZpd(std::uint32_t event_type, std::uint32_t guest_addr) override;
  [[nodiscard]] bool HandlesEventWriteZpd() const noexcept override;
  void OnSwap(std::uint32_t frontbuffer_ptr, std::uint32_t width, std::uint32_t height) override;
  void OnSwapSurface(const SwapSurfaceInfo& info) override;
  void OnFlushPendingWork() override;
  bool WaitForFence(std::uint64_t fence_value, std::uint64_t timeout_ns = 0U) override;
  void OnInterrupt(std::uint32_t cpu_mask) override;
  void OnInvalidateState(std::uint32_t state_mask) override;

  // Direct subsystem & test/diagnostic accessors
  [[nodiscard]] bool IsInitialized() const noexcept;
  [[nodiscard]] CommandProcessor* command_processor() noexcept;
  [[nodiscard]] const CommandProcessor* command_processor() const noexcept;
  [[nodiscard]] Metal4Context* context() noexcept;
  [[nodiscard]] const Metal4Context* context() const noexcept;
  [[nodiscard]] Metal4BarrierTracker* barrier_tracker() noexcept;
  [[nodiscard]] const Metal4BarrierTracker* barrier_tracker() const noexcept;
  [[nodiscard]] PipelineCache* pipeline_cache() noexcept;
  [[nodiscard]] const PipelineCache* pipeline_cache() const noexcept;
  [[nodiscard]] EdramManager* edram_manager() noexcept;
  [[nodiscard]] const EdramManager* edram_manager() const noexcept;
  [[nodiscard]] EdramRovEngine* edram_rov_engine() noexcept;
  [[nodiscard]] const EdramRovEngine* edram_rov_engine() const noexcept;
  [[nodiscard]] EdramTierPolicy* edram_tier_policy() noexcept;
  [[nodiscard]] const EdramTierPolicy* edram_tier_policy() const noexcept;
  [[nodiscard]] MeshPipelineManager* mesh_pipeline_manager() noexcept;
  [[nodiscard]] const MeshPipelineManager* mesh_pipeline_manager() const noexcept;
  [[nodiscard]] TextureCache* texture_cache() noexcept;
  [[nodiscard]] const TextureCache* texture_cache() const noexcept;
  [[nodiscard]] MetalFxPresenter* metalfx_presenter() noexcept;
  [[nodiscard]] const MetalFxPresenter* metalfx_presenter() const noexcept;
  [[nodiscard]] NeuralOpticalFlowEstimator* neural_optical_flow() noexcept;
  [[nodiscard]] const NeuralOpticalFlowEstimator* neural_optical_flow() const noexcept;
  [[nodiscard]] Metal4DisplayLink* display_link() noexcept;
  [[nodiscard]] const Metal4DisplayLink* display_link() const noexcept;

  // Phase 8 Persistent MTL4Archive Shader Cache controls:
  [[nodiscard]] bool OpenTitleShaderArchive(std::uint32_t title_id,
                                            const std::filesystem::path& cache_dir = {});
  [[nodiscard]] bool FlushTitleShaderArchiveAsync();
  [[nodiscard]] bool FlushTitleShaderArchiveSync(std::string* error_out = nullptr);

  // Phase 8 MetalFX 4.1, 120 Hz ProMotion VRR & Native EDR/HDR presentation controls:
  [[nodiscard]] bool AttachPresentationLayer(void* ca_metal_layer);
  void DetachPresentationLayer();
  [[nodiscard]] bool HasAttachedPresentationLayer() const noexcept;

  void SetUpscalerMode(UpscalerMode mode);
  [[nodiscard]] UpscalerMode GetUpscalerMode() const noexcept;
  void SetFrameInterpolationEnabled(bool enabled);
  [[nodiscard]] bool IsFrameInterpolationEnabled() const noexcept;
  void SetNeuralOpticalFlowEnabled(bool enabled);
  [[nodiscard]] bool IsNeuralOpticalFlowEnabled() const noexcept;
  [[nodiscard]] bool IsNeuralOpticalFlowActive() const noexcept;
  void SetHdrEdrEnabled(bool enabled);
  [[nodiscard]] bool IsHdrEdrEnabled() const noexcept;
  void SetTargetFps(std::uint32_t target_fps);
  [[nodiscard]] std::uint32_t GetTargetFps() const noexcept;

  // P0-6: 3-Mode Zero-Copy UMA `gpu.readback_mode` runtime controls.
  // Passing ReadbackMode::kAuto clears any explicit override and follows CVar `gpu.readback_mode`.
  void SetReadbackMode(ReadbackMode mode) noexcept;
  [[nodiscard]] ReadbackMode GetReadbackMode() const noexcept;
  [[nodiscard]] ReadbackMode GetEffectiveReadbackMode() const noexcept;

  // Phase 7 Two-Tier eDRAM & zero-copy UMA memexport controls:
  // Evaluates/commits render-pass tier selection through EdramTierPolicy and records
  // MTL4VisibilityOptionDevice | ResourceAlias transition barriers via EdramRovEngine.
  [[nodiscard]] EdramTierDecision BeginEdramPassTier(const EdramPassDesc& pass_desc) noexcept;
  void NotifyEdramResolveClear(const EdramSurfaceDesc& surface) noexcept;
  void NotifyEdramFullClear() noexcept;

  // Configures explicit memexport stream descriptors (stream_index 0..3) overriding float
  // constants when desired, dispatches compute_memexport_mode kernels via
  // MTL4ComputeCommandEncoder, and flushes/signals MTLSharedEvent for zero-copy CPU consumption of
  // memexport guest RAM output.
  void SetMemExportStreamOverride(std::uint32_t stream_index,
                                  const ucode::MemExportStreamDesc& desc) noexcept;
  void ClearMemExportStreamOverrides() noexcept;
  [[nodiscard]] bool DispatchComputeMemExport(std::uint64_t vs_hash, std::uint32_t thread_count,
                                              bool wait_for_cpu_read = true);
  [[nodiscard]] std::uint64_t FlushMemExportForCpuRead(bool wait_for_gpu = true);

  // Resizes the offscreen color + Depth32Float_Stencil8 render target cleanly.
  [[nodiscard]] bool ResizeRenderTarget(std::uint32_t width, std::uint32_t height);
  [[nodiscard]] std::uint32_t RenderTargetWidth() const noexcept;
  [[nodiscard]] std::uint32_t RenderTargetHeight() const noexcept;

  // Configures hardware depth bounds testing (MTL4RenderCommandEncoder/setDepthTestMinBound:).
  // Setting (0.0, 1.0) disables depth bounds testing cleanly.
  void SetDepthBounds(float min_bound, float max_bound) noexcept;

  // Copies the last committed offscreen RGBA8Unorm frame (row-major, 4 bytes/pixel) into out_rgba.
  [[nodiscard]] bool ReadbackLastFrameRGBA8(std::vector<std::uint8_t>* out_rgba,
                                            std::uint32_t* out_width = nullptr,
                                            std::uint32_t* out_height = nullptr) const;

  void SetFramePresentCallback(FramePresentCallback callback);
  void ConfigureFrameCapture(std::optional<std::uint64_t> frame_index,
                             const std::filesystem::path& output_path);

  // Waits for pending CommandProcessor packets and GPU work to retire cleanly.
  [[nodiscard]] bool WaitUntilIdle(std::uint64_t timeout_ms = 5000U);

  [[nodiscard]] Metal4GraphicsStats Stats() const noexcept;

 private:
  std::unique_ptr<Impl> impl_;
};

std::string_view ModuleName() noexcept;

}  // namespace xello::gpu::metal4
