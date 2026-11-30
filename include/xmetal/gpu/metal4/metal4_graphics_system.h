// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/gpu/common/command_processor.h"
#include "xmetal/gpu/common/graphics_system.h"
#include "xmetal/gpu/metal4/edram_manager.h"
#include "xmetal/gpu/metal4/metal4_barrier_tracker.h"
#include "xmetal/gpu/metal4/metal4_context.h"
#include "xmetal/gpu/metal4/pipeline_cache.h"
#include "xmetal/gpu/metal4/texture_cache.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace xmetal::gpu::metal4 {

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
  EdramManagerConfig edram_config{};
  TextureCacheConfig texture_cache_config{};
  std::optional<std::uint64_t> capture_frame;
  std::filesystem::path capture_output_path;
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
  std::uint64_t shader_loads = 0U;
  Metal4ContextStats context{};
  BarrierTrackerStats barriers{};
  PipelineCacheStats pipelines{};
  EdramManagerStats edram{};
  TextureCacheStats textures{};
};

// Native Apple Silicon Metal 4.1 graphics backend implementing BOTH IGraphicsSystem and
// ICommandBackend. Owns CommandProcessor, Metal4Context, Metal4BarrierTracker, PipelineCache,
// EdramManager, and TextureCache.
// Pure C++23 PIMPL header: zero Metal/Obj-C types leak into xmetal-runtime or xmetal-cli.
class Metal4GraphicsSystem final : public xmetal::gpu::IGraphicsSystem,
                                   public xmetal::gpu::ICommandBackend {
 public:
  struct Impl;

  explicit Metal4GraphicsSystem(Metal4GraphicsConfig config = {});
  ~Metal4GraphicsSystem() override;

  Metal4GraphicsSystem(const Metal4GraphicsSystem&) = delete;
  Metal4GraphicsSystem& operator=(const Metal4GraphicsSystem&) = delete;
  Metal4GraphicsSystem(Metal4GraphicsSystem&&) = delete;
  Metal4GraphicsSystem& operator=(Metal4GraphicsSystem&&) = delete;

  // IGraphicsSystem implementation
  bool Initialize(xmetal::memory::Memory* memory) override;
  void Shutdown() override;

  bool InitializeEngines(std::uint32_t gpu_write_back_ptr, std::uint32_t rb_base,
                         std::uint32_t rb_log2_size) override;
  bool InitializeRingBuffer(std::uint32_t rb_base, std::uint32_t rb_log2_size) override;
  void EnableReadPointerWriteBack(std::uint32_t ptr, std::uint32_t block_size_log2) override;
  void UpdateWritePointer(std::uint32_t wptr) override;
  [[nodiscard]] std::uint32_t GetReadPointer() const noexcept override;

  SwapEventInfo Swap(std::uint32_t frontbuffer_ptr, std::uint32_t width,
                     std::uint32_t height) override;
  [[nodiscard]] SwapEventInfo LastSwapInfo() const noexcept override;

  [[nodiscard]] DisplayMode GetCurrentDisplayMode() const noexcept override;
  void SetDisplayMode(const DisplayMode& mode) override;
  void SetInterruptCallback(VBlankCallback cb) override;

  [[nodiscard]] std::uint64_t swap_count() const noexcept override;
  [[nodiscard]] std::uint64_t vblank_count() const noexcept override;
  [[nodiscard]] std::string_view BackendName() const noexcept override;

  // ICommandBackend implementation (invoked by owned CommandProcessor)
  void OnShaderLoad(ShaderType type, std::uint32_t guest_addr,
                    std::span<const std::uint32_t> ucode_words) override;
  void OnDraw(const DrawCallInfo& info) override;
  void OnResolve(const ResolveInfo& info) override;
  void OnMemoryWrite(std::uint32_t physical_addr, std::uint64_t value, bool is_64bit,
                     Endian endian) override;
  void OnEventWrite(std::uint32_t event_type) override;
  void OnSwap(std::uint32_t frontbuffer_ptr, std::uint32_t width, std::uint32_t height) override;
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
  [[nodiscard]] TextureCache* texture_cache() noexcept;
  [[nodiscard]] const TextureCache* texture_cache() const noexcept;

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

}  // namespace xmetal::gpu::metal4
