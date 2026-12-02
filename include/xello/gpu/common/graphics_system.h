// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string_view>
#include <thread>

namespace xello::memory {
class Memory;
}  // namespace xello::memory

namespace xello::gpu {

// Xbox 360 display mode descriptor surfaced via VdGetCurrentDisplayMode / VdSetDisplayMode.
struct DisplayMode {
  std::uint32_t width = 1280U;
  std::uint32_t height = 720U;
  bool is_interlaced = false;
  bool is_widescreen = true;
  bool is_hi_def = true;
  float refresh_rate = 60.0F;
  std::uint32_t video_standard = 1U;  // NTSC / ATSC HD default
  float aspect_ratio = 16.0F / 9.0F;

  [[nodiscard]] constexpr bool operator==(const DisplayMode&) const noexcept = default;
};

// Metadata recorded for each VdSwap submission.
struct SwapEventInfo {
  std::uint32_t frontbuffer_ptr = 0U;
  std::uint32_t frontbuffer_width = 0U;
  std::uint32_t frontbuffer_height = 0U;
  std::uint64_t swap_count = 0U;
  std::uint64_t timestamp_ns = 0U;

  [[nodiscard]] constexpr bool operator==(const SwapEventInfo&) const noexcept = default;
};

// Number of dwords in the Xenos SQ_TEX frontbuffer texture fetch constant passed to VdSwap.
inline constexpr std::uint32_t swap_fetch_constant_words = 6U;

// Complete VdSwap frontbuffer description: guest frontbuffer pointer + dimensions and, when the
// title supplied one (VdSwap arg 1 / PM4_XE_SWAP payload [4..9]), the raw host-order 6-dword
// SQ_TEX texture fetch constant describing the resolved frontbuffer (base address, format,
// tiling, endian, pitch, width/height) so presenters can untile it exactly like a texture.
struct SwapSurfaceInfo {
  std::uint32_t frontbuffer_ptr = 0U;
  std::uint32_t width = 0U;
  std::uint32_t height = 0U;
  std::array<std::uint32_t, swap_fetch_constant_words> fetch_words = {};
  bool has_fetch = false;
  bool pwl_gamma_ramp = false;

  [[nodiscard]] constexpr bool operator==(const SwapSurfaceInfo&) const noexcept = default;
};

// Callback fired on VBlank or GPU interrupt events (matches VdSetGraphicsInterruptCallback).
using VBlankCallback = std::function<void(std::uint32_t source, std::uint32_t cpu)>;

inline constexpr std::uint32_t vblank_interrupt_source = 0U;
inline constexpr std::uint32_t swap_interrupt_source = 1U;
inline constexpr std::uint32_t default_vblank_interval_us = 16667U;  // ~60 Hz (16.667 ms)

// Pure C++23 graphics subsystem interface (zero Metal/QuartzCore headers exposed to kernel).
class IGraphicsSystem {
 public:
  IGraphicsSystem() = default;
  virtual ~IGraphicsSystem() = default;
  IGraphicsSystem(const IGraphicsSystem&) = delete;
  IGraphicsSystem& operator=(const IGraphicsSystem&) = delete;
  IGraphicsSystem(IGraphicsSystem&&) = delete;
  IGraphicsSystem& operator=(IGraphicsSystem&&) = delete;

  virtual bool Initialize(xello::memory::Memory* memory) {
    (void)memory;
    return true;
  }
  virtual void Shutdown() {}

  virtual bool InitializeEngines(std::uint32_t gpu_write_back_ptr, std::uint32_t rb_base,
                                 std::uint32_t rb_log2_size) {
    (void)gpu_write_back_ptr;
    return InitializeRingBuffer(rb_base, rb_log2_size);
  }
  virtual bool InitializeRingBuffer(std::uint32_t rb_base, std::uint32_t rb_log2_size) {
    (void)rb_base;
    (void)rb_log2_size;
    return true;
  }
  virtual void EnableReadPointerWriteBack(std::uint32_t ptr, std::uint32_t block_size_log2) {
    (void)ptr;
    (void)block_size_log2;
  }
  virtual void UpdateWritePointer(std::uint32_t wptr) { (void)wptr; }
  [[nodiscard]] virtual std::uint32_t GetReadPointer() const noexcept { return 0U; }

  virtual SwapEventInfo Swap(std::uint32_t frontbuffer_ptr, std::uint32_t width,
                             std::uint32_t height) {
    (void)frontbuffer_ptr;
    (void)width;
    (void)height;
    return SwapEventInfo{};
  }
  // Full-fidelity swap entry point carrying the optional SQ_TEX frontbuffer fetch constant.
  // Defaults to the legacy Swap(ptr, w, h) so existing backends keep working unchanged.
  virtual SwapEventInfo SwapSurface(const SwapSurfaceInfo& info) {
    return Swap(info.frontbuffer_ptr, info.width, info.height);
  }
  [[nodiscard]] virtual SwapEventInfo LastSwapInfo() const noexcept { return SwapEventInfo{}; }
  [[nodiscard]] virtual SwapSurfaceInfo LastSwapSurfaceInfo() const noexcept {
    return SwapSurfaceInfo{};
  }

  [[nodiscard]] virtual DisplayMode GetCurrentDisplayMode() const noexcept { return DisplayMode{}; }
  virtual void SetDisplayMode(const DisplayMode& mode) { (void)mode; }
  // NOLINTNEXTLINE(performance-unnecessary-value-param)
  virtual void SetInterruptCallback(VBlankCallback cb) { (void)cb; }

  // Active XEX TitleID lifecycle hooks (e.g., per-TitleID MTL4Archive & readback policy).
  virtual void SetActiveTitleId(std::uint32_t title_id) { (void)title_id; }
  [[nodiscard]] virtual std::uint32_t ActiveTitleId() const noexcept { return 0U; }
  virtual bool FlushShaderArchiveSync() { return false; }

  // Drain pending command-processor ring buffer work and wait for active GPU submissions to idle.
  virtual void FlushAndWaitForIdle() {}

  // Internal render resolution scale multiplier (clamped 1..3; 1 = native 720p/display_mode).
  virtual void SetResolutionScale(std::uint32_t scale) noexcept { (void)scale; }
  [[nodiscard]] virtual std::uint32_t GetResolutionScale() const noexcept { return 1U; }

  [[nodiscard]] virtual std::uint64_t swap_count() const noexcept { return 0U; }
  [[nodiscard]] virtual std::uint64_t vblank_count() const noexcept { return 0U; }

  [[nodiscard]] virtual std::string_view BackendName() const noexcept = 0;
  [[nodiscard]] std::string_view backend_name() const noexcept { return BackendName(); }
};

struct NullGraphicsConfig {
  bool enable_vblank_thread = true;
  std::uint32_t vblank_interval_us = default_vblank_interval_us;
  std::uint32_t vblank_source = vblank_interrupt_source;
  std::uint32_t vblank_cpu = 0U;
};

// Headless graphics backend: advances ring-buffer rptr immediately (with big-endian guest
// writeback so CPU ring-buffer spin-waits never hang), records VdSwap submissions, and optionally
// drives a cleanly-joinable 60 Hz synthetic VBlank thread.
class NullGraphicsSystem final : public IGraphicsSystem {
 public:
  explicit NullGraphicsSystem(NullGraphicsConfig config = {}) noexcept;
  ~NullGraphicsSystem() override;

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
  void SetActiveTitleId(std::uint32_t title_id) override;
  [[nodiscard]] std::uint32_t ActiveTitleId() const noexcept override;
  void SetResolutionScale(std::uint32_t scale) noexcept override;
  [[nodiscard]] std::uint32_t GetResolutionScale() const noexcept override;

  [[nodiscard]] std::uint64_t swap_count() const noexcept override;
  [[nodiscard]] std::uint64_t vblank_count() const noexcept override;
  [[nodiscard]] std::string_view BackendName() const noexcept override;

  // Explicit synthetic VBlank controls for headless bring-up and deterministic tests.
  void StartVBlankThread();
  void StopVBlankThread() noexcept;
  void TriggerVBlank();

  [[nodiscard]] bool IsInitialized() const noexcept {
    return initialized_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool IsVBlankThreadRunning() const noexcept;
  [[nodiscard]] std::uint32_t gpu_write_back_ptr() const noexcept;
  [[nodiscard]] std::uint32_t ring_buffer_base() const noexcept;
  [[nodiscard]] std::uint32_t ring_buffer_log2_size() const noexcept;
  [[nodiscard]] std::uint32_t read_pointer_writeback_ptr() const noexcept;

 private:
  void WriteBackReadPointerLocked(std::uint32_t rptr) noexcept;
  void VBlankThreadMain();

  NullGraphicsConfig config_{};
  xello::memory::Memory* memory_ = nullptr;
  std::atomic<bool> initialized_{false};

  mutable std::mutex state_mutex_;
  std::uint32_t gpu_write_back_ptr_ = 0U;
  std::uint32_t rb_base_ = 0U;
  std::uint32_t rb_log2_size_ = 0U;
  std::uint32_t rptr_writeback_ptr_ = 0U;
  std::uint32_t rptr_writeback_block_log2_ = 0U;
  std::atomic<std::uint32_t> write_pointer_{0U};
  std::atomic<std::uint32_t> read_pointer_{0U};
  DisplayMode display_mode_{};
  SwapEventInfo last_swap_info_{};
  SwapSurfaceInfo last_swap_surface_{};
  std::atomic<std::uint64_t> swap_count_{0U};
  std::atomic<std::uint64_t> vblank_count_{0U};
  std::atomic<std::uint32_t> active_title_id_{0U};
  std::atomic<std::uint32_t> resolution_scale_{1U};

  mutable std::mutex callback_mutex_;
  VBlankCallback interrupt_callback_;

  mutable std::mutex vblank_mutex_;
  std::condition_variable vblank_cv_;
  bool vblank_stop_requested_ = false;
  bool vblank_running_ = false;
  std::thread vblank_thread_;
};

std::string_view ModuleName() noexcept;

}  // namespace xello::gpu
