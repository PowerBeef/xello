// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/base/host_telemetry.h"
#include "xello/cpu/aot/aot_cache_manager.h"
#include "xello/gpu/metal4/metalfx_presenter.h"
#include "xello/memory/memory.h"
#include "xello/runtime/patcher.h"
#include "xello/runtime/telemetry.h"
#include "xello/runtime/title_profile.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace xello::vfs {
class VirtualFileSystem;
}  // namespace xello::vfs

namespace xello::cpu::a64 {
class A64Backend;
}  // namespace xello::cpu::a64

namespace xello::gpu {
class IGraphicsSystem;
}  // namespace xello::gpu

namespace xello::apu {
class IAudioSystem;
}  // namespace xello::apu

namespace xello::hid {
class IInputSystem;
}  // namespace xello::hid

namespace xello::net {
class INetworkSystem;
}  // namespace xello::net

namespace xello::kernel {
class KernelState;
class XexModule;
}  // namespace xello::kernel

namespace xello::runtime {

enum class GpuBackendKind : std::uint8_t {
  kNull = 0U,
  kMetal4 = 1U,
};

enum class AudioBackendKind : std::uint8_t {
  kNull = 0U,
  kAuhal = 1U,
};

enum class InputBackendKind : std::uint8_t {
  kNull = 0U,
  kGameController = 1U,
};

enum class NetworkBackendKind : std::uint8_t {
  kNull = 0U,
  kMac = 1U,
};

struct EmulatorConfig {
  GpuBackendKind gpu_backend = GpuBackendKind::kNull;
  AudioBackendKind audio_backend = AudioBackendKind::kNull;
  InputBackendKind input_backend = InputBackendKind::kNull;
  NetworkBackendKind network_backend = NetworkBackendKind::kNull;
  std::filesystem::path profiles_dir;
  std::filesystem::path user_profiles_dir;
  std::filesystem::path patches_dir;
  std::filesystem::path patch_overrides_dir;
  std::filesystem::path dlc_dir;
  std::filesystem::path system_update_dir;
  std::filesystem::path content_root;
  std::filesystem::path profile_root;
  std::filesystem::path aot_cache_dir;
  std::filesystem::path shader_cache_dir;
  bool enable_aot_cache = true;
  bool enable_vblank_thread = true;
  bool enable_audio_pump = true;
  xello::memory::MemoryConfig memory_config{};
  std::string retail_key_hex;

  // Optional subsystem injection factories (primarily for deterministic testing/spies).
  // When non-empty, invoked during Initialize() in place of default backend construction.
  std::function<std::unique_ptr<xello::gpu::IGraphicsSystem>()> graphics_factory;
  std::function<std::unique_ptr<xello::apu::IAudioSystem>()> audio_factory;
  std::function<std::unique_ptr<xello::hid::IInputSystem>()> input_factory;
  std::function<std::unique_ptr<xello::net::INetworkSystem>()> network_factory;
};

struct UnimplementedOrdinalStat {
  std::string library;
  std::uint16_t ordinal = 0U;
  std::string name;
  std::uint64_t hit_count = 0U;
};

struct BootReport {
  bool ok = false;
  bool crashed = false;
  std::string title_path;
  std::string package_format;
  std::uint32_t title_id = 0U;
  std::uint32_t media_id = 0U;
  std::uint32_t entry_point = 0U;
  std::uint32_t threads_created = 0U;
  std::uint32_t max_concurrent_threads = 0U;
  std::uint64_t compiled_functions = 0U;
  std::uint64_t hle_calls_total = 0U;
  std::uint64_t swaps = 0U;
  std::uint64_t vblanks = 0U;
  std::uint64_t audio_frames = 0U;
  std::uint32_t applied_patches = 0U;
  std::uint32_t dlc_packages_found = 0U;
  std::uint32_t resolved_hle_imports = 0U;
  std::uint32_t unresolved_imports = 0U;
  std::uint32_t exit_code = 0U;
  double elapsed_ms = 0.0;
  bool aot_warm_cache_loaded = false;
  std::uint64_t aot_warm_loaded_functions = 0U;
  double aot_warm_load_ms = 0.0;
  bool shader_archive_loaded = false;
  double shader_archive_load_ms = 0.0;
  std::vector<UnimplementedOrdinalStat> unimplemented_ordinals;
  std::string stop_reason;
};

// Top-level Xello emulator orchestrator managing deterministic initialization, title boot,
// profile/patch application, live MAP_JIT execution, telemetry capture, and zero-leak teardown.
class Emulator {
 public:
  enum class LifecycleState : std::uint8_t {
    kIdle = 0U,
    kReady = 1U,
    kLoading = 2U,
    kRunning = 3U,
    kStopping = 4U,
  };

  Emulator() noexcept;
  ~Emulator();
  Emulator(const Emulator&) = delete;
  Emulator& operator=(const Emulator&) = delete;
  Emulator(Emulator&&) = delete;
  Emulator& operator=(Emulator&&) = delete;

  [[nodiscard]] bool Initialize(const EmulatorConfig& config = {});
  void Shutdown();

  [[nodiscard]] bool IsInitialized() const noexcept {
    return initialized_.load(std::memory_order_acquire);
  }
  [[nodiscard]] LifecycleState lifecycle_state() const noexcept {
    return lifecycle_state_.load(std::memory_order_acquire);
  }

  // Mounts a retail/homebrew package (ISO, ZAR, STFS, GOD/SVOD, directory, or direct .xex),
  // mounts installed 0x000B0000 Title Updates over `game:` before loading the primary XEX2,
  // resolves imports, applies bundled + user overlay profiles/patches, and executes the title
  // until termination, timeout, or guarded guest fault.
  [[nodiscard]] BootReport LaunchTitle(const std::filesystem::path& path,
                                       std::uint32_t run_timeout_ms = 0U);

  // Launches a specific relative `.xex` inside a mounted container (ISO, ZAR, STFS, SVOD, or
  // directory) while still registering `disc:`, setting `active_disc_path_`, and applying
  // pre-load Title Update overlays.
  [[nodiscard]] BootReport LaunchTitle(const std::filesystem::path& container_path,
                                       std::string_view xex_relative_path,
                                       std::uint32_t run_timeout_ms = 0U);

  // Launches an in-memory XEX2 image directly (useful for synthetic/homebrew testing when VFS
  // devices have been pre-mounted on vfs()).
  [[nodiscard]] BootReport LaunchXexBuffer(std::string_view module_name,
                                           std::span<const std::byte> xex_bytes,
                                           std::uint32_t run_timeout_ms = 0U);

  // Hot-swaps the read-only game disc mounted at \Device\Cdrom0 (`game:` / `d:`) at runtime under
  // SharedLifecycleLock (safe while ExecuteLoadedTitle is actively running).
  [[nodiscard]] bool SwapDisc(const std::filesystem::path& disc_path,
                              std::string* error_out = nullptr);
  [[nodiscard]] std::uint64_t DiscSwapGeneration() const noexcept;
  [[nodiscard]] std::string ActiveDiscPath() const;

  [[nodiscard]] TelemetrySnapshot CaptureTelemetry() const noexcept;

  // Re-entrant shared lifecycle read lock that serializes external observers (e.g. PlaytestHarness
  // sampling, frame capture, input injection, and StopAndJoin) against in-place title relaunch
  // (`ResetForTitleRelaunchLocked`) and `Shutdown()` without blocking concurrent
  // `ExecuteLoadedTitle`.
  class ScopedSharedLifecycleLock {
   public:
    explicit ScopedSharedLifecycleLock(const Emulator& emu);
    ~ScopedSharedLifecycleLock();
    ScopedSharedLifecycleLock(const ScopedSharedLifecycleLock&) = delete;
    ScopedSharedLifecycleLock& operator=(const ScopedSharedLifecycleLock&) = delete;

   private:
    const Emulator* emu_ = nullptr;
    bool owns_observer_slot_ = false;
    bool counted_in_tls_ = false;
  };

  struct SubsystemSnapshot {
    std::shared_ptr<xello::memory::Memory> memory;
    std::shared_ptr<xello::vfs::VirtualFileSystem> vfs;
    std::shared_ptr<xello::cpu::a64::A64Backend> a64_backend;
    std::shared_ptr<xello::gpu::IGraphicsSystem> graphics_system;
    std::shared_ptr<xello::apu::IAudioSystem> audio_system;
    std::shared_ptr<xello::hid::IInputSystem> input_system;
    std::shared_ptr<xello::net::INetworkSystem> network_system;
    std::shared_ptr<xello::kernel::KernelState> kernel_state;
  };

  [[nodiscard]] SubsystemSnapshot AcquireSubsystemSnapshot() const noexcept;
  [[nodiscard]] std::shared_ptr<xello::memory::Memory> memory_shared() const noexcept;
  [[nodiscard]] std::shared_ptr<xello::vfs::VirtualFileSystem> vfs_shared() const noexcept;
  [[nodiscard]] std::shared_ptr<xello::cpu::a64::A64Backend> a64_backend_shared() const noexcept;
  [[nodiscard]] std::shared_ptr<xello::kernel::KernelState> kernel_state_shared() const noexcept;
  [[nodiscard]] std::shared_ptr<xello::gpu::IGraphicsSystem> graphics_system_shared()
      const noexcept;
  [[nodiscard]] std::shared_ptr<xello::apu::IAudioSystem> audio_system_shared() const noexcept;
  [[nodiscard]] std::shared_ptr<xello::hid::IInputSystem> input_system_shared() const noexcept;
  [[nodiscard]] std::shared_ptr<xello::net::INetworkSystem> network_system_shared() const noexcept;

  // Owned subsystem accessors (valid while IsInitialized() is true; prefer
  // ScopedSharedLifecycleLock or AcquireSubsystemSnapshot() when observing from an external thread
  // across relaunches).
  [[nodiscard]] xello::memory::Memory* memory() const noexcept;
  [[nodiscard]] xello::vfs::VirtualFileSystem* vfs() const noexcept;
  [[nodiscard]] xello::cpu::a64::A64Backend* a64_backend() const noexcept;
  [[nodiscard]] xello::cpu::aot::AotCacheManager* aot_cache() noexcept { return &aot_cache_; }
  [[nodiscard]] const xello::cpu::aot::AotCacheManager* aot_cache() const noexcept {
    return &aot_cache_;
  }
  [[nodiscard]] xello::kernel::KernelState* kernel_state() const noexcept;
  [[nodiscard]] xello::gpu::IGraphicsSystem* graphics_system() const noexcept;
  [[nodiscard]] xello::apu::IAudioSystem* audio_system() const noexcept;
  [[nodiscard]] xello::hid::IInputSystem* input_system() const noexcept;
  [[nodiscard]] xello::net::INetworkSystem* network_system() const noexcept;
  [[nodiscard]] Patcher& patcher() noexcept { return patcher_; }
  [[nodiscard]] const Patcher& patcher() const noexcept { return patcher_; }
  [[nodiscard]] TelemetryCollector& telemetry() noexcept { return telemetry_; }
  [[nodiscard]] const TelemetryCollector& telemetry() const noexcept { return telemetry_; }
  [[nodiscard]] std::uint32_t dlc_packages_found() const noexcept {
    return dlc_packages_found_.load(std::memory_order_acquire);
  }
  [[nodiscard]] const EmulatorConfig& config() const noexcept { return config_; }

  // Phase 8 SMC invalidation across both Tier-2 AOT cache and Tier-1 A64Backend.
  std::size_t InvalidateGuestCodeRange(std::uint32_t guest_addr, std::uint32_t size);

  // Re-synchronizes runtime CVars (AOT toggle, network mode, presentation, audio, HID, memory)
  // onto live subsystems without tearing down mapped guest pages.
  void SyncRuntimeCVarsToSubsystems(bool sync_explicit_readback = false);

  // Computes the .xlaot warm-cache SHA-256 for `primary_mod`, folding effective load-time patches
  // (including PatchUserOverrideStore overrides) and dependent loaded XEX modules.
  [[nodiscard]] static std::array<std::uint8_t, 32> DerivePatchedModuleSha256(
      const xello::kernel::XexModule& primary_mod, const Patcher& patcher,
      const std::filesystem::path& patch_overrides_dir = {},
      std::span<const std::unique_ptr<xello::kernel::XexModule>> loaded_modules = {});

  // Phase 8 MetalFX 4.1, 120 Hz ProMotion VRR & Native EDR/HDR presentation controls.
  using PostProfileAppliedCallback = std::function<void()>;
  void SetPostProfileAppliedCallback(PostProfileAppliedCallback callback);
  // Applies any presentation settings (HDR/EDR headroom, VRR target FPS, layer config) deferred
  // while SyncRuntimeCVarsToSubsystems/SetHdrEdrEnabled/SetTargetFps ran off the main thread.
  void SyncPresentationSettingsOnMainThread();

  void SetUpscalerMode(xello::gpu::metal4::UpscalerMode mode);
  [[nodiscard]] xello::gpu::metal4::UpscalerMode GetUpscalerMode() const noexcept;
  void SetFrameInterpolationEnabled(bool enabled);
  [[nodiscard]] bool IsFrameInterpolationEnabled() const noexcept;
  void SetNeuralOpticalFlowEnabled(bool enabled);
  [[nodiscard]] bool IsNeuralOpticalFlowEnabled() const noexcept;
  void SetHdrEdrEnabled(bool enabled);
  [[nodiscard]] bool IsHdrEdrEnabled() const noexcept;
  void SetTargetFps(std::uint32_t target_fps);
  [[nodiscard]] std::uint32_t GetTargetFps() const noexcept;
  void SetResolutionScale(std::uint32_t scale);
  [[nodiscard]] std::uint32_t GetResolutionScale() const noexcept;
  [[nodiscard]] bool AttachPresentationLayer(void* ca_metal_layer);
  void DetachPresentationLayer();
  [[nodiscard]] bool HasAttachedPresentationLayer() const noexcept;

  [[nodiscard]] const xello::base::HostTelemetry& HostTelemetry() const noexcept {
    return host_telemetry_;
  }

  [[nodiscard]] static std::span<const std::string_view> LinkedModules() noexcept;
  [[nodiscard]] static std::size_t LinkedModuleCount() noexcept;

 private:
  class ExclusiveLifecycleLock;
  class SharedLifecycleLock;
  class ScopedRunGuard;

  [[nodiscard]] bool InitializeLocked(const EmulatorConfig& config);
  [[nodiscard]] bool ResetForTitleRelaunchLocked(std::vector<std::uint8_t> preserved_launch_data);
  void ShutdownLocked();
  [[nodiscard]] BootReport ExecuteLoadedTitle(xello::kernel::XexModule* primary_module,
                                              std::string title_path, std::string package_format,
                                              std::uint32_t run_timeout_ms,
                                              std::uint32_t pre_mounted_tu_title_id = 0U);
  [[nodiscard]] BootReport ContinueTitleRelaunchLoop(BootReport initial_report,
                                                     std::chrono::steady_clock::time_point t_start,
                                                     std::uint32_t total_timeout_ms);
  void RegisterUnresolvedImportStubs();
  void UpdateLoadedImageKernelVariables(const xello::kernel::XexModule& mod);
  void InitializeAndLoadAotCacheForActiveModule(const xello::kernel::XexModule& primary_mod,
                                                BootReport* out_report = nullptr);
  void InstallAotResolveCallbackLocked(bool aot_enabled);

  // Discrete state-transition mutex (NEVER held across steady-state ExecuteLoadedTitle /
  // DrainAndJoinGuestThreads, eliminating the writer-preferring shared_mutex 3-thread deadlock).
  mutable std::mutex lifecycle_mutex_;
  mutable std::condition_variable lifecycle_cv_;
  std::atomic<LifecycleState> lifecycle_state_{LifecycleState::kIdle};
  mutable std::uint32_t active_runs_ = 0U;
  mutable std::uint32_t active_observers_ = 0U;
  mutable bool exclusive_draining_ = false;
  mutable bool exclusive_active_ = false;
  mutable std::atomic<std::thread::id> lifecycle_owner_thread_{};

  // Leaf mutexes (never nested across lifecycle_mutex_ or across guest execution).
  mutable std::mutex subsystems_mutex_;
  mutable std::mutex code_invalidation_mutex_;
  mutable std::mutex net_reconfig_mutex_;
  mutable std::mutex disc_swap_mutex_;
  mutable std::mutex aot_session_mutex_;
  std::atomic<bool> shutdown_requested_{false};
  std::atomic<bool> launch_in_progress_{false};

  xello::base::HostTelemetry host_telemetry_;
  EmulatorConfig config_{};
  std::atomic<bool> initialized_{false};
  std::atomic<bool> title_launched_{false};
  std::atomic<std::uint32_t> dlc_packages_found_{0U};

  std::shared_ptr<xello::memory::Memory> memory_;
  std::shared_ptr<xello::vfs::VirtualFileSystem> vfs_;
  std::shared_ptr<xello::cpu::a64::A64Backend> a64_backend_;
  xello::cpu::aot::AotCacheManager aot_cache_;
  std::shared_ptr<xello::gpu::IGraphicsSystem> graphics_system_;
  std::shared_ptr<xello::apu::IAudioSystem> audio_system_;
  std::shared_ptr<xello::hid::IInputSystem> input_system_;
  std::shared_ptr<xello::net::INetworkSystem> network_system_;
  std::shared_ptr<xello::kernel::KernelState> kernel_state_;

  std::atomic<std::uint64_t> resolve_calls_since_enqueue_{0U};

  mutable std::mutex presentation_mutex_;
  std::atomic<bool> presentation_sync_pending_{false};
  xello::gpu::metal4::UpscalerMode upscaler_mode_ = xello::gpu::metal4::UpscalerMode::kSpatial;
  bool frame_interpolation_enabled_ = false;
  bool neural_optical_flow_enabled_ = false;
  bool hdr_edr_enabled_ = true;
  bool hdr_edr_active_ = false;
  bool layer_attached_ = false;
  std::uint32_t target_fps_ = 120U;
  std::uint32_t resolution_scale_ = 1U;
  float max_edr_headroom_ = 1.0F;
  void* attached_metal_layer_ = nullptr;
  PostProfileAppliedCallback post_profile_applied_callback_;

  mutable std::mutex disc_state_mutex_;
  std::string active_disc_path_;

  Patcher patcher_;
  TelemetryCollector telemetry_;
};

// Registers core runtime CVars (`cpu.jit_code_cache_mb`, `cpu.clock_scale`,
// `telemetry.capture_frame`) idempotently in CVarRegistry::Instance().
void RegisterRuntimeCVars();

std::string_view ModuleName() noexcept;

}  // namespace xello::runtime
