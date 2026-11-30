// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/base/host_telemetry.h"
#include "xmetal/memory/memory.h"
#include "xmetal/runtime/patcher.h"
#include "xmetal/runtime/telemetry.h"
#include "xmetal/runtime/title_profile.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xmetal::vfs {
class VirtualFileSystem;
}  // namespace xmetal::vfs

namespace xmetal::cpu::a64 {
class A64Backend;
}  // namespace xmetal::cpu::a64

namespace xmetal::gpu {
class IGraphicsSystem;
}  // namespace xmetal::gpu

namespace xmetal::apu {
class IAudioSystem;
}  // namespace xmetal::apu

namespace xmetal::hid {
class IInputSystem;
}  // namespace xmetal::hid

namespace xmetal::kernel {
class KernelState;
class XexModule;
}  // namespace xmetal::kernel

namespace xmetal::runtime {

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

struct EmulatorConfig {
  GpuBackendKind gpu_backend = GpuBackendKind::kNull;
  AudioBackendKind audio_backend = AudioBackendKind::kNull;
  InputBackendKind input_backend = InputBackendKind::kNull;
  std::filesystem::path profiles_dir;
  std::filesystem::path patches_dir;
  std::filesystem::path dlc_dir;
  std::filesystem::path system_update_dir;
  std::filesystem::path content_root;
  bool enable_vblank_thread = true;
  bool enable_audio_pump = true;
  xmetal::memory::MemoryConfig memory_config{};
  std::string retail_key_hex;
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
  std::vector<UnimplementedOrdinalStat> unimplemented_ordinals;
  std::string stop_reason;
};

// Top-level X-Metal emulator orchestrator managing deterministic initialization, title boot,
// profile/patch application, live MAP_JIT execution, telemetry capture, and zero-leak teardown.
class Emulator {
 public:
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

  // Mounts a retail/homebrew package (ISO, ZAR, STFS, GOD/SVOD, directory, or direct .xex),
  // loads the primary XEX2 into guest RAM, resolves imports, applies profiles/patches, and
  // executes the title headlessly until termination, timeout, or guarded guest fault.
  [[nodiscard]] BootReport LaunchTitle(const std::filesystem::path& path,
                                       std::uint32_t run_timeout_ms = 0U);

  // Launches an in-memory XEX2 image directly (useful for synthetic/homebrew testing when VFS
  // devices have been pre-mounted on vfs()).
  [[nodiscard]] BootReport LaunchXexBuffer(std::string_view module_name,
                                           std::span<const std::byte> xex_bytes,
                                           std::uint32_t run_timeout_ms = 0U);

  [[nodiscard]] TelemetrySnapshot CaptureTelemetry() const noexcept;

  // Owned subsystem accessors (valid while IsInitialized() is true).
  [[nodiscard]] xmetal::memory::Memory* memory() const noexcept { return memory_.get(); }
  [[nodiscard]] xmetal::vfs::VirtualFileSystem* vfs() const noexcept { return vfs_.get(); }
  [[nodiscard]] xmetal::cpu::a64::A64Backend* a64_backend() const noexcept {
    return a64_backend_.get();
  }
  [[nodiscard]] xmetal::kernel::KernelState* kernel_state() const noexcept {
    return kernel_state_.get();
  }
  [[nodiscard]] xmetal::gpu::IGraphicsSystem* graphics_system() const noexcept {
    return graphics_system_.get();
  }
  [[nodiscard]] xmetal::apu::IAudioSystem* audio_system() const noexcept {
    return audio_system_.get();
  }
  [[nodiscard]] xmetal::hid::IInputSystem* input_system() const noexcept {
    return input_system_.get();
  }
  [[nodiscard]] Patcher& patcher() noexcept { return patcher_; }
  [[nodiscard]] const Patcher& patcher() const noexcept { return patcher_; }
  [[nodiscard]] TelemetryCollector& telemetry() noexcept { return telemetry_; }
  [[nodiscard]] const TelemetryCollector& telemetry() const noexcept { return telemetry_; }
  [[nodiscard]] std::uint32_t dlc_packages_found() const noexcept { return dlc_packages_found_; }
  [[nodiscard]] const EmulatorConfig& config() const noexcept { return config_; }

  [[nodiscard]] const xmetal::base::HostTelemetry& HostTelemetry() const noexcept {
    return host_telemetry_;
  }

  [[nodiscard]] static std::span<const std::string_view> LinkedModules() noexcept;
  [[nodiscard]] static std::size_t LinkedModuleCount() noexcept;

 private:
  [[nodiscard]] BootReport ExecuteLoadedTitle(xmetal::kernel::XexModule* primary_module,
                                              std::string title_path, std::string package_format,
                                              std::uint32_t run_timeout_ms);
  void RegisterUnresolvedImportStubs();
  void UpdateLoadedImageKernelVariables(const xmetal::kernel::XexModule& mod);

  xmetal::base::HostTelemetry host_telemetry_;
  EmulatorConfig config_{};
  std::atomic<bool> initialized_{false};
  bool title_launched_ = false;
  std::uint32_t dlc_packages_found_ = 0U;

  std::unique_ptr<xmetal::memory::Memory> memory_;
  std::unique_ptr<xmetal::vfs::VirtualFileSystem> vfs_;
  std::unique_ptr<xmetal::cpu::a64::A64Backend> a64_backend_;
  std::unique_ptr<xmetal::gpu::IGraphicsSystem> graphics_system_;
  std::unique_ptr<xmetal::apu::IAudioSystem> audio_system_;
  std::unique_ptr<xmetal::hid::IInputSystem> input_system_;
  std::unique_ptr<xmetal::kernel::KernelState> kernel_state_;

  Patcher patcher_;
  TelemetryCollector telemetry_;
};

std::string_view ModuleName() noexcept;

}  // namespace xmetal::runtime
