// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/runtime/emulator.h"

#include "xello/apu/audio_system.h"
#include "xello/apu/auhal_audio_system.h"
#include "xello/base/cvar.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/base/version.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/module_info.h"
#include "xello/cpu/aot/aot_cache_manager.h"
#include "xello/cpu/aot/aot_format.h"
#include "xello/cpu/aot/module_info.h"
#include "xello/cpu/hir/module_info.h"
#include "xello/cpu/ppc/module_info.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/gpu/metal4/display_link.h"
#include "xello/gpu/metal4/edram_rov.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/gpu/metal4/metalfx_presenter.h"
#include "xello/gpu/metal4/pipeline_cache.h"
#include "xello/gpu/ucode/module_info.h"
#include "xello/hid/gamepad_mapping.h"
#include "xello/hid/input_system.h"
#include "xello/hid/mac_input_system.h"
#include "xello/kernel/content_manager.h"
#include "xello/kernel/export_resolver.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/module_info.h"
#include "xello/kernel/xam.h"
#include "xello/kernel/xbdm.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xex_headers.h"
#include "xello/kernel/xex_module.h"
#include "xello/kernel/xthread.h"
#include "xello/memory/module_info.h"
#include "xello/vfs/module_info.h"
#include "xello/vfs/virtual_file_system.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <shared_mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace xello::runtime {

namespace {

namespace fs = std::filesystem;

[[nodiscard]] std::string ToLowerAscii(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  for (const unsigned char ch : input) {
    out.push_back(static_cast<char>(std::tolower(ch)));
  }
  return out;
}

[[nodiscard]] std::string FormatHex32(std::uint32_t value) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%08X", value);
  return {buf};
}

[[nodiscard]] bool ParseSha256Hex(std::string_view hex,
                                  std::array<std::uint8_t, 32>* out) noexcept {
  if (out == nullptr || hex.size() != 64U) {
    return false;
  }
  const auto hex_nibble = [](char ch) noexcept -> int {
    if (ch >= '0' && ch <= '9') {
      return ch - '0';
    }
    if (ch >= 'a' && ch <= 'f') {
      return 10 + (ch - 'a');
    }
    if (ch >= 'A' && ch <= 'F') {
      return 10 + (ch - 'A');
    }
    return -1;
  };
  for (std::size_t i = 0U; i < 32U; ++i) {
    const int hi = hex_nibble(hex[i * 2U]);
    const int lo = hex_nibble(hex[(i * 2U) + 1U]);
    if (hi < 0 || lo < 0) {
      return false;
    }
    const auto hi_u = static_cast<unsigned int>(hi);
    const auto lo_u = static_cast<unsigned int>(lo);
    (*out)[i] = static_cast<std::uint8_t>((hi_u << 4U) | lo_u);
  }
  return true;
}

[[nodiscard]] std::array<std::uint8_t, 32> DeriveModuleSha256(
    const kernel::XexModule& mod) noexcept {
  std::array<std::uint8_t, 32> digest{};
  if (ParseSha256Hex(mod.headers().sha256_hex, &digest)) {
    return digest;
  }
  const std::array<std::uint32_t, 5U> fallback_words = {
      mod.title_id(), mod.media_id(), mod.entry_point(), mod.base_address(), mod.mapped_size(),
  };
  return cpu::aot::ComputeSha256(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(fallback_words.data()), sizeof(fallback_words)));
}

[[nodiscard]] std::string FindPrimaryXexVfsPath(const vfs::VirtualFileSystem& vfs,
                                                const vfs::VfsDevice* device) {
  if (vfs.ResolvePath(R"(game:\default.xex)") != nullptr) {
    return R"(game:\default.xex)";
  }
  if (device == nullptr || device->root_entry() == nullptr) {
    return {};
  }
  for (const auto& child : device->root_entry()->children()) {
    if (!child->is_directory()) {
      const std::string lower = ToLowerAscii(child->name());
      if (lower.ends_with(".xex")) {
        return "game:\\" + child->name();
      }
    }
  }
  return {};
}

// Terminates, joins, cleans up guest resources, and unregisters every guest thread in a loop
// until KernelState::GetAllThreads() is empty (catching any threads spawned during teardown).
void DrainAndJoinGuestThreads(kernel::KernelState& ks, std::uint32_t exit_code) {
  while (true) {
    std::vector<kernel::ObjectRef<kernel::XThread>> batch = ks.GetAllThreads();
    if (batch.empty()) {
      break;
    }
    for (const auto& thread : batch) {
      if (thread && !thread->is_terminated()) {
        thread->Terminate(exit_code);
      }
    }
    ks.wait_coordinator().NotifyAll();
    for (const auto& thread : batch) {
      if (!thread) {
        continue;
      }
      const std::uint32_t tid = thread->thread_id();
      thread->Join();
      thread->CleanupGuestResources();
      ks.UnregisterThread(tid);
    }
  }
}

}  // namespace

class Emulator::ExclusiveLifecycleLock {
 public:
  explicit ExclusiveLifecycleLock(const Emulator& emu) : emu_(emu), lock_(emu.lifecycle_mutex_) {
    emu_.lifecycle_owner_thread_.store(std::this_thread::get_id(), std::memory_order_release);
  }
  ~ExclusiveLifecycleLock() {
    emu_.lifecycle_owner_thread_.store(std::thread::id{}, std::memory_order_release);
  }
  ExclusiveLifecycleLock(const ExclusiveLifecycleLock&) = delete;
  ExclusiveLifecycleLock& operator=(const ExclusiveLifecycleLock&) = delete;

 private:
  const Emulator& emu_;
  std::unique_lock<std::shared_mutex> lock_;
};

class Emulator::SharedLifecycleLock {
 public:
  explicit SharedLifecycleLock(const Emulator& emu) {
    if (emu.lifecycle_owner_thread_.load(std::memory_order_acquire) != std::this_thread::get_id()) {
      lock_ = std::shared_lock<std::shared_mutex>(emu.lifecycle_mutex_);
    }
  }
  ~SharedLifecycleLock() = default;
  SharedLifecycleLock(const SharedLifecycleLock&) = delete;
  SharedLifecycleLock& operator=(const SharedLifecycleLock&) = delete;

 private:
  std::shared_lock<std::shared_mutex> lock_;
};

Emulator::Emulator() noexcept : host_telemetry_(base::QueryHostTelemetry()) {}

Emulator::~Emulator() {
  try {
    Shutdown();
  } catch (...) {
    std::fputs("Emulator::~Emulator caught unexpected exception during Shutdown()\n", stderr);
  }
}

bool Emulator::Initialize(const EmulatorConfig& config) {
  ExclusiveLifecycleLock lifecycle_lock(*this);
  return InitializeLocked(config);
}

bool Emulator::InitializeLocked(const EmulatorConfig& config) {
  XELLO_SIGNPOST_SCOPE(base::LogCategory::kRuntime, "emulator_initialize");

  if (initialized_.load(std::memory_order_acquire)) {
    ShutdownLocked();
  }

  shutdown_requested_.store(false, std::memory_order_release);
  config_ = config;
  title_launched_.store(false, std::memory_order_release);
  dlc_packages_found_.store(0U, std::memory_order_release);
  resolve_calls_since_enqueue_.store(0U, std::memory_order_relaxed);
  patcher_.Clear();
  telemetry_.Reset();

  // Register Phase 8 Tier-2 AOT, Persistent Shader Archive, eDRAM/Readback, MetalFX/VRR/EDR,
  // and XAM license CVars so per-TitleID profiles can apply cleanly at launch time.
  cpu::aot::RegisterAotCVars();
  gpu::metal4::RegisterShaderCacheCVars();
  gpu::metal4::RegisterMetalFxCVars();
  gpu::metal4::RegisterEdramModeCVar();
  gpu::metal4::RegisterReadbackModeCVar();
  kernel::xam::RegisterXamLicenseMaskCVar();

  {
    const gpu::metal4::MetalFxCVarSettings fx_cvars = gpu::metal4::GetMetalFxCVarSettings();
    std::scoped_lock lock(presentation_mutex_);
    upscaler_mode_ = gpu::metal4::ParseUpscalerMode(fx_cvars.upscaler);
    frame_interpolation_enabled_ = fx_cvars.frame_interpolation;
    hdr_edr_enabled_ = fx_cvars.hdr_edr;
    target_fps_ = (fx_cvars.target_fps <= 0) ? 0U : static_cast<std::uint32_t>(fx_cvars.target_fps);
    hdr_edr_active_ = false;
    layer_attached_ = false;
    max_edr_headroom_ = gpu::metal4::QuerySystemMaxEdrHeadroom();
    attached_metal_layer_ = nullptr;
  }

  // 1. Initialize 512 MiB UMA guest memory + 4 GiB VA layout.
  memory_ = std::make_unique<memory::Memory>();
  if (!memory_->Initialize(config_.memory_config)) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator failed to initialize Memory");
    ShutdownLocked();
    return false;
  }

  // 2. Initialize VirtualFileSystem.
  vfs_ = std::make_unique<vfs::VirtualFileSystem>();

  // 3. Initialize Tier-1 ARM64 Dynamic JIT backend with active A64ExceptionHandler.
  a64_backend_ = std::make_unique<cpu::a64::A64Backend>();
  cpu::a64::A64BackendConfig a64_cfg{};
  a64_cfg.install_exception_handler = true;
  a64_cfg.run_hir_passes_if_needed = true;
  a64_cfg.use_hardware_trap_instruction = false;
  if (!a64_backend_->Initialize(memory_.get(), a64_cfg)) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator failed to initialize A64Backend");
    ShutdownLocked();
    return false;
  }

  // 3b. Initialize Tier-2 Persistent Background AOT Cache (QOS_CLASS_UTILITY Efficiency cores).
  cpu::aot::AotCacheConfig aot_cfg = cpu::aot::AotCacheConfig::FromCVars();
  if (!config_.enable_aot_cache) {
    aot_cfg.enabled = false;
  }
  if (!config_.aot_cache_dir.empty()) {
    aot_cfg.cache_dir = config_.aot_cache_dir;
  }
  if (!aot_cache_.Initialize(a64_backend_.get(), aot_cfg)) {
    XELLO_LOG_WARN(base::LogCategory::kRuntime,
                   "Emulator failed to initialize AotCacheManager; continuing with Tier-1 JIT");
  }

  a64_backend_->SetTrapHandler([](cpu::ppc::PPCContext* /*ctx*/, std::uint32_t trap_code) {
    XELLO_LOG_WARN(base::LogCategory::kKernel,
                   "Guest PPC trap instruction executed (word=0x{:08X})", trap_code);
    if (kernel::XThread* cur = kernel::XThread::GetCurrentThread(); cur != nullptr) {
      cur->Terminate(kernel::x_status_unsuccessful);
    }
  });

  // 4. Initialize GPU, Audio, and Input backends (pure abstract interfaces).
  if (config_.graphics_factory) {
    graphics_system_ = config_.graphics_factory();
  } else if (config_.gpu_backend == GpuBackendKind::kMetal4) {
    const auto caps = gpu::metal4::ProbeMetal4Capabilities();
    if (!caps.has_device) {
      XELLO_LOG_WARN(base::LogCategory::kRuntime,
                     "No Metal GPU device available in current environment; falling back to "
                     "NullGraphicsSystem");
      gpu::NullGraphicsConfig gpu_cfg{};
      gpu_cfg.enable_vblank_thread = config_.enable_vblank_thread;
      graphics_system_ = std::make_unique<gpu::NullGraphicsSystem>(gpu_cfg);
    } else {
      gpu::metal4::Metal4GraphicsConfig metal4_cfg{};
      metal4_cfg.enable_vblank_thread = config_.enable_vblank_thread;
      metal4_cfg.shader_cache_dir = config_.shader_cache_dir;
      auto& cvars = base::CVarRegistry::Instance();
      if (const auto cap_frame = cvars.Get<std::int64_t>("gpu.capture_frame");
          cap_frame.has_value() && *cap_frame >= 0) {
        metal4_cfg.capture_frame = static_cast<std::uint64_t>(*cap_frame);
      }
      if (const auto cap_out = cvars.Get<std::string>("gpu.capture_output");
          cap_out.has_value() && !cap_out->empty()) {
        metal4_cfg.capture_output_path = *cap_out;
      }
      graphics_system_ = std::make_unique<gpu::metal4::Metal4GraphicsSystem>(metal4_cfg);
    }
  } else {
    gpu::NullGraphicsConfig gpu_cfg{};
    gpu_cfg.enable_vblank_thread = config_.enable_vblank_thread;
    graphics_system_ = std::make_unique<gpu::NullGraphicsSystem>(gpu_cfg);
  }
  if (graphics_system_ == nullptr || !graphics_system_->Initialize(memory_.get())) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator failed to initialize IGraphicsSystem");
    ShutdownLocked();
    return false;
  }

  if (config_.audio_factory) {
    audio_system_ = config_.audio_factory();
  } else if (config_.audio_backend == AudioBackendKind::kAuhal) {
    (void)apu::RegisterApuCVars();
    apu::AuhalAudioConfig auhal_cfg{};
    auhal_cfg.enable_pump_thread = config_.enable_audio_pump;
    audio_system_ = std::make_unique<apu::AuhalAudioSystem>(auhal_cfg);
  } else {
    apu::NullAudioConfig audio_cfg{};
    audio_cfg.enable_pump_thread = config_.enable_audio_pump;
    audio_system_ = std::make_unique<apu::NullAudioSystem>(audio_cfg);
  }
  if (audio_system_ == nullptr || !audio_system_->Initialize(memory_.get())) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator failed to initialize IAudioSystem");
    ShutdownLocked();
    return false;
  }

  if (config_.input_factory) {
    input_system_ = config_.input_factory();
  } else if (config_.input_backend == InputBackendKind::kGameController) {
    hid::EnsureHidCVarsRegistered();
    hid::MacInputConfig mac_input_cfg{};
    input_system_ = std::make_unique<hid::MacInputSystem>(mac_input_cfg);
  } else {
    input_system_ = std::make_unique<hid::NullInputSystem>();
  }
  if (input_system_ == nullptr || !input_system_->Initialize()) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator failed to initialize IInputSystem");
    ShutdownLocked();
    return false;
  }

  // 5. Initialize KernelState (attaches HleThunkDispatcher + lazy ResolveAndCompileGuestFunction).
  kernel_state_ = std::make_unique<kernel::KernelState>();
  kernel::KernelConfig kcfg{};
  kcfg.memory = memory_.get();
  kcfg.vfs = vfs_.get();
  kcfg.a64_backend = a64_backend_.get();
  kcfg.graphics_system = graphics_system_.get();
  kcfg.audio_system = audio_system_.get();
  kcfg.input_system = input_system_.get();
  kcfg.register_default_metadata = true;
  kcfg.install_default_resolve_callback = true;
  if (!kernel_state_->Initialize(kcfg)) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator failed to initialize KernelState");
    ShutdownLocked();
    return false;
  }

  // Wrap lazy JIT resolution to feed Tier-2 AOT CFG profiling (zero lock contention on hot path).
  if (aot_cache_.IsInitialized()) {
    a64_backend_->SetResolveCallback([this](std::uint32_t guest_addr) -> void* {
      if (kernel_state_ == nullptr) {
        return nullptr;
      }
      void* host_code = kernel_state_->ResolveAndCompileGuestFunction(guest_addr);
      if (host_code != nullptr && !kernel_state_->hle_dispatcher().IsThunkAddress(guest_addr)) {
        (void)aot_cache_.RecordFunctionEntry(guest_addr);
        if ((resolve_calls_since_enqueue_.fetch_add(1U, std::memory_order_relaxed) & 15U) == 15U) {
          (void)aot_cache_.EnqueueHotFunctions(16U);
        }
      }
      return host_code;
    });
  }

  // 6. Register complete HLE export suites (xboxkrnl.exe, xam.xex, xbdm.xex).
  kernel::xboxkrnl::RegisterXboxkrnlExports(*kernel_state_);

  kernel::xam::XamConfig xam_cfg{};
  xam_cfg.content_root = config_.content_root;
  if (!config_.dlc_dir.empty()) {
    std::error_code ec;
    if (fs::is_directory(config_.dlc_dir, ec)) {
      xam_cfg.dlc_search_dirs.push_back(config_.dlc_dir);
    }
  }
  if (!config_.system_update_dir.empty()) {
    std::error_code ec;
    if (fs::is_directory(config_.system_update_dir, ec)) {
      xam_cfg.optional_system_update_dir = config_.system_update_dir;
    }
  }
  (void)kernel::xam::RegisterXamExports(*kernel_state_, xam_cfg);
  (void)kernel::xbdm::RegisterXbdmExports(*kernel_state_);

  if (const kernel::xam::XamState* xam_state = kernel::xam::FindXamState(*kernel_state_);
      xam_state != nullptr) {
    dlc_packages_found_.store(
        static_cast<std::uint32_t>(xam_state->content_manager().DiscoveredDlcCount()),
        std::memory_order_release);
  }

  // 7. Load optional load-time binary patches directory (*.patch.toml).
  if (!config_.patches_dir.empty()) {
    std::error_code ec;
    if (fs::is_directory(config_.patches_dir, ec)) {
      const PatchDirectoryLoadResult patch_load = patcher_.LoadDirectory(config_.patches_dir);
      XELLO_LOG_INFO(base::LogCategory::kRuntime, "Loaded {} patch(es) from {} file(s) in '{}'",
                     patch_load.patches_loaded, patch_load.files_loaded,
                     config_.patches_dir.string());
    }
  }

  initialized_.store(true, std::memory_order_release);
  return true;
}

void Emulator::Shutdown() {
  // Signal any in-flight ExecuteLoadedTitle() poll loop before acquiring the exclusive lifecycle
  // lock so concurrent Shutdown() during LaunchTitle() wakes and drains promptly without deadlock.
  shutdown_requested_.store(true, std::memory_order_release);
  ExclusiveLifecycleLock lifecycle_lock(*this);
  ShutdownLocked();
}

void Emulator::ShutdownLocked() {
  XELLO_SIGNPOST_SCOPE(base::LogCategory::kRuntime, "emulator_shutdown");

  const bool has_any_subsystem = initialized_.load(std::memory_order_acquire) ||
                                 kernel_state_ != nullptr || audio_system_ != nullptr ||
                                 graphics_system_ != nullptr || input_system_ != nullptr ||
                                 aot_cache_.IsInitialized() || a64_backend_ != nullptr ||
                                 vfs_ != nullptr || memory_ != nullptr;
  if (!has_any_subsystem) {
    return;
  }

  initialized_.store(false, std::memory_order_release);

  // Deterministic strict reverse-dependency teardown guaranteeing 0 UAFs and 0 leaked threads:
  // (1) Request title termination, stop timers, drain/join ALL guest threads (loop until
  //     GetAllThreads() is empty), and stop DPC delivery while all subsystems remain live.
  if (kernel_state_ != nullptr) {
    const std::uint32_t exit_code =
        kernel_state_->IsTitleTerminationRequested() ? kernel_state_->title_exit_code() : 0U;
    kernel_state_->RequestTitleTermination(exit_code);
    kernel_state_->timer_wheel().Shutdown();
    DrainAndJoinGuestThreads(*kernel_state_, exit_code);
    kernel_state_->dpc_dispatcher().Shutdown();
    kernel::xam::StopXamTasks(*kernel_state_);
    // Re-drain in case a final in-flight DPC/task spawned a guest thread before shutdown completed.
    DrainAndJoinGuestThreads(*kernel_state_, exit_code);
  }

  // (2) Shut down Audio and Graphics (draining AUHAL/XAudio2 pump & VBlank/DisplayLink/present
  //     callbacks) BEFORE KernelState and Memory are destroyed.
  if (audio_system_ != nullptr) {
    audio_system_->Shutdown();
    if (kernel_state_ != nullptr) {
      kernel_state_->SetAudioSystem(nullptr);
    }
    audio_system_.reset();
  }

  if (graphics_system_ != nullptr) {
    graphics_system_->Shutdown();
    if (kernel_state_ != nullptr) {
      kernel_state_->SetGraphicsSystem(nullptr);
    }
    graphics_system_.reset();
  }

  // (3) Shut down Tier-2 AOT cache (joins Efficiency-core worker & flushes .xlaot) and Tier-1
  //     A64Backend before KernelState and Memory are destroyed.
  if (kernel_state_ != nullptr) {
    kernel_state_->AttachA64Backend(nullptr, /*install_resolve_callback=*/false);
  }
  if (a64_backend_ != nullptr && a64_backend_->IsInitialized()) {
    a64_backend_->SetResolveCallback({});
    a64_backend_->SetExternCallHandler({});
    a64_backend_->SetTrapHandler({});
  }
  if (aot_cache_.IsInitialized()) {
    aot_cache_.Shutdown();
  }
  if (a64_backend_ != nullptr) {
    a64_backend_->Shutdown();
    a64_backend_.reset();
  }

  // (4) Shut down Input backend before KernelState and Memory.
  if (input_system_ != nullptr) {
    input_system_->Shutdown();
    if (kernel_state_ != nullptr) {
      kernel_state_->SetInputSystem(nullptr);
    }
    input_system_.reset();
  }

  // (5) Tear down XAM -> KernelState -> xboxkrnl -> VFS -> Memory last.
  if (kernel_state_ != nullptr) {
    kernel::xam::ShutdownXam(*kernel_state_);
    kernel_state_->Shutdown();
    kernel::xboxkrnl::ShutdownXboxkrnlExports(*kernel_state_);
    kernel_state_.reset();
  }

  vfs_.reset();

  if (memory_ != nullptr) {
    memory_->Shutdown();
    memory_.reset();
  }

  {
    std::scoped_lock lock(presentation_mutex_);
    layer_attached_ = false;
    hdr_edr_active_ = false;
    attached_metal_layer_ = nullptr;
  }

  patcher_.Clear();
  dlc_packages_found_.store(0U, std::memory_order_release);
  title_launched_.store(false, std::memory_order_release);
}

void Emulator::RegisterUnresolvedImportStubs() {
  if (kernel_state_ == nullptr) {
    return;
  }

  bool added_stub = false;
  kernel::ModuleManager& mod_mgr = kernel_state_->module_manager();
  kernel::HleThunkDispatcher& disp = kernel_state_->hle_dispatcher();

  for (const auto& mod : mod_mgr.modules()) {
    for (const kernel::XexImportEntry& imp : mod->imports()) {
      if (imp.resolved && (!imp.is_variable || imp.resolved_target_addr != 0U)) {
        continue;
      }
      if (!imp.is_variable) {
        (void)disp.RegisterHandler(imp.library_name, imp.ordinal, {}, nullptr);
        added_stub = true;
      } else {
        const std::uint32_t dummy_addr = kernel_state_->AllocateKernelMemory(64U, 16U);
        if (dummy_addr != 0U) {
          (void)disp.RegisterVariable(imp.library_name, imp.ordinal,
                                      "unimpl_var_" + std::to_string(imp.ordinal), dummy_addr);
          added_stub = true;
        }
      }
    }
  }

  if (added_stub) {
    kernel::XexKeyRing key_ring;
    (void)key_ring.LoadFromDefaultLocations(config_.retail_key_hex);
    for (const auto& mod : mod_mgr.modules()) {
      (void)mod_mgr.ResolveImports(*mod, vfs_.get(), &key_ring);
    }
  }
}

void Emulator::UpdateLoadedImageKernelVariables(const kernel::XexModule& mod) {
  if (kernel_state_ == nullptr || memory_ == nullptr || !memory_->IsInitialized()) {
    return;
  }

  const kernel::ExportResolver& resolver = kernel_state_->export_resolver();
  const std::string image_name = mod.name().empty() ? std::string("default.xex") : mod.name();
  const std::string full_device_path = std::string(vfs::kCdromDevicePath) + "\\" + image_name;

  if (const kernel::ExportEntry* entry = resolver.FindExport("xboxkrnl.exe", 0x01AFU);
      entry != nullptr && entry->guest_address != 0U) {
    (void)kernel::WriteGuestString(*memory_, entry->guest_address, full_device_path, 256U);
  }
  if (const kernel::ExportEntry* entry = resolver.FindExport("xboxkrnl.exe", 0x01AEU);
      entry != nullptr && entry->guest_address != 0U) {
    (void)kernel::WriteGuestString(*memory_, entry->guest_address, image_name, 512U);
  }
}

BootReport Emulator::LaunchTitle(const std::filesystem::path& path, std::uint32_t run_timeout_ms) {
  XELLO_SIGNPOST_SCOPE(base::LogCategory::kRuntime, "emulator_launch_title");

  BootReport report{};
  report.title_path = path.string();

  bool expected_running = false;
  if (!launch_in_progress_.compare_exchange_strong(expected_running, true,
                                                   std::memory_order_acq_rel)) {
    report.stop_reason = "launch_already_in_progress";
    return report;
  }
  struct LaunchInProgressGuard {
    std::atomic<bool>& flag;
    ~LaunchInProgressGuard() { flag.store(false, std::memory_order_release); }
  } launch_guard{launch_in_progress_};

  // Lifecycle transition: acquire exclusive lock to check initialization and, if a prior title
  // ran on this Emulator instance, cleanly reinitialize all subsystems without self-deadlocking.
  {
    ExclusiveLifecycleLock excl_lock(*this);
    report.dlc_packages_found = dlc_packages_found_.load(std::memory_order_acquire);
    if (!initialized_.load(std::memory_order_acquire) ||
        shutdown_requested_.load(std::memory_order_acquire)) {
      report.stop_reason = "emulator_not_initialized";
      return report;
    }

    if (title_launched_.load(std::memory_order_acquire)) {
      const EmulatorConfig saved_cfg = config_;
      if (!InitializeLocked(saved_cfg)) {
        report.stop_reason = "reinitialize_failed";
        return report;
      }
      report.dlc_packages_found = dlc_packages_found_.load(std::memory_order_acquire);
    }
  }

  // Hold shared lifecycle lock across loading & execution so HUD/telemetry/config accessors can
  // poll concurrently while Shutdown() waits for ExecuteLoadedTitle() to exit promptly.
  SharedLifecycleLock lifecycle_lock(*this);
  if (!initialized_.load(std::memory_order_acquire) ||
      shutdown_requested_.load(std::memory_order_acquire)) {
    report.stop_reason = "emulator_not_initialized";
    return report;
  }

  std::error_code ec;
  if (!fs::exists(path, ec)) {
    report.stop_reason = "path_not_found";
    return report;
  }

  kernel::XexKeyRing key_ring;
  (void)key_ring.LoadFromDefaultLocations(config_.retail_key_hex);

  kernel::XexLoadResult load_res{};
  kernel::XexModule* primary_mod = nullptr;
  std::string package_format;

  const bool is_direct_xex =
      fs::is_regular_file(path, ec) && ToLowerAscii(path.extension().string()) == ".xex";

  if (is_direct_xex) {
    package_format = "xex2";
    if (path.has_parent_path() && vfs_->ResolvePath(R"(game:\)") == nullptr) {
      (void)vfs_->AutoMountPackage(path.parent_path(), vfs::kCdromDevicePath,
                                   /*host_dir_read_only=*/true);
    }
    primary_mod = kernel_state_->module_manager().LoadModuleFromHostFile(path, key_ring, &load_res);
  } else {
    const vfs::AutoMountResult mount =
        vfs_->AutoMountPackage(path, vfs::kCdromDevicePath, /*host_dir_read_only=*/true);
    if (mount.status != vfs::VfsStatus::kSuccess || mount.device == nullptr) {
      report.stop_reason = "mount_failed:" + std::string(vfs::ToString(mount.status));
      return report;
    }
    package_format = mount.format_name;
    const std::string xex_vfs_path = FindPrimaryXexVfsPath(*vfs_, mount.device);
    if (xex_vfs_path.empty()) {
      report.package_format = package_format;
      report.stop_reason = "no_primary_xex_found";
      return report;
    }
    primary_mod =
        kernel_state_->module_manager().LoadModuleFromVfs(xex_vfs_path, *vfs_, key_ring, &load_res);
  }

  if (primary_mod == nullptr || !load_res.ok() || !primary_mod->is_loaded()) {
    report.package_format = package_format;
    report.stop_reason = "xex_load_failed:" + std::string(kernel::ToString(load_res.status));
    if (!load_res.error_detail.empty()) {
      report.stop_reason += " (" + load_res.error_detail + ")";
    }
    return report;
  }

  return ExecuteLoadedTitle(primary_mod, path.string(), std::move(package_format), run_timeout_ms);
}

BootReport Emulator::LaunchXexBuffer(std::string_view module_name,
                                     std::span<const std::byte> xex_bytes,
                                     std::uint32_t run_timeout_ms) {
  XELLO_SIGNPOST_SCOPE(base::LogCategory::kRuntime, "emulator_launch_xex_buffer");

  BootReport report{};
  report.title_path = std::string(module_name);
  report.package_format = "xex2-memory";

  bool expected_running = false;
  if (!launch_in_progress_.compare_exchange_strong(expected_running, true,
                                                   std::memory_order_acq_rel)) {
    report.stop_reason = "launch_already_in_progress";
    return report;
  }
  struct LaunchInProgressGuard {
    std::atomic<bool>& flag;
    ~LaunchInProgressGuard() { flag.store(false, std::memory_order_release); }
  } launch_guard{launch_in_progress_};

  SharedLifecycleLock lifecycle_lock(*this);
  report.dlc_packages_found = dlc_packages_found_.load(std::memory_order_acquire);

  if (!initialized_.load(std::memory_order_acquire) ||
      shutdown_requested_.load(std::memory_order_acquire)) {
    report.stop_reason = "emulator_not_initialized";
    return report;
  }

  kernel::XexKeyRing key_ring;
  (void)key_ring.LoadFromDefaultLocations(config_.retail_key_hex);

  kernel::XexLoadResult load_res{};
  kernel::XexModule* primary_mod = kernel_state_->module_manager().LoadModuleFromBuffer(
      module_name, xex_bytes, key_ring, &load_res);
  if (primary_mod == nullptr || !load_res.ok() || !primary_mod->is_loaded()) {
    report.stop_reason = "xex_load_failed:" + std::string(kernel::ToString(load_res.status));
    if (!load_res.error_detail.empty()) {
      report.stop_reason += " (" + load_res.error_detail + ")";
    }
    return report;
  }

  return ExecuteLoadedTitle(primary_mod, std::string(module_name), "xex2-memory", run_timeout_ms);
}

BootReport Emulator::ExecuteLoadedTitle(kernel::XexModule* primary_module, std::string title_path,
                                        std::string package_format, std::uint32_t run_timeout_ms) {
  const auto t_start = std::chrono::steady_clock::now();
  title_launched_.store(true, std::memory_order_release);

  BootReport report{};
  report.title_path = std::move(title_path);
  report.package_format = std::move(package_format);
  report.title_id = primary_module->title_id();
  report.media_id = primary_module->media_id();
  report.entry_point = primary_module->entry_point();
  report.dlc_packages_found = dlc_packages_found_.load(std::memory_order_acquire);

  kernel_state_->set_executable_module(primary_module);
  kernel_state_->set_title_id(primary_module->title_id());
  kernel_state_->set_media_id(primary_module->media_id());
  UpdateLoadedImageKernelVariables(*primary_module);

  // 1. Resolve all imports (including dependent guest DLLs) & patch thunks/variables cleanly.
  kernel::XexKeyRing key_ring;
  (void)key_ring.LoadFromDefaultLocations(config_.retail_key_hex);
  (void)kernel_state_->module_manager().ResolveImports(*primary_module, vfs_.get(), &key_ring);

  // Count authentic implemented HLE imports vs unimplemented/unresolved before installing safe
  // unimplemented tracking thunks for any remaining unresolved imports.
  for (const auto& mod : kernel_state_->module_manager().modules()) {
    for (const kernel::XexImportEntry& imp : mod->imports()) {
      const kernel::ExportEntry* entry =
          kernel_state_->export_resolver().FindExport(imp.library_name, imp.ordinal);
      if (entry != nullptr && entry->implemented) {
        ++report.resolved_hle_imports;
      } else {
        ++report.unresolved_imports;
      }
    }
  }
  RegisterUnresolvedImportStubs();

  // 2. Load optional per-TitleID profile (profiles/<TITLE_ID>.toml) and apply matching binary
  //    patches (*.patch.toml) before entering guest code, then re-sync live subsystem settings
  //    so profile-overridden CVars (`gpu.upscaler`, `gpu.hdr_edr`, `gpu.target_fps`,
  //    `gpu.frame_interpolation`, `gpu.readback_mode`, `gpu.edram_mode`, `xam.license_mask`,
  //    `apu.mute`, `hid.rumble`) take effect immediately.
  if (!config_.profiles_dir.empty() && primary_module->title_id() != 0U) {
    const TitleProfileLoadResult prof =
        TitleProfile::LoadForTitle(config_.profiles_dir, primary_module->title_id());
    if (prof.ok) {
      (void)prof.profile.ApplyTo(base::CVarRegistry::Instance());
      SyncRuntimeCVarsToSubsystems(
          /*sync_explicit_readback=*/prof.profile.FindCVar("gpu.readback_mode") != nullptr);
      if (prof.profile.FindCVar("xam.license_mask") != nullptr && kernel_state_ != nullptr) {
        kernel::xam::GetXamState(*kernel_state_).content_manager().ResetLicenseMaskToCVar();
      }
      XELLO_LOG_INFO(base::LogCategory::kRuntime, "Applied TitleProfile '{}' ({:08X})",
                     prof.profile.title_name, primary_module->title_id());
    }
  }

  const PatchApplyResult patch_res = patcher_.ApplyPatchesForTitle(
      *memory_, primary_module->title_id(), primary_module->headers().sha256_hex);
  report.applied_patches = static_cast<std::uint32_t>(patch_res.patches_applied);

  telemetry_.Reset(primary_module->title_id(), primary_module->media_id());
  telemetry_.SetAppliedPatches(patch_res.patches_applied, patch_res.bytes_written);

  // 2b. Phase 8 Tier-2 AOT Cache (.pdata registration + single-shot MAP_JIT warm-boot load) &
  //     Persistent Metal 4.1 Shader Archive open.
  if (aot_cache_.IsInitialized()) {
    std::vector<cpu::aot::PdataFunctionRange> pdata_ranges;
    for (const auto& mod : kernel_state_->module_manager().modules()) {
      pdata_ranges.reserve(pdata_ranges.size() + mod->pdata_functions().size());
      for (const kernel::PdataFunction& fn : mod->pdata_functions()) {
        if (fn.begin_address != 0U && fn.end_address > fn.begin_address) {
          pdata_ranges.push_back(cpu::aot::PdataFunctionRange{
              .start_addr = fn.begin_address,
              .end_addr = fn.end_address,
          });
        }
      }
    }
    if (!pdata_ranges.empty()) {
      aot_cache_.RegisterPdataFunctions(pdata_ranges);
    }

    const std::array<std::uint8_t, 32> xex_sha256 = DeriveModuleSha256(*primary_module);
    const cpu::aot::AotLoadResult warm_res = aot_cache_.TryLoadWarmCache(xex_sha256);
    report.aot_warm_cache_loaded = warm_res.ok;
    report.aot_warm_loaded_functions = warm_res.loaded_function_count;
    report.aot_warm_load_ms = warm_res.warm_load_ms;
  }

  auto* metal4_gfx = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
  if (metal4_gfx != nullptr && primary_module->title_id() != 0U) {
    (void)metal4_gfx->OpenTitleShaderArchive(primary_module->title_id(), config_.shader_cache_dir);
    if (const gpu::metal4::PipelineCache* pcache = metal4_gfx->pipeline_cache();
        pcache != nullptr) {
      const gpu::metal4::PipelineCacheStats pstats = pcache->Stats();
      report.shader_archive_loaded = pstats.archive_loaded;
      report.shader_archive_load_ms = pstats.archive_load_ms;
    }
  }

  if (primary_module->entry_point() == 0U) {
    report.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start)
            .count();
    report.stop_reason = "no_entry_point";
    return report;
  }

  if (aot_cache_.IsInitialized()) {
    (void)aot_cache_.RecordFunctionEntry(primary_module->entry_point());
  }

  // Snapshot pre-launch compiled function count (excludes pre-compiled HLE stubs).
  const std::uint64_t pre_launch_compiled = a64_backend_->stats().functions_compiled;

  // 3. Spawn primary guest XThread at entry_point on Xenon hardware thread 0.
  kernel::XThreadCreateParams main_params{};
  main_params.stack_size = (primary_module->headers().default_stack_size != 0U)
                               ? primary_module->headers().default_stack_size
                               : kernel::default_thread_stack_size;
  main_params.creation_flags = 0U;
  main_params.start_address = primary_module->entry_point();
  main_params.start_param = 0U;
  main_params.hardware_thread = 0U;
  main_params.name = "xello-main";

  auto main_thread =
      kernel::MakeObject<kernel::XThread>(kernel_state_.get(), std::move(main_params));
  if (!main_thread->Create(/*register_in_kernel=*/true)) {
    report.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start)
            .count();
    report.stop_reason = "main_thread_create_failed";
    return report;
  }

  // 4. Wait until clean title termination, main+worker exit, guarded guest fault, or timeout.
  const auto run_start = std::chrono::steady_clock::now();
  const bool has_timeout = (run_timeout_ms > 0U);
  const auto deadline = run_start + std::chrono::milliseconds(run_timeout_ms);
  std::uint32_t observed_peak_threads = 1U;

  while (true) {
    const auto active = static_cast<std::uint32_t>(kernel_state_->ActiveThreadCount());
    observed_peak_threads = std::max(observed_peak_threads, active);
    telemetry_.SetGuestThreadsActive(active);

    if (shutdown_requested_.load(std::memory_order_acquire)) {
      report.stop_reason = "shutdown_requested";
      kernel_state_->RequestTitleTermination(0U);
      break;
    }

    // Check fatal guest faults on EVERY poll tick so a worker-thread fault aborts promptly
    // instead of spinning until run_timeout_ms expires.
    if (kernel_state_->has_guest_fault()) {
      report.stop_reason = "guest_fault";
      kernel_state_->RequestTitleTermination(kernel::x_status_unsuccessful);
      break;
    }

    if (kernel_state_->IsTitleTerminationRequested()) {
      report.stop_reason = "title_terminated";
      break;
    }

    if (main_thread->is_terminated() && active == 0U) {
      report.stop_reason = "main_thread_exit";
      break;
    }

    if (has_timeout && std::chrono::steady_clock::now() >= deadline) {
      report.stop_reason = "timeout";
      kernel_state_->RequestTitleTermination(0U);
      break;
    }

    std::chrono::nanoseconds slice = std::chrono::milliseconds(5);
    if (has_timeout) {
      const auto remaining = deadline - std::chrono::steady_clock::now();
      if (remaining <= std::chrono::nanoseconds::zero()) {
        continue;
      }
      slice = std::min<std::chrono::nanoseconds>(slice, remaining);
    }
    if (!main_thread->is_terminated()) {
      (void)main_thread->Wait(static_cast<std::uint64_t>(slice.count()), /*alertable=*/false);
    } else {
      std::this_thread::sleep_for(
          std::min<std::chrono::nanoseconds>(slice, std::chrono::milliseconds(1)));
    }
  }

  // 5. Deterministically stop & join all guest threads in a loop until GetAllThreads() is empty
  //    before snapshotting final telemetry.
  const std::uint32_t final_exit_code = kernel_state_->IsTitleTerminationRequested()
                                            ? kernel_state_->title_exit_code()
                                            : main_thread->exit_code();

  if (kernel_state_->ActiveThreadCount() > 0U || !kernel_state_->GetAllThreads().empty()) {
    kernel_state_->RequestTitleTermination(final_exit_code);
  }

  DrainAndJoinGuestThreads(*kernel_state_, final_exit_code);
  main_thread->Join();
  main_thread->CleanupGuestResources();
  main_thread.Reset();

  if (aot_cache_.IsInitialized()) {
    (void)aot_cache_.EnqueueHotFunctions(32U);
  }
  if (metal4_gfx != nullptr) {
    (void)metal4_gfx->FlushTitleShaderArchiveAsync();
  }

  // 6. Populate BootReport & TelemetryCollector.
  const auto t_end = std::chrono::steady_clock::now();
  report.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
  report.exit_code = final_exit_code;

  const std::uint64_t post_launch_compiled = a64_backend_->stats().functions_compiled;
  report.compiled_functions = (post_launch_compiled >= pre_launch_compiled)
                                  ? (post_launch_compiled - pre_launch_compiled)
                                  : post_launch_compiled;
  report.hle_calls_total = kernel_state_->hle_dispatcher().TotalDispatchedCalls();
  report.swaps = graphics_system_->swap_count();
  report.vblanks = graphics_system_->vblank_count();
  report.audio_frames = audio_system_->frames_submitted();

  report.threads_created =
      std::max<std::uint32_t>(kernel_state_->total_threads_created(),
                              static_cast<std::uint32_t>(kernel_state_->RegisteredThreadCount()));
  report.max_concurrent_threads =
      std::max<std::uint32_t>(observed_peak_threads, kernel_state_->max_concurrent_threads());

  const std::vector<kernel::UnimplementedOrdinalHit> raw_unimpl =
      kernel_state_->hle_dispatcher().UnimplementedOrdinals();
  report.unimplemented_ordinals.reserve(raw_unimpl.size());
  for (const kernel::UnimplementedOrdinalHit& hit : raw_unimpl) {
    report.unimplemented_ordinals.push_back(UnimplementedOrdinalStat{
        .library = hit.library,
        .ordinal = hit.ordinal,
        .name = hit.name,
        .hit_count = hit.hit_count,
    });
  }
  // Sort unimplemented ordinals by frequency descending (tie-break by library, then ordinal).
  std::ranges::sort(report.unimplemented_ordinals,
                    [](const UnimplementedOrdinalStat& a, const UnimplementedOrdinalStat& b) {
                      if (a.hit_count != b.hit_count) {
                        return a.hit_count > b.hit_count;
                      }
                      if (a.library != b.library) {
                        return a.library < b.library;
                      }
                      return a.ordinal < b.ordinal;
                    });

  if (kernel_state_->has_guest_fault()) {
    const kernel::GuestFaultSummary fault = kernel_state_->guest_fault();
    report.crashed = true;
    const auto sym = a64_backend_->symbol_table().LookupHostPc(fault.host_pc);
    report.stop_reason = "guest_fault(sig=" + std::to_string(fault.signal_number) +
                         ",guest=" + FormatHex32(fault.guest_addr) +
                         ",tid=" + std::to_string(fault.thread_id);
    if (sym.has_value()) {
      report.stop_reason += ",fn=" + FormatHex32(sym->guest_addr);
    }
    report.stop_reason.push_back(')');
  }

  telemetry_.SetGuestThreadsActive(0U);
  telemetry_.SetCompiledFunctions(report.compiled_functions);
  telemetry_.SetSwapCount(report.swaps);
  telemetry_.SetVBlankCount(report.vblanks);
  telemetry_.SetAudioFrames(report.audio_frames);
  telemetry_.SetUnimplementedOrdinals(report.unimplemented_ordinals.size());

  report.ok = true;
  return report;
}

xello::memory::Memory* Emulator::memory() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  return memory_.get();
}

xello::vfs::VirtualFileSystem* Emulator::vfs() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  return vfs_.get();
}

xello::cpu::a64::A64Backend* Emulator::a64_backend() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  return a64_backend_.get();
}

xello::kernel::KernelState* Emulator::kernel_state() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  return kernel_state_.get();
}

xello::gpu::IGraphicsSystem* Emulator::graphics_system() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  return graphics_system_.get();
}

xello::apu::IAudioSystem* Emulator::audio_system() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  return audio_system_.get();
}

xello::hid::IInputSystem* Emulator::input_system() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  return input_system_.get();
}

std::size_t Emulator::InvalidateGuestCodeRange(std::uint32_t guest_addr, std::uint32_t size) {
  if (size == 0U) {
    return 0U;
  }
  SharedLifecycleLock lifecycle_lock(*this);
  std::size_t invalidated = 0U;
  if (aot_cache_.IsInitialized()) {
    invalidated += aot_cache_.InvalidateGuestRange(guest_addr, size);
  }
  if (a64_backend_ != nullptr && a64_backend_->IsInitialized()) {
    invalidated += a64_backend_->InvalidateGuestRange(guest_addr, size);
  }
  return invalidated;
}

void Emulator::SyncRuntimeCVarsToSubsystems(bool sync_explicit_readback) {
  auto& cvars = base::CVarRegistry::Instance();
  const gpu::metal4::MetalFxCVarSettings fx_cvars = gpu::metal4::GetMetalFxCVarSettings();
  const gpu::metal4::UpscalerMode upscaler = gpu::metal4::ParseUpscalerMode(fx_cvars.upscaler);
  const bool frame_interp = fx_cvars.frame_interpolation;
  const bool hdr_edr = fx_cvars.hdr_edr;
  const std::uint32_t target_fps =
      (fx_cvars.target_fps <= 0) ? 0U : static_cast<std::uint32_t>(fx_cvars.target_fps);

  void* attached_layer = nullptr;
  {
    std::scoped_lock lock(presentation_mutex_);
    upscaler_mode_ = upscaler;
    frame_interpolation_enabled_ = frame_interp;
    hdr_edr_enabled_ = hdr_edr;
    target_fps_ = target_fps;
    attached_layer = attached_metal_layer_;
  }

  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    metal4->SetUpscalerMode(upscaler);
    metal4->SetFrameInterpolationEnabled(frame_interp);
    metal4->SetHdrEdrEnabled(hdr_edr);
    metal4->SetTargetFps(target_fps);
    if (sync_explicit_readback) {
      if (const auto rb = cvars.Get<std::string>("gpu.readback_mode"); rb.has_value()) {
        metal4->SetReadbackMode(gpu::metal4::ParseReadbackMode(*rb));
      }
    }
  } else {
    gpu::metal4::DisplayLayerConfig cfg{};
    cfg.request_hdr_edr = hdr_edr;
    cfg.display_max_edr_headroom = gpu::metal4::QuerySystemMaxEdrHeadroom();
    const gpu::metal4::ResolvedDisplayLayerConfig resolved =
        (attached_layer != nullptr)
            ? gpu::metal4::ConfigureMetalLayerForPresentation(attached_layer, nullptr, cfg)
            : gpu::metal4::ResolveDisplayLayerConfig(cfg);
    std::scoped_lock lock(presentation_mutex_);
    hdr_edr_active_ = resolved.edr_active;
    max_edr_headroom_ = resolved.effective_max_edr_headroom;
  }

  if (audio_system_ != nullptr) {
    if (const auto muted = cvars.Get<bool>("apu.mute"); muted.has_value()) {
      audio_system_->SetMuted(*muted);
    }
  }

  if (auto* mac_hid = dynamic_cast<hid::MacInputSystem*>(input_system_.get()); mac_hid != nullptr) {
    if (const auto rumble = cvars.Get<bool>("hid.rumble"); rumble.has_value()) {
      mac_hid->SetRumbleEnabled(*rumble);
    }
  }
}

void Emulator::SetUpscalerMode(gpu::metal4::UpscalerMode mode) {
  SharedLifecycleLock lifecycle_lock(*this);
  {
    std::scoped_lock lock(presentation_mutex_);
    upscaler_mode_ = mode;
  }
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    metal4->SetUpscalerMode(mode);
  }
}

gpu::metal4::UpscalerMode Emulator::GetUpscalerMode() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  if (const auto* metal4 =
          dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    return metal4->GetUpscalerMode();
  }
  std::scoped_lock lock(presentation_mutex_);
  return upscaler_mode_;
}

void Emulator::SetFrameInterpolationEnabled(bool enabled) {
  SharedLifecycleLock lifecycle_lock(*this);
  {
    std::scoped_lock lock(presentation_mutex_);
    frame_interpolation_enabled_ = enabled;
  }
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    metal4->SetFrameInterpolationEnabled(enabled);
  }
}

bool Emulator::IsFrameInterpolationEnabled() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  if (const auto* metal4 =
          dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    return metal4->IsFrameInterpolationEnabled();
  }
  std::scoped_lock lock(presentation_mutex_);
  return frame_interpolation_enabled_;
}

void Emulator::SetHdrEdrEnabled(bool enabled) {
  SharedLifecycleLock lifecycle_lock(*this);
  void* attached_layer = nullptr;
  {
    std::scoped_lock lock(presentation_mutex_);
    hdr_edr_enabled_ = enabled;
    attached_layer = attached_metal_layer_;
  }
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    metal4->SetHdrEdrEnabled(enabled);
    return;
  }
  gpu::metal4::DisplayLayerConfig cfg{};
  cfg.request_hdr_edr = enabled;
  cfg.display_max_edr_headroom = gpu::metal4::QuerySystemMaxEdrHeadroom();
  const gpu::metal4::ResolvedDisplayLayerConfig resolved =
      (attached_layer != nullptr)
          ? gpu::metal4::ConfigureMetalLayerForPresentation(attached_layer, nullptr, cfg)
          : gpu::metal4::ResolveDisplayLayerConfig(cfg);
  std::scoped_lock lock(presentation_mutex_);
  hdr_edr_active_ = resolved.edr_active;
  max_edr_headroom_ = resolved.effective_max_edr_headroom;
}

bool Emulator::IsHdrEdrEnabled() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  if (const auto* metal4 =
          dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    return metal4->IsHdrEdrEnabled();
  }
  std::scoped_lock lock(presentation_mutex_);
  return hdr_edr_enabled_;
}

void Emulator::SetTargetFps(std::uint32_t target_fps) {
  SharedLifecycleLock lifecycle_lock(*this);
  {
    std::scoped_lock lock(presentation_mutex_);
    target_fps_ = target_fps;
  }
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    metal4->SetTargetFps(target_fps);
  }
}

std::uint32_t Emulator::GetTargetFps() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  if (const auto* metal4 =
          dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    return metal4->GetTargetFps();
  }
  std::scoped_lock lock(presentation_mutex_);
  return target_fps_;
}

bool Emulator::AttachPresentationLayer(void* ca_metal_layer) {
  SharedLifecycleLock lifecycle_lock(*this);
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    const bool ok = metal4->AttachPresentationLayer(ca_metal_layer);
    std::scoped_lock lock(presentation_mutex_);
    attached_metal_layer_ = (ok && ca_metal_layer != nullptr) ? ca_metal_layer : nullptr;
    layer_attached_ = metal4->HasAttachedPresentationLayer();
    return ok;
  }

  gpu::metal4::DisplayLayerConfig cfg{};
  {
    std::scoped_lock lock(presentation_mutex_);
    cfg.request_hdr_edr = hdr_edr_enabled_;
  }
  cfg.display_max_edr_headroom = gpu::metal4::QuerySystemMaxEdrHeadroom();
  const gpu::metal4::ResolvedDisplayLayerConfig resolved =
      gpu::metal4::ConfigureMetalLayerForPresentation(ca_metal_layer, nullptr, cfg);
  {
    std::scoped_lock lock(presentation_mutex_);
    attached_metal_layer_ = ca_metal_layer;
    layer_attached_ = (ca_metal_layer != nullptr);
    hdr_edr_active_ = resolved.edr_active;
    max_edr_headroom_ = resolved.effective_max_edr_headroom;
  }
  return true;
}

void Emulator::DetachPresentationLayer() {
  SharedLifecycleLock lifecycle_lock(*this);
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    metal4->DetachPresentationLayer();
  }
  std::scoped_lock lock(presentation_mutex_);
  attached_metal_layer_ = nullptr;
  layer_attached_ = false;
  hdr_edr_active_ = false;
}

bool Emulator::HasAttachedPresentationLayer() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  if (const auto* metal4 =
          dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    return metal4->HasAttachedPresentationLayer();
  }
  std::scoped_lock lock(presentation_mutex_);
  return layer_attached_;
}

TelemetrySnapshot Emulator::CaptureTelemetry() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  TelemetrySnapshot snap =
      telemetry_.Capture(graphics_system_.get(), audio_system_.get(), input_system_.get(),
                         aot_cache_.IsInitialized() ? &aot_cache_ : nullptr);
  if (dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get()) == nullptr) {
    std::scoped_lock lock(presentation_mutex_);
    snap.upscaler_mode = static_cast<std::uint8_t>(upscaler_mode_);
    snap.frame_interpolation_enabled = frame_interpolation_enabled_;
    snap.hdr_edr_enabled = hdr_edr_enabled_;
    snap.hdr_edr_active = hdr_edr_active_;
    snap.layer_attached = layer_attached_;
    snap.target_fps = target_fps_;
    snap.max_edr_headroom = max_edr_headroom_;
    snap.shader_archive_enabled = gpu::metal4::IsShaderCacheEnabled();
  }
  return snap;
}

std::span<const std::string_view> Emulator::LinkedModules() noexcept {
  static const std::array<std::string_view, 14> modules = {
      base::ModuleName(),        memory::ModuleName(),   cpu::hir::ModuleName(),
      cpu::ppc::ModuleName(),    cpu::a64::ModuleName(), cpu::aot::ModuleName(),
      vfs::ModuleName(),         gpu::ModuleName(),      gpu::ucode::ModuleName(),
      gpu::metal4::ModuleName(), apu::ModuleName(),      hid::ModuleName(),
      kernel::ModuleName(),      ModuleName(),
  };
  return modules;
}

std::size_t Emulator::LinkedModuleCount() noexcept {
  return LinkedModules().size();
}

std::string_view ModuleName() noexcept {
  return "xello-runtime";
}

}  // namespace xello::runtime
