// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/kernel/export_resolver.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/object_table.h"
#include "xello/kernel/xobject.h"
#include "xello/kernel/xthread.h"
#include "xello/kernel/xtimer.h"
#include "xello/memory/guest_allocator.h"
#include "xello/memory/memory.h"
#include "xello/vfs/virtual_file_system.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Strict subsystem boundary: xello-kernel NEVER includes Metal, CoreAudio, GameController, or
// Network.framework headers — it holds only forward-declared abstract subsystem interfaces.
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

class XNotifyListener;

struct KernelConfig {
  memory::Memory* memory = nullptr;
  vfs::VirtualFileSystem* vfs = nullptr;
  cpu::a64::A64Backend* a64_backend = nullptr;
  gpu::IGraphicsSystem* graphics_system = nullptr;
  apu::IAudioSystem* audio_system = nullptr;
  hid::IInputSystem* input_system = nullptr;
  net::INetworkSystem* network_system = nullptr;

  // Dedicated O(1) TLSF guest kernel heap size (allocated below 0x82000000 in < 0xA0000000 VA).
  std::uint32_t kernel_heap_size = 16U * 1024U * 1024U;
  bool register_default_metadata = true;
  bool install_default_resolve_callback = true;

  // Optional writable host directories backing \Device\Harddisk0\Cache0 (cache:) and
  // \Device\Harddisk0\SystemAuxPartition (scratch:). When empty, KernelState mounts dedicated
  // ephemeral host temp directories (never inside games/) and cleans them up on Shutdown().
  std::filesystem::path cache_root;
  std::filesystem::path scratch_root;
};

// Header-clean summary of the first guarded guest fault/trap recorded on any XThread.
struct GuestFaultSummary {
  bool occurred = false;
  std::uint32_t thread_id = 0U;
  int signal_number = 0;
  std::uint8_t kind = 0U;
  std::uint32_t guest_addr = 0U;
  std::uintptr_t host_pc = 0U;
};

// Central Xbox 360 kernel HLE state owning ObjectTable, ExportResolver, ModuleManager,
// HleThunkDispatcher, XThread table, TimerWheel, DpcDispatcher, TlsAllocator, and the TLSF
// guest kernel heap. Guarantees 100% clean, zero-leak Shutdown() across repeated boot cycles.
class KernelState {
 public:
  static constexpr std::uint32_t preferred_kernel_heap_base = 0x80100000U;
  static constexpr std::uint32_t first_guest_thread_id = 0x00000010U;

  KernelState();
  ~KernelState();

  KernelState(const KernelState&) = delete;
  KernelState& operator=(const KernelState&) = delete;
  KernelState(KernelState&&) = delete;
  KernelState& operator=(KernelState&&) = delete;

  [[nodiscard]] bool Initialize(const KernelConfig& config);
  void Shutdown();

  [[nodiscard]] bool IsInitialized() const noexcept {
    return initialized_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool IsShuttingDown() const noexcept {
    return shutting_down_.load(std::memory_order_acquire);
  }

  // Owned kernel subsystems.
  [[nodiscard]] WaitCoordinator& wait_coordinator() noexcept { return wait_coordinator_; }
  [[nodiscard]] ObjectTable& object_table() noexcept { return object_table_; }
  [[nodiscard]] const ObjectTable& object_table() const noexcept { return object_table_; }
  [[nodiscard]] ExportResolver& export_resolver() noexcept { return export_resolver_; }
  [[nodiscard]] const ExportResolver& export_resolver() const noexcept { return export_resolver_; }
  [[nodiscard]] ModuleManager& module_manager() noexcept { return *module_manager_; }
  [[nodiscard]] const ModuleManager& module_manager() const noexcept { return *module_manager_; }
  [[nodiscard]] HleThunkDispatcher& hle_dispatcher() noexcept { return hle_dispatcher_; }
  [[nodiscard]] const HleThunkDispatcher& hle_dispatcher() const noexcept {
    return hle_dispatcher_;
  }
  [[nodiscard]] TlsAllocator& tls_allocator() noexcept { return tls_allocator_; }
  [[nodiscard]] const TlsAllocator& tls_allocator() const noexcept { return tls_allocator_; }
  [[nodiscard]] memory::GuestAllocator& kernel_heap() noexcept { return kernel_heap_; }
  [[nodiscard]] const memory::GuestAllocator& kernel_heap() const noexcept { return kernel_heap_; }
  [[nodiscard]] TimerWheel& timer_wheel() noexcept { return timer_wheel_; }
  [[nodiscard]] DpcDispatcher& dpc_dispatcher() noexcept { return dpc_dispatcher_; }

  // Non-owning platform/subsystem interface pointers (never owning, never leaking host SDKs).
  [[nodiscard]] memory::Memory* memory() const noexcept { return memory_; }
  [[nodiscard]] vfs::VirtualFileSystem* vfs() const noexcept { return vfs_; }
  [[nodiscard]] cpu::a64::A64Backend* a64_backend() const noexcept { return a64_backend_; }
  [[nodiscard]] gpu::IGraphicsSystem* graphics_system() const noexcept { return graphics_system_; }
  [[nodiscard]] apu::IAudioSystem* audio_system() const noexcept { return audio_system_; }
  [[nodiscard]] hid::IInputSystem* input_system() const noexcept { return input_system_; }
  [[nodiscard]] net::INetworkSystem* network_system() const noexcept { return network_system_; }

  void SetGraphicsSystem(gpu::IGraphicsSystem* graphics_system) noexcept {
    graphics_system_ = graphics_system;
  }
  void SetAudioSystem(apu::IAudioSystem* audio_system) noexcept { audio_system_ = audio_system; }
  void SetInputSystem(hid::IInputSystem* input_system) noexcept { input_system_ = input_system; }
  void SetNetworkSystem(net::INetworkSystem* network_system) noexcept {
    network_system_ = network_system;
  }
  void AttachA64Backend(cpu::a64::A64Backend* backend, bool install_resolve_callback = true);

  // Guest kernel heap allocation helpers (backed by deterministic O(1) TLSF GuestAllocator).
  [[nodiscard]] std::uint32_t AllocateKernelMemory(std::size_t size, std::size_t alignment = 16U);
  void FreeKernelMemory(std::uint32_t guest_addr);

  // Thread table & hardware thread allocation.
  [[nodiscard]] std::uint32_t AllocateThreadId() noexcept {
    return next_thread_id_.fetch_add(4U, std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint32_t AllocateNextHardwareThread() noexcept {
    return next_hw_thread_.fetch_add(1U, std::memory_order_relaxed) % max_hardware_threads;
  }

  bool RegisterThread(XThread* thread);
  void UnregisterThread(std::uint32_t thread_id);
  [[nodiscard]] ObjectRef<XThread> GetThreadById(std::uint32_t thread_id) const;
  [[nodiscard]] std::vector<ObjectRef<XThread>> GetAllThreads() const;
  [[nodiscard]] std::size_t ActiveThreadCount() const noexcept;
  [[nodiscard]] std::size_t RegisteredThreadCount() const noexcept;
  [[nodiscard]] std::uint32_t total_threads_created() const noexcept {
    return total_threads_created_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint32_t max_concurrent_threads() const noexcept {
    return max_concurrent_threads_.load(std::memory_order_acquire);
  }

  // Guarded guest fault/trap telemetry (records first non-clean fault cleanly without crashing).
  void RecordGuestFault(const GuestFaultSummary& summary) noexcept;
  void RecordGuestFault(std::uint32_t thread_id, int signal_number, std::uint8_t kind,
                        std::uint32_t guest_addr, std::uintptr_t host_pc) noexcept;
  [[nodiscard]] bool has_guest_fault() const noexcept {
    return has_guest_fault_.load(std::memory_order_acquire);
  }
  [[nodiscard]] GuestFaultSummary guest_fault() const noexcept;

  // Abandons any live XMutant in ObjectTable currently owned by `thread_id`.
  void AbandonMutantsOwnedBy(std::uint32_t thread_id);

  // DPC convenience forwarding to DpcDispatcher.
  void QueueDpc(std::uint32_t routine, std::uint32_t context = 0U, std::uint32_t arg1 = 0U,
                std::uint32_t arg2 = 0U, std::uint32_t arg3 = 0U);
  void QueueDpcOnCpu(std::uint32_t target_cpu, std::uint32_t routine, std::uint32_t context = 0U,
                     std::uint32_t arg1 = 0U, std::uint32_t arg2 = 0U, std::uint32_t arg3 = 0U);
  void QueueHostDpc(std::function<void()> callback, std::uint32_t guest_dpc_ptr = 0U);

  // Bounded kernel async overlapped I/O worker (`[KRN-NEW-03]`), cleanly drained & joined on
  // `ShutdownXboxkrnlExports()` and `KernelState::Shutdown()`.
  [[nodiscard]] bool EnqueueAsyncIoTask(std::function<void()> task);
  void ShutdownAsyncIoWorker();

  // Notification listener registry & broadcast fan-out.
  void RegisterNotifyListener(XNotifyListener* listener);
  void UnregisterNotifyListener(const XNotifyListener* listener);
  std::size_t BroadcastNotification(std::uint32_t id, std::uint32_t data);

  // Title/process metadata & clean termination request.
  [[nodiscard]] XexModule* executable_module() const noexcept { return executable_module_; }
  void set_executable_module(XexModule* module);
  [[nodiscard]] std::uint16_t GetOrAssignModuleTlsIndex(const XexModule* module);
  void SyncModuleTlsAcrossThreads(XexModule* module);

  // Registered KeTimeStampBundle guest VA (updated dynamically from GuestClock).
  [[nodiscard]] std::uint32_t ke_timestamp_bundle_guest_addr() const noexcept {
    return ke_timestamp_bundle_guest_addr_.load(std::memory_order_acquire);
  }
  void set_ke_timestamp_bundle_guest_addr(std::uint32_t guest_addr) noexcept {
    ke_timestamp_bundle_guest_addr_.store(guest_addr, std::memory_order_release);
  }
  void RefreshKeTimeStampBundle() noexcept;

  [[nodiscard]] std::uint32_t title_id() const noexcept {
    return (executable_module_ != nullptr) ? executable_module_->title_id() : title_id_;
  }
  void set_title_id(std::uint32_t title_id) noexcept { title_id_ = title_id; }

  [[nodiscard]] std::uint32_t media_id() const noexcept {
    return (executable_module_ != nullptr) ? executable_module_->media_id() : media_id_;
  }
  void set_media_id(std::uint32_t media_id) noexcept { media_id_ = media_id; }

  [[nodiscard]] std::uint32_t process_type() const noexcept {
    return process_type_.load(std::memory_order_acquire);
  }
  void set_process_type(std::uint32_t type) noexcept {
    process_type_.store(type, std::memory_order_release);
  }

  void RequestTitleTermination(std::uint32_t exit_code = 0U);
  [[nodiscard]] bool IsTitleTerminationRequested() const noexcept {
    return title_termination_requested_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint32_t title_exit_code() const noexcept {
    return title_exit_code_.load(std::memory_order_acquire);
  }

  // Lazy JIT resolve callback bridging A64Backend -> HleThunkDispatcher / PpcFrontend.
  [[nodiscard]] void* ResolveAndCompileGuestFunction(std::uint32_t guest_addr);

 private:
  void InstallResolveCallbackLocked();

  std::atomic<bool> initialized_{false};
  std::atomic<bool> shutting_down_{false};

  memory::Memory* memory_ = nullptr;
  vfs::VirtualFileSystem* vfs_ = nullptr;
  cpu::a64::A64Backend* a64_backend_ = nullptr;
  gpu::IGraphicsSystem* graphics_system_ = nullptr;
  apu::IAudioSystem* audio_system_ = nullptr;
  hid::IInputSystem* input_system_ = nullptr;
  net::INetworkSystem* network_system_ = nullptr;
  bool installed_resolve_callback_ = false;

  WaitCoordinator wait_coordinator_;
  ObjectTable object_table_;
  ExportResolver export_resolver_;
  std::unique_ptr<ModuleManager> module_manager_;
  HleThunkDispatcher hle_dispatcher_;
  TlsAllocator tls_allocator_;

  mutable std::mutex kernel_heap_mutex_;
  memory::GuestAllocator kernel_heap_;
  std::unordered_set<std::uint32_t> live_kernel_allocs_;
  std::uint32_t kernel_heap_base_ = 0U;
  std::uint32_t kernel_heap_size_ = 0U;

  TimerWheel timer_wheel_;
  DpcDispatcher dpc_dispatcher_;

  void AsyncIoWorkerMain();
  std::mutex async_io_mutex_;
  std::condition_variable async_io_cv_;
  std::condition_variable async_io_space_cv_;
  std::deque<std::function<void()>> async_io_queue_;
  std::thread async_io_thread_;
  bool async_io_running_ = false;
  bool async_io_stop_ = false;

  mutable std::mutex threads_mutex_;
  std::unordered_map<std::uint32_t, ObjectRef<XThread>> threads_by_id_;
  std::atomic<std::uint32_t> next_thread_id_{first_guest_thread_id};
  std::atomic<std::uint32_t> next_hw_thread_{0U};
  std::atomic<std::uint32_t> total_threads_created_{0U};
  std::atomic<std::uint32_t> max_concurrent_threads_{0U};

  mutable std::mutex fault_mutex_;
  std::atomic<bool> has_guest_fault_{false};
  GuestFaultSummary guest_fault_{};

  mutable std::mutex listeners_mutex_;
  std::vector<XNotifyListener*> notify_listeners_;

  mutable std::mutex module_tls_mutex_;
  std::unordered_map<std::string, std::uint16_t> module_tls_indices_;
  std::uint16_t next_dll_tls_index_ = 1U;

  XexModule* executable_module_ = nullptr;
  std::atomic<std::uint32_t> ke_timestamp_bundle_guest_addr_{0U};
  std::uint32_t title_id_ = 0U;
  std::uint32_t media_id_ = 0U;
  std::atomic<std::uint32_t> process_type_{1U};  // 1 = User/Title process
  std::atomic<bool> title_termination_requested_{false};
  std::atomic<std::uint32_t> title_exit_code_{0U};

  // Writable host mount tracking for cache: (\Device\Harddisk0\Cache0) and
  // scratch: (\Device\Harddisk0\SystemAuxPartition).
  bool mounted_cache_device_ = false;
  bool mounted_scratch_device_ = false;
  std::filesystem::path ephemeral_mount_root_;
};

}  // namespace xello::kernel
