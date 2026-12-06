// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/kernel_state.h"

#include "xello/base/bit_ops.h"
#include "xello/base/clock.h"
#include "xello/base/endian.h"
#include "xello/base/logging.h"
#include "xello/base/threading.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/ppc/ppc_cfg.h"
#include "xello/cpu/ppc/ppc_frontend.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xmutant.h"
#include "xello/kernel/xnotify_listener.h"
#include "xello/memory/dirty_tracker.h"
#include "xello/vfs/host_path_device.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <format>
#include <mach/mach.h>
#include <string>
#include <unistd.h>
#include <utility>

namespace xello::kernel {

KernelState::KernelState() = default;

KernelState::~KernelState() {
  try {
    Shutdown();
  } catch (...) {
    std::fputs("KernelState::~KernelState caught unexpected exception during Shutdown()\n", stderr);
  }
}

bool KernelState::Initialize(const KernelConfig& config) {
  if (initialized_.load(std::memory_order_acquire)) {
    Shutdown();
  }

  shutting_down_.store(false, std::memory_order_release);
  {
    std::scoped_lock io_lock(async_io_mutex_);
    async_io_stop_ = false;
  }
  title_termination_requested_.store(false, std::memory_order_release);
  title_exit_code_.store(0U, std::memory_order_release);
  next_thread_id_.store(first_guest_thread_id, std::memory_order_release);
  next_hw_thread_.store(0U, std::memory_order_release);
  total_threads_created_.store(0U, std::memory_order_release);
  max_concurrent_threads_.store(0U, std::memory_order_release);
  has_guest_fault_.store(false, std::memory_order_release);
  {
    std::scoped_lock fault_lock(fault_mutex_);
    guest_fault_ = GuestFaultSummary{};
  }

  memory_ = config.memory;
  vfs_ = config.vfs;
  a64_backend_ = config.a64_backend;
  graphics_system_ = config.graphics_system;
  audio_system_ = config.audio_system;
  input_system_ = config.input_system;
  network_system_ = config.network_system;
  executable_module_ = nullptr;
  {
    std::scoped_lock tls_lock(module_tls_mutex_);
    module_tls_indices_.clear();
  }
  title_id_ = 0U;
  media_id_ = 0U;
  process_type_.store(1U, std::memory_order_release);
  installed_resolve_callback_ = false;

  // 1. Allocate O(1) TLSF guest kernel heap (below 0x82000000 inside < 0xA0000000 VA).
  if (memory_ != nullptr && memory_->IsInitialized() && config.kernel_heap_size > 0U) {
    const auto aligned_heap_size =
        base::AlignUp<std::uint32_t>(config.kernel_heap_size, memory::host_page_size_16k);
    std::uint32_t heap_base = 0U;
    if (memory_->AllocateAt(preferred_kernel_heap_base, aligned_heap_size,
                            memory::PageAccess::kReadWrite)) {
      heap_base = preferred_kernel_heap_base;
    } else {
      heap_base = memory_->AllocateVirtual(aligned_heap_size, memory::host_page_size_16k,
                                           memory::PageAccess::kReadWrite);
    }

    if (heap_base == 0U || !kernel_heap_.Initialize(*memory_, heap_base, aligned_heap_size)) {
      XELLO_LOG_ERROR(base::LogCategory::kKernel,
                      "KernelState failed to initialize {} byte TLSF guest kernel heap",
                      aligned_heap_size);
      if (heap_base != 0U) {
        (void)memory_->Deallocate(heap_base);
      }
      Shutdown();
      return false;
    }
    kernel_heap_base_ = heap_base;
    kernel_heap_size_ = aligned_heap_size;
  }

  // 2. Initialize ExportResolver, ModuleManager, and HleThunkDispatcher.
  export_resolver_.Reset();
  if (config.register_default_metadata) {
    export_resolver_.RegisterDefaultPhase1Metadata();
  }
  module_manager_ = std::make_unique<ModuleManager>(memory_, &export_resolver_);

  if (!hle_dispatcher_.Initialize(this, memory_, &export_resolver_, a64_backend_)) {
    Shutdown();
    return false;
  }

  if (a64_backend_ != nullptr && a64_backend_->IsInitialized() &&
      config.install_default_resolve_callback) {
    InstallResolveCallbackLocked();
  }

  initialized_.store(true, std::memory_order_release);

  // 3. Ensure writable cache: (\Device\Harddisk0\Cache0) and scratch:
  // (\Device\Harddisk0\SystemAuxPartition) host partitions are mounted whenever VFS is present.
  mounted_cache_device_ = false;
  mounted_scratch_device_ = false;
  ephemeral_mount_root_.clear();
  if (vfs_ != nullptr) {
    const bool need_cache = (vfs_->FindDevice(vfs::kCacheDevicePath) == nullptr);
    const bool need_scratch = (vfs_->FindDevice(vfs::kScratchDevicePath) == nullptr);
    if ((need_cache && config.cache_root.empty()) ||
        (need_scratch && config.scratch_root.empty())) {
      static std::atomic<std::uint64_t> mount_seq{0U};
      const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
      const std::uint64_t seq = mount_seq.fetch_add(1U, std::memory_order_relaxed);
      ephemeral_mount_root_ =
          std::filesystem::temp_directory_path() /
          ("xello_kernel_mounts_" + std::to_string(static_cast<long long>(::getpid())) + "_" +
           std::to_string(now) + "_" + std::to_string(seq));
    }

    if (need_cache) {
      const std::filesystem::path cache_dir =
          config.cache_root.empty() ? (ephemeral_mount_root_ / "cache") : config.cache_root;
      std::error_code ec;
      std::filesystem::create_directories(cache_dir, ec);
      if (!ec) {
        auto dev = std::make_unique<vfs::HostPathDevice>(vfs::kCacheDevicePath, cache_dir,
                                                         /*read_only=*/false,
                                                         /*atomic_writes=*/false);
        if (vfs_->MountDevice(vfs::kCacheDevicePath, std::move(dev)) == vfs::VfsStatus::kSuccess) {
          mounted_cache_device_ = true;
        }
      }
    }
    (void)vfs_->RegisterSymbolicLink("cache:", vfs::kCacheDevicePath);
    (void)vfs_->RegisterSymbolicLink("cache0:", vfs::kCacheDevicePath);

    if (need_scratch) {
      const std::filesystem::path scratch_dir =
          config.scratch_root.empty() ? (ephemeral_mount_root_ / "scratch") : config.scratch_root;
      std::error_code ec;
      std::filesystem::create_directories(scratch_dir, ec);
      if (!ec) {
        auto dev = std::make_unique<vfs::HostPathDevice>(vfs::kScratchDevicePath, scratch_dir,
                                                         /*read_only=*/false,
                                                         /*atomic_writes=*/false);
        if (vfs_->MountDevice(vfs::kScratchDevicePath, std::move(dev)) ==
            vfs::VfsStatus::kSuccess) {
          mounted_scratch_device_ = true;
        }
      }
    }
    (void)vfs_->RegisterSymbolicLink("scratch:", vfs::kScratchDevicePath);
    (void)vfs_->RegisterSymbolicLink("aux:", vfs::kScratchDevicePath);
  }

  // 4. Start TimerWheel and DpcDispatcher (cleanly joined on Shutdown()).
  timer_wheel_.Start();
  if (!dpc_dispatcher_.Start(this)) {
    Shutdown();
    return false;
  }

  return true;
}

void KernelState::Shutdown() {
  if (!initialized_.load(std::memory_order_acquire) && kernel_heap_base_ == 0U &&
      !timer_wheel_.IsRunning() && !dpc_dispatcher_.IsRunning() && !async_io_thread_.joinable()) {
    return;
  }

  shutting_down_.store(true, std::memory_order_release);

  // 1. Stop timer wheel and async overlapped I/O worker before thread/memory teardown so no
  //    background worker touches guest RAM or leaves a guest thread blocked on a full I/O queue.
  timer_wheel_.Shutdown();
  ShutdownAsyncIoWorker();

  // 2. Terminate and join every registered guest XThread cleanly, looping until threads_by_id_
  //    is empty so no child thread racing the start of Shutdown() can escape join/cleanup.
  std::vector<ObjectRef<XThread>> all_stopped_threads;
  while (true) {
    std::vector<ObjectRef<XThread>> batch;
    {
      std::scoped_lock lock(threads_mutex_);
      if (threads_by_id_.empty()) {
        break;
      }
      batch.reserve(threads_by_id_.size());
      for (auto& [tid, thread_ref] : threads_by_id_) {
        (void)tid;
        if (thread_ref) {
          batch.push_back(std::move(thread_ref));
        }
      }
      threads_by_id_.clear();
    }
    for (auto& thread : batch) {
      thread->Terminate(0U);
    }
    wait_coordinator_.NotifyAll();
    for (auto& thread : batch) {
      thread->Join();
      all_stopped_threads.push_back(std::move(thread));
    }
  }

  // 2b. Ensure async I/O worker remains drained in case any thread raced Shutdown() start.
  ShutdownAsyncIoWorker();

  // 3. Stop and join DPC worker thread cleanly before releasing kernel heap / object table.
  dpc_dispatcher_.Shutdown();

  // 4. Clean up guest allocations held by threads while kernel_heap_ and memory_ are still live.
  for (auto& thread : all_stopped_threads) {
    thread->CleanupGuestResources();
  }
  all_stopped_threads.clear();

  // 5. Reset ObjectTable (closes every handle, releases every object -> ActiveObjectCount == 0).
  object_table_.Reset();

  // 6. Unload loaded XEX2 modules & clear listener/TLS tables.
  if (module_manager_ != nullptr) {
    module_manager_->UnloadAll();
    module_manager_.reset();
  }
  executable_module_ = nullptr;
  {
    std::scoped_lock tls_lock(module_tls_mutex_);
    module_tls_indices_.clear();
  }
  ke_timestamp_bundle_guest_addr_.store(0U, std::memory_order_release);
  {
    std::scoped_lock lock(listeners_mutex_);
    notify_listeners_.clear();
  }
  tls_allocator_.Reset();

  // 7. Detach A64Backend callbacks and tear down HleThunkDispatcher.
  if (installed_resolve_callback_ && a64_backend_ != nullptr && a64_backend_->IsInitialized()) {
    a64_backend_->SetResolveCallback({});
  }
  installed_resolve_callback_ = false;
  hle_dispatcher_.Shutdown();

  // 8. Unmount ephemeral cache:/scratch: devices mounted by KernelState and remove temp dirs.
  if (vfs_ != nullptr) {
    if (mounted_cache_device_) {
      (void)vfs_->UnmountDevice(vfs::kCacheDevicePath);
    }
    if (mounted_scratch_device_) {
      (void)vfs_->UnmountDevice(vfs::kScratchDevicePath);
    }
  }
  mounted_cache_device_ = false;
  mounted_scratch_device_ = false;
  if (!ephemeral_mount_root_.empty()) {
    std::error_code ec;
    std::filesystem::remove_all(ephemeral_mount_root_, ec);
    ephemeral_mount_root_.clear();
  }

  // 9. Tear down TLSF kernel heap and return its virtual region to Memory.
  {
    std::scoped_lock heap_lock(kernel_heap_mutex_);
    live_kernel_allocs_.clear();
    kernel_heap_.Shutdown();
  }
  if (kernel_heap_base_ != 0U && memory_ != nullptr && memory_->IsInitialized()) {
    (void)memory_->Deallocate(kernel_heap_base_);
  }
  kernel_heap_base_ = 0U;
  kernel_heap_size_ = 0U;

  memory_ = nullptr;
  vfs_ = nullptr;
  a64_backend_ = nullptr;
  graphics_system_ = nullptr;
  audio_system_ = nullptr;
  input_system_ = nullptr;
  network_system_ = nullptr;

  initialized_.store(false, std::memory_order_release);
  shutting_down_.store(false, std::memory_order_release);
}

void KernelState::AttachA64Backend(cpu::a64::A64Backend* backend, bool install_resolve_callback) {
  if (installed_resolve_callback_ && a64_backend_ != nullptr && a64_backend_->IsInitialized()) {
    a64_backend_->SetResolveCallback({});
    installed_resolve_callback_ = false;
  }
  a64_backend_ = backend;
  hle_dispatcher_.AttachBackend(backend);
  if (a64_backend_ != nullptr && a64_backend_->IsInitialized() && install_resolve_callback) {
    InstallResolveCallbackLocked();
  }
}

void KernelState::InstallResolveCallbackLocked() {
  if (a64_backend_ == nullptr || !a64_backend_->IsInitialized()) {
    return;
  }
  a64_backend_->SetResolveCallback([this](std::uint32_t guest_addr) -> void* {
    return ResolveAndCompileGuestFunction(guest_addr);
  });
  installed_resolve_callback_ = true;
}

void* KernelState::ResolveAndCompileGuestFunction(std::uint32_t guest_addr) {
  if (a64_backend_ == nullptr || !a64_backend_->IsInitialized() || (guest_addr & 3U) != 0U) {
    return nullptr;
  }
  if (IsTitleTerminationRequested() || IsShuttingDown()) {
    return nullptr;
  }
  if (const XThread* cur = XThread::GetCurrentThread();
      cur != nullptr && cur->IsTerminationRequested()) {
    return nullptr;
  }

  // 1. Dedicated kernel HLE thunk address -> compile 2-op HIR extern call stub immediately.
  if (hle_dispatcher_.IsThunkAddress(guest_addr)) {
    return hle_dispatcher_.EnsureThunkCompiled(guest_addr);
  }

  if (memory_ == nullptr || !memory_->IsInitialized()) {
    return nullptr;
  }

  // 1b. In-module XEX2 patched HLE syscall stub (`li r0, dispatch_id; sc; blr`): compile directly
  //     via HleThunkDispatcher so every retail import call gets O(1) direct dispatch AND the
  //     cooperative termination unwind check at the pure MAP_JIT boundary.
  if (guest_addr <= 0xFFFFFFF0U &&
      memory_->shadow_page_table().LoadAddress(guest_addr).IsAllocated() &&
      memory_->shadow_page_table().LoadAddress(guest_addr + 8U).IsAllocated()) {
    const auto w0 = memory_->Read<std::uint32_t>(guest_addr + 0U);
    const auto w1 = memory_->Read<std::uint32_t>(guest_addr + 4U);
    const auto w2 = memory_->Read<std::uint32_t>(guest_addr + 8U);
    if ((w0 & 0xFFFF8000U) == 0x38000000U && (w0 & 0x7FFFU) != 0U && w1 == 0x44000002U &&
        w2 == 0x4E800020U) {
      return hle_dispatcher_.CompileGuestSyscallStub(guest_addr, w0 & 0x7FFFU);
    }
    // 1c. Xbox 360 UserMode return/exit stub (`lis r0, -1; sc`, e.g. XNA RuntimeHost unwind
    //     thunk): has no trailing `blr`, so emit the exact 2-instruction HIR stub directly rather
    //     than letting linear PPC translation walk into trailing heap data (also stays safe across
    //     SMC invalidations of adjacent JIT code on the same page).
    if (w0 == 0x3C00FFFFU && w1 == 0x44000002U) {
      cpu::hir::HIRBuilder stub_builder(guest_addr);
      stub_builder.StoreContext(static_cast<std::uint32_t>(cpu::ppc::OffsetOfGpr(0U)),
                                stub_builder.LoadConstantUint64(0xFFFFFFFFFFFF0000ULL));
      stub_builder.CallExtern(HleThunkDispatcher::ppc_syscall_extern_base,
                              cpu::hir::CallFlags::kNone);
      stub_builder.Return();
      stub_builder.Finalize();
      const cpu::a64::A64CompileResult compiled =
          a64_backend_->CompileHIR(stub_builder.Module(), guest_addr, "user_mode_exit_stub");
      return compiled.ok ? compiled.host_code : nullptr;
    }
  }

  // 2. Check loaded XEX2 module .pdata table for exact or enclosing function bounds if available.
  std::uint32_t end_addr = 0U;
  std::string module_name = "guest";
  if (module_manager_ != nullptr) {
    if (XexModule* mod = module_manager_->FindModuleContainingAddress(guest_addr); mod != nullptr) {
      module_name = mod->name();
      std::uint32_t enclosing_end = 0U;
      for (const PdataFunction& fn : mod->pdata_functions()) {
        if (fn.begin_address == guest_addr && fn.end_address > guest_addr) {
          end_addr = fn.end_address;
          break;
        }
        if (enclosing_end == 0U && fn.begin_address <= guest_addr && guest_addr < fn.end_address) {
          enclosing_end = fn.end_address;
        }
      }
      if (end_addr == 0U) {
        end_addr = enclosing_end;
      }
      if (end_addr == 0U) {
        const std::uint32_t mod_end = mod->base_address() + mod->mapped_size();
        end_addr = std::min<std::uint32_t>(mod_end, guest_addr + 0x10000U);
      }
    }
  }

  if (end_addr == 0U) {
    const memory::ShadowPageEntry page = memory_->shadow_page_table().LoadAddress(guest_addr);
    if (!page.IsAllocated()) {
      return nullptr;
    }
    // Scan within the allocated guest memory region around guest_addr.
    const std::uint32_t alloc_size = memory_->QuerySize(guest_addr);
    const std::uint32_t scan_span =
        (alloc_size > 0U) ? std::min<std::uint32_t>(alloc_size, 0x10000U) : 0x1000U;
    end_addr = guest_addr + scan_span;
  }

  constexpr std::uint32_t k_max_smc_compile_retries = 8U;
  for (std::uint32_t smc_attempt = 0U; smc_attempt < k_max_smc_compile_retries; ++smc_attempt) {
    if (void* existing = a64_backend_->code_cache().LookupCompiledEntry(guest_addr);
        existing != nullptr) {
      return existing;
    }
    if (smc_attempt > 0U) {
      a64_backend_->RefreshActiveResolveSmcGeneration(guest_addr);
    }

    const auto t_comp_start = std::chrono::steady_clock::now();
    cpu::hir::HIRBuilder initial_builder;
    cpu::ppc::PpcFrontendOptions opts{};
    opts.optimize = true;
    opts.validate_hir = false;
    cpu::ppc::PpcTranslateResult trans = cpu::ppc::PpcFrontend::TranslateFunction(
        *memory_, guest_addr, end_addr, initial_builder, opts);

    std::optional<cpu::hir::HIRBuilder> retry_builder;
    // Xbox 360 MSVC 16-byte-aligned .pdata function ranges frequently place 1-3 words of
    // 0x00000000 padding immediately after a noreturn call (bl/bctrl) or trap (tw/twi/td/tdi).
    // When translation fails solely on 0x00000000 words preceded by a call/trap/branch
    // instruction, trim `end_addr` to the earliest dead padding PC and retry cleanly (still
    // failing when ordinary code falls off into zeroed RAM or enters at 0x00000000).
    if (!trans.ok && !trans.unimplemented_opcodes.empty() &&
        std::ranges::all_of(trans.unimplemented_opcodes, [](std::uint32_t w) { return w == 0U; })) {
      const cpu::ppc::PpcFunctionCfg cfg =
          cpu::ppc::ScanFunction(*memory_, guest_addr, end_addr, opts.scan_options);
      std::uint32_t min_zero_pc = end_addr;
      for (const auto& unk : cfg.unknown_opcodes) {
        if (unk.raw == 0U && unk.pc < min_zero_pc) {
          min_zero_pc = unk.pc;
        }
      }
      const auto is_dead_pad_predecessor = [](std::uint32_t word) noexcept -> bool {
        const std::uint32_t op = word >> 26U;
        // Direct call/branch (`b`/`bl`, op 18), conditional branch (op 16), `blr`/`bctr`/`bctrl`
        // (op 19), or trap (`twi` op 3, `tdi` op 2, `tw`/`td` op 31 xo 4/68).
        if (op == 18U || op == 16U || op == 19U || op == 2U || op == 3U) {
          return true;
        }
        if (op == 31U) {
          const std::uint32_t xo = (word >> 1U) & 0x3FFU;
          return xo == 4U || xo == 68U;
        }
        return false;
      };
      if (min_zero_pc > guest_addr && min_zero_pc < end_addr &&
          memory_->shadow_page_table().LoadAddress(min_zero_pc - 4U).IsAllocated() &&
          is_dead_pad_predecessor(memory_->Read<std::uint32_t>(min_zero_pc - 4U))) {
        retry_builder.emplace();
        cpu::ppc::PpcTranslateResult retry = cpu::ppc::PpcFrontend::TranslateFunction(
            *memory_, guest_addr, min_zero_pc, *retry_builder, opts);
        if (retry.ok) {
          trans = std::move(retry);
        } else {
          retry_builder.reset();
        }
      }
    }

    if (!trans.ok) {
      // Surface the exact raw instruction words so retail bring-up logs pinpoint the missing
      // Xenon opcode(s) without a separate ppc-scan pass.
      std::string raw_words;
      const std::size_t shown = std::min<std::size_t>(trans.unimplemented_opcodes.size(), 8U);
      for (std::size_t i = 0U; i < shown; ++i) {
        raw_words +=
            std::format("{}0x{:08X}", (i == 0U) ? "" : ",", trans.unimplemented_opcodes[i]);
      }
      XELLO_LOG_WARN(base::LogCategory::kKernel, "Lazy PPC translate failed at 0x{:08X}: {} [{}]",
                     guest_addr, trans.error, raw_words);
      return nullptr;
    }

    cpu::hir::HIRModule& hir_module =
        retry_builder.has_value() ? retry_builder->Module() : initial_builder.Module();
    const cpu::a64::A64CompileResult compiled =
        a64_backend_->CompileHIR(hir_module, guest_addr, module_name);
    const double comp_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_comp_start)
            .count();
    if (comp_ms > 50.0) {
      task_vm_info_data_t vm_info{};
      mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
      const std::uint64_t fp_mib =
          (::task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm_info),
                       &count) == KERN_SUCCESS)
              ? (static_cast<std::uint64_t>(vm_info.phys_footprint) / (1024ULL * 1024ULL))
              : 0ULL;
      XELLO_LOG_WARN(base::LogCategory::kJit,
                     "Slow guest compile 0x{:08X}..0x{:08X} ({:.1f} ms, blocks={}, values={}, "
                     "code={} B, phys_footprint={} MiB)",
                     guest_addr, end_addr, comp_ms, hir_module.BlockCount(),
                     hir_module.ValueCount(), compiled.host_code_bytes, fp_mib);
    }
    if (compiled.ok) {
      return compiled.host_code;
    }
    if (!compiled.smc_invalidated || (smc_attempt + 1U) == k_max_smc_compile_retries) {
      if (void* existing = a64_backend_->code_cache().LookupCompiledEntry(guest_addr);
          existing != nullptr) {
        return existing;
      }
      XELLO_LOG_WARN(base::LogCategory::kKernel, "Lazy A64 compile failed at 0x{:08X}: {}",
                     guest_addr, compiled.error);
      return nullptr;
    }
  }
  return a64_backend_->code_cache().LookupCompiledEntry(guest_addr);
}

std::uint32_t KernelState::AllocateKernelMemory(std::size_t size, std::size_t alignment) {
  if (size == 0U) {
    return 0U;
  }
  std::uint32_t addr = 0U;
  {
    std::scoped_lock heap_lock(kernel_heap_mutex_);
    if (!kernel_heap_.IsInitialized()) {
      return 0U;
    }
    addr = kernel_heap_.Allocate(size, alignment);
    if (addr != 0U) {
      live_kernel_allocs_.insert(addr);
    }
  }
  if (addr != 0U && memory_ != nullptr && memory_->IsInitialized()) {
    memory_->ZeroGuest(addr, size);
  }
  return addr;
}

void KernelState::FreeKernelMemory(std::uint32_t guest_addr) {
  if (guest_addr == 0U) {
    return;
  }
  std::scoped_lock heap_lock(kernel_heap_mutex_);
  if (!kernel_heap_.IsInitialized()) {
    return;
  }
  if (live_kernel_allocs_.erase(guest_addr) == 0U) {
    XELLO_LOG_WARN(base::LogCategory::kKernel,
                   "Ignoring FreeKernelMemory(0x{:08X}) for untracked or already-freed pointer",
                   guest_addr);
    return;
  }
  kernel_heap_.Free(guest_addr);
}

bool KernelState::RegisterThread(XThread* thread) {
  if (thread == nullptr) {
    return false;
  }
  std::scoped_lock lock(threads_mutex_);
  if (shutting_down_.load(std::memory_order_acquire)) {
    return false;
  }
  const bool newly_inserted = !threads_by_id_.contains(thread->thread_id());
  threads_by_id_.insert_or_assign(thread->thread_id(), RetainObject(thread));
  if (newly_inserted) {
    total_threads_created_.fetch_add(1U, std::memory_order_relaxed);
  }

  std::uint32_t concurrent = 0U;
  for (const auto& [tid, thread_ref] : threads_by_id_) {
    (void)tid;
    if (thread_ref && !thread_ref->is_terminated()) {
      ++concurrent;
    }
  }
  std::uint32_t observed = max_concurrent_threads_.load(std::memory_order_relaxed);
  while (concurrent > observed &&
         !max_concurrent_threads_.compare_exchange_weak(
             observed, concurrent, std::memory_order_acq_rel, std::memory_order_relaxed)) {
  }
  return true;
}

void KernelState::UnregisterThread(std::uint32_t thread_id) {
  ObjectRef<XThread> removed;
  {
    std::scoped_lock lock(threads_mutex_);
    if (const auto it = threads_by_id_.find(thread_id); it != threads_by_id_.end()) {
      removed = std::move(it->second);
      threads_by_id_.erase(it);
    }
  }
  removed.Reset();
}

ObjectRef<XThread> KernelState::GetThreadById(std::uint32_t thread_id) const {
  std::scoped_lock lock(threads_mutex_);
  const auto it = threads_by_id_.find(thread_id);
  if (it == threads_by_id_.end()) {
    return {};
  }
  return it->second;
}

std::vector<ObjectRef<XThread>> KernelState::GetAllThreads() const {
  std::vector<ObjectRef<XThread>> out;
  std::scoped_lock lock(threads_mutex_);
  out.reserve(threads_by_id_.size());
  for (const auto& [tid, thread_ref] : threads_by_id_) {
    (void)tid;
    if (thread_ref) {
      out.push_back(thread_ref);
    }
  }
  return out;
}

std::size_t KernelState::ActiveThreadCount() const noexcept {
  std::scoped_lock lock(threads_mutex_);
  std::size_t count = 0U;
  for (const auto& [tid, thread_ref] : threads_by_id_) {
    (void)tid;
    if (thread_ref && !thread_ref->is_terminated()) {
      ++count;
    }
  }
  return count;
}

std::size_t KernelState::RegisteredThreadCount() const noexcept {
  std::scoped_lock lock(threads_mutex_);
  return threads_by_id_.size();
}

void KernelState::AbandonMutantsOwnedBy(std::uint32_t thread_id) {
  if (thread_id == 0U) {
    return;
  }
  const std::vector<ObjectRef<XMutant>> mutants = object_table_.GetObjectsByType<XMutant>();
  for (const auto& mutant : mutants) {
    if (mutant) {
      mutant->AbandonByThread(thread_id);
    }
  }
}

void KernelState::QueueDpc(std::uint32_t routine, std::uint32_t context, std::uint32_t arg1,
                           std::uint32_t arg2, std::uint32_t arg3) {
  dpc_dispatcher_.QueueDpc(routine, context, arg1, arg2, arg3);
}

void KernelState::QueueDpcOnCpu(std::uint32_t target_cpu, std::uint32_t routine,
                                std::uint32_t context, std::uint32_t arg1, std::uint32_t arg2,
                                std::uint32_t arg3) {
  dpc_dispatcher_.QueueDpcOnCpu(target_cpu, routine, context, arg1, arg2, arg3);
}

void KernelState::QueueHostDpc(std::function<void()> callback, std::uint32_t guest_dpc_ptr) {
  dpc_dispatcher_.QueueHostDpc(std::move(callback), guest_dpc_ptr);
}

bool KernelState::EnqueueAsyncIoTask(std::function<void()> task) {
  if (!task || !IsInitialized() || IsShuttingDown() || IsTitleTerminationRequested()) {
    return false;
  }
  constexpr std::size_t k_max_async_io_tasks = 256U;
  {
    std::unique_lock lock(async_io_mutex_);
    if (async_io_stop_) {
      return false;
    }
    if (!async_io_running_) {
      async_io_thread_ = base::SpawnThread(base::ThreadRole::kBackgroundIo, "xello-kernel-io",
                                           [this]() { AsyncIoWorkerMain(); });
      async_io_running_ = true;
    }
    async_io_space_cv_.wait(lock, [&]() noexcept {
      return async_io_stop_ || IsShuttingDown() || IsTitleTerminationRequested() ||
             async_io_queue_.size() < k_max_async_io_tasks;
    });
    if (async_io_stop_ || IsShuttingDown() || IsTitleTerminationRequested()) {
      return false;
    }
    async_io_queue_.push_back(std::move(task));
  }
  async_io_cv_.notify_one();
  return true;
}

void KernelState::ShutdownAsyncIoWorker() {
  std::thread to_join;
  std::deque<std::function<void()>> dropped;
  {
    std::scoped_lock lock(async_io_mutex_);
    async_io_stop_ = true;
    async_io_running_ = false;
    dropped.swap(async_io_queue_);
    to_join = std::move(async_io_thread_);
  }
  async_io_cv_.notify_all();
  async_io_space_cv_.notify_all();
  if (to_join.joinable() && to_join.get_id() != std::this_thread::get_id()) {
    to_join.join();
  }
  dropped.clear();
}

void KernelState::AsyncIoWorkerMain() {
  (void)base::SetCurrentThreadRole(base::ThreadRole::kBackgroundIo);
  while (true) {
    std::function<void()> task;
    {
      std::unique_lock lock(async_io_mutex_);
      async_io_cv_.wait(lock,
                        [this]() noexcept { return async_io_stop_ || !async_io_queue_.empty(); });
      if (async_io_stop_ && async_io_queue_.empty()) {
        return;
      }
      if (async_io_queue_.empty()) {
        continue;
      }
      task = std::move(async_io_queue_.front());
      async_io_queue_.pop_front();
    }
    async_io_space_cv_.notify_one();
    if (!IsShuttingDown() && !IsTitleTerminationRequested() && task) {
      task();
    }
  }
}

void KernelState::RegisterNotifyListener(XNotifyListener* listener) {
  if (listener == nullptr) {
    return;
  }
  std::scoped_lock lock(listeners_mutex_);
  if (std::ranges::find(notify_listeners_, listener) == notify_listeners_.end()) {
    notify_listeners_.push_back(listener);
  }
}

void KernelState::UnregisterNotifyListener(const XNotifyListener* listener) {
  if (listener == nullptr) {
    return;
  }
  std::scoped_lock lock(listeners_mutex_);
  std::erase(notify_listeners_, listener);
}

std::size_t KernelState::BroadcastNotification(std::uint32_t id, std::uint32_t data) {
  std::vector<ObjectRef<XNotifyListener>> snapshot;
  {
    std::scoped_lock lock(listeners_mutex_);
    snapshot.reserve(notify_listeners_.size());
    for (XNotifyListener* listener : notify_listeners_) {
      if (listener != nullptr && listener->TryRetain()) {
        snapshot.emplace_back(listener, ObjectRef<XNotifyListener>::AdoptTag{});
      }
    }
  }

  std::size_t delivered = 0U;
  for (auto& listener : snapshot) {
    if (listener->EnqueueNotification(id, data)) {
      ++delivered;
    }
  }
  return delivered;
}

void KernelState::RecordGuestFault(const GuestFaultSummary& summary) noexcept {
  std::scoped_lock lock(fault_mutex_);
  if (!guest_fault_.occurred) {
    guest_fault_ = summary;
    guest_fault_.occurred = true;
    has_guest_fault_.store(true, std::memory_order_release);
  }
}

void KernelState::RecordGuestFault(std::uint32_t thread_id, int signal_number, std::uint8_t kind,
                                   std::uint32_t guest_addr, std::uintptr_t host_pc) noexcept {
  RecordGuestFault(GuestFaultSummary{
      .occurred = true,
      .thread_id = thread_id,
      .signal_number = signal_number,
      .kind = kind,
      .guest_addr = guest_addr,
      .host_pc = host_pc,
  });
}

GuestFaultSummary KernelState::guest_fault() const noexcept {
  std::scoped_lock lock(fault_mutex_);
  return guest_fault_;
}

void KernelState::set_executable_module(XexModule* module) {
  executable_module_ = module;
  if (module != nullptr && IsInitialized() && !IsShuttingDown()) {
    SyncModuleTlsAcrossThreads(module);
    xboxkrnl::SyncExecutableModuleHandle(*this);
  }
}

std::uint16_t KernelState::GetOrAssignModuleTlsIndex(const XexModule* module) {
  if (module == nullptr) {
    return 0xFFFFU;
  }
  if (module == executable_module_ && !module->is_dll()) {
    return 0U;
  }
  const bool has_tls =
      (module->headers().tls_info.has_value() && (module->headers().tls_info->data_size > 0U ||
                                                  module->headers().tls_info->raw_data_size > 0U ||
                                                  module->headers().tls_info->slot_count > 0U)) ||
      (module->tls_index_guest_addr() != 0U);
  if (!has_tls) {
    return 0xFFFFU;
  }
  const std::string key = ExportResolver::NormalizeLibraryName(module->name());
  std::scoped_lock lock(module_tls_mutex_);
  if (const auto it = module_tls_indices_.find(key); it != module_tls_indices_.end()) {
    return it->second;
  }
  // Allocate DLL TLS index from the unified 1-based negative-offset TlsAllocator (`slot >= 1`) so
  // DLL `.tls` block pointers at `tls_static_addr_ - 4 * slot` never collide with dynamic
  // `KeTlsAlloc` slots (`[S7-KRN-01]`).
  const std::uint32_t slot = tls_allocator_.AllocateSlot();
  if (slot == invalid_tls_slot || slot == 0U || slot > max_tls_slots) {
    return 0xFFFFU;
  }
  const auto assigned = static_cast<std::uint16_t>(slot);
  module_tls_indices_[key] = assigned;
  return assigned;
}

void KernelState::SyncModuleTlsAcrossThreads(XexModule* module) {
  if (module == nullptr || memory_ == nullptr || !memory_->IsInitialized() || IsShuttingDown()) {
    return;
  }
  const std::uint16_t tls_idx = GetOrAssignModuleTlsIndex(module);
  if (tls_idx > max_tls_slots) {
    return;
  }
  const std::uint32_t idx_va = module->tls_index_guest_addr();
  if (idx_va != 0U && static_cast<std::uint64_t>(idx_va) + 4ULL <= 0x100000000ULL &&
      !memory::Memory::OverlapsMmioWindow(idx_va, 4U)) {
    const auto first_entry = memory_->shadow_page_table().LoadAddress(idx_va);
    const auto last_entry = memory_->shadow_page_table().LoadAddress(idx_va + 3U);
    if (first_entry.IsAllocated() && last_entry.IsAllocated()) {
      const auto value = static_cast<std::uint32_t>(tls_idx);
      if (first_entry.IsWritable() && last_entry.IsWritable()) {
        memory_->Write<std::uint32_t>(idx_va, value);
      } else if (memory::Memory::IsPhysicalMirrorAddress(idx_va) &&
                 memory::Memory::IsPhysicalMirrorAddress(idx_va + 3U)) {
        // `[S7-KRN-04]`: Patch read-only physical mirror pages directly via the permanently-RW
        // 512 MiB `physical_ram_backing_rw_` alias without calling `mprotect` on physical backing.
        std::array<std::uint8_t, 4> be_bytes{};
        base::StoreBigEndian<std::uint32_t>(be_bytes.data(), value);
        for (std::uint32_t i = 0U; i < 4U; ++i) {
          const std::uint32_t phys = memory::Memory::PhysicalMirrorToPhysical(idx_va + i);
          *memory_->TranslatePhysical(phys) = be_bytes[i];
          memory_->dirty_tracker().MarkPhysicalAddressDirty(phys);
        }
      } else {
        // `[S7-KRN-04]`: Patch read-only `.rdata`/`.data` pages in TitleHeap / VirtualHeap by
        // temporarily elevating write permission (matching `ExportResolver::WritePatchedU32`).
        const auto first_page = base::AlignDown<std::uint32_t>(idx_va, memory::guest_page_size_4k);
        const auto last_page =
            base::AlignDown<std::uint32_t>(idx_va + 3U, memory::guest_page_size_4k);
        const memory::PageAccess prev0 = memory_->QueryProtect(first_page);
        const bool rw0 = !memory::HasWriteAccess(prev0);
        memory::PageAccess prev1 = prev0;
        bool rw1 = false;
        if (rw0) {
          (void)memory_->Protect(first_page, memory::guest_page_size_4k,
                                 memory::CombinePageAccess(prev0, memory::PageAccess::kReadWrite));
        }
        if (last_page != first_page) {
          prev1 = memory_->QueryProtect(last_page);
          rw1 = !memory::HasWriteAccess(prev1);
          if (rw1) {
            (void)memory_->Protect(
                last_page, memory::guest_page_size_4k,
                memory::CombinePageAccess(prev1, memory::PageAccess::kReadWrite));
          }
        }
        memory_->Write<std::uint32_t>(idx_va, value);
        if (rw1) {
          (void)memory_->Protect(last_page, memory::guest_page_size_4k, prev1);
        }
        if (rw0) {
          (void)memory_->Protect(first_page, memory::guest_page_size_4k, prev0);
        }
      }
    }
  }
  const std::vector<ObjectRef<XThread>> threads = GetAllThreads();
  for (const auto& thread : threads) {
    if (thread) {
      thread->EnsureModuleTlsSlot(tls_idx, *module);
    }
  }
}

void KernelState::RefreshKeTimeStampBundle() noexcept {
  const std::uint32_t bundle_addr = ke_timestamp_bundle_guest_addr_.load(std::memory_order_acquire);
  if (bundle_addr == 0U || memory_ == nullptr || !memory_->IsInitialized() || IsShuttingDown()) {
    return;
  }
  const std::uint64_t uptime_ns = base::QueryHostUptimeNs();
  const std::uint64_t interrupt_time_100ns = uptime_ns / 100ULL;
  const std::uint64_t system_time_100ns = base::QueryGuestSystemTime();
  const auto tick_count_ms = static_cast<std::uint32_t>(uptime_ns / 1'000'000ULL);
  // Write aligned 64-bit / 32-bit fields individually to avoid torn guest reads.
  memory_->Write<std::uint64_t>(
      bundle_addr + offsetof(xboxkrnl::GuestTimestampBundle, interrupt_time), interrupt_time_100ns);
  memory_->Write<std::uint64_t>(bundle_addr + offsetof(xboxkrnl::GuestTimestampBundle, system_time),
                                system_time_100ns);
  memory_->Write<std::uint32_t>(bundle_addr + offsetof(xboxkrnl::GuestTimestampBundle, tick_count),
                                tick_count_ms);
  memory_->Write<std::uint32_t>(bundle_addr + offsetof(xboxkrnl::GuestTimestampBundle, padding),
                                0U);
}

void KernelState::RequestTitleTermination(std::uint32_t exit_code) {
  title_exit_code_.store(exit_code, std::memory_order_release);
  title_termination_requested_.store(true, std::memory_order_release);

  // Snapshot registered threads under threads_mutex_, then release before calling Terminate()
  // to preserve lock order (XThread::Create locks lifecycle_mutex_ -> threads_mutex_).
  std::vector<ObjectRef<XThread>> threads = GetAllThreads();
  for (auto& thread : threads) {
    if (thread) {
      thread->Terminate(exit_code);
    }
  }
  {
    std::scoped_lock io_lock(async_io_mutex_);
  }
  async_io_space_cv_.notify_all();
  async_io_cv_.notify_all();
  wait_coordinator_.NotifyAll();
}

}  // namespace xello::kernel
