// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/xthread.h"

#include "xello/base/bit_ops.h"
#include "xello/base/clock.h"
#include "xello/base/logging.h"
#include "xello/base/threading.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_exception_handler.h"
#include "xello/cpu/a64/a64_reservation.h"
#include "xello/cpu/ppc/ppc_fpscr.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/memory/dirty_tracker.h"
#include "xello/memory/memory.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <csetjmp>
#include <csignal>
#include <cstring>
#include <pthread.h>
#include <sys/ucontext.h>
#include <utility>

namespace xello::kernel {

namespace {

thread_local XThread* g_current_xthread = nullptr;

std::once_flag g_cancel_sig_once;

[[nodiscard]] bool IsGuestRangeReadable(const memory::Memory& mem, std::uint32_t guest_addr,
                                        std::uint32_t size) noexcept {
  if (size == 0U) {
    return true;
  }
  const std::uint64_t end =
      static_cast<std::uint64_t>(guest_addr) + static_cast<std::uint64_t>(size);
  if (end > 0x100000000ULL) {
    return false;
  }
  std::uint64_t page = static_cast<std::uint64_t>(guest_addr) & ~0xFFFULL;
  while (page < end) {
    const auto entry = mem.shadow_page_table().LoadAddress(static_cast<std::uint32_t>(page));
    if (entry.Access() == memory::PageAccess::kNoAccess) {
      return false;
    }
    page += memory::guest_page_size_4k;
  }
  return true;
}

[[nodiscard]] std::uintptr_t ExtractCancelSignalHostPc(void* ucontext_ptr) noexcept {
  if (ucontext_ptr == nullptr) {
    return 0U;
  }
  auto* uc = static_cast<ucontext_t*>(ucontext_ptr);
  if (uc->uc_mcontext == nullptr) {
    return 0U;
  }
#if defined(__arm64__)
  return static_cast<std::uintptr_t>(__darwin_arm_thread_state64_get_pc(uc->uc_mcontext->__ss));
#else
  return 0U;
#endif
}

// SIGUSR1 handler installed ONCE for process lifetime (never restored to SIG_DFL so queued
// SIGUSR1 signals can never kill the host process). Strictly a no-op whenever host_pc is outside
// MAP_JIT, recovery_jmp is unset, or termination has not been requested. Rather than calling
// siglongjmp directly from signal context, redirects ucontext PC to XelloCooperativeJitUnwind so
// sigreturn exits the signal handler cleanly before unwinding pure MAP_JIT frames.
void CancelSignalHandler(int /*sig*/, siginfo_t* /*info*/, void* ucontext_ptr) noexcept {
  const std::uintptr_t host_pc = ExtractCancelSignalHostPc(ucontext_ptr);
  if (host_pc == 0U) {
    return;
  }

  cpu::a64::ActiveGuestThreadState* state = cpu::a64::A64ExceptionHandler::CurrentThreadState();
  if (state == nullptr || !state->has_recovery_jmp || state->recovery_jmp == nullptr ||
      !cpu::a64::A64ExceptionHandler::IsGuestCodePc(state->code_cache, host_pc) ||
      state->fastmem_mmio_trap.active != 0U || state->ctx == nullptr) {
    return;
  }

  auto* cur = static_cast<XThread*>(state->ctx->thread_state);
  if (cur == nullptr) {
    return;
  }
  const KernelState* ks = cur->kernel_state();
  const bool terminating =
      cur->IsTerminationRequested() ||
      (ks != nullptr && (ks->IsTitleTerminationRequested() || ks->IsShuttingDown()));
  if (!terminating) {
    return;
  }

  (void)cpu::a64::ReleaseActiveReservation(state->ctx);
  state->termination_requested.store(true, std::memory_order_release);
  state->unwinding_for_termination = true;
  state->last_fault = cpu::a64::GuestFaultRecord{};
#if defined(__arm64__)
  auto* uc = static_cast<ucontext_t*>(ucontext_ptr);
  __darwin_arm_thread_state64_set_pc_fptr(uc->uc_mcontext->__ss, &XelloCooperativeJitUnwind);
#else
  ::siglongjmp(*state->recovery_jmp, 1);
#endif
}

void EnsureCancelSignalHandlerInstalled() noexcept {
  std::call_once(g_cancel_sig_once, []() noexcept {
    struct sigaction sa{};
    sa.sa_sigaction = &CancelSignalHandler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    (void)::sigaction(SIGUSR1, &sa, nullptr);
  });
}

struct ScopedCurrentXThread {
  XThread* previous = nullptr;

  explicit ScopedCurrentXThread(XThread* current) noexcept : previous(g_current_xthread) {
    g_current_xthread = current;
  }

  ~ScopedCurrentXThread() noexcept { g_current_xthread = previous; }

  ScopedCurrentXThread(const ScopedCurrentXThread&) = delete;
  ScopedCurrentXThread& operator=(const ScopedCurrentXThread&) = delete;
  ScopedCurrentXThread(ScopedCurrentXThread&&) = delete;
  ScopedCurrentXThread& operator=(ScopedCurrentXThread&&) = delete;
};

struct ScopedBoundGuestState {
  XThread* thread = nullptr;
  cpu::a64::ActiveGuestThreadState* previous = nullptr;

  ScopedBoundGuestState(XThread* t, cpu::a64::ActiveGuestThreadState* next)
      : thread(t), previous(t != nullptr ? t->SwapActiveGuestState(next) : nullptr) {}

  ~ScopedBoundGuestState() noexcept {
    if (thread != nullptr) {
      (void)thread->SwapActiveGuestState(previous);
    }
  }

  ScopedBoundGuestState(const ScopedBoundGuestState&) = delete;
  ScopedBoundGuestState& operator=(const ScopedBoundGuestState&) = delete;
  ScopedBoundGuestState(ScopedBoundGuestState&&) = delete;
  ScopedBoundGuestState& operator=(ScopedBoundGuestState&&) = delete;
};

[[nodiscard]] std::uint32_t LowestCpuFromAffinity(std::uint32_t affinity_mask) noexcept {
  const std::uint32_t masked = affinity_mask & all_hardware_threads_mask;
  if (masked == 0U) {
    return 0U;
  }
  return static_cast<std::uint32_t>(std::countr_zero(masked));
}

// Writes a DLL's 1-based negative-offset TLS slot index into its relocated PE DataDirectory[9]
// `AddressOfIndex` (`_tls_index`), temporarily elevating write access on read-only `.rdata` pages
// and restoring original page permissions without touching physical RAM protections.
void PatchModuleTlsIndexInGuestRam(memory::Memory& mem, std::uint32_t idx_va,
                                   std::uint16_t tls_idx) {
  if (idx_va == 0U || tls_idx == 0U || tls_idx > max_tls_slots ||
      static_cast<std::uint64_t>(idx_va) + sizeof(std::uint32_t) > 0x100000000ULL ||
      memory::Memory::OverlapsMmioWindow(idx_va, sizeof(std::uint32_t))) {
    return;
  }
  const auto first_entry = mem.shadow_page_table().LoadAddress(idx_va);
  const auto last_entry = mem.shadow_page_table().LoadAddress(idx_va + 3U);
  if (!first_entry.IsAllocated() || !last_entry.IsAllocated()) {
    return;
  }
  const auto value = static_cast<std::uint32_t>(tls_idx);
  if (first_entry.IsReadable() && last_entry.IsReadable() &&
      mem.Read<std::uint32_t>(idx_va) == value) {
    return;
  }
  static std::mutex patch_mutex;
  std::scoped_lock lock(patch_mutex);
  const auto cur_first = mem.shadow_page_table().LoadAddress(idx_va);
  const auto cur_last = mem.shadow_page_table().LoadAddress(idx_va + 3U);
  if (!cur_first.IsAllocated() || !cur_last.IsAllocated()) {
    return;
  }
  if (cur_first.IsReadable() && cur_last.IsReadable() && mem.Read<std::uint32_t>(idx_va) == value) {
    return;
  }
  if (cur_first.IsWritable() && cur_last.IsWritable()) {
    mem.Write<std::uint32_t>(idx_va, value);
    return;
  }
  if (memory::Memory::IsPhysicalMirrorAddress(idx_va) &&
      memory::Memory::IsPhysicalMirrorAddress(idx_va + 3U)) {
    std::array<std::uint8_t, 4> be_bytes{};
    base::StoreBigEndian<std::uint32_t>(be_bytes.data(), value);
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      const std::uint32_t phys = memory::Memory::PhysicalMirrorToPhysical(idx_va + i);
      *mem.TranslatePhysical(phys) = be_bytes[i];
      mem.dirty_tracker().MarkPhysicalAddressDirty(phys);
    }
    return;
  }
  const auto first_page = base::AlignDown<std::uint32_t>(idx_va, memory::guest_page_size_4k);
  const auto last_page = base::AlignDown<std::uint32_t>(idx_va + 3U, memory::guest_page_size_4k);
  const memory::PageAccess prev0 = mem.QueryProtect(first_page);
  const bool rw0 = !memory::HasWriteAccess(prev0);
  memory::PageAccess prev1 = prev0;
  bool rw1 = false;
  if (rw0) {
    (void)mem.Protect(first_page, memory::guest_page_size_4k,
                      memory::CombinePageAccess(prev0, memory::PageAccess::kReadWrite));
  }
  if (last_page != first_page) {
    prev1 = mem.QueryProtect(last_page);
    rw1 = !memory::HasWriteAccess(prev1);
    if (rw1) {
      (void)mem.Protect(last_page, memory::guest_page_size_4k,
                        memory::CombinePageAccess(prev1, memory::PageAccess::kReadWrite));
    }
  }
  mem.Write<std::uint32_t>(idx_va, value);
  if (rw1) {
    (void)mem.Protect(last_page, memory::guest_page_size_4k, prev1);
  }
  if (rw0) {
    (void)mem.Protect(first_page, memory::guest_page_size_4k, prev0);
  }
}

}  // namespace

// ============================================================================
// TlsAllocator (Unified 1-Based Xenon Negative-Offset TLS Slots: 1 .. max_tls_slots)
// ============================================================================

std::uint32_t TlsAllocator::AllocateSlot() {
  std::scoped_lock lock(mutex_);
  for (std::size_t word = 0U; word < bitmap_.size(); ++word) {
    const std::uint64_t inverted = ~bitmap_[word];
    if (inverted != 0ULL) {
      const auto bit = static_cast<std::uint32_t>(std::countr_zero(inverted));
      bitmap_[word] |= (1ULL << bit);
      ++allocated_count_;
      // Slot indices are 1-based so `tls_static_addr_ - 4 * slot` never aliases
      // `default.xex`'s static `.tls` at `[tls_static_addr_, +tls_static_size_)`.
      return static_cast<std::uint32_t>(word * 64U) + bit + 1U;
    }
  }
  return invalid_tls_slot;
}

bool TlsAllocator::FreeSlot(std::uint32_t slot) {
  if (slot == 0U || slot > max_tls_slots) {
    return false;
  }
  const std::uint32_t bit_index = slot - 1U;
  std::scoped_lock lock(mutex_);
  const std::size_t word = bit_index / 64U;
  const std::uint64_t mask = 1ULL << (bit_index % 64U);
  if ((bitmap_[word] & mask) == 0ULL) {
    return false;
  }
  bitmap_[word] &= ~mask;
  if (allocated_count_ > 0U) {
    --allocated_count_;
  }
  return true;
}

bool TlsAllocator::IsSlotAllocated(std::uint32_t slot) const noexcept {
  if (slot == 0U || slot > max_tls_slots) {
    return false;
  }
  const std::uint32_t bit_index = slot - 1U;
  std::scoped_lock lock(mutex_);
  const std::size_t word = bit_index / 64U;
  const std::uint64_t mask = 1ULL << (bit_index % 64U);
  return (bitmap_[word] & mask) != 0ULL;
}

std::size_t TlsAllocator::AllocatedCount() const noexcept {
  std::scoped_lock lock(mutex_);
  return allocated_count_;
}

void TlsAllocator::Reset() noexcept {
  std::scoped_lock lock(mutex_);
  bitmap_.fill(0ULL);
  allocated_count_ = 0U;
}

// ============================================================================
// XThread
// ============================================================================

XThread::XThread(KernelState* kernel_state, XThreadCreateParams params)
    : XObject(kernel_state, ObjectType::kThread),
      params_(std::move(params)),
      context_(std::make_unique<cpu::ppc::PPCContext>()) {
  if (!params_.name.empty()) {
    set_name(params_.name);
  }
}

XThread::~XThread() {
  if (!terminated_.load(std::memory_order_acquire)) {
    Terminate(exit_code_.load(std::memory_order_acquire));
  }
  bool self_destruct = false;
  {
    std::scoped_lock lock(lifecycle_mutex_);
    if (host_thread_.joinable() && host_thread_.get_id() == std::this_thread::get_id()) {
      host_thread_.detach();
      joined_ = true;
      self_destruct = true;
    }
  }
  if (self_destruct) {
    join_cv_.notify_all();
  } else {
    Join();
  }
  CleanupGuestResources();
}

XThread* XThread::GetCurrentThread() noexcept {
  return g_current_xthread;
}

std::uint32_t XThread::GetCurrentThreadId() noexcept {
  return (g_current_xthread != nullptr) ? g_current_xthread->thread_id() : 0U;
}

bool XThread::AllocateGuestResources() {
  if (guest_resources_allocated_) {
    return true;
  }
  if (kernel_state_ == nullptr || kernel_state_->memory() == nullptr ||
      !kernel_state_->memory()->IsInitialized()) {
    return true;
  }

  memory::Memory& mem = *kernel_state_->memory();

  // 1. Allocate 4 KiB guest KPCR and 512 B guest KTHREAD from the O(1) TLSF kernel heap (<
  // 0xA0000000).
  kpcr_guest_addr_ = kernel_state_->AllocateKernelMemory(sizeof(GuestKpcr), 0x1000U);
  if (kpcr_guest_addr_ == 0U) {
    return false;
  }
  kpcr_guest_addr_atomic_.store(kpcr_guest_addr_, std::memory_order_release);
  kthread_guest_addr_ = kernel_state_->AllocateKernelMemory(sizeof(GuestKthread), 128U);
  if (kthread_guest_addr_ == 0U) {
    CleanupGuestResources();
    return false;
  }

  // 2. Allocate unified Xenon negative-offset guest TLS arena (`[S7-KRN-01]`):
  //      [negative 32-bit TLS slots 1..tls_slot_count_ at `tls_static_addr_ - 4 * slot`]
  //      [tls_static_addr_: main XEX static `.tls` copy (`KPCR+0x00` & `KTHREAD+0x68`)]
  //      [dependent DLL static `.tls` copies (pointed to by `tls_static_addr_ - 4 * dll_slot`)]
  //    On retail Xbox 360:
  //      - `default.xex` `__declspec(thread)` reads positive offsets from `0(r13)`
  //      (`tls_static_addr_`).
  //      - Dynamic `KeTlsAlloc` slots and loaded DLL `_tls_index` (`slot >= 1`) share the unified
  //        32-bit slot array growing negatively immediately below `tls_static_addr_` at
  //        `tls_static_addr_ - 4 * slot`.
  std::uint32_t static_tls_size = 16U;
  std::uint32_t static_tls_raw_addr = 0U;
  std::uint32_t static_tls_raw_size = 0U;
  const XexModule* exe = kernel_state_->executable_module();
  if (exe != nullptr && exe->headers().tls_info.has_value()) {
    const Xex2TlsInfo& tls_info = *exe->headers().tls_info;
    const std::uint32_t logical_size = std::max(tls_info.data_size, tls_info.raw_data_size);
    static_tls_size = std::max<std::uint32_t>(16U, base::AlignUp<std::uint32_t>(logical_size, 16U));
    static_tls_raw_addr = tls_info.raw_data_address;
    static_tls_raw_size = std::min(tls_info.raw_data_size, static_tls_size);
    tls_slot_count_ = std::max<std::uint32_t>(max_tls_slots, tls_info.slot_count);
  }

  struct DllTlsInit {
    std::uint16_t slot = 0U;
    std::uint32_t static_size = 0U;
    std::uint32_t raw_addr = 0U;
    std::uint32_t raw_size = 0U;
    std::uint32_t idx_va = 0U;
  };
  std::vector<DllTlsInit> dll_tls_inits;
  std::uint32_t total_dll_static_bytes = 0U;
  for (XexModule* mod : kernel_state_->module_manager().SnapshotModules()) {
    if (mod == nullptr || mod == exe) {
      continue;
    }
    const std::uint16_t slot = kernel_state_->GetOrAssignModuleTlsIndex(mod);
    if (slot == 0U || slot > tls_slot_count_) {
      continue;
    }
    std::uint32_t d_size = 16U;
    std::uint32_t d_raw_addr = 0U;
    std::uint32_t d_raw_size = 0U;
    if (mod->headers().tls_info.has_value()) {
      const Xex2TlsInfo& d_tls = *mod->headers().tls_info;
      const std::uint32_t logical_size = std::max(d_tls.data_size, d_tls.raw_data_size);
      d_size = std::max<std::uint32_t>(16U, base::AlignUp<std::uint32_t>(logical_size, 16U));
      d_raw_addr = d_tls.raw_data_address;
      d_raw_size = std::min(d_tls.raw_data_size, d_size);
    }
    dll_tls_inits.push_back(DllTlsInit{
        .slot = slot,
        .static_size = d_size,
        .raw_addr = d_raw_addr,
        .raw_size = d_raw_size,
        .idx_va = mod->tls_index_guest_addr(),
    });
    total_dll_static_bytes += d_size;
  }

  const auto negative_slot_bytes = base::AlignUp<std::uint32_t>(
      tls_slot_count_ * static_cast<std::uint32_t>(sizeof(std::uint32_t)), 16U);
  const auto total_tls_bytes = base::AlignUp<std::uint32_t>(
      negative_slot_bytes + static_tls_size + total_dll_static_bytes, memory::host_page_size_16k);
  tls_alloc_base_ = mem.AllocateVirtual(total_tls_bytes, memory::host_page_size_16k,
                                        memory::PageAccess::kReadWrite);
  if (tls_alloc_base_ == 0U) {
    CleanupGuestResources();
    return false;
  }
  mem.ZeroGuest(tls_alloc_base_, total_tls_bytes);

  tls_static_addr_ = tls_alloc_base_ + negative_slot_bytes;
  tls_static_addr_atomic_.store(tls_static_addr_, std::memory_order_release);
  tls_directory_addr_ = tls_static_addr_;
  tls_guest_addr_ = tls_static_addr_;
  tls_static_size_ = static_tls_size;
  tls_static_initialized_module_ = exe;
  if (static_tls_raw_addr != 0U && static_tls_raw_size > 0U) {
    if (IsGuestRangeReadable(mem, static_tls_raw_addr, static_tls_raw_size)) {
      mem.CopyFromGuest(mem.TranslateVirtual(tls_static_addr_), static_tls_raw_addr,
                        static_tls_raw_size);
    } else {
      XELLO_LOG_WARN(base::LogCategory::kKernel,
                     "XThread: static TLS template 0x{:08X}+0x{:X} is not mapped; zero-filled",
                     static_tls_raw_addr, static_tls_raw_size);
    }
  }

  std::uint32_t tls_cursor = negative_slot_bytes + static_tls_size;
  for (const DllTlsInit& dll : dll_tls_inits) {
    PatchModuleTlsIndexInGuestRam(mem, dll.idx_va, dll.slot);
    const std::uint32_t dll_tls_va = tls_alloc_base_ + tls_cursor;
    if (dll.raw_addr != 0U && dll.raw_size > 0U &&
        IsGuestRangeReadable(mem, dll.raw_addr, dll.raw_size)) {
      mem.CopyFromGuest(mem.TranslateVirtual(dll_tls_va), dll.raw_addr, dll.raw_size);
    }
    const std::uint32_t slot_va =
        tls_static_addr_ - (static_cast<std::uint32_t>(dll.slot) * sizeof(std::uint32_t));
    auto* slot_word = reinterpret_cast<std::uint32_t*>(mem.TranslateVirtual(slot_va));
    std::atomic_ref<std::uint32_t>(*slot_word)
        .store(base::ByteSwap(dll_tls_va), std::memory_order_release);
    tls_cursor += dll.static_size;
  }

  // 3. Allocate 64 KiB-aligned guest stack in 4 KiB VirtualHeap (< 0x40000000 -> kKnownVirtualLow
  // for r1). Retail Xbox 360 thread stacks are 64 KiB-aligned (`stack_base & 0xFFFF == 0`), which
  // runtimes such as XNA `RuntimeHost.xex` rely on when deriving stack bounds (`(sp & ~0xFFFF)`).
  // Honor XEX_HEADER_DEFAULT_STACK_SIZE whenever the caller passes stack_size == 0.
  std::uint32_t default_stack = default_thread_stack_size;
  if (const XexModule* exe = kernel_state_->executable_module();
      exe != nullptr && exe->headers().default_stack_size != 0U) {
    default_stack = std::max(default_stack, exe->headers().default_stack_size);
  }
  std::uint32_t requested_stack = (params_.stack_size == 0U) ? default_stack : params_.stack_size;
  requested_stack = std::clamp(requested_stack, min_thread_stack_size, max_thread_stack_size);
  stack_alloc_size_ = base::AlignUp<std::uint32_t>(requested_stack, memory::guest_page_size_64k);

  stack_limit_ = mem.AllocateVirtual(stack_alloc_size_, memory::guest_page_size_64k,
                                     memory::PageAccess::kReadWrite);
  if (stack_limit_ == 0U) {
    CleanupGuestResources();
    return false;
  }
  stack_base_ = stack_limit_ + stack_alloc_size_;

  // 4. Zero-initialize and populate guest KPCR and KTHREAD.
  mem.ZeroGuest(kpcr_guest_addr_, sizeof(GuestKpcr));
  mem.ZeroGuest(kthread_guest_addr_, sizeof(GuestKthread));

  guest_resources_allocated_ = true;
  set_guest_object_ptr(kthread_guest_addr_);
  SyncGuestControlBlocks();

  // 5. Initialize PPCContext registers (r13 = KPCR, r1 = aligned top of guest stack, r3 = param).
  *context_ = cpu::ppc::PPCContext{};
  context_->r[1] = static_cast<std::uint64_t>((stack_base_ - 0x80U) & ~0xFU);
  context_->r[3] = static_cast<std::uint64_t>(params_.start_param);
  context_->r[13] = static_cast<std::uint64_t>(kpcr_guest_addr_);
  context_->lr = 0ULL;
  context_->thread_id = processor_number_.load(std::memory_order_acquire);
  context_->virtual_membase = mem.virtual_membase();
  context_->physical_membase = mem.physical_ram_backing_rw();
  context_->dirty_table_base = mem.dirty_table_base();
  context_->kernel_state = kernel_state_;
  context_->thread_state = this;

  return true;
}

void XThread::SyncGuestControlBlocks() noexcept {
  std::scoped_lock res_lock(guest_resources_mutex_);
  if (!guest_resources_allocated_ || kernel_state_ == nullptr ||
      kernel_state_->memory() == nullptr || !kernel_state_->memory()->IsInitialized()) {
    return;
  }

  memory::Memory& mem = *kernel_state_->memory();
  auto* kpcr = reinterpret_cast<GuestKpcr*>(mem.TranslateVirtual(kpcr_guest_addr_));
  auto* kthread = reinterpret_cast<GuestKthread*>(mem.TranslateVirtual(kthread_guest_addr_));

  const auto cpu_idx = static_cast<std::uint8_t>(processor_number_.load(std::memory_order_acquire));

  // Authentic Xbox 360 Xenon KPCR+0x00 & KTHREAD+0x68 ABI (`[S7-KRN-01]`):
  //   - Both `KPCR::tls_ptr` (`0(r13)`) and `KTHREAD::tls_address` (`+0x68`) point directly to
  //     `tls_static_addr_` (`default.xex` static `.tls` at positive offsets `+0, +4, ...`).
  //   - Unified 32-bit TLS slots `1..tls_slot_count_` (both `KeTlsAlloc` and loaded DLL module
  //     `_tls_index` slots) grow negatively immediately below `tls_static_addr_` at
  //     `tls_static_addr_ - 4 * slot`.
  kpcr->tls_ptr = tls_static_addr_;
  kpcr->pcr_ptr = kpcr_guest_addr_;
  kpcr->stack_base_ptr = stack_base_;
  kpcr->stack_end_ptr = stack_limit_;
  kpcr->current_thread = kthread_guest_addr_;
  kpcr->current_cpu = cpu_idx;

  kthread->type = 6U;  // ThreadObject
  kthread->signal_state = terminated_.load(std::memory_order_acquire) ? 1 : 0;
  kthread->stack_base = stack_base_;
  kthread->stack_limit = stack_limit_;
  kthread->stack_kernel = stack_base_;
  kthread->tls_address = tls_static_addr_;
  kthread->priority = priority_.load(std::memory_order_acquire);
  kthread->fiber_ptr = fiber_data_ptr_;
  kthread->create_time = create_time_;
  kthread->exit_status = exit_code_.load(std::memory_order_acquire);
  kthread->current_cpu = cpu_idx;
  kthread->affinity_mask = affinity_mask_.load(std::memory_order_acquire);
  kthread->thread_id = thread_id_;
  kthread->start_address = params_.start_address;
  kthread->last_error = last_error_.load(std::memory_order_acquire);
  kthread->creation_flags = params_.creation_flags;
  kthread->process_type = ((params_.creation_flags & x_thread_flag_system) != 0U) ? 2U : 1U;
}

void XThread::CleanupGuestResources() {
  std::uint32_t kthread_addr = 0U;
  std::uint32_t kpcr_addr = 0U;
  std::uint32_t tls_base = 0U;
  std::vector<std::uint32_t> extra_tls;
  std::uint32_t stack_lim = 0U;
  std::uint32_t um_trap_frame = 0U;
  {
    std::scoped_lock res_lock(guest_resources_mutex_);
    if (!guest_resources_allocated_) {
      return;
    }
    guest_resources_allocated_ = false;
    kthread_addr = std::exchange(kthread_guest_addr_, 0U);
    kpcr_addr = std::exchange(kpcr_guest_addr_, 0U);
    kpcr_guest_addr_atomic_.store(0U, std::memory_order_release);
    tls_base = std::exchange(tls_alloc_base_, 0U);
    tls_directory_addr_ = 0U;
    tls_static_addr_ = 0U;
    tls_static_addr_atomic_.store(0U, std::memory_order_release);
    tls_static_size_ = 0U;
    tls_static_initialized_module_ = nullptr;
    tls_guest_addr_ = 0U;
    extra_tls = std::move(extra_tls_allocs_);
    extra_tls_allocs_.clear();
    um_trap_frame = std::exchange(user_mode_trap_frame_va_, 0U);
    stack_lim = std::exchange(stack_limit_, 0U);
    stack_base_ = 0U;
    stack_alloc_size_ = 0U;
  }

  if (kernel_state_ != nullptr && kernel_state_->IsInitialized()) {
    if (kthread_addr != 0U) {
      kernel_state_->object_table().UnregisterGuestObject(kthread_addr, this);
      kernel_state_->FreeKernelMemory(kthread_addr);
    }
    if (kpcr_addr != 0U) {
      kernel_state_->FreeKernelMemory(kpcr_addr);
    }
    if (um_trap_frame != 0U) {
      kernel_state_->FreeKernelMemory(um_trap_frame);
    }
    if (kernel_state_->memory() != nullptr && kernel_state_->memory()->IsInitialized()) {
      if (tls_base != 0U) {
        (void)kernel_state_->memory()->Deallocate(tls_base);
      }
      for (const std::uint32_t extra_va : extra_tls) {
        if (extra_va != 0U) {
          (void)kernel_state_->memory()->Deallocate(extra_va);
        }
      }
      if (stack_lim != 0U) {
        (void)kernel_state_->memory()->Deallocate(stack_lim);
      }
    }
  }

  set_guest_object_ptr(0U);
}

bool XThread::Create(bool register_in_kernel) {
  std::unique_lock lock(lifecycle_mutex_);
  if (created_) {
    return false;
  }

  create_time_ = base::QueryGuestSystemTime();
  if (kernel_state_ != nullptr) {
    thread_id_ = kernel_state_->AllocateThreadId();
    const std::uint32_t hw_cpu = (params_.hardware_thread < max_hardware_threads)
                                     ? params_.hardware_thread
                                     : kernel_state_->AllocateNextHardwareThread();
    processor_number_.store(hw_cpu, std::memory_order_release);
    affinity_mask_.store((params_.hardware_thread < max_hardware_threads)
                             ? (1U << hw_cpu)
                             : all_hardware_threads_mask,
                         std::memory_order_release);
  } else {
    static std::atomic<std::uint32_t> standalone_tid{0x1000U};
    thread_id_ = standalone_tid.fetch_add(1U, std::memory_order_relaxed);
    const std::uint32_t hw_cpu =
        (params_.hardware_thread < max_hardware_threads) ? params_.hardware_thread : 0U;
    processor_number_.store(hw_cpu, std::memory_order_release);
    affinity_mask_.store((params_.hardware_thread < max_hardware_threads)
                             ? (1U << hw_cpu)
                             : all_hardware_threads_mask,
                         std::memory_order_release);
  }

  if (!AllocateGuestResources()) {
    return false;
  }

  if ((params_.creation_flags & x_create_suspended) != 0U) {
    suspend_count_ = 1U;
  } else {
    suspend_count_ = 0U;
  }
  suspend_count_atomic_.store(suspend_count_, std::memory_order_release);

  {
    std::scoped_lock res_lock(guest_resources_mutex_);
    if (guest_resources_allocated_ && kernel_state_ != nullptr &&
        kernel_state_->memory() != nullptr && kernel_state_->memory()->IsInitialized()) {
      auto* kthread = reinterpret_cast<GuestKthread*>(
          kernel_state_->memory()->TranslateVirtual(kthread_guest_addr_));
      kthread->suspend_count = suspend_count_;
    }
  }

  const bool already_terminating =
      (kernel_state_ != nullptr &&
       (kernel_state_->IsTitleTerminationRequested() || kernel_state_->IsShuttingDown()));

  registered_in_kernel_ = register_in_kernel && (kernel_state_ != nullptr);
  if (registered_in_kernel_) {
    if (!kernel_state_->RegisterThread(this)) {
      registered_in_kernel_ = false;
      CleanupGuestResources();
      return false;
    }
    if (kthread_guest_addr_ != 0U) {
      kernel_state_->object_table().RegisterGuestObject(kthread_guest_addr_, this);
    }
    // `[P1-LDR-02]` Dekker handshake closing the window between AllocateGuestResources() and
    // RegisterThread(): any DLL loaded concurrently before this thread became visible to
    // KernelState::GetAllThreads() is guaranteed to be seen here and initialized before start.
    const XexModule* exe_mod = kernel_state_->executable_module();
    for (XexModule* mod : kernel_state_->module_manager().SnapshotModules()) {
      if (mod == nullptr || mod == exe_mod) {
        continue;
      }
      const std::uint16_t slot = kernel_state_->GetOrAssignModuleTlsIndex(mod);
      if (slot != 0U && slot <= tls_slot_count_) {
        EnsureModuleTlsSlot(slot, *mod);
      }
    }
  }

  created_ = true;
  join_in_progress_ = false;
  joined_ = false;
  terminated_.store(false, std::memory_order_release);
  {
    std::scoped_lock exit_lock(exit_mutex_);
    host_thread_exited_ = false;
  }
  termination_requested_.store(already_terminating, std::memory_order_release);

  std::string host_name =
      params_.name.empty() ? ("xthread-" + std::to_string(thread_id_)) : params_.name;

  // Retain a self-reference for the lifetime of ThreadMain() so dropping all external refs
  // while the thread is still executing never destroys `this` mid-flight.
  Retain();
  try {
    host_thread_ = base::SpawnThread(base::ThreadRole::kGuestCpu, std::move(host_name),
                                     [this]() { ThreadMain(); });
  } catch (...) {
    Release();
    if (registered_in_kernel_) {
      kernel_state_->UnregisterThread(thread_id_);
      registered_in_kernel_ = false;
    }
    created_ = false;
    CleanupGuestResources();
    throw;
  }
  return true;
}

void XThread::WaitIfSuspended() {
  std::unique_lock lock(lifecycle_mutex_);
  const auto can_wake = [this]() noexcept {
    const bool title_stopping =
        (kernel_state_ != nullptr &&
         (kernel_state_->IsTitleTerminationRequested() || kernel_state_->IsShuttingDown()));
    return suspend_count_ == 0U || termination_requested_.load(std::memory_order_acquire) ||
           title_stopping;
  };
  while (!can_wake()) {
    (void)suspend_cv_.wait_for(lock, std::chrono::milliseconds(50), can_wake);
  }
}

void XThread::ThreadMain() {
  // Adopt the self-reference retained in Create() so `this` remains valid until ThreadMain exits.
  ObjectRef<XThread> self_guard(this, ObjectRef<XThread>::AdoptTag{});
  (void)base::SetCurrentThreadRole(base::ThreadRole::kGuestCpu);
  ScopedBoundGuestState clear_guest_state_guard(this, nullptr);
  ScopedCurrentXThread current_guard(this);

  // CRITICAL ReXGlue/Xenia Invariant: Initialize host ARM64 FPCR on thread creation!
  cpu::ppc::PPCFPSCR::InitHost(context_->fpscr);

  WaitIfSuspended();

  std::uint32_t result_code = exit_code_.load(std::memory_order_acquire);
  const bool title_stopping =
      (kernel_state_ != nullptr &&
       (kernel_state_->IsTitleTerminationRequested() || kernel_state_->IsShuttingDown()));
  if (!termination_requested_.load(std::memory_order_acquire) && !title_stopping) {
    running_.store(true, std::memory_order_release);
    if (kernel_state_ != nullptr && params_.start_address != 0U) {
      xboxkrnl::InvokeThreadNotifications(*kernel_state_, *this, /*create=*/true);
    }
    result_code = Execute();
    if (kernel_state_ != nullptr && params_.start_address != 0U) {
      xboxkrnl::InvokeThreadNotifications(*kernel_state_, *this, /*create=*/false);
    }
    running_.store(false, std::memory_order_release);
  }

  exit_code_.store(result_code, std::memory_order_release);

  // Abandon any mutants and RTL_CRITICAL_SECTIONs still held by this thread on exit so peer
  // threads waiting on abandoned synchronization objects never deadlock (`[S7-KRN-04]`).
  if (kernel_state_ != nullptr) {
    kernel_state_->AbandonMutantsOwnedBy(thread_id_);
    xboxkrnl::AbandonCriticalSectionsOwnedBy(*kernel_state_, kthread_guest_addr_, thread_id_);
  }

  {
    WaitCoordinator& coord = wait_coordinator();
    WaitCoordinator::WakeBatch wake_batch;
    {
      std::scoped_lock lock(coord.mutex());
      terminated_.store(true, std::memory_order_release);
      {
        std::scoped_lock res_lock(guest_resources_mutex_);
        if (guest_resources_allocated_ && kernel_state_ != nullptr &&
            kernel_state_->memory() != nullptr && kernel_state_->memory()->IsInitialized()) {
          auto* kthread = reinterpret_cast<GuestKthread*>(
              kernel_state_->memory()->TranslateVirtual(kthread_guest_addr_));
          kthread->signal_state = 1;
          kthread->exit_status = result_code;
          kthread->exit_time = base::QueryGuestSystemTime();
        }
      }
      if (HasWaitersLocked()) {
        (void)coord.WakeObjectLocked(this, std::numeric_limits<std::uint32_t>::max(), &wake_batch);
      }
    }
  }

  // `[S6-KRN-05]`: Dekker handshake with OnAllHandlesClosed() / MarkDetached() so an exited
  // thread with zero open guest handles immediately reaps its guest stack, TLS block, KPCR, and
  // KTHREAD before unblocking Join() or letting self_guard destroy `this`.
  thread_exited_for_reap_.store(true, std::memory_order_seq_cst);
  if (reap_on_exit_.load(std::memory_order_seq_cst)) {
    TryReapExitedResources();
  }

  {
    std::scoped_lock exit_lock(exit_mutex_);
    host_thread_exited_ = true;
  }
  exit_cv_.notify_all();
}

void XThread::MarkDetached() {
  reap_on_exit_.store(true, std::memory_order_seq_cst);
  if (thread_exited_for_reap_.load(std::memory_order_seq_cst)) {
    TryReapExitedResources();
  }
}

void XThread::OnAllHandlesClosed() {
  reap_on_exit_.store(true, std::memory_order_seq_cst);
  if (thread_exited_for_reap_.load(std::memory_order_seq_cst)) {
    TryReapExitedResources();
  }
}

void XThread::OnPointerReferencesZero() {
  if (reap_on_exit_.load(std::memory_order_seq_cst) &&
      thread_exited_for_reap_.load(std::memory_order_seq_cst)) {
    TryReapExitedResources();
  }
}

void XThread::TryReapExitedResources() {
  if (handle_ref_count() > 0 || pointer_ref_count() > 0) {
    return;
  }
  if (reaped_.exchange(true, std::memory_order_acq_rel)) {
    return;
  }
  // Keep `this` alive across CleanupGuestResources() and UnregisterThread() so dropping the
  // KernelState map reference cannot destroy `this` before cleanup completes.
  const ObjectRef<XThread> keep_alive = RetainObject(this);
  CleanupGuestResources();
  if (registered_in_kernel_ && kernel_state_ != nullptr) {
    kernel_state_->UnregisterThread(thread_id_);
  }
}

cpu::a64::ActiveGuestThreadState* XThread::SwapActiveGuestState(
    cpu::a64::ActiveGuestThreadState* state) {
  std::scoped_lock lock(active_guest_state_mutex_);
  cpu::a64::ActiveGuestThreadState* prev = std::exchange(active_guest_state_, state);
  if (state != nullptr &&
      (termination_requested_.load(std::memory_order_acquire) ||
       (kernel_state_ != nullptr &&
        (kernel_state_->IsTitleTerminationRequested() || kernel_state_->IsShuttingDown())))) {
    state->termination_requested.store(true, std::memory_order_release);
  }
  return prev;
}

void XThread::BindActiveGuestState(cpu::a64::ActiveGuestThreadState* state) {
  (void)SwapActiveGuestState(state);
}

void XThread::NotifyCooperativeTermination() {
  std::scoped_lock lock(active_guest_state_mutex_);
  if (active_guest_state_ != nullptr) {
    active_guest_state_->termination_requested.store(true, std::memory_order_release);
  }
}

std::uint32_t XThread::Execute() {
  // Enforce host FPCR state before entering JIT guest code.
  cpu::ppc::PPCFPSCR::InitHost(context_->fpscr);

  if (params_.start_address == 0U || kernel_state_ == nullptr ||
      kernel_state_->a64_backend() == nullptr || !kernel_state_->a64_backend()->IsInitialized()) {
    return 0U;
  }

  // Warm up POSIX TSD slot on this host thread and publish it so concurrent `Terminate()` can
  // signal `ActiveGuestThreadState::termination_requested` cooperatively (`[KRN-NEW-02]`).
  {
    cpu::a64::ScopedActiveGuestContext warmup_slot(nullptr, nullptr, nullptr);
  }
  ScopedBoundGuestState bound_guard(this, cpu::a64::A64ExceptionHandler::CurrentThreadState());

  if (termination_requested_.load(std::memory_order_acquire) ||
      kernel_state_->IsTitleTerminationRequested() || kernel_state_->IsShuttingDown()) {
    return exit_code_.load(std::memory_order_acquire);
  }

  cpu::a64::GuestFaultRecord fault{};
  const bool executed =
      kernel_state_->a64_backend()->ExecuteGuarded(context_.get(), params_.start_address, &fault);
  if (!executed) {
    const auto* gs = cpu::a64::A64ExceptionHandler::CurrentThreadState();
    const bool coop_unwound =
        (gs != nullptr && (gs->unwinding_for_termination ||
                           gs->termination_requested.load(std::memory_order_acquire)));
    const bool terminating = termination_requested_.load(std::memory_order_acquire) ||
                             kernel_state_->IsTitleTerminationRequested() ||
                             kernel_state_->IsShuttingDown() || coop_unwound;
    if (fault.kind != cpu::a64::GuestFaultKind::kNone) {
      kernel_state_->RecordGuestFault(thread_id_, fault.signal_number,
                                      static_cast<std::uint8_t>(fault.kind), fault.guest_addr,
                                      fault.host_pc);
      XELLO_LOG_WARN(base::LogCategory::kKernel,
                     "XThread {} guest fault (sig={}, kind={}, guest=0x{:08X}, host_pc=0x{:X}) "
                     "at entry 0x{:08X}",
                     thread_id_, fault.signal_number, static_cast<std::uint32_t>(fault.kind),
                     fault.guest_addr, fault.host_pc, params_.start_address);
      return x_status_unsuccessful;
    }
    if (terminating) {
      return exit_code_.load(std::memory_order_acquire);
    }
    XELLO_LOG_WARN(base::LogCategory::kKernel, "XThread {} failed to execute guest entry 0x{:08X}",
                   thread_id_, params_.start_address);
    return x_status_unsuccessful;
  }

  return static_cast<std::uint32_t>(context_->r[3]);
}

std::uint64_t XThread::ExecuteGuestCallback(std::uint32_t guest_routine, std::uint64_t arg1,
                                            std::uint64_t arg2, std::uint64_t arg3,
                                            std::uint64_t arg4, std::uint64_t arg5) {
  // CRITICAL ReXGlue/Xenia Invariant: Always re-initialize host FPCR on EVERY host->guest re-entry!
  cpu::ppc::PPCFPSCR::InitHost(context_->fpscr);

  if (guest_routine == 0U || kernel_state_ == nullptr || kernel_state_->a64_backend() == nullptr ||
      !kernel_state_->a64_backend()->IsInitialized()) {
    return 0ULL;
  }

  cpu::a64::ActiveGuestThreadState* outer_state =
      cpu::a64::A64ExceptionHandler::CurrentThreadState();
  if (termination_requested_.load(std::memory_order_acquire) ||
      kernel_state_->IsTitleTerminationRequested() || kernel_state_->IsShuttingDown() ||
      (outer_state != nullptr &&
       (outer_state->termination_requested.load(std::memory_order_acquire) ||
        outer_state->unwinding_for_termination))) {
    if (outer_state != nullptr) {
      outer_state->termination_requested.store(true, std::memory_order_release);
      outer_state->unwinding_for_termination = true;
    }
    context_->scratch_u32 = HleThunkDispatcher::hle_terminate_sentinel;
    return 0ULL;
  }

  // Save caller's volatile GPRs, LR, CTR, CR, XER, FPRs, VMX128 vectors, FPSCR, VSCR, and stack
  // pointer so nested guest callbacks (APCs, DPCs, VBlank/Audio callbacks, unwind handlers) never
  // corrupt an interrupted guest frame.
  const std::uint64_t saved_r0 = context_->r[0];
  const std::uint64_t saved_r1 = context_->r[1];
  std::array<std::uint64_t, 10> saved_r3_to_r12{};
  for (std::size_t i = 0U; i < saved_r3_to_r12.size(); ++i) {
    saved_r3_to_r12[i] = context_->r[3U + i];
  }
  const std::uint64_t saved_lr = context_->lr;
  const std::uint64_t saved_ctr = context_->ctr;
  std::array<std::uint32_t, cpu::ppc::num_cr_fields> saved_cr{};
  std::memcpy(saved_cr.data(), context_->cr_fields, sizeof(saved_cr));
  const std::uint32_t saved_xer = context_->GetXer();
  const std::uint32_t saved_fpscr = context_->fpscr;
  const std::uint32_t saved_vscr = context_->vscr;
  std::array<double, cpu::ppc::num_fprs> saved_fprs{};
  std::memcpy(saved_fprs.data(), context_->f, sizeof(saved_fprs));
  std::array<cpu::ppc::Vec128, cpu::ppc::num_vrs> saved_vrs{};
  std::memcpy(saved_vrs.data(), context_->v, sizeof(saved_vrs));

  // Carve a fresh 16-byte aligned 128-byte linkage frame on the guest stack with bounds check.
  std::uint32_t cur_stack_limit = 0U;
  std::uint32_t cur_stack_base = 0U;
  {
    std::scoped_lock res_lock(guest_resources_mutex_);
    cur_stack_limit = stack_limit_;
    cur_stack_base = stack_base_;
  }
  if (cur_stack_limit != 0U && cur_stack_base > cur_stack_limit) {
    if (context_->r[1] < static_cast<std::uint64_t>(cur_stack_limit) + 0x80ULL ||
        context_->r[1] > static_cast<std::uint64_t>(cur_stack_base)) {
      XELLO_LOG_WARN(base::LogCategory::kKernel,
                     "XThread {} callback stack 0x{:X} outside [0x{:08X}, 0x{:08X}] at 0x{:08X}",
                     thread_id_, context_->r[1], cur_stack_limit, cur_stack_base, guest_routine);
      return 0ULL;
    }
    context_->r[1] = (context_->r[1] - 0x80ULL) & ~0xFULL;
  } else if (context_->r[1] > 0x100ULL) {
    context_->r[1] = (context_->r[1] - 0x80ULL) & ~0xFULL;
  }
  context_->r[3] = arg1;
  context_->r[4] = arg2;
  context_->r[5] = arg3;
  context_->r[6] = arg4;
  context_->r[7] = arg5;
  context_->lr = 0ULL;

  {
    cpu::a64::ScopedActiveGuestContext warmup_slot(nullptr, nullptr, nullptr);
  }
  ScopedBoundGuestState callback_bound_guard(this,
                                             cpu::a64::A64ExceptionHandler::CurrentThreadState());

  cpu::a64::GuestFaultRecord fault{};
  const bool executed =
      kernel_state_->a64_backend()->ExecuteGuarded(context_.get(), guest_routine, &fault);
  const std::uint64_t return_value = executed ? context_->r[3] : 0ULL;

  if (!executed && fault.kind != cpu::a64::GuestFaultKind::kNone) {
    kernel_state_->RecordGuestFault(thread_id_, fault.signal_number,
                                    static_cast<std::uint8_t>(fault.kind), fault.guest_addr,
                                    fault.host_pc);
    XELLO_LOG_WARN(base::LogCategory::kKernel,
                   "XThread {} callback fault (sig={}, kind={}, guest=0x{:08X}, host_pc=0x{:X}) "
                   "at routine 0x{:08X}",
                   thread_id_, fault.signal_number, static_cast<std::uint32_t>(fault.kind),
                   fault.guest_addr, fault.host_pc, guest_routine);
  } else if (!executed && !termination_requested_.load(std::memory_order_acquire) &&
             !kernel_state_->IsTitleTerminationRequested() && !kernel_state_->IsShuttingDown()) {
    XELLO_LOG_WARN(base::LogCategory::kKernel,
                   "XThread {} callback 0x{:08X} failed to compile/execute (no fault)", thread_id_,
                   guest_routine);
  }

  // Restore caller registers (including FPRs/VMX128/FPSCR/VSCR) and enforce host FPCR state.
  context_->r[0] = saved_r0;
  context_->r[1] = saved_r1;
  for (std::size_t i = 0U; i < saved_r3_to_r12.size(); ++i) {
    context_->r[3U + i] = saved_r3_to_r12[i];
  }
  context_->lr = saved_lr;
  context_->ctr = saved_ctr;
  std::memcpy(context_->cr_fields, saved_cr.data(), sizeof(saved_cr));
  context_->SetXer(saved_xer);
  std::memcpy(context_->f, saved_fprs.data(), sizeof(saved_fprs));
  std::memcpy(context_->v, saved_vrs.data(), sizeof(saved_vrs));
  context_->fpscr = saved_fpscr;
  context_->vscr = saved_vscr;
  cpu::ppc::PPCFPSCR::InitHost(context_->fpscr);

  // `[KRN-NEW-02]`: Propagate cooperative termination unwind out of nested guest callbacks
  // (APCs/DPCs/VBlank/audio callbacks) so `scratch_u32 = 0` inside inner
  // `XelloCooperativeJitUnwind` never swallows termination before unwinding the outer
  // `XThread::Execute` scope!
  cpu::a64::ActiveGuestThreadState* post_state =
      cpu::a64::A64ExceptionHandler::CurrentThreadState();
  const bool callback_terminating =
      termination_requested_.load(std::memory_order_acquire) ||
      kernel_state_->IsTitleTerminationRequested() || kernel_state_->IsShuttingDown() ||
      (post_state != nullptr &&
       (post_state->termination_requested.load(std::memory_order_acquire) ||
        post_state->unwinding_for_termination));
  if (callback_terminating) {
    if (post_state != nullptr) {
      post_state->termination_requested.store(true, std::memory_order_release);
      post_state->unwinding_for_termination = true;
    }
    context_->scratch_u32 = HleThunkDispatcher::hle_terminate_sentinel;
    return 0ULL;
  }

  return return_value;
}

std::uint32_t XThread::Resume(std::uint32_t* out_prev_suspend_count) {
  std::uint32_t prev = 0U;
  {
    std::scoped_lock lock(lifecycle_mutex_);
    prev = suspend_count_;
    if (suspend_count_ > 0U) {
      --suspend_count_;
    }
    suspend_count_atomic_.store(suspend_count_, std::memory_order_release);
    {
      std::scoped_lock res_lock(guest_resources_mutex_);
      if (guest_resources_allocated_ && kernel_state_ != nullptr &&
          kernel_state_->memory() != nullptr && kernel_state_->memory()->IsInitialized()) {
        auto* kthread = reinterpret_cast<GuestKthread*>(
            kernel_state_->memory()->TranslateVirtual(kthread_guest_addr_));
        kthread->suspend_count = suspend_count_;
      }
    }
  }
  if (out_prev_suspend_count != nullptr) {
    *out_prev_suspend_count = prev;
  }
  if (prev <= 1U) {
    suspend_cv_.notify_all();
  }
  return x_status_success;
}

std::uint32_t XThread::Suspend(std::uint32_t* out_prev_suspend_count) {
  std::uint32_t prev = 0U;
  {
    std::scoped_lock lock(lifecycle_mutex_);
    prev = suspend_count_;
    ++suspend_count_;
    suspend_count_atomic_.store(suspend_count_, std::memory_order_release);
    {
      std::scoped_lock res_lock(guest_resources_mutex_);
      if (guest_resources_allocated_ && kernel_state_ != nullptr &&
          kernel_state_->memory() != nullptr && kernel_state_->memory()->IsInitialized()) {
        auto* kthread = reinterpret_cast<GuestKthread*>(
            kernel_state_->memory()->TranslateVirtual(kthread_guest_addr_));
        kthread->suspend_count = suspend_count_;
      }
    }
  }
  if (out_prev_suspend_count != nullptr) {
    *out_prev_suspend_count = prev;
  }
  return x_status_success;
}

void XThread::Terminate(std::uint32_t exit_code) {
  exit_code_.store(exit_code, std::memory_order_release);
  termination_requested_.store(true, std::memory_order_release);
  NotifyCooperativeTermination();
  {
    std::scoped_lock lock(lifecycle_mutex_);
    suspend_count_ = 0U;
    suspend_count_atomic_.store(0U, std::memory_order_release);
  }
  suspend_cv_.notify_all();
  {
    // Synchronize with Join()'s exit_cv_.wait predicate to prevent lost wakeups.
    std::scoped_lock exit_lock(exit_mutex_);
  }
  exit_cv_.notify_all();
  {
    WaitCoordinator& coord = wait_coordinator();
    WaitCoordinator::WakeBatch wake_batch;
    {
      std::scoped_lock lock(coord.mutex());
      WakeActiveWaitersLocked(coord, &wake_batch);
    }
  }
}

void XThread::Join() {
  std::thread to_join;
  {
    std::unique_lock lock(lifecycle_mutex_);
    if (host_thread_.joinable() && host_thread_.get_id() == std::this_thread::get_id()) {
      return;
    }
    // Serialize concurrent Join() callers so nobody can proceed to CleanupGuestResources()
    // while another caller is still waiting for host_thread_.join() to complete.
    if (join_in_progress_) {
      join_cv_.wait(lock, [this]() noexcept { return joined_ || !join_in_progress_; });
      return;
    }
    if (joined_ || !host_thread_.joinable()) {
      joined_ = true;
      return;
    }
    join_in_progress_ = true;
    to_join = std::move(host_thread_);
  }

  const auto finish_join = [this]() noexcept {
    {
      std::scoped_lock lock(lifecycle_mutex_);
      join_in_progress_ = false;
      joined_ = true;
    }
    join_cv_.notify_all();
  };

  if (!to_join.joinable()) {
    finish_join();
    return;
  }

  const auto should_nudge = [this]() noexcept {
    return termination_requested_.load(std::memory_order_acquire) ||
           (kernel_state_ != nullptr &&
            (kernel_state_->IsTitleTerminationRequested() || kernel_state_->IsShuttingDown()));
  };

  {
    std::unique_lock exit_lock(exit_mutex_);
    if (!host_thread_exited_) {
      if (!should_nudge()) {
        exit_cv_.wait(exit_lock, [this, &should_nudge]() noexcept {
          return host_thread_exited_ || should_nudge();
        });
      }

      if (!host_thread_exited_ && should_nudge()) {
        NotifyCooperativeTermination();
        // Give cooperative HLE/extern unwind a brief head start before SIGUSR1 pure-spin nudge.
        (void)exit_cv_.wait_for(exit_lock, std::chrono::milliseconds(2),
                                [this]() noexcept { return host_thread_exited_; });
        if (!host_thread_exited_) {
          exit_lock.unlock();
          // Install SIGUSR1 handler once for process lifetime (never restore SIG_DFL).
          EnsureCancelSignalHandlerInstalled();
          exit_lock.lock();
          while (!host_thread_exited_) {
            NotifyCooperativeTermination();
            (void)::pthread_kill(to_join.native_handle(), SIGUSR1);
            (void)exit_cv_.wait_for(exit_lock, std::chrono::milliseconds(10),
                                    [this]() noexcept { return host_thread_exited_; });
          }
        }
      }
    }
  }

  to_join.join();
  finish_join();
}

void XThread::SetStackPointers(std::uint32_t stack_base, std::uint32_t stack_limit) noexcept {
  {
    std::scoped_lock res_lock(guest_resources_mutex_);
    stack_base_ = stack_base;
    stack_limit_ = stack_limit;
  }
  SyncGuestControlBlocks();
}

std::uint32_t XThread::SetAffinity(std::uint32_t affinity_mask) {
  const std::uint32_t sanitized = ((affinity_mask & all_hardware_threads_mask) != 0U)
                                      ? (affinity_mask & all_hardware_threads_mask)
                                      : all_hardware_threads_mask;
  const std::uint32_t prev = affinity_mask_.exchange(sanitized, std::memory_order_acq_rel);
  const std::uint32_t new_cpu = LowestCpuFromAffinity(sanitized);
  processor_number_.store(new_cpu, std::memory_order_release);
  if (context_ != nullptr) {
    context_->thread_id = new_cpu;
  }
  SyncGuestControlBlocks();
  return prev;
}

std::int32_t XThread::SetPriority(std::int32_t new_priority) {
  const std::int32_t prev = priority_.exchange(new_priority, std::memory_order_acq_rel);
  SyncGuestControlBlocks();
  return prev;
}

void XThread::set_last_error(std::uint32_t error) noexcept {
  last_error_.store(error, std::memory_order_release);
  SyncGuestControlBlocks();
}

void XThread::YieldExecution() noexcept {
  // Adaptive spin-yield backoff tuned to the host Apple Silicon core topology (e.g., 4P M3/M4
  // Apple9 vs 2S+4P+6E M6 vs >=10P Pro/Max/Ultra): keep short cooperative yields zero-latency,
  // and back off smoothly during sustained Sleep(0) / NtYieldExecution spin streaks so spinning
  // guest threads never starve peer guest, Metal 4 rendering, VBlank, or real-time audio threads.
  static const base::GuestSpinBackoffPolicy policy =
      base::QueryCoreTopology().RecommendedGuestSpinBackoff();
  const std::uint64_t now_ns = base::QueryHostUptimeNs();
  if (last_zero_yield_ns_ != 0ULL && now_ns >= last_zero_yield_ns_ &&
      (now_ns - last_zero_yield_ns_) <= policy.streak_window_ns) {
    if (zero_yield_streak_ < 1024U) {
      ++zero_yield_streak_;
    }
  } else {
    zero_yield_streak_ = 0U;
  }
  last_zero_yield_ns_ = now_ns;

  if (zero_yield_streak_ < policy.fast_yield_quanta) {
    std::this_thread::yield();
    return;
  }
  const std::uint32_t backoff_us =
      (zero_yield_streak_ < policy.tier2_streak)
          ? policy.tier1_sleep_us
          : ((zero_yield_streak_ < policy.tier3_streak) ? policy.tier2_sleep_us
                                                        : policy.tier3_sleep_us);
  std::this_thread::sleep_for(std::chrono::microseconds(backoff_us));
  last_zero_yield_ns_ = base::QueryHostUptimeNs();
}

std::uint32_t XThread::DelayExecution(bool alertable, std::int64_t interval_100ns,
                                      std::uint8_t wait_mode) {
  if (IsSuspendedFast() && GetCurrentThread() == this && !AreSpecialKernelApcsDisabled())
      [[unlikely]] {
    WaitIfSuspended();
  }
  const bool deliver_user_apcs = alertable && (wait_mode != 0U);

  const auto is_stopping = [this]() noexcept {
    return termination_requested_.load(std::memory_order_acquire) ||
           (kernel_state_ != nullptr &&
            (kernel_state_->IsTitleTerminationRequested() || kernel_state_->IsShuttingDown()));
  };
  if (is_stopping()) {
    return x_status_cancelled;
  }

  if (interval_100ns == 0) {
    const bool maybe_apc_or_alert = (pending_apc_count_.load(std::memory_order_acquire) != 0U) ||
                                    (alertable && alerted_atomic_.load(std::memory_order_acquire));
    if (maybe_apc_or_alert) [[unlikely]] {
      WaitCoordinator& coord = wait_coordinator();
      std::unique_lock lock(coord.mutex());
      if (HasDeliverableKernelApcsLocked()) {
        lock.unlock();
        (void)DeliverPendingApcs(/*include_user_apcs=*/false);
        lock.lock();
      }
      if (deliver_user_apcs && HasDeliverableUserApcsLocked()) {
        lock.unlock();
        (void)DeliverPendingApcs(/*include_user_apcs=*/true);
        zero_yield_streak_ = 0U;
        return x_status_user_apc;
      }
      if (alertable && ConsumeAlertedLocked()) {
        zero_yield_streak_ = 0U;
        return x_status_alerted;
      }
    }
    if (is_stopping()) {
      return x_status_cancelled;
    }
    YieldExecution();
    return x_status_success;
  }

  zero_yield_streak_ = 0U;

  // Compute target deadline from NT interval (<0 relative, >0 absolute FILETIME).
  // Use unsigned magnitude arithmetic and clamp to 1 year to avoid INT64_MIN negation UB and
  // std::chrono::steady_clock::time_point overflow.
  constexpr std::uint64_t max_delay_100ns = 315'360'000'000'000ULL;  // 1 year in 100ns ticks
  std::chrono::nanoseconds delay_ns{0};
  if (interval_100ns < 0) {
    const std::uint64_t mag_100ns = 0ULL - static_cast<std::uint64_t>(interval_100ns);
    const std::uint64_t clamped_100ns = std::min(mag_100ns, max_delay_100ns);
    delay_ns = std::chrono::nanoseconds(static_cast<std::int64_t>(clamped_100ns * 100ULL));
  } else if (interval_100ns > 0) {
    const std::uint64_t now_ft = base::QueryGuestSystemTime();
    const auto target_ft = static_cast<std::uint64_t>(interval_100ns);
    if (target_ft > now_ft) {
      const std::uint64_t clamped_100ns = std::min(target_ft - now_ft, max_delay_100ns);
      delay_ns = std::chrono::nanoseconds(static_cast<std::int64_t>(clamped_100ns * 100ULL));
    }
  }

  WaitCoordinator& coord = wait_coordinator();
  const auto deadline = std::chrono::steady_clock::now() + delay_ns;

  std::unique_lock lock(coord.mutex());
  WaiterNode wait_node{};
  bool registered = false;
  const auto cleanup_wait_node_locked = [&]() noexcept {
    if (!registered) {
      return;
    }
    DetachActiveWaiterLocked(&wait_node);
    coord.UnregisterWaiterLocked(&wait_node);
    coord.ReleaseParkStateLocked(wait_node.park);
    wait_node.park = nullptr;
    registered = false;
  };

  while (true) {
    if (HasDeliverableKernelApcsLocked()) {
      lock.unlock();
      try {
        (void)DeliverPendingApcs(/*include_user_apcs=*/false);
        lock.lock();
      } catch (...) {
        lock.lock();
        cleanup_wait_node_locked();
        throw;
      }
      continue;
    }
    if (deliver_user_apcs && HasDeliverableUserApcsLocked()) {
      cleanup_wait_node_locked();
      lock.unlock();
      (void)DeliverPendingApcs(/*include_user_apcs=*/true);
      return x_status_user_apc;
    }
    if (alertable && ConsumeAlertedLocked()) {
      cleanup_wait_node_locked();
      return x_status_alerted;
    }
    if (is_stopping()) {
      cleanup_wait_node_locked();
      return x_status_cancelled;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      cleanup_wait_node_locked();
      return x_status_success;
    }

    if (!registered) {
      wait_node.park = coord.AcquireParkStateLocked();
      if (!registered_in_kernel_) {
        coord.RegisterWaiterLocked(&wait_node);
      }
      AttachActiveWaiterLocked(&wait_node);
      registered = true;
    }
    coord.ParkLocked(lock, &wait_node, /*has_timeout=*/true, deadline);
  }
}

std::uint32_t XThread::GetTlsValue(std::uint32_t slot) const {
  if (slot == 0U || slot > tls_slot_count_ || kernel_state_ == nullptr ||
      kernel_state_->memory() == nullptr || !kernel_state_->memory()->IsInitialized()) {
    return 0U;
  }
  const std::uint32_t byte_off = slot * static_cast<std::uint32_t>(sizeof(std::uint32_t));
  // Lock-free fast path on the owning thread (eliminates hundreds of thousands of mutex locks/s
  // in titles like Viva Piñata calling `KeTlsGetValue` inside per-allocation paths).
  if (GetCurrentThread() == this) {
    const std::uint32_t tls_base = tls_static_addr_atomic_.load(std::memory_order_acquire);
    if (tls_base < byte_off) {
      return 0U;
    }
    auto* word = reinterpret_cast<std::uint32_t*>(
        kernel_state_->memory()->TranslateVirtual(tls_base - byte_off));
    return base::ByteSwap(std::atomic_ref<std::uint32_t>(*word).load(std::memory_order_relaxed));
  }
  std::scoped_lock res_lock(guest_resources_mutex_);
  const std::uint32_t addr = TlsSlotGuestAddr(slot);
  if (addr == 0U || !guest_resources_allocated_) {
    return 0U;
  }
  auto* word = reinterpret_cast<std::uint32_t*>(kernel_state_->memory()->TranslateVirtual(addr));
  return base::ByteSwap(std::atomic_ref<std::uint32_t>(*word).load(std::memory_order_relaxed));
}

bool XThread::SetTlsValue(std::uint32_t slot, std::uint32_t value) {
  if (slot == 0U || slot > tls_slot_count_ || kernel_state_ == nullptr ||
      kernel_state_->memory() == nullptr || !kernel_state_->memory()->IsInitialized()) {
    return false;
  }
  const std::uint32_t byte_off = slot * static_cast<std::uint32_t>(sizeof(std::uint32_t));
  if (GetCurrentThread() == this) {
    const std::uint32_t tls_base = tls_static_addr_atomic_.load(std::memory_order_acquire);
    if (tls_base < byte_off) {
      return false;
    }
    auto* word = reinterpret_cast<std::uint32_t*>(
        kernel_state_->memory()->TranslateVirtual(tls_base - byte_off));
    std::atomic_ref<std::uint32_t>(*word).store(base::ByteSwap(value), std::memory_order_relaxed);
    return true;
  }
  std::scoped_lock res_lock(guest_resources_mutex_);
  const std::uint32_t addr = TlsSlotGuestAddr(slot);
  if (addr == 0U || !guest_resources_allocated_) {
    return false;
  }
  auto* word = reinterpret_cast<std::uint32_t*>(kernel_state_->memory()->TranslateVirtual(addr));
  std::atomic_ref<std::uint32_t>(*word).store(base::ByteSwap(value), std::memory_order_relaxed);
  return true;
}

std::uint32_t XThread::GetOrAllocateUserModeTrapFrame() {
  std::scoped_lock res_lock(guest_resources_mutex_);
  if (!guest_resources_allocated_ || kernel_state_ == nullptr || !kernel_state_->IsInitialized()) {
    return 0U;
  }
  if (user_mode_trap_frame_va_ == 0U) {
    user_mode_trap_frame_va_ = kernel_state_->AllocateKernelMemory(0x1C0U, 16U);
  }
  return user_mode_trap_frame_va_;
}

void XThread::EnsureModuleTlsSlot(std::uint16_t module_tls_index, const XexModule& module) {
  std::scoped_lock res_lock(guest_resources_mutex_);
  if (!guest_resources_allocated_ || tls_static_addr_ == 0U || module_tls_index > tls_slot_count_ ||
      kernel_state_ == nullptr || kernel_state_->memory() == nullptr ||
      !kernel_state_->memory()->IsInitialized()) {
    return;
  }

  memory::Memory& mem = *kernel_state_->memory();

  std::uint32_t req_size = 16U;
  std::uint32_t raw_addr = 0U;
  std::uint32_t raw_size = 0U;
  if (module.headers().tls_info.has_value()) {
    const Xex2TlsInfo& tls_info = *module.headers().tls_info;
    const std::uint32_t logical_size = std::max(tls_info.data_size, tls_info.raw_data_size);
    req_size = std::max<std::uint32_t>(16U, base::AlignUp<std::uint32_t>(logical_size, 16U));
    raw_addr = tls_info.raw_data_address;
    raw_size = std::min(tls_info.raw_data_size, req_size);
  }

  // Never clobber an already-initialized slot-0 static `.tls` block on live threads (e.g. when a
  // title calls `XexGetModuleHandle(NULL)` or `XexLoadImage` on the main executable).
  if (module_tls_index == 0U && tls_static_initialized_module_ == &module &&
      tls_static_addr_ != 0U) {
    return;
  }

  if (module_tls_index == 0U && req_size <= tls_static_size_) {
    mem.ZeroGuest(tls_static_addr_, tls_static_size_);
    if (raw_addr != 0U && raw_size > 0U && IsGuestRangeReadable(mem, raw_addr, raw_size)) {
      std::memcpy(mem.TranslateVirtual(tls_static_addr_), mem.TranslateVirtual(raw_addr), raw_size);
    }
    tls_static_initialized_module_ = &module;
    if (kpcr_guest_addr_ != 0U) {
      auto* kpcr = reinterpret_cast<GuestKpcr*>(mem.TranslateVirtual(kpcr_guest_addr_));
      kpcr->tls_ptr = tls_static_addr_;
    }
    if (kthread_guest_addr_ != 0U) {
      auto* kthread = reinterpret_cast<GuestKthread*>(mem.TranslateVirtual(kthread_guest_addr_));
      kthread->tls_address = tls_static_addr_;
    }
    return;
  }

  if (module_tls_index == 0U) {
    // Growing main XEX `.tls` after thread creation: allocate a unified negative-slot + static
    // `.tls` arena and migrate all existing negative TLS slots verbatim so `tls_static_addr_ - 4 *
    // slot` remains valid and contiguous.
    const auto negative_slot_bytes = base::AlignUp<std::uint32_t>(
        tls_slot_count_ * static_cast<std::uint32_t>(sizeof(std::uint32_t)), 16U);
    const auto alloc_bytes =
        base::AlignUp<std::uint32_t>(negative_slot_bytes + req_size, memory::host_page_size_16k);
    const std::uint32_t block_va = mem.AllocateVirtual(alloc_bytes, memory::host_page_size_16k,
                                                       memory::PageAccess::kReadWrite);
    if (block_va == 0U) {
      return;
    }
    mem.ZeroGuest(block_va, alloc_bytes);
    const std::uint32_t new_static_va = block_va + negative_slot_bytes;
    if (tls_static_addr_ >= negative_slot_bytes) {
      std::memcpy(mem.TranslateVirtual(block_va),
                  mem.TranslateVirtual(tls_static_addr_ - negative_slot_bytes),
                  negative_slot_bytes);
    }
    if (raw_addr != 0U && raw_size > 0U && IsGuestRangeReadable(mem, raw_addr, raw_size)) {
      std::memcpy(mem.TranslateVirtual(new_static_va), mem.TranslateVirtual(raw_addr), raw_size);
    }
    extra_tls_allocs_.push_back(block_va);
    tls_static_addr_ = new_static_va;
    tls_static_addr_atomic_.store(new_static_va, std::memory_order_release);
    tls_directory_addr_ = new_static_va;
    tls_guest_addr_ = new_static_va;
    tls_static_size_ = req_size;
    tls_static_initialized_module_ = &module;
    if (kpcr_guest_addr_ != 0U) {
      auto* kpcr = reinterpret_cast<GuestKpcr*>(mem.TranslateVirtual(kpcr_guest_addr_));
      kpcr->tls_ptr = tls_static_addr_;
    }
    if (kthread_guest_addr_ != 0U) {
      auto* kthread = reinterpret_cast<GuestKthread*>(mem.TranslateVirtual(kthread_guest_addr_));
      kthread->tls_address = tls_static_addr_;
    }
    return;
  }

  PatchModuleTlsIndexInGuestRam(mem, module.tls_index_guest_addr(), module_tls_index);

  const std::uint32_t slot_addr = TlsSlotGuestAddr(module_tls_index);
  if (slot_addr == 0U) {
    return;
  }
  auto* slot_word = reinterpret_cast<std::uint32_t*>(mem.TranslateVirtual(slot_addr));
  if (base::ByteSwap(std::atomic_ref<std::uint32_t>(*slot_word).load(std::memory_order_acquire)) !=
      0U) {
    return;
  }

  const auto alloc_bytes = base::AlignUp<std::uint32_t>(req_size, memory::host_page_size_16k);
  const std::uint32_t block_va =
      mem.AllocateVirtual(alloc_bytes, memory::host_page_size_16k, memory::PageAccess::kReadWrite);
  if (block_va == 0U) {
    return;
  }
  mem.ZeroGuest(block_va, alloc_bytes);
  if (raw_addr != 0U && raw_size > 0U && IsGuestRangeReadable(mem, raw_addr, raw_size)) {
    mem.CopyFromGuest(mem.TranslateVirtual(block_va), raw_addr, raw_size);
  }
  extra_tls_allocs_.push_back(block_va);
  std::atomic_ref<std::uint32_t>(*slot_word)
      .store(base::ByteSwap(block_va), std::memory_order_release);
}

void XThread::ConvertToFiber(std::uint32_t fiber_data_guest_ptr) {
  fiber_data_ptr_ = fiber_data_guest_ptr;
  SyncGuestControlBlocks();
}

void XThread::SaveFiberState(FiberState* out_state) const noexcept {
  if (out_state == nullptr || context_ == nullptr) {
    return;
  }
  out_state->fiber_data_guest_ptr = fiber_data_ptr_;
  out_state->stack_base = stack_base_;
  out_state->stack_limit = stack_limit_;
  std::memcpy(out_state->r, context_->r, sizeof(out_state->r));
  out_state->lr = context_->lr;
  out_state->ctr = context_->ctr;
  std::memcpy(out_state->cr_fields, context_->cr_fields, sizeof(out_state->cr_fields));
  out_state->fpscr = context_->fpscr;
  out_state->vscr = context_->vscr;
  std::memcpy(out_state->f, context_->f, sizeof(out_state->f));
  std::memcpy(out_state->v, context_->v, sizeof(out_state->v));
}

void XThread::RestoreFiberState(const FiberState& state) {
  if (context_ == nullptr) {
    return;
  }
  fiber_data_ptr_ = state.fiber_data_guest_ptr;
  if (state.stack_base != 0U && state.stack_limit != 0U) {
    stack_base_ = state.stack_base;
    stack_limit_ = state.stack_limit;
  }
  std::memcpy(context_->r, state.r, sizeof(context_->r));
  // Preserve r13 pointing to this thread's active KPCR.
  if (kpcr_guest_addr_ != 0U) {
    context_->r[13] = kpcr_guest_addr_;
  }
  context_->lr = state.lr;
  context_->ctr = state.ctr;
  std::memcpy(context_->cr_fields, state.cr_fields, sizeof(context_->cr_fields));
  context_->fpscr = state.fpscr;
  context_->vscr = state.vscr;
  std::memcpy(context_->f, state.f, sizeof(context_->f));
  std::memcpy(context_->v, state.v, sizeof(context_->v));
  SyncGuestControlBlocks();
  cpu::ppc::PPCFPSCR::InitHost(context_->fpscr);
}

void XThread::SwitchToFiber(const FiberState& target, FiberState* out_previous) {
  if (out_previous != nullptr) {
    SaveFiberState(out_previous);
  }
  RestoreFiberState(target);
}

std::uint8_t XThread::CurrentIrql() const noexcept {
  if (kernel_state_ == nullptr || kernel_state_->memory() == nullptr ||
      !kernel_state_->memory()->IsInitialized()) {
    return 0U;
  }
  if (GetCurrentThread() == this) {
    const std::uint32_t kpcr_va = kpcr_guest_addr_atomic_.load(std::memory_order_acquire);
    if (kpcr_va == 0U) {
      return 0U;
    }
    return kernel_state_->memory()->Read<std::uint8_t>(kpcr_va + offsetof(GuestKpcr, current_irql));
  }
  std::scoped_lock res_lock(guest_resources_mutex_);
  if (!guest_resources_allocated_ || kpcr_guest_addr_ == 0U) {
    return 0U;
  }
  return kernel_state_->memory()->Read<std::uint8_t>(kpcr_guest_addr_ +
                                                     offsetof(GuestKpcr, current_irql));
}

void XThread::AttachActiveWaiterLocked(WaiterNode* node) noexcept {
  if (node == nullptr || node->registered_thread) {
    return;
  }
  node->thread_prev = nullptr;
  node->thread_next = active_waiter_head_;
  if (active_waiter_head_ != nullptr) {
    active_waiter_head_->thread_prev = node;
  }
  active_waiter_head_ = node;
  node->registered_thread = true;
}

void XThread::DetachActiveWaiterLocked(WaiterNode* node) noexcept {
  if (node == nullptr || !node->registered_thread) {
    return;
  }
  if (node->thread_prev != nullptr) {
    node->thread_prev->thread_next = node->thread_next;
  } else {
    active_waiter_head_ = node->thread_next;
  }
  if (node->thread_next != nullptr) {
    node->thread_next->thread_prev = node->thread_prev;
  }
  node->thread_prev = nullptr;
  node->thread_next = nullptr;
  node->registered_thread = false;
}

void XThread::WakeActiveWaitersLocked(WaitCoordinator& coord,
                                      WaitCoordinator::WakeBatch* batch) noexcept {
  for (WaiterNode* node = active_waiter_head_; node != nullptr; node = node->thread_next) {
    (void)coord.WakeNodeLocked(node, batch);
  }
}

bool XThread::HasPendingApcsLocked(bool include_user_apcs) const noexcept {
  if (include_user_apcs) {
    return !apc_queue_.empty();
  }
  return std::ranges::any_of(apc_queue_,
                             [](const ApcEntry& apc) noexcept { return apc.apc_mode == 0U; });
}

bool XThread::HasPendingUserApcsLocked() const noexcept {
  return std::ranges::any_of(apc_queue_,
                             [](const ApcEntry& apc) noexcept { return apc.apc_mode != 0U; });
}

bool XThread::HasDeliverableKernelApcsLocked() const noexcept {
  if (AreSpecialKernelApcsDisabled()) {
    return false;
  }
  const bool normal_enabled = !AreNormalKernelApcsDisabled();
  return std::ranges::any_of(apc_queue_, [normal_enabled](const ApcEntry& apc) noexcept {
    if (apc.apc_mode != 0U) {
      return false;
    }
    if (apc.routine == 0U) {
      return true;  // Special Kernel APC (not blocked by KeEnterCriticalRegion)
    }
    return normal_enabled;
  });
}

bool XThread::HasDeliverableUserApcsLocked() const noexcept {
  return !AreNormalKernelApcsDisabled() && HasPendingUserApcsLocked();
}

void XThread::EnqueueApc(std::uint32_t routine, std::uint32_t arg1, std::uint32_t arg2,
                         std::uint32_t arg3, std::uint32_t kernel_routine,
                         std::uint32_t guest_apc_ptr, std::uint8_t apc_mode) {
  WaitCoordinator& coord = wait_coordinator();
  WaitCoordinator::WakeBatch wake_batch;
  {
    std::scoped_lock lock(coord.mutex());
    apc_queue_.push_back(ApcEntry{
        .routine = routine,
        .arg1 = arg1,
        .arg2 = arg2,
        .arg3 = arg3,
        .kernel_routine = kernel_routine,
        .guest_apc_ptr = guest_apc_ptr,
        .apc_mode = apc_mode,
        .host_callback = {},
    });
    pending_apc_count_.store(static_cast<std::uint32_t>(apc_queue_.size()),
                             std::memory_order_release);
    WakeActiveWaitersLocked(coord, &wake_batch);
  }
}

void XThread::EnqueueHostApc(std::function<void()> callback, std::uint8_t apc_mode) {
  if (!callback) {
    return;
  }
  WaitCoordinator& coord = wait_coordinator();
  WaitCoordinator::WakeBatch wake_batch;
  {
    std::scoped_lock lock(coord.mutex());
    apc_queue_.push_back(ApcEntry{
        .routine = 0U,
        .arg1 = 0U,
        .arg2 = 0U,
        .arg3 = 0U,
        .kernel_routine = 0U,
        .guest_apc_ptr = 0U,
        .apc_mode = apc_mode,
        .host_callback = std::move(callback),
    });
    pending_apc_count_.store(static_cast<std::uint32_t>(apc_queue_.size()),
                             std::memory_order_release);
    WakeActiveWaitersLocked(coord, &wake_batch);
  }
}

bool XThread::RemoveQueuedApc(std::uint32_t guest_apc_ptr) {
  if (guest_apc_ptr == 0U) {
    return false;
  }
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  for (auto it = apc_queue_.begin(); it != apc_queue_.end(); ++it) {
    if (it->guest_apc_ptr == guest_apc_ptr) {
      apc_queue_.erase(it);
      pending_apc_count_.store(static_cast<std::uint32_t>(apc_queue_.size()),
                               std::memory_order_release);
      if (kernel_state_ != nullptr && kernel_state_->memory() != nullptr &&
          kernel_state_->memory()->IsInitialized()) {
        memory::Memory& mem = *kernel_state_->memory();
        if (IsGuestRangeReadable(mem, guest_apc_ptr + 1U, 1U)) {
          auto* enqueued_byte = mem.TranslateVirtual(guest_apc_ptr + 1U);
          std::atomic_ref<std::uint8_t>(*enqueued_byte).store(0U, std::memory_order_release);
        }
      }
      return true;
    }
  }
  return false;
}

std::size_t XThread::DeliverPendingApcs(bool include_user_apcs) {
  if (pending_apc_count_.load(std::memory_order_acquire) == 0U) {
    return 0U;
  }
  if (AreSpecialKernelApcsDisabled()) {
    return 0U;
  }

  const auto is_stopping = [this]() noexcept {
    if (IsTerminationRequested()) {
      return true;
    }
    if (kernel_state_ != nullptr &&
        (kernel_state_->IsTitleTerminationRequested() || kernel_state_->IsShuttingDown())) {
      return true;
    }
    const auto* gs = cpu::a64::A64ExceptionHandler::CurrentThreadState();
    return gs != nullptr && (gs->unwinding_for_termination ||
                             gs->termination_requested.load(std::memory_order_acquire));
  };

  WaitCoordinator& coord = wait_coordinator();
  std::size_t delivered = 0U;

  // `[KRN-NEW-04]`: Pop & clear `KAPC.enqueued` ONE entry per iteration under `coord.mutex()` so
  // an earlier APC calling `KeRemoveQueueApc` + freeing a later `KAPC` (or calling
  // `KeEnterCriticalRegion()` / raising IRQL) never triggers UAF or delivers disabled APCs.
  while (!is_stopping()) {
    ApcEntry apc{};
    bool popped = false;
    {
      std::scoped_lock lock(coord.mutex());
      if (AreSpecialKernelApcsDisabled() || apc_queue_.empty()) {
        break;
      }
      const bool normal_enabled = !AreNormalKernelApcsDisabled();

      // Authentic NT priority order: Special Kernel APC -> Normal Kernel APC -> User APC.
      auto chosen = apc_queue_.end();
      for (auto it = apc_queue_.begin(); it != apc_queue_.end(); ++it) {
        if (it->apc_mode == 0U && it->routine == 0U) {
          chosen = it;
          break;
        }
      }
      if (chosen == apc_queue_.end() && normal_enabled) {
        for (auto it = apc_queue_.begin(); it != apc_queue_.end(); ++it) {
          if (it->apc_mode == 0U && it->routine != 0U) {
            chosen = it;
            break;
          }
        }
      }
      if (chosen == apc_queue_.end() && include_user_apcs && normal_enabled) {
        for (auto it = apc_queue_.begin(); it != apc_queue_.end(); ++it) {
          if (it->apc_mode != 0U) {
            chosen = it;
            break;
          }
        }
      }
      if (chosen == apc_queue_.end()) {
        break;
      }

      apc = std::move(*chosen);
      apc_queue_.erase(chosen);
      pending_apc_count_.store(static_cast<std::uint32_t>(apc_queue_.size()),
                               std::memory_order_release);
      popped = true;

      if (apc.guest_apc_ptr != 0U && kernel_state_ != nullptr &&
          kernel_state_->memory() != nullptr && kernel_state_->memory()->IsInitialized()) {
        memory::Memory& mem = *kernel_state_->memory();
        if (IsGuestRangeReadable(mem, apc.guest_apc_ptr + 1U, 1U)) {
          auto* enqueued_byte = mem.TranslateVirtual(apc.guest_apc_ptr + 1U);
          std::atomic_ref<std::uint8_t>(*enqueued_byte).store(0U, std::memory_order_release);
        }
      }
    }
    if (!popped) {
      break;
    }

    if (apc.host_callback) {
      cpu::ppc::PPCFPSCR::InitHost(context_->fpscr);
      apc.host_callback();
      ++delivered;
      continue;
    }

    std::uint32_t normal_routine = apc.routine;
    std::uint32_t normal_context = apc.arg1;
    std::uint32_t sys_arg1 = apc.arg2;
    std::uint32_t sys_arg2 = apc.arg3;
    bool invoked_any = false;

    if (apc.kernel_routine != 0U && kernel_state_ != nullptr &&
        kernel_state_->memory() != nullptr && kernel_state_->memory()->IsInitialized()) {
      memory::Memory& mem = *kernel_state_->memory();
      const std::uint32_t cell_va = kernel_state_->AllocateKernelMemory(16U, 4U);
      if (cell_va != 0U) {
        mem.Write<std::uint32_t>(cell_va + 0U, normal_routine);
        mem.Write<std::uint32_t>(cell_va + 4U, normal_context);
        mem.Write<std::uint32_t>(cell_va + 8U, sys_arg1);
        mem.Write<std::uint32_t>(cell_va + 12U, sys_arg2);

        // Authentic NT PKKERNEL_ROUTINE executes at APC_LEVEL (IRQL = 1) and may mutate or clear
        // *NormalRoutine / *NormalContext / *SystemArgument1 / *SystemArgument2, or free *Apc.
        std::uint32_t kpcr_va = 0U;
        {
          std::scoped_lock res_lock(guest_resources_mutex_);
          if (guest_resources_allocated_) {
            kpcr_va = kpcr_guest_addr_;
          }
        }
        if (kpcr_va != 0U) {
          mem.Write<std::uint8_t>(kpcr_va + offsetof(GuestKpcr, current_irql), 1U);
        }
        (void)ExecuteGuestCallback(apc.kernel_routine, apc.guest_apc_ptr, cell_va + 0U,
                                   cell_va + 4U, cell_va + 8U, cell_va + 12U);
        if (kpcr_va != 0U) {
          mem.Write<std::uint8_t>(kpcr_va + offsetof(GuestKpcr, current_irql), 0U);
        }

        normal_routine = mem.Read<std::uint32_t>(cell_va + 0U);
        normal_context = mem.Read<std::uint32_t>(cell_va + 4U);
        sys_arg1 = mem.Read<std::uint32_t>(cell_va + 8U);
        sys_arg2 = mem.Read<std::uint32_t>(cell_va + 12U);
        kernel_state_->FreeKernelMemory(cell_va);
        invoked_any = true;
      }
    }

    if (normal_routine != 0U && !is_stopping() && !AreNormalKernelApcsDisabled()) {
      (void)ExecuteGuestCallback(normal_routine, normal_context, sys_arg1, sys_arg2);
      invoked_any = true;
    }

    if (invoked_any) {
      ++delivered;
    }
  }
  return delivered;
}

void XThread::Alert() {
  WaitCoordinator& coord = wait_coordinator();
  WaitCoordinator::WakeBatch wake_batch;
  {
    std::scoped_lock lock(coord.mutex());
    alerted_ = true;
    alerted_atomic_.store(true, std::memory_order_release);
    WakeActiveWaitersLocked(coord, &wake_batch);
  }
}

bool XThread::TestAlert() {
  bool was_alerted = false;
  bool had_apcs = false;
  {
    WaitCoordinator& coord = wait_coordinator();
    std::scoped_lock lock(coord.mutex());
    was_alerted = ConsumeAlertedLocked();
    had_apcs = HasDeliverableKernelApcsLocked() || HasDeliverableUserApcsLocked();
  }
  if (had_apcs) {
    (void)DeliverPendingApcs();
    return true;
  }
  return was_alerted;
}

bool XThread::IsSignaledLocked(std::uint32_t /*waiter_thread_id*/, bool /*entered_wait*/,
                               std::uint64_t /*wait_start_pulse_epoch*/) const noexcept {
  return terminated_.load(std::memory_order_acquire);
}

WaitAcquireResult XThread::TryAcquireLocked(std::uint32_t /*waiter_thread_id*/,
                                            bool /*entered_wait*/,
                                            std::uint64_t /*wait_start_pulse_epoch*/) noexcept {
  return terminated_.load(std::memory_order_acquire) ? WaitAcquireResult::kAcquired
                                                     : WaitAcquireResult::kNotSignaled;
}

// ============================================================================
// XHostThread
// ============================================================================

XHostThread::XHostThread(KernelState* kernel_state, std::string name, HostEntryFn host_fn,
                         std::uint32_t stack_size, std::uint32_t creation_flags)
    : XThread(kernel_state,
              XThreadCreateParams{
                  .stack_size = stack_size,
                  .creation_flags = creation_flags | x_thread_flag_system,
                  .start_address = 0U,
                  .start_param = 0U,
                  .hardware_thread = 0xFFFFFFFFU,
                  .name = std::move(name),
              }),
      host_fn_(std::move(host_fn)) {}

std::uint32_t XHostThread::Execute() {
  // CRITICAL ReXGlue/Xenia Invariant: Always initialize ARM64 host FPCR in XHostThread::Execute()!
  cpu::ppc::PPCFPSCR::InitHost(context_->fpscr);
  if (!host_fn_) {
    return 0U;
  }
  const std::uint32_t result = host_fn_(*this);
  cpu::ppc::PPCFPSCR::InitHost(context_->fpscr);
  return result;
}

// ============================================================================
// DpcDispatcher
// ============================================================================

DpcDispatcher::~DpcDispatcher() {
  Shutdown();
}

bool DpcDispatcher::Start(KernelState* kernel_state) {
  std::scoped_lock lock(mutex_);
  if (running_) {
    return true;
  }
  kernel_state_ = kernel_state;
  stop_requested_ = false;
  running_ = true;

  worker_thread_ = MakeObject<XHostThread>(
      kernel_state_, "xello-dpc-worker",
      [this](XHostThread& self) -> std::uint32_t {
        WorkerLoop(self);
        return 0U;
      },
      256U * 1024U, 0U);

  if (!worker_thread_->Create(/*register_in_kernel=*/false)) {
    worker_thread_.Reset();
    running_ = false;
    return false;
  }
  return true;
}

void DpcDispatcher::Shutdown() {
  ObjectRef<XHostThread> to_join;
  std::deque<DpcEntry> dropped;
  KernelState* ks = nullptr;
  {
    std::scoped_lock lock(mutex_);
    stop_requested_ = true;
    running_ = false;
    dropped.swap(queue_);
    ks = kernel_state_;
    to_join = std::move(worker_thread_);
  }
  if (!dropped.empty() && ks != nullptr && ks->memory() != nullptr &&
      ks->memory()->IsInitialized()) {
    memory::Memory& mem = *ks->memory();
    for (const DpcEntry& entry : dropped) {
      // Clear GuestKeDpc::inserted_number (+2) on any queued KDPC dropped during shutdown.
      if (entry.guest_dpc_ptr != 0U && IsGuestRangeReadable(mem, entry.guest_dpc_ptr + 2U, 1U)) {
        auto* byte = mem.TranslateVirtual(entry.guest_dpc_ptr + 2U);
        std::atomic_ref<std::uint8_t>(*byte).store(0U, std::memory_order_release);
      }
    }
  }
  dropped.clear();
  cv_.notify_all();
  if (to_join) {
    to_join->Terminate(0U);
    to_join->Join();
    to_join->CleanupGuestResources();
  }
}

bool DpcDispatcher::IsRunning() const noexcept {
  std::scoped_lock lock(mutex_);
  return running_;
}

void DpcDispatcher::QueueDpc(std::uint32_t routine, std::uint32_t context, std::uint32_t arg1,
                             std::uint32_t arg2, std::uint32_t arg3) {
  QueueDpcOnCpu(0xFFFFFFFFU, routine, context, arg1, arg2, arg3);
}

void DpcDispatcher::QueueDpcOnCpu(std::uint32_t target_cpu, std::uint32_t routine,
                                  std::uint32_t context, std::uint32_t arg1, std::uint32_t arg2,
                                  std::uint32_t arg3) {
  if (routine == 0U) {
    return;
  }
  {
    std::scoped_lock lock(mutex_);
    if (!running_ || stop_requested_) {
      return;
    }
    queue_.push_back(DpcEntry{
        .routine = routine,
        .context = context,
        .arg1 = arg1,
        .arg2 = arg2,
        .arg3 = arg3,
        .target_cpu = target_cpu,
        .host_callback = {},
    });
  }
  cv_.notify_one();
}

void DpcDispatcher::QueueHostDpc(std::function<void()> callback, std::uint32_t guest_dpc_ptr) {
  if (!callback) {
    return;
  }
  {
    std::scoped_lock lock(mutex_);
    if (!running_ || stop_requested_) {
      return;
    }
    queue_.push_back(DpcEntry{
        .routine = 0U,
        .context = 0U,
        .arg1 = 0U,
        .arg2 = 0U,
        .guest_dpc_ptr = guest_dpc_ptr,
        .host_callback = std::move(callback),
    });
  }
  cv_.notify_one();
}

std::size_t DpcDispatcher::PendingCount() const noexcept {
  std::scoped_lock lock(mutex_);
  return queue_.size();
}

void DpcDispatcher::WorkerLoop(XHostThread& host_thread) {
  while (true) {
    DpcEntry entry{};
    {
      std::unique_lock lock(mutex_);
      cv_.wait(lock, [this]() { return stop_requested_ || !queue_.empty(); });
      if (stop_requested_) {
        return;
      }
      entry = std::move(queue_.front());
      queue_.pop_front();
    }

    // Mark guest KPCR dpc_active / DISPATCH_LEVEL (IRQL = 2) and optional target hardware thread
    // (0..5) during DPC execution so graphics/CP interrupt callbacks see authentic
    // KPCR->current_cpu.
    GuestKpcr* kpcr = nullptr;
    GuestKthread* kthread = nullptr;
    std::uint8_t saved_kpcr_cpu = 0U;
    std::uint8_t saved_kthread_cpu = 0U;
    std::uint32_t saved_ctx_tid = 0U;
    bool swapped_cpu = false;
    if (host_thread.kpcr_guest_addr() != 0U && kernel_state_ != nullptr &&
        kernel_state_->memory() != nullptr && kernel_state_->memory()->IsInitialized()) {
      kpcr = reinterpret_cast<GuestKpcr*>(
          kernel_state_->memory()->TranslateVirtual(host_thread.kpcr_guest_addr()));
      kpcr->dpc_active = 1U;
      kpcr->current_irql = 2U;
      if (host_thread.kthread_guest_addr() != 0U) {
        kthread = reinterpret_cast<GuestKthread*>(
            kernel_state_->memory()->TranslateVirtual(host_thread.kthread_guest_addr()));
      }
      if (entry.target_cpu < max_hardware_threads) {
        saved_kpcr_cpu = kpcr->current_cpu;
        kpcr->current_cpu = static_cast<std::uint8_t>(entry.target_cpu);
        if (kthread != nullptr) {
          saved_kthread_cpu = kthread->current_cpu;
          kthread->current_cpu = static_cast<std::uint8_t>(entry.target_cpu);
        }
        if (host_thread.context() != nullptr) {
          saved_ctx_tid = host_thread.context()->thread_id;
          host_thread.context()->thread_id = entry.target_cpu;
        }
        swapped_cpu = true;
      }
    }

    if (entry.host_callback) {
      cpu::ppc::PPCFPSCR::InitHost(host_thread.context()->fpscr);
      entry.host_callback();
    } else if (entry.routine != 0U) {
      (void)host_thread.ExecuteGuestCallback(entry.routine, entry.context, entry.arg1, entry.arg2,
                                             entry.arg3);
    }

    if (kpcr != nullptr) {
      if (swapped_cpu) {
        kpcr->current_cpu = saved_kpcr_cpu;
        if (kthread != nullptr) {
          kthread->current_cpu = saved_kthread_cpu;
        }
        if (host_thread.context() != nullptr) {
          host_thread.context()->thread_id = saved_ctx_tid;
        }
      }
      kpcr->dpc_active = 0U;
      kpcr->current_irql = 0U;
    }

    dispatched_count_.fetch_add(1U, std::memory_order_release);
  }
}

}  // namespace xello::kernel
