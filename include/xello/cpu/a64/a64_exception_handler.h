// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/jit_symbol_table.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/memory/memory.h"

#include <atomic>
#include <csetjmp>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace xello::cpu::a64 {

inline constexpr std::size_t max_guest_unwind_frames = 64U;

enum class GuestFaultKind : std::uint8_t {
  kNone = 0,
  kGuestMemoryFault = 1,
  kGuestSmcWrite = 2,
  kGuestTrap = 3,
  kUnknownHostFault = 4,
};

// Signal-safe fault record captured when SIGSEGV/SIGBUS/SIGTRAP fires inside guest execution.
struct GuestFaultRecord {
  int signal_number = 0;
  GuestFaultKind kind = GuestFaultKind::kNone;
  std::uintptr_t host_pc = 0U;
  std::uintptr_t fault_addr = 0U;
  std::uint32_t guest_addr = 0U;
  bool reservation_released = false;
  bool handled = false;
  std::uintptr_t host_fp = 0U;
};

// Lightweight Xbox 360 PE/COFF .pdata RUNTIME_FUNCTION descriptor passed by callers (such as
// xello-kernel RtlUnwind) without introducing a cpu->kernel dependency edge.
struct GuestPdataEntry {
  std::uint32_t begin_address = 0U;
  std::uint32_t end_address = 0U;
  std::uint32_t unwind_data = 0U;
  std::uint32_t handler_address = 0U;
};

// Single frame resolved while unwinding Darwin arm64 x29/x30 chains and/or guest PPC r1 backchains.
struct A64GuestUnwindFrame {
  std::uintptr_t host_pc = 0U;
  std::uintptr_t host_fp = 0U;
  std::uint32_t guest_pc = 0U;
  std::uint32_t guest_func_start = 0U;
  std::uint32_t guest_func_end = 0U;
  std::uint32_t guest_sp = 0U;
  bool in_jit_code = false;
};

// Inputs for ComputeGuestUnwindState(); opaque `darwin_ucontext` keeps <sys/ucontext.h> and
// Darwin arm64 thread-state macros strictly encapsulated inside a64_exception_handler.cc.
struct A64GuestUnwindRequest {
  const ppc::PPCContext* ctx = nullptr;
  const memory::Memory* memory = nullptr;
  const A64CodeCache* code_cache = nullptr;
  const JitSymbolTable* symbol_table = nullptr;
  std::span<const GuestPdataEntry> pdata_entries{};
  const void* darwin_ucontext = nullptr;
  std::uintptr_t start_host_pc = 0U;
  std::uintptr_t start_host_fp = 0U;
  std::uint32_t target_guest_sp = 0U;
  std::uint32_t target_guest_ip = 0U;
  std::size_t max_frames = max_guest_unwind_frames;
};

// Darwin-encapsulated unwind snapshot assisting guest .pdata SEH / RtlUnwind delivery.
struct A64GuestFrameUnwindResult {
  bool valid = false;
  bool reached_target_frame = false;
  std::uintptr_t faulting_host_pc = 0U;
  std::uintptr_t faulting_host_fp = 0U;
  std::uint32_t faulting_guest_pc = 0U;
  std::uint32_t target_guest_sp = 0U;
  std::uint32_t target_guest_ip = 0U;
  std::uint32_t unwound_guest_sp = 0U;
  std::uint32_t unwound_guest_lr = 0U;
  std::uint32_t matched_pdata_begin = 0U;
  std::uint32_t matched_pdata_end = 0U;
  std::uint32_t matched_handler_addr = 0U;
  std::vector<A64GuestUnwindFrame> frames;
};

// Walks host Darwin arm64 x29/x30 JIT frames (via A64CodeCache + JitSymbolTable) and/or guest
// PowerPC r1 stack backchains against optional .pdata entries to compute target unwind state
// without exposing Darwin arm64 ucontext internals to callers.
[[nodiscard]] A64GuestFrameUnwindResult ComputeGuestUnwindState(
    const A64GuestUnwindRequest& request);

// Per-thread active guest execution context inspected by the POSIX/Mach signal handler.
struct ActiveGuestThreadState {
  ppc::PPCContext* ctx = nullptr;
  memory::Memory* memory = nullptr;
  A64CodeCache* code_cache = nullptr;
  sigjmp_buf* recovery_jmp = nullptr;
  bool has_recovery_jmp = false;
  GuestFaultRecord last_fault{};
};

// RAII scope registering the active guest thread state for exception recovery and guaranteed
// 128-byte reservation granule release on fault (Xenia Canary 11689d2).
class ScopedActiveGuestContext {
 public:
  ScopedActiveGuestContext(ppc::PPCContext* ctx, memory::Memory* memory, A64CodeCache* code_cache,
                           sigjmp_buf* recovery_jmp = nullptr) noexcept;
  ~ScopedActiveGuestContext() noexcept;

  ScopedActiveGuestContext(const ScopedActiveGuestContext&) = delete;
  ScopedActiveGuestContext& operator=(const ScopedActiveGuestContext&) = delete;
  ScopedActiveGuestContext(ScopedActiveGuestContext&&) = delete;
  ScopedActiveGuestContext& operator=(ScopedActiveGuestContext&&) = delete;

  [[nodiscard]] const GuestFaultRecord& LastFault() const noexcept;

 private:
  ActiveGuestThreadState prev_state_{};
  ActiveGuestThreadState* active_slot_ = nullptr;
};

// RAII scope marking a fault-safe C++ runtime helper (holding no host locks beyond the published
// reservation granule) that touches guest memory on behalf of JIT code. While active, guest
// memory faults raised from host (non-JIT) PCs may siglongjmp to the guarded recovery point.
class ScopedHostFaultGuard {
 public:
  explicit ScopedHostFaultGuard(ppc::PPCContext* ctx) noexcept : ctx_(ctx) {
    if (ctx_ != nullptr) {
      ++ctx_->host_fault_guard;
      std::atomic_signal_fence(std::memory_order_seq_cst);
    }
  }
  ~ScopedHostFaultGuard() noexcept {
    if (ctx_ != nullptr) {
      std::atomic_signal_fence(std::memory_order_seq_cst);
      --ctx_->host_fault_guard;
    }
  }
  ScopedHostFaultGuard(const ScopedHostFaultGuard&) = delete;
  ScopedHostFaultGuard& operator=(const ScopedHostFaultGuard&) = delete;
  ScopedHostFaultGuard(ScopedHostFaultGuard&&) = delete;
  ScopedHostFaultGuard& operator=(ScopedHostFaultGuard&&) = delete;

 private:
  ppc::PPCContext* ctx_ = nullptr;
};

// Optional SMC write notification callback (must be async-signal-safe if invoked directly or
// used to resume after unprotecting).
using SmcFaultHandler = bool (*)(std::uint32_t guest_addr, void* user_data) noexcept;

// Process-wide POSIX/Mach signal hook (SIGSEGV / SIGBUS / SIGTRAP) that:
//   1. Unconditionally releases any held 128-byte reservation granule lock (Xenia Canary 11689d2)
//      so faulting during stwcx./stdcx. never deadlocks other guest threads.
//   2. Distinguishes guest memory faults, SMC writes, and guest traps (BRK) from host faults.
//   3. Chains cleanly to previous signal handlers (Catch2 / LLDB) for non-guest signals.
class A64ExceptionHandler {
 public:
  A64ExceptionHandler() = default;
  ~A64ExceptionHandler();

  A64ExceptionHandler(const A64ExceptionHandler&) = delete;
  A64ExceptionHandler& operator=(const A64ExceptionHandler&) = delete;
  A64ExceptionHandler(A64ExceptionHandler&&) = delete;
  A64ExceptionHandler& operator=(A64ExceptionHandler&&) = delete;

  [[nodiscard]] bool Install();
  void Uninstall();

  [[nodiscard]] bool IsInstalled() const noexcept { return installed_; }

  static void SetSmcFaultHandler(SmcFaultHandler handler, void* user_data) noexcept;

  // Returns the calling thread's active guest state, or nullptr if this thread has never entered
  // guest code. Async-signal-safe (POSIX pthread_getspecific, never a C++ thread_local / Darwin
  // _tlv_get_addr lookup), so it may be called from signal handlers.
  [[nodiscard]] static ActiveGuestThreadState* CurrentThreadState() noexcept;

  // Async-signal-safe registry of additional MAP_JIT guest code arenas (e.g. the Tier-2 AotLoader
  // warm-boot arena) so traps/faults raised inside them are recognized as guest code exactly like
  // the Tier-1 A64CodeCache pool. Returns false if all registry slots are in use.
  static bool RegisterGuestCodeArena(const void* base, std::size_t size) noexcept;
  static void UnregisterGuestCodeArena(const void* base) noexcept;
  [[nodiscard]] static bool IsRegisteredGuestCodePc(std::uintptr_t host_pc) noexcept;

  // True when `host_pc` lies in Tier-1 JIT code (`code_cache`) or any registered guest arena.
  [[nodiscard]] static bool IsGuestCodePc(const A64CodeCache* code_cache,
                                          std::uintptr_t host_pc) noexcept;

 private:
  static void SignalHandler(int sig, siginfo_t* info, void* ucontext_ptr) noexcept;
  static void ChainPreviousHandler(int sig, siginfo_t* info, void* ucontext_ptr) noexcept;

  bool installed_ = false;
};

}  // namespace xello::cpu::a64
