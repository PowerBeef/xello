// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/cpu/a64/a64_code_cache.h"
#include "xmetal/cpu/ppc/ppc_context.h"
#include "xmetal/memory/memory.h"

#include <csetjmp>
#include <csignal>
#include <cstdint>

namespace xmetal::cpu::a64 {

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
};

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
  [[nodiscard]] static ActiveGuestThreadState* CurrentThreadState() noexcept;

 private:
  static void SignalHandler(int sig, siginfo_t* info, void* ucontext_ptr) noexcept;
  static void ChainPreviousHandler(int sig, siginfo_t* info, void* ucontext_ptr) noexcept;

  bool installed_ = false;
};

}  // namespace xmetal::cpu::a64
