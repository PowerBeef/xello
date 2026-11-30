// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/cpu/a64/a64_exception_handler.h"

#include "xmetal/cpu/a64/a64_reservation.h"
#include "xmetal/memory/dirty_tracker.h"

#include <atomic>
#include <mutex>
#include <sys/ucontext.h>

namespace xmetal::cpu::a64 {

namespace {

thread_local ActiveGuestThreadState tls_active_guest{};

std::mutex g_handler_mutex;
std::uint32_t g_install_refcount = 0U;

struct sigaction g_prev_sigsegv{};
struct sigaction g_prev_sigbus{};
struct sigaction g_prev_sigtrap{};

std::atomic<SmcFaultHandler> g_smc_handler{nullptr};
std::atomic<void*> g_smc_user_data{nullptr};

[[nodiscard]] std::uintptr_t ExtractHostPc(void* ucontext_ptr) noexcept {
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

[[nodiscard]] bool TryTranslateFaultAddress(const memory::Memory* mem, std::uintptr_t fault_addr,
                                            std::uint32_t* out_guest_addr) noexcept {
  if (mem == nullptr || !mem->IsInitialized() || mem->virtual_membase() == nullptr) {
    return false;
  }
  const auto base = reinterpret_cast<std::uintptr_t>(mem->virtual_membase());
  const std::uintptr_t end = base + memory::virtual_reservation_size;
  if (fault_addr < base || fault_addr >= end) {
    return false;
  }
  const auto offset = static_cast<std::uint64_t>(fault_addr - base);
  if (offset >= memory::physical_mirror_4k_base + memory::physical_mirror_4k_offset) {
    *out_guest_addr = static_cast<std::uint32_t>(offset - memory::physical_mirror_4k_offset);
  } else {
    *out_guest_addr = static_cast<std::uint32_t>(offset);
  }
  return true;
}

}  // namespace

ScopedActiveGuestContext::ScopedActiveGuestContext(ppc::PPCContext* ctx, memory::Memory* memory,
                                                   A64CodeCache* code_cache,
                                                   sigjmp_buf* recovery_jmp) noexcept
    : prev_state_(tls_active_guest), active_slot_(&tls_active_guest) {
  tls_active_guest.ctx = ctx;
  tls_active_guest.memory = memory;
  tls_active_guest.code_cache = code_cache;
  tls_active_guest.recovery_jmp = recovery_jmp;
  tls_active_guest.has_recovery_jmp = (recovery_jmp != nullptr);
  tls_active_guest.last_fault = GuestFaultRecord{};
  std::atomic_signal_fence(std::memory_order_release);
}

ScopedActiveGuestContext::~ScopedActiveGuestContext() noexcept {
  if (active_slot_ != nullptr) {
    // Defensive release in case guest execution exited abnormally while holding a reservation.
    if (active_slot_->ctx != nullptr && active_slot_->ctx->reserve_granule_ptr != nullptr) {
      (void)ReleaseActiveReservation(active_slot_->ctx);
    }
    *active_slot_ = prev_state_;
    std::atomic_signal_fence(std::memory_order_release);
  }
}

const GuestFaultRecord& ScopedActiveGuestContext::LastFault() const noexcept {
  return active_slot_->last_fault;
}

A64ExceptionHandler::~A64ExceptionHandler() {
  Uninstall();
}

bool A64ExceptionHandler::Install() {
  if (installed_) {
    return true;
  }

  std::unique_lock lock(g_handler_mutex);
  if (g_install_refcount == 0U) {
    struct sigaction sa{};
    sa.sa_sigaction = &A64ExceptionHandler::SignalHandler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO | SA_NODEFER;

    if (::sigaction(SIGSEGV, &sa, &g_prev_sigsegv) != 0) {
      return false;
    }
    if (::sigaction(SIGBUS, &sa, &g_prev_sigbus) != 0) {
      (void)::sigaction(SIGSEGV, &g_prev_sigsegv, nullptr);
      return false;
    }
    if (::sigaction(SIGTRAP, &sa, &g_prev_sigtrap) != 0) {
      (void)::sigaction(SIGSEGV, &g_prev_sigsegv, nullptr);
      (void)::sigaction(SIGBUS, &g_prev_sigbus, nullptr);
      return false;
    }
  }

  ++g_install_refcount;
  installed_ = true;
  return true;
}

void A64ExceptionHandler::Uninstall() {
  if (!installed_) {
    return;
  }

  std::unique_lock lock(g_handler_mutex);
  if (g_install_refcount > 0U) {
    --g_install_refcount;
    if (g_install_refcount == 0U) {
      (void)::sigaction(SIGSEGV, &g_prev_sigsegv, nullptr);
      (void)::sigaction(SIGBUS, &g_prev_sigbus, nullptr);
      (void)::sigaction(SIGTRAP, &g_prev_sigtrap, nullptr);
    }
  }
  installed_ = false;
}

void A64ExceptionHandler::SetSmcFaultHandler(SmcFaultHandler handler, void* user_data) noexcept {
  g_smc_user_data.store(user_data, std::memory_order_release);
  g_smc_handler.store(handler, std::memory_order_release);
}

ActiveGuestThreadState* A64ExceptionHandler::CurrentThreadState() noexcept {
  return &tls_active_guest;
}

void A64ExceptionHandler::SignalHandler(int sig, siginfo_t* info, void* ucontext_ptr) noexcept {
  ActiveGuestThreadState& state = tls_active_guest;
  const std::uintptr_t host_pc = ExtractHostPc(ucontext_ptr);
  const auto fault_addr = (info != nullptr) ? reinterpret_cast<std::uintptr_t>(info->si_addr) : 0U;

  // 1. CRITICAL (Xenia Canary 11689d2): ALWAYS release any held 128-byte reservation granule
  //    immediately before any further handling or chaining!
  const bool released = (state.ctx != nullptr) ? ReleaseActiveReservation(state.ctx) : false;

  const bool pc_in_jit = (state.code_cache != nullptr) && state.code_cache->ContainsHostPc(host_pc);

  std::uint32_t guest_addr = 0U;
  const bool addr_in_guest_mem = (sig == SIGSEGV || sig == SIGBUS) &&
                                 TryTranslateFaultAddress(state.memory, fault_addr, &guest_addr);

  if (sig == SIGTRAP && pc_in_jit) {
    state.last_fault = GuestFaultRecord{
        .signal_number = sig,
        .kind = GuestFaultKind::kGuestTrap,
        .host_pc = host_pc,
        .fault_addr = fault_addr,
        .guest_addr = 0U,
        .reservation_released = released,
        .handled = state.has_recovery_jmp,
    };
    if (state.has_recovery_jmp && state.recovery_jmp != nullptr) {
      ::siglongjmp(*state.recovery_jmp, sig);
    }
    ChainPreviousHandler(sig, info, ucontext_ptr);
    return;
  }

  if (addr_in_guest_mem) {
    GuestFaultKind kind = GuestFaultKind::kGuestMemoryFault;
    if (state.memory != nullptr) {
      const memory::ShadowPageEntry entry =
          state.memory->shadow_page_table().LoadAddress(guest_addr);
      if (entry.HasTranslatedCode()) {
        kind = GuestFaultKind::kGuestSmcWrite;
        SmcFaultHandler smc_cb = g_smc_handler.load(std::memory_order_acquire);
        if (smc_cb != nullptr &&
            smc_cb(guest_addr, g_smc_user_data.load(std::memory_order_acquire))) {
          state.last_fault = GuestFaultRecord{
              .signal_number = sig,
              .kind = kind,
              .host_pc = host_pc,
              .fault_addr = fault_addr,
              .guest_addr = guest_addr,
              .reservation_released = released,
              .handled = true,
          };
          return;  // Resumes faulting instruction cleanly after SMC unprotect + invalidate!
        }
      }
    }

    state.last_fault = GuestFaultRecord{
        .signal_number = sig,
        .kind = kind,
        .host_pc = host_pc,
        .fault_addr = fault_addr,
        .guest_addr = guest_addr,
        .reservation_released = released,
        .handled = state.has_recovery_jmp,
    };

    if (state.has_recovery_jmp && state.recovery_jmp != nullptr) {
      ::siglongjmp(*state.recovery_jmp, sig);
    }
  } else if (pc_in_jit && state.has_recovery_jmp && state.recovery_jmp != nullptr) {
    state.last_fault = GuestFaultRecord{
        .signal_number = sig,
        .kind = GuestFaultKind::kUnknownHostFault,
        .host_pc = host_pc,
        .fault_addr = fault_addr,
        .guest_addr = 0U,
        .reservation_released = released,
        .handled = true,
    };
    ::siglongjmp(*state.recovery_jmp, sig);
  }

  // Not a handled guest fault: chain cleanly to Catch2 / LLDB / default OS handler.
  ChainPreviousHandler(sig, info, ucontext_ptr);
}

void A64ExceptionHandler::ChainPreviousHandler(int sig, siginfo_t* info,
                                               void* ucontext_ptr) noexcept {
  const struct sigaction* prev = nullptr;
  if (sig == SIGSEGV) {
    prev = &g_prev_sigsegv;
  } else if (sig == SIGBUS) {
    prev = &g_prev_sigbus;
  } else if (sig == SIGTRAP) {
    prev = &g_prev_sigtrap;
  }

  if (prev == nullptr) {
    ::signal(sig, SIG_DFL);
    ::raise(sig);
    return;
  }

  if ((static_cast<std::uint32_t>(prev->sa_flags) & static_cast<std::uint32_t>(SA_SIGINFO)) != 0U &&
      prev->sa_sigaction != nullptr) {
    prev->sa_sigaction(sig, info, ucontext_ptr);
    return;
  }
  if (prev->sa_handler != nullptr && prev->sa_handler != SIG_DFL && prev->sa_handler != SIG_IGN) {
    prev->sa_handler(sig);
    return;
  }

  // Restore default action and re-raise so OS/debugger receives the exact signal.
  (void)::sigaction(sig, prev, nullptr);
  ::raise(sig);
}

}  // namespace xmetal::cpu::a64
