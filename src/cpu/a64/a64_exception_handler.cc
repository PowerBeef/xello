// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_exception_handler.h"

#include "xello/cpu/a64/a64_reservation.h"
#include "xello/memory/dirty_tracker.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <mutex>
#include <sys/ucontext.h>

namespace xello::cpu::a64 {

namespace {

thread_local ActiveGuestThreadState tls_active_guest{};

constinit std::mutex g_handler_mutex;
constinit std::uint32_t g_install_refcount = 0U;

constinit struct sigaction g_prev_sigsegv{};
constinit struct sigaction g_prev_sigbus{};
constinit struct sigaction g_prev_sigtrap{};

constinit std::atomic<SmcFaultHandler> g_smc_handler{nullptr};
constinit std::atomic<void*> g_smc_user_data{nullptr};

[[nodiscard]] std::uintptr_t ExtractHostPc(const void* ucontext_ptr) noexcept {
  if (ucontext_ptr == nullptr) {
    return 0U;
  }
  const auto* uc = static_cast<const ucontext_t*>(ucontext_ptr);
  if (uc->uc_mcontext == nullptr) {
    return 0U;
  }
#if defined(__arm64__)
  return static_cast<std::uintptr_t>(__darwin_arm_thread_state64_get_pc(uc->uc_mcontext->__ss));
#else
  return 0U;
#endif
}

[[nodiscard]] std::uintptr_t ExtractHostFp(const void* ucontext_ptr) noexcept {
  if (ucontext_ptr == nullptr) {
    return 0U;
  }
  const auto* uc = static_cast<const ucontext_t*>(ucontext_ptr);
  if (uc->uc_mcontext == nullptr) {
    return 0U;
  }
#if defined(__arm64__)
  return static_cast<std::uintptr_t>(__darwin_arm_thread_state64_get_fp(uc->uc_mcontext->__ss));
#else
  return 0U;
#endif
}

[[nodiscard]] const GuestPdataEntry* LookupPdataEntry(std::span<const GuestPdataEntry> entries,
                                                      std::uint32_t guest_pc) noexcept {
  if (guest_pc == 0U || entries.empty()) {
    return nullptr;
  }
  for (const GuestPdataEntry& entry : entries) {
    if (entry.begin_address != 0U && entry.begin_address <= guest_pc &&
        guest_pc < entry.end_address) {
      return &entry;
    }
  }
  return nullptr;
}

[[nodiscard]] bool IsGuestAddressReadable(const memory::Memory* mem,
                                          std::uint32_t guest_addr) noexcept {
  if (mem == nullptr || !mem->IsInitialized() || guest_addr == 0U || guest_addr > 0xFFFFFFFCU) {
    return false;
  }
  return memory::HasReadAccess(mem->QueryProtect(guest_addr));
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
  const std::uintptr_t host_fp = ExtractHostFp(ucontext_ptr);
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
        .host_fp = host_fp,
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
              .host_fp = host_fp,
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
        .host_fp = host_fp,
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
        .host_fp = host_fp,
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

A64GuestFrameUnwindResult ComputeGuestUnwindState(const A64GuestUnwindRequest& request) {
  A64GuestFrameUnwindResult result{};
  result.target_guest_sp = request.target_guest_sp;
  result.target_guest_ip = request.target_guest_ip;

  const std::size_t frame_limit =
      std::min<std::size_t>(request.max_frames, max_guest_unwind_frames);
  if (frame_limit == 0U) {
    return result;
  }

  const std::uintptr_t host_pc = (request.start_host_pc != 0U)
                                     ? request.start_host_pc
                                     : ExtractHostPc(request.darwin_ucontext);
  const std::uintptr_t host_fp = (request.start_host_fp != 0U)
                                     ? request.start_host_fp
                                     : ExtractHostFp(request.darwin_ucontext);
  result.faulting_host_pc = host_pc;
  result.faulting_host_fp = host_fp;

  auto record_pdata_match = [&](std::uint32_t pc, A64GuestUnwindFrame* frame) noexcept {
    const GuestPdataEntry* pdata = LookupPdataEntry(request.pdata_entries, pc);
    if (pdata == nullptr) {
      return;
    }
    if (frame != nullptr) {
      if (frame->guest_func_start == 0U) {
        frame->guest_func_start = pdata->begin_address;
      }
      if (frame->guest_func_end == 0U) {
        frame->guest_func_end = pdata->end_address;
      }
    }
    if (result.matched_pdata_begin == 0U) {
      result.matched_pdata_begin = pdata->begin_address;
      result.matched_pdata_end = pdata->end_address;
      result.matched_handler_addr = pdata->handler_address;
    }
  };

  auto resolve_host_frame = [&](std::uintptr_t pc, std::uintptr_t fp) {
    A64GuestUnwindFrame frame{};
    frame.host_pc = pc;
    frame.host_fp = fp;
    if (request.code_cache != nullptr && request.code_cache->ContainsHostPc(pc)) {
      frame.in_jit_code = true;
    }
    if (request.symbol_table != nullptr) {
      if (const auto sym = request.symbol_table->LookupHostPc(pc); sym.has_value()) {
        frame.in_jit_code = true;
        frame.guest_pc = sym->guest_addr;
        frame.guest_func_start = sym->guest_addr;
        frame.guest_func_end = sym->guest_addr + sym->guest_size;
        if (result.faulting_guest_pc == 0U) {
          result.faulting_guest_pc = sym->guest_addr;
        }
        record_pdata_match(sym->guest_addr, &frame);
      }
    }
    return frame;
  };

  // Phase 1: Walk Darwin arm64 x29/x30 frame chain (bounded, strictly monotonic, 16 B aligned).
  if (host_pc != 0U) {
    result.frames.push_back(resolve_host_frame(host_pc, host_fp));
  }

  constexpr std::uintptr_t k_max_host_stack_span = 8ULL * 1024ULL * 1024ULL;
  std::uintptr_t cur_fp = host_fp;
  while (cur_fp != 0U && (cur_fp & 0xFU) == 0U && result.frames.size() < frame_limit) {
    std::uintptr_t saved_pair[2]{0U, 0U};
    // Darwin ARM64 frame-pointer walk from OS ucontext x29 (validated 16-byte aligned and bounded).
    std::memcpy(saved_pair, std::bit_cast<const void*>(cur_fp), sizeof(saved_pair));
    const std::uintptr_t next_fp = saved_pair[0];
    const std::uintptr_t saved_lr = saved_pair[1];
    if (saved_lr == 0U) {
      break;
    }
    const std::uintptr_t call_site_pc = (saved_lr >= 4U) ? (saved_lr - 4U) : saved_lr;
    result.frames.push_back(resolve_host_frame(call_site_pc, next_fp));
    if (next_fp <= cur_fp || (next_fp - host_fp) > k_max_host_stack_span) {
      break;
    }
    cur_fp = next_fp;
  }

  // Phase 2: Walk guest PPC64 r1 stack backchain + Xbox 360 ABI LR save slot ([next_sp - 8])
  // against guest .pdata RUNTIME_FUNCTION entries for RtlUnwind target-frame delivery.
  if (request.ctx != nullptr) {
    auto cur_sp = static_cast<std::uint32_t>(request.ctx->r[1]);
    auto cur_lr = static_cast<std::uint32_t>(request.ctx->lr);
    if (result.faulting_guest_pc == 0U && cur_lr != 0U) {
      result.faulting_guest_pc = cur_lr;
    }
    if (cur_lr != 0U) {
      record_pdata_match(cur_lr, nullptr);
    }

    if (request.memory != nullptr && request.memory->IsInitialized() && cur_sp != 0U) {
      constexpr std::uint32_t k_max_guest_frame_bytes = 1024U * 1024U;
      std::size_t guest_steps = 0U;
      while (cur_sp != 0U && (cur_sp & 0xFU) == 0U && guest_steps < frame_limit) {
        if (request.target_guest_sp != 0U && cur_sp >= request.target_guest_sp) {
          result.reached_target_frame = true;
          result.unwound_guest_sp = cur_sp;
          result.unwound_guest_lr =
              (request.target_guest_ip != 0U) ? request.target_guest_ip : cur_lr;
          break;
        }
        if (!IsGuestAddressReadable(request.memory, cur_sp)) {
          break;
        }

        A64GuestUnwindFrame gframe{};
        gframe.guest_sp = cur_sp;
        gframe.guest_pc = cur_lr;
        record_pdata_match(cur_lr, &gframe);
        if (result.frames.size() < frame_limit) {
          result.frames.push_back(gframe);
        }

        const auto next_sp = request.memory->Read<std::uint32_t>(cur_sp);
        if (next_sp <= cur_sp || (next_sp - cur_sp) > k_max_guest_frame_bytes) {
          result.unwound_guest_sp = cur_sp;
          result.unwound_guest_lr =
              (request.target_guest_ip != 0U) ? request.target_guest_ip : cur_lr;
          break;
        }

        std::uint32_t saved_lr = 0U;
        if (next_sp >= 8U && IsGuestAddressReadable(request.memory, next_sp - 8U)) {
          saved_lr = request.memory->Read<std::uint32_t>(next_sp - 8U);
        }
        cur_sp = next_sp;
        cur_lr = saved_lr;
        ++guest_steps;
      }

      if (!result.reached_target_frame && request.target_guest_sp != 0U &&
          cur_sp >= request.target_guest_sp) {
        result.reached_target_frame = true;
        result.unwound_guest_sp = cur_sp;
        result.unwound_guest_lr =
            (request.target_guest_ip != 0U) ? request.target_guest_ip : cur_lr;
      } else if (result.unwound_guest_sp == 0U) {
        result.unwound_guest_sp = cur_sp;
        result.unwound_guest_lr =
            (request.target_guest_ip != 0U) ? request.target_guest_ip : cur_lr;
      }
    } else {
      result.unwound_guest_sp = cur_sp;
      result.unwound_guest_lr = (request.target_guest_ip != 0U) ? request.target_guest_ip : cur_lr;
    }
  }

  result.valid =
      !result.frames.empty() || result.reached_target_frame || result.matched_pdata_begin != 0U;
  return result;
}

}  // namespace xello::cpu::a64
