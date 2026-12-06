// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/jit_symbol_table.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/memory/memory.h"

#include <array>
#include <atomic>
#include <csetjmp>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace xello::cpu::a64 {

class ReservationTable;

inline constexpr std::size_t max_guest_unwind_frames = 64U;

inline constexpr std::uint32_t k_status_guard_page_violation = 0x80000001U;
inline constexpr std::uint32_t k_status_access_violation = 0xC0000005U;

enum class GuestFaultKind : std::uint8_t {
  kNone = 0,
  kGuestMemoryFault = 1,
  kGuestSmcWrite = 2,
  kGuestTrap = 3,
  kUnknownHostFault = 4,
  kGuestGuardPage = 5,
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
  std::uint32_t nt_status = 0U;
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

// MMIO 32-bit read/write dispatchers invoked in normal thread context via FastmemMmioTrampoline
// when MAP_JIT guest code (Tier-1 JIT or Tier-2 .xlaot) faults touching
// [virtual_membase + 0x7F000000, +16 MiB) (CPU-OPT-6 / S6-CPU-04).
using FastmemMmioRead32Fn = std::uint32_t (*)(void* backend, std::uint32_t guest_addr) noexcept;
using FastmemMmioWrite32Fn = void (*)(void* backend, std::uint32_t guest_addr,
                                      std::uint32_t host_value) noexcept;

enum class FastmemMmioOpKind : std::uint8_t {
  kNone = 0U,
  kGprLoadUnsigned = 1U,    // LDRB / LDRH / LDR Wt / LDR Xt
  kGprLoadSigned64 = 2U,    // LDRSB Xt / LDRSH Xt / LDRSW Xt
  kGprLoadSigned32 = 3U,    // LDRSB Wt / LDRSH Wt
  kGprStore = 4U,           // STRB / STRH / STR Wt / STR Xt
  kSimdLoad = 5U,           // LDR Bt / Ht / St / Dt / Qt
  kSimdStore = 6U,          // STR Bt / Ht / St / Dt / Qt
  kGprPairLoad = 7U,        // LDP Wt / Xt
  kGprPairLoadSigned = 8U,  // LDPSW Xt
  kGprPairStore = 9U,       // STP Wt / Xt (incl. STP XZR, XZR for dcbz fallback)
  kSimdPairLoad = 10U,      // LDP St / Dt / Qt
  kSimdPairStore = 11U,     // STP St / Dt / Qt
  kDcZva = 12U,             // DC ZVA, Xt (dcbz128)
};

enum class FastmemTrapReason : std::uint8_t {
  kMmio = 0U,
  kGuardedHostPage = 1U,
  kSmcWrite = 2U,
};

// Lock-free per-thread register + instruction snapshot populated inside SignalHandler and consumed
// in normal thread context by the MAP_JIT FastmemMmioTrampoline ([S6-CPU-04], [P1-MEM-06],
// [P1-CPU-05]).
struct alignas(16) FastmemMmioTrapContext {
  std::array<std::uint64_t, 32> gpr{};                    // x0..x30 (x18 untouched, [31] pad)
  alignas(16) std::array<std::uint8_t, 32U * 16U> vec{};  // q0..q31 (512 bytes)
  std::uint64_t resume_pc = 0ULL;
  std::uint64_t cpsr_nzcv = 0ULL;
  std::uint64_t saved_fpcr = 0ULL;
  std::uint64_t saved_fpsr = 0ULL;
  std::uint64_t writeback_val = 0ULL;
  std::uint32_t guest_ea = 0U;
  std::uint32_t byte_width = 0U;  // Per-element width (or DC ZVA block bytes)
  FastmemMmioOpKind op = FastmemMmioOpKind::kNone;
  std::uint8_t rt = 0U;
  std::uint8_t rt2 = 0U;
  std::uint8_t wb_rn = 0xFFU;  // 0..30 if GPR writeback active, 0xFF otherwise
  std::uint8_t jump_reg = 0U;  // 0 = x30 (JIT/AOT frames), 1 = x16, 2 = x17 (raw stubs)
  std::uint8_t active = 0U;
  std::array<std::uint8_t, 2> pad{};
  // Off-signal metadata for [P1-MEM-06] guarded 16 KiB host pages & [P1-CPU-05] SMC write traps:
  FastmemTrapReason reason = FastmemTrapReason::kMmio;
  std::uint8_t reservation_released = 0U;
  std::uint8_t deliver_guard_fault = 0U;
  std::uint8_t meta_pad = 0U;
  int signal_number = 0;
  std::uint32_t fault_guest_addr = 0U;
  std::uintptr_t fault_host_pc = 0U;
  std::uintptr_t fault_host_fp = 0U;
  std::uintptr_t fault_addr = 0U;
};

static_assert(offsetof(FastmemMmioTrapContext, gpr) == 0U);
static_assert(offsetof(FastmemMmioTrapContext, vec) == 256U);
static_assert(offsetof(FastmemMmioTrapContext, resume_pc) == 768U);
static_assert(offsetof(FastmemMmioTrapContext, cpsr_nzcv) == 776U);
static_assert(offsetof(FastmemMmioTrapContext, saved_fpcr) == 784U);
static_assert(offsetof(FastmemMmioTrapContext, saved_fpsr) == 792U);
static_assert(offsetof(FastmemMmioTrapContext, jump_reg) == 820U);

// Per-thread active guest execution context inspected by the POSIX/Mach signal handler and
// cooperative HLE termination unwinders (`[CPU-NEW-02]`, `[KRN-NEW-02]`).
struct ActiveGuestThreadState {
  ppc::PPCContext* ctx = nullptr;
  memory::Memory* memory = nullptr;
  A64CodeCache* code_cache = nullptr;
  sigjmp_buf* recovery_jmp = nullptr;
  bool has_recovery_jmp = false;
  void* mmio_backend = nullptr;
  FastmemMmioRead32Fn mmio_read32_fn = nullptr;
  FastmemMmioWrite32Fn mmio_write32_fn = nullptr;
  std::atomic<bool> termination_requested{false};
  bool unwinding_for_termination = false;
  GuestFaultRecord last_fault{};
  FastmemMmioTrapContext fastmem_mmio_trap{};

  ActiveGuestThreadState() noexcept = default;

  ActiveGuestThreadState(const ActiveGuestThreadState& other) noexcept
      : ctx(other.ctx),
        memory(other.memory),
        code_cache(other.code_cache),
        recovery_jmp(other.recovery_jmp),
        has_recovery_jmp(other.has_recovery_jmp),
        mmio_backend(other.mmio_backend),
        mmio_read32_fn(other.mmio_read32_fn),
        mmio_write32_fn(other.mmio_write32_fn),
        termination_requested(other.termination_requested.load(std::memory_order_acquire)),
        unwinding_for_termination(other.unwinding_for_termination),
        last_fault(other.last_fault),
        fastmem_mmio_trap(other.fastmem_mmio_trap) {}

  ActiveGuestThreadState& operator=(const ActiveGuestThreadState& other) noexcept {
    if (this != &other) {
      ctx = other.ctx;
      memory = other.memory;
      code_cache = other.code_cache;
      recovery_jmp = other.recovery_jmp;
      has_recovery_jmp = other.has_recovery_jmp;
      mmio_backend = other.mmio_backend;
      mmio_read32_fn = other.mmio_read32_fn;
      mmio_write32_fn = other.mmio_write32_fn;
      termination_requested.store(other.termination_requested.load(std::memory_order_acquire),
                                  std::memory_order_release);
      unwinding_for_termination = other.unwinding_for_termination;
      last_fault = other.last_fault;
      fastmem_mmio_trap = other.fastmem_mmio_trap;
    }
    return *this;
  }
};

// RAII scope registering the active guest thread state for exception recovery and guaranteed
// 128-byte reservation granule release on fault (Xenia Canary 11689d2).
class ScopedActiveGuestContext {
 public:
  ScopedActiveGuestContext(ppc::PPCContext* ctx, memory::Memory* memory, A64CodeCache* code_cache,
                           sigjmp_buf* recovery_jmp = nullptr, void* mmio_backend = nullptr,
                           FastmemMmioRead32Fn mmio_read32_fn = nullptr,
                           FastmemMmioWrite32Fn mmio_write32_fn = nullptr) noexcept;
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

// Optional SMC write notification callback invoked in normal thread context via the MAP_JIT
// FastmemMmioTrampoline (never inside SIGSEGV/SIGBUS signal context — [P1-CPU-05]).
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
  [[nodiscard]] static bool IsInstalledProcessWide() noexcept;

  static void SetSmcFaultHandler(SmcFaultHandler handler, void* user_data) noexcept;

  // Registers optional custom MMIO callbacks associated with a Tier-1 A64CodeCache* (or nullptr
  // fallback) so standalone A64Emitter unit tests using custom mmio_read32_fn / mmio_write32_fn
  // also dispatch seamlessly through CPU-OPT-6 fastmem traps.
  static void RegisterMmioCallbacks(const A64CodeCache* code_cache, void* backend,
                                    FastmemMmioRead32Fn read_fn,
                                    FastmemMmioWrite32Fn write_fn) noexcept;
  static void UnregisterMmioCallbacks(const A64CodeCache* code_cache) noexcept;
  static void RegisterReservationTable(ReservationTable* table) noexcept;

  // Cooperatively siglongjmps to the active ExecuteGuarded recovery point when
  // `termination_requested` or `unwinding_for_termination` is set on the current guest thread.
  // Must only be called when no non-trivially-destructible C++ objects are live in the caller's
  // frame!
  static void CheckCooperativeTerminationUnwind() noexcept;

  // Returns the calling thread's active guest state, or nullptr if this thread has never entered
  // guest code. Async-signal-safe (POSIX pthread_getspecific, never a C++ thread_local / Darwin
  // _tlv_get_addr lookup), so it may be called from signal handlers.
  [[nodiscard]] static ActiveGuestThreadState* CurrentThreadState() noexcept;

  // Async-signal-safe registry of additional MAP_JIT guest code arenas (e.g. the Tier-2 AotLoader
  // warm-boot arena) so traps/faults raised inside them are recognized as guest code exactly like
  // the Tier-1 A64CodeCache pool. Returns false if all registry slots are in use.
  static constexpr std::size_t MaxGuestCodeArenas() noexcept { return 8U; }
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
