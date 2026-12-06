// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/a64_cpu_features.h"
#include "xello/cpu/a64/a64_exception_handler.h"
#include "xello/cpu/a64/a64_reservation.h"
#include "xello/cpu/a64/jit_symbol_table.h"
#include "xello/cpu/hir/hir_module.h"
#include "xello/cpu/hir/hir_pass.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/memory/memory.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace xello::cpu::a64 {

// Registers Tier-1 A64 CPU CVars in base::CVarRegistry:
//   - cpu.rpres_12bit_recip (bool, default true)
void RegisterA64CVars();

class A64Emitter;

struct A64BackendConfig {
  std::size_t code_cache_size = default_jit_pool_bytes;
  std::uint32_t guest_code_base = default_guest_code_base;
  std::uint32_t guest_code_size = default_guest_code_size;
  bool install_exception_handler = true;
  bool run_hir_passes_if_needed = true;
  bool use_hardware_trap_instruction = false;
  std::optional<A64CpuFeatures> feature_overrides{};
};

struct A64CompileResult {
  bool ok = false;
  bool smc_invalidated = false;
  std::uint32_t guest_addr = 0U;
  void* host_code = nullptr;
  std::size_t host_code_bytes = 0U;
  double compile_time_us = 0.0;
  std::string error;
};

struct A64BackendStats {
  std::uint64_t functions_compiled = 0U;
  std::uint64_t total_host_bytes = 0U;
  std::uint64_t total_compile_time_ns = 0U;
  std::uint64_t smc_invalidations = 0U;
  std::uint64_t extern_calls = 0U;
  std::uint64_t lazy_resolutions = 0U;
  std::uint64_t mmio_reads = 0U;
  std::uint64_t mmio_writes = 0U;
  std::uint64_t tier1_cache_flushes = 0U;

  [[nodiscard]] double AverageCompileTimeUs() const noexcept {
    if (functions_compiled == 0U) {
      return 0.0;
    }
    return (static_cast<double>(total_compile_time_ns) / static_cast<double>(functions_compiled)) /
           1000.0;
  }
};

// Top-level Apple Silicon Tier-1 ARM64 Dynamic JIT Backend facade.
// Owns the MAP_JIT code cache, flat guest-address indirection table, 128-byte reservation
// granule table, JIT PC symbol table, POSIX/Mach exception handler, and canonical calling thunks.
class A64Backend {
 public:
  using ResolveCallback = std::function<void*(std::uint32_t guest_addr)>;
  using ExternCallHandler =
      std::function<void(ppc::PPCContext* ctx, std::uint64_t extern_symbol_id)>;
  using TrapHandler = std::function<void(ppc::PPCContext* ctx, std::uint32_t trap_code)>;
  using SmcInvalidationListener = std::function<void(std::uint32_t guest_addr, std::uint32_t size)>;
  using SmcListenerHandle = std::uint64_t;

  // Lifetime-safe RAII token returned by CreateSmcListenerGuard() so attached Tier-2 AOT loaders
  // and managers automatically detach on destruction without UAF if A64Backend shuts down first.
  struct SmcListenerRegistry;
  class SmcListenerGuard {
   public:
    SmcListenerGuard() = default;
    SmcListenerGuard(std::weak_ptr<SmcListenerRegistry> registry,
                     SmcListenerHandle handle) noexcept;
    ~SmcListenerGuard();

    SmcListenerGuard(const SmcListenerGuard&) = delete;
    SmcListenerGuard& operator=(const SmcListenerGuard&) = delete;
    SmcListenerGuard(SmcListenerGuard&& other) noexcept;
    SmcListenerGuard& operator=(SmcListenerGuard&& other) noexcept;

    void Reset() noexcept;
    [[nodiscard]] bool Active() const noexcept { return handle_ != 0U; }

   private:
    std::weak_ptr<SmcListenerRegistry> registry_;
    SmcListenerHandle handle_ = 0U;
  };

  A64Backend();
  ~A64Backend();

  A64Backend(const A64Backend&) = delete;
  A64Backend& operator=(const A64Backend&) = delete;
  A64Backend(A64Backend&&) = delete;
  A64Backend& operator=(A64Backend&&) = delete;

  [[nodiscard]] bool Initialize(memory::Memory* memory, const A64BackendConfig& config = {});
  void Shutdown();

  [[nodiscard]] bool IsInitialized() const noexcept { return initialized_; }

  // Compiles an HIRModule into MAP_JIT, registers it in the indirection table + JIT symbol
  // table + ShadowPageTable, and returns the host entry pointer and compile timing.
  [[nodiscard]] A64CompileResult CompileHIR(hir::HIRModule& module, std::uint32_t guest_addr,
                                            std::string_view module_name = "guest");

  // Looks up an existing compiled entry for guest_addr, or invokes the registered
  // ResolveCallback to lazily compile it.
  [[nodiscard]] void* LookupOrCompile(std::uint32_t guest_addr);

  // Refreshes the thread-local active SMC generation baseline right before an inner ResolveCallback
  // retry re-reads guest RAM for `guest_addr`.
  void RefreshActiveResolveSmcGeneration(std::uint32_t guest_addr) noexcept;

  // Executes guest_addr on `ctx` via HostToGuestThunk (populating cached base pointers on `ctx`
  // automatically if unset). Returns false if guest_addr could not be resolved.
  [[nodiscard]] bool Execute(ppc::PPCContext* ctx, std::uint32_t guest_addr);

  // Executes an already-compiled host code pointer on `ctx` via HostToGuestThunk.
  [[nodiscard]] bool ExecuteHostCode(ppc::PPCContext* ctx, void* host_code);

  // Executes guest_addr with an active fault-recovery trampoline (for fault/trap testing and
  // controlled guest exception capture). Returns true if execution completed normally without
  // faulting; populates `out_fault` if a guest fault occurred.
  [[nodiscard]] bool ExecuteGuarded(ppc::PPCContext* ctx, std::uint32_t guest_addr,
                                    GuestFaultRecord* out_fault = nullptr);

  // SMC invalidation: resets affected indirection slots back to ResolveFunctionThunk, clears
  // ShadowPageTable translated-code bits across intersecting 4 KiB pages, and prunes stale
  // JIT symbol entries.
  std::size_t InvalidateGuestRange(std::uint32_t guest_addr, std::uint32_t size);

  void SetResolveCallback(ResolveCallback callback);
  void SetExternCallHandler(ExternCallHandler handler);
  void SetTrapHandler(TrapHandler handler);

  // Registers an SMC invalidation listener notified on every InvalidateGuestRange (including guest
  // `icbi` via ppc_internal_icbi_extern_id) so Tier-2 AOT blocks stay coherent with Tier-1
  // (BUG-04).
  [[nodiscard]] SmcListenerHandle AddSmcInvalidationListener(SmcInvalidationListener listener);
  void RemoveSmcInvalidationListener(SmcListenerHandle handle);
  [[nodiscard]] SmcListenerGuard CreateSmcListenerGuard(SmcInvalidationListener listener);

  // Accessors
  [[nodiscard]] JitSymbolTable& symbol_table() noexcept { return symbol_table_; }
  [[nodiscard]] const JitSymbolTable& symbol_table() const noexcept { return symbol_table_; }

  [[nodiscard]] A64CodeCache& code_cache() noexcept { return code_cache_; }
  [[nodiscard]] const A64CodeCache& code_cache() const noexcept { return code_cache_; }

  [[nodiscard]] ReservationTable& reservation_table() noexcept { return reservation_table_; }
  [[nodiscard]] const ReservationTable& reservation_table() const noexcept {
    return reservation_table_;
  }

  [[nodiscard]] A64ExceptionHandler& exception_handler() noexcept { return exception_handler_; }
  [[nodiscard]] const A64ExceptionHandler& exception_handler() const noexcept {
    return exception_handler_;
  }

  [[nodiscard]] const A64CpuFeatures& features() const noexcept { return features_; }
  [[nodiscard]] memory::Memory* memory() const noexcept { return memory_; }
  [[nodiscard]] A64BackendStats stats() const noexcept;

  [[nodiscard]] void* host_to_guest_thunk() const noexcept { return host_to_guest_thunk_; }
  [[nodiscard]] void* guest_to_host_thunk() const noexcept { return guest_to_host_thunk_; }
  [[nodiscard]] void* resolve_function_thunk() const noexcept { return resolve_function_thunk_; }

  // Exposes C-callable trap and MMIO trampolines so Tier-2 AOT shares Tier-1's dispatch,
  // ShadowPageTable SIGBUS guards, and telemetry counters (H-8 / BUG-01).
  using TrapDispatchFn = void (*)(void*, ppc::PPCContext*, std::uint32_t) noexcept;
  using MmioRead32Fn = std::uint32_t (*)(void*, std::uint32_t) noexcept;
  using MmioWrite32Fn = void (*)(void*, std::uint32_t, std::uint32_t) noexcept;
  [[nodiscard]] static TrapDispatchFn TrapDispatchEntry() noexcept {
    return &TrapDispatchTrampoline;
  }
  [[nodiscard]] static MmioRead32Fn MmioRead32Entry() noexcept { return &MmioRead32Trampoline; }
  [[nodiscard]] static MmioWrite32Fn MmioWrite32Entry() noexcept { return &MmioWrite32Trampoline; }

 private:
  static void InitHostFpcrTrampoline(std::uint32_t ppc_fpscr) noexcept;
  static void DispatchExternTrampoline(void* backend_ptr, ppc::PPCContext* ctx,
                                       std::uint64_t extern_symbol_id) noexcept;
  static void* ResolveFunctionTrampoline(void* backend_ptr, ppc::PPCContext* ctx,
                                         std::uint32_t guest_addr) noexcept;
  static std::uint32_t MmioRead32Trampoline(void* backend_ptr, std::uint32_t guest_addr) noexcept;
  static void MmioWrite32Trampoline(void* backend_ptr, std::uint32_t guest_addr,
                                    std::uint32_t host_value) noexcept;
  static void TrapDispatchTrampoline(void* backend_ptr, ppc::PPCContext* ctx,
                                     std::uint32_t trap_code) noexcept;

  void PopulateContextRuntimePointers(ppc::PPCContext* ctx) const noexcept;
  void EnterGuestExecution() noexcept;
  void LeaveGuestExecution() noexcept;
  void TryFlushPendingTier1AtSafePoint() noexcept;
  void FlushTier1CodeCacheLocked() noexcept;
  bool RotateTier1CodeCacheLiveLocked() noexcept;

  bool initialized_ = false;
  A64BackendConfig config_{};
  A64CpuFeatures features_{};
  memory::Memory* memory_ = nullptr;

  A64CodeCache code_cache_;
  ReservationTable reservation_table_;
  JitSymbolTable symbol_table_;
  A64ExceptionHandler exception_handler_;
  std::unique_ptr<A64Emitter> emitter_;
  std::mutex compile_mutex_;

  void* host_to_guest_thunk_ = nullptr;
  void* guest_to_host_thunk_ = nullptr;
  void* resolve_function_thunk_ = nullptr;

  struct ExternHandlerSlot {
    ExternCallHandler handler;
  };
  static constexpr std::size_t k_extern_call_stripes = 16U;
  struct alignas(128) ExternCallStripe {
    std::atomic<std::uint64_t> count{0U};
  };

  mutable std::mutex callback_mutex_;
  ResolveCallback resolve_callback_;
  // Lock-free published active extern handler: DispatchExternTrampoline performs a single acquire
  // load without locking callback_mutex_ or copying std::function on the hot HLE path. Retired
  // slots remain alive until Shutdown() / ~A64Backend() so concurrent readers never UAF.
  std::atomic<const ExternHandlerSlot*> active_extern_handler_{nullptr};
  std::vector<std::unique_ptr<ExternHandlerSlot>> retired_extern_handlers_;
  TrapHandler trap_handler_;
  std::shared_ptr<SmcListenerRegistry> smc_listeners_;

  // Per-guest_addr in-flight resolution table deduplicating concurrent cold misses (H-11).
  std::mutex resolve_inflight_mutex_;
  std::condition_variable resolve_inflight_cv_;
  std::unordered_map<std::uint32_t, std::thread::id> in_flight_resolves_;

  // [P0-CPU-01]: Cooperative safe-point tracking for Tier-1 MAP_JIT cache epoch flushes.
  // Strict lock order: compile_mutex_ -> safe_point_mutex_ (LeaveGuestExecution never holds
  // safe_point_mutex_ while acquiring compile_mutex_).
  std::mutex safe_point_mutex_;
  std::condition_variable safe_point_cv_;
  std::atomic<std::uint32_t> active_guest_exec_count_{0U};
  std::atomic<bool> tier1_flush_pending_{false};
  bool tier1_flushing_in_progress_ = false;

  std::atomic<std::uint64_t> stat_functions_compiled_{0U};
  std::atomic<std::uint64_t> stat_total_host_bytes_{0U};
  std::atomic<std::uint64_t> stat_total_compile_time_ns_{0U};
  std::atomic<std::uint64_t> stat_smc_invalidations_{0U};
  std::array<ExternCallStripe, k_extern_call_stripes> stat_extern_call_stripes_{};
  std::atomic<std::uint64_t> stat_lazy_resolutions_{0U};
  std::atomic<std::uint64_t> stat_mmio_reads_{0U};
  std::atomic<std::uint64_t> stat_mmio_writes_{0U};
};

// Shared P0-4 Xenon VMX128 D3D pack/unpack runtime helpers (used by both Tier-1 A64 JIT and
// Tier-2 AOT loader so 3.0-biased integer formats, d3d_pack merge, and FLOAT16 +/-65504.0f
// saturation remain a single bit-exact source of truth).
extern "C" void XelloA64VecPackD3d(const ppc::PPCContext* ctx, const hir::Vec128* lhs,
                                   const hir::Vec128* rhs, hir::Vec128* dst,
                                   std::uint32_t pack_type_raw, std::uint32_t use_afp) noexcept;
extern "C" void XelloA64VecUnpackD3d(const ppc::PPCContext* ctx, const hir::Vec128* src,
                                     hir::Vec128* dst, std::uint32_t pack_type_raw,
                                     std::uint32_t use_afp) noexcept;

}  // namespace xello::cpu::a64
