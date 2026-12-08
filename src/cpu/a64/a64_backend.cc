// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_backend.h"

#include "xello/base/cvar.h"
#include "xello/base/logging.h"
#include "xello/cpu/a64/a64_emitter.h"
#include "xello/cpu/ppc/ppc_fpscr.h"
#include "xello/memory/dirty_tracker.h"

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <utility>
#include <vector>

namespace xello::cpu::a64 {

struct A64Backend::SmcListenerRegistry {
  std::mutex mutex;
  std::uint64_t next_handle = 1U;
  std::unordered_map<SmcListenerHandle, SmcInvalidationListener> listeners;
};

A64Backend::SmcListenerGuard::SmcListenerGuard(std::weak_ptr<SmcListenerRegistry> registry,
                                               SmcListenerHandle handle) noexcept
    : registry_(std::move(registry)), handle_(handle) {}

A64Backend::SmcListenerGuard::~SmcListenerGuard() {
  Reset();
}

A64Backend::SmcListenerGuard::SmcListenerGuard(SmcListenerGuard&& other) noexcept
    : registry_(std::move(other.registry_)), handle_(std::exchange(other.handle_, 0U)) {}

A64Backend::SmcListenerGuard& A64Backend::SmcListenerGuard::operator=(
    SmcListenerGuard&& other) noexcept {
  if (this != &other) {
    Reset();
    registry_ = std::move(other.registry_);
    handle_ = std::exchange(other.handle_, 0U);
  }
  return *this;
}

void A64Backend::SmcListenerGuard::Reset() noexcept {
  const SmcListenerHandle h = std::exchange(handle_, 0U);
  if (h == 0U) {
    return;
  }
  if (const auto reg = registry_.lock()) {
    std::scoped_lock lock(reg->mutex);
    reg->listeners.erase(h);
  }
  registry_.reset();
}

namespace {

struct ActiveResolveContext {
  A64Backend* backend = nullptr;
  std::uint32_t guest_addr = 0U;
  std::uint64_t smc_generation = 0U;
  std::uint32_t compiled_span_start = 0U;
  std::uint32_t compiled_span_size = 0U;
};

thread_local ActiveResolveContext tls_active_resolve{};
thread_local std::uint32_t tls_guest_exec_depth = 0U;

struct ScopedActiveResolveContext {
  ActiveResolveContext prev{};
  ScopedActiveResolveContext(A64Backend* backend, std::uint32_t guest_addr,
                             std::uint64_t smc_generation) noexcept
      : prev(tls_active_resolve) {
    tls_active_resolve = ActiveResolveContext{
        .backend = backend, .guest_addr = guest_addr, .smc_generation = smc_generation};
  }
  ~ScopedActiveResolveContext() noexcept { tls_active_resolve = prev; }
  ScopedActiveResolveContext(const ScopedActiveResolveContext&) = delete;
  ScopedActiveResolveContext& operator=(const ScopedActiveResolveContext&) = delete;
};

[[nodiscard]] std::uint64_t ComputeBlockHash(std::uint32_t guest_addr,
                                             std::span<const std::uint32_t> host_words) noexcept {
  const std::uint32_t h1 = memory::DirtyTracker::HashBytes(
      host_words.data(), host_words.size() * sizeof(std::uint32_t), guest_addr);
  const std::uint32_t h2 = memory::DirtyTracker::HashBytes(
      host_words.data(), host_words.size() * sizeof(std::uint32_t), guest_addr ^ 0x9E3779B9U);
  return (static_cast<std::uint64_t>(h1) << 32U) | static_cast<std::uint64_t>(h2);
}

[[nodiscard]] bool IsGuestRange32Readable(const memory::Memory* mem,
                                          std::uint32_t guest_addr) noexcept {
  if (mem == nullptr || !mem->IsInitialized() || guest_addr > 0xFFFFFFFCU) {
    return false;
  }
  const auto& shadow = mem->shadow_page_table();
  const std::uint32_t first_page = guest_addr >> memory::guest_page_shift_4k;
  const std::uint32_t last_page = (guest_addr + 3U) >> memory::guest_page_shift_4k;
  if (!shadow.Load(first_page).IsReadable()) {
    return false;
  }
  return last_page == first_page || shadow.Load(last_page).IsReadable();
}

[[nodiscard]] bool IsGuestRange32Writable(const memory::Memory* mem,
                                          std::uint32_t guest_addr) noexcept {
  if (mem == nullptr || !mem->IsInitialized() || guest_addr > 0xFFFFFFFCU) {
    return false;
  }
  const auto& shadow = mem->shadow_page_table();
  const std::uint32_t first_page = guest_addr >> memory::guest_page_shift_4k;
  const std::uint32_t last_page = (guest_addr + 3U) >> memory::guest_page_shift_4k;
  if (!shadow.Load(first_page).IsWritable()) {
    return false;
  }
  return last_page == first_page || shadow.Load(last_page).IsWritable();
}

inline constexpr std::uint64_t k_arm64_fpsr_qc_bit = 1ULL << 27U;

[[nodiscard]] inline std::uint64_t ReadHostFpsr() noexcept {
  std::uint64_t fpsr = 0ULL;
#if defined(__aarch64__) || defined(_M_ARM64)
  asm volatile("mrs %0, fpsr" : "=r"(fpsr));
#endif
  return fpsr;
}

inline void WriteHostFpsr(std::uint64_t fpsr) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
  asm volatile("msr fpsr, %0" : : "r"(fpsr));
#else
  (void)fpsr;
#endif
}

inline void RestoreHostFpsrAndFoldQc(ppc::PPCContext* ctx, std::uint64_t saved_host_fpsr) noexcept {
  const std::uint64_t post_fpsr = ReadHostFpsr();
  if ((post_fpsr & k_arm64_fpsr_qc_bit) != 0ULL && ctx != nullptr) {
    ctx->vscr |= ppc::vscr_sat_mask;
  }
  if (post_fpsr != saved_host_fpsr) {
    WriteHostFpsr(saved_host_fpsr);
  }
}

}  // namespace

void RegisterA64CVars() {
  auto& registry = base::CVarRegistry::Instance();
  if (!registry.Find("cpu.rpres_12bit_recip").has_value()) {
    (void)registry.Register<bool>(
        "cpu", "rpres_12bit_recip", true,
        "Enable single-instruction 12-bit FEAT_RPRES FRECPE/FRSQRTE under FPCR.AH=1.");
  }
}

A64Backend::A64Backend() : smc_listeners_(std::make_shared<SmcListenerRegistry>()) {}

A64Backend::~A64Backend() {
  Shutdown();
}

bool A64Backend::Initialize(memory::Memory* memory, const A64BackendConfig& config) {
  if (initialized_) {
    return true;
  }
  if (memory == nullptr || !memory->IsInitialized()) {
    XELLO_LOG_ERROR(base::LogCategory::kJit,
                    "A64Backend::Initialize requires an initialized Memory instance");
    return false;
  }

  RegisterA64CVars();

  config_ = config;
  memory_ = memory;
  features_ = config.feature_overrides.value_or(A64CpuFeatures::DetectHost());
  if (!config.feature_overrides.has_value()) {
    if (const auto rpres_cvar = base::CVarRegistry::Instance().Get<bool>("cpu.rpres_12bit_recip");
        rpres_cvar.has_value() && !*rpres_cvar) {
      features_.feat_rpres = false;
    }
  }

  const A64CodeCacheConfig cache_cfg{
      .pool_size_bytes = config.code_cache_size,
      .guest_code_base = config.guest_code_base,
      .guest_code_size = config.guest_code_size,
  };
  if (!code_cache_.Initialize(cache_cfg)) {
    return false;
  }

  reservation_table_.Reset();
  A64ExceptionHandler::RegisterReservationTable(&reservation_table_);
  symbol_table_.Clear();

  emitter_ = std::make_unique<A64Emitter>(features_);

  if (config.install_exception_handler) {
    if (!exception_handler_.Install()) {
      XELLO_LOG_WARN(base::LogCategory::kJit, "Failed to install A64ExceptionHandler");
    }
  }

  A64RuntimeEnv env{};
  env.backend_ptr = this;
  env.reservation_table = &reservation_table_;
  env.code_cache = &code_cache_;
  env.memory = memory_;
  env.init_host_fpcr_fn = &A64Backend::InitHostFpcrTrampoline;
  env.dispatch_extern_fn = &A64Backend::DispatchExternTrampoline;
  env.resolve_function_fn = &A64Backend::ResolveFunctionTrampoline;
  env.mmio_read32_fn = &A64Backend::MmioRead32Trampoline;
  env.mmio_write32_fn = &A64Backend::MmioWrite32Trampoline;
  env.trap_dispatch_fn = &A64Backend::TrapDispatchTrampoline;
  env.use_hardware_trap_instruction = config.use_hardware_trap_instruction;
  env.fastmem_mmio_enabled =
      memory_->IsFastmemMmioGuardActive() &&
      (exception_handler_.IsInstalled() || A64ExceptionHandler::IsInstalledProcessWide());
  emitter_->SetRuntimeEnv(env);

  // Emit guest_to_host_thunk & resolve_function_thunk BEFORE host_to_guest_thunk so
  // EmitHostToGuestThunk's [CPU-NEW-01] dynamic BLR loop has the live resolve_function_thunk!
  guest_to_host_thunk_ = emitter_->EmitGuestToHostThunk(code_cache_);
  resolve_function_thunk_ = emitter_->EmitResolveFunctionThunk(code_cache_);
  env.guest_to_host_thunk = guest_to_host_thunk_;
  env.resolve_function_thunk = resolve_function_thunk_;
  emitter_->SetRuntimeEnv(env);
  host_to_guest_thunk_ = emitter_->EmitHostToGuestThunk(code_cache_);

  if (host_to_guest_thunk_ == nullptr || guest_to_host_thunk_ == nullptr ||
      resolve_function_thunk_ == nullptr) {
    XELLO_LOG_ERROR(base::LogCategory::kJit, "Failed to emit A64Backend calling thunks");
    Shutdown();
    return false;
  }

  env.host_to_guest_thunk = host_to_guest_thunk_;
  emitter_->SetRuntimeEnv(env);
  code_cache_.SetResolveThunk(resolve_function_thunk_);
  code_cache_.MarkStubRegionEnd();
  active_guest_exec_count_.store(0U, std::memory_order_relaxed);
  tier1_flush_pending_.store(false, std::memory_order_relaxed);
  tier1_flushing_in_progress_ = false;

  initialized_ = true;
  XELLO_LOG_INFO(base::LogCategory::kJit,
                 "Initialized A64Backend (LSE={} FRINTTS={} CSSC={} AFP={} RPRES={} BTI={})",
                 features_.feat_lse, features_.feat_frintts, features_.feat_cssc,
                 features_.feat_afp, features_.feat_rpres, features_.feat_bti);
  return true;
}

void A64Backend::Shutdown() {
  if (!initialized_ && !code_cache_.IsInitialized()) {
    return;
  }
  if (smc_listeners_ != nullptr) {
    std::scoped_lock lock(smc_listeners_->mutex);
    smc_listeners_->listeners.clear();
  }
  {
    std::unique_lock lock(callback_mutex_);
    active_extern_handler_.store(nullptr, std::memory_order_release);
    retired_extern_handlers_.clear();
  }
  A64ExceptionHandler::UnregisterMmioCallbacks(&code_cache_);
  A64ExceptionHandler::RegisterReservationTable(nullptr);
  exception_handler_.Uninstall();
  code_cache_.Shutdown();
  symbol_table_.Clear();
  emitter_.reset();
  host_to_guest_thunk_ = nullptr;
  guest_to_host_thunk_ = nullptr;
  resolve_function_thunk_ = nullptr;
  memory_ = nullptr;
  initialized_ = false;
}

A64CompileResult A64Backend::CompileHIR(hir::HIRModule& module, std::uint32_t guest_addr,
                                        std::string_view module_name) {
  A64CompileResult result{};
  result.guest_addr = guest_addr;

  if (!initialized_) {
    result.error = "A64Backend is not initialized";
    return result;
  }
  if (module.EntryBlock() == nullptr) {
    result.error = "HIRModule has no entry block";
    return result;
  }

  const auto t_start = std::chrono::steady_clock::now();
  const std::uint64_t expected_smc_gen =
      (tls_active_resolve.backend == this && tls_active_resolve.guest_addr == guest_addr)
          ? tls_active_resolve.smc_generation
          : code_cache_.smc_generation();

  const std::uint32_t guest_start =
      (module.GuestStartPc() != 0U && module.GuestStartPc() < guest_addr) ? module.GuestStartPc()
                                                                          : guest_addr;
  const std::uint64_t guest_end = std::min<std::uint64_t>(
      std::max<std::uint64_t>(static_cast<std::uint64_t>(guest_addr) + 4ULL, module.GuestEndPc()),
      0x1'0000'0000ULL);
  const auto guest_size = static_cast<std::uint32_t>(guest_end - guest_start);

  if (code_cache_.HasRangeBeenInvalidatedSince(guest_start, guest_size, expected_smc_gen)) {
    result.smc_invalidated = true;
    result.error = "Discarded stale compilation due to concurrent SMC invalidation";
    return result;
  }

  if (config_.run_hir_passes_if_needed && !module.HasRegisterAllocation()) {
    hir::CompilerOptions opts{};
    // Register canonical PPCContext virtual-low base offsets (r1 SP, r13 KPCR/TLS; never r2; C-5).
    opts.AddKnownVirtualLowContextOffset(static_cast<std::uint32_t>(ppc::OffsetOfGpr(1U)));
    opts.AddKnownVirtualLowContextOffset(static_cast<std::uint32_t>(ppc::OffsetOfGpr(13U)));
    const hir::PassRunResult pass_res = hir::PassManager::RunDefaultPipeline(module, opts);
    if (!pass_res.ok) {
      result.error = "HIR pass pipeline failed";
      return result;
    }
  }

  if (code_cache_.HasRangeBeenInvalidatedSince(guest_start, guest_size, expected_smc_gen)) {
    result.smc_invalidated = true;
    result.error = "Discarded stale compilation due to concurrent SMC invalidation";
    return result;
  }

  void* host_code = nullptr;
  std::size_t code_bytes = 0U;
  std::uint64_t block_hash = 0U;

  {
    std::unique_lock lock(compile_mutex_);
    // [P0-CPU-01]: Proactive cooperative safe-point Tier-1 cache epoch flush when write_offset_
    // crosses ~90% of code_pool_bytes (or a prior safe-point flush was deferred).
    if (code_cache_.IsHighWatermark() || tier1_flush_pending_.load(std::memory_order_acquire)) {
      bool claimed_safe_point = false;
      {
        std::unique_lock sp_lock(safe_point_mutex_);
        if (active_guest_exec_count_.load(std::memory_order_acquire) == 0U &&
            !tier1_flushing_in_progress_) {
          tier1_flushing_in_progress_ = true;
          claimed_safe_point = true;
        }
      }
      if (claimed_safe_point) {
        FlushTier1CodeCacheLocked();
        {
          std::unique_lock sp_lock(safe_point_mutex_);
          tier1_flushing_in_progress_ = false;
        }
        safe_point_cv_.notify_all();
      } else {
        tier1_flush_pending_.store(true, std::memory_order_release);
      }
    }

    const A64EmitOutput emitted = emitter_->EmitModule(module);
    if (!emitted.ok || emitted.words.empty()) {
      result.error = "A64Emitter failed to lower HIRModule";
      return result;
    }
    block_hash = ComputeBlockHash(guest_addr, emitted.words);
    host_code = code_cache_.CommitCode(emitted.words);
    if (host_code == nullptr) {
      // [P0-CPU-01]: CommitCode failed -> flush Tier-1 at safe point (rewinding to
      // stub_end_offset_) or rotate live onto a fresh bounded epoch slab if guest frames are
      // active on the stack, then retry compilation cleanly.
      bool claimed_safe_point = false;
      {
        std::unique_lock sp_lock(safe_point_mutex_);
        if (active_guest_exec_count_.load(std::memory_order_acquire) == 0U &&
            !tier1_flushing_in_progress_) {
          tier1_flushing_in_progress_ = true;
          claimed_safe_point = true;
        }
      }
      if (claimed_safe_point) {
        FlushTier1CodeCacheLocked();
        {
          std::unique_lock sp_lock(safe_point_mutex_);
          tier1_flushing_in_progress_ = false;
        }
        safe_point_cv_.notify_all();
      } else {
        if (RotateTier1CodeCacheLiveLocked()) {
          tier1_flush_pending_.store(true, std::memory_order_release);
        }
      }
      host_code = code_cache_.CommitCode(emitted.words);
      if (host_code == nullptr) {
        result.error = "A64CodeCache exhausted";
        return result;
      }
    }
    if (code_cache_.IsHighWatermark()) {
      tier1_flush_pending_.store(true, std::memory_order_release);
    }
    code_bytes = emitted.words.size() * sizeof(std::uint32_t);
  }

  // Atomically verify no SMC invalidation overlapped [guest_start, +guest_size) before publishing
  // (BUG-04 + range-precise .NET CF multi-threaded JIT coexistence).
  if (!code_cache_.TryRegisterGuestEntrySpan(guest_addr, guest_start, guest_size, host_code,
                                             expected_smc_gen, &memory_->shadow_page_table())) {
    result.smc_invalidated = true;
    result.error = "Discarded stale compilation due to concurrent SMC invalidation";
    return result;
  }

  if (tls_active_resolve.backend == this && tls_active_resolve.guest_addr == guest_addr) {
    tls_active_resolve.compiled_span_start = guest_start;
    tls_active_resolve.compiled_span_size = guest_size;
  }

  symbol_table_.Register(JitSymbolEntry{
      .host_pc_start = reinterpret_cast<std::uintptr_t>(host_code),
      .host_pc_end = reinterpret_cast<std::uintptr_t>(host_code) + code_bytes,
      .guest_addr = guest_addr,
      .guest_size = guest_size,
      .block_hash = block_hash,
      .module_name = std::string(module_name),
      .guest_span_start = guest_start,
  });

  const auto t_end = std::chrono::steady_clock::now();
  const auto elapsed_ns = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());

  stat_functions_compiled_.fetch_add(1U, std::memory_order_relaxed);
  stat_total_host_bytes_.fetch_add(code_bytes, std::memory_order_relaxed);
  stat_total_compile_time_ns_.fetch_add(elapsed_ns, std::memory_order_relaxed);

  result.ok = true;
  result.host_code = host_code;
  result.host_code_bytes = code_bytes;
  result.compile_time_us = static_cast<double>(elapsed_ns) / 1000.0;
  return result;
}

void A64Backend::RefreshActiveResolveSmcGeneration(std::uint32_t guest_addr) noexcept {
  if (tls_active_resolve.backend == this && tls_active_resolve.guest_addr == guest_addr) {
    tls_active_resolve.smc_generation = code_cache_.smc_generation();
    tls_active_resolve.compiled_span_start = 0U;
    tls_active_resolve.compiled_span_size = 0U;
  }
}

void* A64Backend::LookupOrCompile(std::uint32_t guest_addr) {
  if (!initialized_) {
    return nullptr;
  }
  if (void* existing = code_cache_.LookupCompiledEntry(guest_addr); existing != nullptr) {
    return existing;
  }
  ResolveCallback cb;
  {
    std::unique_lock lock(callback_mutex_);
    cb = resolve_callback_;
  }
  if (!cb) {
    return nullptr;
  }

  // Deduplicate concurrent cold misses on the same guest_addr so racing threads never leak
  // duplicate machine code into the non-evicting MAP_JIT pool (H-11), and snapshot
  // smc_generation() before releasing the lock so pre-SMC compiles are discarded & retried
  // cleanly (BUG-04).
  const std::thread::id self_tid = std::this_thread::get_id();
  bool claimed = false;
  std::uint64_t start_smc_gen = 0U;
  {
    std::unique_lock lock(resolve_inflight_mutex_);
    for (;;) {
      if (void* existing = code_cache_.LookupCompiledEntry(guest_addr); existing != nullptr) {
        return existing;
      }
      const auto it = in_flight_resolves_.find(guest_addr);
      if (it == in_flight_resolves_.end()) {
        in_flight_resolves_.emplace(guest_addr, self_tid);
        claimed = true;
        start_smc_gen = code_cache_.smc_generation();
        break;
      }
      if (it->second == self_tid) {
        // Same-thread recursive resolution: proceed without self-deadlocking.
        start_smc_gen = code_cache_.smc_generation();
        break;
      }
      resolve_inflight_cv_.wait(lock);
    }
  }

  struct InFlightRelease {
    A64Backend* self = nullptr;
    std::uint32_t addr = 0U;
    bool active = false;
    ~InFlightRelease() {
      if (active) {
        {
          std::unique_lock lock(self->resolve_inflight_mutex_);
          self->in_flight_resolves_.erase(addr);
        }
        self->resolve_inflight_cv_.notify_all();
      }
    }
  } release_guard{.self = this, .addr = guest_addr, .active = claimed};

  constexpr std::uint32_t k_max_smc_retries = 32U;
  for (std::uint32_t attempt = 0U; attempt < k_max_smc_retries; ++attempt) {
    if (void* existing = code_cache_.LookupCompiledEntry(guest_addr); existing != nullptr) {
      return existing;
    }
    stat_lazy_resolutions_.fetch_add(1U, std::memory_order_relaxed);
    void* compiled = nullptr;
    std::uint64_t effective_start_gen = start_smc_gen;
    std::uint32_t span_start = guest_addr;
    std::uint32_t span_size = 4U;
    {
      const ScopedActiveResolveContext active_scope(this, guest_addr, start_smc_gen);
      compiled = cb(guest_addr);
      effective_start_gen = tls_active_resolve.smc_generation;
      if (tls_active_resolve.compiled_span_size > 0U) {
        span_start = tls_active_resolve.compiled_span_start;
        span_size = tls_active_resolve.compiled_span_size;
      }
    }
    const std::uint64_t current_smc_gen = code_cache_.smc_generation();
    if (current_smc_gen == effective_start_gen) {
      return compiled;
    }
    if (compiled != nullptr) {
      if (void* live = code_cache_.LookupCompiledEntry(guest_addr); live != nullptr) {
        return live;
      }
      if (!code_cache_.HasRangeBeenInvalidatedSince(span_start, span_size, effective_start_gen)) {
        // A same-page non-overlapping SMC invalidation reset the 4 KiB page's indirection slots
        // after publication without touching [span_start, +span_size): re-publish atomically.
        const std::uint64_t repub_gen = code_cache_.smc_generation();
        if (!code_cache_.HasRangeBeenInvalidatedSince(span_start, span_size, effective_start_gen) &&
            code_cache_.TryRegisterGuestEntrySpan(guest_addr, span_start, span_size, compiled,
                                                  repub_gen, &memory_->shadow_page_table())) {
          return compiled;
        }
      }
    } else if (void* fresh = code_cache_.LookupCompiledEntry(guest_addr); fresh != nullptr) {
      return fresh;
    }
    start_smc_gen = code_cache_.smc_generation();
  }
  return code_cache_.LookupCompiledEntry(guest_addr);
}

void A64Backend::PopulateContextRuntimePointers(ppc::PPCContext* ctx) const noexcept {
  if (ctx == nullptr || memory_ == nullptr) {
    return;
  }
  if (ctx->virtual_membase == nullptr) {
    ctx->virtual_membase = memory_->virtual_membase();
  }
  if (ctx->physical_membase == nullptr) {
    ctx->physical_membase = memory_->physical_ram_backing_rw();
  }
  if (ctx->dirty_table_base == nullptr) {
    ctx->dirty_table_base = memory_->dirty_table_base();
  }
}

void A64Backend::EnterGuestExecution() noexcept {
  if (tls_guest_exec_depth == 0U) {
    std::unique_lock lock(safe_point_mutex_);
    safe_point_cv_.wait(lock, [this]() { return !tier1_flushing_in_progress_; });
    ++tls_guest_exec_depth;
    active_guest_exec_count_.fetch_add(1U, std::memory_order_acq_rel);
    return;
  }
  ++tls_guest_exec_depth;
  active_guest_exec_count_.fetch_add(1U, std::memory_order_acq_rel);
}

void A64Backend::LeaveGuestExecution() noexcept {
  bool trigger_flush = false;
  {
    std::unique_lock lock(safe_point_mutex_);
    if (tls_guest_exec_depth > 0U) {
      --tls_guest_exec_depth;
    }
    const std::uint32_t prev = active_guest_exec_count_.fetch_sub(1U, std::memory_order_acq_rel);
    if (prev == 1U && tier1_flush_pending_.load(std::memory_order_acquire) &&
        !tier1_flushing_in_progress_) {
      tier1_flushing_in_progress_ = true;
      trigger_flush = true;
    }
  }
  if (trigger_flush) {
    {
      std::unique_lock compile_lock(compile_mutex_);
      if (active_guest_exec_count_.load(std::memory_order_acquire) == 0U) {
        FlushTier1CodeCacheLocked();
      }
    }
    {
      std::unique_lock lock(safe_point_mutex_);
      tier1_flushing_in_progress_ = false;
    }
    safe_point_cv_.notify_all();
  }
}

void A64Backend::TryFlushPendingTier1AtSafePoint() noexcept {
  if (tls_guest_exec_depth != 0U || !tier1_flush_pending_.load(std::memory_order_acquire)) {
    return;
  }
  std::unique_lock compile_lock(compile_mutex_);
  if (!tier1_flush_pending_.load(std::memory_order_acquire)) {
    return;
  }
  bool claimed_safe_point = false;
  {
    std::unique_lock sp_lock(safe_point_mutex_);
    if (active_guest_exec_count_.load(std::memory_order_acquire) == 0U &&
        !tier1_flushing_in_progress_) {
      tier1_flushing_in_progress_ = true;
      claimed_safe_point = true;
    }
  }
  if (claimed_safe_point) {
    FlushTier1CodeCacheLocked();
    {
      std::unique_lock sp_lock(safe_point_mutex_);
      tier1_flushing_in_progress_ = false;
    }
    safe_point_cv_.notify_all();
  }
}

void A64Backend::FlushTier1CodeCacheLocked() noexcept {
  std::vector<std::pair<std::uintptr_t, std::uintptr_t>> flushed_ranges;
  memory::ShadowPageTable* shadow = (memory_ != nullptr) ? &memory_->shadow_page_table() : nullptr;
  (void)code_cache_.FlushTier1Epoch(shadow, &flushed_ranges);
  for (const auto& [r_begin, r_end] : flushed_ranges) {
    (void)symbol_table_.InvalidateHostRange(r_begin, r_end);
  }
  tier1_flush_pending_.store(false, std::memory_order_release);
}

bool A64Backend::RotateTier1CodeCacheLiveLocked() noexcept {
  std::vector<std::pair<std::uintptr_t, std::uintptr_t>> flushed_ranges;
  memory::ShadowPageTable* shadow = (memory_ != nullptr) ? &memory_->shadow_page_table() : nullptr;
  if (!code_cache_.RotateLiveTier1Epoch(shadow, &flushed_ranges)) {
    return false;
  }
  for (const auto& [r_begin, r_end] : flushed_ranges) {
    (void)symbol_table_.InvalidateHostRange(r_begin, r_end);
  }
  return true;
}

bool A64Backend::Execute(ppc::PPCContext* ctx, std::uint32_t guest_addr) {
  if (!initialized_ || ctx == nullptr || host_to_guest_thunk_ == nullptr) {
    return false;
  }
  TryFlushPendingTier1AtSafePoint();
  void* host_code = LookupOrCompile(guest_addr);
  if (host_code == nullptr) {
    return false;
  }
  PopulateContextRuntimePointers(ctx);
  struct ScopedGuestExecGuard {
    A64Backend* self;
    explicit ScopedGuestExecGuard(A64Backend* b) noexcept : self(b) { self->EnterGuestExecution(); }
    ~ScopedGuestExecGuard() noexcept { self->LeaveGuestExecution(); }
  } exec_guard(this);
  if (code_cache_.LookupCompiledEntry(guest_addr) == nullptr) {
    host_code = LookupOrCompile(guest_addr);
    if (host_code == nullptr) {
      return false;
    }
  }
  ScopedActiveGuestContext guard(ctx, memory_, &code_cache_, nullptr, this,
                                 &A64Backend::MmioRead32Trampoline,
                                 &A64Backend::MmioWrite32Trampoline);
  const std::uint64_t saved_host_fpsr = ReadHostFpsr();
  if ((saved_host_fpsr & k_arm64_fpsr_qc_bit) != 0ULL) {
    WriteHostFpsr(saved_host_fpsr & ~k_arm64_fpsr_qc_bit);
  }
  auto entry = reinterpret_cast<HostToGuestFn>(host_to_guest_thunk_);
  entry(ctx, host_code);
  RestoreHostFpsrAndFoldQc(ctx, saved_host_fpsr);
  return true;
}

bool A64Backend::ExecuteHostCode(ppc::PPCContext* ctx, void* host_code) {
  if (!initialized_ || ctx == nullptr || host_code == nullptr || host_to_guest_thunk_ == nullptr) {
    return false;
  }
  PopulateContextRuntimePointers(ctx);
  struct ScopedGuestExecGuard {
    A64Backend* self;
    explicit ScopedGuestExecGuard(A64Backend* b) noexcept : self(b) { self->EnterGuestExecution(); }
    ~ScopedGuestExecGuard() noexcept { self->LeaveGuestExecution(); }
  } exec_guard(this);
  ScopedActiveGuestContext guard(ctx, memory_, &code_cache_, nullptr, this,
                                 &A64Backend::MmioRead32Trampoline,
                                 &A64Backend::MmioWrite32Trampoline);
  const std::uint64_t saved_host_fpsr = ReadHostFpsr();
  if ((saved_host_fpsr & k_arm64_fpsr_qc_bit) != 0ULL) {
    WriteHostFpsr(saved_host_fpsr & ~k_arm64_fpsr_qc_bit);
  }
  auto entry = reinterpret_cast<HostToGuestFn>(host_to_guest_thunk_);
  entry(ctx, host_code);
  RestoreHostFpsrAndFoldQc(ctx, saved_host_fpsr);
  return true;
}

bool A64Backend::ExecuteGuarded(ppc::PPCContext* ctx, std::uint32_t guest_addr,
                                GuestFaultRecord* out_fault) {
  if (!initialized_ || ctx == nullptr) {
    return false;
  }
  TryFlushPendingTier1AtSafePoint();
  void* host_code = LookupOrCompile(guest_addr);
  if (host_code == nullptr) {
    return false;
  }

  PopulateContextRuntimePointers(ctx);
  // Save host FPCR, FPSR, and host_return_lr before sigsetjmp so abnormal siglongjmp fault unwind
  // never leaks guest FP or return-LR state into host C++ code (H-2 / BUG-03 / P2-PPC-09).
  const volatile std::uint64_t saved_host_fpcr = ppc::PPCFPSCR::ReadHostFpcr();
  const volatile std::uint64_t saved_host_fpsr = ReadHostFpsr();
  const volatile std::uint64_t saved_host_return_lr = ctx->host_return_lr;
  sigjmp_buf recovery_env{};
  ScopedActiveGuestContext guard(ctx, memory_, &code_cache_, &recovery_env, this,
                                 &A64Backend::MmioRead32Trampoline,
                                 &A64Backend::MmioWrite32Trampoline);

  EnterGuestExecution();
  if (code_cache_.LookupCompiledEntry(guest_addr) == nullptr) {
    host_code = LookupOrCompile(guest_addr);
    if (host_code == nullptr) {
      LeaveGuestExecution();
      return false;
    }
  }
  if (::sigsetjmp(recovery_env, 1) == 0) {
    const std::uint64_t saved_fpsr = saved_host_fpsr;
    if ((saved_fpsr & k_arm64_fpsr_qc_bit) != 0ULL) {
      WriteHostFpsr(saved_fpsr & ~k_arm64_fpsr_qc_bit);
    }
    auto entry = reinterpret_cast<HostToGuestFn>(host_to_guest_thunk_);
    entry(ctx, host_code);
    RestoreHostFpsrAndFoldQc(ctx, saved_fpsr);
    LeaveGuestExecution();
    if (out_fault != nullptr) {
      *out_fault = guard.LastFault();
    }
    return true;
  }

  const std::uint64_t saved_fpcr = saved_host_fpcr;
  const std::uint64_t saved_fpsr = saved_host_fpsr;
  RestoreHostFpsrAndFoldQc(ctx, saved_fpsr);
  LeaveGuestExecution();
  if (ppc::PPCFPSCR::ReadHostFpcr() != saved_fpcr) {
    ppc::PPCFPSCR::WriteHostFpcr(saved_fpcr);
  }
  ctx->host_return_lr = saved_host_return_lr;
  if (out_fault != nullptr) {
    *out_fault = guard.LastFault();
  }
  return false;
}

std::size_t A64Backend::InvalidateGuestRange(std::uint32_t guest_addr, std::uint32_t size) {
  if (!initialized_ || size == 0U) {
    return 0U;
  }
  const std::size_t invalidated =
      code_cache_.InvalidateGuestRange(guest_addr, size, &memory_->shadow_page_table());
  (void)symbol_table_.InvalidateGuestRange(guest_addr, size);
  stat_smc_invalidations_.fetch_add(1U, std::memory_order_relaxed);

  // Notify attached Tier-2 AOT loaders / managers outside the registry lock (BUG-04).
  if (smc_listeners_ != nullptr) {
    std::vector<SmcInvalidationListener> snapshot;
    {
      std::scoped_lock lock(smc_listeners_->mutex);
      snapshot.reserve(smc_listeners_->listeners.size());
      for (const auto& [_, listener] : smc_listeners_->listeners) {
        if (listener) {
          snapshot.push_back(listener);
        }
      }
    }
    for (const auto& listener : snapshot) {
      listener(guest_addr, size);
    }
  }
  return invalidated;
}

void A64Backend::SetResolveCallback(ResolveCallback callback) {
  std::unique_lock lock(callback_mutex_);
  resolve_callback_ = std::move(callback);
}

void A64Backend::SetExternCallHandler(ExternCallHandler handler) {
  std::unique_lock lock(callback_mutex_);
  if (!handler) {
    active_extern_handler_.store(nullptr, std::memory_order_release);
    return;
  }
  auto slot = std::make_unique<ExternHandlerSlot>(ExternHandlerSlot{std::move(handler)});
  const ExternHandlerSlot* ptr = slot.get();
  retired_extern_handlers_.push_back(std::move(slot));
  active_extern_handler_.store(ptr, std::memory_order_release);
}

void A64Backend::SetTrapHandler(TrapHandler handler) {
  std::unique_lock lock(callback_mutex_);
  trap_handler_ = std::move(handler);
}

A64Backend::SmcListenerHandle A64Backend::AddSmcInvalidationListener(
    SmcInvalidationListener listener) {
  if (!listener || smc_listeners_ == nullptr) {
    return 0U;
  }
  std::scoped_lock lock(smc_listeners_->mutex);
  const SmcListenerHandle handle = smc_listeners_->next_handle++;
  smc_listeners_->listeners.emplace(handle, std::move(listener));
  return handle;
}

void A64Backend::RemoveSmcInvalidationListener(SmcListenerHandle handle) {
  if (handle == 0U || smc_listeners_ == nullptr) {
    return;
  }
  std::scoped_lock lock(smc_listeners_->mutex);
  smc_listeners_->listeners.erase(handle);
}

A64Backend::SmcListenerGuard A64Backend::CreateSmcListenerGuard(SmcInvalidationListener listener) {
  const SmcListenerHandle handle = AddSmcInvalidationListener(std::move(listener));
  if (handle == 0U) {
    return {};
  }
  return {smc_listeners_, handle};
}

A64BackendStats A64Backend::stats() const noexcept {
  std::uint64_t total_extern_calls = 0U;
  for (const ExternCallStripe& stripe : stat_extern_call_stripes_) {
    total_extern_calls += stripe.count.load(std::memory_order_relaxed);
  }
  return A64BackendStats{
      .functions_compiled = stat_functions_compiled_.load(std::memory_order_relaxed),
      .total_host_bytes = stat_total_host_bytes_.load(std::memory_order_relaxed),
      .total_compile_time_ns = stat_total_compile_time_ns_.load(std::memory_order_relaxed),
      .smc_invalidations = stat_smc_invalidations_.load(std::memory_order_relaxed),
      .extern_calls = total_extern_calls,
      .lazy_resolutions = stat_lazy_resolutions_.load(std::memory_order_relaxed),
      .mmio_reads = stat_mmio_reads_.load(std::memory_order_relaxed),
      .mmio_writes = stat_mmio_writes_.load(std::memory_order_relaxed),
      .tier1_cache_flushes = code_cache_.flush_count(),
  };
}

// ============================================================================
// Static C-Callable Thunk Trampolines
// ============================================================================

void A64Backend::InitHostFpcrTrampoline(std::uint32_t ppc_fpscr) noexcept {
  ppc::PPCFPSCR::InitHost(ppc_fpscr);
}

void A64Backend::DispatchExternTrampoline(void* backend_ptr, ppc::PPCContext* ctx,
                                          std::uint64_t extern_symbol_id) noexcept {
  // [P2-PPC-09] Guest FPSR.QC folding (pre-call) and host FPSR.QC clearing (post-call) are handled
  // inline inside EmitGuestToHostThunk around FPCR transitions (skipping MRS FPSR completely when
  // sticky ctx->vscr.SAT is already 1).
  auto* backend = static_cast<A64Backend*>(backend_ptr);
  if (backend == nullptr) {
    return;
  }
  // [CPU-NEW-02] / [KRN-NEW-02]: Cooperative unwind at extern boundaries before acquiring locks.
  A64ExceptionHandler::CheckCooperativeTerminationUnwind();

  // Intercept internal PPC runtime control operations (H-1/BUG-05 FPCR/VSCR sync, P2-PPC-09 lazy
  // VSCR.SAT fold, & H-5 icbi SMC flush) without counting them as title extern calls or forwarding
  // to HLE callbacks.
  if (extern_symbol_id == ppc::ppc_internal_sync_fpcr_extern_id ||
      extern_symbol_id == ppc::ppc_internal_sync_vscr_extern_id ||
      extern_symbol_id == ppc::ppc_internal_fold_vscr_sat_extern_id) {
    // Tier-1 and Tier-2 lower all three IDs inline; keep defensive fallback if reached directly.
    return;
  }
  if (extern_symbol_id == ppc::ppc_internal_icbi_extern_id) {
    try {
      if (ctx != nullptr && backend->memory_ != nullptr) {
        const std::uint32_t aligned_ea = ctx->scratch_u32 & ~127U;
        // [CPU-NEW-02]: Always invalidate unconditionally (never gate on HasTranslatedCode()!) so
        // smc_generation_ increments even when another thread is cold-compiling that page!
        (void)backend->InvalidateGuestRange(aligned_ea, 128U);
      }
    } catch (...) {
      (void)std::fprintf(stderr, "[xello-a64] Exception during icbi SMC invalidation\n");
    }
    return;
  }

  // Shard extern-call counting across 16 cache-line-isolated stripes and dispatch through the
  // lock-free published ExternHandlerSlot so high-frequency HLE calls (e.g. KeTlsGetValue across
  // 6 concurrent Xbox 360 hardware threads) never contend on callback_mutex_ or a single counter.
  const auto ctx_bits = reinterpret_cast<std::uintptr_t>(ctx);
  const std::size_t stripe =
      ((((ctx_bits >> 7U) ^ (ctx_bits >> 11U) ^ (ctx_bits >> 15U)) * 0x9E3779B97F4A7C15ULL) >>
       60U) &
      (k_extern_call_stripes - 1U);
  backend->stat_extern_call_stripes_[stripe].count.fetch_add(1U, std::memory_order_relaxed);
  if (const ExternHandlerSlot* slot =
          backend->active_extern_handler_.load(std::memory_order_acquire);
      slot != nullptr) {
    try {
      slot->handler(ctx, extern_symbol_id);
    } catch (...) {
      (void)std::fprintf(stderr, "[xello-a64] Unhandled exception in extern call 0x%" PRIx64 "\n",
                         extern_symbol_id);
    }
  }

  // Re-check after HLE handler destructor scope exits in case the handler woke from a wait on
  // thread/title termination (`termination_requested = true`) without calling siglongjmp directly.
  A64ExceptionHandler::CheckCooperativeTerminationUnwind();
}

void* A64Backend::ResolveFunctionTrampoline(void* backend_ptr, ppc::PPCContext* /*ctx*/,
                                            std::uint32_t guest_addr) noexcept {
  // [P2-PPC-09] Guest FPSR.QC folding (pre-call) and host FPSR.QC clearing (post-call) are handled
  // inline inside EmitResolveFunctionThunk around FPCR transitions.
  auto* backend = static_cast<A64Backend*>(backend_ptr);
  if (backend == nullptr) {
    return nullptr;
  }
  try {
    return backend->LookupOrCompile(guest_addr);
  } catch (...) {
    (void)std::fprintf(stderr, "[xello-a64] Unhandled exception resolving guest 0x%08" PRIx32 "\n",
                       guest_addr);
    return nullptr;
  }
}

std::uint32_t A64Backend::MmioRead32Trampoline(void* backend_ptr,
                                               std::uint32_t guest_addr) noexcept {
  auto* backend = static_cast<A64Backend*>(backend_ptr);
  if (backend == nullptr || backend->memory_ == nullptr) {
    return 0U;
  }
  std::uint32_t value = 0U;
  if (backend->memory_->mmio_registry().Read32(guest_addr, &value)) {
    backend->stat_mmio_reads_.fetch_add(1U, std::memory_order_relaxed);
    return value;
  }
  // Unregistered address in 0x7Fxxxxxx (e.g. XMA2 0x7FEA1800 under NullAudioSystem): ONLY fall
  // back to guest RAM if all covered 4 KiB pages are readable in ShadowPageTable; never touch
  // unmapped VM_PROT_NONE pages from C++ host context.
  if (!IsGuestRange32Readable(backend->memory_, guest_addr)) {
    return 0U;
  }
  return backend->memory_->Read<std::uint32_t>(guest_addr);
}

void A64Backend::MmioWrite32Trampoline(void* backend_ptr, std::uint32_t guest_addr,
                                       std::uint32_t host_value) noexcept {
  auto* backend = static_cast<A64Backend*>(backend_ptr);
  if (backend == nullptr || backend->memory_ == nullptr) {
    return;
  }
  if (backend->memory_->mmio_registry().Write32(guest_addr, host_value)) {
    backend->stat_mmio_writes_.fetch_add(1U, std::memory_order_relaxed);
    return;
  }
  if (!IsGuestRange32Writable(backend->memory_, guest_addr)) {
    return;
  }
  backend->memory_->Write<std::uint32_t>(guest_addr, host_value);
}

void A64Backend::TrapDispatchTrampoline(void* backend_ptr, ppc::PPCContext* ctx,
                                        std::uint32_t trap_code) noexcept {
  auto* backend = static_cast<A64Backend*>(backend_ptr);
  if (backend == nullptr) {
    return;
  }
  try {
    TrapHandler handler;
    {
      std::unique_lock lock(backend->callback_mutex_);
      handler = backend->trap_handler_;
    }
    if (handler) {
      handler(ctx, trap_code);
    }
  } catch (...) {
    (void)std::fprintf(stderr, "[xello-a64] Unhandled exception in trap handler 0x%" PRIx32 "\n",
                       trap_code);
  }
}

}  // namespace xello::cpu::a64
