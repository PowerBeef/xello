// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/aot/aot_cache_manager.h"

#include "xello/base/cvar.h"
#include "xello/base/logging.h"
#include "xello/base/threading.h"

#include <algorithm>
#include <cstdio>
#include <pthread/qos.h>
#include <queue>
#include <ranges>
#include <unordered_set>

namespace xello::cpu::aot {

namespace {

constexpr std::string_view k_cvar_aot_enabled = "cpu.aot_enabled";
constexpr std::string_view k_cvar_aot_hot_threshold = "cpu.aot_hot_threshold";
constexpr std::string_view k_cvar_aot_cache_dir = "cpu.aot_cache_dir";
constexpr std::string_view k_cvar_aot_worker_threads = "cpu.aot_worker_threads";

}  // namespace

void RegisterAotCVars() {
  a64::RegisterA64CVars();
  auto& registry = base::CVarRegistry::Instance();
  if (!registry.Find(k_cvar_aot_enabled).has_value()) {
    (void)registry.Register<bool>(
        "cpu", "aot_enabled", true,
        "Enable Tier-2 Efficiency-core background persistent AOT cache (.xlaot).");
  }
  if (!registry.Find(k_cvar_aot_hot_threshold).has_value()) {
    (void)registry.Register<std::uint64_t>(
        "cpu", "aot_hot_threshold", default_aot_hot_threshold,
        "Function execution count threshold before queuing for Tier-2 AOT compilation.");
  }
  if (!registry.Find(k_cvar_aot_cache_dir).has_value()) {
    (void)registry.Register<std::string>(
        "cpu", "aot_cache_dir", std::string{},
        "Override directory for .xlaot persistent cache files (empty uses ~/Library/Caches).");
  }
  if (!registry.Find(k_cvar_aot_worker_threads).has_value()) {
    (void)registry.Register<std::uint64_t>(
        "cpu", "aot_worker_threads", 2ULL,
        "Number of Efficiency-core background Tier-2 AOT compiler worker threads (1..8).");
  }
}

AotCacheConfig AotCacheConfig::FromCVars() {
  RegisterAotCVars();
  AotCacheConfig cfg{};
  auto& reg = base::CVarRegistry::Instance();
  if (const auto enabled = reg.Get<bool>(k_cvar_aot_enabled); enabled.has_value()) {
    cfg.enabled = *enabled;
  }
  if (const auto threshold = reg.Get<std::uint64_t>(k_cvar_aot_hot_threshold);
      threshold.has_value()) {
    cfg.hot_threshold = *threshold;
  }
  if (const auto workers = reg.Get<std::uint64_t>(k_cvar_aot_worker_threads); workers.has_value()) {
    cfg.worker_thread_count =
        static_cast<std::uint32_t>(std::clamp<std::uint64_t>(*workers, 1ULL, 8ULL));
  }
  if (const auto dir = reg.Get<std::string>(k_cvar_aot_cache_dir);
      dir.has_value() && !dir->empty()) {
    cfg.cache_dir = std::filesystem::path(*dir);
  }
  return cfg;
}

AotCacheManager::~AotCacheManager() {
  try {
    Shutdown();
  } catch (...) {
    (void)std::fputs("xello: unexpected exception during AotCacheManager::~AotCacheManager\n",
                     stderr);
  }
}

bool AotCacheManager::Initialize(a64::A64Backend* backend, const AotCacheConfig& config) {
  if (initialized_) {
    return true;
  }
  if (backend == nullptr || !backend->IsInitialized()) {
    XELLO_LOG_ERROR(base::LogCategory::kJit,
                    "AotCacheManager::Initialize requires an initialized A64Backend");
    return false;
  }

  RegisterAotCVars();

  backend_ = backend;
  config_ = config;
  if (config_.cache_dir.empty()) {
    config_.cache_dir = DefaultCacheDirectory();
  }
  config_.compile_options.guest_code_base = backend->code_cache().guest_code_base();
  config_.compile_options.guest_code_size = backend->code_cache().guest_code_size();
  config_.compile_options.fastmem_mmio_enabled = backend->memory() != nullptr &&
                                                 backend->memory()->IsFastmemMmioGuardActive() &&
                                                 a64::A64ExceptionHandler::IsInstalledProcessWide();

  cpu_feature_mask_ = ComputeCpuFeatureMask(backend->features());
  profiler_.Reset();
  profiler_.SetHotThreshold(config_.hot_threshold);

  compiler_.SetFeatures(backend->features());
  compiler_.SetOptions(config_.compile_options);
  warm_cache_loaded_.store(false, std::memory_order_relaxed);
  warm_loaded_count_.store(0U, std::memory_order_relaxed);
  bg_compiled_count_.store(0U, std::memory_order_relaxed);
  bg_failed_count_.store(0U, std::memory_order_relaxed);
  smc_discarded_compiles_.store(0U, std::memory_order_relaxed);

  {
    std::scoped_lock lock(archive_mutex_);
    staged_functions_.clear();
    archive_revision_ = 0U;
    archive_dirty_ = false;
  }

  // Subscribe to A64Backend SMC invalidations (including guest `icbi` via
  // ppc_internal_icbi_extern_id) so loaded Tier-2 blocks AND staged archive entries are
  // invalidated atomically alongside Tier-1 (BUG-04).
  smc_listener_guard_ = backend_->CreateSmcListenerGuard(
      [this](std::uint32_t addr, std::uint32_t sz) { (void)this->InvalidateGuestRange(addr, sz); });

  if (config_.enabled && config_.enable_background_worker) {
    {
      std::scoped_lock lock(queue_mutex_);
      stop_worker_ = false;
      active_workers_ = 0U;
      compile_queue_.clear();
    }
    worker_qos_class_.store(QOS_CLASS_UNSPECIFIED, std::memory_order_relaxed);
    const std::uint32_t count = std::clamp<std::uint32_t>(config_.worker_thread_count, 1U, 8U);
    worker_threads_.clear();
    worker_threads_.reserve(count);
    for (std::uint32_t i = 0U; i < count; ++i) {
      const std::string name =
          (count == 1U) ? "xello.aot.worker" : ("xello.aot.worker." + std::to_string(i));
      worker_threads_.push_back(base::SpawnThread(base::ThreadRole::kBackgroundCompiler, name,
                                                  [this]() { WorkerLoop(); }));
    }
  }

  initialized_ = true;
  return true;
}

void AotCacheManager::StopWorkerThreads(bool discard_pending) {
  if (!worker_threads_.empty()) {
    {
      std::scoped_lock lock(queue_mutex_);
      stop_worker_ = true;
      if (discard_pending) {
        compile_queue_.clear();
      }
    }
    queue_cv_.notify_all();
    for (std::thread& t : worker_threads_) {
      if (t.joinable()) {
        t.join();
      }
    }
    worker_threads_.clear();
  }
}

void AotCacheManager::DeactivateLiveSession() {
  if (!initialized_) {
    return;
  }

  smc_listener_guard_.Reset();
  StopWorkerThreads(/*discard_pending=*/true);

  if (config_.enabled && config_.auto_save_on_shutdown && !active_cache_path_.empty()) {
    bool should_flush = false;
    {
      std::scoped_lock lock(archive_mutex_);
      should_flush = archive_dirty_ && !staged_functions_.empty();
    }
    if (should_flush) {
      const AotFormatStatus st = FlushCacheToDisk();
      if (st != AotFormatStatus::kOk) {
        XELLO_LOG_WARN(base::LogCategory::kJit,
                       "AotCacheManager::DeactivateLiveSession flush to '{}' returned {}",
                       active_cache_path_.string(), AotFormatStatusName(st));
      }
    }
  }

  loader_.DeactivateDispatchOnly(backend_ != nullptr ? &backend_->code_cache() : nullptr);
  warm_cache_loaded_.store(false, std::memory_order_release);
  {
    std::scoped_lock lock(archive_mutex_);
    staged_functions_.clear();
    archive_dirty_ = false;
  }
  backend_ = nullptr;
  active_cache_path_.clear();
  initialized_ = false;
}

void AotCacheManager::Shutdown() {
  if (initialized_) {
    smc_listener_guard_.Reset();
    StopWorkerThreads(/*discard_pending=*/false);

    if (config_.enabled && config_.auto_save_on_shutdown && !active_cache_path_.empty()) {
      bool should_flush = false;
      {
        std::scoped_lock lock(archive_mutex_);
        should_flush = archive_dirty_ && !staged_functions_.empty();
      }
      if (should_flush) {
        const AotFormatStatus st = FlushCacheToDisk();
        if (st != AotFormatStatus::kOk) {
          XELLO_LOG_WARN(base::LogCategory::kJit,
                         "AotCacheManager::Shutdown flush to '{}' returned {}",
                         active_cache_path_.string(), AotFormatStatusName(st));
        }
      }
    }

    {
      std::scoped_lock lock(archive_mutex_);
      staged_functions_.clear();
      archive_dirty_ = false;
    }
    backend_ = nullptr;
    active_cache_path_.clear();
    initialized_ = false;
  }

  // Always reclaim both active and any live-retired MAP_JIT arenas on Shutdown (after guest
  // threads have joined — S7-CPU-05.1).
  loader_.Unload();
}

AotLoadResult AotCacheManager::TryLoadWarmCache(const std::array<std::uint8_t, 32>& xex_sha256) {
  AotLoadResult result{};
  if (!initialized_ || backend_ == nullptr) {
    result.error = "AotCacheManager is not initialized";
    return result;
  }

  active_xex_sha256_ = xex_sha256;
  active_cache_path_ =
      BuildCacheFilePath(config_.cache_dir, active_xex_sha256_, aot_abi_version, cpu_feature_mask_);

  if (!config_.enabled) {
    result.ok = false;
    result.format_status = AotFormatStatus::kNotFound;
    result.error = "Tier-2 AOT cache disabled via configuration";
    return result;
  }

  // Read & verify the archive so we can retain warm-loaded functions when merging newly
  // compiled functions on subsequent flushes.
  AotArchive archive{};
  const AotFormatStatus read_status = ReadArchiveFromFile(active_cache_path_, active_xex_sha256_,
                                                          cpu_feature_mask_, archive, true, true);
  if (read_status != AotFormatStatus::kOk) {
    result.ok = false;
    result.format_status = read_status;
    result.error = "Warm cache unavailable: " + std::string(AotFormatStatusName(read_status));
    return result;
  }

  const AotRuntimeSymbols symbols = AotRuntimeSymbols::FromBackend(*backend_);
  result = loader_.LoadArchive(archive, symbols, backend_->code_cache(),
                               &backend_->memory()->shadow_page_table(), &backend_->symbol_table());
  if (!result.ok) {
    return result;
  }

  warm_cache_loaded_.store(true, std::memory_order_release);
  warm_loaded_count_.store(result.loaded_function_count, std::memory_order_release);

  {
    std::scoped_lock lock(archive_mutex_);
    for (auto& fn : archive.functions) {
      profiler_.MarkCompiled(fn.guest_addr);
      staged_functions_.insert_or_assign(fn.guest_addr, std::move(fn));
    }
  }

  return result;
}

std::uint64_t AotCacheManager::RecordFunctionEntry(std::uint32_t guest_addr) noexcept {
  if (!initialized_ || !config_.enabled) {
    return 0ULL;
  }
  return profiler_.RecordFunctionEntry(guest_addr);
}

void AotCacheManager::RecordIndirectTarget(std::uint32_t site_addr, std::uint32_t target_addr) {
  if (!initialized_ || !config_.enabled) {
    return;
  }
  profiler_.RecordIndirectTarget(site_addr, target_addr);
}

void AotCacheManager::RegisterPdataFunctions(std::span<const PdataFunctionRange> ranges) {
  if (!initialized_) {
    return;
  }
  profiler_.RegisterPdataFunctions(ranges);
}

std::size_t AotCacheManager::EnqueueHotFunctions(std::size_t max_count) {
  if (!initialized_ || !config_.enabled) {
    return 0U;
  }
  std::vector<HotFunctionCandidate> candidates = profiler_.CollectHotCandidates(max_count);
  std::size_t enqueued = 0U;
  for (auto& candidate : candidates) {
    if (EnqueueCandidate(std::move(candidate))) {
      ++enqueued;
    }
  }
  return enqueued;
}

bool AotCacheManager::EnqueueCandidate(HotFunctionCandidate candidate) {
  if (!initialized_ || !config_.enabled || candidate.guest_addr == 0U) {
    return false;
  }
  if (worker_threads_.empty()) {
    // Synchronous fallback when background worker is disabled.
    const std::uint64_t smc_gen_before =
        backend_ != nullptr ? backend_->code_cache().smc_generation() : 0ULL;
    const AotCompileResult compiled = CompileFunctionSync(
        candidate.guest_addr, candidate.guest_end_addr, candidate.indirect_sites);
    if (compiled.ok) {
      bool staged = false;
      {
        std::scoped_lock lock(archive_mutex_);
        if (backend_ != nullptr && backend_->code_cache().smc_generation() == smc_gen_before) {
          const bool was_present = staged_functions_.contains(compiled.function.guest_addr);
          staged_functions_.insert_or_assign(compiled.function.guest_addr, compiled.function);
          if (was_present) {
            InvalidateStagedSummaryDependentsLocked(compiled.function.guest_addr);
          }
          ++archive_revision_;
          archive_dirty_ = true;
          staged = true;
        }
      }
      if (staged) {
        profiler_.MarkCompiled(candidate.guest_addr);
        bg_compiled_count_.fetch_add(1U, std::memory_order_relaxed);
        return true;
      }
      profiler_.ClearCompiledMark(candidate.guest_addr);
      smc_discarded_compiles_.fetch_add(1U, std::memory_order_relaxed);
      return false;
    }
    bg_failed_count_.fetch_add(1U, std::memory_order_relaxed);
    return false;
  }

  profiler_.MarkCompiled(candidate.guest_addr);
  {
    std::scoped_lock lock(queue_mutex_);
    compile_queue_.push_back(std::move(candidate));
  }
  queue_cv_.notify_one();
  return true;
}

void AotCacheManager::WaitForBackgroundIdle() {
  if (worker_threads_.empty()) {
    return;
  }
  std::unique_lock lock(queue_mutex_);
  idle_cv_.wait(lock, [this]() { return compile_queue_.empty() && active_workers_ == 0U; });
}

AotFormatStatus AotCacheManager::FlushCacheToDisk() {
  if (!initialized_ || active_cache_path_.empty()) {
    return AotFormatStatus::kIoError;
  }

  // Snapshot smc_generation() under archive_mutex_ before copying staged_functions_ and verify it
  // did not advance during disk I/O so an SMC-invalidated function can never be persisted (BUG-04).
  constexpr std::uint32_t k_max_flush_retries = 4U;
  AotFormatStatus last_status = AotFormatStatus::kIoError;
  for (std::uint32_t attempt = 0U; attempt < k_max_flush_retries; ++attempt) {
    AotArchive archive{};
    archive.xex_sha256 = active_xex_sha256_;
    archive.cpu_feature_mask = cpu_feature_mask_;
    archive.abi_version = aot_abi_version;

    std::uint64_t smc_gen_snapshot = 0ULL;
    std::uint64_t revision_snapshot = 0ULL;
    {
      std::scoped_lock lock(archive_mutex_);
      smc_gen_snapshot = backend_ != nullptr ? backend_->code_cache().smc_generation() : 0ULL;
      revision_snapshot = archive_revision_;
      archive.functions.reserve(staged_functions_.size());
      for (const auto& [_, fn] : staged_functions_) {
        archive.functions.push_back(fn);
      }
    }

    std::ranges::sort(archive.functions, {}, &AotCompiledFunction::guest_addr);

    if (backend_ != nullptr && backend_->code_cache().smc_generation() != smc_gen_snapshot) {
      continue;
    }

    last_status = WriteArchiveToFile(active_cache_path_, archive, config_.zstd_compression_level);
    if (last_status != AotFormatStatus::kOk) {
      return last_status;
    }

    bool raced_smc = false;
    {
      std::scoped_lock lock(archive_mutex_);
      if (backend_ != nullptr && backend_->code_cache().smc_generation() != smc_gen_snapshot) {
        archive_dirty_ = true;
        raced_smc = true;
      } else if (archive_revision_ == revision_snapshot) {
        archive_dirty_ = false;
      }
    }
    if (!raced_smc) {
      return AotFormatStatus::kOk;
    }
  }
  return last_status;
}

std::size_t AotCacheManager::InvalidateGuestRange(std::uint32_t guest_addr, std::uint32_t size) {
  if (!initialized_ || backend_ == nullptr || size == 0U) {
    return 0U;
  }

  const std::size_t invalidated = loader_.InvalidateGuestRange(
      guest_addr, size, backend_->code_cache(), &backend_->memory()->shadow_page_table(),
      &backend_->symbol_table());

  // Also evict invalidated functions from the staged persistent archive and allow re-profiling.
  const std::uint32_t first_page = guest_addr >> memory::guest_page_shift_4k;
  const std::uint64_t end_addr =
      std::min<std::uint64_t>(static_cast<std::uint64_t>(guest_addr) + size, 0x1'0000'0000ULL);
  const auto last_page =
      static_cast<std::uint32_t>((end_addr - 1ULL) >> memory::guest_page_shift_4k);

  {
    std::scoped_lock lock(archive_mutex_);

    // [S6-CPU-05]: Transitively evict both directly modified functions AND any staged callers
    // whose codegen baked an invalidated callee's AotContextSummary or direct AOT call edge!
    std::unordered_set<std::uint32_t> evicted_addrs;
    std::queue<std::uint32_t> worklist;
    std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> dependent_callers;

    for (const auto& [fn_addr, fn] : staged_functions_) {
      bool touches = (fn_addr >= guest_addr && static_cast<std::uint64_t>(fn_addr) < end_addr);
      if (!touches) {
        for (const std::uint32_t p : fn.covered_guest_pages) {
          if (p >= first_page && p <= last_page) {
            touches = true;
            break;
          }
        }
      }
      if (touches) {
        if (evicted_addrs.insert(fn_addr).second) {
          worklist.push(fn_addr);
        }
      }
      for (const std::uint32_t callee : fn.summary_callees) {
        if (callee != 0U && callee != fn_addr) {
          dependent_callers[callee].push_back(fn_addr);
        }
      }
      for (const AotRelocation& reloc : fn.relocations) {
        if (reloc.kind == AotRelocKind::kRelocDirectAotTarget) {
          const auto target = static_cast<std::uint32_t>(reloc.target);
          if (target != 0U && target != fn_addr) {
            dependent_callers[target].push_back(fn_addr);
          }
        }
      }
    }

    while (!worklist.empty()) {
      const std::uint32_t callee = worklist.front();
      worklist.pop();
      const auto dep_it = dependent_callers.find(callee);
      if (dep_it == dependent_callers.end()) {
        continue;
      }
      for (const std::uint32_t caller : dep_it->second) {
        if (evicted_addrs.insert(caller).second) {
          worklist.push(caller);
        }
      }
    }

    std::size_t evicted_staged = 0U;
    for (const std::uint32_t addr : evicted_addrs) {
      profiler_.ClearCompiledMark(addr);
      evicted_staged += staged_functions_.erase(addr);
      ++archive_revision_;
      archive_dirty_ = true;
    }
    return std::max(invalidated, evicted_staged);
  }
}

AotCompileResult AotCacheManager::CompileFunctionSync(
    std::uint32_t start_addr, std::uint32_t end_addr,
    std::span<const ObservedIndirectSite> indirect_sites) {
  if (!initialized_ || backend_ == nullptr || backend_->memory() == nullptr) {
    AotCompileResult failed{};
    failed.error = "AotCacheManager is not initialized";
    return failed;
  }
  return compiler_.CompileGuestFunction(*backend_->memory(), start_addr, end_addr, indirect_sites);
}

void AotCacheManager::InvalidateStagedSummaryDependentsLocked(std::uint32_t callee_addr) {
  // [S7-CPU-05.2]: When a callee is re-staged, transitively evict any OTHER staged caller whose
  // codegen baked the stale callee's AotContextSummary (`summary_callees`) so it recompiles
  // cleanly rather than persisting mismatched cross-call clobber assumptions into `.xlaot`.
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> rev_summary_edges;
  for (const auto& [fn_addr, fn] : staged_functions_) {
    for (const std::uint32_t sc : fn.summary_callees) {
      if (sc != 0U && sc != fn_addr) {
        rev_summary_edges[sc].push_back(fn_addr);
      }
    }
  }
  std::unordered_set<std::uint32_t> to_evict;
  std::queue<std::uint32_t> worklist;
  worklist.push(callee_addr);
  while (!worklist.empty()) {
    const std::uint32_t cur = worklist.front();
    worklist.pop();
    const auto it = rev_summary_edges.find(cur);
    if (it == rev_summary_edges.end()) {
      continue;
    }
    for (const std::uint32_t caller : it->second) {
      if (caller != callee_addr && to_evict.insert(caller).second) {
        worklist.push(caller);
      }
    }
  }
  for (const std::uint32_t caller : to_evict) {
    profiler_.ClearCompiledMark(caller);
    staged_functions_.erase(caller);
  }
}

void AotCacheManager::StageCompiledFunction(AotCompiledFunction fn) {
  if (fn.guest_addr == 0U || fn.code_words.empty()) {
    return;
  }
  std::scoped_lock lock(archive_mutex_);
  const std::uint32_t addr = fn.guest_addr;
  const bool was_present = staged_functions_.contains(addr);
  staged_functions_.insert_or_assign(addr, std::move(fn));
  if (was_present) {
    InvalidateStagedSummaryDependentsLocked(addr);
  }
  ++archive_revision_;
  archive_dirty_ = true;
}

AotCacheStats AotCacheManager::Stats() const {
  AotCacheStats stats{};
  stats.initialized = initialized_;
  stats.enabled = config_.enabled;
  stats.warm_cache_loaded = warm_cache_loaded_.load(std::memory_order_acquire);
  stats.warm_loaded_functions = warm_loaded_count_.load(std::memory_order_acquire);
  stats.active_aot_functions = loader_.active_function_count();
  stats.background_compiled_functions = bg_compiled_count_.load(std::memory_order_relaxed);
  stats.background_compile_failures = bg_failed_count_.load(std::memory_order_relaxed);
  stats.warm_boot_wx_toggles = loader_.warm_boot_wx_toggles();
  stats.gameplay_wx_toggles = loader_.gameplay_wx_toggles();
  stats.smc_invalidations = loader_.smc_invalidations();
  stats.smc_discarded_compiles = smc_discarded_compiles_.load(std::memory_order_relaxed);
  stats.warm_load_ms = loader_.last_warm_load_ms();
  stats.worker_qos_class = worker_qos_class_.load(std::memory_order_acquire);
  stats.active_cache_path = active_cache_path_;

  {
    std::scoped_lock lock(queue_mutex_);
    stats.pending_queue_depth = compile_queue_.size();
  }
  return stats;
}

void AotCacheManager::WorkerLoop() {
  // Enforce Apple Silicon Efficiency-core scheduling (QOS_CLASS_UTILITY) so background Tier-2
  // compilation never contends with guest threads on Super/Performance cores.
  (void)::pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
  worker_qos_class_.store(base::GetCurrentThreadQosClass(), std::memory_order_release);

  AotCompiler worker_compiler(backend_->features(), config_.compile_options);

  for (;;) {
    std::vector<HotFunctionCandidate> batch_jobs;
    std::uint64_t smc_gen_before = 0ULL;
    {
      std::unique_lock lock(queue_mutex_);
      queue_cv_.wait(lock, [this]() { return stop_worker_ || !compile_queue_.empty(); });
      if (stop_worker_ && compile_queue_.empty()) {
        return;
      }
      constexpr std::size_t k_max_batch = 32U;
      while (!compile_queue_.empty() && batch_jobs.size() < k_max_batch) {
        batch_jobs.push_back(std::move(compile_queue_.front()));
        compile_queue_.pop_front();
      }
      ++active_workers_;
      // Snapshot smc_generation() before releasing queue_mutex_ so any SMC invalidation during
      // background compilation discards the stale pre-SMC Tier-2 image (BUG-04).
      smc_gen_before = backend_ != nullptr ? backend_->code_cache().smc_generation() : 0ULL;
    }

    if (backend_ != nullptr && backend_->memory() != nullptr && !batch_jobs.empty()) {
      std::vector<AotCompileResult> results;
      if (batch_jobs.size() == 1U) {
        results.push_back(worker_compiler.CompileGuestFunction(
            *backend_->memory(), batch_jobs[0].guest_addr, batch_jobs[0].guest_end_addr,
            batch_jobs[0].indirect_sites));
      } else {
        // CPU-OPT-8: Compile queued hot functions as an interprocedural batch so cross-call
        // Xbox 360 ABI summaries eliminate redundant PPCContext flushes & reloads!
        std::vector<AotBatchFunctionInput> inputs;
        inputs.reserve(batch_jobs.size());
        for (const auto& j : batch_jobs) {
          inputs.push_back(AotBatchFunctionInput{
              .start_addr = j.guest_addr,
              .end_addr = j.guest_end_addr,
              .indirect_sites = j.indirect_sites,
          });
        }
        results = std::move(
            worker_compiler.CompileGuestFunctionBatch(*backend_->memory(), inputs).results);
      }

      for (std::size_t i = 0U; i < batch_jobs.size(); ++i) {
        auto& res = results[i];
        const auto& job = batch_jobs[i];
        if (res.ok) {
          bool staged = false;
          {
            std::scoped_lock lock(archive_mutex_);
            if (backend_->code_cache().smc_generation() == smc_gen_before) {
              const std::uint32_t addr = res.function.guest_addr;
              const bool was_present = staged_functions_.contains(addr);
              staged_functions_.insert_or_assign(addr, std::move(res.function));
              if (was_present) {
                InvalidateStagedSummaryDependentsLocked(addr);
              }
              ++archive_revision_;
              archive_dirty_ = true;
              staged = true;
            }
          }
          if (staged) {
            bg_compiled_count_.fetch_add(1U, std::memory_order_relaxed);
          } else {
            profiler_.ClearCompiledMark(job.guest_addr);
            smc_discarded_compiles_.fetch_add(1U, std::memory_order_relaxed);
          }
        } else {
          profiler_.ClearCompiledMark(job.guest_addr);
          bg_failed_count_.fetch_add(1U, std::memory_order_relaxed);
        }
      }
    }

    {
      std::scoped_lock lock(queue_mutex_);
      --active_workers_;
      if (compile_queue_.empty() && active_workers_ == 0U) {
        idle_cv_.notify_all();
      }
    }
  }
}

}  // namespace xello::cpu::aot
