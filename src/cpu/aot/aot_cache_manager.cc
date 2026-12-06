// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/aot/aot_cache_manager.h"

#include "xello/base/bit_ops.h"
#include "xello/base/cvar.h"
#include "xello/base/logging.h"
#include "xello/base/threading.h"
#include "xello/cpu/a64/a64_exception_handler.h"
#include "xello/cpu/a64/jit_code_writer.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <pthread/qos.h>
#include <queue>
#include <ranges>
#include <sys/mman.h>
#include <unordered_set>

namespace xello::cpu::aot {

namespace {

constexpr std::string_view k_cvar_aot_enabled = "cpu.aot_enabled";
constexpr std::string_view k_cvar_aot_hot_threshold = "cpu.aot_hot_threshold";
constexpr std::string_view k_cvar_aot_cache_dir = "cpu.aot_cache_dir";
constexpr std::string_view k_cvar_aot_worker_threads = "cpu.aot_worker_threads";

constexpr std::uint32_t k_arm64_bti_jc = 0xD50324DFU;
constexpr std::uint32_t k_arm64_nop = 0xD503201FU;
constexpr std::size_t k_veneer_words = 8U;  // 32 bytes (16-byte aligned).
constexpr std::size_t k_promotion_arena_bytes = 8ULL * 1024ULL * 1024ULL;  // 8 MiB lazy MAP_JIT.

void PatchPromoMov64(std::uint32_t* words, std::uint8_t reg_idx, std::uint64_t value) noexcept {
  const std::uint32_t rd = static_cast<std::uint32_t>(reg_idx) & 0x1FU;
  const auto imm0 = static_cast<std::uint32_t>((value >> 0U) & 0xFFFFU);
  const auto imm1 = static_cast<std::uint32_t>((value >> 16U) & 0xFFFFU);
  const auto imm2 = static_cast<std::uint32_t>((value >> 32U) & 0xFFFFU);
  const auto imm3 = static_cast<std::uint32_t>((value >> 48U) & 0xFFFFU);
  words[0] = 0xD2800000U | (imm0 << 5U) | rd;  // MOVZ Xd, #imm0, LSL #0
  words[1] = 0xF2A00000U | (imm1 << 5U) | rd;  // MOVK Xd, #imm1, LSL #16
  words[2] = 0xF2C00000U | (imm2 << 5U) | rd;  // MOVK Xd, #imm2, LSL #32
  words[3] = 0xF2E00000U | (imm3 << 5U) | rd;  // MOVK Xd, #imm3, LSL #48
}

void EmitPromoResolveVeneer(std::uint32_t* words, std::uint32_t target_guest_addr,
                            std::uintptr_t resolve_thunk_addr) noexcept {
  const std::uint32_t lo16 = target_guest_addr & 0xFFFFU;
  const std::uint32_t hi16 = (target_guest_addr >> 16U) & 0xFFFFU;
  words[0] = k_arm64_bti_jc;
  words[1] = 0x52800000U | (lo16 << 5U) | 16U;  // MOVZ W16, #lo16
  words[2] = 0x72A00000U | (hi16 << 5U) | 16U;  // MOVK W16, #hi16, LSL #16
  PatchPromoMov64(words + 3U, 17U, static_cast<std::uint64_t>(resolve_thunk_addr));
  words[7] = 0xD61F0000U | (17U << 5U);  // BR X17 (tail into ResolveFunctionThunk)
}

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
  active_promoted_count_.store(0U, std::memory_order_relaxed);
  bg_compiled_count_.store(0U, std::memory_order_relaxed);
  bg_failed_count_.store(0U, std::memory_order_relaxed);
  background_promotions_.store(0ULL, std::memory_order_relaxed);
  smc_promoted_invalidations_.store(0ULL, std::memory_order_relaxed);
  smc_discarded_compiles_.store(0U, std::memory_order_relaxed);
  max_lookup_ns_.store(0ULL, std::memory_order_relaxed);

  {
    std::scoped_lock lock(archive_mutex_);
    staged_functions_.clear();
    archive_revision_ = 0U;
    archive_dirty_ = false;
  }
  {
    std::scoped_lock lock(promotion_mutex_);
    promoted_functions_.clear();
    promoted_page_to_functions_.clear();
    promoted_direct_callers_.clear();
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

  RetirePromotionArena(/*reset_dispatch=*/true);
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

    RetirePromotionArena(/*reset_dispatch=*/true);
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
  UnmapAllPromotionArenas();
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

  RetirePromotionArena(/*reset_dispatch=*/true);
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

void AotCacheManager::RecordLookupLatencyNs(std::uint64_t elapsed_ns) const noexcept {
  std::uint64_t prev = max_lookup_ns_.load(std::memory_order_relaxed);
  while (elapsed_ns > prev &&
         !max_lookup_ns_.compare_exchange_weak(prev, elapsed_ns, std::memory_order_relaxed,
                                               std::memory_order_relaxed)) {
  }
}

std::uint64_t AotCacheManager::RecordFunctionEntry(std::uint32_t guest_addr) noexcept {
  if (!initialized_ || !config_.enabled) {
    return 0ULL;
  }
  const auto t0 = std::chrono::steady_clock::now();
  const std::uint64_t count = profiler_.RecordFunctionEntry(guest_addr);
  const auto elapsed_ns = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0)
          .count());
  RecordLookupLatencyNs(elapsed_ns);
  return count;
}

bool AotCacheManager::ContainsPromotedHostPc(std::uintptr_t host_pc) const noexcept {
  if (host_pc == 0U) {
    return false;
  }
  for (const AtomicArenaRange& slot : promo_arena_ranges_) {
    const std::uintptr_t base = slot.begin.load(std::memory_order_acquire);
    if (base == 0U) {
      continue;
    }
    const std::uintptr_t end = slot.end.load(std::memory_order_acquire);
    if (host_pc >= base && host_pc < end) {
      return true;
    }
  }
  return false;
}

void* AotCacheManager::LookupEntry(std::uint32_t guest_addr) const noexcept {
  if (!initialized_ || !config_.enabled || backend_ == nullptr || guest_addr == 0U) {
    return nullptr;
  }
  const auto t0 = std::chrono::steady_clock::now();
  void* const host_ptr = backend_->code_cache().LookupCompiledEntry(guest_addr);
  void* aot_ptr = nullptr;
  if (host_ptr != nullptr) {
    const auto host_pc = reinterpret_cast<std::uintptr_t>(host_ptr);
    if (ContainsPromotedHostPc(host_pc) || loader_.ContainsHostPc(host_pc)) {
      aot_ptr = host_ptr;
    }
  }
  const auto elapsed_ns = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0)
          .count());
  RecordLookupLatencyNs(elapsed_ns);
  return aot_ptr;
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

  const std::size_t invalidated_warm = loader_.InvalidateGuestRange(
      guest_addr, size, backend_->code_cache(), &backend_->memory()->shadow_page_table(),
      &backend_->symbol_table());
  const std::size_t invalidated_promoted = InvalidatePromotedRange(guest_addr, size);
  const std::size_t invalidated_live = std::max(invalidated_warm, invalidated_promoted);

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
    return std::max(invalidated_live, evicted_staged);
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

std::size_t AotCacheManager::active_promotion_arena_count() const {
  std::scoped_lock lock(promotion_mutex_);
  return active_promo_arenas_.size();
}

std::size_t AotCacheManager::retired_promotion_arena_count() const {
  std::scoped_lock lock(promotion_mutex_);
  return retired_promo_arenas_.size();
}

AotCacheManager::ActivePromotionArena* AotCacheManager::AllocatePromotionArenaLocked(
    std::size_t min_bytes) {
  if (active_promo_arenas_.size() >= promo_arena_ranges_.size()) {
    return nullptr;
  }
  const std::size_t default_bytes = (config_.promotion_arena_bytes > 0U)
                                        ? config_.promotion_arena_bytes
                                        : k_promotion_arena_bytes;
  if (min_bytes > a64::max_jit_pool_bytes) {
    return nullptr;
  }
  const std::size_t requested =
      std::min(std::max(default_bytes, min_bytes), a64::max_jit_pool_bytes);
  const std::size_t aligned_bytes =
      base::AlignUp(std::max<std::size_t>(requested, memory::host_page_size_16k),
                    static_cast<std::size_t>(memory::host_page_size_16k));

  void* mapped = ::mmap(nullptr, aligned_bytes, PROT_READ | PROT_WRITE | PROT_EXEC,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
  if (mapped == MAP_FAILED) {
    XELLO_LOG_WARN(base::LogCategory::kJit,
                   "AotCacheManager: mmap(MAP_JIT, {} bytes) failed for live promotion arena",
                   aligned_bytes);
    return nullptr;
  }

  // Strictly bounded by A64ExceptionHandler's global g_guest_code_arenas cap!
  if (!a64::A64ExceptionHandler::RegisterGuestCodeArena(mapped, aligned_bytes)) {
    ::munmap(mapped, aligned_bytes);
    XELLO_LOG_WARN(base::LogCategory::kJit,
                   "AotCacheManager: g_guest_code_arenas cap reached; cannot chain another "
                   "promotion arena (active={})",
                   active_promo_arenas_.size());
    return nullptr;
  }

  auto* const arena_ptr = static_cast<std::uint8_t*>(mapped);
  const auto arena_begin = reinterpret_cast<std::uintptr_t>(arena_ptr);
  bool published_range = false;
  for (AtomicArenaRange& slot : promo_arena_ranges_) {
    if (slot.begin.load(std::memory_order_relaxed) == 0U) {
      slot.end.store(arena_begin + aligned_bytes, std::memory_order_release);
      slot.begin.store(arena_begin, std::memory_order_release);
      published_range = true;
      break;
    }
  }
  if (!published_range) {
    a64::A64ExceptionHandler::UnregisterGuestCodeArena(mapped);
    ::munmap(mapped, aligned_bytes);
    return nullptr;
  }

  active_promo_arenas_.push_back(ActivePromotionArena{
      .base = arena_ptr,
      .capacity = aligned_bytes,
      .write_words = 0U,
  });
  return &active_promo_arenas_.back();
}

std::size_t AotCacheManager::PromoteCompiledBatch(std::span<const AotCompiledFunction> functions,
                                                  std::uint64_t expected_smc_generation) {
  if (functions.empty() || backend_ == nullptr || !config_.enable_live_promotion ||
      !a64::JitCodeWriter::IsSupported()) {
    return 0U;
  }
  if (backend_->code_cache().smc_generation() != expected_smc_generation) {
    return 0U;
  }

  // Deduplicate by guest_addr within the batch (last occurrence wins).
  std::vector<const AotCompiledFunction*> unique_fns;
  unique_fns.reserve(functions.size());
  {
    std::unordered_map<std::uint32_t, std::size_t> seen_idx;
    seen_idx.reserve(functions.size());
    for (const AotCompiledFunction& fn : functions) {
      if (fn.guest_addr == 0U || fn.code_words.empty()) {
        continue;
      }
      if (const auto it = seen_idx.find(fn.guest_addr); it != seen_idx.end()) {
        unique_fns[it->second] = &fn;
      } else {
        seen_idx.emplace(fn.guest_addr, unique_fns.size());
        unique_fns.push_back(&fn);
      }
    }
  }
  if (unique_fns.empty()) {
    return 0U;
  }

  const AotRuntimeSymbols symbols = AotRuntimeSymbols::FromBackend(*backend_);

  std::uint8_t* arena_base = nullptr;
  std::size_t batch_word_start = 0U;
  std::size_t total_words = 0U;
  std::unordered_map<std::uint32_t, std::size_t> batch_word_offsets;
  std::unordered_map<std::uint32_t, std::size_t> existing_promo_offsets;
  std::unordered_map<std::uint32_t, std::size_t> veneer_word_offsets;

  auto try_layout_in_arena = [&](ActivePromotionArena& arena) -> bool {
    batch_word_offsets.clear();
    existing_promo_offsets.clear();
    veneer_word_offsets.clear();

    const std::size_t max_arena_words = arena.capacity / sizeof(std::uint32_t);
    const std::size_t start_word = base::AlignUp(arena.write_words, std::size_t{4});
    if (start_word >= max_arena_words) {
      return false;
    }

    batch_word_offsets.reserve(unique_fns.size());
    std::size_t cursor_words = start_word;
    for (const AotCompiledFunction* fn : unique_fns) {
      const std::size_t aligned_words = base::AlignUp(fn->code_words.size(), std::size_t{4});
      if (aligned_words > max_arena_words - cursor_words) {
        return false;
      }
      batch_word_offsets.emplace(fn->guest_addr, cursor_words);
      cursor_words += aligned_words;
    }

    for (const AotCompiledFunction* fn : unique_fns) {
      for (const AotRelocation& reloc : fn->relocations) {
        if (reloc.kind != AotRelocKind::kRelocDirectAotTarget) {
          continue;
        }
        const auto target_addr = static_cast<std::uint32_t>(reloc.target);
        if (batch_word_offsets.contains(target_addr) || veneer_word_offsets.contains(target_addr) ||
            existing_promo_offsets.contains(target_addr)) {
          continue;
        }
        // Only direct-branch to already-promoted functions residing in the SAME MAP_JIT arena
        // (guarantees +/-128 MiB ARM64 BL/B reach; cross-arena targets use resolve veneers).
        if (const auto pit = promoted_functions_.find(target_addr);
            pit != promoted_functions_.end() && pit->second.active &&
            pit->second.arena_base == arena.base) {
          existing_promo_offsets.emplace(target_addr, pit->second.word_offset);
          continue;
        }
        if (k_veneer_words > max_arena_words - cursor_words) {
          return false;
        }
        veneer_word_offsets.emplace(target_addr, cursor_words);
        cursor_words += k_veneer_words;
      }
    }

    if (cursor_words <= start_word) {
      return false;
    }
    batch_word_start = start_word;
    total_words = cursor_words - start_word;
    arena.write_words = cursor_words;
    arena_base = arena.base;
    return true;
  };

  {
    std::scoped_lock lock(promotion_mutex_);
    // Compute minimum fresh-arena capacity needed if chaining a new arena.
    std::size_t worst_case_words = 0U;
    std::unordered_set<std::uint32_t> batch_addrs;
    std::unordered_set<std::uint32_t> external_targets;
    for (const AotCompiledFunction* fn : unique_fns) {
      batch_addrs.insert(fn->guest_addr);
      worst_case_words += base::AlignUp(fn->code_words.size(), std::size_t{4});
    }
    for (const AotCompiledFunction* fn : unique_fns) {
      for (const AotRelocation& reloc : fn->relocations) {
        if (reloc.kind == AotRelocKind::kRelocDirectAotTarget) {
          const auto target_addr = static_cast<std::uint32_t>(reloc.target);
          if (!batch_addrs.contains(target_addr)) {
            external_targets.insert(target_addr);
          }
        }
      }
    }
    worst_case_words += external_targets.size() * k_veneer_words;
    const std::size_t min_fresh_bytes = worst_case_words * sizeof(std::uint32_t);

    if (active_promo_arenas_.empty()) {
      if (AllocatePromotionArenaLocked(min_fresh_bytes) == nullptr) {
        return 0U;
      }
    }

    if (!try_layout_in_arena(active_promo_arenas_.back())) {
      // [P0-CPU-01]: Active promotion arena is full -> chain a fresh MAP_JIT promotion arena
      // (bounded by g_guest_code_arenas cap) instead of silently halting Tier-2 promotion forever!
      ActivePromotionArena* chained = AllocatePromotionArenaLocked(min_fresh_bytes);
      if (chained == nullptr || !try_layout_in_arena(*chained)) {
        return 0U;
      }
    }
  }

  // Stage and relocate the entire batch in plain heap RAM with ZERO locks held!
  std::vector<std::uint32_t> batch_words(total_words, k_arm64_nop);
  std::vector<std::pair<std::uint32_t, std::uint32_t>> batch_caller_edges;

  for (const AotCompiledFunction* fn : unique_fns) {
    const std::size_t fn_arena_word = batch_word_offsets.at(fn->guest_addr);
    const std::size_t fn_local_word = fn_arena_word - batch_word_start;
    std::memcpy(batch_words.data() + fn_local_word, fn->code_words.data(),
                fn->code_words.size() * sizeof(std::uint32_t));

    for (const std::uint32_t summary_callee : fn->summary_callees) {
      if (summary_callee != 0U && summary_callee != fn->guest_addr) {
        batch_caller_edges.emplace_back(summary_callee, fn->guest_addr);
      }
    }

    for (const AotRelocation& reloc : fn->relocations) {
      if (reloc.kind == AotRelocKind::kRelocDirectAotTarget) {
        if (reloc.code_word_offset >= fn->code_words.size()) {
          return 0U;
        }
        const auto target_guest = static_cast<std::uint32_t>(reloc.target);
        std::size_t target_arena_word = 0U;
        if (const auto bit = batch_word_offsets.find(target_guest);
            bit != batch_word_offsets.end()) {
          target_arena_word = bit->second;
          if (target_guest != fn->guest_addr) {
            batch_caller_edges.emplace_back(target_guest, fn->guest_addr);
          }
        } else if (const auto eit = existing_promo_offsets.find(target_guest);
                   eit != existing_promo_offsets.end()) {
          target_arena_word = eit->second;
          if (target_guest != fn->guest_addr) {
            batch_caller_edges.emplace_back(target_guest, fn->guest_addr);
          }
        } else {
          target_arena_word = veneer_word_offsets.at(target_guest);
        }
        const std::size_t site_arena_word = fn_arena_word + reloc.code_word_offset;
        const std::int64_t delta = static_cast<std::int64_t>(target_arena_word) -
                                   static_cast<std::int64_t>(site_arena_word);
        constexpr std::int64_t k_max_rel26_words = 33554432LL;  // +/- 2^25 words (+/- 128 MiB)
        if (delta < -k_max_rel26_words || delta >= k_max_rel26_words) {
          return 0U;
        }
        const std::uint32_t opcode = (reloc.reg_index != 0U) ? 0x14000000U : 0x94000000U;
        batch_words[fn_local_word + reloc.code_word_offset] =
            opcode | (static_cast<std::uint32_t>(delta) & 0x03FFFFFFU);
      } else {
        if (fn->code_words.size() < 4U || reloc.code_word_offset > fn->code_words.size() - 4U ||
            reloc.reg_index >= 31U || reloc.reg_index == 18U) {
          return 0U;
        }
        std::uintptr_t target_ptr = 0U;
        if (reloc.kind == AotRelocKind::kRelocCallExtern) {
          target_ptr = reinterpret_cast<std::uintptr_t>(symbols.guest_to_host_thunk);
        } else if (reloc.kind == AotRelocKind::kRelocResolveThunk) {
          target_ptr = reinterpret_cast<std::uintptr_t>(symbols.resolve_function_thunk);
        } else {
          if (reloc.target >= static_cast<std::uint64_t>(AotHelperId::kCount)) {
            return 0U;
          }
          target_ptr = symbols.ResolveHelper(static_cast<AotHelperId>(reloc.target));
        }
        PatchPromoMov64(batch_words.data() + fn_local_word + reloc.code_word_offset,
                        reloc.reg_index, static_cast<std::uint64_t>(target_ptr));
      }
    }
  }

  const auto resolve_thunk_addr = reinterpret_cast<std::uintptr_t>(symbols.resolve_function_thunk);
  for (const auto& [target_guest, veneer_arena_word] : veneer_word_offsets) {
    EmitPromoResolveVeneer(batch_words.data() + (veneer_arena_word - batch_word_start),
                           target_guest, resolve_thunk_addr);
  }

  // Binary safety gate: audit EVERY relocated ARM64 instruction before MAP_JIT commit.
  if (!a64::AuditArm64Instructions(batch_words).IsClean()) {
    return 0U;
  }

  // Single batched MAP_JIT commit + single coalesced sys_icache_invalidate on QOS_CLASS_UTILITY!
  void* const batch_dst = arena_base + (batch_word_start * sizeof(std::uint32_t));
  const std::size_t batch_bytes = total_words * sizeof(std::uint32_t);
  const std::array<a64::JitCodeWriter::WriteSpan, 1> spans = {{
      {.dst = batch_dst, .src = batch_words.data(), .bytes = batch_bytes},
  }};
  if (!a64::JitCodeWriter::WriteSpans(spans, /*flush_icache=*/true, batch_dst, batch_bytes)) {
    return 0U;
  }

  // [P0-AOT-02]: Publish the ENTIRE promoted batch atomically under a single
  // A64CodeCache::page_map_mutex_ acquisition via TryRegisterGuestEntryBatch so a concurrent
  // `icbi` can NEVER leave fn[0] live with a direct BL/B into an unregistered stale fn[k]!
  std::size_t promoted_count = 0U;
  {
    std::scoped_lock lock(promotion_mutex_);
    const bool arena_still_active = std::ranges::any_of(
        active_promo_arenas_,
        [arena_base](const ActivePromotionArena& a) noexcept { return a.base == arena_base; });
    if (!arena_still_active || backend_ == nullptr) {
      return 0U;
    }

    // Verify any existing promoted target we direct-branched into is STILL active in this arena!
    for (const auto& [target_addr, _] : existing_promo_offsets) {
      const auto pit = promoted_functions_.find(target_addr);
      if (pit == promoted_functions_.end() || !pit->second.active ||
          pit->second.arena_base != arena_base) {
        return 0U;
      }
    }

    memory::ShadowPageTable* shadow_table =
        backend_->memory() != nullptr ? &backend_->memory()->shadow_page_table() : nullptr;

    std::vector<a64::A64CodeCache::GuestEntryRegistration> batch_regs;
    batch_regs.reserve(unique_fns.size());
    for (const AotCompiledFunction* fn : unique_fns) {
      const std::size_t fn_arena_word = batch_word_offsets.at(fn->guest_addr);
      void* const fn_host_code = arena_base + (fn_arena_word * sizeof(std::uint32_t));
      const std::uint32_t eff_guest_size = fn->guest_size > 0U ? fn->guest_size : 4U;
      batch_regs.push_back(a64::A64CodeCache::GuestEntryRegistration{
          .guest_addr = fn->guest_addr,
          .span_start = fn->guest_addr,
          .span_size = eff_guest_size,
          .host_code = fn_host_code,
          .extra_covered_pages = fn->covered_guest_pages,
      });
    }

    // All-or-nothing atomic publication into indirection table + ShadowPageTable!
    if (!backend_->code_cache().TryRegisterGuestEntryBatch(batch_regs, expected_smc_generation,
                                                           shadow_table)) {
      return 0U;
    }

    for (const auto& [callee, caller] : batch_caller_edges) {
      promoted_direct_callers_[callee].push_back(caller);
    }

    for (const AotCompiledFunction* fn : unique_fns) {
      const std::size_t fn_arena_word = batch_word_offsets.at(fn->guest_addr);
      void* const fn_host_code = arena_base + (fn_arena_word * sizeof(std::uint32_t));
      const std::size_t fn_code_bytes = fn->code_words.size() * sizeof(std::uint32_t);
      const std::uint32_t eff_guest_size = fn->guest_size > 0U ? fn->guest_size : 4U;

      std::vector<std::uint32_t> pages = fn->covered_guest_pages;
      const std::uint32_t first_page = fn->guest_addr >> memory::guest_page_shift_4k;
      const std::uint64_t end_addr = std::min<std::uint64_t>(
          static_cast<std::uint64_t>(fn->guest_addr) + static_cast<std::uint64_t>(eff_guest_size),
          0x1'0000'0000ULL);
      const auto last_page =
          static_cast<std::uint32_t>((end_addr - 1ULL) >> memory::guest_page_shift_4k);
      for (std::uint32_t p = first_page; p <= last_page; ++p) {
        pages.push_back(p);
      }
      std::ranges::sort(pages);
      const auto [u_first, u_last] = std::ranges::unique(pages);
      pages.erase(u_first, u_last);

      for (const std::uint32_t p : pages) {
        promoted_page_to_functions_[p].push_back(fn->guest_addr);
        if (shadow_table != nullptr) {
          shadow_table->MarkTranslatedCode(p << memory::guest_page_shift_4k,
                                           memory::guest_page_size_4k);
        }
      }

      bool replaced_active = false;
      if (const auto prev_it = promoted_functions_.find(fn->guest_addr);
          prev_it != promoted_functions_.end() && prev_it->second.active) {
        replaced_active = true;
      }
      promoted_functions_.insert_or_assign(fn->guest_addr, PromotedFunctionInfo{
                                                               .guest_addr = fn->guest_addr,
                                                               .guest_size = eff_guest_size,
                                                               .arena_base = arena_base,
                                                               .host_code = fn_host_code,
                                                               .host_code_bytes = fn_code_bytes,
                                                               .word_offset = fn_arena_word,
                                                               .covered_pages = std::move(pages),
                                                               .active = true,
                                                           });
      if (!replaced_active) {
        active_promoted_count_.fetch_add(1U, std::memory_order_relaxed);
      }

      backend_->symbol_table().Register(a64::JitSymbolEntry{
          .host_pc_start = reinterpret_cast<std::uintptr_t>(fn_host_code),
          .host_pc_end = reinterpret_cast<std::uintptr_t>(fn_host_code) + fn_code_bytes,
          .guest_addr = fn->guest_addr,
          .guest_size = eff_guest_size,
          .block_hash = fn->block_hash,
          .module_name = "aot_promoted",
      });
      ++promoted_count;
    }
  }

  if (promoted_count > 0U) {
    background_promotions_.fetch_add(promoted_count, std::memory_order_relaxed);
  }
  return promoted_count;
}

std::size_t AotCacheManager::InvalidatePromotedRange(std::uint32_t guest_addr, std::uint32_t size) {
  if (size == 0U || backend_ == nullptr) {
    return 0U;
  }

  const std::uint32_t first_page = guest_addr >> memory::guest_page_shift_4k;
  const std::uint64_t end_addr =
      std::min<std::uint64_t>(static_cast<std::uint64_t>(guest_addr) + size, 0x1'0000'0000ULL);
  const auto last_page =
      static_cast<std::uint32_t>((end_addr - 1ULL) >> memory::guest_page_shift_4k);

  std::scoped_lock lock(promotion_mutex_);
  if (active_promo_arenas_.empty()) {
    return 0U;
  }

  std::unordered_set<std::uint32_t> affected_addrs;
  std::queue<std::uint32_t> worklist;

  for (std::uint32_t p = first_page; p <= last_page; ++p) {
    const auto it = promoted_page_to_functions_.find(p);
    if (it == promoted_page_to_functions_.end()) {
      continue;
    }
    for (const std::uint32_t fn_addr : it->second) {
      if (affected_addrs.insert(fn_addr).second) {
        worklist.push(fn_addr);
      }
    }
    promoted_page_to_functions_.erase(it);
  }

  while (!worklist.empty()) {
    const std::uint32_t callee = worklist.front();
    worklist.pop();
    const auto cit = promoted_direct_callers_.find(callee);
    if (cit == promoted_direct_callers_.end()) {
      continue;
    }
    for (const std::uint32_t caller : cit->second) {
      if (affected_addrs.insert(caller).second) {
        worklist.push(caller);
      }
    }
    promoted_direct_callers_.erase(cit);
  }

  std::size_t invalidated_count = 0U;
  memory::ShadowPageTable* shadow_table =
      backend_->memory() != nullptr ? &backend_->memory()->shadow_page_table() : nullptr;

  for (const std::uint32_t fn_addr : affected_addrs) {
    const auto fit = promoted_functions_.find(fn_addr);
    if (fit == promoted_functions_.end() || !fit->second.active) {
      continue;
    }
    fit->second.active = false;
    ++invalidated_count;
    active_promoted_count_.fetch_sub(1U, std::memory_order_relaxed);

    if (fit->second.host_code != nullptr && fit->second.host_code_bytes > 0U) {
      const auto fn_begin = reinterpret_cast<std::uintptr_t>(fit->second.host_code);
      const auto fn_end = fn_begin + fit->second.host_code_bytes;
      (void)backend_->code_cache().ResetHostRangeToResolve(fn_begin, fn_end);
    }
    (void)backend_->symbol_table().InvalidateGuestRange(fn_addr, fit->second.guest_size);
  }

  if (shadow_table != nullptr && invalidated_count > 0U) {
    const std::uint32_t aligned_base = first_page << memory::guest_page_shift_4k;
    const std::uint32_t aligned_size = (last_page - first_page + 1U) << memory::guest_page_shift_4k;
    shadow_table->ClearTranslatedCode(aligned_base, aligned_size);
  }

  if (invalidated_count > 0U) {
    smc_promoted_invalidations_.fetch_add(invalidated_count, std::memory_order_relaxed);
  }
  return invalidated_count;
}

void AotCacheManager::RetirePromotionArena(bool reset_dispatch) {
  std::vector<RetiredPromotionArena> newly_retired;
  {
    std::scoped_lock lock(promotion_mutex_);
    promoted_functions_.clear();
    promoted_page_to_functions_.clear();
    promoted_direct_callers_.clear();
    active_promoted_count_.store(0U, std::memory_order_relaxed);
    for (AtomicArenaRange& slot : promo_arena_ranges_) {
      slot.begin.store(0U, std::memory_order_release);
      slot.end.store(0U, std::memory_order_release);
    }
    newly_retired.reserve(active_promo_arenas_.size());
    for (const ActivePromotionArena& active : active_promo_arenas_) {
      if (active.base != nullptr && active.capacity > 0U) {
        retired_promo_arenas_.push_back(
            RetiredPromotionArena{.base = active.base, .size = active.capacity});
        newly_retired.push_back(
            RetiredPromotionArena{.base = active.base, .size = active.capacity});
      }
    }
    active_promo_arenas_.clear();
  }
  if (reset_dispatch && backend_ != nullptr && backend_->code_cache().IsInitialized()) {
    for (const RetiredPromotionArena& retired : newly_retired) {
      const auto host_begin = reinterpret_cast<std::uintptr_t>(retired.base);
      const auto host_end = host_begin + retired.size;
      (void)backend_->code_cache().ResetHostRangeToResolve(host_begin, host_end);
    }
  }
}

void AotCacheManager::UnmapAllPromotionArenas() {
  std::vector<ActivePromotionArena> active_to_unmap;
  std::vector<RetiredPromotionArena> retired_to_unmap;
  {
    std::scoped_lock lock(promotion_mutex_);
    promoted_functions_.clear();
    promoted_page_to_functions_.clear();
    promoted_direct_callers_.clear();
    active_promoted_count_.store(0U, std::memory_order_relaxed);
    for (AtomicArenaRange& slot : promo_arena_ranges_) {
      slot.begin.store(0U, std::memory_order_release);
      slot.end.store(0U, std::memory_order_release);
    }
    active_to_unmap.swap(active_promo_arenas_);
    retired_to_unmap.swap(retired_promo_arenas_);
  }
  for (const ActivePromotionArena& active : active_to_unmap) {
    if (active.base != nullptr && active.capacity > 0U) {
      a64::A64ExceptionHandler::UnregisterGuestCodeArena(active.base);
      ::munmap(active.base, active.capacity);
    }
  }
  for (const RetiredPromotionArena& retired : retired_to_unmap) {
    if (retired.base != nullptr && retired.size > 0U) {
      a64::A64ExceptionHandler::UnregisterGuestCodeArena(retired.base);
      ::munmap(retired.base, retired.size);
    }
  }
}

AotCacheStats AotCacheManager::Stats() const {
  AotCacheStats stats{};
  stats.initialized = initialized_;
  stats.enabled = config_.enabled;
  stats.warm_cache_loaded = warm_cache_loaded_.load(std::memory_order_acquire);
  stats.warm_loaded_functions = warm_loaded_count_.load(std::memory_order_acquire);
  stats.active_aot_functions =
      loader_.active_function_count() + active_promoted_count_.load(std::memory_order_relaxed);
  stats.background_compiled_functions = bg_compiled_count_.load(std::memory_order_relaxed);
  stats.background_compile_failures = bg_failed_count_.load(std::memory_order_relaxed);
  stats.background_promotions = background_promotions_.load(std::memory_order_relaxed);
  stats.warm_boot_wx_toggles = loader_.warm_boot_wx_toggles();
  stats.gameplay_wx_toggles = loader_.gameplay_wx_toggles();
  stats.smc_invalidations =
      loader_.smc_invalidations() + smc_promoted_invalidations_.load(std::memory_order_relaxed);
  stats.smc_discarded_compiles = smc_discarded_compiles_.load(std::memory_order_relaxed);
  stats.warm_load_ms = loader_.last_warm_load_ms();
  stats.max_lookup_us =
      static_cast<double>(max_lookup_ns_.load(std::memory_order_relaxed)) * 1.0e-3;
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

      std::vector<AotCompiledFunction> compiled_batch;
      compiled_batch.reserve(batch_jobs.size());
      for (std::size_t i = 0U; i < batch_jobs.size(); ++i) {
        auto& res = results[i];
        const auto& job = batch_jobs[i];
        if (res.ok) {
          compiled_batch.push_back(std::move(res.function));
        } else {
          profiler_.ClearCompiledMark(job.guest_addr);
          bg_failed_count_.fetch_add(1U, std::memory_order_relaxed);
        }
      }

      if (!compiled_batch.empty()) {
        // 1. Live-promote the entire compiled batch into the dedicated MAP_JIT promotion arena in
        //    ONE JitCodeWriter::WriteSpans transaction on QOS_CLASS_UTILITY (zero P-core stall).
        (void)PromoteCompiledBatch(compiled_batch, smc_gen_before);

        // 2. Stage unrelocated functions into the persistent .xlaot archive in ONE archive_mutex_
        //    critical section (re-verifying smc_generation == smc_gen_before).
        bool staged = false;
        {
          std::scoped_lock lock(archive_mutex_);
          if (backend_->code_cache().smc_generation() == smc_gen_before) {
            for (auto& fn : compiled_batch) {
              const std::uint32_t addr = fn.guest_addr;
              const bool was_present = staged_functions_.contains(addr);
              staged_functions_.insert_or_assign(addr, std::move(fn));
              if (was_present) {
                InvalidateStagedSummaryDependentsLocked(addr);
              }
            }
            ++archive_revision_;
            archive_dirty_ = true;
            staged = true;
          }
        }
        if (staged) {
          bg_compiled_count_.fetch_add(compiled_batch.size(), std::memory_order_relaxed);
        } else {
          for (const auto& fn : compiled_batch) {
            profiler_.ClearCompiledMark(fn.guest_addr);
          }
          smc_discarded_compiles_.fetch_add(compiled_batch.size(), std::memory_order_relaxed);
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
