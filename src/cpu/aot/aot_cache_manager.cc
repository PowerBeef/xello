// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/cpu/aot/aot_cache_manager.h"

#include "xmetal/base/cvar.h"
#include "xmetal/base/logging.h"
#include "xmetal/base/threading.h"

#include <algorithm>
#include <cstdio>
#include <pthread/qos.h>
#include <ranges>

namespace xmetal::cpu::aot {

namespace {

constexpr std::string_view k_cvar_aot_enabled = "cpu.aot_enabled";
constexpr std::string_view k_cvar_aot_hot_threshold = "cpu.aot_hot_threshold";
constexpr std::string_view k_cvar_aot_cache_dir = "cpu.aot_cache_dir";

}  // namespace

void RegisterAotCVars() {
  auto& registry = base::CVarRegistry::Instance();
  if (!registry.Find(k_cvar_aot_enabled).has_value()) {
    (void)registry.Register<bool>(
        "cpu", "aot_enabled", true,
        "Enable Tier-2 Efficiency-core background persistent AOT cache (.xmaot).");
  }
  if (!registry.Find(k_cvar_aot_hot_threshold).has_value()) {
    (void)registry.Register<std::uint64_t>(
        "cpu", "aot_hot_threshold", default_aot_hot_threshold,
        "Function execution count threshold before queuing for Tier-2 AOT compilation.");
  }
  if (!registry.Find(k_cvar_aot_cache_dir).has_value()) {
    (void)registry.Register<std::string>(
        "cpu", "aot_cache_dir", std::string{},
        "Override directory for .xmaot persistent cache files (empty uses ~/Library/Caches).");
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
    (void)std::fputs("xmetal: unexpected exception during AotCacheManager::~AotCacheManager\n",
                     stderr);
  }
}

bool AotCacheManager::Initialize(a64::A64Backend* backend, const AotCacheConfig& config) {
  if (initialized_) {
    return true;
  }
  if (backend == nullptr || !backend->IsInitialized()) {
    XMETAL_LOG_ERROR(base::LogCategory::kJit,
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

  cpu_feature_mask_ = ComputeCpuFeatureMask(backend->features());
  profiler_.Reset();
  profiler_.SetHotThreshold(config_.hot_threshold);

  compiler_.SetOptions(config_.compile_options);
  warm_cache_loaded_.store(false, std::memory_order_relaxed);
  warm_loaded_count_.store(0U, std::memory_order_relaxed);
  bg_compiled_count_.store(0U, std::memory_order_relaxed);
  bg_failed_count_.store(0U, std::memory_order_relaxed);

  {
    std::scoped_lock lock(archive_mutex_);
    staged_functions_.clear();
    archive_dirty_ = false;
  }

  if (config_.enabled && config_.enable_background_worker) {
    {
      std::scoped_lock lock(queue_mutex_);
      stop_worker_ = false;
      worker_busy_ = false;
      compile_queue_.clear();
    }
    worker_qos_class_.store(QOS_CLASS_UNSPECIFIED, std::memory_order_relaxed);
    worker_thread_ = base::SpawnThread(base::ThreadRole::kBackgroundCompiler, "xmetal.aot.worker",
                                       [this]() { WorkerLoop(); });
  }

  initialized_ = true;
  return true;
}

void AotCacheManager::Shutdown() {
  if (!initialized_) {
    return;
  }

  if (worker_thread_.joinable()) {
    {
      std::scoped_lock lock(queue_mutex_);
      stop_worker_ = true;
    }
    queue_cv_.notify_all();
    worker_thread_.join();
  }

  if (config_.enabled && config_.auto_save_on_shutdown && !active_cache_path_.empty()) {
    bool should_flush = false;
    {
      std::scoped_lock lock(archive_mutex_);
      should_flush = archive_dirty_ && !staged_functions_.empty();
    }
    if (should_flush) {
      const AotFormatStatus st = FlushCacheToDisk();
      if (st != AotFormatStatus::kOk) {
        XMETAL_LOG_WARN(base::LogCategory::kJit,
                        "AotCacheManager::Shutdown flush to '{}' returned {}",
                        active_cache_path_.string(), AotFormatStatusName(st));
      }
    }
  }

  loader_.Unload();
  {
    std::scoped_lock lock(archive_mutex_);
    staged_functions_.clear();
    archive_dirty_ = false;
  }
  backend_ = nullptr;
  active_cache_path_.clear();
  initialized_ = false;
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
  if (!worker_thread_.joinable()) {
    // Synchronous fallback when background worker is disabled.
    const AotCompileResult compiled = CompileFunctionSync(
        candidate.guest_addr, candidate.guest_end_addr, candidate.indirect_sites);
    if (compiled.ok) {
      StageCompiledFunction(compiled.function);
      profiler_.MarkCompiled(candidate.guest_addr);
      bg_compiled_count_.fetch_add(1U, std::memory_order_relaxed);
      return true;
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
  if (!worker_thread_.joinable()) {
    return;
  }
  std::unique_lock lock(queue_mutex_);
  idle_cv_.wait(lock, [this]() { return compile_queue_.empty() && !worker_busy_; });
}

AotFormatStatus AotCacheManager::FlushCacheToDisk() {
  if (!initialized_ || active_cache_path_.empty()) {
    return AotFormatStatus::kIoError;
  }

  AotArchive archive{};
  archive.xex_sha256 = active_xex_sha256_;
  archive.cpu_feature_mask = cpu_feature_mask_;
  archive.abi_version = aot_abi_version;

  {
    std::scoped_lock lock(archive_mutex_);
    archive.functions.reserve(staged_functions_.size());
    for (const auto& [_, fn] : staged_functions_) {
      archive.functions.push_back(fn);
    }
  }

  std::ranges::sort(archive.functions, {}, &AotCompiledFunction::guest_addr);

  const AotFormatStatus st =
      WriteArchiveToFile(active_cache_path_, archive, config_.zstd_compression_level);
  if (st == AotFormatStatus::kOk) {
    std::scoped_lock lock(archive_mutex_);
    archive_dirty_ = false;
  }
  return st;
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
    for (auto it = staged_functions_.begin(); it != staged_functions_.end();) {
      bool touches = false;
      for (const std::uint32_t p : it->second.covered_guest_pages) {
        if (p >= first_page && p <= last_page) {
          touches = true;
          break;
        }
      }
      if (touches) {
        profiler_.ClearCompiledMark(it->first);
        it = staged_functions_.erase(it);
        archive_dirty_ = true;
      } else {
        ++it;
      }
    }
  }

  return invalidated;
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

void AotCacheManager::StageCompiledFunction(AotCompiledFunction fn) {
  if (fn.guest_addr == 0U || fn.code_words.empty()) {
    return;
  }
  std::scoped_lock lock(archive_mutex_);
  staged_functions_.insert_or_assign(fn.guest_addr, std::move(fn));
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
    HotFunctionCandidate job{};
    {
      std::unique_lock lock(queue_mutex_);
      queue_cv_.wait(lock, [this]() { return stop_worker_ || !compile_queue_.empty(); });
      if (stop_worker_ && compile_queue_.empty()) {
        return;
      }
      job = std::move(compile_queue_.front());
      compile_queue_.pop_front();
      worker_busy_ = true;
    }

    if (backend_ != nullptr && backend_->memory() != nullptr) {
      AotCompileResult res = worker_compiler.CompileGuestFunction(
          *backend_->memory(), job.guest_addr, job.guest_end_addr, job.indirect_sites);
      if (res.ok) {
        StageCompiledFunction(std::move(res.function));
        bg_compiled_count_.fetch_add(1U, std::memory_order_relaxed);
      } else {
        profiler_.ClearCompiledMark(job.guest_addr);
        bg_failed_count_.fetch_add(1U, std::memory_order_relaxed);
      }
    }

    {
      std::scoped_lock lock(queue_mutex_);
      worker_busy_ = false;
      if (compile_queue_.empty()) {
        idle_cv_.notify_all();
      }
    }
  }
}

}  // namespace xmetal::cpu::aot
