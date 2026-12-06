// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/aot/aot_compiler.h"
#include "xello/cpu/aot/aot_format.h"
#include "xello/cpu/aot/aot_loader.h"
#include "xello/cpu/aot/cfg_profiler.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <mutex>
#include <pthread/qos.h>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace xello::cpu::aot {

// Registers Tier-2 AOT CVars in base::CVarRegistry:
//   - cpu.aot_enabled (bool, default true)
//   - cpu.aot_hot_threshold (uint64, default 64)
//   - cpu.aot_cache_dir (string, default "" -> ~/Library/Caches/com.xello.emulator/aot)
//   - cpu.aot_worker_threads (uint64, default 2)
void RegisterAotCVars();

struct AotCacheConfig {
  bool enabled = true;
  bool enable_background_worker = true;
  bool enable_live_promotion = true;
  bool auto_save_on_shutdown = true;
  std::uint64_t hot_threshold = default_aot_hot_threshold;
  std::uint32_t worker_thread_count = 2U;
  std::filesystem::path cache_dir;  // Empty -> DefaultCacheDirectory().
  int zstd_compression_level = aot_default_zstd_level;
  std::size_t promotion_arena_bytes = 0U;  // 0 -> default 8 MiB chained MAP_JIT arenas.
  AotCompileOptions compile_options{};

  // Populates defaults and applies registered CVars (cpu.aot_*).
  [[nodiscard]] static AotCacheConfig FromCVars();
};

struct AotCacheStats {
  bool initialized = false;
  bool enabled = false;
  bool warm_cache_loaded = false;
  std::size_t warm_loaded_functions = 0U;
  std::size_t active_aot_functions = 0U;
  std::size_t background_compiled_functions = 0U;
  std::size_t background_compile_failures = 0U;
  std::uint64_t background_promotions = 0ULL;
  std::size_t pending_queue_depth = 0U;
  std::uint64_t warm_boot_wx_toggles = 0U;
  std::uint64_t gameplay_wx_toggles = 0U;
  std::uint64_t smc_invalidations = 0U;
  std::uint64_t smc_discarded_compiles = 0U;
  double warm_load_ms = 0.0;
  double max_lookup_us = 0.0;
  qos_class_t worker_qos_class = QOS_CLASS_UNSPECIFIED;
  std::filesystem::path active_cache_path;
};

// Top-level Tier-2 Persistent Background AOT Cache orchestrator.
// Coordinates lock-free CFG profiling, Efficiency-core (QOS_CLASS_UTILITY) Tier-2 compilation,
// content-addressed zstd .xlaot persistence, single-shot MAP_JIT warm-boot loading, and
// zero-W^X-toggle 4 KiB SMC invalidation.
class AotCacheManager {
 public:
  AotCacheManager() = default;
  ~AotCacheManager();

  AotCacheManager(const AotCacheManager&) = delete;
  AotCacheManager& operator=(const AotCacheManager&) = delete;
  AotCacheManager(AotCacheManager&&) = delete;
  AotCacheManager& operator=(AotCacheManager&&) = delete;

  [[nodiscard]] bool Initialize(a64::A64Backend* backend, const AotCacheConfig& config = {});
  // Live-safe deactivation during active gameplay (S7-CPU-05.1 / S7-RT-01): stops background
  // compiler workers, flushes staged functions, and unlinks AOT dispatch slots while retaining
  // mapped .xlaot MAP_JIT pages until Shutdown() (after all guest threads join).
  void DeactivateLiveSession();
  void Shutdown();

  [[nodiscard]] bool IsInitialized() const noexcept { return initialized_; }

  // Binds the active title's XEX2 SHA-256 and attempts single-shot MAP_JIT warm-boot load from
  // `<cache_dir>/<xex_sha256>_v<abi>_<cpu_mask>.xlaot`.
  [[nodiscard]] AotLoadResult TryLoadWarmCache(const std::array<std::uint8_t, 32>& xex_sha256);

  // Records a hot-path guest function entry (lock-free). Returns updated execution count.
  std::uint64_t RecordFunctionEntry(std::uint32_t guest_addr) noexcept;

  // Lock-free Tier-2 AOT host entry lookup (covers both warm-loaded .xlaot functions and live
  // QOS_CLASS_UTILITY background-promoted functions) while recording worst-case lookup latency.
  [[nodiscard]] void* LookupEntry(std::uint32_t guest_addr) const noexcept;

  [[nodiscard]] bool ContainsPromotedHostPc(std::uintptr_t host_pc) const noexcept;

  // Records a runtime-observed indirect bctr/blr jump target (lock-free fast path).
  void RecordIndirectTarget(std::uint32_t site_addr, std::uint32_t target_addr);

  // Registers XEX2 .pdata function bounds [start_addr, end_addr) for exact CFG discovery.
  void RegisterPdataFunctions(std::span<const PdataFunctionRange> ranges);

  // Collects up to `max_count` hot uncompiled functions from CfgProfiler and queues them onto
  // the background QOS_CLASS_UTILITY Efficiency-core compiler thread.
  std::size_t EnqueueHotFunctions(std::size_t max_count = 32U);

  // Queues an explicit candidate for background Efficiency-core compilation.
  bool EnqueueCandidate(HotFunctionCandidate candidate);

  // Blocks until all queued background compilation jobs have finished.
  void WaitForBackgroundIdle();

  // Atomically persists all cached (warm-loaded + newly Tier-2 compiled) functions into the
  // content-addressed .xlaot file on disk.
  [[nodiscard]] AotFormatStatus FlushCacheToDisk();

  // 4 KiB SMC invalidation: atomically clears affected AOT functions back to Tier-1 JIT without
  // toggling MAP_JIT permissions and clears their profiler compiled marks.
  std::size_t InvalidateGuestRange(std::uint32_t guest_addr, std::uint32_t size);

  // Synchronous compilation helper (useful for tooling and deterministic tests).
  [[nodiscard]] AotCompileResult CompileFunctionSync(
      std::uint32_t start_addr, std::uint32_t end_addr = 0U,
      std::span<const ObservedIndirectSite> indirect_sites = {});

  // Adds a pre-compiled Tier-2 function to the pending persistent archive.
  void StageCompiledFunction(AotCompiledFunction fn);

  // Atomically commits and publishes a batch of compiled Tier-2 functions into the active chained
  // MAP_JIT promotion arena (allocating a fresh arena bounded by g_guest_code_arenas when full)
  // and registers all entries atomically via TryRegisterGuestEntryBatch. Returns count promoted
  // (0 if SMC raced or promotion arena cap was reached).
  std::size_t PromoteCompiledBatch(std::span<const AotCompiledFunction> functions,
                                   std::uint64_t expected_smc_generation);

  // Accessors
  [[nodiscard]] CfgProfiler& profiler() noexcept { return profiler_; }
  [[nodiscard]] const CfgProfiler& profiler() const noexcept { return profiler_; }
  [[nodiscard]] AotCompiler& compiler() noexcept { return compiler_; }
  [[nodiscard]] const AotCompiler& compiler() const noexcept { return compiler_; }
  [[nodiscard]] AotLoader& loader() noexcept { return loader_; }
  [[nodiscard]] const AotLoader& loader() const noexcept { return loader_; }
  [[nodiscard]] const std::filesystem::path& active_cache_path() const noexcept {
    return active_cache_path_;
  }
  [[nodiscard]] std::size_t active_promotion_arena_count() const;
  [[nodiscard]] std::size_t retired_promotion_arena_count() const;
  [[nodiscard]] AotCacheStats Stats() const;

 private:
  struct PromotedFunctionInfo {
    std::uint32_t guest_addr = 0U;
    std::uint32_t guest_size = 0U;
    std::uint8_t* arena_base = nullptr;
    void* host_code = nullptr;
    std::size_t host_code_bytes = 0U;
    std::size_t word_offset = 0U;
    std::vector<std::uint32_t> covered_pages;
    bool active = true;
  };

  struct ActivePromotionArena {
    std::uint8_t* base = nullptr;
    std::size_t capacity = 0U;
    std::size_t write_words = 0U;
  };

  struct AtomicArenaRange {
    std::atomic<std::uintptr_t> begin{0U};
    std::atomic<std::uintptr_t> end{0U};
  };

  struct RetiredPromotionArena {
    std::uint8_t* base = nullptr;
    std::size_t size = 0U;
  };

  void WorkerLoop();
  void StopWorkerThreads(bool discard_pending);
  void InvalidateStagedSummaryDependentsLocked(std::uint32_t callee_addr);
  [[nodiscard]] ActivePromotionArena* AllocatePromotionArenaLocked(std::size_t min_bytes);
  std::size_t InvalidatePromotedRange(std::uint32_t guest_addr, std::uint32_t size);
  void RetirePromotionArena(bool reset_dispatch);
  void UnmapAllPromotionArenas();
  void RecordLookupLatencyNs(std::uint64_t elapsed_ns) const noexcept;

  bool initialized_ = false;
  AotCacheConfig config_{};
  a64::A64Backend* backend_ = nullptr;
  std::uint64_t cpu_feature_mask_ = 0ULL;
  std::array<std::uint8_t, 32> active_xex_sha256_{};
  std::filesystem::path active_cache_path_;

  CfgProfiler profiler_;
  AotCompiler compiler_;
  AotLoader loader_;

  // Background QOS_CLASS_UTILITY worker state.
  std::vector<std::thread> worker_threads_;
  mutable std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  std::condition_variable idle_cv_;
  bool stop_worker_ = false;
  std::size_t active_workers_ = 0U;
  std::deque<HotFunctionCandidate> compile_queue_;
  std::atomic<qos_class_t> worker_qos_class_{QOS_CLASS_UNSPECIFIED};

  // Persistent archive accumulator (warm-loaded + newly compiled Tier-2 functions).
  mutable std::mutex archive_mutex_;
  std::unordered_map<std::uint32_t, AotCompiledFunction> staged_functions_;
  std::uint64_t archive_revision_ = 0U;
  bool archive_dirty_ = false;
  a64::A64Backend::SmcListenerGuard smc_listener_guard_;

  // Chained lazy MAP_JIT arenas for zero-stall batched background promotion (never contends with
  // P/S-core Tier-1 A64CodeCache::emit_mutex_; bounded by A64ExceptionHandler::MaxGuestCodeArenas;
  // retired on DeactivateLiveSession and unmapped on Shutdown after all guest threads join).
  mutable std::mutex promotion_mutex_;
  std::vector<ActivePromotionArena> active_promo_arenas_;
  std::array<AtomicArenaRange, a64::A64ExceptionHandler::MaxGuestCodeArenas()>
      promo_arena_ranges_{};
  std::vector<RetiredPromotionArena> retired_promo_arenas_;
  std::unordered_map<std::uint32_t, PromotedFunctionInfo> promoted_functions_;
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> promoted_page_to_functions_;
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> promoted_direct_callers_;

  std::atomic<bool> warm_cache_loaded_{false};
  std::atomic<std::size_t> warm_loaded_count_{0U};
  std::atomic<std::size_t> active_promoted_count_{0U};
  std::atomic<std::size_t> bg_compiled_count_{0U};
  std::atomic<std::size_t> bg_failed_count_{0U};
  std::atomic<std::uint64_t> background_promotions_{0ULL};
  std::atomic<std::uint64_t> smc_promoted_invalidations_{0ULL};
  std::atomic<std::uint64_t> smc_discarded_compiles_{0U};
  mutable std::atomic<std::uint64_t> max_lookup_ns_{0ULL};
};

}  // namespace xello::cpu::aot
