// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <functional>
#include <pthread/qos.h>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace xello::base {

enum class PerfTier : std::uint8_t {
  kUnknown = 0,
  kSuper = 1,
  kPerformance = 2,
  kEfficiency = 3,
};

struct PerfLevelInfo {
  std::uint32_t level_index = 0;
  std::string name;
  PerfTier tier = PerfTier::kUnknown;
  std::uint32_t physical_cpu_count = 0;
  std::uint32_t logical_cpu_count = 0;
  std::uint32_t l1i_cache_bytes = 0;
  std::uint32_t l1d_cache_bytes = 0;
  std::uint32_t l2_cache_bytes = 0;
};

// Adaptive guest spin-yield and spinlock backoff policy tuned to Apple Silicon core topology
// (e.g., 4P M3/M4 Apple9 vs 2S+4P+6E M6 vs >=10P Pro/Max/Ultra) so tight guest spin loops never
// starve active rendering, VBlank, or real-time audio threads.
struct GuestSpinBackoffPolicy {
  std::uint32_t spinlock_pause_iters = 16U;
  std::uint32_t fast_yield_quanta = 8U;
  std::uint32_t tier2_streak = 32U;
  std::uint32_t tier3_streak = 128U;
  std::uint32_t tier1_sleep_us = 50U;
  std::uint32_t tier2_sleep_us = 125U;
  std::uint32_t tier3_sleep_us = 250U;
  std::uint64_t streak_window_ns = 500'000ULL;

  [[nodiscard]] constexpr bool operator==(const GuestSpinBackoffPolicy&) const noexcept = default;
};

struct CoreTopology {
  std::uint32_t perf_level_count = 0;
  std::uint32_t total_physical_cpus = 0;
  std::uint32_t total_logical_cpus = 0;
  std::uint32_t super_cores = 0;
  std::uint32_t performance_cores = 0;
  std::uint32_t efficiency_cores = 0;
  std::uint32_t cache_line_bytes = 0;
  std::uint32_t page_size_bytes = 0;
  std::vector<PerfLevelInfo> levels;

  [[nodiscard]] std::uint32_t HighPerformanceCoreCount() const noexcept {
    return super_cores + performance_cores;
  }

  [[nodiscard]] bool IsThreeTier() const noexcept {
    return perf_level_count >= 3U && super_cores > 0U;
  }

  [[nodiscard]] std::uint32_t RecommendedBackgroundCompilerThreads() const noexcept;
  [[nodiscard]] std::uint32_t RecommendedBackgroundIoThreads() const noexcept;
  [[nodiscard]] GuestSpinBackoffPolicy RecommendedGuestSpinBackoff() const noexcept;
};

enum class ThreadRole : std::uint8_t {
  kGuestCpu = 0,
  kGpuCommand = 1,
  kAudioRealtime = 2,
  kBackgroundIo = 3,
  kBackgroundCompiler = 4,
};

struct ThreadQosSpec {
  qos_class_t qos_class = QOS_CLASS_DEFAULT;
  int relative_priority = 0;
};

[[nodiscard]] constexpr std::string_view PerfTierName(PerfTier tier) noexcept {
  switch (tier) {
    case PerfTier::kSuper:
      return "Super";
    case PerfTier::kPerformance:
      return "Performance";
    case PerfTier::kEfficiency:
      return "Efficiency";
    case PerfTier::kUnknown:
      break;
  }
  return "Unknown";
}

[[nodiscard]] constexpr std::string_view ThreadRoleName(ThreadRole role) noexcept {
  switch (role) {
    case ThreadRole::kGuestCpu:
      return "guest_cpu";
    case ThreadRole::kGpuCommand:
      return "gpu_command";
    case ThreadRole::kAudioRealtime:
      return "audio_realtime";
    case ThreadRole::kBackgroundIo:
      return "background_io";
    case ThreadRole::kBackgroundCompiler:
      return "background_compiler";
  }
  return "unknown";
}

[[nodiscard]] constexpr ThreadQosSpec QosSpecForRole(ThreadRole role) noexcept {
  switch (role) {
    case ThreadRole::kGuestCpu:
      return ThreadQosSpec{.qos_class = QOS_CLASS_USER_INTERACTIVE, .relative_priority = 0};
    case ThreadRole::kGpuCommand:
      return ThreadQosSpec{.qos_class = QOS_CLASS_USER_INTERACTIVE, .relative_priority = 0};
    case ThreadRole::kAudioRealtime:
      return ThreadQosSpec{.qos_class = QOS_CLASS_USER_INTERACTIVE, .relative_priority = 0};
    case ThreadRole::kBackgroundCompiler:
      return ThreadQosSpec{.qos_class = QOS_CLASS_UTILITY, .relative_priority = 0};
    case ThreadRole::kBackgroundIo:
      return ThreadQosSpec{.qos_class = QOS_CLASS_UTILITY, .relative_priority = -4};
  }
  return ThreadQosSpec{.qos_class = QOS_CLASS_DEFAULT, .relative_priority = 0};
}

// Dynamically probes hw.nperflevels and hw.perflevel{0..N-1}.* via sysctlbyname
// once at runtime and caches the immutable Apple Silicon topology.
[[nodiscard]] const CoreTopology& QueryCoreTopology();

// Pure constructor helper for building/classifying topology from probed or synthetic levels.
[[nodiscard]] CoreTopology BuildCoreTopologyFromLevels(std::vector<PerfLevelInfo> levels,
                                                       std::uint32_t cache_line_bytes,
                                                       std::uint32_t page_size_bytes);

bool SetCurrentThreadRole(ThreadRole role) noexcept;
bool SetCurrentThreadName(std::string_view name) noexcept;
bool ConfigureCurrentThread(ThreadRole role, std::string_view name) noexcept;

[[nodiscard]] qos_class_t GetCurrentThreadQosClass() noexcept;
[[nodiscard]] std::string GetCurrentThreadName();

[[nodiscard]] std::thread SpawnThread(ThreadRole role, std::string name,
                                      std::function<void()> entry);

}  // namespace xello::base
