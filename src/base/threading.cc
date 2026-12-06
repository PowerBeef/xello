// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/threading.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <pthread.h>
#include <sys/sysctl.h>
#include <utility>

namespace xello::base {

namespace {

constexpr std::uint32_t max_probed_perf_levels = 8U;
constexpr std::size_t max_darwin_thread_name_len = 63U;

std::uint32_t QuerySysctlUint32(const char* name) noexcept {
  std::uint64_t raw_value = 0;
  std::size_t size = sizeof(raw_value);
  if (::sysctlbyname(name, &raw_value, &size, nullptr, 0) != 0) {
    return 0;
  }
  if (size == sizeof(std::uint32_t)) {
    std::uint32_t value32 = 0;
    std::memcpy(&value32, &raw_value, sizeof(value32));
    return value32;
  }
  if (size == sizeof(std::uint64_t)) {
    return static_cast<std::uint32_t>(raw_value);
  }
  return 0;
}

std::string QuerySysctlString(const char* name) {
  std::size_t size = 0;
  if (::sysctlbyname(name, nullptr, &size, nullptr, 0) != 0 || size == 0U) {
    return {};
  }
  std::string buffer(size, '\0');
  if (::sysctlbyname(name, buffer.data(), &size, nullptr, 0) != 0) {
    return {};
  }
  const std::size_t length = ::strnlen(buffer.data(), buffer.size());
  buffer.resize(length);
  return buffer;
}

std::string ToLowerAscii(std::string_view input) {
  std::string out(input);
  std::ranges::transform(out, out.begin(),
                         [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  return out;
}

PerfTier ClassifyPerfTier(std::string_view name, std::uint32_t level_index,
                          std::size_t total_levels) {
  const std::string lowered = ToLowerAscii(name);
  if (lowered.find("super") != std::string::npos) {
    return PerfTier::kSuper;
  }
  if (lowered.find("performance") != std::string::npos) {
    return PerfTier::kPerformance;
  }
  if (lowered.find("efficiency") != std::string::npos) {
    return PerfTier::kEfficiency;
  }
  if (total_levels >= 3U) {
    if (level_index == 0U) {
      return PerfTier::kSuper;
    }
    if (level_index + 1U == total_levels) {
      return PerfTier::kEfficiency;
    }
    return PerfTier::kPerformance;
  }
  if (total_levels == 2U) {
    return (level_index == 0U) ? PerfTier::kPerformance : PerfTier::kEfficiency;
  }
  return PerfTier::kPerformance;
}

CoreTopology ProbeHostCoreTopology() {
  const std::uint32_t raw_levels = QuerySysctlUint32("hw.nperflevels");
  const std::uint32_t level_count = std::min(raw_levels, max_probed_perf_levels);
  const std::uint32_t cache_line = QuerySysctlUint32("hw.cachelinesize");
  const std::uint32_t page_size = QuerySysctlUint32("hw.pagesize");

  std::vector<PerfLevelInfo> levels;
  levels.reserve(level_count);

  for (std::uint32_t idx = 0; idx < level_count; ++idx) {
    const std::string prefix = "hw.perflevel" + std::to_string(idx) + ".";
    PerfLevelInfo info{};
    info.level_index = idx;
    info.name = QuerySysctlString((prefix + "name").c_str());
    info.physical_cpu_count = QuerySysctlUint32((prefix + "physicalcpu").c_str());
    info.logical_cpu_count = QuerySysctlUint32((prefix + "logicalcpu").c_str());
    if (info.logical_cpu_count == 0U) {
      info.logical_cpu_count = info.physical_cpu_count;
    }
    info.l1i_cache_bytes = QuerySysctlUint32((prefix + "l1icachesize").c_str());
    info.l1d_cache_bytes = QuerySysctlUint32((prefix + "l1dcachesize").c_str());
    info.l2_cache_bytes = QuerySysctlUint32((prefix + "l2cachesize").c_str());
    levels.push_back(std::move(info));
  }

  CoreTopology topology = BuildCoreTopologyFromLevels(std::move(levels), cache_line, page_size);
  if (topology.total_physical_cpus == 0U) {
    topology.total_physical_cpus = QuerySysctlUint32("hw.physicalcpu");
  }
  if (topology.total_logical_cpus == 0U) {
    topology.total_logical_cpus = QuerySysctlUint32("hw.logicalcpu");
  }
  return topology;
}

}  // namespace

std::uint32_t CoreTopology::RecommendedBackgroundCompilerThreads() const noexcept {
  if (efficiency_cores > 0U) {
    return std::clamp(efficiency_cores, 1U, 4U);
  }
  return std::clamp(total_physical_cpus / 2U, 1U, 4U);
}

std::uint32_t CoreTopology::RecommendedBackgroundIoThreads() const noexcept {
  if (efficiency_cores > 0U) {
    return std::clamp(efficiency_cores / 2U, 1U, 4U);
  }
  return std::clamp(total_physical_cpus / 4U, 1U, 2U);
}

GuestSpinBackoffPolicy CoreTopology::RecommendedGuestSpinBackoff() const noexcept {
  const std::uint32_t hp_cores = HighPerformanceCoreCount();

  // Constrained 2-tier Apple9 (e.g. 8/10-core M3/M4 with 4P + 4E/6E): fewer HP cores than Xbox
  // 360's 6 hardware threads + GPU/VBlank/audio threads. Yield HP cores sooner so spinning guest
  // threads never starve active rendering or VBlank/audio cadence.
  if (!IsThreeTier() && hp_cores > 0U && hp_cores < 6U) {
    return GuestSpinBackoffPolicy{
        .spinlock_pause_iters = 8U,
        .fast_yield_quanta = 4U,
        .tier2_streak = 16U,
        .tier3_streak = 64U,
        .tier1_sleep_us = 75U,
        .tier2_sleep_us = 200U,
        .tier3_sleep_us = 500U,
        .streak_window_ns = 500'000ULL,
    };
  }

  // High core-count Pro/Max/Ultra (>= 10 HP cores): ample HP core headroom allows slightly wider
  // zero-latency spin quanta while still bounding runaway Sleep(0) spin-waits.
  if (hp_cores >= 10U) {
    return GuestSpinBackoffPolicy{
        .spinlock_pause_iters = 32U,
        .fast_yield_quanta = 12U,
        .tier2_streak = 48U,
        .tier3_streak = 160U,
        .tier1_sleep_us = 25U,
        .tier2_sleep_us = 100U,
        .tier3_sleep_us = 200U,
        .streak_window_ns = 500'000ULL,
    };
  }

  // Balanced 6-8 HP-core tier (e.g. 12-core Apple M6 2S+4P+6E matching 6 Xenon HW threads 1:1):
  // keep short cooperative yields zero-latency and back off smoothly on sustained spin streaks.
  return GuestSpinBackoffPolicy{
      .spinlock_pause_iters = 16U,
      .fast_yield_quanta = 8U,
      .tier2_streak = 32U,
      .tier3_streak = 128U,
      .tier1_sleep_us = 50U,
      .tier2_sleep_us = 125U,
      .tier3_sleep_us = 250U,
      .streak_window_ns = 500'000ULL,
  };
}

CoreTopology BuildCoreTopologyFromLevels(std::vector<PerfLevelInfo> levels,
                                         std::uint32_t cache_line_bytes,
                                         std::uint32_t page_size_bytes) {
  CoreTopology topology{};
  topology.perf_level_count = static_cast<std::uint32_t>(levels.size());
  topology.cache_line_bytes = cache_line_bytes;
  topology.page_size_bytes = page_size_bytes;

  const std::size_t total = levels.size();
  for (std::size_t i = 0; i < total; ++i) {
    auto& level = levels[i];
    if (level.tier == PerfTier::kUnknown) {
      level.tier = ClassifyPerfTier(level.name, level.level_index, total);
    }
    if (level.logical_cpu_count == 0U) {
      level.logical_cpu_count = level.physical_cpu_count;
    }

    topology.total_physical_cpus += level.physical_cpu_count;
    topology.total_logical_cpus += level.logical_cpu_count;

    switch (level.tier) {
      case PerfTier::kSuper:
        topology.super_cores += level.physical_cpu_count;
        break;
      case PerfTier::kPerformance:
        topology.performance_cores += level.physical_cpu_count;
        break;
      case PerfTier::kEfficiency:
        topology.efficiency_cores += level.physical_cpu_count;
        break;
      case PerfTier::kUnknown:
        break;
    }
  }

  topology.levels = std::move(levels);
  return topology;
}

const CoreTopology& QueryCoreTopology() {
  static const CoreTopology topology = ProbeHostCoreTopology();
  return topology;
}

bool SetCurrentThreadRole(ThreadRole role) noexcept {
  const ThreadQosSpec spec = QosSpecForRole(role);
  return ::pthread_set_qos_class_self_np(spec.qos_class, spec.relative_priority) == 0;
}

bool SetCurrentThreadName(std::string_view name) noexcept {
  std::array<char, max_darwin_thread_name_len + 1U> buf{};
  const std::size_t copy_len = std::min(name.size(), max_darwin_thread_name_len);
  if (copy_len > 0U) {
    std::memcpy(buf.data(), name.data(), copy_len);
  }
  buf[copy_len] = '\0';
  return ::pthread_setname_np(buf.data()) == 0;
}

bool ConfigureCurrentThread(ThreadRole role, std::string_view name) noexcept {
  const bool qos_ok = SetCurrentThreadRole(role);
  const bool name_ok = SetCurrentThreadName(name);
  return qos_ok && name_ok;
}

qos_class_t GetCurrentThreadQosClass() noexcept {
  qos_class_t qos = QOS_CLASS_UNSPECIFIED;
  int rel_priority = 0;
  if (::pthread_get_qos_class_np(::pthread_self(), &qos, &rel_priority) != 0) {
    return QOS_CLASS_UNSPECIFIED;
  }
  return qos;
}

std::string GetCurrentThreadName() {
  std::array<char, max_darwin_thread_name_len + 1U> buf{};
  if (::pthread_getname_np(::pthread_self(), buf.data(), buf.size()) != 0) {
    return {};
  }
  const std::size_t len = ::strnlen(buf.data(), buf.size());
  return {buf.data(), len};
}

std::thread SpawnThread(ThreadRole role, std::string name, std::function<void()> entry) {
  return std::thread([role, thread_name = std::move(name), fn = std::move(entry)]() {
    (void)ConfigureCurrentThread(role, thread_name);
    if (fn) {
      fn();
    }
  });
}

}  // namespace xello::base
