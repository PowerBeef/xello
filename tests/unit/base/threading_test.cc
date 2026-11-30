// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/base/threading.h"

#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <string>
#include <vector>

TEST_CASE("QueryCoreTopology dynamically probes Apple Silicon perf levels and caches",
          "[base][threading]") {
  using namespace xmetal::base;

  const CoreTopology& topology = QueryCoreTopology();
  CHECK(topology.perf_level_count >= 2U);
  CHECK(topology.levels.size() == topology.perf_level_count);
  CHECK(topology.total_physical_cpus >= 4U);
  CHECK(topology.HighPerformanceCoreCount() >= 2U);
  CHECK(topology.efficiency_cores >= 2U);
  CHECK(topology.cache_line_bytes == 128U);
  CHECK(topology.page_size_bytes == 16384U);

  std::uint32_t summed_physical = 0;
  for (std::uint32_t i = 0; i < topology.perf_level_count; ++i) {
    const auto& level = topology.levels[i];
    CHECK(level.level_index == i);
    CHECK(!level.name.empty());
    CHECK(level.tier != PerfTier::kUnknown);
    CHECK(level.physical_cpu_count > 0U);
    CHECK(level.l1i_cache_bytes > 0U);
    CHECK(level.l1d_cache_bytes > 0U);
    CHECK(level.l2_cache_bytes > 0U);
    summed_physical += level.physical_cpu_count;
  }
  CHECK(summed_physical == topology.total_physical_cpus);
  CHECK(topology.super_cores + topology.performance_cores + topology.efficiency_cores ==
        topology.total_physical_cpus);
  CHECK(topology.RecommendedBackgroundCompilerThreads() >= 1U);
  CHECK(topology.RecommendedBackgroundCompilerThreads() <= 4U);
  CHECK(topology.RecommendedBackgroundIoThreads() >= 1U);
}

TEST_CASE("BuildCoreTopologyFromLevels adapts cleanly to 2-tier M3/M4/M5 and 3-tier M6 topologies",
          "[base][threading]") {
  using namespace xmetal::base;

  // Synthetic 2-tier M3/M4 (4P + 4E).
  {
    std::vector<PerfLevelInfo> levels = {
        PerfLevelInfo{.level_index = 0U,
                      .name = "Performance",
                      .physical_cpu_count = 4U,
                      .l1i_cache_bytes = 196608U,
                      .l1d_cache_bytes = 131072U,
                      .l2_cache_bytes = 16777216U},
        PerfLevelInfo{.level_index = 1U,
                      .name = "Efficiency",
                      .physical_cpu_count = 4U,
                      .l1i_cache_bytes = 131072U,
                      .l1d_cache_bytes = 65536U,
                      .l2_cache_bytes = 4194304U},
    };
    const CoreTopology m4 = BuildCoreTopologyFromLevels(std::move(levels), 128U, 16384U);
    CHECK(m4.perf_level_count == 2U);
    CHECK_FALSE(m4.IsThreeTier());
    CHECK(m4.super_cores == 0U);
    CHECK(m4.performance_cores == 4U);
    CHECK(m4.efficiency_cores == 4U);
    CHECK(m4.HighPerformanceCoreCount() == 4U);
    CHECK(m4.total_physical_cpus == 8U);
    CHECK(m4.RecommendedBackgroundCompilerThreads() == 4U);
    CHECK(m4.RecommendedBackgroundIoThreads() == 2U);
  }

  // Synthetic 3-tier Apple M6 (2S + 4P + 6E).
  {
    std::vector<PerfLevelInfo> levels = {
        PerfLevelInfo{.level_index = 0U,
                      .name = "Super",
                      .physical_cpu_count = 2U,
                      .l1i_cache_bytes = 196608U,
                      .l1d_cache_bytes = 131072U,
                      .l2_cache_bytes = 20971520U},
        PerfLevelInfo{.level_index = 1U,
                      .name = "Performance",
                      .physical_cpu_count = 4U,
                      .l1i_cache_bytes = 131072U,
                      .l1d_cache_bytes = 65536U,
                      .l2_cache_bytes = 20971520U},
        PerfLevelInfo{.level_index = 2U,
                      .name = "Efficiency",
                      .physical_cpu_count = 6U,
                      .l1i_cache_bytes = 163840U,
                      .l1d_cache_bytes = 98304U,
                      .l2_cache_bytes = 8388608U},
    };
    const CoreTopology m6 = BuildCoreTopologyFromLevels(std::move(levels), 128U, 16384U);
    CHECK(m6.perf_level_count == 3U);
    CHECK(m6.IsThreeTier());
    CHECK(m6.super_cores == 2U);
    CHECK(m6.performance_cores == 4U);
    CHECK(m6.efficiency_cores == 6U);
    CHECK(m6.HighPerformanceCoreCount() == 6U);
    CHECK(m6.total_physical_cpus == 12U);
    CHECK(m6.RecommendedBackgroundCompilerThreads() == 4U);
    CHECK(m6.RecommendedBackgroundIoThreads() == 3U);
  }

  // Fallback classification by level index when names are empty (1-tier, 2-tier, 3-tier),
  // plus efficiency_cores == 0 recommendation fallback and PerfTierName coverage.
  CHECK(PerfTierName(PerfTier::kSuper) == "Super");
  CHECK(PerfTierName(PerfTier::kPerformance) == "Performance");
  CHECK(PerfTierName(PerfTier::kEfficiency) == "Efficiency");
  CHECK(PerfTierName(PerfTier::kUnknown) == "Unknown");

  {
    std::vector<PerfLevelInfo> unnamed_1 = {
        PerfLevelInfo{.level_index = 0U, .name = "", .physical_cpu_count = 8U},
    };
    const CoreTopology t1 = BuildCoreTopologyFromLevels(std::move(unnamed_1), 128U, 16384U);
    CHECK(t1.performance_cores == 8U);
    CHECK(t1.efficiency_cores == 0U);
    CHECK(t1.RecommendedBackgroundCompilerThreads() == 4U);
    CHECK(t1.RecommendedBackgroundIoThreads() == 2U);

    std::vector<PerfLevelInfo> unnamed_2 = {
        PerfLevelInfo{.level_index = 0U, .name = "", .physical_cpu_count = 6U},
        PerfLevelInfo{.level_index = 1U, .name = "", .physical_cpu_count = 4U},
    };
    const CoreTopology t2 = BuildCoreTopologyFromLevels(std::move(unnamed_2), 128U, 16384U);
    CHECK(t2.performance_cores == 6U);
    CHECK(t2.efficiency_cores == 4U);

    std::vector<PerfLevelInfo> unnamed_3 = {
        PerfLevelInfo{.level_index = 0U, .name = "", .physical_cpu_count = 2U},
        PerfLevelInfo{.level_index = 1U, .name = "", .physical_cpu_count = 4U},
        PerfLevelInfo{.level_index = 2U, .name = "", .physical_cpu_count = 6U},
    };
    const CoreTopology t3 = BuildCoreTopologyFromLevels(std::move(unnamed_3), 128U, 16384U);
    CHECK(t3.super_cores == 2U);
    CHECK(t3.performance_cores == 4U);
    CHECK(t3.efficiency_cores == 6U);
    CHECK(t3.IsThreeTier());
  }
}

TEST_CASE("ThreadRole maps to Apple Silicon QoS classes and configures live threads",
          "[base][threading]") {
  using namespace xmetal::base;

  CHECK(QosSpecForRole(ThreadRole::kGuestCpu).qos_class == QOS_CLASS_USER_INTERACTIVE);
  CHECK(QosSpecForRole(ThreadRole::kGpuCommand).qos_class == QOS_CLASS_USER_INTERACTIVE);
  CHECK(QosSpecForRole(ThreadRole::kAudioRealtime).qos_class == QOS_CLASS_USER_INTERACTIVE);
  CHECK(QosSpecForRole(ThreadRole::kBackgroundCompiler).qos_class == QOS_CLASS_UTILITY);
  CHECK(QosSpecForRole(ThreadRole::kBackgroundIo).qos_class == QOS_CLASS_UTILITY);

  constexpr std::array<ThreadRole, 5> all_roles = {
      ThreadRole::kGuestCpu,     ThreadRole::kGpuCommand,         ThreadRole::kAudioRealtime,
      ThreadRole::kBackgroundIo, ThreadRole::kBackgroundCompiler,
  };

  for (const ThreadRole role : all_roles) {
    qos_class_t observed_qos = QOS_CLASS_UNSPECIFIED;
    std::string observed_name;
    const std::string expected_name = "xmetal." + std::string(ThreadRoleName(role));

    std::thread worker = SpawnThread(role, expected_name, [&]() {
      observed_qos = GetCurrentThreadQosClass();
      observed_name = GetCurrentThreadName();
    });
    worker.join();

    CHECK(observed_qos == QosSpecForRole(role).qos_class);
    CHECK(observed_name == expected_name);
  }

  // Thread name longer than macOS 63-byte limit is truncated cleanly without error.
  std::string truncated_name;
  bool set_ok = false;
  std::thread long_name_thread([&]() {
    const std::string long_name(100U, 'x');
    set_ok = ConfigureCurrentThread(ThreadRole::kBackgroundIo, long_name);
    truncated_name = GetCurrentThreadName();
  });
  long_name_thread.join();

  CHECK(set_ok);
  CHECK(truncated_name.size() == 63U);
}
