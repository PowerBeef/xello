// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/base/host_telemetry.h"

#include <cstring>
#include <pthread.h>
#include <sys/sysctl.h>

namespace xmetal::base {

namespace {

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

std::uint64_t QuerySysctlUint64(const char* name) noexcept {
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
    return raw_value;
  }
  return 0;
}

bool QuerySysctlFlag(const char* name) noexcept {
  return QuerySysctlUint32(name) != 0U;
}

}  // namespace

std::string_view HostTelemetry::CpuBrandView() const noexcept {
  const std::size_t length = ::strnlen(cpu_brand.data(), cpu_brand.size());
  return {cpu_brand.data(), length};
}

HostTelemetry QueryHostTelemetry() noexcept {
  HostTelemetry telemetry{};
  telemetry.page_size_bytes = QuerySysctlUint32("hw.pagesize");
  telemetry.cache_line_bytes = QuerySysctlUint32("hw.cachelinesize");
  telemetry.perf_level_count = QuerySysctlUint32("hw.nperflevels");
  telemetry.physical_cpu_count = QuerySysctlUint32("hw.physicalcpu");
  telemetry.memory_size_bytes = QuerySysctlUint64("hw.memsize");

  telemetry.has_feat_lse = QuerySysctlFlag("hw.optional.arm.FEAT_LSE");
  telemetry.has_feat_lse2 = QuerySysctlFlag("hw.optional.arm.FEAT_LSE2");
  telemetry.has_feat_crc32 = QuerySysctlFlag("hw.optional.arm.FEAT_CRC32");
  telemetry.has_feat_frintts = QuerySysctlFlag("hw.optional.arm.FEAT_FRINTTS");
  telemetry.has_feat_afp = QuerySysctlFlag("hw.optional.arm.FEAT_AFP");
  telemetry.has_feat_cssc = QuerySysctlFlag("hw.optional.arm.FEAT_CSSC");
  telemetry.jit_write_protect_supported = (::pthread_jit_write_protect_supported_np() != 0);

  std::size_t brand_size = telemetry.cpu_brand.size() - 1U;
  if (::sysctlbyname("machdep.cpu.brand_string", telemetry.cpu_brand.data(), &brand_size, nullptr,
                     0) != 0) {
    telemetry.cpu_brand[0] = '\0';
  } else {
    telemetry.cpu_brand[telemetry.cpu_brand.size() - 1U] = '\0';
  }

  return telemetry;
}

}  // namespace xmetal::base
