// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_cpu_features.h"

#include <cstddef>
#include <sys/sysctl.h>

namespace xello::cpu::a64 {

namespace {

[[nodiscard]] bool QuerySysctlBool(const char* name) noexcept {
  std::uint32_t value = 0U;
  std::size_t size = sizeof(value);
  if (::sysctlbyname(name, &value, &size, nullptr, 0U) != 0) {
    return false;
  }
  return value != 0U;
}

[[nodiscard]] std::uint32_t QuerySysctlU32(const char* name, std::uint32_t fallback) noexcept {
  std::uint32_t value = 0U;
  std::size_t size = sizeof(value);
  if (::sysctlbyname(name, &value, &size, nullptr, 0U) != 0 || value == 0U) {
    return fallback;
  }
  return value;
}

[[nodiscard]] A64CpuFeatures ProbeHostFeatures() noexcept {
  A64CpuFeatures features{};
  features.feat_lse = QuerySysctlBool("hw.optional.arm.FEAT_LSE");
  features.feat_lse2 = QuerySysctlBool("hw.optional.arm.FEAT_LSE2");
  features.feat_frintts = QuerySysctlBool("hw.optional.arm.FEAT_FRINTTS");
  features.feat_fp16 = QuerySysctlBool("hw.optional.arm.FEAT_FP16");
  features.feat_crc32 = QuerySysctlBool("hw.optional.armv8_crc32");
  features.feat_afp = QuerySysctlBool("hw.optional.arm.FEAT_AFP");
  features.feat_cssc = QuerySysctlBool("hw.optional.arm.FEAT_CSSC");
  features.feat_rpres = QuerySysctlBool("hw.optional.arm.FEAT_RPRES");
  features.feat_bti = QuerySysctlBool("hw.optional.arm.FEAT_BTI");
  features.cache_line_bytes = QuerySysctlU32("hw.cachelinesize", 128U);
  features.page_size_bytes = QuerySysctlU32("hw.pagesize", 16384U);
#if defined(__aarch64__)
  std::uint64_t dczid = 0ULL;
  __asm__ volatile("mrs %0, dczid_el0" : "=r"(dczid));
  features.dczid_prohibited = ((dczid >> 4U) & 1U) != 0U;
  const auto bs = static_cast<std::uint32_t>(dczid & 0xFU);
  features.dczid_block_bytes = 4U << bs;
#endif
  return features;
}

}  // namespace

const A64CpuFeatures& A64CpuFeatures::DetectHost() noexcept {
  static const A64CpuFeatures cached = ProbeHostFeatures();
  return cached;
}

}  // namespace xello::cpu::a64
