// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstdint>
#include <string_view>

namespace xmetal::base {

struct HostTelemetry {
  std::uint32_t page_size_bytes = 0;
  std::uint32_t cache_line_bytes = 0;
  std::uint32_t perf_level_count = 0;
  std::uint32_t physical_cpu_count = 0;
  std::uint64_t memory_size_bytes = 0;
  bool has_feat_lse = false;
  bool has_feat_lse2 = false;
  bool has_feat_crc32 = false;
  bool has_feat_frintts = false;
  bool has_feat_afp = false;
  bool has_feat_cssc = false;
  bool jit_write_protect_supported = false;
  std::array<char, 128> cpu_brand{};

  [[nodiscard]] std::string_view CpuBrandView() const noexcept;
};

HostTelemetry QueryHostTelemetry() noexcept;

}  // namespace xmetal::base
