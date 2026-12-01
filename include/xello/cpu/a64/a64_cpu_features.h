// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>

namespace xello::cpu::a64 {

// Runtime-probed Apple Silicon ARM64 ISA capabilities (M3 Apple9 through M6 Apple11).
// Guarantees baseline Apple9 invariants (FEAT_LSE, FEAT_LSE2, FEAT_FRINTTS, FEAT_FP16,
// FEAT_CRC32, 16 KiB pages, 128-byte cache lines) while dynamically probing optional tiers
// (FEAT_AFP, FEAT_CSSC, FEAT_RPRES, FEAT_BTI) via sysctlbyname.
struct A64CpuFeatures {
  bool feat_lse = false;
  bool feat_lse2 = false;
  bool feat_frintts = false;
  bool feat_fp16 = false;
  bool feat_crc32 = false;
  bool feat_afp = false;
  bool feat_cssc = false;
  bool feat_rpres = false;
  bool feat_bti = false;
  bool dczid_prohibited = false;
  std::uint32_t dczid_block_bytes = 64U;
  std::uint32_t cache_line_bytes = 128U;
  std::uint32_t page_size_bytes = 16384U;

  [[nodiscard]] static const A64CpuFeatures& DetectHost() noexcept;
};

}  // namespace xello::cpu::a64
