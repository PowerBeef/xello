// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <arm_acle.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if !defined(__ARM_FEATURE_CRC32)
#error "X-Metal requires ARM64 FEAT_CRC32 hardware instructions (Apple Silicon)."
#endif

namespace xmetal::base {

inline constexpr std::size_t guest_page_size_4k = 4096U;

// Hardware-accelerated Castagnoli CRC-32C using ARM64 FEAT_CRC32 instructions.
// Uses standard ~seed / ~crc convention so incremental chaining works:
//   Crc32c(b, len_b, Crc32c(a, len_a, seed)) == Crc32c(ab, len_a + len_b, seed).
[[nodiscard]] inline std::uint32_t Crc32c(const void* data, std::size_t size,
                                          std::uint32_t seed = 0U) noexcept {
  if (data == nullptr || size == 0U) {
    return seed;
  }

  const auto* bytes = static_cast<const std::uint8_t*>(data);
  std::uint32_t crc = ~seed;

  // Unrolled 32-byte loop (4 x 8-byte __crc32cd).
  while (size >= 32U) {
    std::uint64_t w0 = 0;
    std::uint64_t w1 = 0;
    std::uint64_t w2 = 0;
    std::uint64_t w3 = 0;
    std::memcpy(&w0, bytes, 8U);
    std::memcpy(&w1, bytes + 8U, 8U);
    std::memcpy(&w2, bytes + 16U, 8U);
    std::memcpy(&w3, bytes + 24U, 8U);
    crc = __crc32cd(crc, w0);
    crc = __crc32cd(crc, w1);
    crc = __crc32cd(crc, w2);
    crc = __crc32cd(crc, w3);
    bytes += 32U;
    size -= 32U;
  }

  // Remaining 8-byte chunks.
  while (size >= 8U) {
    std::uint64_t word = 0;
    std::memcpy(&word, bytes, 8U);
    crc = __crc32cd(crc, word);
    bytes += 8U;
    size -= 8U;
  }

  // Remaining 4-byte chunk.
  if (size >= 4U) {
    std::uint32_t word = 0;
    std::memcpy(&word, bytes, 4U);
    crc = __crc32cw(crc, word);
    bytes += 4U;
    size -= 4U;
  }

  // Remaining 2-byte chunk.
  if (size >= 2U) {
    std::uint16_t half = 0;
    std::memcpy(&half, bytes, 2U);
    crc = __crc32ch(crc, half);
    bytes += 2U;
    size -= 2U;
  }

  // Final byte.
  if (size == 1U) {
    crc = __crc32cb(crc, *bytes);
  }

  return ~crc;
}

// Fast 4 KiB guest page CRC-32C hash (produces exact same digest as Crc32c(page, 4096)).
[[nodiscard]] inline std::uint32_t HashPage4K(const std::uint8_t* page) noexcept {
  if (page == nullptr) {
    return 0U;
  }

  std::uint32_t crc = ~0U;
  const std::uint8_t* cursor = page;
  for (std::size_t i = 0; i < guest_page_size_4k / 64U; ++i) {
    std::uint64_t w0 = 0;
    std::uint64_t w1 = 0;
    std::uint64_t w2 = 0;
    std::uint64_t w3 = 0;
    std::uint64_t w4 = 0;
    std::uint64_t w5 = 0;
    std::uint64_t w6 = 0;
    std::uint64_t w7 = 0;
    std::memcpy(&w0, cursor, 8U);
    std::memcpy(&w1, cursor + 8U, 8U);
    std::memcpy(&w2, cursor + 16U, 8U);
    std::memcpy(&w3, cursor + 24U, 8U);
    std::memcpy(&w4, cursor + 32U, 8U);
    std::memcpy(&w5, cursor + 40U, 8U);
    std::memcpy(&w6, cursor + 48U, 8U);
    std::memcpy(&w7, cursor + 56U, 8U);
    crc = __crc32cd(crc, w0);
    crc = __crc32cd(crc, w1);
    crc = __crc32cd(crc, w2);
    crc = __crc32cd(crc, w3);
    crc = __crc32cd(crc, w4);
    crc = __crc32cd(crc, w5);
    crc = __crc32cd(crc, w6);
    crc = __crc32cd(crc, w7);
    cursor += 64U;
  }
  return ~crc;
}

}  // namespace xmetal::base
