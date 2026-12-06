// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/memory/dirty_tracker.h"

#include <algorithm>
#include <arm_acle.h>
#include <arm_neon.h>
#include <array>
#include <bit>
#include <cstring>

namespace xello::memory {

namespace {

#if defined(__SANITIZE_THREAD__)
#define XELLO_HAS_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define XELLO_HAS_TSAN 1
#else
#define XELLO_HAS_TSAN 0
#endif
#else
#define XELLO_HAS_TSAN 0
#endif

[[nodiscard]] inline std::uint64_t LoadUnalignedU64(const std::uint8_t* ptr) noexcept {
#if XELLO_HAS_TSAN
  if ((reinterpret_cast<std::uintptr_t>(ptr) & (alignof(std::uint64_t) - 1U)) == 0U) {
    // Concurrent lock-free guest-RAM page hashing intentionally races with guest stores (whose
    // trailing dirty-byte mark triggers re-scan); use relaxed atomic loads under TSan.
    return __atomic_load_n(reinterpret_cast<const std::uint64_t*>(ptr), __ATOMIC_RELAXED);
  }
#endif
  std::uint64_t value = 0U;
  std::memcpy(&value, ptr, sizeof(value));
  return value;
}

[[nodiscard]] inline std::uint32_t LoadUnalignedU32(const std::uint8_t* ptr) noexcept {
  std::uint32_t value = 0U;
  std::memcpy(&value, ptr, sizeof(value));
  return value;
}

[[nodiscard]] inline std::uint16_t LoadUnalignedU16(const std::uint8_t* ptr) noexcept {
  std::uint16_t value = 0U;
  std::memcpy(&value, ptr, sizeof(value));
  return value;
}

#if defined(__aarch64__) && !XELLO_HAS_TSAN
[[nodiscard]] inline std::uint32_t FindFirstDirtyIn16(uint8x16_t v, uint8x16_t vbit,
                                                      std::uint32_t base_page) noexcept {
  // Active-low bitmask: lane is 0xFF when (v[i] & bit) == 0 (dirty), else 0x00.
  const uint8x16_t is_dirty = vceqq_u8(vandq_u8(v, vbit), vdupq_n_u8(0U));
  // Narrow 16 bytes -> 8 bytes (4 bits per lane: 0xF if dirty, 0x0 if clean) via SHRN #4.
  const uint8x8_t nibbles = vshrn_n_u16(vreinterpretq_u16_u8(is_dirty), 4);
  const std::uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(nibbles), 0);
  return base_page + (static_cast<std::uint32_t>(std::countr_zero(mask)) >> 2U);
}
#endif

// ============================================================================
// Compile-Time GF(2) CRC32C Zero-Extension Shift Tables (256 B & 1,024 B)
// ============================================================================
// Enables 4-way parallel __crc32cd chains that break Apple Silicon's 2-cycle serial CRC32CX
// latency dependency while preserving 100% bit-exact CRC32C (RFC 3720 / Castagnoli 0x82F63B78).

using CrcMatrix32 = std::array<std::uint32_t, 32>;
using CrcShiftTable = std::array<std::array<std::uint32_t, 256>, 4>;

constexpr std::uint32_t k_crc32c_poly = 0x82F63B78U;

consteval std::uint32_t StepCrc32cZeroBit(std::uint32_t crc) noexcept {
  return (crc >> 1U) ^ (k_crc32c_poly & (0U - (crc & 1U)));
}

consteval std::uint32_t ApplyCrcMatrix(const CrcMatrix32& mat, std::uint32_t vec) noexcept {
  std::uint32_t out = 0U;
  for (std::uint32_t b = 0U; b < 32U; ++b) {
    if ((vec & (1U << b)) != 0U) {
      out ^= mat[b];
    }
  }
  return out;
}

consteval CrcMatrix32 SquareCrcMatrix(const CrcMatrix32& mat) noexcept {
  CrcMatrix32 out{};
  for (std::uint32_t b = 0U; b < 32U; ++b) {
    out[b] = ApplyCrcMatrix(mat, mat[b]);
  }
  return out;
}

consteval CrcMatrix32 BuildCrc32cPow2BytesMatrix(std::uint32_t log2_bytes) noexcept {
  // Start at 1 zero bit, square 3 times -> 8 zero bits (1 byte), then square log2_bytes times.
  CrcMatrix32 mat{};
  for (std::uint32_t b = 0U; b < 32U; ++b) {
    mat[b] = StepCrc32cZeroBit(1U << b);
  }
  const std::uint32_t total_squarings = 3U + log2_bytes;
  for (std::uint32_t s = 0U; s < total_squarings; ++s) {
    mat = SquareCrcMatrix(mat);
  }
  return mat;
}

consteval CrcShiftTable BuildCrc32cShiftTable(std::uint32_t log2_bytes) noexcept {
  const CrcMatrix32 mat = BuildCrc32cPow2BytesMatrix(log2_bytes);
  CrcShiftTable tbl{};
  for (std::uint32_t byte_idx = 0U; byte_idx < 4U; ++byte_idx) {
    for (std::uint32_t val = 0U; val < 256U; ++val) {
      tbl[byte_idx][val] = ApplyCrcMatrix(mat, val << (byte_idx * 8U));
    }
  }
  return tbl;
}

consteval std::uint32_t ShiftCrc32cZeroBytesRef(std::uint32_t crc, std::size_t bytes) noexcept {
  for (std::size_t i = 0U; i < bytes * 8U; ++i) {
    crc = StepCrc32cZeroBit(crc);
  }
  return crc;
}

constexpr CrcShiftTable k_shift_256_table = BuildCrc32cShiftTable(8U);    // 256 bytes
constexpr CrcShiftTable k_shift_1024_table = BuildCrc32cShiftTable(10U);  // 1,024 bytes

[[nodiscard]] constexpr std::uint32_t ShiftCrc32c(std::uint32_t crc,
                                                  const CrcShiftTable& tbl) noexcept {
  return tbl[0][crc & 0xFFU] ^ tbl[1][(crc >> 8U) & 0xFFU] ^ tbl[2][(crc >> 16U) & 0xFFU] ^
         tbl[3][(crc >> 24U) & 0xFFU];
}

// Compile-time proof that GF(2) slice tables match exact bit-by-bit CRC32C zero-extension.
static_assert(ShiftCrc32c(0x12345678U, k_shift_256_table) ==
              ShiftCrc32cZeroBytesRef(0x12345678U, 256U));
static_assert(ShiftCrc32c(0xA55A0FF1U, k_shift_1024_table) ==
              ShiftCrc32cZeroBytesRef(0xA55A0FF1U, 1024U));

[[nodiscard]] inline std::uint32_t HashBlock4096Raw(const std::uint8_t* ptr,
                                                    std::uint32_t crc_in) noexcept {
  const std::uint8_t* const p0 = ptr;
  const std::uint8_t* const p1 = ptr + 1024U;
  const std::uint8_t* const p2 = ptr + 2048U;
  const std::uint8_t* const p3 = ptr + 3072U;

  std::uint32_t c0 = crc_in;
  std::uint32_t c1 = 0U;
  std::uint32_t c2 = 0U;
  std::uint32_t c3 = 0U;

  // 4 parallel 1,024-byte hardware __crc32cd lanes (128 B = 1 Apple Silicon cache line per step).
  for (std::size_t off = 0U; off < 1024U; off += 32U) {
    c0 = __crc32cd(c0, LoadUnalignedU64(p0 + off + 0U));
    c1 = __crc32cd(c1, LoadUnalignedU64(p1 + off + 0U));
    c2 = __crc32cd(c2, LoadUnalignedU64(p2 + off + 0U));
    c3 = __crc32cd(c3, LoadUnalignedU64(p3 + off + 0U));

    c0 = __crc32cd(c0, LoadUnalignedU64(p0 + off + 8U));
    c1 = __crc32cd(c1, LoadUnalignedU64(p1 + off + 8U));
    c2 = __crc32cd(c2, LoadUnalignedU64(p2 + off + 8U));
    c3 = __crc32cd(c3, LoadUnalignedU64(p3 + off + 8U));

    c0 = __crc32cd(c0, LoadUnalignedU64(p0 + off + 16U));
    c1 = __crc32cd(c1, LoadUnalignedU64(p1 + off + 16U));
    c2 = __crc32cd(c2, LoadUnalignedU64(p2 + off + 16U));
    c3 = __crc32cd(c3, LoadUnalignedU64(p3 + off + 16U));

    c0 = __crc32cd(c0, LoadUnalignedU64(p0 + off + 24U));
    c1 = __crc32cd(c1, LoadUnalignedU64(p1 + off + 24U));
    c2 = __crc32cd(c2, LoadUnalignedU64(p2 + off + 24U));
    c3 = __crc32cd(c3, LoadUnalignedU64(p3 + off + 24U));
  }

  std::uint32_t crc = ShiftCrc32c(c0, k_shift_1024_table) ^ c1;
  crc = ShiftCrc32c(crc, k_shift_1024_table) ^ c2;
  crc = ShiftCrc32c(crc, k_shift_1024_table) ^ c3;
  return crc;
}

[[nodiscard]] inline std::uint32_t HashBlock1024Raw(const std::uint8_t* ptr,
                                                    std::uint32_t crc_in) noexcept {
  const std::uint8_t* const p0 = ptr;
  const std::uint8_t* const p1 = ptr + 256U;
  const std::uint8_t* const p2 = ptr + 512U;
  const std::uint8_t* const p3 = ptr + 768U;

  std::uint32_t c0 = crc_in;
  std::uint32_t c1 = 0U;
  std::uint32_t c2 = 0U;
  std::uint32_t c3 = 0U;

  for (std::size_t off = 0U; off < 256U; off += 32U) {
    c0 = __crc32cd(c0, LoadUnalignedU64(p0 + off + 0U));
    c1 = __crc32cd(c1, LoadUnalignedU64(p1 + off + 0U));
    c2 = __crc32cd(c2, LoadUnalignedU64(p2 + off + 0U));
    c3 = __crc32cd(c3, LoadUnalignedU64(p3 + off + 0U));

    c0 = __crc32cd(c0, LoadUnalignedU64(p0 + off + 8U));
    c1 = __crc32cd(c1, LoadUnalignedU64(p1 + off + 8U));
    c2 = __crc32cd(c2, LoadUnalignedU64(p2 + off + 8U));
    c3 = __crc32cd(c3, LoadUnalignedU64(p3 + off + 8U));

    c0 = __crc32cd(c0, LoadUnalignedU64(p0 + off + 16U));
    c1 = __crc32cd(c1, LoadUnalignedU64(p1 + off + 16U));
    c2 = __crc32cd(c2, LoadUnalignedU64(p2 + off + 16U));
    c3 = __crc32cd(c3, LoadUnalignedU64(p3 + off + 16U));

    c0 = __crc32cd(c0, LoadUnalignedU64(p0 + off + 24U));
    c1 = __crc32cd(c1, LoadUnalignedU64(p1 + off + 24U));
    c2 = __crc32cd(c2, LoadUnalignedU64(p2 + off + 24U));
    c3 = __crc32cd(c3, LoadUnalignedU64(p3 + off + 24U));
  }

  std::uint32_t crc = ShiftCrc32c(c0, k_shift_256_table) ^ c1;
  crc = ShiftCrc32c(crc, k_shift_256_table) ^ c2;
  crc = ShiftCrc32c(crc, k_shift_256_table) ^ c3;
  return crc;
}

}  // namespace

ShadowPageTable::ShadowPageTable()
    : entries_(std::make_unique<std::atomic<std::uint32_t>[]>(virtual_page_count_4k)) {}

void ShadowPageTable::Clear() noexcept {
  if (!entries_) {
    return;
  }
  for (std::uint32_t i = 0U; i < virtual_page_count_4k; ++i) {
    entries_[i].store(0U, std::memory_order_relaxed);
  }
  std::atomic_thread_fence(std::memory_order_release);
}

ShadowPageEntry ShadowPageTable::Load(std::uint32_t page_index) const noexcept {
  if (!entries_ || page_index >= virtual_page_count_4k) {
    return ShadowPageEntry{};
  }
  return ShadowPageEntry{entries_[page_index].load(std::memory_order_acquire)};
}

ShadowPageEntry ShadowPageTable::LoadAddress(std::uint32_t guest_address) const noexcept {
  return Load(guest_address >> guest_page_shift_4k);
}

void ShadowPageTable::Store(std::uint32_t page_index, ShadowPageEntry entry) noexcept {
  if (!entries_ || page_index >= virtual_page_count_4k) {
    return;
  }
  entries_[page_index].store(entry.raw, std::memory_order_release);
}

void ShadowPageTable::StoreAddress(std::uint32_t guest_address, ShadowPageEntry entry) noexcept {
  Store(guest_address >> guest_page_shift_4k, entry);
}

void ShadowPageTable::SetRange(std::uint32_t first_page, std::uint32_t page_count,
                               ShadowPageEntry entry) noexcept {
  if (!entries_ || first_page >= virtual_page_count_4k || page_count == 0U) {
    return;
  }
  const std::uint32_t max_count = virtual_page_count_4k - first_page;
  const std::uint32_t clamped = std::min(page_count, max_count);
  for (std::uint32_t i = 0U; i < clamped; ++i) {
    entries_[first_page + i].store(entry.raw, std::memory_order_release);
  }
}

PageAccess ShadowPageTable::ComputeHostPage16KUnion(std::uint32_t guest_address) const noexcept {
  if (!entries_) {
    return PageAccess::kNoAccess;
  }
  const std::uint32_t base_sub_page = (guest_address >> guest_page_shift_4k) & ~3U;
  PageAccess combined = PageAccess::kNoAccess;
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    const ShadowPageEntry entry = Load(base_sub_page + i);
    // [P1-MEM-06]: Any guarded 4 KiB sub-page (PAGE_GUARD or protect_zero) restricts the entire
    // 16 KiB host page to VM_PROT_NONE (intersection) so guarded accesses always trap in hardware
    // while valid sibling 4 KiB sub-pages are serviced transparently through the RW alias &
    // FastmemMmioTrampoline.
    if (entry.IsGuard()) {
      return PageAccess::kNoAccess;
    }
    if (entry.IsAllocated()) {
      // Only R/W contribute to host OS protections; X is purely logical in ShadowPageEntry.
      if (entry.IsReadable()) {
        combined = CombinePageAccess(combined, PageAccess::kReadOnly);
      }
      if (entry.IsWritable()) {
        combined = CombinePageAccess(combined, PageAccess::kWriteOnly);
      }
    }
  }
  return combined;
}

bool ShadowPageTable::HasGuardedSubPageInHostPage16K(std::uint32_t guest_address) const noexcept {
  if (!entries_) {
    return false;
  }
  const std::uint32_t base_sub_page = (guest_address >> guest_page_shift_4k) & ~3U;
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    if (Load(base_sub_page + i).IsGuard()) {
      return true;
    }
  }
  return false;
}

bool ShadowPageTable::HasMixedSubPageState(std::uint32_t guest_address) const noexcept {
  if (!entries_) {
    return false;
  }
  const std::uint32_t base_sub_page = (guest_address >> guest_page_shift_4k) & ~3U;
  const ShadowPageEntry first = Load(base_sub_page);
  for (std::uint32_t i = 1U; i < 4U; ++i) {
    const ShadowPageEntry current = Load(base_sub_page + i);
    if (current.Access() != first.Access() || current.IsAllocated() != first.IsAllocated() ||
        current.IsGuard() != first.IsGuard() ||
        current.HasTranslatedCode() != first.HasTranslatedCode()) {
      return true;
    }
  }
  return false;
}

void ShadowPageTable::UpdateHostPage16KMixedFlags(std::uint32_t guest_address) noexcept {
  if (!entries_) {
    return;
  }
  const std::uint32_t base_sub_page = (guest_address >> guest_page_shift_4k) & ~3U;
  const bool mixed = HasMixedSubPageState(guest_address);
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    (void)UpdateEntry(base_sub_page + i,
                      [mixed](ShadowPageEntry& entry) noexcept { entry.SetMixedHostPage(mixed); });
  }
}

void ShadowPageTable::MarkTranslatedCode(std::uint32_t guest_address, std::uint32_t size,
                                         std::uint32_t code_hash_24) noexcept {
  if (!entries_ || size == 0U) {
    return;
  }
  const std::uint64_t start = guest_address;
  const std::uint64_t end = std::min<std::uint64_t>(start + size, virtual_address_space_size);
  const auto first_page = static_cast<std::uint32_t>(start >> guest_page_shift_4k);
  const auto last_page = static_cast<std::uint32_t>((end - 1ULL) >> guest_page_shift_4k);

  for (std::uint32_t page = first_page; page <= last_page; ++page) {
    (void)UpdateEntry(page, [code_hash_24](ShadowPageEntry& entry) noexcept {
      entry.SetHasTranslatedCode(true);
      entry.SetCodeDirty(false);
      if (code_hash_24 != 0U) {
        entry.SetCodeHash24(code_hash_24);
      }
    });
  }

  const std::uint32_t first_host_page = first_page & ~3U;
  const std::uint32_t last_host_page = last_page & ~3U;
  for (std::uint32_t host_page = first_host_page; host_page <= last_host_page; host_page += 4U) {
    UpdateHostPage16KMixedFlags(host_page << guest_page_shift_4k);
  }
}

void ShadowPageTable::ClearTranslatedCode(std::uint32_t guest_address,
                                          std::uint32_t size) noexcept {
  if (!entries_ || size == 0U) {
    return;
  }
  const std::uint64_t start = guest_address;
  const std::uint64_t end = std::min<std::uint64_t>(start + size, virtual_address_space_size);
  const auto first_page = static_cast<std::uint32_t>(start >> guest_page_shift_4k);
  const auto last_page = static_cast<std::uint32_t>((end - 1ULL) >> guest_page_shift_4k);

  for (std::uint32_t page = first_page; page <= last_page; ++page) {
    (void)UpdateEntry(page, [](ShadowPageEntry& entry) noexcept {
      entry.SetHasTranslatedCode(false);
      entry.SetCodeDirty(false);
      entry.SetCodeHash24(0U);
    });
  }

  const std::uint32_t first_host_page = first_page & ~3U;
  const std::uint32_t last_host_page = last_page & ~3U;
  for (std::uint32_t host_page = first_host_page; host_page <= last_host_page; host_page += 4U) {
    UpdateHostPage16KMixedFlags(host_page << guest_page_shift_4k);
  }
}

DirtyTracker::DirtyTracker() noexcept {
  ResetAllClean();
}

void DirtyTracker::ResetAllClean() noexcept {
  for (auto& entry : dirty_pages_) {
    entry.store(clean_state, std::memory_order_relaxed);
  }
  std::atomic_thread_fence(std::memory_order_release);
}

void DirtyTracker::MarkAllDirty() noexcept {
  for (auto& entry : dirty_pages_) {
    entry.store(dirty_state, std::memory_order_relaxed);
  }
  std::atomic_thread_fence(std::memory_order_release);
}

void DirtyTracker::MarkRangeDirty(std::uint32_t phys_addr, std::uint32_t length) noexcept {
  if (length == 0U) {
    return;
  }
  const auto start = static_cast<std::uint64_t>(phys_addr & physical_address_mask);
  const std::uint64_t end = std::min<std::uint64_t>(start + length, physical_ram_size);
  if (start >= end) {
    return;
  }
  const auto first_page = static_cast<std::uint32_t>(start >> page_shift);
  const auto last_page = static_cast<std::uint32_t>((end - 1ULL) >> page_shift);

  std::atomic_thread_fence(std::memory_order_release);
  for (std::uint32_t page = first_page; page <= last_page; ++page) {
    dirty_pages_[page].store(dirty_state, std::memory_order_relaxed);
  }
  std::atomic_thread_fence(std::memory_order_release);
}

std::uint32_t DirtyTracker::FindNextDirtyPage(std::uint32_t first_page, std::uint32_t last_page,
                                              std::uint8_t bit) const noexcept {
  if (first_page > last_page || first_page >= page_count) {
    return last_page + 1U;
  }
  const std::uint32_t clamped_last = std::min(last_page, page_count - 1U);
  std::uint32_t page = first_page;

#if defined(__aarch64__) && !XELLO_HAS_TSAN
  const auto* bytes = reinterpret_cast<const std::uint8_t*>(dirty_pages_.data());
  const uint8x16_t vbit = vdupq_n_u8(bit);

  // Align up to 16-byte boundary before vectorized NEON scanning.
  if ((clamped_last - page) >= 15U) {
    while ((page & 15U) != 0U) {
      if ((dirty_pages_[page].load(std::memory_order_relaxed) & bit) == 0U) {
        return page;
      }
      ++page;
    }

    // 64-page (256 KiB guest RAM) NEON fast-skip: 4 x 16B loads combined with AND + vminvq_u8.
    while (page + 63U <= clamped_last) {
      const uint8x16_t v0 = vld1q_u8(bytes + page);
      const uint8x16_t v1 = vld1q_u8(bytes + page + 16U);
      const uint8x16_t v2 = vld1q_u8(bytes + page + 32U);
      const uint8x16_t v3 = vld1q_u8(bytes + page + 48U);
      const uint8x16_t combined = vandq_u8(vandq_u8(v0, v1), vandq_u8(v2, v3));
      if (vminvq_u8(vandq_u8(combined, vbit)) != 0U) {
        page += 64U;
        continue;
      }
      if (vminvq_u8(vandq_u8(v0, vbit)) == 0U) {
        return FindFirstDirtyIn16(v0, vbit, page);
      }
      if (vminvq_u8(vandq_u8(v1, vbit)) == 0U) {
        return FindFirstDirtyIn16(v1, vbit, page + 16U);
      }
      if (vminvq_u8(vandq_u8(v2, vbit)) == 0U) {
        return FindFirstDirtyIn16(v2, vbit, page + 32U);
      }
      return FindFirstDirtyIn16(v3, vbit, page + 48U);
    }

    // 16-page (64 KiB guest RAM) NEON fast-skip.
    while (page + 15U <= clamped_last) {
      const uint8x16_t v = vld1q_u8(bytes + page);
      if (vminvq_u8(vandq_u8(v, vbit)) != 0U) {
        page += 16U;
        continue;
      }
      return FindFirstDirtyIn16(v, vbit, page);
    }
  }

  // 8-page (32 KiB guest RAM) 64-bit word fast-skip.
  if (page + 7U <= clamped_last) {
    const std::uint64_t mask64 = 0x0101010101010101ULL * static_cast<std::uint64_t>(bit);
    const std::uint64_t word = LoadUnalignedU64(bytes + page);
    if ((word & mask64) == mask64) {
      page += 8U;
    } else {
      const std::uint64_t dirty_bits = (~word) & mask64;
      return page + (static_cast<std::uint32_t>(std::countr_zero(dirty_bits)) >> 3U);
    }
  }
#endif

  for (; page <= clamped_last; ++page) {
    if ((dirty_pages_[page].load(std::memory_order_relaxed) & bit) == 0U) {
      return page;
    }
  }
  return last_page + 1U;
}

bool DirtyTracker::HasDirtyPagesInRange(std::uint32_t phys_addr, std::uint32_t length,
                                        DirtyConsumer consumer) const noexcept {
  if (length == 0U) {
    return false;
  }
  const auto start = static_cast<std::uint64_t>(phys_addr & physical_address_mask);
  const std::uint64_t end = std::min<std::uint64_t>(start + length, physical_ram_size);
  if (start >= end) {
    return false;
  }
  const auto first_page = static_cast<std::uint32_t>(start >> page_shift);
  const auto last_page = static_cast<std::uint32_t>((end - 1ULL) >> page_shift);
  const std::uint8_t bit = DirtyConsumerBit(consumer);

  const bool found = FindNextDirtyPage(first_page, last_page, bit) <= last_page;
  std::atomic_thread_fence(std::memory_order_acquire);
  return found;
}

std::uint32_t DirtyTracker::HashBytes(const void* data, std::size_t length,
                                      std::uint32_t seed) noexcept {
  if (data == nullptr || length == 0U) {
    return seed;
  }

  const auto* ptr = static_cast<const std::uint8_t*>(data);
  std::uint32_t crc = ~seed;

  // 4-way parallel 4 KiB blocks for large textures/buffers.
  while (length >= 4096U) {
    crc = HashBlock4096Raw(ptr, crc);
    ptr += 4096U;
    length -= 4096U;
  }

  // 4-way parallel 1 KiB blocks.
  while (length >= 1024U) {
    crc = HashBlock1024Raw(ptr, crc);
    ptr += 1024U;
    length -= 1024U;
  }

  // Unrolled 64-byte hardware FEAT_CRC32 loop (8 x 8-byte __crc32cd per iteration).
  while (length >= 64U) {
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + 0U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + 8U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + 16U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + 24U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + 32U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + 40U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + 48U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + 56U));
    ptr += 64U;
    length -= 64U;
  }

  while (length >= 8U) {
    crc = __crc32cd(crc, LoadUnalignedU64(ptr));
    ptr += 8U;
    length -= 8U;
  }

  if (length >= 4U) {
    crc = __crc32cw(crc, LoadUnalignedU32(ptr));
    ptr += 4U;
    length -= 4U;
  }

  if (length >= 2U) {
    crc = __crc32ch(crc, LoadUnalignedU16(ptr));
    ptr += 2U;
    length -= 2U;
  }

  if (length >= 1U) {
    crc = __crc32cb(crc, *ptr);
  }

  return ~crc;
}

std::uint32_t DirtyTracker::HashPage4K(const void* page_data, std::uint32_t seed) noexcept {
  if (page_data == nullptr) {
    return seed;
  }
  return ~HashBlock4096Raw(static_cast<const std::uint8_t*>(page_data), ~seed);
}

}  // namespace xello::memory
