// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>

namespace xello::memory {

// Core Xbox 360 and Apple Silicon memory geometry constants.
inline constexpr std::uint32_t guest_page_size_4k = 0x1000U;
inline constexpr std::uint32_t guest_page_shift_4k = 12U;
inline constexpr std::uint32_t host_page_size_16k = 0x4000U;
inline constexpr std::uint32_t host_page_shift_16k = 14U;
inline constexpr std::uint32_t guest_page_size_64k = 0x10000U;
inline constexpr std::uint32_t guest_page_size_16m = 0x1000000U;
inline constexpr std::uint32_t cache_line_bytes = 128U;

inline constexpr std::uint64_t physical_ram_size = 512ULL * 1024ULL * 1024ULL;
inline constexpr std::uint32_t physical_address_mask = 0x1FFFFFFFU;
inline constexpr std::uint32_t physical_page_count_4k =
    static_cast<std::uint32_t>(physical_ram_size / guest_page_size_4k);  // 131,072

inline constexpr std::uint64_t virtual_address_space_size = 0x1'0000'0000ULL;  // 4 GiB
inline constexpr std::uint64_t virtual_guard_tail_size = host_page_size_16k;   // 16 KiB
inline constexpr std::uint64_t virtual_reservation_size =
    virtual_address_space_size + virtual_guard_tail_size;  // 4 GiB + 16 KiB
inline constexpr std::uint32_t virtual_page_count_4k =
    static_cast<std::uint32_t>(virtual_address_space_size / guest_page_size_4k);  // 1,048,576

inline constexpr std::uint32_t physical_mirror_64k_base = 0xA0000000U;
inline constexpr std::uint32_t physical_mirror_16m_base = 0xC0000000U;
inline constexpr std::uint32_t physical_mirror_4k_base = 0xE0000000U;
inline constexpr std::uint32_t physical_mirror_4k_offset = 0x1000U;

inline constexpr std::size_t max_metadata_budget_bytes = 8ULL * 1024ULL * 1024ULL;  // 8 MiB

// Logical guest 4 KiB page access permissions.
// Note: Host virtual RAM pages NEVER receive VM_PROT_EXECUTE (guest PPC64 code executes from
// MAP_JIT after translation; Execute bits are tracked strictly in ShadowPageEntry).
enum class PageAccess : std::uint8_t {
  kNoAccess = 0x0U,
  kReadOnly = 0x1U,
  kWriteOnly = 0x2U,
  kReadWrite = 0x3U,
  kExecute = 0x4U,
  kExecuteRead = 0x5U,
  kExecuteReadWrite = 0x7U,
};

[[nodiscard]] constexpr bool HasReadAccess(PageAccess access) noexcept {
  return (static_cast<std::uint8_t>(access) & static_cast<std::uint8_t>(PageAccess::kReadOnly)) !=
         0U;
}

[[nodiscard]] constexpr bool HasWriteAccess(PageAccess access) noexcept {
  return (static_cast<std::uint8_t>(access) & static_cast<std::uint8_t>(PageAccess::kWriteOnly)) !=
         0U;
}

[[nodiscard]] constexpr bool HasExecuteAccess(PageAccess access) noexcept {
  return (static_cast<std::uint8_t>(access) & static_cast<std::uint8_t>(PageAccess::kExecute)) !=
         0U;
}

[[nodiscard]] constexpr PageAccess CombinePageAccess(PageAccess lhs, PageAccess rhs) noexcept {
  return static_cast<PageAccess>(static_cast<std::uint8_t>(lhs) | static_cast<std::uint8_t>(rhs));
}

// Compact 4-byte per-4 KiB logical guest page metadata entry.
// 1,048,576 entries cover the entire 4 GiB guest virtual address space in exactly 4 MiB.
struct ShadowPageEntry {
  static constexpr std::uint32_t access_mask = 0x00000007U;
  static constexpr std::uint32_t allocated_bit = 1U << 3U;
  static constexpr std::uint32_t has_translated_code_bit = 1U << 4U;
  static constexpr std::uint32_t guard_bit = 1U << 5U;
  static constexpr std::uint32_t mixed_host_page_bit = 1U << 6U;
  static constexpr std::uint32_t code_dirty_bit = 1U << 7U;
  static constexpr std::uint32_t code_hash_shift = 8U;
  static constexpr std::uint32_t code_hash_mask = 0x00FFFFFFU;

  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr PageAccess Access() const noexcept {
    return static_cast<PageAccess>(raw & access_mask);
  }

  constexpr void SetAccess(PageAccess access) noexcept {
    raw = (raw & ~access_mask) | (static_cast<std::uint32_t>(access) & access_mask);
  }

  [[nodiscard]] constexpr bool IsReadable() const noexcept { return HasReadAccess(Access()); }
  [[nodiscard]] constexpr bool IsWritable() const noexcept { return HasWriteAccess(Access()); }
  [[nodiscard]] constexpr bool IsExecutable() const noexcept { return HasExecuteAccess(Access()); }

  [[nodiscard]] constexpr bool IsAllocated() const noexcept { return (raw & allocated_bit) != 0U; }

  constexpr void SetAllocated(bool allocated) noexcept {
    raw = allocated ? (raw | allocated_bit) : (raw & ~allocated_bit);
  }

  [[nodiscard]] constexpr bool HasTranslatedCode() const noexcept {
    return (raw & has_translated_code_bit) != 0U;
  }

  constexpr void SetHasTranslatedCode(bool has_code) noexcept {
    raw = has_code ? (raw | has_translated_code_bit) : (raw & ~has_translated_code_bit);
  }

  [[nodiscard]] constexpr bool IsGuard() const noexcept { return (raw & guard_bit) != 0U; }

  constexpr void SetGuard(bool guard) noexcept {
    raw = guard ? (raw | guard_bit) : (raw & ~guard_bit);
  }

  [[nodiscard]] constexpr bool IsMixedHostPage() const noexcept {
    return (raw & mixed_host_page_bit) != 0U;
  }

  constexpr void SetMixedHostPage(bool mixed) noexcept {
    raw = mixed ? (raw | mixed_host_page_bit) : (raw & ~mixed_host_page_bit);
  }

  [[nodiscard]] constexpr bool IsCodeDirty() const noexcept { return (raw & code_dirty_bit) != 0U; }

  constexpr void SetCodeDirty(bool dirty) noexcept {
    raw = dirty ? (raw | code_dirty_bit) : (raw & ~code_dirty_bit);
  }

  [[nodiscard]] constexpr std::uint32_t CodeHash24() const noexcept {
    return (raw >> code_hash_shift) & code_hash_mask;
  }

  constexpr void SetCodeHash24(std::uint32_t hash) noexcept {
    raw =
        (raw & ~(code_hash_mask << code_hash_shift)) | ((hash & code_hash_mask) << code_hash_shift);
  }

  [[nodiscard]] constexpr bool operator==(const ShadowPageEntry& other) const noexcept = default;
};

static_assert(sizeof(ShadowPageEntry) == 4U, "ShadowPageEntry must be exactly 4 bytes");
static_assert(alignof(ShadowPageEntry) == 4U, "ShadowPageEntry must be 4-byte aligned");
static_assert(std::is_trivially_copyable_v<ShadowPageEntry>,
              "ShadowPageEntry must be trivially copyable");

// Lock-free 4 MiB shadow table covering all 1,048,576 4 KiB pages in the 4 GiB guest VA space.
class ShadowPageTable {
 public:
  ShadowPageTable();
  ~ShadowPageTable() = default;

  ShadowPageTable(const ShadowPageTable&) = delete;
  ShadowPageTable& operator=(const ShadowPageTable&) = delete;
  ShadowPageTable(ShadowPageTable&&) noexcept = default;
  ShadowPageTable& operator=(ShadowPageTable&&) noexcept = default;

  void Clear() noexcept;

  [[nodiscard]] ShadowPageEntry Load(std::uint32_t page_index) const noexcept;
  [[nodiscard]] ShadowPageEntry LoadAddress(std::uint32_t guest_address) const noexcept;

  void Store(std::uint32_t page_index, ShadowPageEntry entry) noexcept;
  void StoreAddress(std::uint32_t guest_address, ShadowPageEntry entry) noexcept;
  void SetRange(std::uint32_t first_page, std::uint32_t page_count, ShadowPageEntry entry) noexcept;

  // Atomically applies `transform(ShadowPageEntry&)` to the 4 KiB shadow entry at `page_index`
  // via a lock-free compare_exchange_weak (acq_rel) CAS loop so concurrent protection updates,
  // mixed-page flag maintenance, and JIT/AOT SMC marks never drop bits.
  // If `transform` returns `bool` and returns `false`, the update is aborted without writing.
  // Returns the prior ShadowPageEntry observed before the update.
  template <typename Fn>
  ShadowPageEntry UpdateEntry(std::uint32_t page_index, Fn&& transform) noexcept {
    if (!entries_ || page_index >= virtual_page_count_4k) {
      return ShadowPageEntry{};
    }
    auto& slot = entries_[page_index];
    std::uint32_t expected = slot.load(std::memory_order_acquire);
    for (;;) {
      ShadowPageEntry current{expected};
      ShadowPageEntry updated{expected};
      if constexpr (std::is_same_v<std::invoke_result_t<Fn&, ShadowPageEntry&>, bool>) {
        if (!transform(updated)) {
          return current;
        }
      } else {
        transform(updated);
      }
      if (updated.raw == expected) {
        return current;
      }
      if (slot.compare_exchange_weak(expected, updated.raw, std::memory_order_acq_rel,
                                     std::memory_order_acquire)) {
        return current;
      }
    }
  }

  template <typename Fn>
  ShadowPageEntry UpdateAddress(std::uint32_t guest_address, Fn&& transform) noexcept {
    return UpdateEntry(guest_address >> guest_page_shift_4k, std::forward<Fn>(transform));
  }

  // Computes the host-level R/W protection across the 4 constituent 4 KiB guest pages inside the
  // 16 KiB host page containing guest_address (restricting to kNoAccess intersection whenever any
  // constituent 4 KiB sub-page has IsGuard() active), and updates their mixed-host-page flags.
  [[nodiscard]] PageAccess ComputeHostPage16KUnion(std::uint32_t guest_address) const noexcept;
  [[nodiscard]] bool HasGuardedSubPageInHostPage16K(std::uint32_t guest_address) const noexcept;
  [[nodiscard]] bool HasMixedSubPageState(std::uint32_t guest_address) const noexcept;
  void UpdateHostPage16KMixedFlags(std::uint32_t guest_address) noexcept;

  // Marks or clears JIT/AOT translated code ownership and 24-bit CRC32 code tags for SMC tracking.
  void MarkTranslatedCode(std::uint32_t guest_address, std::uint32_t size,
                          std::uint32_t code_hash_24 = 0U) noexcept;
  void ClearTranslatedCode(std::uint32_t guest_address, std::uint32_t size) noexcept;

  [[nodiscard]] static constexpr std::size_t PageCount() noexcept { return virtual_page_count_4k; }
  [[nodiscard]] static constexpr std::size_t MetadataBytes() noexcept {
    return sizeof(ShadowPageEntry) * virtual_page_count_4k;
  }

 private:
  static_assert(sizeof(std::atomic<std::uint32_t>) == sizeof(ShadowPageEntry),
                "Atomic backing must preserve 4-byte ShadowPageEntry footprint");
  static_assert(std::atomic<std::uint32_t>::is_always_lock_free,
                "ShadowPageTable entries must be lock-free on ARM64");

  std::unique_ptr<std::atomic<std::uint32_t>[]> entries_;
};

// Independent dirty-page consumers sharing each active-low byte in DirtyTracker (BUG-06).
// Bit i == 0 means dirty for consumer i; bit i == 1 means clean for consumer i.
// Inline ARM64 JIT `STLRB WZR` writes 0x00, marking ALL 8 consumers dirty at zero extra cost,
// while each consumer independently claims cleanliness via atomic `fetch_or(bit, acq_rel)`.
enum class DirtyConsumer : std::uint8_t {
  kTextureCache = 0U,
  kVertexBufferCache = 1U,
  kIndexBufferCache = 2U,
  kShaderCache = 3U,
  kSmcValidator = 4U,
  kAux0 = 5U,
  kAux1 = 6U,
  kAux2 = 7U,
};

inline constexpr std::uint32_t dirty_consumer_count = 8U;

[[nodiscard]] constexpr std::uint8_t DirtyConsumerBit(DirtyConsumer consumer) noexcept {
  return static_cast<std::uint8_t>(1U << (static_cast<std::uint8_t>(consumer) & 7U));
}

// 128 KiB byte-per-page 4 KiB physical dirty bitmask (0 = dirty for all, 0xFF = clean for all) +
// FEAT_CRC32 hasher. Designed for lock-free inline ARM64 STLRB WZR dirty marks from 6 concurrent
// guest threads and race-free per-consumer LDSETALB (fetch_or(bit, acq_rel)) consumption.
class alignas(cache_line_bytes) DirtyTracker {
 public:
  static constexpr std::uint8_t dirty_state = 0x00U;
  static constexpr std::uint8_t clean_state = 0xFFU;
  static constexpr std::uint32_t page_size = guest_page_size_4k;
  static constexpr std::uint32_t page_shift = guest_page_shift_4k;
  static constexpr std::uint32_t page_count = physical_page_count_4k;

  DirtyTracker() noexcept;
  ~DirtyTracker() = default;

  DirtyTracker(const DirtyTracker&) = delete;
  DirtyTracker& operator=(const DirtyTracker&) = delete;
  DirtyTracker(DirtyTracker&&) = delete;
  DirtyTracker& operator=(DirtyTracker&&) = delete;

  // Initializes every 4 KiB physical page byte to 0xFF (clean for all 8 consumers).
  void ResetAllClean() noexcept;
  // Marks every 4 KiB physical page byte to 0x00 (dirty for all 8 consumers).
  void MarkAllDirty() noexcept;

  // Marks a single 4 KiB physical page dirty (0x00 for all consumers) using release ordering.
  inline void MarkPageDirty(std::uint32_t page_index) noexcept {
    if (page_index < page_count) {
      dirty_pages_[page_index].store(dirty_state, std::memory_order_release);
    }
  }

  // Relaxed dirty mark (equivalent to inline JIT STRB WZR when caller emits explicit DMB ISHST).
  inline void MarkPageDirtyRelaxed(std::uint32_t page_index) noexcept {
    if (page_index < page_count) {
      dirty_pages_[page_index].store(dirty_state, std::memory_order_relaxed);
    }
  }

  inline void MarkPhysicalAddressDirty(std::uint32_t phys_addr) noexcept {
    const std::uint32_t page_index = (phys_addr & physical_address_mask) >> page_shift;
    dirty_pages_[page_index].store(dirty_state, std::memory_order_release);
  }

  // Marks all 4 KiB physical pages intersecting [phys_addr, phys_addr + length) dirty.
  void MarkRangeDirty(std::uint32_t phys_addr, std::uint32_t length) noexcept;

  [[nodiscard]] inline bool IsPageDirty(
      std::uint32_t page_index,
      DirtyConsumer consumer = DirtyConsumer::kTextureCache) const noexcept {
    const std::uint8_t bit = DirtyConsumerBit(consumer);
    return page_index < page_count &&
           (dirty_pages_[page_index].load(std::memory_order_acquire) & bit) == 0U;
  }

  [[nodiscard]] bool HasDirtyPagesInRange(
      std::uint32_t phys_addr, std::uint32_t length,
      DirtyConsumer consumer = DirtyConsumer::kTextureCache) const noexcept;

  // Atomically transitions `consumer`'s bit from dirty (0) -> clean (1) via LDSETALB
  // (fetch_or(bit, acq_rel)) BEFORE the caller hashes the page, guaranteeing no concurrent CPU
  // store is ever lost and independent consumers never blind each other (BUG-06).
  [[nodiscard]] inline bool ConsumeDirtyPage(
      std::uint32_t page_index, DirtyConsumer consumer = DirtyConsumer::kTextureCache) noexcept {
    if (page_index >= page_count) {
      return false;
    }
    const std::uint8_t bit = DirtyConsumerBit(consumer);
    if ((dirty_pages_[page_index].load(std::memory_order_relaxed) & bit) != 0U) {
      return false;
    }
    return (dirty_pages_[page_index].fetch_or(bit, std::memory_order_acq_rel) & bit) == 0U;
  }

  // Consumes all dirty 4 KiB physical pages in [phys_addr, phys_addr + length) (clamped to the
  // 512 MiB physical space) for `consumer`, invoking callback(page_index) for each consumed page.
  // Returns the number of dirty pages consumed.
  template <typename Callback>
  std::uint32_t ConsumeDirtyPagesInRange(std::uint32_t phys_addr, std::uint32_t length,
                                         Callback&& callback,
                                         DirtyConsumer consumer = DirtyConsumer::kTextureCache) {
    if (length == 0U) {
      return 0U;
    }
    const auto start = static_cast<std::uint64_t>(phys_addr & physical_address_mask);
    const std::uint64_t end = std::min<std::uint64_t>(start + length, physical_ram_size);
    if (start >= end) {
      return 0U;
    }
    const auto first_page = static_cast<std::uint32_t>(start >> page_shift);
    const auto last_page = static_cast<std::uint32_t>((end - 1ULL) >> page_shift);

    const std::uint8_t bit = DirtyConsumerBit(consumer);
    std::uint32_t consumed = 0U;
    if ((last_page - first_page) < 8U) {
      for (std::uint32_t page = first_page; page <= last_page; ++page) {
        if (ConsumeDirtyPage(page, consumer)) {
          callback(page);
          ++consumed;
        }
      }
      return consumed;
    }

    for (std::uint32_t page = FindNextDirtyPage(first_page, last_page, bit); page <= last_page;
         page = FindNextDirtyPage(page + 1U, last_page, bit)) {
      if (ConsumeDirtyPage(page, consumer)) {
        callback(page);
        ++consumed;
      }
    }
    return consumed;
  }

  // Raw 128-byte aligned pointer to the 131,072-byte table for ARM64 JIT register x22 pinning.
  [[nodiscard]] std::uint8_t* RawTableData() noexcept {
    return reinterpret_cast<std::uint8_t*>(dirty_pages_.data());
  }

  [[nodiscard]] const std::uint8_t* RawTableData() const noexcept {
    return reinterpret_cast<const std::uint8_t*>(dirty_pages_.data());
  }

  [[nodiscard]] static constexpr std::size_t MetadataBytes() noexcept {
    return sizeof(dirty_pages_);
  }

  // Hardware FEAT_CRC32 (CRC32C / __crc32cd) sub-page content hashing (> 8 GB/s per core on M6).
  [[nodiscard]] static std::uint32_t HashBytes(const void* data, std::size_t length,
                                               std::uint32_t seed = 0U) noexcept;
  [[nodiscard]] static std::uint32_t HashPage4K(const void* page_data,
                                                std::uint32_t seed = 0U) noexcept;

 private:
  // NEON 64-byte / 16-byte vectorized fast-skip returning the lowest page in [first_page,
  // last_page] whose active-low `bit` is 0 (dirty), or `last_page + 1U` if all pages are clean.
  [[nodiscard]] std::uint32_t FindNextDirtyPage(std::uint32_t first_page, std::uint32_t last_page,
                                                std::uint8_t bit) const noexcept;

  static_assert(sizeof(std::atomic<std::uint8_t>) == 1U,
                "DirtyTracker byte entries must be 1 byte each");
  static_assert(alignof(std::atomic<std::uint8_t>) == 1U,
                "DirtyTracker byte entries must have 1-byte alignment");
  static_assert(std::atomic<std::uint8_t>::is_always_lock_free,
                "DirtyTracker byte entries must be lock-free on ARM64");

  alignas(cache_line_bytes) std::array<std::atomic<std::uint8_t>, page_count> dirty_pages_{};
};

}  // namespace xello::memory
