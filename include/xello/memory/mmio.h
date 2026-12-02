// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <vector>

namespace xello::memory {

// Canonical Xbox 360 hardware MMIO address windows inside [0x7F000000, 0x7FFFFFFF].
inline constexpr std::uint32_t mmio_region_base = 0x7F000000U;
inline constexpr std::uint32_t mmio_region_size = 0x01000000U;

inline constexpr std::uint32_t xenos_gpu_mmio_base = 0x7FC80000U;
inline constexpr std::uint32_t xenos_gpu_mmio_size = 0x00020000U;

inline constexpr std::uint32_t xma_mmio_base = 0x7FEA0000U;
inline constexpr std::uint32_t xma_mmio_size = 0x00010000U;

// MMIO callbacks operate on host-endian 32-bit register values (or explicit width-aware 8/16/32/64b
// host-endian values when registered via RegisterTypedRange).
using MmioReadCallback = std::function<std::uint32_t(std::uint32_t guest_address)>;
using MmioWriteCallback = std::function<void(std::uint32_t guest_address, std::uint32_t value)>;
using MmioTypedReadCallback =
    std::function<std::uint64_t(std::uint32_t guest_address, std::uint32_t byte_width)>;
using MmioTypedWriteCallback =
    std::function<void(std::uint32_t guest_address, std::uint64_t value, std::uint32_t byte_width)>;

// Thread-safe registry mapping guest MMIO address windows (Xenos GPU, XMA, etc.) to callbacks.
// Bounds are packed atomically into a single 64-bit word for race-free fast-path rejection, and
// each range is lifetime-managed via std::shared_ptr + an in-flight drain barrier on unregister.
class MmioRegistry {
 public:
  MmioRegistry() = default;
  ~MmioRegistry();

  MmioRegistry(const MmioRegistry&) = delete;
  MmioRegistry& operator=(const MmioRegistry&) = delete;
  MmioRegistry(MmioRegistry&&) = delete;
  MmioRegistry& operator=(MmioRegistry&&) = delete;

  // Registers a non-overlapping MMIO address range [base_address, base_address + size).
  // An optional lifetime_token (e.g., shared_ptr to the owning device) is retained across every
  // active callback invocation. Returns false if size == 0, range overflows 32-bit address space,
  // or overlaps an existing range.
  bool RegisterRange(std::uint32_t base_address, std::uint32_t size, MmioReadCallback read_callback,
                     MmioWriteCallback write_callback, std::string_view name = {},
                     std::shared_ptr<void> lifetime_token = {});

  // Registers a width-aware MMIO address range supporting native 8/16/32/64-bit callbacks.
  bool RegisterTypedRange(std::uint32_t base_address, std::uint32_t size,
                          MmioTypedReadCallback read_callback,
                          MmioTypedWriteCallback write_callback, std::string_view name = {},
                          std::shared_ptr<void> lifetime_token = {});

  // Unregisters the range starting at base_address and waits for any in-flight callbacks on other
  // threads targeting that range to complete before returning. Returns false if no matching range
  // exists.
  bool UnregisterRange(std::uint32_t base_address);

  // Removes all registered ranges and waits for any in-flight callbacks on other threads to drain.
  void Clear();

  // Lock-free fast-path rejection check for normal guest RAM accesses via a single atomic 64-bit
  // packed [min_address, max_address] load (zero torn or stale bounds across concurrent updates).
  [[nodiscard]] inline bool MaybeMmioAddress(std::uint32_t guest_address) const noexcept {
    const std::uint64_t packed = packed_bounds_.load(std::memory_order_acquire);
    const auto min_addr = static_cast<std::uint32_t>(packed);
    const auto max_addr = static_cast<std::uint32_t>(packed >> 32U);
    return guest_address >= min_addr && guest_address <= max_addr;
  }

  [[nodiscard]] bool IsMmioAddress(std::uint32_t guest_address) const;
  [[nodiscard]] bool HasTypedCallbacks(std::uint32_t guest_address) const;

  // Host-endian 8/16/32/64-bit MMIO accessors. When a range registers standard 32-bit callbacks,
  // 8/16-bit accesses perform big-endian lane extraction / read-modify-write on the containing
  // 32-bit word(s), and 64-bit accesses compose two big-endian-ordered 32-bit accesses.
  [[nodiscard]] bool Read8(std::uint32_t guest_address, std::uint8_t* out_value) const;
  [[nodiscard]] bool Read16(std::uint32_t guest_address, std::uint16_t* out_value) const;
  [[nodiscard]] bool Read32(std::uint32_t guest_address, std::uint32_t* out_value) const;
  [[nodiscard]] bool Read64(std::uint32_t guest_address, std::uint64_t* out_value) const;

  [[nodiscard]] bool Write8(std::uint32_t guest_address, std::uint8_t value) const;
  [[nodiscard]] bool Write16(std::uint32_t guest_address, std::uint16_t value) const;
  [[nodiscard]] bool Write32(std::uint32_t guest_address, std::uint32_t value) const;
  [[nodiscard]] bool Write64(std::uint32_t guest_address, std::uint64_t value) const;

  [[nodiscard]] std::size_t RangeCount() const noexcept {
    return range_count_.load(std::memory_order_acquire);
  }

  [[nodiscard]] std::size_t MetadataBytes() const;

 private:
  struct MmioRangeEntry {
    std::uint32_t base_address = 0U;
    std::uint32_t end_address_inclusive = 0U;
    MmioReadCallback read_callback;
    MmioWriteCallback write_callback;
    MmioTypedReadCallback typed_read_callback;
    MmioTypedWriteCallback typed_write_callback;
    std::string name;
    std::shared_ptr<void> lifetime_token;
    mutable std::atomic<std::uint32_t> in_flight{0U};
  };

  [[nodiscard]] std::shared_ptr<const MmioRangeEntry> AcquireEntry(
      std::uint32_t guest_address) const;
  bool InsertRangeEntry(std::shared_ptr<MmioRangeEntry> entry);

  // Low 32 bits = min_address, high 32 bits = max_address (inclusive).
  // Sentinel min=0xFFFFFFFF, max=0 guarantees (addr >= min && addr <= max) is always false.
  static constexpr std::uint64_t empty_bounds = 0x00000000FFFFFFFFULL;

  [[nodiscard]] static constexpr std::uint64_t PackBounds(std::uint32_t min_addr,
                                                          std::uint32_t max_addr) noexcept {
    return static_cast<std::uint64_t>(min_addr) | (static_cast<std::uint64_t>(max_addr) << 32U);
  }

  static void DrainEntry(const std::shared_ptr<MmioRangeEntry>& entry) noexcept;
  void UpdateBoundsLocked() noexcept;

  mutable std::shared_mutex mutex_;
  std::vector<std::shared_ptr<MmioRangeEntry>> ranges_;
  std::atomic<std::size_t> range_count_{0U};
  std::atomic<std::uint64_t> packed_bounds_{empty_bounds};
};

}  // namespace xello::memory
