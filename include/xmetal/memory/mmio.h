// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <vector>

namespace xmetal::memory {

// Canonical Xbox 360 hardware MMIO address windows inside [0x7F000000, 0x7FFFFFFF].
inline constexpr std::uint32_t mmio_region_base = 0x7F000000U;
inline constexpr std::uint32_t mmio_region_size = 0x01000000U;

inline constexpr std::uint32_t xenos_gpu_mmio_base = 0x7FC80000U;
inline constexpr std::uint32_t xenos_gpu_mmio_size = 0x00020000U;

inline constexpr std::uint32_t xma_mmio_base = 0x7FEA0000U;
inline constexpr std::uint32_t xma_mmio_size = 0x00010000U;

// MMIO callbacks operate on host-endian 32-bit register values.
using MmioReadCallback = std::function<std::uint32_t(std::uint32_t guest_address)>;
using MmioWriteCallback = std::function<void(std::uint32_t guest_address, std::uint32_t value)>;

// Thread-safe registry mapping guest MMIO address windows (Xenos GPU, XMA, etc.) to callbacks.
class MmioRegistry {
 public:
  MmioRegistry() = default;
  ~MmioRegistry() = default;

  MmioRegistry(const MmioRegistry&) = delete;
  MmioRegistry& operator=(const MmioRegistry&) = delete;
  MmioRegistry(MmioRegistry&&) = delete;
  MmioRegistry& operator=(MmioRegistry&&) = delete;

  // Registers a non-overlapping MMIO address range [base_address, base_address + size).
  // Returns false if size == 0, range overflows 32-bit address space, or overlaps an existing
  // range.
  bool RegisterRange(std::uint32_t base_address, std::uint32_t size, MmioReadCallback read_callback,
                     MmioWriteCallback write_callback, std::string_view name = {});

  // Unregisters the range starting at base_address. Returns false if no matching range exists.
  bool UnregisterRange(std::uint32_t base_address);

  // Removes all registered ranges.
  void Clear();

  // Lock-free fast-path rejection check for normal guest RAM accesses.
  [[nodiscard]] inline bool MaybeMmioAddress(std::uint32_t guest_address) const noexcept {
    if (range_count_.load(std::memory_order_acquire) == 0U) {
      return false;
    }
    const std::uint32_t min_addr = min_address_.load(std::memory_order_relaxed);
    const std::uint32_t max_addr = max_address_.load(std::memory_order_relaxed);
    return guest_address >= min_addr && guest_address <= max_addr;
  }

  [[nodiscard]] bool IsMmioAddress(std::uint32_t guest_address) const;
  [[nodiscard]] bool Read32(std::uint32_t guest_address, std::uint32_t* out_value) const;
  [[nodiscard]] bool Write32(std::uint32_t guest_address, std::uint32_t value) const;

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
    std::string name;
  };

  void UpdateBoundsLocked() noexcept;

  mutable std::shared_mutex mutex_;
  std::vector<MmioRangeEntry> ranges_;
  std::atomic<std::size_t> range_count_{0U};
  std::atomic<std::uint32_t> min_address_{0xFFFFFFFFU};
  std::atomic<std::uint32_t> max_address_{0U};
};

}  // namespace xmetal::memory
