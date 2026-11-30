// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/memory/mmio.h"

#include <algorithm>
#include <mutex>
#include <utility>

namespace xmetal::memory {

bool MmioRegistry::RegisterRange(std::uint32_t base_address, std::uint32_t size,
                                 MmioReadCallback read_callback, MmioWriteCallback write_callback,
                                 std::string_view name) {
  if (size == 0U) {
    return false;
  }
  const std::uint64_t end_exclusive = static_cast<std::uint64_t>(base_address) + size;
  if (end_exclusive > 0x1'0000'0000ULL) {
    return false;
  }
  const auto end_inclusive = static_cast<std::uint32_t>(end_exclusive - 1ULL);

  std::unique_lock lock(mutex_);
  for (const auto& existing : ranges_) {
    const bool overlaps =
        end_inclusive >= existing.base_address && base_address <= existing.end_address_inclusive;
    if (overlaps) {
      return false;
    }
  }

  ranges_.push_back(MmioRangeEntry{
      .base_address = base_address,
      .end_address_inclusive = end_inclusive,
      .read_callback = std::move(read_callback),
      .write_callback = std::move(write_callback),
      .name = std::string(name),
  });

  std::ranges::sort(ranges_, [](const MmioRangeEntry& lhs, const MmioRangeEntry& rhs) {
    return lhs.base_address < rhs.base_address;
  });

  UpdateBoundsLocked();
  return true;
}

bool MmioRegistry::UnregisterRange(std::uint32_t base_address) {
  std::unique_lock lock(mutex_);
  const auto it = std::ranges::find_if(ranges_, [base_address](const MmioRangeEntry& entry) {
    return entry.base_address == base_address;
  });
  if (it == ranges_.end()) {
    return false;
  }
  ranges_.erase(it);
  UpdateBoundsLocked();
  return true;
}

void MmioRegistry::Clear() {
  std::unique_lock lock(mutex_);
  ranges_.clear();
  UpdateBoundsLocked();
}

bool MmioRegistry::IsMmioAddress(std::uint32_t guest_address) const {
  if (!MaybeMmioAddress(guest_address)) {
    return false;
  }
  std::shared_lock lock(mutex_);
  for (const auto& entry : ranges_) {
    if (guest_address < entry.base_address) {
      return false;
    }
    if (guest_address <= entry.end_address_inclusive) {
      return true;
    }
  }
  return false;
}

bool MmioRegistry::Read32(std::uint32_t guest_address, std::uint32_t* out_value) const {
  if (!MaybeMmioAddress(guest_address)) {
    return false;
  }

  MmioReadCallback callback;
  bool matched = false;
  {
    std::shared_lock lock(mutex_);
    for (const auto& entry : ranges_) {
      if (guest_address < entry.base_address) {
        break;
      }
      if (guest_address <= entry.end_address_inclusive) {
        callback = entry.read_callback;
        matched = true;
        break;
      }
    }
  }

  if (!matched) {
    return false;
  }

  const std::uint32_t result = callback ? callback(guest_address) : 0U;
  if (out_value != nullptr) {
    *out_value = result;
  }
  return true;
}

bool MmioRegistry::Write32(std::uint32_t guest_address, std::uint32_t value) const {
  if (!MaybeMmioAddress(guest_address)) {
    return false;
  }

  MmioWriteCallback callback;
  bool matched = false;
  {
    std::shared_lock lock(mutex_);
    for (const auto& entry : ranges_) {
      if (guest_address < entry.base_address) {
        break;
      }
      if (guest_address <= entry.end_address_inclusive) {
        callback = entry.write_callback;
        matched = true;
        break;
      }
    }
  }

  if (!matched) {
    return false;
  }

  if (callback) {
    callback(guest_address, value);
  }
  return true;
}

std::size_t MmioRegistry::MetadataBytes() const {
  std::shared_lock lock(mutex_);
  std::size_t total = sizeof(MmioRegistry) + (ranges_.capacity() * sizeof(MmioRangeEntry));
  for (const auto& entry : ranges_) {
    total += entry.name.capacity();
  }
  return total;
}

void MmioRegistry::UpdateBoundsLocked() noexcept {
  if (ranges_.empty()) {
    min_address_.store(0xFFFFFFFFU, std::memory_order_relaxed);
    max_address_.store(0U, std::memory_order_relaxed);
    range_count_.store(0U, std::memory_order_release);
    return;
  }

  min_address_.store(ranges_.front().base_address, std::memory_order_relaxed);
  max_address_.store(ranges_.back().end_address_inclusive, std::memory_order_relaxed);
  range_count_.store(ranges_.size(), std::memory_order_release);
}

}  // namespace xmetal::memory
