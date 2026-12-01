// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/memory/mmio.h"

#include <algorithm>
#include <mutex>
#include <utility>

namespace xello::memory {

namespace {

// Thread-local stack of MMIO range entries actively executing callbacks on the current thread,
// allowing re-entrant self-UnregisterRange() inside a callback without deadlocking on its own
// in-flight drain barrier.
struct ActiveMmioScope {
  const void* entry = nullptr;
  const ActiveMmioScope* prev = nullptr;

  static thread_local const ActiveMmioScope* head;

  explicit ActiveMmioScope(const void* active_entry) noexcept : entry(active_entry), prev(head) {
    head = this;
  }
  ~ActiveMmioScope() { head = prev; }

  ActiveMmioScope(const ActiveMmioScope&) = delete;
  ActiveMmioScope& operator=(const ActiveMmioScope&) = delete;

  [[nodiscard]] static bool Contains(const void* target) noexcept {
    for (const ActiveMmioScope* cur = head; cur != nullptr; cur = cur->prev) {
      if (cur->entry == target) {
        return true;
      }
    }
    return false;
  }
};

thread_local const ActiveMmioScope* ActiveMmioScope::head = nullptr;

}  // namespace

MmioRegistry::~MmioRegistry() {
  Clear();
}

void MmioRegistry::DrainEntry(const std::shared_ptr<MmioRangeEntry>& entry) noexcept {
  if (!entry || ActiveMmioScope::Contains(entry.get())) {
    return;
  }
  std::uint32_t count = entry->in_flight.load(std::memory_order_acquire);
  while (count != 0U) {
    entry->in_flight.wait(count, std::memory_order_acquire);
    count = entry->in_flight.load(std::memory_order_acquire);
  }
}

bool MmioRegistry::RegisterRange(std::uint32_t base_address, std::uint32_t size,
                                 MmioReadCallback read_callback, MmioWriteCallback write_callback,
                                 std::string_view name, std::shared_ptr<void> lifetime_token) {
  if (size == 0U) {
    return false;
  }
  const std::uint64_t end_exclusive = static_cast<std::uint64_t>(base_address) + size;
  if (end_exclusive > 0x1'0000'0000ULL) {
    return false;
  }
  const auto end_inclusive = static_cast<std::uint32_t>(end_exclusive - 1ULL);

  auto entry = std::make_shared<MmioRangeEntry>();
  entry->base_address = base_address;
  entry->end_address_inclusive = end_inclusive;
  entry->read_callback = std::move(read_callback);
  entry->write_callback = std::move(write_callback);
  entry->name = std::string(name);
  entry->lifetime_token = std::move(lifetime_token);

  std::unique_lock lock(mutex_);
  for (const auto& existing : ranges_) {
    const bool overlaps =
        end_inclusive >= existing->base_address && base_address <= existing->end_address_inclusive;
    if (overlaps) {
      return false;
    }
  }

  ranges_.push_back(std::move(entry));

  std::ranges::sort(ranges_, [](const std::shared_ptr<MmioRangeEntry>& lhs,
                                const std::shared_ptr<MmioRangeEntry>& rhs) {
    return lhs->base_address < rhs->base_address;
  });

  UpdateBoundsLocked();
  return true;
}

bool MmioRegistry::UnregisterRange(std::uint32_t base_address) {
  std::shared_ptr<MmioRangeEntry> removed;
  {
    std::unique_lock lock(mutex_);
    const auto it =
        std::ranges::find_if(ranges_, [base_address](const std::shared_ptr<MmioRangeEntry>& entry) {
          return entry->base_address == base_address;
        });
    if (it == ranges_.end()) {
      return false;
    }
    removed = std::move(*it);
    ranges_.erase(it);
    UpdateBoundsLocked();
  }

  // Drain any concurrently executing callbacks outside mutex_ so re-entrant MMIO dispatch cannot
  // deadlock and device teardown cannot UAF an active callback.
  DrainEntry(removed);
  return true;
}

void MmioRegistry::Clear() {
  std::vector<std::shared_ptr<MmioRangeEntry>> removed;
  {
    std::unique_lock lock(mutex_);
    removed.swap(ranges_);
    UpdateBoundsLocked();
  }

  for (const auto& entry : removed) {
    DrainEntry(entry);
  }
}

bool MmioRegistry::IsMmioAddress(std::uint32_t guest_address) const {
  if (!MaybeMmioAddress(guest_address)) {
    return false;
  }
  std::shared_lock lock(mutex_);
  for (const auto& entry : ranges_) {
    if (guest_address < entry->base_address) {
      return false;
    }
    if (guest_address <= entry->end_address_inclusive) {
      return true;
    }
  }
  return false;
}

bool MmioRegistry::Read32(std::uint32_t guest_address, std::uint32_t* out_value) const {
  if (!MaybeMmioAddress(guest_address)) {
    return false;
  }

  std::shared_ptr<const MmioRangeEntry> matched_entry;
  {
    std::shared_lock lock(mutex_);
    for (const auto& entry : ranges_) {
      if (guest_address < entry->base_address) {
        break;
      }
      if (guest_address <= entry->end_address_inclusive) {
        entry->in_flight.fetch_add(1U, std::memory_order_acq_rel);
        matched_entry = entry;
        break;
      }
    }
  }

  if (!matched_entry) {
    return false;
  }

  struct InFlightGuard {
    std::shared_ptr<const MmioRangeEntry> entry;
    ActiveMmioScope scope;

    explicit InFlightGuard(std::shared_ptr<const MmioRangeEntry> active_entry) noexcept
        : entry(std::move(active_entry)), scope(entry.get()) {}
    ~InFlightGuard() {
      if (entry->in_flight.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
        entry->in_flight.notify_all();
      }
    }

    InFlightGuard(const InFlightGuard&) = delete;
    InFlightGuard& operator=(const InFlightGuard&) = delete;
  };

  InFlightGuard guard(std::move(matched_entry));
  const std::uint32_t result =
      guard.entry->read_callback ? guard.entry->read_callback(guest_address) : 0U;
  if (out_value != nullptr) {
    *out_value = result;
  }
  return true;
}

bool MmioRegistry::Write32(std::uint32_t guest_address, std::uint32_t value) const {
  if (!MaybeMmioAddress(guest_address)) {
    return false;
  }

  std::shared_ptr<const MmioRangeEntry> matched_entry;
  {
    std::shared_lock lock(mutex_);
    for (const auto& entry : ranges_) {
      if (guest_address < entry->base_address) {
        break;
      }
      if (guest_address <= entry->end_address_inclusive) {
        entry->in_flight.fetch_add(1U, std::memory_order_acq_rel);
        matched_entry = entry;
        break;
      }
    }
  }

  if (!matched_entry) {
    return false;
  }

  struct InFlightGuard {
    std::shared_ptr<const MmioRangeEntry> entry;
    ActiveMmioScope scope;

    explicit InFlightGuard(std::shared_ptr<const MmioRangeEntry> active_entry) noexcept
        : entry(std::move(active_entry)), scope(entry.get()) {}
    ~InFlightGuard() {
      if (entry->in_flight.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
        entry->in_flight.notify_all();
      }
    }

    InFlightGuard(const InFlightGuard&) = delete;
    InFlightGuard& operator=(const InFlightGuard&) = delete;
  };

  InFlightGuard guard(std::move(matched_entry));
  if (guard.entry->write_callback) {
    guard.entry->write_callback(guest_address, value);
  }
  return true;
}

std::size_t MmioRegistry::MetadataBytes() const {
  std::shared_lock lock(mutex_);
  std::size_t total =
      sizeof(MmioRegistry) + (ranges_.capacity() * sizeof(std::shared_ptr<MmioRangeEntry>));
  for (const auto& entry : ranges_) {
    total += sizeof(MmioRangeEntry) + entry->name.capacity();
  }
  return total;
}

void MmioRegistry::UpdateBoundsLocked() noexcept {
  if (ranges_.empty()) {
    packed_bounds_.store(empty_bounds, std::memory_order_release);
    range_count_.store(0U, std::memory_order_release);
    return;
  }

  const std::uint64_t packed =
      PackBounds(ranges_.front()->base_address, ranges_.back()->end_address_inclusive);
  packed_bounds_.store(packed, std::memory_order_release);
  range_count_.store(ranges_.size(), std::memory_order_release);
}

}  // namespace xello::memory
