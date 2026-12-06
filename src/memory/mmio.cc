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

bool MmioRegistry::InsertRangeEntry(std::shared_ptr<MmioRangeEntry> entry) {
  std::unique_lock lock(mutex_);
  for (const auto& existing : ranges_) {
    const bool overlaps = entry->end_address_inclusive >= existing->base_address &&
                          entry->base_address <= existing->end_address_inclusive;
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

  auto entry = std::make_shared<MmioRangeEntry>();
  entry->base_address = base_address;
  entry->end_address_inclusive = static_cast<std::uint32_t>(end_exclusive - 1ULL);
  entry->read_callback = std::move(read_callback);
  entry->write_callback = std::move(write_callback);
  entry->name = std::string(name);
  entry->lifetime_token = std::move(lifetime_token);
  return InsertRangeEntry(std::move(entry));
}

bool MmioRegistry::RegisterTypedRange(std::uint32_t base_address, std::uint32_t size,
                                      MmioTypedReadCallback read_callback,
                                      MmioTypedWriteCallback write_callback, std::string_view name,
                                      std::shared_ptr<void> lifetime_token) {
  if (size == 0U) {
    return false;
  }
  const std::uint64_t end_exclusive = static_cast<std::uint64_t>(base_address) + size;
  if (end_exclusive > 0x1'0000'0000ULL) {
    return false;
  }

  auto entry = std::make_shared<MmioRangeEntry>();
  entry->base_address = base_address;
  entry->end_address_inclusive = static_cast<std::uint32_t>(end_exclusive - 1ULL);
  entry->typed_read_callback = std::move(read_callback);
  entry->typed_write_callback = std::move(write_callback);
  entry->name = std::string(name);
  entry->lifetime_token = std::move(lifetime_token);
  return InsertRangeEntry(std::move(entry));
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

std::shared_ptr<const MmioRegistry::MmioRangeEntry> MmioRegistry::AcquireEntry(
    std::uint32_t guest_address) const {
  if (!MaybeMmioAddress(guest_address)) {
    return nullptr;
  }
  std::shared_lock lock(mutex_);
  for (const auto& entry : ranges_) {
    if (guest_address < entry->base_address) {
      break;
    }
    if (guest_address <= entry->end_address_inclusive) {
      entry->in_flight.fetch_add(1U, std::memory_order_acq_rel);
      return entry;
    }
  }
  return nullptr;
}

bool MmioRegistry::HasTypedCallbacks(std::uint32_t guest_address) const {
  if (!MaybeMmioAddress(guest_address)) {
    return false;
  }
  std::shared_lock lock(mutex_);
  for (const auto& entry : ranges_) {
    if (guest_address < entry->base_address) {
      return false;
    }
    if (guest_address <= entry->end_address_inclusive) {
      return static_cast<bool>(entry->typed_read_callback) ||
             static_cast<bool>(entry->typed_write_callback);
    }
  }
  return false;
}

bool MmioRegistry::Read8(std::uint32_t guest_address, std::uint8_t* out_value) const {
  auto matched_entry = AcquireEntry(guest_address);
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
  std::uint8_t result = 0U;
  if (guard.entry->typed_read_callback) {
    result = static_cast<std::uint8_t>(guard.entry->typed_read_callback(guest_address, 1U) & 0xFFU);
  } else if (guard.entry->read_callback) {
    const std::uint32_t aligned = guest_address & ~3U;
    const std::uint32_t shift = (3U - (guest_address & 3U)) * 8U;
    result = static_cast<std::uint8_t>((guard.entry->read_callback(aligned) >> shift) & 0xFFU);
  }
  if (out_value != nullptr) {
    *out_value = result;
  }
  return true;
}

bool MmioRegistry::Read16(std::uint32_t guest_address, std::uint16_t* out_value) const {
  auto matched_entry = AcquireEntry(guest_address);
  if (!matched_entry) {
    if (guest_address < 0xFFFFFFFFU && IsMmioAddress(guest_address + 1U)) {
      std::uint8_t lo = 0U;
      (void)Read8(guest_address + 1U, &lo);
      if (out_value != nullptr) {
        *out_value = lo;
      }
      return true;
    }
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

  if (matched_entry->typed_read_callback) {
    InFlightGuard guard(std::move(matched_entry));
    const auto result =
        static_cast<std::uint16_t>(guard.entry->typed_read_callback(guest_address, 2U) & 0xFFFFU);
    if (out_value != nullptr) {
      *out_value = result;
    }
    return true;
  }

  if ((guest_address & 3U) <= 2U) {
    InFlightGuard guard(std::move(matched_entry));
    const std::uint32_t aligned = guest_address & ~3U;
    const std::uint32_t shift = (2U - (guest_address & 3U)) * 8U;
    const std::uint32_t word =
        guard.entry->read_callback ? guard.entry->read_callback(aligned) : 0U;
    if (out_value != nullptr) {
      *out_value = static_cast<std::uint16_t>((word >> shift) & 0xFFFFU);
    }
    return true;
  }

  // Crosses 32-bit word boundary ((guest_address & 3) == 3): release entry ref before Read8 pair.
  {
    InFlightGuard guard(std::move(matched_entry));
  }
  std::uint8_t hi = 0U;
  std::uint8_t lo = 0U;
  (void)Read8(guest_address, &hi);
  if (guest_address < 0xFFFFFFFFU) {
    (void)Read8(guest_address + 1U, &lo);
  }
  if (out_value != nullptr) {
    *out_value = static_cast<std::uint16_t>((static_cast<std::uint32_t>(hi) << 8U) |
                                            static_cast<std::uint32_t>(lo));
  }
  return true;
}

bool MmioRegistry::Read32(std::uint32_t guest_address, std::uint32_t* out_value) const {
  auto matched_entry = AcquireEntry(guest_address);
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
  std::uint32_t result = 0U;
  if (guard.entry->typed_read_callback) {
    result = static_cast<std::uint32_t>(guard.entry->typed_read_callback(guest_address, 4U));
  } else if (guard.entry->read_callback) {
    // [P2-MEM-11]: Align non-typed 32-bit MMIO reads to & ~3U consistently with Read8/Read16
    // and FastmemMmioTrampoline.
    result = guard.entry->read_callback(guest_address & ~3U);
  }
  if (out_value != nullptr) {
    *out_value = result;
  }
  return true;
}

bool MmioRegistry::Read64(std::uint32_t guest_address, std::uint64_t* out_value) const {
  if (auto matched_entry = AcquireEntry(guest_address);
      matched_entry && matched_entry->typed_read_callback) {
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
    const std::uint64_t result = guard.entry->typed_read_callback(guest_address, 8U);
    if (out_value != nullptr) {
      *out_value = result;
    }
    return true;
  } else if (matched_entry) {
    if (matched_entry->in_flight.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
      matched_entry->in_flight.notify_all();
    }
  }

  if ((guest_address & 3U) == 0U && guest_address <= 0xFFFFFFF8U) {
    std::uint32_t hi = 0U;
    std::uint32_t lo = 0U;
    const bool ok_hi = Read32(guest_address, &hi);
    const bool ok_lo = Read32(guest_address + 4U, &lo);
    if (!ok_hi && !ok_lo) {
      return false;
    }
    if (out_value != nullptr) {
      *out_value = (static_cast<std::uint64_t>(hi) << 32U) | static_cast<std::uint64_t>(lo);
    }
    return true;
  }

  std::uint64_t acc = 0ULL;
  bool any_ok = false;
  for (std::uint32_t i = 0U; i < 8U; ++i) {
    if (static_cast<std::uint64_t>(guest_address) + i > 0xFFFFFFFFULL) {
      acc <<= 8U;
      continue;
    }
    std::uint8_t byte_val = 0U;
    if (Read8(guest_address + i, &byte_val)) {
      any_ok = true;
    }
    acc = (acc << 8U) | static_cast<std::uint64_t>(byte_val);
  }
  if (!any_ok) {
    return false;
  }
  if (out_value != nullptr) {
    *out_value = acc;
  }
  return true;
}

bool MmioRegistry::Write8(std::uint32_t guest_address, std::uint8_t value) const {
  auto matched_entry = AcquireEntry(guest_address);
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
  if (guard.entry->typed_write_callback) {
    guard.entry->typed_write_callback(guest_address, value, 1U);
    return true;
  }
  const std::uint32_t aligned = guest_address & ~3U;
  const std::uint32_t shift = (3U - (guest_address & 3U)) * 8U;
  std::uint32_t cur = guard.entry->read_callback ? guard.entry->read_callback(aligned) : 0U;
  cur = (cur & ~(0xFFU << shift)) | (static_cast<std::uint32_t>(value) << shift);
  if (guard.entry->write_callback) {
    guard.entry->write_callback(aligned, cur);
  }
  return true;
}

bool MmioRegistry::Write16(std::uint32_t guest_address, std::uint16_t value) const {
  auto matched_entry = AcquireEntry(guest_address);
  if (!matched_entry) {
    if (guest_address < 0xFFFFFFFFU) {
      return Write8(guest_address + 1U, static_cast<std::uint8_t>(value & 0xFFU));
    }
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

  if (matched_entry->typed_write_callback) {
    InFlightGuard guard(std::move(matched_entry));
    guard.entry->typed_write_callback(guest_address, value, 2U);
    return true;
  }

  if ((guest_address & 3U) <= 2U) {
    InFlightGuard guard(std::move(matched_entry));
    const std::uint32_t aligned = guest_address & ~3U;
    const std::uint32_t shift = (2U - (guest_address & 3U)) * 8U;
    std::uint32_t cur = guard.entry->read_callback ? guard.entry->read_callback(aligned) : 0U;
    cur = (cur & ~(0xFFFFU << shift)) | (static_cast<std::uint32_t>(value) << shift);
    if (guard.entry->write_callback) {
      guard.entry->write_callback(aligned, cur);
    }
    return true;
  }

  {
    InFlightGuard guard(std::move(matched_entry));
  }
  const bool ok_hi = Write8(
      guest_address, static_cast<std::uint8_t>((static_cast<std::uint32_t>(value) >> 8U) & 0xFFU));
  const bool ok_lo = (guest_address < 0xFFFFFFFFU)
                         ? Write8(guest_address + 1U, static_cast<std::uint8_t>(value & 0xFFU))
                         : false;
  return ok_hi || ok_lo;
}

bool MmioRegistry::Write32(std::uint32_t guest_address, std::uint32_t value) const {
  auto matched_entry = AcquireEntry(guest_address);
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
  if (guard.entry->typed_write_callback) {
    guard.entry->typed_write_callback(guest_address, value, 4U);
  } else if (guard.entry->write_callback) {
    // [P2-MEM-11]: Align non-typed 32-bit MMIO writes to & ~3U consistently with Write8/Write16
    // and FastmemMmioTrampoline.
    guard.entry->write_callback(guest_address & ~3U, value);
  }
  return true;
}

bool MmioRegistry::Write64(std::uint32_t guest_address, std::uint64_t value) const {
  if (auto matched_entry = AcquireEntry(guest_address);
      matched_entry && matched_entry->typed_write_callback) {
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
    guard.entry->typed_write_callback(guest_address, value, 8U);
    return true;
  } else if (matched_entry) {
    if (matched_entry->in_flight.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
      matched_entry->in_flight.notify_all();
    }
  }

  if ((guest_address & 3U) == 0U && guest_address <= 0xFFFFFFF8U) {
    const bool ok_hi = Write32(guest_address, static_cast<std::uint32_t>(value >> 32U));
    const bool ok_lo = Write32(guest_address + 4U, static_cast<std::uint32_t>(value));
    return ok_hi || ok_lo;
  }

  bool any_ok = false;
  for (std::uint32_t i = 0U; i < 8U; ++i) {
    if (static_cast<std::uint64_t>(guest_address) + i > 0xFFFFFFFFULL) {
      break;
    }
    const auto byte_val = static_cast<std::uint8_t>((value >> ((7U - i) * 8U)) & 0xFFU);
    if (Write8(guest_address + i, byte_val)) {
      any_ok = true;
    }
  }
  return any_ok;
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
