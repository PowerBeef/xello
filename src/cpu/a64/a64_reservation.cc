// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_reservation.h"

#include "xello/cpu/a64/a64_exception_handler.h"
#include "xello/memory/dirty_tracker.h"

#include <bit>
#include <cstdint>

namespace xello::cpu::a64 {

namespace {

inline void CpuYield() noexcept {
#if defined(__aarch64__)
  __asm__ volatile("yield" ::: "memory");
#endif
}

[[nodiscard]] inline std::uint8_t* TranslateGuestPointer(const ppc::PPCContext* ctx,
                                                         std::uint32_t guest_addr) noexcept {
  const std::uint64_t offset = memory::Memory::TranslateVirtualOffset(guest_addr);
  return ctx->virtual_membase + offset;
}

inline void MarkPhysicalDirtyAfterStore(const ppc::PPCContext* ctx, std::uint32_t guest_addr,
                                        std::uint32_t access_bytes) noexcept {
  if (!memory::Memory::IsPhysicalMirrorAddress(guest_addr) || ctx->dirty_table_base == nullptr) {
    return;
  }
  const std::uint32_t phys = memory::Memory::PhysicalMirrorToPhysical(guest_addr);
  const std::uint32_t first_page =
      (phys & memory::physical_address_mask) >> memory::guest_page_shift_4k;
  const std::uint32_t last_page =
      ((phys + access_bytes - 1U) & memory::physical_address_mask) >> memory::guest_page_shift_4k;
  auto* dirty = reinterpret_cast<std::atomic<std::uint8_t>*>(ctx->dirty_table_base);
  dirty[first_page].store(memory::DirtyTracker::dirty_state, std::memory_order_release);
  if (last_page != first_page) {
    dirty[last_page].store(memory::DirtyTracker::dirty_state, std::memory_order_release);
  }
}

// Verifies under the held 128-byte granule lock that guest memory at `rsv.reserved_addr`
// still matches `rsv.reserved_value` (P2-3), closing both non-LL/SC store races and any
// inline FEAT_LSE window between memory RMW and epoch bump on cross-offset LL/SC pairs.
[[nodiscard]] inline bool VerifyReservedValueUnchanged(const ppc::PPCContext* ctx,
                                                       const ThreadReservation& rsv) noexcept {
  if (rsv.reserved_size == 4U) {
    const auto* rsv_ptr =
        reinterpret_cast<const std::uint32_t*>(TranslateGuestPointer(ctx, rsv.reserved_addr));
    const std::uint32_t cur = __atomic_load_n(rsv_ptr, __ATOMIC_ACQUIRE);
    return cur == static_cast<std::uint32_t>(rsv.reserved_value);
  }
  if (rsv.reserved_size == 8U) {
    const auto* rsv_ptr =
        reinterpret_cast<const std::uint64_t*>(TranslateGuestPointer(ctx, rsv.reserved_addr));
    const std::uint64_t cur = __atomic_load_n(rsv_ptr, __ATOMIC_ACQUIRE);
    return cur == rsv.reserved_value;
  }
  return false;
}

}  // namespace

void ReservationGranule::Lock() noexcept {
  // Fast TTAS spinlock: read-only spin avoids MESI cache-line ping-pong under 6-thread contention.
  std::uint32_t spins = 0U;
  for (;;) {
    if (lock.load(std::memory_order_relaxed) == 0U &&
        lock.exchange(1U, std::memory_order_acquire) == 0U) {
      return;
    }
    do {
      CpuYield();
      ++spins;
      if ((spins & 0x3FU) == 0U) {
        CpuYield();
      }
    } while (lock.load(std::memory_order_relaxed) != 0U);
  }
}

void ReservationGranule::WaitForLseInFlight() const noexcept {
  while (lse_in_flight.load(std::memory_order_acquire) != 0U) {
    CpuYield();
  }
}

void ReservationTable::Reset() noexcept {
  for (auto& granule : granules_) {
    granule.lock.store(0U, std::memory_order_relaxed);
    granule.lse_in_flight.store(0U, std::memory_order_relaxed);
    granule.epoch.store(1ULL, std::memory_order_relaxed);
  }
}

std::uint32_t ReservationTable::Acquire32(ppc::PPCContext* ctx, std::uint32_t guest_addr,
                                          bool is_big_endian) noexcept {
  // Mask low 2 bits to enforce PowerPC lwarx word alignment and prevent ARM64 unaligned SIGBUS.
  const std::uint32_t aligned_addr = guest_addr & ~3U;
  const std::uint32_t canonical = CanonicalizeAddress(aligned_addr);
  ReservationGranule& granule = granules_[StripeIndex(aligned_addr)];

  granule.Lock();
  // Publish held granule pointer BEFORE touching guest memory so SIGSEGV/SIGBUS releases it!
  ctx->reserve_granule_ptr = &granule;
  std::atomic_signal_fence(std::memory_order_release);

  std::uint64_t epoch_before = 0ULL;
  std::uint32_t raw_val = 0U;
  {
    ScopedHostFaultGuard fault_guard(ctx);
    auto* host_ptr = reinterpret_cast<std::uint32_t*>(TranslateGuestPointer(ctx, aligned_addr));
    for (std::uint32_t tries = 0U;; ++tries) {
      granule.WaitForLseInFlight();
      epoch_before = granule.epoch.load(std::memory_order_acquire);
      raw_val = __atomic_load_n(host_ptr, __ATOMIC_ACQUIRE);
      if ((granule.lse_in_flight.load(std::memory_order_acquire) == 0U &&
           granule.epoch.load(std::memory_order_acquire) == epoch_before) ||
          tries >= 64U) {
        break;
      }
    }
  }

  ctx->reserve_granule_ptr = nullptr;
  std::atomic_signal_fence(std::memory_order_release);
  granule.Unlock();

  const ThreadReservation rsv{
      .reserved_addr = canonical,
      .reserved_value = raw_val,
      .reserved_size = 4U,
      .epoch = epoch_before,
      .active = true,
  };
  rsv.StoreToContext(ctx);

  return is_big_endian ? std::byteswap(raw_val) : raw_val;
}

std::uint64_t ReservationTable::Acquire64(ppc::PPCContext* ctx, std::uint32_t guest_addr,
                                          bool is_big_endian) noexcept {
  // Mask low 3 bits to enforce PowerPC ldarx doubleword alignment and prevent ARM64 SIGBUS.
  const std::uint32_t aligned_addr = guest_addr & ~7U;
  const std::uint32_t canonical = CanonicalizeAddress(aligned_addr);
  ReservationGranule& granule = granules_[StripeIndex(aligned_addr)];

  granule.Lock();
  ctx->reserve_granule_ptr = &granule;
  std::atomic_signal_fence(std::memory_order_release);

  std::uint64_t epoch_before = 0ULL;
  std::uint64_t raw_val = 0ULL;
  {
    ScopedHostFaultGuard fault_guard(ctx);
    auto* host_ptr = reinterpret_cast<std::uint64_t*>(TranslateGuestPointer(ctx, aligned_addr));
    for (std::uint32_t tries = 0U;; ++tries) {
      granule.WaitForLseInFlight();
      epoch_before = granule.epoch.load(std::memory_order_acquire);
      raw_val = __atomic_load_n(host_ptr, __ATOMIC_ACQUIRE);
      if ((granule.lse_in_flight.load(std::memory_order_acquire) == 0U &&
           granule.epoch.load(std::memory_order_acquire) == epoch_before) ||
          tries >= 64U) {
        break;
      }
    }
  }

  ctx->reserve_granule_ptr = nullptr;
  std::atomic_signal_fence(std::memory_order_release);
  granule.Unlock();

  const ThreadReservation rsv{
      .reserved_addr = canonical,
      .reserved_value = raw_val,
      .reserved_size = 8U,
      .epoch = epoch_before,
      .active = true,
  };
  rsv.StoreToContext(ctx);

  return is_big_endian ? std::byteswap(raw_val) : raw_val;
}

std::uint8_t ReservationTable::CommitAndStore32(ppc::PPCContext* ctx, std::uint32_t guest_addr,
                                                std::uint32_t value, bool is_big_endian) noexcept {
  const ThreadReservation rsv = ThreadReservation::LoadFromContext(ctx);
  if (!rsv.active || rsv.reserved_size != 4U) {
    ThreadReservation::ClearContext(ctx);
    return 0U;
  }

  const std::uint32_t aligned_addr = guest_addr & ~3U;
  const std::uint32_t canonical = CanonicalizeAddress(aligned_addr);
  const std::uint32_t reserved_granule = rsv.reserved_addr >> reservation_granule_shift;
  const std::uint32_t target_granule = canonical >> reservation_granule_shift;
  if (reserved_granule != target_granule) {
    ThreadReservation::ClearContext(ctx);
    return 0U;
  }

  ReservationGranule& granule = granules_[StripeIndex(aligned_addr)];
  granule.Lock();
  // Publish held granule pointer BEFORE touching guest memory so SIGSEGV/SIGBUS releases it!
  ctx->reserve_granule_ptr = &granule;
  std::atomic_signal_fence(std::memory_order_release);

  granule.WaitForLseInFlight();

  // Strict ABA epoch check stored in PPCContext (survives thread migration; never defaults true!).
  const bool epoch_ok = (granule.epoch.load(std::memory_order_acquire) == rsv.epoch);

  std::uint8_t committed = 0U;
  if (epoch_ok) {
    const std::uint32_t raw_desired = is_big_endian ? std::byteswap(value) : value;
    auto expected = static_cast<std::uint32_t>(rsv.reserved_value);

    {
      ScopedHostFaultGuard fault_guard(ctx);
      auto* host_ptr = reinterpret_cast<std::uint32_t*>(TranslateGuestPointer(ctx, aligned_addr));
      if (canonical == rsv.reserved_addr) {
        for (std::uint32_t tries = 0U; tries < 64U; ++tries) {
          granule.WaitForLseInFlight();
          if (granule.epoch.load(std::memory_order_acquire) != rsv.epoch) {
            break;
          }
          expected = static_cast<std::uint32_t>(rsv.reserved_value);
          if (!__atomic_compare_exchange_n(host_ptr, &expected, raw_desired, false,
                                           __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            break;
          }
          committed = 1U;
          break;
        }
      } else {
        // P2-3 + [CPU-NEW-03]: Cross-offset stwcx. within the same 128-byte granule. Drain
        // `lse_in_flight` and verify BOTH `*reserved_addr == reserved_value` AND unchanged `epoch`
        // while `lse_in_flight == 0` under `granule.Lock()` (100% multi-writer linearizable!).
        for (std::uint32_t tries = 0U; tries < 64U; ++tries) {
          granule.WaitForLseInFlight();
          if (granule.epoch.load(std::memory_order_acquire) != rsv.epoch) {
            break;
          }
          if (!VerifyReservedValueUnchanged(ctx, rsv)) {
            break;
          }
          if (granule.lse_in_flight.load(std::memory_order_acquire) == 0U &&
              granule.epoch.load(std::memory_order_acquire) == rsv.epoch) {
            __atomic_store_n(host_ptr, raw_desired, __ATOMIC_RELEASE);
            committed = 1U;
            break;
          }
        }
      }
    }

    if (committed != 0U) {
      granule.epoch.fetch_add(1ULL, std::memory_order_acq_rel);
      // Strict store-before-dirty ordering for physical mirror stores.
      MarkPhysicalDirtyAfterStore(ctx, aligned_addr, 4U);
    }
  }

  ThreadReservation::ClearContext(ctx);
  std::atomic_signal_fence(std::memory_order_release);
  granule.Unlock();
  return committed;
}

std::uint8_t ReservationTable::CommitAndStore64(ppc::PPCContext* ctx, std::uint32_t guest_addr,
                                                std::uint64_t value, bool is_big_endian) noexcept {
  const ThreadReservation rsv = ThreadReservation::LoadFromContext(ctx);
  if (!rsv.active || rsv.reserved_size != 8U) {
    ThreadReservation::ClearContext(ctx);
    return 0U;
  }

  const std::uint32_t aligned_addr = guest_addr & ~7U;
  const std::uint32_t canonical = CanonicalizeAddress(aligned_addr);
  const std::uint32_t reserved_granule = rsv.reserved_addr >> reservation_granule_shift;
  const std::uint32_t target_granule = canonical >> reservation_granule_shift;
  if (reserved_granule != target_granule) {
    ThreadReservation::ClearContext(ctx);
    return 0U;
  }

  ReservationGranule& granule = granules_[StripeIndex(aligned_addr)];
  granule.Lock();
  // Publish held granule pointer BEFORE touching guest memory so SIGSEGV/SIGBUS releases it!
  ctx->reserve_granule_ptr = &granule;
  std::atomic_signal_fence(std::memory_order_release);

  granule.WaitForLseInFlight();
  const bool epoch_ok = (granule.epoch.load(std::memory_order_acquire) == rsv.epoch);

  std::uint8_t committed = 0U;
  if (epoch_ok) {
    const std::uint64_t raw_desired = is_big_endian ? std::byteswap(value) : value;
    std::uint64_t expected = rsv.reserved_value;

    {
      ScopedHostFaultGuard fault_guard(ctx);
      auto* host_ptr = reinterpret_cast<std::uint64_t*>(TranslateGuestPointer(ctx, aligned_addr));
      if (canonical == rsv.reserved_addr) {
        for (std::uint32_t tries = 0U; tries < 64U; ++tries) {
          granule.WaitForLseInFlight();
          if (granule.epoch.load(std::memory_order_acquire) != rsv.epoch) {
            break;
          }
          expected = rsv.reserved_value;
          if (!__atomic_compare_exchange_n(host_ptr, &expected, raw_desired, false,
                                           __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            break;
          }
          committed = 1U;
          break;
        }
      } else {
        for (std::uint32_t tries = 0U; tries < 64U; ++tries) {
          granule.WaitForLseInFlight();
          if (granule.epoch.load(std::memory_order_acquire) != rsv.epoch) {
            break;
          }
          if (!VerifyReservedValueUnchanged(ctx, rsv)) {
            break;
          }
          if (granule.lse_in_flight.load(std::memory_order_acquire) == 0U &&
              granule.epoch.load(std::memory_order_acquire) == rsv.epoch) {
            __atomic_store_n(host_ptr, raw_desired, __ATOMIC_RELEASE);
            committed = 1U;
            break;
          }
        }
      }
    }

    if (committed != 0U) {
      granule.epoch.fetch_add(1ULL, std::memory_order_acq_rel);
      MarkPhysicalDirtyAfterStore(ctx, aligned_addr, 8U);
    }
  }

  ThreadReservation::ClearContext(ctx);
  std::atomic_signal_fence(std::memory_order_release);
  granule.Unlock();
  return committed;
}

bool ReleaseActiveReservation(ppc::PPCContext* ctx) noexcept {
  if (ctx == nullptr) {
    return false;
  }
  auto* granule = static_cast<ReservationGranule*>(ctx->reserve_granule_ptr);
  ctx->reserve_granule_ptr = nullptr;
  ctx->reserve_active = 0U;
  std::atomic_signal_fence(std::memory_order_release);
  if (granule != nullptr) {
    granule->Unlock();
    return true;
  }
  return false;
}

extern "C" {

std::uint32_t XelloA64ReserveLoad32(ReservationTable* table, ppc::PPCContext* ctx,
                                    std::uint32_t guest_addr,
                                    std::uint32_t is_big_endian) noexcept {
  return table->LoadAcquireReserve32(ctx, guest_addr, is_big_endian != 0U);
}

std::uint64_t XelloA64ReserveLoad64(ReservationTable* table, ppc::PPCContext* ctx,
                                    std::uint32_t guest_addr,
                                    std::uint32_t is_big_endian) noexcept {
  return table->LoadAcquireReserve64(ctx, guest_addr, is_big_endian != 0U);
}

std::uint32_t XelloA64ReserveStore32(ReservationTable* table, ppc::PPCContext* ctx,
                                     std::uint32_t guest_addr, std::uint32_t value,
                                     std::uint32_t is_big_endian) noexcept {
  return table->StoreReleaseConditional32(ctx, guest_addr, value, is_big_endian != 0U);
}

std::uint32_t XelloA64ReserveStore64(ReservationTable* table, ppc::PPCContext* ctx,
                                     std::uint32_t guest_addr, std::uint64_t value,
                                     std::uint32_t is_big_endian) noexcept {
  return table->StoreReleaseConditional64(ctx, guest_addr, value, is_big_endian != 0U);
}

}  // extern "C"

}  // namespace xello::cpu::a64
