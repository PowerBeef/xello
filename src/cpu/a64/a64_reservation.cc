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

void ReservationTable::Reset() noexcept {
  for (auto& granule : granules_) {
    granule.lock.store(0U, std::memory_order_relaxed);
    granule.epoch.store(1ULL, std::memory_order_relaxed);
  }
}

std::uint32_t ReservationTable::LoadAcquireReserve32(ppc::PPCContext* ctx, std::uint32_t guest_addr,
                                                     bool is_big_endian) noexcept {
  // Mask low 2 bits to enforce PowerPC lwarx word alignment and prevent ARM64 unaligned SIGBUS.
  const std::uint32_t aligned_addr = guest_addr & ~3U;
  const std::uint32_t canonical = CanonicalizeAddress(aligned_addr);
  ReservationGranule& granule = granules_[StripeIndex(aligned_addr)];
  const std::uint64_t epoch_before = granule.epoch.load(std::memory_order_acquire);

  std::uint32_t raw_val = 0U;
  {
    ScopedHostFaultGuard fault_guard(ctx);
    auto* host_ptr = reinterpret_cast<std::uint32_t*>(TranslateGuestPointer(ctx, aligned_addr));
    raw_val = __atomic_load_n(host_ptr, __ATOMIC_ACQUIRE);
  }

  ctx->reserve_addr = canonical;
  ctx->reserve_value = raw_val;
  ctx->reserve_size = 4U;
  ctx->reserve_epoch = epoch_before;
  ctx->reserve_active = 1U;
  ctx->reserve_granule_ptr = nullptr;

  return is_big_endian ? std::byteswap(raw_val) : raw_val;
}

std::uint64_t ReservationTable::LoadAcquireReserve64(ppc::PPCContext* ctx, std::uint32_t guest_addr,
                                                     bool is_big_endian) noexcept {
  // Mask low 3 bits to enforce PowerPC ldarx doubleword alignment and prevent ARM64 SIGBUS.
  const std::uint32_t aligned_addr = guest_addr & ~7U;
  const std::uint32_t canonical = CanonicalizeAddress(aligned_addr);
  ReservationGranule& granule = granules_[StripeIndex(aligned_addr)];
  const std::uint64_t epoch_before = granule.epoch.load(std::memory_order_acquire);

  std::uint64_t raw_val = 0ULL;
  {
    ScopedHostFaultGuard fault_guard(ctx);
    auto* host_ptr = reinterpret_cast<std::uint64_t*>(TranslateGuestPointer(ctx, aligned_addr));
    raw_val = __atomic_load_n(host_ptr, __ATOMIC_ACQUIRE);
  }

  ctx->reserve_addr = canonical;
  ctx->reserve_value = raw_val;
  ctx->reserve_size = 8U;
  ctx->reserve_epoch = epoch_before;
  ctx->reserve_active = 1U;
  ctx->reserve_granule_ptr = nullptr;

  return is_big_endian ? std::byteswap(raw_val) : raw_val;
}

std::uint8_t ReservationTable::StoreReleaseConditional32(ppc::PPCContext* ctx,
                                                         std::uint32_t guest_addr,
                                                         std::uint32_t value,
                                                         bool is_big_endian) noexcept {
  if (ctx->reserve_active == 0U || ctx->reserve_size != 4U) {
    ctx->reserve_active = 0U;
    return 0U;
  }

  const std::uint32_t aligned_addr = guest_addr & ~3U;
  const std::uint32_t canonical = CanonicalizeAddress(aligned_addr);
  const std::uint32_t reserved_granule =
      static_cast<std::uint32_t>(ctx->reserve_addr) >> reservation_granule_shift;
  const std::uint32_t target_granule = canonical >> reservation_granule_shift;
  if (reserved_granule != target_granule) {
    ctx->reserve_active = 0U;
    return 0U;
  }

  ReservationGranule& granule = granules_[StripeIndex(aligned_addr)];
  granule.Lock();
  // Publish held granule pointer BEFORE touching guest memory so SIGSEGV/SIGBUS releases it!
  ctx->reserve_granule_ptr = &granule;
  std::atomic_signal_fence(std::memory_order_release);

  // Strict ABA epoch check stored in PPCContext (survives thread migration; never defaults true!).
  const bool epoch_ok = (granule.epoch.load(std::memory_order_acquire) == ctx->reserve_epoch);

  std::uint8_t committed = 0U;
  if (epoch_ok) {
    const std::uint32_t raw_desired = is_big_endian ? std::byteswap(value) : value;
    auto expected = static_cast<std::uint32_t>(ctx->reserve_value);

    {
      ScopedHostFaultGuard fault_guard(ctx);
      auto* host_ptr = reinterpret_cast<std::uint32_t*>(TranslateGuestPointer(ctx, aligned_addr));
      // If the reservation targeted the exact word, verify the word wasn't modified externally
      // (e.g. by a concurrent FEAT_LSE CAS/LDADD or non-LL/SC store) and perform the atomic store.
      if (canonical == static_cast<std::uint32_t>(ctx->reserve_addr)) {
        if (__atomic_compare_exchange_n(host_ptr, &expected, raw_desired, false, __ATOMIC_ACQ_REL,
                                        __ATOMIC_ACQUIRE)) {
          committed = 1U;
        }
      } else {
        // Reservation was on a different offset in the same 128-byte granule (permitted by PPC
        // ISA). Because inline FEAT_LSE atomics also bump granule.epoch (C-12), epoch_ok guarantees
        // no intervening LL/SC or LSE write touched this granule.
        __atomic_store_n(host_ptr, raw_desired, __ATOMIC_RELEASE);
        committed = 1U;
      }
    }

    if (committed != 0U) {
      granule.epoch.fetch_add(1ULL, std::memory_order_release);
      // Strict store-before-dirty ordering for physical mirror stores.
      MarkPhysicalDirtyAfterStore(ctx, aligned_addr, 4U);
    }
  }

  ctx->reserve_active = 0U;
  ctx->reserve_granule_ptr = nullptr;
  std::atomic_signal_fence(std::memory_order_release);
  granule.Unlock();
  return committed;
}

std::uint8_t ReservationTable::StoreReleaseConditional64(ppc::PPCContext* ctx,
                                                         std::uint32_t guest_addr,
                                                         std::uint64_t value,
                                                         bool is_big_endian) noexcept {
  if (ctx->reserve_active == 0U || ctx->reserve_size != 8U) {
    ctx->reserve_active = 0U;
    return 0U;
  }

  const std::uint32_t aligned_addr = guest_addr & ~7U;
  const std::uint32_t canonical = CanonicalizeAddress(aligned_addr);
  const std::uint32_t reserved_granule =
      static_cast<std::uint32_t>(ctx->reserve_addr) >> reservation_granule_shift;
  const std::uint32_t target_granule = canonical >> reservation_granule_shift;
  if (reserved_granule != target_granule) {
    ctx->reserve_active = 0U;
    return 0U;
  }

  ReservationGranule& granule = granules_[StripeIndex(aligned_addr)];
  granule.Lock();
  // Publish held granule pointer BEFORE touching guest memory so SIGSEGV/SIGBUS releases it!
  ctx->reserve_granule_ptr = &granule;
  std::atomic_signal_fence(std::memory_order_release);

  const bool epoch_ok = (granule.epoch.load(std::memory_order_acquire) == ctx->reserve_epoch);

  std::uint8_t committed = 0U;
  if (epoch_ok) {
    const std::uint64_t raw_desired = is_big_endian ? std::byteswap(value) : value;
    std::uint64_t expected = ctx->reserve_value;

    {
      ScopedHostFaultGuard fault_guard(ctx);
      auto* host_ptr = reinterpret_cast<std::uint64_t*>(TranslateGuestPointer(ctx, aligned_addr));
      if (canonical == static_cast<std::uint32_t>(ctx->reserve_addr)) {
        if (__atomic_compare_exchange_n(host_ptr, &expected, raw_desired, false, __ATOMIC_ACQ_REL,
                                        __ATOMIC_ACQUIRE)) {
          committed = 1U;
        }
      } else {
        __atomic_store_n(host_ptr, raw_desired, __ATOMIC_RELEASE);
        committed = 1U;
      }
    }

    if (committed != 0U) {
      granule.epoch.fetch_add(1ULL, std::memory_order_release);
      MarkPhysicalDirtyAfterStore(ctx, aligned_addr, 8U);
    }
  }

  ctx->reserve_active = 0U;
  ctx->reserve_granule_ptr = nullptr;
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
