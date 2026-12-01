// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/cpu/ppc/ppc_context.h"
#include "xello/memory/memory.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace xello::cpu::a64 {

inline constexpr std::uint32_t reservation_granule_shift = 7U;  // 128-byte Xenon / Apple cache line
inline constexpr std::uint32_t reservation_granule_bytes = 1U << reservation_granule_shift;
inline constexpr std::size_t reservation_stripe_count = 4096U;
inline constexpr std::size_t reservation_stripe_mask = reservation_stripe_count - 1U;

// Single 128-byte cache-line-aligned reservation granule lock + monotonic ABA epoch.
// Lock is acquired across the stwcx./stdcx. check-and-store window (Xenia Canary 28bc50d) and
// guaranteed released inside the POSIX/Mach fault handler if the guest store faults
// (Xenia Canary 11689d2).
struct alignas(128) ReservationGranule {
  std::atomic<std::uint32_t> lock{0U};
  std::uint32_t reserved_pad = 0U;
  std::atomic<std::uint64_t> epoch{1ULL};

  void Lock() noexcept;
  void Unlock() noexcept { lock.store(0U, std::memory_order_release); }
  [[nodiscard]] bool IsLocked() const noexcept {
    return lock.load(std::memory_order_acquire) != 0U;
  }
};

static_assert(sizeof(ReservationGranule) == 128U);
static_assert(alignof(ReservationGranule) == 128U);
static_assert(offsetof(ReservationGranule, epoch) == 8U);
static_assert(std::atomic<std::uint32_t>::is_always_lock_free);
static_assert(std::atomic<std::uint64_t>::is_always_lock_free);

// Global striped 128-byte reservation granule table supporting 6+ concurrent guest threads
// with zero false sharing and ABA-immune epoch validation.
class ReservationTable {
 public:
  ReservationTable() noexcept = default;
  ~ReservationTable() = default;

  ReservationTable(const ReservationTable&) = delete;
  ReservationTable& operator=(const ReservationTable&) = delete;
  ReservationTable(ReservationTable&&) = delete;
  ReservationTable& operator=(ReservationTable&&) = delete;

  // Canonicalizes guest virtual/physical mirror addresses so aliases (0xA000xxxx, 0xC000xxxx,
  // 0xE000xxxx) always map to the exact same underlying 128-byte physical granule.
  [[nodiscard]] static constexpr std::uint32_t CanonicalizeAddress(
      std::uint32_t guest_addr) noexcept {
    if (memory::Memory::IsPhysicalMirrorAddress(guest_addr)) {
      return memory::physical_mirror_64k_base |
             memory::Memory::PhysicalMirrorToPhysical(guest_addr);
    }
    return guest_addr;
  }

  [[nodiscard]] static constexpr std::size_t StripeIndex(std::uint32_t guest_addr) noexcept {
    const std::uint32_t canonical = CanonicalizeAddress(guest_addr);
    return static_cast<std::size_t>(canonical >> reservation_granule_shift) &
           reservation_stripe_mask;
  }

  [[nodiscard]] ReservationGranule& GranuleFor(std::uint32_t guest_addr) noexcept {
    return granules_[StripeIndex(guest_addr)];
  }

  [[nodiscard]] const ReservationGranule& GranuleFor(std::uint32_t guest_addr) const noexcept {
    return granules_[StripeIndex(guest_addr)];
  }

  // Raw base pointer for inline FEAT_LSE reservation-epoch invalidation from JIT/AOT code (C-12).
  [[nodiscard]] ReservationGranule* granules_raw() noexcept { return granules_.data(); }
  [[nodiscard]] const ReservationGranule* granules_raw() const noexcept { return granules_.data(); }

  // Hardened lwarx (32-bit) / ldarx (64-bit) load-acquire-reserve.
  // Returns the guest-endian value (swapped to host order when is_big_endian is true) and
  // populates PPCContext's cache-line-isolated reservation slot.
  [[nodiscard]] std::uint32_t LoadAcquireReserve32(ppc::PPCContext* ctx, std::uint32_t guest_addr,
                                                   bool is_big_endian) noexcept;
  [[nodiscard]] std::uint64_t LoadAcquireReserve64(ppc::PPCContext* ctx, std::uint32_t guest_addr,
                                                   bool is_big_endian) noexcept;

  // Hardened stwcx. (32-bit) / stdcx. (64-bit) store-release-conditional.
  // Holds the 128-byte granule lock across the guest memory store with ctx->reserve_granule_ptr
  // published BEFORE touching guest RAM so a fault releases the lock cleanly.
  // Enforces strict store-before-dirty ordering for physical mirror writes.
  // Returns 1 on committed store, 0 on failed reservation.
  [[nodiscard]] std::uint8_t StoreReleaseConditional32(ppc::PPCContext* ctx,
                                                       std::uint32_t guest_addr,
                                                       std::uint32_t value,
                                                       bool is_big_endian) noexcept;
  [[nodiscard]] std::uint8_t StoreReleaseConditional64(ppc::PPCContext* ctx,
                                                       std::uint32_t guest_addr,
                                                       std::uint64_t value,
                                                       bool is_big_endian) noexcept;

  // Bumps the granule epoch (used when external atomic writes invalidate reservations).
  void InvalidateGranule(std::uint32_t guest_addr) noexcept {
    GranuleFor(guest_addr).epoch.fetch_add(1ULL, std::memory_order_release);
  }

  void Reset() noexcept;

 private:
  alignas(128) std::array<ReservationGranule, reservation_stripe_count> granules_{};
};

// Async-signal-safe fault cleanup (Xenia Canary 11689d2):
// If `ctx` currently holds a 128-byte reservation granule lock when a SIGSEGV/SIGBUS/SIGTRAP
// fires during stwcx./stdcx., releases the lock and clears the active reservation state.
// Returns true if a held granule lock was released.
[[nodiscard]] bool ReleaseActiveReservation(ppc::PPCContext* ctx) noexcept;

// C-linkage JIT runtime entry points invoked from generated ARM64 code.
extern "C" {
std::uint32_t XelloA64ReserveLoad32(ReservationTable* table, ppc::PPCContext* ctx,
                                    std::uint32_t guest_addr, std::uint32_t is_big_endian) noexcept;
std::uint64_t XelloA64ReserveLoad64(ReservationTable* table, ppc::PPCContext* ctx,
                                    std::uint32_t guest_addr, std::uint32_t is_big_endian) noexcept;
std::uint32_t XelloA64ReserveStore32(ReservationTable* table, ppc::PPCContext* ctx,
                                     std::uint32_t guest_addr, std::uint32_t value,
                                     std::uint32_t is_big_endian) noexcept;
std::uint32_t XelloA64ReserveStore64(ReservationTable* table, ppc::PPCContext* ctx,
                                     std::uint32_t guest_addr, std::uint64_t value,
                                     std::uint32_t is_big_endian) noexcept;
}

}  // namespace xello::cpu::a64
