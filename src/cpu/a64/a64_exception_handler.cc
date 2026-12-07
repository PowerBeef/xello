// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_exception_handler.h"

#include "xello/cpu/a64/a64_cpu_features.h"
#include "xello/cpu/a64/a64_reservation.h"
#include "xello/cpu/a64/jit_code_writer.h"
#include "xello/memory/dirty_tracker.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstring>
#include <mutex>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/ucontext.h>
#include <vector>

#if defined(__arm64__)
#include <xbyak_aarch64.h>
#endif

namespace xello::cpu::a64 {

namespace {

// Backing storage for each guest thread's state. Only ever touched from normal (non-signal)
// context; signal handlers locate it exclusively through the POSIX key below.
thread_local ActiveGuestThreadState tls_active_guest{};

// Async-signal-safe per-thread lookup: pthread_getspecific on Darwin reads the TSD slot directly
// (no lazy TLV allocation / dyld locks like C++ thread_local's _tlv_get_addr).
pthread_key_t g_state_key{};
constinit std::atomic<bool> g_state_key_ready{false};
constinit std::once_flag g_state_key_once{};

void EnsureStateKey() noexcept {
  std::call_once(g_state_key_once, []() noexcept {
    if (::pthread_key_create(&g_state_key, nullptr) == 0) {
      g_state_key_ready.store(true, std::memory_order_release);
    }
  });
}

[[nodiscard]] ActiveGuestThreadState* SignalSafeThreadState() noexcept {
  if (!g_state_key_ready.load(std::memory_order_acquire)) {
    return nullptr;
  }
  return static_cast<ActiveGuestThreadState*>(::pthread_getspecific(g_state_key));
}

// Fixed-slot lock-free registry of extra MAP_JIT guest code arenas (Tier-2 AOT).
inline constexpr std::size_t k_max_guest_code_arenas = 8U;
struct GuestCodeArenaSlot {
  std::atomic<std::uintptr_t> begin{0U};
  std::atomic<std::uintptr_t> end{0U};
};
constinit std::array<GuestCodeArenaSlot, k_max_guest_code_arenas> g_guest_code_arenas{};
constinit std::mutex g_arena_mutex;

// Fixed-slot registry of custom MMIO callbacks keyed by A64CodeCache* so standalone A64Emitter
// unit tests also work seamlessly via CPU-OPT-6 fastmem traps.
// [S7-CPU-03]: Guarded by a constinit pthread_rwlock_t (normal thread context only — NEVER accessed
// from SignalHandler!) so concurrent readers execute lock-shared with zero torn-slot reads and
// UnregisterMmioCallbacks() acts as a quiescence barrier before callers destroy `backend`.
inline constexpr std::size_t k_max_mmio_callback_slots = 16U;
struct MmioCallbackSlot {
  const A64CodeCache* code_cache = nullptr;
  void* backend = nullptr;
  FastmemMmioRead32Fn read_fn = nullptr;
  FastmemMmioWrite32Fn write_fn = nullptr;
  bool occupied = false;
};
constinit std::array<MmioCallbackSlot, k_max_mmio_callback_slots> g_mmio_callback_slots{};
constinit pthread_rwlock_t g_mmio_cb_rwlock = PTHREAD_RWLOCK_INITIALIZER;

class ScopedRwReadLock final {
 public:
  explicit ScopedRwReadLock(pthread_rwlock_t& lock) noexcept : lock_(lock) {
    ::pthread_rwlock_rdlock(&lock_);
  }
  ~ScopedRwReadLock() noexcept { ::pthread_rwlock_unlock(&lock_); }
  ScopedRwReadLock(const ScopedRwReadLock&) = delete;
  ScopedRwReadLock& operator=(const ScopedRwReadLock&) = delete;

 private:
  pthread_rwlock_t& lock_;
};

class ScopedRwWriteLock final {
 public:
  explicit ScopedRwWriteLock(pthread_rwlock_t& lock) noexcept : lock_(lock) {
    ::pthread_rwlock_wrlock(&lock_);
  }
  ~ScopedRwWriteLock() noexcept { ::pthread_rwlock_unlock(&lock_); }
  ScopedRwWriteLock(const ScopedRwWriteLock&) = delete;
  ScopedRwWriteLock& operator=(const ScopedRwWriteLock&) = delete;

 private:
  pthread_rwlock_t& lock_;
};

constinit std::mutex g_handler_mutex;
constinit std::atomic<std::uint32_t> g_install_refcount{0U};

constinit struct sigaction g_prev_sigsegv{};
constinit struct sigaction g_prev_sigbus{};
constinit struct sigaction g_prev_sigtrap{};

constinit std::atomic<SmcFaultHandler> g_smc_handler{nullptr};
constinit std::atomic<void*> g_smc_user_data{nullptr};
constinit std::atomic<ReservationTable*> g_reservation_table{nullptr};

#if defined(__arm64__)
constinit std::atomic<void*> g_fastmem_mmio_trampoline{nullptr};
constinit std::atomic<std::uint32_t> g_host_dczid_block_bytes{64U};
constinit std::once_flag g_trampoline_once{};
#endif

[[nodiscard]] std::uintptr_t ExtractHostPc(const void* ucontext_ptr) noexcept {
  if (ucontext_ptr == nullptr) {
    return 0U;
  }
  const auto* uc = static_cast<const ucontext_t*>(ucontext_ptr);
  if (uc->uc_mcontext == nullptr) {
    return 0U;
  }
#if defined(__arm64__)
  return static_cast<std::uintptr_t>(__darwin_arm_thread_state64_get_pc(uc->uc_mcontext->__ss));
#else
  return 0U;
#endif
}

[[nodiscard]] std::uintptr_t ExtractHostFp(const void* ucontext_ptr) noexcept {
  if (ucontext_ptr == nullptr) {
    return 0U;
  }
  const auto* uc = static_cast<const ucontext_t*>(ucontext_ptr);
  if (uc->uc_mcontext == nullptr) {
    return 0U;
  }
#if defined(__arm64__)
  return static_cast<std::uintptr_t>(__darwin_arm_thread_state64_get_fp(uc->uc_mcontext->__ss));
#else
  return 0U;
#endif
}

[[nodiscard]] const GuestPdataEntry* LookupPdataEntry(std::span<const GuestPdataEntry> entries,
                                                      std::uint32_t guest_pc) noexcept {
  if (guest_pc == 0U || entries.empty()) {
    return nullptr;
  }
  for (const GuestPdataEntry& entry : entries) {
    if (entry.begin_address != 0U && entry.begin_address <= guest_pc &&
        guest_pc < entry.end_address) {
      return &entry;
    }
  }
  return nullptr;
}

[[nodiscard]] bool IsGuestAddressReadable(const memory::Memory* mem,
                                          std::uint32_t guest_addr) noexcept {
  if (mem == nullptr || !mem->IsInitialized() || guest_addr == 0U || guest_addr > 0xFFFFFFFCU) {
    return false;
  }
  return memory::HasReadAccess(mem->QueryProtect(guest_addr));
}

[[nodiscard]] bool TryTranslateFaultAddress(const memory::Memory* mem, std::uintptr_t fault_addr,
                                            std::uint32_t* out_guest_addr) noexcept {
  if (mem == nullptr || !mem->IsInitialized() || mem->virtual_membase() == nullptr) {
    return false;
  }
  const auto base = reinterpret_cast<std::uintptr_t>(mem->virtual_membase());
  const std::uintptr_t end = base + memory::virtual_reservation_size;
  if (fault_addr < base || fault_addr >= end) {
    return false;
  }
  const auto offset = static_cast<std::uint64_t>(fault_addr - base);
  if (offset >= memory::physical_mirror_4k_base + memory::physical_mirror_4k_offset) {
    *out_guest_addr = static_cast<std::uint32_t>(offset - memory::physical_mirror_4k_offset);
  } else {
    *out_guest_addr = static_cast<std::uint32_t>(offset);
  }
  return true;
}

#if defined(__arm64__)

[[nodiscard]] std::uint64_t ReadDarwinGpr64(const _STRUCT_ARM_THREAD_STATE64& ss, std::uint32_t reg,
                                            bool sp_for_31) noexcept {
  if (reg <= 28U) {
    return ss.__x[reg];
  }
  if (reg == 29U) {
    return static_cast<std::uint64_t>(__darwin_arm_thread_state64_get_fp(ss));
  }
  if (reg == 30U) {
    return static_cast<std::uint64_t>(__darwin_arm_thread_state64_get_lr(ss));
  }
  if (sp_for_31) {
    return static_cast<std::uint64_t>(__darwin_arm_thread_state64_get_sp(ss));
  }
  return 0ULL;
}

void WriteDarwinGpr64(_STRUCT_ARM_THREAD_STATE64& ss, std::uint32_t reg, std::uint64_t value,
                      bool sp_for_31) noexcept {
  if (reg <= 28U) {
    ss.__x[reg] = value;
    return;
  }
  if (reg == 29U) {
    __darwin_arm_thread_state64_set_fp(ss, value);
    return;
  }
  if (reg == 30U) {
#if __DARWIN_OPAQUE_ARM_THREAD_STATE64
    __darwin_arm_thread_state64_set_lr_fptr(
        ss, std::bit_cast<void*>(static_cast<std::uintptr_t>(value)));
#else
    ss.__lr = value;
#endif
    return;
  }
  if (sp_for_31) {
    __darwin_arm_thread_state64_set_sp(ss, value);
  }
}

void AdvanceDarwinPc(_STRUCT_ARM_THREAD_STATE64& ss, std::uintptr_t next_pc) noexcept {
#if __has_feature(ptrauth_calls)
  void* signed_pc = ptrauth_sign_unauthenticated(std::bit_cast<void*>(next_pc),
                                                 ptrauth_key_process_independent_code,
                                                 ptrauth_string_discriminator("pc"));
  __darwin_arm_thread_state64_set_pc_presigned_fptr(ss, signed_pc);
#elif __DARWIN_OPAQUE_ARM_THREAD_STATE64
  __darwin_arm_thread_state64_set_pc_fptr(ss, std::bit_cast<void*>(next_pc));
#else
  ss.__pc = static_cast<std::uint64_t>(next_pc);
#endif
}

[[nodiscard]] std::uint32_t DispatchFastmemMmioRead32(const ActiveGuestThreadState& state,
                                                      std::uint32_t guest_addr) noexcept {
  if (state.mmio_read32_fn != nullptr) {
    return state.mmio_read32_fn(state.mmio_backend, guest_addr);
  }
  {
    const ScopedRwReadLock lock(g_mmio_cb_rwlock);
    const MmioCallbackSlot* fallback_slot = nullptr;
    for (const MmioCallbackSlot& slot : g_mmio_callback_slots) {
      if (!slot.occupied) {
        continue;
      }
      if (slot.code_cache == state.code_cache && state.code_cache != nullptr) {
        if (slot.read_fn != nullptr) {
          return slot.read_fn(slot.backend, guest_addr);
        }
      } else if (slot.code_cache == nullptr && fallback_slot == nullptr) {
        fallback_slot = &slot;
      }
    }
    if (fallback_slot != nullptr && fallback_slot->read_fn != nullptr) {
      return fallback_slot->read_fn(fallback_slot->backend, guest_addr);
    }
  }
  std::uint32_t value = 0U;
  if (state.memory != nullptr) {
    (void)state.memory->mmio_registry().Read32(guest_addr, &value);
  }
  return value;
}

void DispatchFastmemMmioWrite32(const ActiveGuestThreadState& state, std::uint32_t guest_addr,
                                std::uint32_t host_value) noexcept {
  if (state.mmio_write32_fn != nullptr) {
    state.mmio_write32_fn(state.mmio_backend, guest_addr, host_value);
    return;
  }
  {
    const ScopedRwReadLock lock(g_mmio_cb_rwlock);
    const MmioCallbackSlot* fallback_slot = nullptr;
    for (const MmioCallbackSlot& slot : g_mmio_callback_slots) {
      if (!slot.occupied) {
        continue;
      }
      if (slot.code_cache == state.code_cache && state.code_cache != nullptr) {
        if (slot.write_fn != nullptr) {
          slot.write_fn(slot.backend, guest_addr, host_value);
          return;
        }
      } else if (slot.code_cache == nullptr && fallback_slot == nullptr) {
        fallback_slot = &slot;
      }
    }
    if (fallback_slot != nullptr && fallback_slot->write_fn != nullptr) {
      fallback_slot->write_fn(fallback_slot->backend, guest_addr, host_value);
      return;
    }
  }
  if (state.memory != nullptr) {
    (void)state.memory->mmio_registry().Write32(guest_addr, host_value);
  }
}

void ReadFastmemMmioRawBytes(const ActiveGuestThreadState& state, std::uint32_t guest_addr,
                             std::uint8_t* raw_out, std::uint32_t byte_width) noexcept {
  if (state.memory != nullptr && state.memory->mmio_registry().HasTypedCallbacks(guest_addr)) {
    const auto& mmio = state.memory->mmio_registry();
    if (byte_width == 1U) {
      raw_out[0] = 0U;
      (void)mmio.Read8(guest_addr, raw_out);
      return;
    }
    if (byte_width == 2U) {
      std::uint16_t hv = 0U;
      (void)mmio.Read16(guest_addr, &hv);
      const std::uint16_t raw_le = std::byteswap(hv);
      std::memcpy(raw_out, &raw_le, 2U);
      return;
    }
    if (byte_width == 4U) {
      std::uint32_t hv = 0U;
      (void)mmio.Read32(guest_addr, &hv);
      const std::uint32_t raw_le = std::byteswap(hv);
      std::memcpy(raw_out, &raw_le, 4U);
      return;
    }
    if (byte_width == 8U) {
      std::uint64_t hv = 0ULL;
      (void)mmio.Read64(guest_addr, &hv);
      const std::uint64_t raw_le = std::byteswap(hv);
      std::memcpy(raw_out, &raw_le, 8U);
      return;
    }
  }
  if (byte_width == 4U && (guest_addr & 3U) == 0U) {
    const std::uint32_t hv = DispatchFastmemMmioRead32(state, guest_addr);
    const std::uint32_t raw_le = std::byteswap(hv);
    std::memcpy(raw_out, &raw_le, 4U);
    return;
  }
  std::uint32_t pos = 0U;
  while (pos < byte_width) {
    const std::uint32_t cur = guest_addr + pos;
    if ((cur & 3U) == 0U && (byte_width - pos) >= 4U) {
      const std::uint32_t hv = DispatchFastmemMmioRead32(state, cur);
      const std::uint32_t raw_le = std::byteswap(hv);
      std::memcpy(raw_out + pos, &raw_le, 4U);
      pos += 4U;
    } else {
      // [S7-CPU-03]: Coalesce all bytes falling inside the same aligned 32-bit MMIO register into
      // ONE DispatchFastmemMmioRead32 so 16-bit / unaligned loads never double-read MMIO FIFOs!
      const std::uint32_t aligned = cur & ~3U;
      const std::uint32_t hv = DispatchFastmemMmioRead32(state, aligned);
      while (pos < byte_width && (((guest_addr + pos) & ~3U) == aligned)) {
        const std::uint32_t byte_idx = (guest_addr + pos) & 3U;
        raw_out[pos] = static_cast<std::uint8_t>((hv >> ((3U - byte_idx) * 8U)) & 0xFFU);
        ++pos;
      }
    }
  }
}

void WriteFastmemMmioRawBytes(const ActiveGuestThreadState& state, std::uint32_t guest_addr,
                              const std::uint8_t* raw_in, std::uint32_t byte_width) noexcept {
  if (state.memory != nullptr && state.memory->mmio_registry().HasTypedCallbacks(guest_addr)) {
    const auto& mmio = state.memory->mmio_registry();
    if (byte_width == 1U) {
      (void)mmio.Write8(guest_addr, raw_in[0]);
      return;
    }
    if (byte_width == 2U) {
      std::uint16_t raw_le = 0U;
      std::memcpy(&raw_le, raw_in, 2U);
      (void)mmio.Write16(guest_addr, std::byteswap(raw_le));
      return;
    }
    if (byte_width == 4U) {
      std::uint32_t raw_le = 0U;
      std::memcpy(&raw_le, raw_in, 4U);
      (void)mmio.Write32(guest_addr, std::byteswap(raw_le));
      return;
    }
    if (byte_width == 8U) {
      std::uint64_t raw_le = 0ULL;
      std::memcpy(&raw_le, raw_in, 8U);
      (void)mmio.Write64(guest_addr, std::byteswap(raw_le));
      return;
    }
  }
  if (byte_width == 4U && (guest_addr & 3U) == 0U) {
    std::uint32_t raw_le = 0U;
    std::memcpy(&raw_le, raw_in, 4U);
    DispatchFastmemMmioWrite32(state, guest_addr, std::byteswap(raw_le));
    return;
  }
  std::uint32_t pos = 0U;
  while (pos < byte_width) {
    const std::uint32_t cur = guest_addr + pos;
    if ((cur & 3U) == 0U && (byte_width - pos) >= 4U) {
      std::uint32_t raw_le = 0U;
      std::memcpy(&raw_le, raw_in + pos, 4U);
      DispatchFastmemMmioWrite32(state, cur, std::byteswap(raw_le));
      pos += 4U;
    } else {
      const std::uint32_t aligned = cur & ~3U;
      std::uint32_t hv = DispatchFastmemMmioRead32(state, aligned);
      while (pos < byte_width && (((guest_addr + pos) & ~3U) == aligned)) {
        const std::uint32_t byte_idx = (guest_addr + pos) & 3U;
        const std::uint32_t shift = (3U - byte_idx) * 8U;
        hv = (hv & ~(0xFFU << shift)) | (static_cast<std::uint32_t>(raw_in[pos]) << shift);
        ++pos;
      }
      DispatchFastmemMmioWrite32(state, aligned, hv);
    }
  }
}

void ReadGuestOrMmioRawBytes(const ActiveGuestThreadState& state, std::uint32_t guest_addr,
                             std::uint8_t* raw_out, std::uint32_t byte_width) noexcept {
  if (state.memory == nullptr || state.memory->virtual_membase() == nullptr || byte_width == 0U) {
    return;
  }
  std::uint64_t cur = guest_addr;
  std::uint32_t rem = byte_width;
  std::uint32_t dst_off = 0U;
  std::uint8_t* const vmem = state.memory->virtual_membase();
  constexpr std::uint64_t k_mmio_begin = memory::mmio_region_base;
  constexpr std::uint64_t k_mmio_end =
      static_cast<std::uint64_t>(memory::mmio_region_base) + memory::mmio_region_size;

  if (rem > 0U && cur < k_mmio_begin) {
    const auto chunk = static_cast<std::uint32_t>(std::min<std::uint64_t>(rem, k_mmio_begin - cur));
    if (!state.memory->ReadGuardedVirtualBytes(static_cast<std::uint32_t>(cur), raw_out + dst_off,
                                               chunk)) {
      const ScopedHostFaultGuard fault_guard(state.ctx);
      std::memcpy(raw_out + dst_off, vmem + cur, chunk);
    }
    cur += chunk;
    dst_off += chunk;
    rem -= chunk;
  }
  if (rem > 0U && cur < k_mmio_end) {
    const auto chunk = static_cast<std::uint32_t>(std::min<std::uint64_t>(rem, k_mmio_end - cur));
    ReadFastmemMmioRawBytes(state, static_cast<std::uint32_t>(cur), raw_out + dst_off, chunk);
    cur += chunk;
    dst_off += chunk;
    rem -= chunk;
  }
  if (rem > 0U) {
    if (cur >= memory::physical_mirror_64k_base ||
        !state.memory->ReadGuardedVirtualBytes(static_cast<std::uint32_t>(cur), raw_out + dst_off,
                                               rem)) {
      const ScopedHostFaultGuard fault_guard(state.ctx);
      std::memcpy(raw_out + dst_off, vmem + cur, rem);
    }
  }
}

void WriteGuestOrMmioRawBytes(const ActiveGuestThreadState& state, std::uint32_t guest_addr,
                              const std::uint8_t* raw_in, std::uint32_t byte_width) noexcept {
  if (state.memory == nullptr || state.memory->virtual_membase() == nullptr || byte_width == 0U) {
    return;
  }
  std::uint64_t cur = guest_addr;
  std::uint32_t rem = byte_width;
  std::uint32_t src_off = 0U;
  std::uint8_t* const vmem = state.memory->virtual_membase();
  constexpr std::uint64_t k_mmio_begin = memory::mmio_region_base;
  constexpr std::uint64_t k_mmio_end =
      static_cast<std::uint64_t>(memory::mmio_region_base) + memory::mmio_region_size;

  // [S7-CPU-03]: Before writing to any non-MMIO guest RAM slice straddling the MMIO boundary,
  // check ShadowPageTable for SMC-protected translated code pages and notify g_smc_handler so
  // code-cache invalidation + host page unprotection occur cleanly before memcpy (guarded by
  // ScopedHostFaultGuard for any concurrent permission change).
  auto write_ram_chunk = [&](std::uint64_t addr, const std::uint8_t* src,
                             std::uint32_t len) noexcept {
    if (len == 0U) {
      return;
    }
    const auto first_p = static_cast<std::uint32_t>(addr >> memory::guest_page_shift_4k);
    const auto last_p = static_cast<std::uint32_t>(
        (addr + static_cast<std::uint64_t>(len) - 1ULL) >> memory::guest_page_shift_4k);
    SmcFaultHandler smc_cb = nullptr;
    void* smc_ud = nullptr;
    for (std::uint32_t p = first_p; p <= last_p; ++p) {
      const memory::ShadowPageEntry entry = state.memory->shadow_page_table().Load(p);
      if (entry.HasTranslatedCode()) {
        if (smc_cb == nullptr) {
          smc_cb = g_smc_handler.load(std::memory_order_acquire);
          smc_ud = g_smc_user_data.load(std::memory_order_acquire);
        }
        if (smc_cb != nullptr) {
          (void)smc_cb(p << memory::guest_page_shift_4k, smc_ud);
        }
      }
    }
    if (addr < memory::physical_mirror_64k_base &&
        state.memory->WriteGuardedVirtualBytes(static_cast<std::uint32_t>(addr), src, len)) {
      return;
    }
    const ScopedHostFaultGuard fault_guard(state.ctx);
    std::memcpy(vmem + addr, src, len);
  };

  if (rem > 0U && cur < k_mmio_begin) {
    const auto chunk = static_cast<std::uint32_t>(std::min<std::uint64_t>(rem, k_mmio_begin - cur));
    write_ram_chunk(cur, raw_in + src_off, chunk);
    cur += chunk;
    src_off += chunk;
    rem -= chunk;
  }
  if (rem > 0U && cur < k_mmio_end) {
    const auto chunk = static_cast<std::uint32_t>(std::min<std::uint64_t>(rem, k_mmio_end - cur));
    WriteFastmemMmioRawBytes(state, static_cast<std::uint32_t>(cur), raw_in + src_off, chunk);
    cur += chunk;
    src_off += chunk;
    rem -= chunk;
  }
  if (rem > 0U) {
    write_ram_chunk(cur, raw_in + src_off, rem);
  }
}

[[nodiscard]] std::uint64_t DecodeSignExtendedLoad(const std::uint8_t* raw_buf,
                                                   std::uint32_t byte_width,
                                                   bool sign_ext_to_64) noexcept {
  if (sign_ext_to_64) {
    if (byte_width == 1U) {
      std::int8_t s8 = 0;
      std::memcpy(&s8, raw_buf, 1U);
      return static_cast<std::uint64_t>(static_cast<std::int64_t>(s8));
    }
    if (byte_width == 2U) {
      std::int16_t s16 = 0;
      std::memcpy(&s16, raw_buf, 2U);
      return static_cast<std::uint64_t>(static_cast<std::int64_t>(s16));
    }
    std::int32_t s32 = 0;
    std::memcpy(&s32, raw_buf, 4U);
    return static_cast<std::uint64_t>(static_cast<std::int64_t>(s32));
  }
  if (byte_width == 1U) {
    std::int8_t s8 = 0;
    std::memcpy(&s8, raw_buf, 1U);
    return static_cast<std::uint32_t>(static_cast<std::int32_t>(s8));
  }
  std::int16_t s16 = 0;
  std::memcpy(&s16, raw_buf, 2U);
  return static_cast<std::uint32_t>(static_cast<std::int32_t>(s16));
}

// Forward declaration for off-signal SMC fallback LSE rollback.
void RollbackFaultingLseInFlight(const ActiveGuestThreadState& state, std::uintptr_t host_pc,
                                 const void* ucontext_ptr,
                                 std::uint32_t fallback_guest_addr) noexcept;

// Executed in NORMAL thread context via the MAP_JIT FastmemMmioTrampoline (NEVER on the signal
// stack!), so acquiring MmioRegistry's shared_lock, VirtualHeap::mutex_, A64CodeCache mutexes,
// and running GPU/APU/SMC/PAGE_GUARD callbacks are 100% async-signal-safe ([S6-CPU-04],
// [P1-MEM-06], [P1-CPU-05]).
extern "C" void XelloExecuteFastmemMmioTrap(ActiveGuestThreadState* state) noexcept {
  if (state == nullptr) {
    return;
  }
  FastmemMmioTrapContext& trap = state->fastmem_mmio_trap;
  const FastmemTrapReason reason = trap.reason;
  const FastmemMmioOpKind op = trap.op;
  const std::uint32_t ea = trap.guest_ea;
  const std::uint32_t width = trap.byte_width;
  const std::uint8_t rt = trap.rt;
  const std::uint8_t rt2 = trap.rt2;
  const std::uint8_t wb_rn = trap.wb_rn;
  const std::uint64_t wb_val = trap.writeback_val;
  const std::uint8_t deliver_guard = trap.deliver_guard_fault;
  const bool trap_released = (trap.reservation_released != 0U);
  const int trap_sig = trap.signal_number;
  const std::uint32_t fault_guest_addr = trap.fault_guest_addr;
  const std::uintptr_t fault_host_pc = trap.fault_host_pc;
  const std::uintptr_t fault_host_fp = trap.fault_host_fp;
  const std::uintptr_t fault_addr = trap.fault_addr;

  // Clear active guard BEFORE invoking device/SMC/heap callbacks so nested guest callbacks can
  // cleanly handle their own fastmem traps if needed.
  trap.active = 0U;
  std::atomic_signal_fence(std::memory_order_release);

  // [P1-CPU-05]: Off-signal SMC write callback execution in normal thread context!
  if (reason == FastmemTrapReason::kSmcWrite) {
    SmcFaultHandler smc_cb = g_smc_handler.load(std::memory_order_acquire);
    void* smc_ud = g_smc_user_data.load(std::memory_order_acquire);
    const bool handled = (smc_cb != nullptr) && smc_cb(fault_guest_addr, smc_ud);
    const bool can_recover = state->has_recovery_jmp && state->recovery_jmp != nullptr;
    state->last_fault = GuestFaultRecord{
        .signal_number = trap_sig,
        .kind = GuestFaultKind::kGuestSmcWrite,
        .host_pc = fault_host_pc,
        .fault_addr = fault_addr,
        .guest_addr = fault_guest_addr,
        .reservation_released = trap_released,
        .handled = handled || can_recover,
        .host_fp = fault_host_fp,
        .nt_status = handled ? 0U : k_status_access_violation,
    };
    if (handled) {
      return;  // Trampoline restores all guest regs & re-executes faulting store at resume_pc!
    }
    RollbackFaultingLseInFlight(*state, fault_host_pc, nullptr, ea);
    if (can_recover) {
      if (state->ctx != nullptr) {
        state->ctx->host_fault_guard = 0U;
      }
      ::siglongjmp(*state->recovery_jmp, trap_sig != 0 ? trap_sig : SIGSEGV);
    }
    // Unguarded execution with an unhandled SMC fault: re-raise outside guest PC so SignalHandler
    // chains cleanly to the previous/default OS handler instead of re-executing resume_pc forever.
    ::raise(trap_sig != 0 ? trap_sig : SIGSEGV);
    return;
  }

  // [P1-MEM-06]: Off-signal one-shot PAGE_GUARD consumption & STATUS_GUARD_PAGE_VIOLATION!
  if (reason == FastmemTrapReason::kGuardedHostPage && deliver_guard != 0U) {
    if (state->memory != nullptr) {
      (void)state->memory->ConsumeGuardPage(fault_guest_addr);
    }
    const bool can_recover = state->has_recovery_jmp && state->recovery_jmp != nullptr;
    state->last_fault = GuestFaultRecord{
        .signal_number = trap_sig,
        .kind = GuestFaultKind::kGuestGuardPage,
        .host_pc = fault_host_pc,
        .fault_addr = fault_addr,
        .guest_addr = fault_guest_addr,
        .reservation_released = trap_released,
        .handled = can_recover,
        .host_fp = fault_host_fp,
        .nt_status = k_status_guard_page_violation,
    };
    if (can_recover) {
      if (state->ctx != nullptr) {
        state->ctx->host_fault_guard = 0U;
      }
      ::siglongjmp(*state->recovery_jmp, trap_sig != 0 ? trap_sig : SIGBUS);
    }
    ::raise(trap_sig != 0 ? trap_sig : SIGBUS);
    return;
  }

  std::array<std::uint8_t, 32U> raw_buf{};

  switch (op) {
    case FastmemMmioOpKind::kGprLoadUnsigned:
    case FastmemMmioOpKind::kGprLoadSigned64:
    case FastmemMmioOpKind::kGprLoadSigned32: {
      ReadGuestOrMmioRawBytes(*state, ea, raw_buf.data(), width);
      if (rt < 31U && rt != 18U) {
        std::uint64_t loaded = 0ULL;
        if (op == FastmemMmioOpKind::kGprLoadUnsigned) {
          std::memcpy(&loaded, raw_buf.data(), width);
        } else {
          loaded = DecodeSignExtendedLoad(raw_buf.data(), width,
                                          op == FastmemMmioOpKind::kGprLoadSigned64);
        }
        trap.gpr[rt] = loaded;
      }
      break;
    }
    case FastmemMmioOpKind::kGprStore: {
      const std::uint64_t src_val = (rt < 31U && rt != 18U) ? trap.gpr[rt] : 0ULL;
      std::memcpy(raw_buf.data(), &src_val, width);
      WriteGuestOrMmioRawBytes(*state, ea, raw_buf.data(), width);
      break;
    }
    case FastmemMmioOpKind::kSimdLoad: {
      ReadGuestOrMmioRawBytes(*state, ea, raw_buf.data(), width);
      if (rt < 32U) {
        std::uint8_t* dst_q = trap.vec.data() + (static_cast<std::size_t>(rt) * 16U);
        std::memset(dst_q, 0, 16U);
        std::memcpy(dst_q, raw_buf.data(), width);
      }
      break;
    }
    case FastmemMmioOpKind::kSimdStore: {
      if (rt < 32U) {
        const std::uint8_t* src_q = trap.vec.data() + (static_cast<std::size_t>(rt) * 16U);
        std::memcpy(raw_buf.data(), src_q, width);
      }
      WriteGuestOrMmioRawBytes(*state, ea, raw_buf.data(), width);
      break;
    }
    case FastmemMmioOpKind::kGprPairLoad:
    case FastmemMmioOpKind::kGprPairLoadSigned: {
      ReadGuestOrMmioRawBytes(*state, ea, raw_buf.data(), width * 2U);
      const bool sign_ext = (op == FastmemMmioOpKind::kGprPairLoadSigned);
      if (rt < 31U && rt != 18U) {
        std::uint64_t v0 = 0ULL;
        if (sign_ext) {
          v0 = DecodeSignExtendedLoad(raw_buf.data(), width, /*sign_ext_to_64=*/true);
        } else {
          std::memcpy(&v0, raw_buf.data(), width);
        }
        trap.gpr[rt] = v0;
      }
      if (rt2 < 31U && rt2 != 18U) {
        std::uint64_t v1 = 0ULL;
        if (sign_ext) {
          v1 = DecodeSignExtendedLoad(raw_buf.data() + width, width, /*sign_ext_to_64=*/true);
        } else {
          std::memcpy(&v1, raw_buf.data() + width, width);
        }
        trap.gpr[rt2] = v1;
      }
      break;
    }
    case FastmemMmioOpKind::kGprPairStore: {
      const std::uint64_t v0 = (rt < 31U && rt != 18U) ? trap.gpr[rt] : 0ULL;
      const std::uint64_t v1 = (rt2 < 31U && rt2 != 18U) ? trap.gpr[rt2] : 0ULL;
      std::memcpy(raw_buf.data(), &v0, width);
      std::memcpy(raw_buf.data() + width, &v1, width);
      WriteGuestOrMmioRawBytes(*state, ea, raw_buf.data(), width * 2U);
      break;
    }
    case FastmemMmioOpKind::kSimdPairLoad: {
      ReadGuestOrMmioRawBytes(*state, ea, raw_buf.data(), width * 2U);
      if (rt < 32U) {
        std::uint8_t* dst_q0 = trap.vec.data() + (static_cast<std::size_t>(rt) * 16U);
        std::memset(dst_q0, 0, 16U);
        std::memcpy(dst_q0, raw_buf.data(), width);
      }
      if (rt2 < 32U) {
        std::uint8_t* dst_q1 = trap.vec.data() + (static_cast<std::size_t>(rt2) * 16U);
        std::memset(dst_q1, 0, 16U);
        std::memcpy(dst_q1, raw_buf.data() + width, width);
      }
      break;
    }
    case FastmemMmioOpKind::kSimdPairStore: {
      if (rt < 32U) {
        std::memcpy(raw_buf.data(), trap.vec.data() + (static_cast<std::size_t>(rt) * 16U), width);
      }
      if (rt2 < 32U) {
        std::memcpy(raw_buf.data() + width, trap.vec.data() + (static_cast<std::size_t>(rt2) * 16U),
                    width);
      }
      WriteGuestOrMmioRawBytes(*state, ea, raw_buf.data(), width * 2U);
      break;
    }
    case FastmemMmioOpKind::kDcZva: {
      std::array<std::uint8_t, 128U> zeros{};
      std::uint32_t pos = 0U;
      while (pos < width) {
        const std::uint32_t chunk = std::min<std::uint32_t>(width - pos, 128U);
        WriteGuestOrMmioRawBytes(*state, ea + pos, zeros.data(), chunk);
        pos += chunk;
      }
      break;
    }
    case FastmemMmioOpKind::kNone:
      break;
  }

  if (wb_rn < 31U && wb_rn != 18U) {
    trap.gpr[wb_rn] = wb_val;
  }
}

void EmitTrampolineMov64(Xbyak_aarch64::CodeGenerator& cg, const Xbyak_aarch64::XReg& dst,
                         std::uint64_t val) {
  cg.movz(dst, static_cast<std::uint32_t>(val & 0xFFFFULL), 0U);
  cg.movk(dst, static_cast<std::uint32_t>((val >> 16U) & 0xFFFFULL), 16U);
  cg.movk(dst, static_cast<std::uint32_t>((val >> 32U) & 0xFFFFULL), 32U);
  cg.movk(dst, static_cast<std::uint32_t>((val >> 48U) & 0xFFFFULL), 48U);
}

void EnsureFastmemMmioTrampoline() noexcept {
  std::call_once(g_trampoline_once, []() noexcept {
    try {
      const A64CpuFeatures feats = A64CpuFeatures::DetectHost();
      const std::uint32_t zva_bytes =
          (feats.dczid_block_bytes >= 4U && std::has_single_bit(feats.dczid_block_bytes))
              ? feats.dczid_block_bytes
              : 64U;
      g_host_dczid_block_bytes.store(zva_bytes, std::memory_order_release);

      using namespace Xbyak_aarch64;
      struct TrampolineNoProtectAllocator final : Xbyak_aarch64::Allocator {
        [[nodiscard]] bool useProtect() const override { return false; }
      };
      TrampolineNoProtectAllocator no_protect_alloc;
      std::vector<std::uint32_t> scratch_words(256U, 0U);
      CodeGenerator cg(scratch_words.size() * sizeof(std::uint32_t), scratch_words.data(),
                       &no_protect_alloc);

      // BTI jc landing pad
      cg.dd(0xD50324DFU);

      // Build 32-byte Darwin ARM64 stack frame for C++ call.
      // Entry: x0 = ActiveGuestThreadState*, x1 = FastmemMmioTrapContext*.
      cg.stp(cg.x29, cg.x30, pre_ptr(cg.sp, -32));
      cg.mov(cg.x29, cg.sp);
      cg.mov(cg.x19, cg.x1);

      // Clear guest managed FPCR bits (DN/FZ/RMode/AH/FIZ = 0x03C00003) before entering C++.
      cg.dd(0xD53B4410U);  // MRS X16, FPCR
      cg.and_(cg.x16, cg.x16, ~0x03C00000ULL);
      cg.and_(cg.x16, cg.x16, ~0x00000003ULL);
      cg.dd(0xD51B4410U);  // MSR FPCR, X16

      // Call C++ MMIO handler in normal thread context!
      EmitTrampolineMov64(cg, cg.x16,
                          reinterpret_cast<std::uintptr_t>(&XelloExecuteFastmemMmioTrap));
      cg.blr(cg.x16);

      // Pop trampoline frame so SP equals exact guest SP before restoring registers!
      cg.add(cg.sp, cg.sp, 32U);

      // Restore guest FPCR, FPSR, and NZCV flags from FastmemMmioTrapContext (x19).
      cg.ldr(cg.x16,
             ptr(cg.x19, static_cast<std::int32_t>(offsetof(FastmemMmioTrapContext, saved_fpcr))));
      cg.dd(0xD51B4410U);  // MSR FPCR, X16
      cg.ldr(cg.x16,
             ptr(cg.x19, static_cast<std::int32_t>(offsetof(FastmemMmioTrapContext, saved_fpsr))));
      cg.dd(0xD51B4430U);  // MSR FPSR, X16
      cg.ldr(cg.x16,
             ptr(cg.x19, static_cast<std::int32_t>(offsetof(FastmemMmioTrapContext, cpsr_nzcv))));
      cg.dd(0xD51B4210U);  // MSR NZCV, X16

      // Restore all 32 128-bit NEON registers q0..q31.
      for (std::uint32_t v = 0U; v < 32U; v += 2U) {
        const auto off =
            static_cast<std::int32_t>(offsetof(FastmemMmioTrapContext, vec) + (v * 16U));
        cg.ldp(QReg(v), QReg(v + 1U), ptr(cg.x19, off));
      }

      // Restore GPRs x0..x15 and x20..x29 (STRICTLY never touch x18!).
      for (std::uint32_t r = 0U; r < 16U; r += 2U) {
        cg.ldp(XReg(r), XReg(r + 1U), ptr(cg.x19, static_cast<std::int32_t>(r * 8U)));
      }
      for (std::uint32_t r = 20U; r < 30U; r += 2U) {
        cg.ldp(XReg(r), XReg(r + 1U), ptr(cg.x19, static_cast<std::int32_t>(r * 8U)));
      }

      // Branch on jump_reg WITHOUT modifying NZCV (use TBNZ only!).
      Label exit_via_x16;
      Label exit_via_x17;
      cg.ldrb(cg.w16,
              ptr(cg.x19, static_cast<std::int32_t>(offsetof(FastmemMmioTrapContext, jump_reg))));
      cg.tbnz(cg.w16, 0U, exit_via_x16);
      cg.tbnz(cg.w16, 1U, exit_via_x17);

      // Exit 0 (default for all compiled JIT/AOT frames where x30 is saved on [sp + 8]):
      cg.ldp(cg.x16, cg.x17, ptr(cg.x19, 16 * 8));
      cg.ldr(cg.x30,
             ptr(cg.x19, static_cast<std::int32_t>(offsetof(FastmemMmioTrapContext, resume_pc))));
      cg.ldr(cg.x19, ptr(cg.x19, 19 * 8));
      cg.ret();

      // Exit 1 (raw hand-assembled leaf stub where x30 is live & x16 is dead):
      cg.L(exit_via_x16);
      cg.ldr(cg.x17, ptr(cg.x19, 17 * 8));
      cg.ldr(cg.x30, ptr(cg.x19, 30 * 8));
      cg.ldr(cg.x16,
             ptr(cg.x19, static_cast<std::int32_t>(offsetof(FastmemMmioTrapContext, resume_pc))));
      cg.ldr(cg.x19, ptr(cg.x19, 19 * 8));
      cg.ret(cg.x16);

      // Exit 2 (raw hand-assembled leaf stub where x30 & x16 are live & x17 is dead):
      cg.L(exit_via_x17);
      cg.ldr(cg.x16, ptr(cg.x19, 16 * 8));
      cg.ldr(cg.x30, ptr(cg.x19, 30 * 8));
      cg.ldr(cg.x17,
             ptr(cg.x19, static_cast<std::int32_t>(offsetof(FastmemMmioTrapContext, resume_pc))));
      cg.ldr(cg.x19, ptr(cg.x19, 19 * 8));
      cg.ret(cg.x17);

      cg.ready();
      const std::size_t byte_len = cg.getSize();
      if (byte_len == 0U || (byte_len % sizeof(std::uint32_t)) != 0U ||
          byte_len > memory::host_page_size_16k) {
        return;
      }
      const std::span<const std::uint32_t> words(
          reinterpret_cast<const std::uint32_t*>(cg.getCode()), byte_len / sizeof(std::uint32_t));
      if (!AuditArm64Instructions(words).IsClean()) {
        return;
      }

      void* page = ::mmap(nullptr, memory::host_page_size_16k, PROT_READ | PROT_WRITE | PROT_EXEC,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
      if (page == MAP_FAILED) {
        return;
      }
      if (!JitCodeWriter::WriteBytes(page, words.data(), byte_len, /*flush_icache=*/true)) {
        (void)::munmap(page, memory::host_page_size_16k);
        return;
      }
      g_fastmem_mmio_trampoline.store(page, std::memory_order_release);
    } catch (...) {
      g_fastmem_mmio_trampoline.store(nullptr, std::memory_order_release);
    }
  });
}

struct DecodedArm64MemOp {
  FastmemMmioOpKind op = FastmemMmioOpKind::kNone;
  std::uint64_t host_ea = 0ULL;
  std::uint32_t elem_bytes = 0U;
  std::uint32_t total_bytes = 0U;
  std::uint8_t rt = 0U;
  std::uint8_t rt2 = 0U;
  bool is_store = false;
  bool is_prefetch = false;
  bool writeback_rn = false;
  std::uint32_t base_rn = 0xFFU;
  std::uint32_t wb_rn = 0xFFU;
  std::uint64_t writeback_val = 0ULL;
};

[[nodiscard]] bool DecodeFaultingArm64MemOp(const _STRUCT_ARM_THREAD_STATE64& ss,
                                            std::uintptr_t host_pc,
                                            DecodedArm64MemOp* out) noexcept {
  if (out == nullptr || host_pc == 0U || (host_pc & 3U) != 0U) {
    return false;
  }
  *out = DecodedArm64MemOp{};

  std::uint32_t insn = 0U;
  std::memcpy(&insn, std::bit_cast<const void*>(host_pc), sizeof(insn));

  if ((insn & 0xFFFFFFE0U) == 0xD50B7420U) {
    // DC ZVA, Xt (Xenon dcbz128): zeroes `dczid_block_bytes` aligned down to block boundary.
    out->rt = static_cast<std::uint8_t>(insn & 0x1FU);
    out->base_rn = out->rt;
    const std::uint32_t zva_bytes = g_host_dczid_block_bytes.load(std::memory_order_acquire);
    if (zva_bytes == 0U || !std::has_single_bit(zva_bytes)) {
      return false;
    }
    const std::uint64_t raw_ea = ReadDarwinGpr64(ss, out->rt, /*sp_for_31=*/false);
    out->host_ea = raw_ea & ~static_cast<std::uint64_t>(zva_bytes - 1U);
    out->op = FastmemMmioOpKind::kDcZva;
    out->elem_bytes = zva_bytes;
    out->total_bytes = zva_bytes;
    out->is_store = true;
    return true;
  }

  if ((insn & 0x38000000U) == 0x28000000U && (((insn >> 23U) & 7U) <= 3U)) {
    // Load/Store Register Pair (LDP / STP / LDNP / STNP — incl. STP XZR, XZR for dcbz fallback).
    const std::uint32_t opc = (insn >> 30U) & 3U;
    const bool is_simd_fp = ((insn >> 26U) & 1U) != 0U;
    const std::uint32_t pair_mode = (insn >> 23U) & 7U;
    const bool is_load = ((insn >> 22U) & 1U) != 0U;
    const std::uint32_t imm7 = (insn >> 15U) & 0x7FU;
    out->rt2 = static_cast<std::uint8_t>((insn >> 10U) & 0x1FU);
    const std::uint32_t rn = (insn >> 5U) & 0x1FU;
    out->base_rn = rn;
    out->rt = static_cast<std::uint8_t>(insn & 0x1FU);

    if (opc == 3U) {
      return false;
    }
    std::uint32_t scale = 0U;
    if (is_simd_fp) {
      scale = 2U + opc;  // 2=S(4B), 3=D(8B), 4=Q(16B)
      out->op = is_load ? FastmemMmioOpKind::kSimdPairLoad : FastmemMmioOpKind::kSimdPairStore;
    } else {
      if (opc == 1U) {
        if (!is_load) {
          return false;  // STGP (MTE) not supported
        }
        scale = 2U;  // LDPSW (signed 32 -> 64)
        out->op = FastmemMmioOpKind::kGprPairLoadSigned;
      } else {
        scale = (opc == 2U) ? 3U : 2U;
        out->op = is_load ? FastmemMmioOpKind::kGprPairLoad : FastmemMmioOpKind::kGprPairStore;
      }
    }
    const std::uint64_t base_val = ReadDarwinGpr64(ss, rn, /*sp_for_31=*/true);
    const std::uint64_t simm7_u64 = (static_cast<std::uint64_t>(imm7) ^ 0x40ULL) - 0x40ULL;
    const std::uint64_t next_base = base_val + (simm7_u64 << scale);
    out->host_ea = (pair_mode == 1U) ? base_val : next_base;
    if (pair_mode == 1U || pair_mode == 3U) {
      out->writeback_rn = true;
      out->wb_rn = rn;
      out->writeback_val = next_base;
    }
    // [S7-CPU-03]: Suppress GPR writeback on LDP/LDPSW when wb_rn aliases rt or rt2.
    if (out->writeback_rn && !is_simd_fp && is_load &&
        (out->wb_rn == out->rt || out->wb_rn == out->rt2)) {
      out->writeback_rn = false;
    }
    out->elem_bytes = 1U << scale;
    out->total_bytes = out->elem_bytes * 2U;
    out->is_store = !is_load;
    return true;
  }

  // Single-register Load/Store (register offset, scaled imm12, unscaled/pre/post imm9).
  const std::uint32_t size_bits = (insn >> 30U) & 3U;
  const bool is_simd_fp = ((insn >> 26U) & 1U) != 0U;
  const std::uint32_t opc = (insn >> 22U) & 3U;
  const std::uint32_t rn = (insn >> 5U) & 0x1FU;
  out->base_rn = rn;
  out->rt = static_cast<std::uint8_t>(insn & 0x1FU);

  std::uint32_t scale = size_bits;
  if (is_simd_fp) {
    if (opc >= 2U && size_bits != 0U) {
      return false;
    }
    scale = ((opc & 2U) << 1U) | size_bits;  // 0..4 -> 1, 2, 4, 8, 16 bytes
  } else {
    if (opc == 3U && size_bits >= 2U) {
      return false;
    }
  }

  const std::uint64_t base_val = ReadDarwinGpr64(ss, rn, /*sp_for_31=*/true);
  if ((insn & 0x3B200C00U) == 0x38200800U) {
    const std::uint32_t rm = (insn >> 16U) & 0x1FU;
    const std::uint32_t option = (insn >> 13U) & 7U;
    const std::uint32_t s_bit = (insn >> 12U) & 1U;
    const std::uint32_t shift = (s_bit != 0U) ? scale : 0U;
    const std::uint64_t rm_val = ReadDarwinGpr64(ss, rm, /*sp_for_31=*/false);
    std::uint64_t ext_off = 0ULL;
    switch (option) {
      case 0b010U:  // UXTW
        ext_off = static_cast<std::uint64_t>(static_cast<std::uint32_t>(rm_val)) << shift;
        break;
      case 0b011U:  // LSL / UXTX
        ext_off = rm_val << shift;
        break;
      case 0b110U:  // SXTW
        ext_off =
            static_cast<std::uint64_t>(static_cast<std::int64_t>(static_cast<std::int32_t>(rm_val)))
            << shift;
        break;
      case 0b111U:  // SXTX
        ext_off = rm_val << shift;
        break;
      default:
        return false;
    }
    out->host_ea = base_val + ext_off;
  } else if ((insn & 0x3B000000U) == 0x39000000U) {
    const std::uint64_t imm12 = (insn >> 10U) & 0xFFFU;
    out->host_ea = base_val + (imm12 << scale);
  } else if ((insn & 0x3B200000U) == 0x38000000U) {
    const std::uint32_t idx_mode = (insn >> 10U) & 3U;
    if (idx_mode == 2U) {
      return false;  // LDTR/STTR unprivileged
    }
    const std::uint64_t imm9 = (insn >> 12U) & 0x1FFU;
    const std::uint64_t simm9_u64 = (imm9 ^ 0x100ULL) - 0x100ULL;
    const std::uint64_t next_base = base_val + simm9_u64;
    out->host_ea = (idx_mode == 1U) ? base_val : next_base;
    if (idx_mode == 1U || idx_mode == 3U) {
      out->writeback_rn = true;
      out->wb_rn = rn;
      out->writeback_val = next_base;
    }
  } else {
    return false;
  }

  // PRFM prefetch: architectural no-op.
  if (!is_simd_fp && opc == 2U && size_bits == 3U) {
    out->is_prefetch = true;
    out->elem_bytes = 8U;
    out->total_bytes = 8U;
    return true;
  }

  out->elem_bytes = 1U << scale;
  out->total_bytes = out->elem_bytes;
  if (is_simd_fp) {
    const bool is_load = (opc & 1U) != 0U;
    out->op = is_load ? FastmemMmioOpKind::kSimdLoad : FastmemMmioOpKind::kSimdStore;
    out->is_store = !is_load;
  } else if (opc == 0U) {
    out->op = FastmemMmioOpKind::kGprStore;
    out->is_store = true;
  } else if (opc == 1U) {
    out->op = FastmemMmioOpKind::kGprLoadUnsigned;
    out->is_store = false;
  } else if (opc == 2U) {
    out->op = FastmemMmioOpKind::kGprLoadSigned64;
    out->is_store = false;
  } else {
    out->op = FastmemMmioOpKind::kGprLoadSigned32;
    out->is_store = false;
  }

  if (out->writeback_rn && !is_simd_fp && opc != 0U && out->wb_rn == out->rt) {
    out->writeback_rn = false;
  }
  return true;
}

[[nodiscard]] std::uint8_t ComputeTrampolineJumpReg(const ActiveGuestThreadState& state,
                                                    const _STRUCT_ARM_THREAD_STATE64& ss,
                                                    std::uintptr_t host_pc,
                                                    const DecodedArm64MemOp* decoded) noexcept {
  const std::uint64_t host_sp = ReadDarwinGpr64(ss, 31U, /*sp_for_31=*/true);
  const std::uint64_t host_fp = ReadDarwinGpr64(ss, 29U, /*sp_for_31=*/false);
  const std::uint64_t cur_lr = ReadDarwinGpr64(ss, 30U, /*sp_for_31=*/false);
  constexpr std::uint64_t k_max_frame_delta = 1024ULL * 1024ULL;
  bool x30_is_dead = false;
  if (host_sp != 0ULL && (host_sp & 0xFULL) == 0ULL && host_fp != 0ULL &&
      (host_fp & 0xFULL) == 0ULL && host_sp <= host_fp &&
      (host_fp - host_sp) <= k_max_frame_delta) {
    std::uintptr_t saved_lr = 0U;
    std::memcpy(&saved_lr, std::bit_cast<const void*>(static_cast<std::uintptr_t>(host_fp + 8ULL)),
                sizeof(saved_lr));
    x30_is_dead =
        (static_cast<std::uint64_t>(saved_lr) == cur_lr) ||
        A64ExceptionHandler::IsGuestCodePc(state.code_cache, saved_lr) ||
        A64ExceptionHandler::IsGuestCodePc(state.code_cache, static_cast<std::uintptr_t>(cur_lr));
  }
  if (x30_is_dead) {
    return 0U;  // x30
  }
  if (decoded != nullptr) {
    const bool x16_live = (decoded->base_rn == 16U) ||
                          (!decoded->is_store &&
                           (decoded->op == FastmemMmioOpKind::kGprLoadUnsigned ||
                            decoded->op == FastmemMmioOpKind::kGprLoadSigned64 ||
                            decoded->op == FastmemMmioOpKind::kGprLoadSigned32) &&
                           decoded->rt == 16U) ||
                          (!decoded->is_store &&
                           (decoded->op == FastmemMmioOpKind::kGprPairLoad ||
                            decoded->op == FastmemMmioOpKind::kGprPairLoadSigned) &&
                           (decoded->rt == 16U || decoded->rt2 == 16U)) ||
                          (decoded->writeback_rn && decoded->wb_rn == 16U);
    return x16_live ? 2U : 1U;
  }
  if (host_pc != 0U && (host_pc & 3U) == 0U) {
    std::uint32_t insn = 0U;
    std::memcpy(&insn, std::bit_cast<const void*>(host_pc), sizeof(insn));
    const std::uint32_t rt = insn & 0x1FU;
    const std::uint32_t rn = (insn >> 5U) & 0x1FU;
    const std::uint32_t rt2 = (insn >> 10U) & 0x1FU;
    const std::uint32_t rm = (insn >> 16U) & 0x1FU;
    if (rt == 16U || rn == 16U || rt2 == 16U || rm == 16U) {
      return 2U;
    }
  }
  return 1U;
}

void RedirectUcontextToFastmemTrampoline(
    ActiveGuestThreadState& state, _STRUCT_ARM_THREAD_STATE64& ss,
    const _STRUCT_ARM_NEON_STATE64& ns, void* trampoline, std::uint64_t resume_pc,
    std::uint8_t jump_reg, FastmemTrapReason reason, FastmemMmioOpKind op, std::uint32_t guest_ea,
    std::uint32_t elem_bytes, std::uint8_t rt, std::uint8_t rt2, bool writeback_rn,
    std::uint32_t wb_rn, std::uint64_t writeback_val, bool deliver_guard_fault, int sig,
    std::uintptr_t fault_host_pc, std::uintptr_t fault_host_fp, std::uintptr_t fault_addr,
    std::uint32_t fault_guest_addr, bool released) noexcept {
  FastmemMmioTrapContext& trap = state.fastmem_mmio_trap;
  const std::uint64_t host_fp = ReadDarwinGpr64(ss, 29U, /*sp_for_31=*/false);
  for (std::uint32_t r = 0U; r <= 28U; ++r) {
    trap.gpr[r] = (r == 18U) ? 0ULL : ss.__x[r];
  }
  trap.gpr[29] = host_fp;
  trap.gpr[30] = ReadDarwinGpr64(ss, 30U, /*sp_for_31=*/false);
  trap.gpr[31] = 0ULL;
  std::memcpy(trap.vec.data(), ns.__v, sizeof(trap.vec));
  trap.resume_pc = resume_pc;
  trap.cpsr_nzcv = static_cast<std::uint64_t>(ss.__cpsr & 0xF0000000U);
  trap.saved_fpcr = static_cast<std::uint64_t>(ns.__fpcr);
  trap.saved_fpsr = static_cast<std::uint64_t>(ns.__fpsr);
  trap.guest_ea = guest_ea;
  trap.byte_width = elem_bytes;
  trap.op = op;
  trap.rt = rt;
  trap.rt2 = rt2;
  trap.wb_rn = (writeback_rn && wb_rn < 31U) ? static_cast<std::uint8_t>(wb_rn) : 0xFFU;
  trap.writeback_val = writeback_val;
  trap.jump_reg = jump_reg;
  trap.reason = reason;
  trap.reservation_released = released ? 1U : 0U;
  trap.deliver_guard_fault = deliver_guard_fault ? 1U : 0U;
  trap.signal_number = sig;
  trap.fault_guest_addr = fault_guest_addr;
  trap.fault_host_pc = fault_host_pc;
  trap.fault_host_fp = fault_host_fp;
  trap.fault_addr = fault_addr;
  trap.active = 1U;
  std::atomic_signal_fence(std::memory_order_release);

  // If writeback targeted SP (r31), update SP in ucontext directly before trampoline entry.
  if (writeback_rn && wb_rn == 31U) {
    WriteDarwinGpr64(ss, 31U, writeback_val, /*sp_for_31=*/true);
  }

  // Redirect execution out of signal context into MAP_JIT FastmemMmioTrampoline!
  ss.__x[0] = reinterpret_cast<std::uintptr_t>(&state);
  ss.__x[1] = reinterpret_cast<std::uintptr_t>(&trap);
  AdvanceDarwinPc(ss, reinterpret_cast<std::uintptr_t>(trampoline));
}

[[nodiscard]] bool IsPermanentProtectZeroPage(const memory::Memory* mem, std::uint32_t page_4k,
                                              memory::ShadowPageEntry entry) noexcept {
  return mem != nullptr && page_4k == 0U && entry.IsGuard() &&
         entry.Access() == memory::PageAccess::kNoAccess && mem->Config().protect_zero;
}

// Async-signal-safe fastmem MMIO trap decoder ([S6-CPU-04]):
// Runs inside SignalHandler with ZERO host locks, ZERO C++ thread_local (_tlv_get_addr), ZERO
// allocations, and ZERO device callbacks! Decodes the faulting ARM64 load/store/LDP/STP/DC ZVA
// instruction (including boundary-straddling 0x7EFFFFFE/0x7FFFFFFE accesses), snapshots guest
// registers into `state.fastmem_mmio_trap`, and redirects Darwin `uc_mcontext->__ss.__pc` to the
// MAP_JIT FastmemMmioTrampoline so C++ MmioRegistry executes strictly in normal thread context!
[[nodiscard]] bool TryPrepareFastmemMmioTrap(ActiveGuestThreadState& state, std::uintptr_t host_pc,
                                             void* ucontext_ptr) noexcept {
  if (ucontext_ptr == nullptr || host_pc == 0U || (host_pc & 3U) != 0U || state.memory == nullptr ||
      state.memory->virtual_membase() == nullptr || state.fastmem_mmio_trap.active != 0U) {
    return false;
  }
  void* const trampoline = g_fastmem_mmio_trampoline.load(std::memory_order_acquire);
  if (trampoline == nullptr) {
    return false;
  }
  auto* uc = static_cast<ucontext_t*>(ucontext_ptr);
  if (uc->uc_mcontext == nullptr) {
    return false;
  }
  _STRUCT_ARM_THREAD_STATE64& ss = uc->uc_mcontext->__ss;
  const _STRUCT_ARM_NEON_STATE64& ns = uc->uc_mcontext->__ns;

  DecodedArm64MemOp decoded{};
  if (!DecodeFaultingArm64MemOp(ss, host_pc, &decoded)) {
    return false;
  }

  std::uint32_t ea_guest_addr = 0U;
  if (!TryTranslateFaultAddress(state.memory, static_cast<std::uintptr_t>(decoded.host_ea),
                                &ea_guest_addr)) {
    return false;
  }

  if (decoded.is_prefetch) {
    if (!memory::Memory::IsMmioWindowAddress(ea_guest_addr)) {
      return false;
    }
    AdvanceDarwinPc(ss, host_pc + 4U);
    return true;
  }

  if (!memory::Memory::OverlapsMmioWindow(ea_guest_addr, decoded.total_bytes)) {
    return false;
  }

  // Verify any non-MMIO pages straddled by [ea_guest_addr, ea_guest_addr + total_bytes) (e.g.
  // 0x7EFFFFFE or 0x7FFFFFFE) have valid read/write permissions in ShadowPageTable (lock-free!).
  const std::uint64_t ea_end = static_cast<std::uint64_t>(ea_guest_addr) + decoded.total_bytes;
  if (ea_end > 0x1'0000'0000ULL) {
    return false;
  }
  const std::uint32_t first_page = ea_guest_addr >> memory::guest_page_shift_4k;
  const auto last_page = static_cast<std::uint32_t>((ea_end - 1ULL) >> memory::guest_page_shift_4k);
  constexpr std::uint32_t k_mmio_first_page =
      memory::mmio_region_base >> memory::guest_page_shift_4k;
  constexpr std::uint32_t k_mmio_end_page =
      (memory::mmio_region_base + memory::mmio_region_size) >> memory::guest_page_shift_4k;
  for (std::uint32_t p = first_page; p <= last_page; ++p) {
    if (p >= k_mmio_first_page && p < k_mmio_end_page) {
      continue;
    }
    const memory::ShadowPageEntry entry = state.memory->shadow_page_table().Load(p);
    if (entry.IsGuard() || (decoded.is_store ? !entry.IsWritable() : !entry.IsReadable())) {
      return false;
    }
  }

  // [S7-CPU-03]: Enforce ARM64 16-byte SP alignment before updating SP on writeback!
  if (decoded.writeback_rn && decoded.wb_rn == 31U && (decoded.writeback_val & 0xFULL) != 0ULL) {
    return false;
  }

  const std::uint8_t jump_reg = ComputeTrampolineJumpReg(state, ss, host_pc, &decoded);
  RedirectUcontextToFastmemTrampoline(
      state, ss, ns, trampoline, static_cast<std::uint64_t>(host_pc) + 4ULL, jump_reg,
      FastmemTrapReason::kMmio, decoded.op, ea_guest_addr, decoded.elem_bytes, decoded.rt,
      decoded.rt2, decoded.writeback_rn, decoded.wb_rn, decoded.writeback_val,
      /*deliver_guard_fault=*/false, 0, host_pc, 0U, 0U, ea_guest_addr, /*released=*/false);
  return true;
}

// [P1-MEM-06]: Redirects one-shot PAGE_GUARD faults off-signal through FastmemMmioTrampoline so
// ConsumeGuardPage (clearing the guard bit + mach_vm_protect sync) runs strictly in normal thread
// context before delivering STATUS_GUARD_PAGE_VIOLATION.
[[nodiscard]] bool TryPrepareOffSignalGuardFaultTrap(ActiveGuestThreadState& state, int sig,
                                                     std::uintptr_t host_pc, std::uintptr_t host_fp,
                                                     std::uintptr_t fault_addr,
                                                     std::uint32_t guest_addr, bool released,
                                                     void* ucontext_ptr) noexcept {
  if (ucontext_ptr == nullptr || host_pc == 0U || (host_pc & 3U) != 0U || state.memory == nullptr ||
      state.fastmem_mmio_trap.active != 0U) {
    return false;
  }
  void* const trampoline = g_fastmem_mmio_trampoline.load(std::memory_order_acquire);
  if (trampoline == nullptr) {
    return false;
  }
  auto* uc = static_cast<ucontext_t*>(ucontext_ptr);
  if (uc->uc_mcontext == nullptr) {
    return false;
  }
  _STRUCT_ARM_THREAD_STATE64& ss = uc->uc_mcontext->__ss;
  const _STRUCT_ARM_NEON_STATE64& ns = uc->uc_mcontext->__ns;
  RedirectUcontextToFastmemTrampoline(
      state, ss, ns, trampoline, static_cast<std::uint64_t>(host_pc), /*jump_reg=*/0U,
      FastmemTrapReason::kGuardedHostPage, FastmemMmioOpKind::kNone, guest_addr, 0U, 0U, 0U,
      /*writeback_rn=*/false, 0xFFU, 0ULL, /*deliver_guard_fault=*/true, sig, host_pc, host_fp,
      fault_addr, guest_addr, released);
  return true;
}

// [P1-MEM-06]: Transparently services valid sibling 4 KiB sub-page accesses inside a 16 KiB host
// page restricted to VM_PROT_NONE by a guarded 4 KiB sub-page (or delivers one-shot PAGE_GUARD if
// a straddling access crosses into the guarded 4 KiB sub-page).
[[nodiscard]] bool TryPrepareFastmemGuardedSiblingTrap(
    ActiveGuestThreadState& state, int sig, std::uintptr_t host_pc, std::uintptr_t host_fp,
    std::uintptr_t fault_addr, bool released, bool can_recover, void* ucontext_ptr) noexcept {
  if (ucontext_ptr == nullptr || host_pc == 0U || (host_pc & 3U) != 0U || state.memory == nullptr ||
      state.memory->virtual_membase() == nullptr || state.fastmem_mmio_trap.active != 0U) {
    return false;
  }
  void* const trampoline = g_fastmem_mmio_trampoline.load(std::memory_order_acquire);
  if (trampoline == nullptr) {
    return false;
  }
  auto* uc = static_cast<ucontext_t*>(ucontext_ptr);
  if (uc->uc_mcontext == nullptr) {
    return false;
  }
  _STRUCT_ARM_THREAD_STATE64& ss = uc->uc_mcontext->__ss;
  const _STRUCT_ARM_NEON_STATE64& ns = uc->uc_mcontext->__ns;

  DecodedArm64MemOp decoded{};
  if (!DecodeFaultingArm64MemOp(ss, host_pc, &decoded)) {
    return false;
  }

  std::uint32_t ea_guest_addr = 0U;
  if (!TryTranslateFaultAddress(state.memory, static_cast<std::uintptr_t>(decoded.host_ea),
                                &ea_guest_addr)) {
    return false;
  }

  if (decoded.is_prefetch) {
    AdvanceDarwinPc(ss, host_pc + 4U);
    return true;
  }

  const std::uint64_t ea_end = static_cast<std::uint64_t>(ea_guest_addr) + decoded.total_bytes;
  if (ea_end > 0x1'0000'0000ULL) {
    return false;
  }
  const std::uint32_t first_page = ea_guest_addr >> memory::guest_page_shift_4k;
  const auto last_page = static_cast<std::uint32_t>((ea_end - 1ULL) >> memory::guest_page_shift_4k);
  constexpr std::uint32_t k_mmio_first_page =
      memory::mmio_region_base >> memory::guest_page_shift_4k;
  constexpr std::uint32_t k_mmio_end_page =
      (memory::mmio_region_base + memory::mmio_region_size) >> memory::guest_page_shift_4k;

  for (std::uint32_t p = first_page; p <= last_page; ++p) {
    if (p >= k_mmio_first_page && p < k_mmio_end_page) {
      continue;
    }
    const memory::ShadowPageEntry entry = state.memory->shadow_page_table().Load(p);
    if (entry.IsGuard()) {
      if (IsPermanentProtectZeroPage(state.memory, p, entry) || !can_recover) {
        return false;
      }
      const std::uint32_t guard_ea =
          (p == first_page) ? ea_guest_addr : (p << memory::guest_page_shift_4k);
      RedirectUcontextToFastmemTrampoline(
          state, ss, ns, trampoline, static_cast<std::uint64_t>(host_pc), /*jump_reg=*/0U,
          FastmemTrapReason::kGuardedHostPage, FastmemMmioOpKind::kNone, guard_ea, 0U, 0U, 0U,
          /*writeback_rn=*/false, 0xFFU, 0ULL, /*deliver_guard_fault=*/true, sig, host_pc, host_fp,
          fault_addr, guard_ea, released);
      return true;
    }
    if (!entry.IsAllocated() || (decoded.is_store ? !entry.IsWritable() : !entry.IsReadable())) {
      return false;
    }
  }

  if (decoded.writeback_rn && decoded.wb_rn == 31U && (decoded.writeback_val & 0xFULL) != 0ULL) {
    return false;
  }

  const std::uint8_t jump_reg = ComputeTrampolineJumpReg(state, ss, host_pc, &decoded);
  RedirectUcontextToFastmemTrampoline(
      state, ss, ns, trampoline, static_cast<std::uint64_t>(host_pc) + 4ULL, jump_reg,
      FastmemTrapReason::kGuardedHostPage, decoded.op, ea_guest_addr, decoded.elem_bytes,
      decoded.rt, decoded.rt2, decoded.writeback_rn, decoded.wb_rn, decoded.writeback_val,
      /*deliver_guard_fault=*/false, sig, host_pc, host_fp, fault_addr, ea_guest_addr, released);
  return true;
}

// [P1-CPU-05]: Redirects GuestFaultKind::kGuestSmcWrite out of SIGSEGV/SIGBUS signal context
// through FastmemMmioTrampoline into normal thread context so `smc_cb` is NEVER called
// async-signal-unsafely on the signal stack! Resumes directly at `host_pc` if `smc_cb` handles it.
[[nodiscard]] bool TryPrepareOffSignalSmcTrap(ActiveGuestThreadState& state, int sig,
                                              std::uintptr_t host_pc, std::uintptr_t host_fp,
                                              std::uintptr_t fault_addr, std::uint32_t guest_addr,
                                              bool released, void* ucontext_ptr) noexcept {
  if (ucontext_ptr == nullptr || host_pc == 0U || (host_pc & 3U) != 0U || state.memory == nullptr ||
      state.fastmem_mmio_trap.active != 0U) {
    return false;
  }
  void* const trampoline = g_fastmem_mmio_trampoline.load(std::memory_order_acquire);
  if (trampoline == nullptr) {
    return false;
  }
  auto* uc = static_cast<ucontext_t*>(ucontext_ptr);
  if (uc->uc_mcontext == nullptr) {
    return false;
  }
  _STRUCT_ARM_THREAD_STATE64& ss = uc->uc_mcontext->__ss;
  const _STRUCT_ARM_NEON_STATE64& ns = uc->uc_mcontext->__ns;
  const std::uint8_t jump_reg = ComputeTrampolineJumpReg(state, ss, host_pc, nullptr);
  // Pre-compute Rn-based guest address for straddling LSE rollback if smc_cb returns false.
  std::uint32_t lse_ea = guest_addr;
  std::uint32_t fault_insn = 0U;
  std::memcpy(&fault_insn, std::bit_cast<const void*>(host_pc), sizeof(fault_insn));
  const bool is_lse_cas = (fault_insn & 0xBFA07C00U) == 0x88A07C00U;
  const bool is_lse_rmw = (fault_insn & 0xBB200C00U) == 0xB8200000U;
  if (is_lse_cas || is_lse_rmw) {
    const std::uint32_t rn = (fault_insn >> 5U) & 0x1FU;
    const std::uint64_t host_rn = ReadDarwinGpr64(ss, rn, /*sp_for_31=*/true);
    std::uint32_t rn_guest = 0U;
    if (TryTranslateFaultAddress(state.memory, static_cast<std::uintptr_t>(host_rn), &rn_guest)) {
      lse_ea = rn_guest;
    }
  }
  RedirectUcontextToFastmemTrampoline(
      state, ss, ns, trampoline, static_cast<std::uint64_t>(host_pc), jump_reg,
      FastmemTrapReason::kSmcWrite, FastmemMmioOpKind::kNone, lse_ea, 0U, 0U, 0U,
      /*writeback_rn=*/false, 0xFFU, 0ULL, /*deliver_guard_fault=*/false, sig, host_pc, host_fp,
      fault_addr, guest_addr, released);
  return true;
}

// [CPU-NEW-03] / [S6-CPU-03]: If a JIT/AOT inline FEAT_LSE atomic RMW/CAS faulted after
// incrementing `granule.lse_in_flight` (+1) and is NOT resuming, balance it with `-1` using the
// faulting instruction's `Rn` register address (not `info->si_addr`, which may point to a second
// straddling page on unaligned ops!).
void RollbackFaultingLseInFlight(const ActiveGuestThreadState& state, std::uintptr_t host_pc,
                                 const void* ucontext_ptr,
                                 std::uint32_t fallback_guest_addr) noexcept {
  if (host_pc == 0U || (host_pc & 3U) != 0U) {
    return;
  }
  ReservationTable* const rsv_table = g_reservation_table.load(std::memory_order_acquire);
  if (rsv_table == nullptr) {
    return;
  }
  std::uint32_t fault_insn = 0U;
  std::memcpy(&fault_insn, std::bit_cast<const void*>(host_pc), sizeof(fault_insn));
  const bool is_lse_cas = (fault_insn & 0xBFA07C00U) == 0x88A07C00U;
  const bool is_lse_rmw = (fault_insn & 0xBB200C00U) == 0xB8200000U;
  if (!is_lse_cas && !is_lse_rmw) {
    return;
  }
  std::uint32_t rollback_guest_addr = fallback_guest_addr;
  if (ucontext_ptr != nullptr) {
    const auto* uc = static_cast<const ucontext_t*>(ucontext_ptr);
    if (uc->uc_mcontext != nullptr) {
      const std::uint32_t rn = (fault_insn >> 5U) & 0x1FU;
      const std::uint64_t host_rn = ReadDarwinGpr64(uc->uc_mcontext->__ss, rn, /*sp_for_31=*/true);
      std::uint32_t guest_ea_from_rn = 0U;
      if (TryTranslateFaultAddress(state.memory, static_cast<std::uintptr_t>(host_rn),
                                   &guest_ea_from_rn)) {
        rollback_guest_addr = guest_ea_from_rn;
      }
    }
  }
  ReservationGranule& gran = rsv_table->GranuleFor(rollback_guest_addr);
  std::uint32_t cur = gran.lse_in_flight.load(std::memory_order_acquire);
  while (cur > 0U && !gran.lse_in_flight.compare_exchange_weak(
                         cur, cur - 1U, std::memory_order_acq_rel, std::memory_order_acquire)) {
  }
}

#endif  // defined(__arm64__)

}  // namespace

ScopedActiveGuestContext::ScopedActiveGuestContext(ppc::PPCContext* ctx, memory::Memory* memory,
                                                   A64CodeCache* code_cache,
                                                   sigjmp_buf* recovery_jmp, void* mmio_backend,
                                                   FastmemMmioRead32Fn mmio_read32_fn,
                                                   FastmemMmioWrite32Fn mmio_write32_fn) noexcept
    : prev_state_(tls_active_guest), active_slot_(&tls_active_guest) {
  EnsureStateKey();
  if (g_state_key_ready.load(std::memory_order_acquire) &&
      ::pthread_getspecific(g_state_key) != &tls_active_guest) {
    (void)::pthread_setspecific(g_state_key, &tls_active_guest);
  }
  const bool nested_guest_scope = (prev_state_.ctx != nullptr);
  tls_active_guest.ctx = ctx;
  tls_active_guest.memory = memory;
  tls_active_guest.code_cache = code_cache;
  tls_active_guest.recovery_jmp = recovery_jmp;
  tls_active_guest.has_recovery_jmp = (recovery_jmp != nullptr);
  tls_active_guest.mmio_backend = mmio_backend;
  tls_active_guest.mmio_read32_fn = mmio_read32_fn;
  tls_active_guest.mmio_write32_fn = mmio_write32_fn;
  if (!nested_guest_scope) {
    tls_active_guest.termination_requested.store(false, std::memory_order_relaxed);
    tls_active_guest.unwinding_for_termination = false;
  }
  tls_active_guest.last_fault = GuestFaultRecord{};
  tls_active_guest.fastmem_mmio_trap.active = 0U;
  std::atomic_signal_fence(std::memory_order_release);
}

ScopedActiveGuestContext::~ScopedActiveGuestContext() noexcept {
  if (active_slot_ != nullptr) {
    // Defensive release in case guest execution exited abnormally while holding a reservation.
    if (active_slot_->ctx != nullptr) {
      active_slot_->ctx->host_fault_guard = 0U;
      if (active_slot_->ctx->reserve_granule_ptr != nullptr) {
        (void)ReleaseActiveReservation(active_slot_->ctx);
      }
    }
    const bool nested_guest_scope = (prev_state_.ctx != nullptr);
    const bool term_req =
        nested_guest_scope && (prev_state_.termination_requested.load(std::memory_order_acquire) ||
                               active_slot_->termination_requested.load(std::memory_order_acquire));
    const bool unwinding = nested_guest_scope && (prev_state_.unwinding_for_termination ||
                                                  active_slot_->unwinding_for_termination);
    *active_slot_ = prev_state_;
    active_slot_->termination_requested.store(term_req, std::memory_order_release);
    active_slot_->unwinding_for_termination = unwinding;
    std::atomic_signal_fence(std::memory_order_release);
  }
}

const GuestFaultRecord& ScopedActiveGuestContext::LastFault() const noexcept {
  return active_slot_->last_fault;
}

A64ExceptionHandler::~A64ExceptionHandler() {
  Uninstall();
}

bool A64ExceptionHandler::Install() {
  if (installed_) {
    return true;
  }

  EnsureStateKey();
#if defined(__arm64__)
  EnsureFastmemMmioTrampoline();
#endif
  std::unique_lock lock(g_handler_mutex);
  if (g_install_refcount.load(std::memory_order_relaxed) == 0U) {
    struct sigaction sa{};
    sa.sa_sigaction = &A64ExceptionHandler::SignalHandler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO | SA_NODEFER;

    if (::sigaction(SIGSEGV, &sa, &g_prev_sigsegv) != 0) {
      return false;
    }
    if (::sigaction(SIGBUS, &sa, &g_prev_sigbus) != 0) {
      (void)::sigaction(SIGSEGV, &g_prev_sigsegv, nullptr);
      return false;
    }
    if (::sigaction(SIGTRAP, &sa, &g_prev_sigtrap) != 0) {
      (void)::sigaction(SIGSEGV, &g_prev_sigsegv, nullptr);
      (void)::sigaction(SIGBUS, &g_prev_sigbus, nullptr);
      return false;
    }
  }

  g_install_refcount.fetch_add(1U, std::memory_order_release);
  installed_ = true;
  return true;
}

void A64ExceptionHandler::Uninstall() {
  if (!installed_) {
    return;
  }

  std::unique_lock lock(g_handler_mutex);
  const std::uint32_t cur = g_install_refcount.load(std::memory_order_relaxed);
  if (cur > 0U) {
    if (cur == 1U) {
      (void)::sigaction(SIGSEGV, &g_prev_sigsegv, nullptr);
      (void)::sigaction(SIGBUS, &g_prev_sigbus, nullptr);
      (void)::sigaction(SIGTRAP, &g_prev_sigtrap, nullptr);
    }
    g_install_refcount.store(cur - 1U, std::memory_order_release);
  }
  installed_ = false;
}

bool A64ExceptionHandler::IsInstalledProcessWide() noexcept {
  return g_install_refcount.load(std::memory_order_acquire) > 0U;
}

void A64ExceptionHandler::SetSmcFaultHandler(SmcFaultHandler handler, void* user_data) noexcept {
  g_smc_user_data.store(user_data, std::memory_order_release);
  g_smc_handler.store(handler, std::memory_order_release);
}

void A64ExceptionHandler::RegisterMmioCallbacks(const A64CodeCache* code_cache, void* backend,
                                                FastmemMmioRead32Fn read_fn,
                                                FastmemMmioWrite32Fn write_fn) noexcept {
  const ScopedRwWriteLock lock(g_mmio_cb_rwlock);
  if (read_fn == nullptr && write_fn == nullptr) {
    for (MmioCallbackSlot& slot : g_mmio_callback_slots) {
      if (slot.occupied && slot.code_cache == code_cache) {
        slot.occupied = false;
        slot.code_cache = nullptr;
        slot.read_fn = nullptr;
        slot.write_fn = nullptr;
        slot.backend = nullptr;
      }
    }
    return;
  }
  for (MmioCallbackSlot& slot : g_mmio_callback_slots) {
    if (slot.occupied && slot.code_cache == code_cache) {
      slot.backend = backend;
      slot.read_fn = read_fn;
      slot.write_fn = write_fn;
      return;
    }
  }
  for (MmioCallbackSlot& slot : g_mmio_callback_slots) {
    if (!slot.occupied) {
      slot.code_cache = code_cache;
      slot.backend = backend;
      slot.read_fn = read_fn;
      slot.write_fn = write_fn;
      slot.occupied = true;
      return;
    }
  }
}

void A64ExceptionHandler::UnregisterMmioCallbacks(const A64CodeCache* code_cache) noexcept {
  RegisterMmioCallbacks(code_cache, nullptr, nullptr, nullptr);
}

void A64ExceptionHandler::RegisterReservationTable(ReservationTable* table) noexcept {
  g_reservation_table.store(table, std::memory_order_release);
}

void A64ExceptionHandler::CheckCooperativeTerminationUnwind() noexcept {
  ActiveGuestThreadState* const state = SignalSafeThreadState();
  if (state != nullptr &&
      (state->termination_requested.load(std::memory_order_acquire) ||
       state->unwinding_for_termination) &&
      state->has_recovery_jmp && state->recovery_jmp != nullptr) {
    state->unwinding_for_termination = true;
    if (state->ctx != nullptr) {
      state->ctx->scratch_u32 = 0U;
      (void)ReleaseActiveReservation(state->ctx);
    }
    state->last_fault = GuestFaultRecord{};
    ::siglongjmp(*state->recovery_jmp, 1);
  }
}

ActiveGuestThreadState* A64ExceptionHandler::CurrentThreadState() noexcept {
  return SignalSafeThreadState();
}

bool A64ExceptionHandler::RegisterGuestCodeArena(const void* base, std::size_t size) noexcept {
  if (base == nullptr || size == 0U) {
    return false;
  }
  const auto begin = reinterpret_cast<std::uintptr_t>(base);
  const std::uintptr_t end = begin + size;
  if (end < begin) {
    return false;
  }
  std::scoped_lock lock(g_arena_mutex);
  for (GuestCodeArenaSlot& slot : g_guest_code_arenas) {
    if (slot.begin.load(std::memory_order_relaxed) == begin) {
      slot.end.store(end, std::memory_order_release);
      return true;
    }
  }
  for (GuestCodeArenaSlot& slot : g_guest_code_arenas) {
    if (slot.begin.load(std::memory_order_relaxed) == 0U) {
      // Publish end before begin so a concurrent signal-context reader never sees a slot with a
      // valid begin and a stale end.
      slot.end.store(end, std::memory_order_release);
      slot.begin.store(begin, std::memory_order_release);
      return true;
    }
  }
  return false;
}

void A64ExceptionHandler::UnregisterGuestCodeArena(const void* base) noexcept {
  if (base == nullptr) {
    return;
  }
  const auto begin = reinterpret_cast<std::uintptr_t>(base);
  std::scoped_lock lock(g_arena_mutex);
  for (GuestCodeArenaSlot& slot : g_guest_code_arenas) {
    if (slot.begin.load(std::memory_order_relaxed) == begin) {
      slot.begin.store(0U, std::memory_order_release);
      slot.end.store(0U, std::memory_order_release);
    }
  }
}

bool A64ExceptionHandler::IsRegisteredGuestCodePc(std::uintptr_t host_pc) noexcept {
  if (host_pc == 0U) {
    return false;
  }
  for (const GuestCodeArenaSlot& slot : g_guest_code_arenas) {
    const std::uintptr_t begin = slot.begin.load(std::memory_order_acquire);
    if (begin == 0U) {
      continue;
    }
    const std::uintptr_t end = slot.end.load(std::memory_order_acquire);
    if (host_pc >= begin && host_pc < end) {
      return true;
    }
  }
  return false;
}

bool A64ExceptionHandler::IsGuestCodePc(const A64CodeCache* code_cache,
                                        std::uintptr_t host_pc) noexcept {
  if (code_cache != nullptr && code_cache->ContainsHostPc(host_pc)) {
    return true;
  }
  return IsRegisteredGuestCodePc(host_pc);
}

void A64ExceptionHandler::SignalHandler(int sig, siginfo_t* info, void* ucontext_ptr) noexcept {
  // Async-signal-safe lookup only (never a C++ thread_local access in signal context).
  ActiveGuestThreadState* const state_ptr = SignalSafeThreadState();
  if (state_ptr == nullptr) {
    // Thread has never executed guest code (Metal / audio / GCD / UI thread): not ours.
    ChainPreviousHandler(sig, info, ucontext_ptr);
    return;
  }
  ActiveGuestThreadState& state = *state_ptr;
  const std::uintptr_t host_pc = ExtractHostPc(ucontext_ptr);
  const std::uintptr_t host_fp = ExtractHostFp(ucontext_ptr);
  const auto fault_addr = (info != nullptr) ? reinterpret_cast<std::uintptr_t>(info->si_addr) : 0U;

  // 1. CRITICAL (Xenia Canary 11689d2): ALWAYS release any held 128-byte reservation granule
  //    immediately before any further handling or chaining!
  const bool released = (state.ctx != nullptr) ? ReleaseActiveReservation(state.ctx) : false;

  // Guest code = Tier-1 A64CodeCache pool OR any registered Tier-2 AOT MAP_JIT arena.
  const bool pc_in_jit = IsGuestCodePc(state.code_cache, host_pc);
  // Fault-safe C++ runtime helper (holds no host locks / W^X write scopes) explicitly opted in.
  const bool pc_in_safe_helper = (state.ctx != nullptr) && (state.ctx->host_fault_guard != 0U);
  const bool can_recover =
      state.has_recovery_jmp && state.recovery_jmp != nullptr && (pc_in_jit || pc_in_safe_helper);

  std::uint32_t guest_addr = 0U;
  const bool addr_in_guest_mem = (sig == SIGSEGV || sig == SIGBUS) &&
                                 TryTranslateFaultAddress(state.memory, fault_addr, &guest_addr);

  if (sig == SIGTRAP && pc_in_jit) {
    state.last_fault = GuestFaultRecord{
        .signal_number = sig,
        .kind = GuestFaultKind::kGuestTrap,
        .host_pc = host_pc,
        .fault_addr = fault_addr,
        .guest_addr = 0U,
        .reservation_released = released,
        .handled = can_recover,
        .host_fp = host_fp,
    };
    if (can_recover) {
      if (state.ctx != nullptr) {
        state.ctx->host_fault_guard = 0U;
      }
      ::siglongjmp(*state.recovery_jmp, sig);
    }
    ChainPreviousHandler(sig, info, ucontext_ptr);
    return;
  }

  if (addr_in_guest_mem && (pc_in_jit || pc_in_safe_helper)) {
#if defined(__arm64__)
    // CPU-OPT-6 / S6-CPU-04: Fastmem [0x7F000000, 0x7FFFFFFF] MMIO trap recovery (including
    // boundary-straddling 0x7EFFFFFE/0x7FFFFFFE accesses and dcbz DC ZVA / STP) via async-signal-
    // safe ucontext redirect to MAP_JIT FastmemMmioTrampoline (normal thread context!).
    if (pc_in_jit && memory::Memory::OverlapsMmioWindow(guest_addr, 128U) &&
        TryPrepareFastmemMmioTrap(state, host_pc, ucontext_ptr)) {
      return;
    }

    // [P1-MEM-06]: 16 KiB host page restricted to VM_PROT_NONE by a guarded 4 KiB sub-page
    // (PAGE_GUARD or protect_zero): transparently service valid sibling 4 KiB sub-page accesses
    // via FastmemMmioTrampoline, or clear one-shot guard flag & deliver
    // STATUS_GUARD_PAGE_VIOLATION off-signal on the guarded 4 KiB sub-page!
    if (pc_in_jit && state.memory != nullptr &&
        state.memory->shadow_page_table().HasGuardedSubPageInHostPage16K(guest_addr)) {
      const std::uint32_t fault_page_4k = guest_addr >> memory::guest_page_shift_4k;
      const memory::ShadowPageEntry fault_entry =
          state.memory->shadow_page_table().Load(fault_page_4k);
      if (fault_entry.IsGuard()) {
        if (!IsPermanentProtectZeroPage(state.memory, fault_page_4k, fault_entry) && can_recover) {
          RollbackFaultingLseInFlight(state, host_pc, ucontext_ptr, guest_addr);
          if (TryPrepareOffSignalGuardFaultTrap(state, sig, host_pc, host_fp, fault_addr,
                                                guest_addr, released, ucontext_ptr)) {
            return;
          }
        }
      } else {
        if (TryPrepareFastmemGuardedSiblingTrap(state, sig, host_pc, host_fp, fault_addr, released,
                                                can_recover, ucontext_ptr)) {
          return;
        }
      }
    }
#endif
    GuestFaultKind kind = GuestFaultKind::kGuestMemoryFault;
    if (state.memory != nullptr) {
      const memory::ShadowPageEntry entry =
          state.memory->shadow_page_table().LoadAddress(guest_addr);
      if (entry.HasTranslatedCode()) {
        kind = GuestFaultKind::kGuestSmcWrite;
#if defined(__arm64__)
        // [P1-CPU-05]: NEVER invoke smc_cb directly inside SIGSEGV/SIGBUS signal context!
        // Redirect out of signal context through FastmemMmioTrampoline into normal thread context.
        if (pc_in_jit && g_smc_handler.load(std::memory_order_acquire) != nullptr &&
            TryPrepareOffSignalSmcTrap(state, sig, host_pc, host_fp, fault_addr, guest_addr,
                                       released, ucontext_ptr)) {
          return;
        }
#endif
      }
    }

#if defined(__arm64__)
    if (pc_in_jit) {
      RollbackFaultingLseInFlight(state, host_pc, ucontext_ptr, guest_addr);
    }
#endif

    state.last_fault = GuestFaultRecord{
        .signal_number = sig,
        .kind = kind,
        .host_pc = host_pc,
        .fault_addr = fault_addr,
        .guest_addr = guest_addr,
        .reservation_released = released,
        .handled = can_recover,
        .host_fp = host_fp,
        .nt_status = k_status_access_violation,
    };

    if (can_recover) {
      if (state.ctx != nullptr) {
        state.ctx->host_fault_guard = 0U;
      }
      ::siglongjmp(*state.recovery_jmp, sig);
    }
  } else if (pc_in_jit && can_recover) {
#if defined(__arm64__)
    RollbackFaultingLseInFlight(state, host_pc, ucontext_ptr, 0U);
#endif
    state.last_fault = GuestFaultRecord{
        .signal_number = sig,
        .kind = GuestFaultKind::kUnknownHostFault,
        .host_pc = host_pc,
        .fault_addr = fault_addr,
        .guest_addr = 0U,
        .reservation_released = released,
        .handled = true,
        .host_fp = host_fp,
    };
    ::siglongjmp(*state.recovery_jmp, sig);
  }

  // Not a recoverable guest fault (including guest-address faults raised from arbitrary host C++
  // code that may hold mutexes / ScopedJitWriteLock): never siglongjmp over live RAII state;
  // chain cleanly to Catch2 / LLDB / default OS handler instead.
  ChainPreviousHandler(sig, info, ucontext_ptr);
}

void A64ExceptionHandler::ChainPreviousHandler(int sig, siginfo_t* info,
                                               void* ucontext_ptr) noexcept {
  const struct sigaction* prev = nullptr;
  if (sig == SIGSEGV) {
    prev = &g_prev_sigsegv;
  } else if (sig == SIGBUS) {
    prev = &g_prev_sigbus;
  } else if (sig == SIGTRAP) {
    prev = &g_prev_sigtrap;
  }

  if (prev != nullptr) {
    if ((static_cast<std::uint32_t>(prev->sa_flags) & static_cast<std::uint32_t>(SA_SIGINFO)) !=
            0U &&
        prev->sa_sigaction != nullptr &&
        prev->sa_sigaction != &A64ExceptionHandler::SignalHandler) {
      prev->sa_sigaction(sig, info, ucontext_ptr);
      return;
    }
    if ((static_cast<std::uint32_t>(prev->sa_flags) & static_cast<std::uint32_t>(SA_SIGINFO)) ==
            0U &&
        prev->sa_handler == SIG_IGN) {
      // Previous disposition ignored this signal: keep Xello's handler installed process-wide.
      return;
    }
    if ((static_cast<std::uint32_t>(prev->sa_flags) & static_cast<std::uint32_t>(SA_SIGINFO)) ==
            0U &&
        prev->sa_handler != nullptr && prev->sa_handler != SIG_DFL) {
      prev->sa_handler(sig);
      return;
    }
  }

  // Previous disposition is SIG_DFL: the default action for SIGSEGV/SIGBUS/SIGTRAP terminates the
  // whole process (core dump), so this is a process-fatal path rather than an uninstall that
  // other live guest threads could observe. Restore the default disposition only for this
  // terminating delivery, unblock it, and re-raise so the OS / debugger receives the exact signal
  // (synchronous hardware faults also re-fault on return with SIG_DFL in place).
  struct sigaction dfl{};
  dfl.sa_handler = SIG_DFL;
  sigemptyset(&dfl.sa_mask);
  (void)::sigaction(sig, &dfl, nullptr);
  sigset_t unblock{};
  sigemptyset(&unblock);
  sigaddset(&unblock, sig);
  (void)::pthread_sigmask(SIG_UNBLOCK, &unblock, nullptr);
  ::raise(sig);
}

A64GuestFrameUnwindResult ComputeGuestUnwindState(const A64GuestUnwindRequest& request) {
  A64GuestFrameUnwindResult result{};
  result.target_guest_sp = request.target_guest_sp;
  result.target_guest_ip = request.target_guest_ip;

  const std::size_t frame_limit =
      std::min<std::size_t>(request.max_frames, max_guest_unwind_frames);
  if (frame_limit == 0U) {
    return result;
  }

  const std::uintptr_t host_pc = (request.start_host_pc != 0U)
                                     ? request.start_host_pc
                                     : ExtractHostPc(request.darwin_ucontext);
  const std::uintptr_t host_fp = (request.start_host_fp != 0U)
                                     ? request.start_host_fp
                                     : ExtractHostFp(request.darwin_ucontext);
  result.faulting_host_pc = host_pc;
  result.faulting_host_fp = host_fp;

  auto record_pdata_match = [&](std::uint32_t pc, A64GuestUnwindFrame* frame) noexcept -> bool {
    const GuestPdataEntry* pdata = LookupPdataEntry(request.pdata_entries, pc);
    if (pdata == nullptr) {
      return false;
    }
    if (frame != nullptr) {
      if (frame->guest_func_start == 0U) {
        frame->guest_func_start = pdata->begin_address;
      }
      if (frame->guest_func_end == 0U) {
        frame->guest_func_end = pdata->end_address;
      }
    }
    if (result.matched_pdata_begin == 0U) {
      result.matched_pdata_begin = pdata->begin_address;
      result.matched_pdata_end = pdata->end_address;
      result.matched_handler_addr = pdata->handler_address;
    }
    return true;
  };

  auto resolve_host_frame = [&](std::uintptr_t pc, std::uintptr_t fp) {
    A64GuestUnwindFrame frame{};
    frame.host_pc = pc;
    frame.host_fp = fp;
    if (A64ExceptionHandler::IsGuestCodePc(request.code_cache, pc)) {
      frame.in_jit_code = true;
    }
    if (request.symbol_table != nullptr) {
      if (const auto sym = request.symbol_table->LookupHostPc(pc); sym.has_value()) {
        // [P2-CPU-10]: Honor XDK PGO/LTCG functions with outlined pre-entry basic blocks
        // (GuestSpanStart() < guest_addr): compute bounding span from GuestSpanStart() so
        // guest_func_end never overflows into subsequent functions, while matching .pdata against
        // the function entry point guest_addr first (falling back to span_start if needed).
        const std::uint32_t span_start = sym->GuestSpanStart();
        const std::uint64_t span_end64 = std::min<std::uint64_t>(
            static_cast<std::uint64_t>(span_start) + static_cast<std::uint64_t>(sym->guest_size),
            0xFFFFFFFFULL);
        frame.in_jit_code = true;
        frame.guest_pc = sym->guest_addr;
        frame.guest_func_start = span_start;
        frame.guest_func_end = static_cast<std::uint32_t>(span_end64);
        if (result.faulting_guest_pc == 0U) {
          result.faulting_guest_pc = sym->guest_addr;
        }
        if (!record_pdata_match(sym->guest_addr, &frame) && span_start != sym->guest_addr) {
          (void)record_pdata_match(span_start, &frame);
        }
      }
    }
    return frame;
  };

  // Phase 1: Walk Darwin arm64 x29/x30 frame chain (bounded, strictly monotonic, 16 B aligned).
  if (host_pc != 0U) {
    result.frames.push_back(resolve_host_frame(host_pc, host_fp));
  }

  constexpr std::uintptr_t k_max_host_stack_span = 8ULL * 1024ULL * 1024ULL;
  // Only dereference frame pointers that lie inside the calling thread's own stack mapping, so a
  // corrupt x29 chain can never make the walker read arbitrary host memory.
  const auto stack_high =
      reinterpret_cast<std::uintptr_t>(::pthread_get_stackaddr_np(::pthread_self()));
  const std::uintptr_t stack_size = ::pthread_get_stacksize_np(::pthread_self());
  const std::uintptr_t stack_low = (stack_high > stack_size) ? (stack_high - stack_size) : 0U;
  auto fp_in_stack = [&](std::uintptr_t fp) noexcept {
    return stack_high != 0U && fp >= stack_low && fp <= stack_high - (2U * sizeof(std::uintptr_t));
  };
  std::uintptr_t cur_fp = host_fp;
  while (cur_fp != 0U && (cur_fp & 0xFU) == 0U && fp_in_stack(cur_fp) &&
         result.frames.size() < frame_limit) {
    std::uintptr_t saved_pair[2]{0U, 0U};
    // Darwin ARM64 frame-pointer walk from OS ucontext x29 (validated 16-byte aligned and bounded).
    std::memcpy(saved_pair, std::bit_cast<const void*>(cur_fp), sizeof(saved_pair));
    const std::uintptr_t next_fp = saved_pair[0];
    const std::uintptr_t saved_lr = saved_pair[1];
    if (saved_lr == 0U) {
      break;
    }
    const std::uintptr_t call_site_pc = (saved_lr >= 4U) ? (saved_lr - 4U) : saved_lr;
    result.frames.push_back(resolve_host_frame(call_site_pc, next_fp));
    if (next_fp <= cur_fp || (next_fp - host_fp) > k_max_host_stack_span) {
      break;
    }
    cur_fp = next_fp;
  }

  // Phase 2: Walk guest PPC64 r1 stack backchain + Xbox 360 ABI LR save slot ([next_sp - 8])
  // against guest .pdata RUNTIME_FUNCTION entries for RtlUnwind target-frame delivery.
  if (request.ctx != nullptr) {
    auto cur_sp = static_cast<std::uint32_t>(request.ctx->r[1]);
    auto cur_lr = static_cast<std::uint32_t>(request.ctx->lr);
    if (result.faulting_guest_pc == 0U && cur_lr != 0U) {
      result.faulting_guest_pc = cur_lr;
    }
    if (cur_lr != 0U) {
      record_pdata_match(cur_lr, nullptr);
    }

    if (request.memory != nullptr && request.memory->IsInitialized() && cur_sp != 0U) {
      constexpr std::uint32_t k_max_guest_frame_bytes = 1024U * 1024U;
      std::size_t guest_steps = 0U;
      while (cur_sp != 0U && (cur_sp & 0xFU) == 0U && guest_steps < frame_limit) {
        if (request.target_guest_sp != 0U && cur_sp >= request.target_guest_sp) {
          result.reached_target_frame = true;
          result.unwound_guest_sp = cur_sp;
          result.unwound_guest_lr =
              (request.target_guest_ip != 0U) ? request.target_guest_ip : cur_lr;
          break;
        }
        if (!IsGuestAddressReadable(request.memory, cur_sp)) {
          break;
        }

        A64GuestUnwindFrame gframe{};
        gframe.guest_sp = cur_sp;
        gframe.guest_pc = cur_lr;
        record_pdata_match(cur_lr, &gframe);
        if (result.frames.size() < frame_limit) {
          result.frames.push_back(gframe);
        }

        const auto next_sp = request.memory->Read<std::uint32_t>(cur_sp);
        if (next_sp <= cur_sp || (next_sp - cur_sp) > k_max_guest_frame_bytes) {
          result.unwound_guest_sp = cur_sp;
          result.unwound_guest_lr =
              (request.target_guest_ip != 0U) ? request.target_guest_ip : cur_lr;
          break;
        }

        std::uint32_t saved_lr = 0U;
        if (next_sp >= 8U && IsGuestAddressReadable(request.memory, next_sp - 8U)) {
          saved_lr = request.memory->Read<std::uint32_t>(next_sp - 8U);
        }
        cur_sp = next_sp;
        cur_lr = saved_lr;
        ++guest_steps;
      }

      if (!result.reached_target_frame && request.target_guest_sp != 0U &&
          cur_sp >= request.target_guest_sp) {
        result.reached_target_frame = true;
        result.unwound_guest_sp = cur_sp;
        result.unwound_guest_lr =
            (request.target_guest_ip != 0U) ? request.target_guest_ip : cur_lr;
      } else if (result.unwound_guest_sp == 0U) {
        result.unwound_guest_sp = cur_sp;
        result.unwound_guest_lr =
            (request.target_guest_ip != 0U) ? request.target_guest_ip : cur_lr;
      }
    } else {
      result.unwound_guest_sp = cur_sp;
      result.unwound_guest_lr = (request.target_guest_ip != 0U) ? request.target_guest_ip : cur_lr;
    }
  }

  result.valid =
      !result.frames.empty() || result.reached_target_frame || result.matched_pdata_begin != 0U;
  return result;
}

}  // namespace xello::cpu::a64
