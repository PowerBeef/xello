// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_exception_handler.h"

#include "xello/cpu/a64/a64_reservation.h"
#include "xello/memory/dirty_tracker.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstring>
#include <mutex>
#include <pthread.h>
#include <sys/ucontext.h>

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

// Fixed-slot async-signal-safe registry of custom MMIO callbacks keyed by A64CodeCache* so
// standalone A64Emitter unit tests also work seamlessly via CPU-OPT-6 fastmem traps.
inline constexpr std::size_t k_max_mmio_callback_slots = 16U;
struct MmioCallbackSlot {
  std::atomic<const A64CodeCache*> code_cache{nullptr};
  std::atomic<void*> backend{nullptr};
  std::atomic<FastmemMmioRead32Fn> read_fn{nullptr};
  std::atomic<FastmemMmioWrite32Fn> write_fn{nullptr};
  std::atomic<bool> occupied{false};
};
constinit std::array<MmioCallbackSlot, k_max_mmio_callback_slots> g_mmio_callback_slots{};
constinit std::mutex g_mmio_cb_mutex;

constinit std::mutex g_handler_mutex;
constinit std::atomic<std::uint32_t> g_install_refcount{0U};

constinit struct sigaction g_prev_sigsegv{};
constinit struct sigaction g_prev_sigbus{};
constinit struct sigaction g_prev_sigtrap{};

constinit std::atomic<SmcFaultHandler> g_smc_handler{nullptr};
constinit std::atomic<void*> g_smc_user_data{nullptr};
constinit std::atomic<ReservationTable*> g_reservation_table{nullptr};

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
  const MmioCallbackSlot* fallback_slot = nullptr;
  for (const MmioCallbackSlot& slot : g_mmio_callback_slots) {
    if (!slot.occupied.load(std::memory_order_acquire)) {
      continue;
    }
    const A64CodeCache* slot_cache = slot.code_cache.load(std::memory_order_acquire);
    if (slot_cache == state.code_cache && state.code_cache != nullptr) {
      if (const FastmemMmioRead32Fn fn = slot.read_fn.load(std::memory_order_acquire);
          fn != nullptr) {
        return fn(slot.backend.load(std::memory_order_acquire), guest_addr);
      }
    } else if (slot_cache == nullptr && fallback_slot == nullptr) {
      fallback_slot = &slot;
    }
  }
  if (fallback_slot != nullptr) {
    if (const FastmemMmioRead32Fn fn = fallback_slot->read_fn.load(std::memory_order_acquire);
        fn != nullptr) {
      return fn(fallback_slot->backend.load(std::memory_order_acquire), guest_addr);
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
  const MmioCallbackSlot* fallback_slot = nullptr;
  for (const MmioCallbackSlot& slot : g_mmio_callback_slots) {
    if (!slot.occupied.load(std::memory_order_acquire)) {
      continue;
    }
    const A64CodeCache* slot_cache = slot.code_cache.load(std::memory_order_acquire);
    if (slot_cache == state.code_cache && state.code_cache != nullptr) {
      if (const FastmemMmioWrite32Fn fn = slot.write_fn.load(std::memory_order_acquire);
          fn != nullptr) {
        fn(slot.backend.load(std::memory_order_acquire), guest_addr, host_value);
        return;
      }
    } else if (slot_cache == nullptr && fallback_slot == nullptr) {
      fallback_slot = &slot;
    }
  }
  if (fallback_slot != nullptr) {
    if (const FastmemMmioWrite32Fn fn = fallback_slot->write_fn.load(std::memory_order_acquire);
        fn != nullptr) {
      fn(fallback_slot->backend.load(std::memory_order_acquire), guest_addr, host_value);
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
  if (byte_width == 4U) {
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
      const std::uint32_t aligned = cur & ~3U;
      const std::uint32_t byte_idx = cur & 3U;
      const std::uint32_t hv = DispatchFastmemMmioRead32(state, aligned);
      raw_out[pos] = static_cast<std::uint8_t>((hv >> ((3U - byte_idx) * 8U)) & 0xFFU);
      ++pos;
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
  if (byte_width == 4U) {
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

// Decodes a faulting ARM64 load/store instruction in Tier-1 JIT or Tier-2 .xlaot MAP_JIT code
// hitting [virtual_membase + 0x7F000000, +16 MiB), emulates the raw guest-memory byte layout via
// MmioRegistry / custom MMIO callbacks (so subsequent REV on BE load or preceding REV on BE store
// works identically to LE!), advances PC += 4, and resumes with zero register corruption.
[[nodiscard]] bool TryRecoverFastmemMmio(const ActiveGuestThreadState& state,
                                         std::uintptr_t host_pc, void* ucontext_ptr) noexcept {
  if (ucontext_ptr == nullptr || host_pc == 0U || (host_pc & 3U) != 0U || state.memory == nullptr ||
      state.memory->virtual_membase() == nullptr) {
    return false;
  }
  auto* uc = static_cast<ucontext_t*>(ucontext_ptr);
  if (uc->uc_mcontext == nullptr) {
    return false;
  }
  _STRUCT_ARM_THREAD_STATE64& ss = uc->uc_mcontext->__ss;
  _STRUCT_ARM_NEON_STATE64& ns = uc->uc_mcontext->__ns;

  std::uint32_t insn = 0U;
  std::memcpy(&insn, std::bit_cast<const void*>(host_pc), sizeof(insn));

  const std::uint32_t size_bits = (insn >> 30U) & 3U;
  const bool is_simd_fp = ((insn >> 26U) & 1U) != 0U;
  const std::uint32_t opc = (insn >> 22U) & 3U;
  const std::uint32_t rn = (insn >> 5U) & 0x1FU;
  const std::uint32_t rt = insn & 0x1FU;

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
  std::uint64_t host_ea = 0ULL;
  bool writeback_rn = false;
  std::uint64_t writeback_val = 0ULL;

  if ((insn & 0x3B200C00U) == 0x38200800U) {
    // Register offset: [Xn, Xm{, extend {#amount}}]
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
    host_ea = base_val + ext_off;
  } else if ((insn & 0x3B000000U) == 0x39000000U) {
    // Unsigned scaled 12-bit immediate: [Xn, #pimm]
    const std::uint64_t imm12 = (insn >> 10U) & 0xFFFU;
    host_ea = base_val + (imm12 << scale);
  } else if ((insn & 0x3B200000U) == 0x38000000U) {
    // Unscaled 9-bit signed / post-index / pre-index
    const std::uint32_t idx_mode = (insn >> 10U) & 3U;
    if (idx_mode == 2U) {
      return false;  // LDTR/STTR unprivileged
    }
    const std::uint64_t imm9 = (insn >> 12U) & 0x1FFU;
    const std::uint64_t simm9_u64 = (imm9 ^ 0x100ULL) - 0x100ULL;
    const std::uint64_t next_base = base_val + simm9_u64;
    host_ea = (idx_mode == 1U) ? base_val : next_base;
    if (idx_mode == 1U || idx_mode == 3U) {
      writeback_rn = true;
      writeback_val = next_base;
    }
  } else {
    return false;
  }

  std::uint32_t ea_guest_addr = 0U;
  if (!TryTranslateFaultAddress(state.memory, static_cast<std::uintptr_t>(host_ea),
                                &ea_guest_addr) ||
      !memory::Memory::IsMmioWindowAddress(ea_guest_addr)) {
    return false;
  }

  // PRFM prefetch to MMIO window: architectural no-op, advance PC += 4.
  if (!is_simd_fp && opc == 2U && size_bits == 3U) {
    AdvanceDarwinPc(ss, host_pc + 4U);
    return true;
  }

  const std::uint32_t byte_width = 1U << scale;
  std::array<std::uint8_t, 16U> raw_buf{};

  if (is_simd_fp) {
    const bool is_load = (opc & 1U) != 0U;
    if (is_load) {
      ReadFastmemMmioRawBytes(state, ea_guest_addr, raw_buf.data(), byte_width);
      __uint128_t vec_val = 0;
      std::memcpy(&vec_val, raw_buf.data(), byte_width);
      ns.__v[rt] = vec_val;
    } else {
      const __uint128_t vec_val = ns.__v[rt];
      std::memcpy(raw_buf.data(), &vec_val, byte_width);
      WriteFastmemMmioRawBytes(state, ea_guest_addr, raw_buf.data(), byte_width);
    }
  } else if (opc == 0U) {
    // GPR store: STRB / STRH / STR Wt / STR Xt
    const std::uint64_t src_val = ReadDarwinGpr64(ss, rt, /*sp_for_31=*/false);
    std::memcpy(raw_buf.data(), &src_val, byte_width);
    WriteFastmemMmioRawBytes(state, ea_guest_addr, raw_buf.data(), byte_width);
  } else {
    // GPR load: LDRB / LDRH / LDR Wt / LDR Xt / LDRSB / LDRSH / LDRSW
    ReadFastmemMmioRawBytes(state, ea_guest_addr, raw_buf.data(), byte_width);
    std::uint64_t loaded = 0ULL;
    if (opc == 1U) {
      std::memcpy(&loaded, raw_buf.data(), byte_width);
    } else if (opc == 2U) {
      // Signed load to 64-bit Xt (size_bits in {0, 1, 2})
      if (size_bits == 0U) {
        std::int8_t s8 = 0;
        std::memcpy(&s8, raw_buf.data(), 1U);
        loaded = static_cast<std::uint64_t>(static_cast<std::int64_t>(s8));
      } else if (size_bits == 1U) {
        std::int16_t s16 = 0;
        std::memcpy(&s16, raw_buf.data(), 2U);
        loaded = static_cast<std::uint64_t>(static_cast<std::int64_t>(s16));
      } else {
        std::int32_t s32 = 0;
        std::memcpy(&s32, raw_buf.data(), 4U);
        loaded = static_cast<std::uint64_t>(static_cast<std::int64_t>(s32));
      }
    } else {
      // opc == 3U: Signed load to 32-bit Wt (upper 32 bits zeroed!)
      if (size_bits == 0U) {
        std::int8_t s8 = 0;
        std::memcpy(&s8, raw_buf.data(), 1U);
        loaded = static_cast<std::uint32_t>(static_cast<std::int32_t>(s8));
      } else {
        std::int16_t s16 = 0;
        std::memcpy(&s16, raw_buf.data(), 2U);
        loaded = static_cast<std::uint32_t>(static_cast<std::int32_t>(s16));
      }
    }
    WriteDarwinGpr64(ss, rt, loaded, /*sp_for_31=*/false);
  }

  if (writeback_rn && (is_simd_fp || opc == 0U || rn != rt)) {
    WriteDarwinGpr64(ss, rn, writeback_val, /*sp_for_31=*/true);
  }
  AdvanceDarwinPc(ss, host_pc + 4U);
  return true;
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
  std::scoped_lock lock(g_mmio_cb_mutex);
  if (read_fn == nullptr && write_fn == nullptr) {
    for (MmioCallbackSlot& slot : g_mmio_callback_slots) {
      if (slot.occupied.load(std::memory_order_relaxed) &&
          slot.code_cache.load(std::memory_order_relaxed) == code_cache) {
        slot.occupied.store(false, std::memory_order_release);
        slot.read_fn.store(nullptr, std::memory_order_release);
        slot.write_fn.store(nullptr, std::memory_order_release);
        slot.backend.store(nullptr, std::memory_order_release);
      }
    }
    return;
  }
  for (MmioCallbackSlot& slot : g_mmio_callback_slots) {
    if (slot.occupied.load(std::memory_order_relaxed) &&
        slot.code_cache.load(std::memory_order_relaxed) == code_cache) {
      slot.backend.store(backend, std::memory_order_release);
      slot.read_fn.store(read_fn, std::memory_order_release);
      slot.write_fn.store(write_fn, std::memory_order_release);
      return;
    }
  }
  for (MmioCallbackSlot& slot : g_mmio_callback_slots) {
    if (!slot.occupied.load(std::memory_order_relaxed)) {
      slot.code_cache.store(code_cache, std::memory_order_release);
      slot.backend.store(backend, std::memory_order_release);
      slot.read_fn.store(read_fn, std::memory_order_release);
      slot.write_fn.store(write_fn, std::memory_order_release);
      slot.occupied.store(true, std::memory_order_release);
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
    // CPU-OPT-6: Fastmem 0x7F000000..0x7FFFFFFF MMIO trap recovery for both Tier-1 A64Emitter
    // and Tier-2 .xlaot MAP_JIT code!
    if (pc_in_jit && memory::Memory::IsMmioWindowAddress(guest_addr) &&
        TryRecoverFastmemMmio(state, host_pc, ucontext_ptr)) {
      return;
    }
#endif
    GuestFaultKind kind = GuestFaultKind::kGuestMemoryFault;
    if (state.memory != nullptr) {
      const memory::ShadowPageEntry entry =
          state.memory->shadow_page_table().LoadAddress(guest_addr);
      if (entry.HasTranslatedCode()) {
        kind = GuestFaultKind::kGuestSmcWrite;
        SmcFaultHandler smc_cb = g_smc_handler.load(std::memory_order_acquire);
        if (smc_cb != nullptr &&
            smc_cb(guest_addr, g_smc_user_data.load(std::memory_order_acquire))) {
          state.last_fault = GuestFaultRecord{
              .signal_number = sig,
              .kind = kind,
              .host_pc = host_pc,
              .fault_addr = fault_addr,
              .guest_addr = guest_addr,
              .reservation_released = released,
              .handled = true,
              .host_fp = host_fp,
          };
          return;  // Resumes faulting instruction cleanly after SMC unprotect + invalidate!
        }
      }
    }

    // [CPU-NEW-03]: If a JIT/AOT inline FEAT_LSE atomic RMW/CAS faulted after incrementing
    // `granule.lse_in_flight` (+1) and is NOT resuming, balance it with `-1` before unwinding so
    // sibling threads on the same 128 B granule stripe never spin waiting on an aborted LSE op.
    if (pc_in_jit && host_pc != 0U && (host_pc & 3U) == 0U) {
      if (ReservationTable* const rsv_table = g_reservation_table.load(std::memory_order_acquire);
          rsv_table != nullptr) {
        std::uint32_t fault_insn = 0U;
        std::memcpy(&fault_insn, std::bit_cast<const void*>(host_pc), sizeof(fault_insn));
        const bool is_lse_cas = (fault_insn & 0xBFA07C00U) == 0x88A07C00U;
        const bool is_lse_rmw = (fault_insn & 0xBB200C00U) == 0xB8200000U;
        if (is_lse_cas || is_lse_rmw) {
          ReservationGranule& gran = rsv_table->GranuleFor(guest_addr);
          std::uint32_t cur = gran.lse_in_flight.load(std::memory_order_acquire);
          while (cur > 0U &&
                 !gran.lse_in_flight.compare_exchange_weak(cur, cur - 1U, std::memory_order_acq_rel,
                                                           std::memory_order_acquire)) {
          }
        }
      }
    }

    state.last_fault = GuestFaultRecord{
        .signal_number = sig,
        .kind = kind,
        .host_pc = host_pc,
        .fault_addr = fault_addr,
        .guest_addr = guest_addr,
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
  } else if (pc_in_jit && can_recover) {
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

  auto record_pdata_match = [&](std::uint32_t pc, A64GuestUnwindFrame* frame) noexcept {
    const GuestPdataEntry* pdata = LookupPdataEntry(request.pdata_entries, pc);
    if (pdata == nullptr) {
      return;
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
        frame.in_jit_code = true;
        frame.guest_pc = sym->guest_addr;
        frame.guest_func_start = sym->guest_addr;
        frame.guest_func_end = sym->guest_addr + sym->guest_size;
        if (result.faulting_guest_pc == 0U) {
          result.faulting_guest_pc = sym->guest_addr;
        }
        record_pdata_match(sym->guest_addr, &frame);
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
