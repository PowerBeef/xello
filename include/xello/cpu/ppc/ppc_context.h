// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace xello::cpu::ppc {

inline constexpr std::uint32_t num_gprs = 32U;
inline constexpr std::uint32_t num_fprs = 32U;
inline constexpr std::uint32_t num_vrs = 128U;
inline constexpr std::uint32_t num_cr_fields = 8U;
inline constexpr std::size_t cache_line_bytes = 128U;

// Condition Register 4-bit field masks inside PPCContext::cr_fields[0..7].
// Each cr_fields[i] stores CRi in host bits [3:0]:
//   bit 3 (0x8) = LT (Negative / FP Less Than / VMX All True)
//   bit 2 (0x4) = GT (Positive / FP Greater Than)
//   bit 1 (0x2) = EQ (Zero / FP Equal / VMX All False)
//   bit 0 (0x1) = SO (Summary Overflow / FP Unordered)
// Big-endian PPC CR bit `bi` (0..31) maps to:
//   field = bi >> 2  (0..7)
//   shift = 3 - (bi & 3)
// so ARM64 JIT branches can test any CR bit directly with a single TBNZ/TBZ.
inline constexpr std::uint32_t cr_lt_mask = 0x8U;
inline constexpr std::uint32_t cr_gt_mask = 0x4U;
inline constexpr std::uint32_t cr_eq_mask = 0x2U;
inline constexpr std::uint32_t cr_so_mask = 0x1U;
inline constexpr std::uint32_t cr_field_mask = 0xFU;

// Fixed-Point Exception Register (XER) 32-bit bit positions.
inline constexpr std::uint32_t xer_so_bit = 0x80000000U;
inline constexpr std::uint32_t xer_ov_bit = 0x40000000U;
inline constexpr std::uint32_t xer_ca_bit = 0x20000000U;
inline constexpr std::uint32_t xer_byte_count_mask = 0x0000007FU;

// 16-byte aligned 128-bit VMX128 vector register storage.
// 128 registers in PPCContext::v[128] occupy exactly 2,048 bytes (16 cache lines)
// at 16-byte stride for direct ARM64 NEON LDR/STR/LDP/STP addressing.
union alignas(16) Vec128 {
  std::uint8_t u8[16];
  std::int8_t s8[16];
  std::uint16_t u16[8];
  std::int16_t s16[8];
  std::uint32_t u32[4];
  std::int32_t s32[4];
  std::uint64_t u64[2];
  std::int64_t s64[2];
  float f32[4];
  double f64[2];
};

static_assert(sizeof(Vec128) == 16U);
static_assert(alignof(Vec128) == 16U);
static_assert(std::is_standard_layout_v<Vec128>);
static_assert(std::is_trivially_copyable_v<Vec128>);

// Internal runtime extern-call IDs intercepted directly by A64Backend::DispatchExternTrampoline
// (never forwarded to title HLE callbacks or counted in extern_calls stats).
inline constexpr std::uint64_t ppc_internal_sync_fpcr_extern_id = 0xFFFF'FFFE'0000'0001ULL;
inline constexpr std::uint64_t ppc_internal_icbi_extern_id = 0xFFFF'FFFE'0000'0002ULL;
inline constexpr std::uint64_t ppc_internal_sync_vscr_extern_id = 0xFFFF'FFFE'0000'0003ULL;
inline constexpr std::uint64_t ppc_internal_fold_vscr_sat_extern_id = 0xFFFF'FFFE'0000'0004ULL;

// Xenon PowerPC 64-bit + VMX128 per-hardware-thread architectural context.
// Aligned to Apple Silicon & Xenon's exact 128-byte cache line size to eliminate
// false sharing across all 6 concurrent guest hardware threads.
// Pinned in ARM64 JIT register x19; all fields lie within single-instruction
// unsigned immediate offsets from x19.
struct alignas(128) PPCContext {
  // ---- Cache Lines 0..2: Hot integer, control, and runtime base state ----
  std::uint64_t r[num_gprs]{};  // r[1] = SP, r[2] = TOC, r[13] = KPCR/TLS pointer
  std::uint64_t lr = 0U;        // Link Register
  std::uint64_t ctr = 0U;       // Count Register

  // Unpacked CR0..CR7 fields (each uses bits [3:0] = LT|GT|EQ|SO).
  std::uint32_t cr_fields[num_cr_fields]{};

  // Split XER state for fast single-byte JIT load/store without bitfield RMW.
  std::uint8_t xer_so = 0U;          // Summary Overflow (0 or 1)
  std::uint8_t xer_ov = 0U;          // Overflow (0 or 1)
  std::uint8_t xer_ca = 0U;          // Carry (0 or 1)
  std::uint8_t xer_byte_count = 0U;  // String byte count [0..127]

  // Architectural control & status registers.
  std::uint32_t msr = 0U;    // Machine State Register (SF=0 in retail 32-bit EA mode)
  std::uint32_t fpscr = 0U;  // Scalar IEEE-754 FPU Status & Control Register
  std::uint32_t vscr = 0U;   // VMX128 Vector Status & Control Register (NJ/SAT)

  // Thread identity & JIT scratch slots.
  std::uint32_t thread_id = 0U;    // Guest hardware thread index (0..5)
  std::uint32_t scratch_u32 = 0U;  // Short-lived JIT scratch
  std::uint64_t scratch_u64 = 0U;  // Short-lived JIT scratch

  // Cached runtime base pointers for thunk & exception recovery.
  std::uint8_t* virtual_membase = nullptr;   // 4 GiB + 16 KiB guest VA base (x20)
  std::uint8_t* physical_membase = nullptr;  // 512 MiB permanently-RW backing (x21)
  std::uint8_t* dirty_table_base = nullptr;  // 128 KiB 4 KiB dirty table (x22)
  void* kernel_state = nullptr;              // xello::kernel::KernelState*
  void* thread_state = nullptr;              // Owning XThread / execution state
  // Expected guest LR matching the active ARM64 host x30 return address (BUG-03 dynamic blr).
  // Fits in Cache Line 2 padding before alignas(128) reserve_addr (zero sizeof growth).
  std::uint64_t host_return_lr = 0U;

  // ---- Cache Line 3: Hardened 128-byte LL/SC reservation granule state ----
  // Separated onto its own 128-byte cache line so reservation claims never false-share
  // with hot GPR/CR/XER traffic or adjacent guest thread contexts.
  alignas(128) std::uint64_t reserve_addr = 0U;
  std::uint64_t reserve_value = 0U;
  std::uint32_t reserve_size = 0U;    // 4 (lwarx) or 8 (ldarx)
  std::uint32_t reserve_active = 0U;  // 0 = inactive, 1 = active
  void* reserve_granule_ptr = nullptr;
  // ABA epoch snapshot of the reserved granule taken by lwarx/ldarx. Lives in the guest context
  // (never host TLS) so it survives guest fiber migration across host threads.
  std::uint64_t reserve_epoch = 0U;
  // Nonzero while a fault-safe C++ runtime helper (e.g. stwcx./lwarx helpers that hold no host
  // locks other than the published reservation granule) touches guest memory on behalf of JIT
  // code. Lets the signal handler siglongjmp out of such helpers without leaking host locks.
  std::uint32_t host_fault_guard = 0U;
  // Non-zero when a guest `blr` / `bclr` mismatched `host_return_lr` and unwound via host `RET`
  // instead of stranding Darwin stack frames (`[CPU-NEW-01]`). Aliased into `reserve_pad` (offset
  // 428) for zero `sizeof(PPCContext)` growth.
  union {
    std::uint32_t reserve_pad = 0U;
    std::uint32_t dynamic_blr_target_pc;
  };

  // ---- Cache Lines 4..5: Scalar IEEE-754 FPU registers (256 bytes) ----
  alignas(128) double f[num_fprs]{};

  // ---- Cache Lines 6..21: Full Xbox 360 VMX128 register file (2,048 bytes) ----
  alignas(128) Vec128 v[num_vrs]{};

  // ---- XER pack / unpack helpers ----
  [[nodiscard]] constexpr std::uint32_t GetXer() const noexcept {
    return ((xer_so != 0U) ? xer_so_bit : 0U) | ((xer_ov != 0U) ? xer_ov_bit : 0U) |
           ((xer_ca != 0U) ? xer_ca_bit : 0U) |
           (static_cast<std::uint32_t>(xer_byte_count) & xer_byte_count_mask);
  }

  constexpr void SetXer(std::uint32_t value) noexcept {
    xer_so = static_cast<std::uint8_t>((value >> 31U) & 1U);
    xer_ov = static_cast<std::uint8_t>((value >> 30U) & 1U);
    xer_ca = static_cast<std::uint8_t>((value >> 29U) & 1U);
    xer_byte_count = static_cast<std::uint8_t>(value & xer_byte_count_mask);
  }

  // ---- CR pack / unpack / bit helpers ----
  [[nodiscard]] constexpr std::uint32_t GetCrField(std::uint32_t field) const noexcept {
    return (field < num_cr_fields) ? (cr_fields[field] & cr_field_mask) : 0U;
  }

  constexpr void SetCrField(std::uint32_t field, std::uint32_t value) noexcept {
    if (field < num_cr_fields) {
      cr_fields[field] = value & cr_field_mask;
    }
  }

  [[nodiscard]] constexpr std::uint32_t GetCr() const noexcept {
    std::uint32_t packed = 0U;
    for (std::uint32_t i = 0U; i < num_cr_fields; ++i) {
      packed |= (cr_fields[i] & cr_field_mask) << ((7U - i) * 4U);
    }
    return packed;
  }

  constexpr void SetCr(std::uint32_t packed) noexcept {
    for (std::uint32_t i = 0U; i < num_cr_fields; ++i) {
      cr_fields[i] = (packed >> ((7U - i) * 4U)) & cr_field_mask;
    }
  }

  [[nodiscard]] constexpr bool GetCrBit(std::uint32_t bi) const noexcept {
    if (bi >= 32U) {
      return false;
    }
    const std::uint32_t field = bi >> 2U;
    const std::uint32_t bit_shift = 3U - (bi & 3U);
    return ((cr_fields[field] >> bit_shift) & 1U) != 0U;
  }

  constexpr void SetCrBit(std::uint32_t bi, bool set) noexcept {
    if (bi >= 32U) {
      return;
    }
    const std::uint32_t field = bi >> 2U;
    const std::uint32_t mask = 1U << (3U - (bi & 3U));
    if (set) {
      cr_fields[field] = (cr_fields[field] | mask) & cr_field_mask;
    } else {
      cr_fields[field] = (cr_fields[field] & ~mask) & cr_field_mask;
    }
  }
};

static_assert(alignof(PPCContext) == 128U);
static_assert(std::is_standard_layout_v<PPCContext>);
static_assert(std::is_trivially_copyable_v<PPCContext>);
static_assert(offsetof(PPCContext, r) == 0U);
static_assert(offsetof(PPCContext, reserve_addr) % cache_line_bytes == 0U);
static_assert(offsetof(PPCContext, f) % cache_line_bytes == 0U);
static_assert(offsetof(PPCContext, v) % cache_line_bytes == 0U);
static_assert(sizeof(PPCContext::v) == 2048U);

// ---- Type-safe constexpr byte-offset helpers for HIR & ARM64 JIT emitters ----

[[nodiscard]] constexpr std::size_t OffsetOfGpr(std::uint32_t index) noexcept {
  return offsetof(PPCContext, r) + (static_cast<std::size_t>(index) * sizeof(std::uint64_t));
}

[[nodiscard]] constexpr std::size_t OffsetOfFpr(std::uint32_t index) noexcept {
  return offsetof(PPCContext, f) + (static_cast<std::size_t>(index) * sizeof(double));
}

[[nodiscard]] constexpr std::size_t OffsetOfVr(std::uint32_t index) noexcept {
  return offsetof(PPCContext, v) + (static_cast<std::size_t>(index) * sizeof(Vec128));
}

[[nodiscard]] constexpr std::size_t OffsetOfLr() noexcept {
  return offsetof(PPCContext, lr);
}

[[nodiscard]] constexpr std::size_t OffsetOfCtr() noexcept {
  return offsetof(PPCContext, ctr);
}

[[nodiscard]] constexpr std::size_t OffsetOfCrField(std::uint32_t index) noexcept {
  return offsetof(PPCContext, cr_fields) +
         (static_cast<std::size_t>(index) * sizeof(std::uint32_t));
}

[[nodiscard]] constexpr std::size_t OffsetOfXerSo() noexcept {
  return offsetof(PPCContext, xer_so);
}

[[nodiscard]] constexpr std::size_t OffsetOfXerOv() noexcept {
  return offsetof(PPCContext, xer_ov);
}

[[nodiscard]] constexpr std::size_t OffsetOfXerCa() noexcept {
  return offsetof(PPCContext, xer_ca);
}

[[nodiscard]] constexpr std::size_t OffsetOfXerByteCount() noexcept {
  return offsetof(PPCContext, xer_byte_count);
}

[[nodiscard]] constexpr std::size_t OffsetOfMsr() noexcept {
  return offsetof(PPCContext, msr);
}

[[nodiscard]] constexpr std::size_t OffsetOfFpscr() noexcept {
  return offsetof(PPCContext, fpscr);
}

[[nodiscard]] constexpr std::size_t OffsetOfVscr() noexcept {
  return offsetof(PPCContext, vscr);
}

[[nodiscard]] constexpr std::size_t OffsetOfThreadId() noexcept {
  return offsetof(PPCContext, thread_id);
}

[[nodiscard]] constexpr std::size_t OffsetOfScratchU32() noexcept {
  return offsetof(PPCContext, scratch_u32);
}

[[nodiscard]] constexpr std::size_t OffsetOfScratchU64() noexcept {
  return offsetof(PPCContext, scratch_u64);
}

[[nodiscard]] constexpr std::size_t OffsetOfVirtualMembase() noexcept {
  return offsetof(PPCContext, virtual_membase);
}

[[nodiscard]] constexpr std::size_t OffsetOfPhysicalMembase() noexcept {
  return offsetof(PPCContext, physical_membase);
}

[[nodiscard]] constexpr std::size_t OffsetOfDirtyTableBase() noexcept {
  return offsetof(PPCContext, dirty_table_base);
}

[[nodiscard]] constexpr std::size_t OffsetOfKernelState() noexcept {
  return offsetof(PPCContext, kernel_state);
}

[[nodiscard]] constexpr std::size_t OffsetOfThreadState() noexcept {
  return offsetof(PPCContext, thread_state);
}

[[nodiscard]] constexpr std::size_t OffsetOfHostReturnLr() noexcept {
  return offsetof(PPCContext, host_return_lr);
}

[[nodiscard]] constexpr std::size_t OffsetOfReserveAddr() noexcept {
  return offsetof(PPCContext, reserve_addr);
}

[[nodiscard]] constexpr std::size_t OffsetOfReserveValue() noexcept {
  return offsetof(PPCContext, reserve_value);
}

[[nodiscard]] constexpr std::size_t OffsetOfReserveSize() noexcept {
  return offsetof(PPCContext, reserve_size);
}

[[nodiscard]] constexpr std::size_t OffsetOfReserveActive() noexcept {
  return offsetof(PPCContext, reserve_active);
}

[[nodiscard]] constexpr std::size_t OffsetOfReserveGranulePtr() noexcept {
  return offsetof(PPCContext, reserve_granule_ptr);
}

[[nodiscard]] constexpr std::size_t OffsetOfReserveEpoch() noexcept {
  return offsetof(PPCContext, reserve_epoch);
}

[[nodiscard]] constexpr std::size_t OffsetOfHostFaultGuard() noexcept {
  return offsetof(PPCContext, host_fault_guard);
}

[[nodiscard]] constexpr std::size_t OffsetOfDynamicBlrTargetPc() noexcept {
  return offsetof(PPCContext, dynamic_blr_target_pc);
}

static_assert(OffsetOfDynamicBlrTargetPc() == offsetof(PPCContext, reserve_pad));
static_assert(OffsetOfDynamicBlrTargetPc() < offsetof(PPCContext, f),
              "Reservation state must stay inside cache line 3");

// Sanity check ARM64 single-instruction unsigned scaled immediate offset bounds.
static_assert(OffsetOfVr(num_vrs - 1U) < 65520U);
static_assert(OffsetOfFpr(num_fprs - 1U) < 32760U);
static_assert(OffsetOfXerByteCount() < 4096U);

}  // namespace xello::cpu::ppc
