// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/logging.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/ppc/ppc_fpscr.h"
#include "xello/kernel/export_resolver.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xex_module.h"
#include "xello/kernel/xthread.h"
#include "xello/memory/memory.h"

#include "xboxkrnl_internal.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <string>

namespace xello::kernel::xboxkrnl {

namespace {

constexpr std::uint32_t k_exception_unwinding = 0x00000002U;
constexpr std::uint32_t k_exception_exit_unwind = 0x00000004U;
constexpr std::uint32_t k_exception_target_unwind = 0x00000020U;
constexpr std::uint32_t k_exception_unwind_mask = k_exception_unwinding | k_exception_exit_unwind;
constexpr std::uint32_t k_exception_continue_execution = 0U;
constexpr std::uint32_t k_exception_continue_search = 1U;
constexpr std::uint32_t k_exception_execute_handler = 1U;
constexpr std::uint32_t k_status_unwind = 0xC0000027U;
constexpr std::uint32_t k_max_unwind_frames = 256U;
constexpr std::uint32_t k_max_single_frame_bytes = 16U * 1024U * 1024U;
constexpr std::uint32_t k_max_scope_records = 1024U;
constexpr std::uint32_t k_max_millicode_insns = 160U;
constexpr std::uint32_t k_guest_ppc_context_bytes = 0x228U;
constexpr std::uint32_t k_guest_exception_record_bytes = 0x50U;
constexpr std::uint32_t k_guest_dispatcher_context_bytes = 0x20U;

// Thread-local link between RtlRaiseException and CSpecificHandler so an in-flight
// __try/__except match unwinds the raising thread's live PPCContext cleanly.
struct ActiveExceptionDispatch {
  cpu::ppc::PPCContext* live_ctx = nullptr;
  bool unwound_to_handler = false;
  ActiveExceptionDispatch* prev = nullptr;
};

struct ActiveUnwindContext {
  std::uint32_t target_frame = 0U;
  std::uint32_t target_ip = 0U;
  ActiveUnwindContext* prev = nullptr;
};

thread_local ActiveExceptionDispatch* g_active_exception_dispatch = nullptr;
thread_local ActiveUnwindContext* g_active_unwind_context = nullptr;

struct ScopedActiveExceptionDispatch {
  ActiveExceptionDispatch state;

  explicit ScopedActiveExceptionDispatch(cpu::ppc::PPCContext* ctx) noexcept
      : state{.live_ctx = ctx, .unwound_to_handler = false, .prev = g_active_exception_dispatch} {
    g_active_exception_dispatch = &state;
  }

  ~ScopedActiveExceptionDispatch() { g_active_exception_dispatch = state.prev; }

  ScopedActiveExceptionDispatch(const ScopedActiveExceptionDispatch&) = delete;
  ScopedActiveExceptionDispatch& operator=(const ScopedActiveExceptionDispatch&) = delete;
};

struct ScopedActiveUnwindContext {
  ActiveUnwindContext state;

  ScopedActiveUnwindContext(std::uint32_t target_frame, std::uint32_t target_ip) noexcept
      : state{
            .target_frame = target_frame, .target_ip = target_ip, .prev = g_active_unwind_context} {
    g_active_unwind_context = &state;
  }

  ~ScopedActiveUnwindContext() { g_active_unwind_context = state.prev; }

  ScopedActiveUnwindContext(const ScopedActiveUnwindContext&) = delete;
  ScopedActiveUnwindContext& operator=(const ScopedActiveUnwindContext&) = delete;
};

[[nodiscard]] bool IsValidGuestStackAddress(const memory::Memory& mem,
                                            std::uint32_t addr) noexcept {
  if (addr < 0x10000U || (addr & 3U) != 0U ||
      memory::Memory::OverlapsMmioWindow(addr, sizeof(std::uint32_t))) {
    return false;
  }
  return mem.shadow_page_table().LoadAddress(addr).IsAllocated();
}

[[nodiscard]] bool IsValidGuestCodeAddress(const KernelState& ks, const memory::Memory& mem,
                                           std::uint32_t addr) noexcept {
  if (addr < 0x10000U || (addr & 3U) != 0U ||
      memory::Memory::OverlapsMmioWindow(addr, sizeof(std::uint32_t))) {
    return false;
  }
  if (ks.hle_dispatcher().IsThunkAddress(addr)) {
    return true;
  }
  if (ks.module_manager().FindModuleContainingAddress(addr) != nullptr) {
    return true;
  }
  if (const XexModule* exe = ks.executable_module();
      exe != nullptr && exe->ContainsGuestAddress(addr)) {
    return true;
  }
  return mem.shadow_page_table().LoadAddress(addr).IsAllocated();
}

[[nodiscard]] const PdataFunction* FindPdataEntry(const KernelState& ks, std::uint32_t pc,
                                                  const XexModule** out_module) noexcept {
  if (out_module != nullptr) {
    *out_module = nullptr;
  }
  const auto search_mod = [&](const XexModule* mod) noexcept -> const PdataFunction* {
    if (mod == nullptr) {
      return nullptr;
    }
    for (const PdataFunction& fn : mod->pdata_functions()) {
      if (fn.begin_address <= pc && pc < fn.end_address) {
        if (out_module != nullptr) {
          *out_module = mod;
        }
        return &fn;
      }
    }
    return nullptr;
  };

  if (const XexModule* mod = ks.module_manager().FindModuleContainingAddress(pc); mod != nullptr) {
    if (const PdataFunction* hit = search_mod(mod); hit != nullptr) {
      return hit;
    }
  }
  return search_mod(ks.executable_module());
}

[[nodiscard]] std::uint32_t ReadSavedLrFromGuestFrame(const KernelState& ks,
                                                      const memory::Memory& mem,
                                                      std::uint32_t caller_sp) noexcept {
  if (caller_sp >= 8U && IsValidGuestStackAddress(mem, caller_sp - 8U)) {
    const auto hi32 = mem.Read<std::uint32_t>(caller_sp - 8U);
    const auto lo32 = mem.Read<std::uint32_t>(caller_sp - 4U);
    // Xenon 32-bit `stw r12, -8(r1)` places the 32-bit PC at caller_sp - 8;
    // 64-bit `std r12, -8(r1)` stores zero in the high word and the 32-bit PC at caller_sp - 4.
    if (hi32 != 0U && IsValidGuestCodeAddress(ks, mem, hi32)) {
      return hi32;
    }
    if (hi32 == 0U && lo32 != 0U && IsValidGuestCodeAddress(ks, mem, lo32)) {
      return lo32;
    }
  }
  if (IsValidGuestStackAddress(mem, caller_sp + 4U)) {
    const auto lr4 = mem.Read<std::uint32_t>(caller_sp + 4U);
    if (lr4 != 0U && IsValidGuestCodeAddress(ks, mem, lr4)) {
      return lr4;
    }
  }
  if (IsValidGuestStackAddress(mem, caller_sp + 8U)) {
    const auto lr8 = mem.Read<std::uint32_t>(caller_sp + 8U);
    if (lr8 != 0U && IsValidGuestCodeAddress(ks, mem, lr8)) {
      return lr8;
    }
  }
  return 0U;
}

// Symbolic register tracker used to unwind both inline prolog saves and XDK compiler millicode
// save helpers (__savegprlr_14..31, __savefpr_14..31, __savevmx_14..31, __savevmx_64..127).
struct PrologRegState {
  std::array<std::uint32_t, 32> gpr{};
  std::array<bool, 32> known{};
};

enum class PrologStepKind : std::uint8_t {
  kUnsupported = 0,
  kReturn,
  kSetup,
  kCalleeSave,
};

[[nodiscard]] constexpr bool IsNonVolatileVmxReg(std::uint32_t vr) noexcept {
  return (vr >= 14U && vr <= 31U) || (vr >= 64U && vr <= 127U);
}

[[nodiscard]] constexpr std::uint32_t ComputePpcMask32(std::uint32_t mb,
                                                       std::uint32_t me) noexcept {
  const std::uint32_t m_begin = 0xFFFFFFFFU >> mb;
  const std::uint32_t m_end = 0xFFFFFFFFU << (31U - me);
  return (mb <= me) ? (m_begin & m_end) : (m_begin | m_end);
}

void RestoreVmxRegFromGuestStack(const memory::Memory& mem, std::uint32_t ea, std::uint32_t vr,
                                 cpu::ppc::PPCContext& ctx) noexcept {
  const std::uint32_t aligned_ea = ea & ~0xFU;
  if (!IsNonVolatileVmxReg(vr) || !IsValidGuestStackAddress(mem, aligned_ea) ||
      !IsValidGuestStackAddress(mem, aligned_ea + 12U)) {
    return;
  }
  for (std::uint32_t lane = 0U; lane < 4U; ++lane) {
    ctx.v[vr].u32[lane] = mem.Read<std::uint32_t>(aligned_ea + (lane * 4U));
  }
}

[[nodiscard]] PrologStepKind StepPrologOrMillicodeInsn(const memory::Memory& mem,
                                                       std::uint32_t word, std::uint32_t frame_sp,
                                                       bool apply_restores, PrologRegState& regs,
                                                       cpu::ppc::PPCContext& ctx) noexcept {
  if (word == 0x4E800020U) {  // blr
    return PrologStepKind::kReturn;
  }
  if (word == 0x60000000U) {  // nop (ori r0, r0, 0)
    return PrologStepKind::kSetup;
  }
  // mflr rD (op=31, spr=8, xo=339 -> 0x7C0802A6) / mfcr rD (op=31, xo=19 -> 0x7C000026)
  if ((word & 0xFC1FFFFFU) == 0x7C0802A6U || (word & 0xFC1FFFFFU) == 0x7C000026U) {
    const std::uint32_t rd = (word >> 21U) & 0x1FU;
    if (rd != 1U) {
      regs.known[rd] = false;
    }
    return PrologStepKind::kSetup;
  }

  const std::uint32_t op = (word >> 26U) & 0x3FU;
  const std::uint32_t rs = (word >> 21U) & 0x1FU;
  const std::uint32_t ra = (word >> 16U) & 0x1FU;
  const std::uint32_t rb = (word >> 11U) & 0x1FU;
  const auto simm16 = static_cast<std::int16_t>(word & 0xFFFFU);
  const std::uint32_t uimm16 = word & 0xFFFFU;

  // Address / base-register setup instructions.
  if (op == 14U) {  // addi rD, rA, simm16 (li when rA == 0)
    if (ra == 0U) {
      regs.gpr[rs] = static_cast<std::uint32_t>(static_cast<std::int32_t>(simm16));
      regs.known[rs] = true;
    } else if (regs.known[ra]) {
      regs.gpr[rs] = static_cast<std::uint32_t>(static_cast<std::int32_t>(regs.gpr[ra]) + simm16);
      regs.known[rs] = true;
    } else {
      regs.known[rs] = false;
    }
    return PrologStepKind::kSetup;
  }
  if (op == 15U) {  // addis rD, rA, simm16 (lis when rA == 0)
    const std::uint32_t hi = static_cast<std::uint32_t>(static_cast<std::int32_t>(simm16)) << 16U;
    if (ra == 0U) {
      regs.gpr[rs] = hi;
      regs.known[rs] = true;
    } else if (regs.known[ra]) {
      regs.gpr[rs] = regs.gpr[ra] + hi;
      regs.known[rs] = true;
    } else {
      regs.known[rs] = false;
    }
    return PrologStepKind::kSetup;
  }
  if (op == 24U) {  // ori rA, rS, uimm16
    if (regs.known[rs]) {
      regs.gpr[ra] = regs.gpr[rs] | uimm16;
      regs.known[ra] = true;
    } else {
      regs.known[ra] = false;
    }
    return PrologStepKind::kSetup;
  }
  if (op == 25U) {  // oris rA, rS, uimm16
    if (regs.known[rs]) {
      regs.gpr[ra] = regs.gpr[rs] | (uimm16 << 16U);
      regs.known[ra] = true;
    } else {
      regs.known[ra] = false;
    }
    return PrologStepKind::kSetup;
  }
  if (op == 21U) {  // rlwinm rA, rS, sh, mb, me (e.g., clrrwi for 16B stack alignment)
    if (regs.known[rs]) {
      const std::uint32_t sh = rb;
      const std::uint32_t mb = (word >> 6U) & 0x1FU;
      const std::uint32_t me = (word >> 1U) & 0x1FU;
      regs.gpr[ra] = std::rotl(regs.gpr[rs], static_cast<int>(sh)) & ComputePpcMask32(mb, me);
      regs.known[ra] = true;
    } else {
      regs.known[ra] = false;
    }
    return PrologStepKind::kSetup;
  }

  // GPR / FPR / stack-frame saves.
  if (op == 62U && (word & 3U) == 0U) {  // std rS, ds(rA)
    if (ra != 0U && regs.known[ra]) {
      const auto ds = static_cast<std::int16_t>(word & 0xFFFCU);
      const auto save_addr =
          static_cast<std::uint32_t>(static_cast<std::int32_t>(regs.gpr[ra]) + ds);
      if (apply_restores && rs >= 14U && IsValidGuestStackAddress(mem, save_addr) &&
          IsValidGuestStackAddress(mem, save_addr + 4U)) {
        ctx.r[rs] = mem.Read<std::uint64_t>(save_addr);
      }
    }
    return (rs >= 14U) ? PrologStepKind::kCalleeSave : PrologStepKind::kSetup;
  }
  if (op == 62U && (word & 3U) == 1U) {  // stdu rS, ds(rA)
    if (rs == 1U && ra == 1U) {
      regs.gpr[1] = frame_sp;
      regs.known[1] = true;
      return PrologStepKind::kSetup;
    }
    if (ra != 0U && regs.known[ra]) {
      const auto ds = static_cast<std::int16_t>(word & 0xFFFCU);
      const auto save_addr =
          static_cast<std::uint32_t>(static_cast<std::int32_t>(regs.gpr[ra]) + ds);
      if (apply_restores && rs >= 14U && IsValidGuestStackAddress(mem, save_addr) &&
          IsValidGuestStackAddress(mem, save_addr + 4U)) {
        ctx.r[rs] = mem.Read<std::uint64_t>(save_addr);
      }
      regs.gpr[ra] = save_addr;
    }
    return (rs >= 14U) ? PrologStepKind::kCalleeSave : PrologStepKind::kSetup;
  }
  if (op == 36U) {  // stw rS, d(rA)
    if (ra != 0U && regs.known[ra]) {
      const auto save_addr =
          static_cast<std::uint32_t>(static_cast<std::int32_t>(regs.gpr[ra]) + simm16);
      if (apply_restores && rs >= 14U && IsValidGuestStackAddress(mem, save_addr)) {
        ctx.r[rs] = static_cast<std::uint64_t>(mem.Read<std::uint32_t>(save_addr));
      }
    }
    return (rs >= 14U) ? PrologStepKind::kCalleeSave : PrologStepKind::kSetup;
  }
  if (op == 37U) {  // stwu rS, d(rA)
    if (rs == 1U && ra == 1U) {
      regs.gpr[1] = frame_sp;
      regs.known[1] = true;
      return PrologStepKind::kSetup;
    }
    if (ra != 0U && regs.known[ra]) {
      const auto save_addr =
          static_cast<std::uint32_t>(static_cast<std::int32_t>(regs.gpr[ra]) + simm16);
      if (apply_restores && rs >= 14U && IsValidGuestStackAddress(mem, save_addr)) {
        ctx.r[rs] = static_cast<std::uint64_t>(mem.Read<std::uint32_t>(save_addr));
      }
      regs.gpr[ra] = save_addr;
    }
    return (rs >= 14U) ? PrologStepKind::kCalleeSave : PrologStepKind::kSetup;
  }
  if (op == 54U) {  // stfd fS, d(rA)
    if (ra != 0U && regs.known[ra]) {
      const auto save_addr =
          static_cast<std::uint32_t>(static_cast<std::int32_t>(regs.gpr[ra]) + simm16);
      if (apply_restores && rs >= 14U && IsValidGuestStackAddress(mem, save_addr) &&
          IsValidGuestStackAddress(mem, save_addr + 4U)) {
        ctx.f[rs] = std::bit_cast<double>(mem.Read<std::uint64_t>(save_addr));
      }
    }
    return (rs >= 14U) ? PrologStepKind::kCalleeSave : PrologStepKind::kSetup;
  }
  if (op == 55U) {  // stfdu fS, d(rA)
    if (ra != 0U && regs.known[ra]) {
      const auto save_addr =
          static_cast<std::uint32_t>(static_cast<std::int32_t>(regs.gpr[ra]) + simm16);
      if (apply_restores && rs >= 14U && IsValidGuestStackAddress(mem, save_addr) &&
          IsValidGuestStackAddress(mem, save_addr + 4U)) {
        ctx.f[rs] = std::bit_cast<double>(mem.Read<std::uint64_t>(save_addr));
      }
      regs.gpr[ra] = save_addr;
    }
    return (rs >= 14U) ? PrologStepKind::kCalleeSave : PrologStepKind::kSetup;
  }

  // Primary-31 ALU / indexed stack update / AltiVec stvx/stvxl.
  if (op == 31U) {
    const std::uint32_t xo = (word >> 1U) & 0x3FFU;
    if (xo == 444U) {  // or rA, rS, rB (mr when rS == rB)
      if (regs.known[rs] && regs.known[rb]) {
        regs.gpr[ra] = regs.gpr[rs] | regs.gpr[rb];
        regs.known[ra] = true;
      } else {
        regs.known[ra] = false;
      }
      return PrologStepKind::kSetup;
    }
    if (xo == 266U) {  // add rD, rA, rB
      if (regs.known[ra] && regs.known[rb]) {
        regs.gpr[rs] = regs.gpr[ra] + regs.gpr[rb];
        regs.known[rs] = true;
      } else {
        regs.known[rs] = false;
      }
      return PrologStepKind::kSetup;
    }
    if (xo == 40U) {  // subf rD, rA, rB (rB - rA)
      if (regs.known[ra] && regs.known[rb]) {
        regs.gpr[rs] = regs.gpr[rb] - regs.gpr[ra];
        regs.known[rs] = true;
      } else {
        regs.known[rs] = false;
      }
      return PrologStepKind::kSetup;
    }
    if ((xo == 181U || xo == 183U) && rs == 1U && ra == 1U) {  // stdux / stwux r1, r1, rB
      regs.gpr[1] = frame_sp;
      regs.known[1] = true;
      return PrologStepKind::kSetup;
    }
    if (xo == 231U || xo == 487U) {  // stvx / stvxl vS, rA, rB
      if ((ra == 0U || regs.known[ra]) && regs.known[rb]) {
        const std::uint32_t ea = (ra == 0U ? 0U : regs.gpr[ra]) + regs.gpr[rb];
        if (apply_restores) {
          RestoreVmxRegFromGuestStack(mem, ea, rs, ctx);
        }
      }
      return IsNonVolatileVmxReg(rs) ? PrologStepKind::kCalleeSave : PrologStepKind::kSetup;
    }
  }

  // Xenon VMX128 stvx128 / stvxl128: primary=4, (w & 0x33) == 0x03, slot in {7, 15}.
  if (op == 4U && (word & 0x033U) == 0x003U) {
    const std::uint32_t slot = (word >> 6U) & 0x1FU;
    if (slot == 7U || slot == 15U) {
      const std::uint32_t vs = ((word >> 21U) & 0x1FU) | ((word << 3U) & 0x60U);
      if ((ra == 0U || regs.known[ra]) && regs.known[rb]) {
        const std::uint32_t ea = (ra == 0U ? 0U : regs.gpr[ra]) + regs.gpr[rb];
        if (apply_restores) {
          RestoreVmxRegFromGuestStack(mem, ea, vs, ctx);
        }
      }
      return IsNonVolatileVmxReg(vs) ? PrologStepKind::kCalleeSave : PrologStepKind::kSetup;
    }
  }

  return PrologStepKind::kUnsupported;
}

void TryRestoreFromMillicodeSaveHelper(const memory::Memory& mem, std::uint32_t helper_addr,
                                       std::uint32_t frame_sp, const PrologRegState& caller_regs,
                                       cpu::ppc::PPCContext& ctx) noexcept {
  if (helper_addr < 0x10000U || (helper_addr & 3U) != 0U ||
      memory::Memory::OverlapsMmioWindow(helper_addr, sizeof(std::uint32_t))) {
    return;
  }

  // Pass 1: Validate that `helper_addr` is a straight-line XDK register-save millicode routine
  // terminating in `blr` with at least one callee-saved register store.
  PrologRegState probe_regs = caller_regs;
  std::uint32_t insn_count = 0U;
  bool found_return = false;
  bool saw_callee_save = false;
  for (std::uint32_t i = 0U; i < k_max_millicode_insns; ++i) {
    const std::uint32_t addr = helper_addr + (i * 4U);
    if (addr < helper_addr || !IsGuestRangeReadable(mem, addr, sizeof(std::uint32_t))) {
      return;
    }
    const auto word = mem.Read<std::uint32_t>(addr);
    const PrologStepKind kind =
        StepPrologOrMillicodeInsn(mem, word, frame_sp, /*apply_restores=*/false, probe_regs, ctx);
    if (kind == PrologStepKind::kReturn) {
      insn_count = i;
      found_return = true;
      break;
    }
    if (kind == PrologStepKind::kUnsupported) {
      return;
    }
    if (kind == PrologStepKind::kCalleeSave) {
      saw_callee_save = true;
    }
  }

  if (!found_return || !saw_callee_save) {
    return;
  }

  // Pass 2: Replay the validated millicode routine to restore saved GPR/FPR/VMX128 registers.
  PrologRegState replay_regs = caller_regs;
  for (std::uint32_t i = 0U; i < insn_count; ++i) {
    const auto word = mem.Read<std::uint32_t>(helper_addr + (i * 4U));
    (void)StepPrologOrMillicodeInsn(mem, word, frame_sp, /*apply_restores=*/true, replay_regs, ctx);
  }
}

void RestoreCalleeSavedRegistersFromProlog(const memory::Memory& mem, const PdataFunction& fn,
                                           std::uint32_t frame_sp, std::uint32_t caller_sp,
                                           cpu::ppc::PPCContext& ctx) noexcept {
  const std::uint32_t max_insns = std::min<std::uint32_t>(fn.prolog_length_insns, 64U);
  PrologRegState regs{};
  regs.gpr[1] = caller_sp;
  regs.known[1] = true;

  for (std::uint32_t i = 0U; i < max_insns; ++i) {
    const std::uint32_t insn_addr = fn.begin_address + (i * 4U);
    if (insn_addr >= fn.end_address ||
        !IsGuestRangeReadable(mem, insn_addr, sizeof(std::uint32_t))) {
      break;
    }
    const auto word = mem.Read<std::uint32_t>(insn_addr);
    const std::uint32_t op = (word >> 26U) & 0x3FU;

    // Recognize `bl` / `bla` calls to XDK millicode save helpers (__savegprlr_*, __savefpr_*,
    // __savevmx_*).
    if (op == 18U && (word & 1U) != 0U) {
      std::uint32_t li = word & 0x03FFFFFCU;
      if ((li & 0x02000000U) != 0U) {
        li |= 0xFC000000U;
      }
      const std::uint32_t target = ((word & 2U) != 0U) ? li : (insn_addr + li);
      TryRestoreFromMillicodeSaveHelper(mem, target, frame_sp, regs, ctx);
      // Millicode helpers preserve r1 and may clobber volatile r11/r12.
      regs.known[11] = false;
      regs.known[12] = false;
      continue;
    }

    (void)StepPrologOrMillicodeInsn(mem, word, frame_sp, /*apply_restores=*/true, regs, ctx);
  }
}

void WriteGuestPpcContextRecord(memory::Memory& mem, std::uint32_t dst_ptr,
                                const cpu::ppc::PPCContext& ctx, std::uint32_t pc) {
  // Xbox 360 PPC CONTEXT layout: flags (+0x00), msr (+0x04), iar (+0x08), lr (+0x0C),
  // ctr (+0x10), cr (+0x14), xer (+0x18), gpr[0..31] (+0x20, 8 B each), fpscr (+0x120, 8 B),
  // fpr[0..31] (+0x128, 8 B each -> total 0x228 B).
  mem.Write<std::uint32_t>(dst_ptr + 0x00U, 0x00000007U);
  mem.Write<std::uint32_t>(dst_ptr + 0x08U, pc);
  mem.Write<std::uint32_t>(dst_ptr + 0x0CU, static_cast<std::uint32_t>(ctx.lr));
  mem.Write<std::uint32_t>(dst_ptr + 0x10U, static_cast<std::uint32_t>(ctx.ctr));
  std::uint32_t cr_packed = 0U;
  for (std::uint32_t i = 0U; i < cpu::ppc::num_cr_fields; ++i) {
    cr_packed |= (ctx.cr_fields[i] & cpu::ppc::cr_field_mask) << ((7U - i) * 4U);
  }
  const std::uint32_t xer_packed =
      (ctx.xer_so != 0U ? cpu::ppc::xer_so_bit : 0U) |
      (ctx.xer_ov != 0U ? cpu::ppc::xer_ov_bit : 0U) |
      (ctx.xer_ca != 0U ? cpu::ppc::xer_ca_bit : 0U) |
      (static_cast<std::uint32_t>(ctx.xer_byte_count) & cpu::ppc::xer_byte_count_mask);
  mem.Write<std::uint32_t>(dst_ptr + 0x14U, cr_packed);
  mem.Write<std::uint32_t>(dst_ptr + 0x18U, xer_packed);
  for (std::uint32_t i = 0U; i < 32U; ++i) {
    mem.Write<std::uint64_t>(dst_ptr + 0x20U + (i * 8U), ctx.r[i]);
  }
  mem.Write<std::uint64_t>(dst_ptr + 0x120U, static_cast<std::uint64_t>(ctx.fpscr));
  for (std::uint32_t i = 0U; i < 32U; ++i) {
    mem.Write<std::uint64_t>(dst_ptr + 0x128U + (i * 8U), std::bit_cast<std::uint64_t>(ctx.f[i]));
  }
}

[[nodiscard]] std::uint32_t InvokeGuestSehCallback(KernelState& ks,
                                                   const cpu::ppc::PPCContext& caller_ctx,
                                                   std::uint32_t target_addr, std::uint32_t arg0,
                                                   std::uint32_t arg1, std::uint32_t arg2,
                                                   std::uint32_t arg3,
                                                   std::uint32_t default_result) {
  if (XThread* cur = XThread::GetCurrentThread();
      cur != nullptr && ks.a64_backend() != nullptr && ks.a64_backend()->IsInitialized()) {
    return static_cast<std::uint32_t>(
        cur->ExecuteGuestCallback(target_addr, arg0, arg1, arg2, arg3));
  }

  if (ks.a64_backend() != nullptr && ks.a64_backend()->IsInitialized()) {
    const std::uint32_t cb_stack = ks.AllocateKernelMemory(0x4000U, 16U);
    if (cb_stack != 0U) {
      cpu::ppc::PPCContext cb_ctx{};
      cb_ctx.r[1] = static_cast<std::uint64_t>((cb_stack + 0x3F80U) & ~0xFU);
      cb_ctx.r[3] = arg0;
      cb_ctx.r[4] = arg1;
      cb_ctx.r[5] = arg2;
      cb_ctx.r[6] = arg3;
      cb_ctx.r[13] = caller_ctx.r[13];
      cb_ctx.lr = 0ULL;
      cb_ctx.virtual_membase = ks.memory()->virtual_membase();
      cb_ctx.physical_membase = ks.memory()->physical_ram_backing_rw();
      cb_ctx.dirty_table_base = ks.memory()->dirty_table_base();
      cb_ctx.kernel_state = &ks;
      cpu::ppc::PPCFPSCR::InitHost(cb_ctx.fpscr);
      cpu::a64::GuestFaultRecord fault{};
      const bool ok = ks.a64_backend()->ExecuteGuarded(&cb_ctx, target_addr, &fault);
      ks.FreeKernelMemory(cb_stack);
      return ok ? static_cast<std::uint32_t>(cb_ctx.r[3]) : default_result;
    }
  }

  // Fallback for direct HLE thunk handlers in unit tests without an active A64Backend.
  if (ks.hle_dispatcher().IsThunkAddress(target_addr) && ks.memory() != nullptr &&
      ks.memory()->IsInitialized()) {
    const auto w0 = ks.memory()->Read<std::uint32_t>(target_addr);
    if ((w0 & 0xFFFF0000U) == 0x38000000U) {
      const std::uint32_t hle_id = w0 & 0xFFFFU;
      cpu::ppc::PPCContext cb_ctx{};
      cb_ctx.r[1] = caller_ctx.r[1];
      cb_ctx.r[3] = arg0;
      cb_ctx.r[4] = arg1;
      cb_ctx.r[5] = arg2;
      cb_ctx.r[6] = arg3;
      cb_ctx.r[13] = caller_ctx.r[13];
      cb_ctx.virtual_membase = ks.memory()->virtual_membase();
      ks.hle_dispatcher().DispatchExternCall(
          &cb_ctx, HleThunkDispatcher::hle_extern_id_base | static_cast<std::uint64_t>(hle_id));
      return static_cast<std::uint32_t>(cb_ctx.r[3]);
    }
  }
  return default_result;
}

struct ScopedKernelAlloc {
  KernelState* ks = nullptr;
  std::uint32_t addr = 0U;

  ScopedKernelAlloc(KernelState* k, std::size_t bytes, std::size_t align = 16U)
      : ks(k), addr((k != nullptr && bytes > 0U) ? k->AllocateKernelMemory(bytes, align) : 0U) {}
  ~ScopedKernelAlloc() {
    if (ks != nullptr && addr != 0U) {
      ks->FreeKernelMemory(addr);
    }
  }

  ScopedKernelAlloc(const ScopedKernelAlloc&) = delete;
  ScopedKernelAlloc& operator=(const ScopedKernelAlloc&) = delete;
};

void PopulateFrameDispatchStructs(memory::Memory& mem, const PdataFunction& fn,
                                  const XexModule* owning_mod, const cpu::ppc::PPCContext& ctx,
                                  std::uint32_t control_pc, std::uint32_t frame_sp,
                                  std::uint32_t handler_data, std::uint32_t guest_ctx_ptr,
                                  std::uint32_t rt_fn_ptr, std::uint32_t disp_ctx_ptr) {
  if (guest_ctx_ptr != 0U) {
    WriteGuestPpcContextRecord(mem, guest_ctx_ptr, ctx, control_pc);
  }
  if (rt_fn_ptr != 0U) {
    mem.Write<std::uint32_t>(rt_fn_ptr + 0x00U, fn.begin_address);
    const std::uint32_t packed_meta = (static_cast<std::uint32_t>(fn.prolog_length_insns) & 0xFFU) |
                                      ((fn.function_length_insns & 0x3FFFFFU) << 8U) |
                                      (fn.is_32bit ? (1U << 30U) : 0U) |
                                      (fn.has_exception_handler ? (1U << 31U) : 0U);
    mem.Write<std::uint32_t>(rt_fn_ptr + 0x04U, packed_meta);
  }
  if (disp_ctx_ptr != 0U) {
    mem.Write<std::uint32_t>(disp_ctx_ptr + 0x00U, control_pc);
    mem.Write<std::uint32_t>(disp_ctx_ptr + 0x04U, rt_fn_ptr);
    mem.Write<std::uint32_t>(disp_ctx_ptr + 0x08U, frame_sp);
    mem.Write<std::uint32_t>(disp_ctx_ptr + 0x0CU, guest_ctx_ptr);
    mem.Write<std::uint32_t>(disp_ctx_ptr + 0x10U, handler_data);
    mem.Write<std::uint32_t>(disp_ctx_ptr + 0x14U,
                             (owning_mod != nullptr) ? owning_mod->base_address() : 0U);
  }
}

void PerformRtlUnwind(KernelState& ks, cpu::ppc::PPCContext& ctx, std::uint32_t target_frame,
                      std::uint32_t target_ip, std::uint32_t supplied_exc_ptr,
                      std::uint64_t return_value) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    ctx.r[3] = return_value;
    if (target_frame != 0U) {
      ctx.r[1] = static_cast<std::uint64_t>(target_frame);
    }
    if (target_ip != 0U) {
      ctx.lr = static_cast<std::uint64_t>(target_ip);
      ctx.dynamic_blr_target_pc = target_ip & ~3U;
    }
    return;
  }

  ScopedActiveUnwindContext unwind_guard(target_frame, target_ip);

  // Allocate temporary guest structures for SEH handler callbacks.
  ScopedKernelAlloc synth_exc_alloc(&ks,
                                    (supplied_exc_ptr == 0U) ? k_guest_exception_record_bytes : 0U);
  ScopedKernelAlloc guest_ctx_alloc(&ks, k_guest_ppc_context_bytes);
  ScopedKernelAlloc disp_ctx_alloc(&ks, k_guest_dispatcher_context_bytes);
  ScopedKernelAlloc rt_fn_alloc(&ks, 8U, 4U);

  const std::uint32_t exc_rec_ptr =
      (supplied_exc_ptr != 0U) ? supplied_exc_ptr : synth_exc_alloc.addr;
  std::uint32_t base_exc_flags = k_exception_unwinding;
  if (target_frame == 0U) {
    base_exc_flags |= k_exception_exit_unwind;
  }

  if (exc_rec_ptr != 0U && IsGuestRangeWritable(*mem, exc_rec_ptr, 0x14U)) {
    if (supplied_exc_ptr == 0U) {
      mem->Write<std::uint32_t>(exc_rec_ptr + 0x00U, k_status_unwind);
      mem->Write<std::uint32_t>(exc_rec_ptr + 0x04U, base_exc_flags);
      mem->Write<std::uint32_t>(exc_rec_ptr + 0x08U, 0U);
      mem->Write<std::uint32_t>(exc_rec_ptr + 0x0CU, static_cast<std::uint32_t>(ctx.lr));
      mem->Write<std::uint32_t>(exc_rec_ptr + 0x10U, 0U);
    } else {
      const auto prev_flags = mem->Read<std::uint32_t>(exc_rec_ptr + 0x04U);
      base_exc_flags |= prev_flags;
      mem->Write<std::uint32_t>(exc_rec_ptr + 0x04U, base_exc_flags);
    }
  }

  auto frame_sp = static_cast<std::uint32_t>(ctx.r[1]);
  auto control_pc = static_cast<std::uint32_t>(ctx.lr);
  std::uint32_t frames_unwound = 0U;

  while (frames_unwound < k_max_unwind_frames && IsValidGuestStackAddress(*mem, frame_sp)) {
    if (target_frame != 0U && frame_sp >= target_frame) {
      break;
    }

    const auto caller_sp = mem->Read<std::uint32_t>(frame_sp);
    if (caller_sp <= frame_sp || (caller_sp - frame_sp) > k_max_single_frame_bytes ||
        !IsValidGuestStackAddress(*mem, caller_sp)) {
      break;
    }

    const std::uint32_t saved_lr = ReadSavedLrFromGuestFrame(ks, *mem, caller_sp);
    const XexModule* owning_mod = nullptr;
    const PdataFunction* fn =
        (control_pc != 0U) ? FindPdataEntry(ks, control_pc, &owning_mod) : nullptr;

    if (fn != nullptr && fn->has_exception_handler && fn->begin_address >= 8U &&
        IsGuestRangeReadable(*mem, fn->begin_address - 8U, 8U)) {
      const auto handler_addr = mem->Read<std::uint32_t>(fn->begin_address - 8U);
      const auto handler_data = mem->Read<std::uint32_t>(fn->begin_address - 4U);
      if (handler_addr != 0U && IsValidGuestCodeAddress(ks, *mem, handler_addr)) {
        const bool is_target = (target_frame != 0U && caller_sp >= target_frame);
        if (exc_rec_ptr != 0U && IsGuestRangeWritable(*mem, exc_rec_ptr + 0x04U, 4U)) {
          mem->Write<std::uint32_t>(
              exc_rec_ptr + 0x04U,
              is_target ? (base_exc_flags | k_exception_target_unwind) : base_exc_flags);
        }
        PopulateFrameDispatchStructs(*mem, *fn, owning_mod, ctx, control_pc, frame_sp, handler_data,
                                     guest_ctx_alloc.addr, rt_fn_alloc.addr, disp_ctx_alloc.addr);
        (void)InvokeGuestSehCallback(ks, ctx, handler_addr, exc_rec_ptr, frame_sp,
                                     guest_ctx_alloc.addr, disp_ctx_alloc.addr,
                                     k_exception_continue_search);
      }
    }

    if (fn != nullptr) {
      RestoreCalleeSavedRegistersFromProlog(*mem, *fn, frame_sp, caller_sp, ctx);
    }

    frame_sp = caller_sp;
    if (saved_lr != 0U) {
      control_pc = saved_lr;
    }
    ++frames_unwound;
  }

  // Run inner __finally termination handlers belonging to the target frame itself (without
  // popping the target frame's prolog) when unwinding to an intra-frame __except JumpTarget.
  if (target_frame != 0U && frame_sp == target_frame && target_ip != 0U && control_pc != 0U &&
      control_pc != target_ip) {
    const XexModule* owning_mod = nullptr;
    const PdataFunction* fn = FindPdataEntry(ks, control_pc, &owning_mod);
    if (fn != nullptr && fn->has_exception_handler && fn->begin_address >= 8U &&
        IsGuestRangeReadable(*mem, fn->begin_address - 8U, 8U)) {
      const auto handler_addr = mem->Read<std::uint32_t>(fn->begin_address - 8U);
      const auto handler_data = mem->Read<std::uint32_t>(fn->begin_address - 4U);
      if (handler_addr != 0U && IsValidGuestCodeAddress(ks, *mem, handler_addr)) {
        if (exc_rec_ptr != 0U && IsGuestRangeWritable(*mem, exc_rec_ptr + 0x04U, 4U)) {
          mem->Write<std::uint32_t>(exc_rec_ptr + 0x04U,
                                    base_exc_flags | k_exception_target_unwind);
        }
        PopulateFrameDispatchStructs(*mem, *fn, owning_mod, ctx, control_pc, frame_sp, handler_data,
                                     guest_ctx_alloc.addr, rt_fn_alloc.addr, disp_ctx_alloc.addr);
        (void)InvokeGuestSehCallback(ks, ctx, handler_addr, exc_rec_ptr, frame_sp,
                                     guest_ctx_alloc.addr, disp_ctx_alloc.addr,
                                     k_exception_continue_search);
      }
    }
  }

  // Restore target stack pointer, return value (r3), and resume PC (LR -> thunk `blr`).
  if (target_frame != 0U) {
    ctx.r[1] = static_cast<std::uint64_t>(target_frame);
  } else if (frames_unwound > 0U && frame_sp != 0U) {
    ctx.r[1] = static_cast<std::uint64_t>(frame_sp);
  }

  bool redirected_lr = false;
  if (target_ip != 0U) {
    ctx.lr = static_cast<std::uint64_t>(target_ip);
    redirected_lr = true;
  } else if (frames_unwound > 0U && control_pc != 0U) {
    ctx.lr = static_cast<std::uint64_t>(control_pc);
    redirected_lr = true;
  }
  // `[S6-CPU-01]`: Publish unwound resume PC into `dynamic_blr_target_pc` so `EmitLinkedCall`
  // unwinds intervening Darwin frames cleanly back to `target_frame`/`target_ip` instead of
  // returning straight into the `bl RtlUnwind` callsite.
  if (redirected_lr) {
    ctx.dynamic_blr_target_pc = static_cast<std::uint32_t>(ctx.lr) & ~3U;
  }

  ctx.r[3] = return_value;
}

}  // namespace

void RtlCaptureContext(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_ctx_ptr = ArgGuestAddr(ctx, 0U);
  if (mem != nullptr && mem->IsInitialized() && out_ctx_ptr != 0U &&
      IsGuestRangeWritable(*mem, out_ctx_ptr, k_guest_ppc_context_bytes)) {
    WriteGuestPpcContextRecord(*mem, out_ctx_ptr, ctx, static_cast<std::uint32_t>(ctx.lr));
  }
  ReturnU32(ctx, 0U);
}

void RtlRaiseException(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t record_ptr = ArgGuestAddr(ctx, 0U);
  std::uint32_t code = 0U;
  if (mem != nullptr && mem->IsInitialized() && record_ptr != 0U &&
      IsGuestRangeMapped(*mem, record_ptr, 4U)) {
    code = mem->Read<std::uint32_t>(record_ptr);
  }

  // Authentic Xbox 360 / MSVC SetThreadName debugger notification exception (MS_VC_EXCEPTION).
  // Retail titles raise 0x406D1388 inside __try/__except(EXCEPTION_EXECUTE_HANDLER) with
  // THREADNAME_INFO { dwType=0x1000, szName, dwThreadID, dwFlags } in ExceptionInformation[0..3].
  // Apply the thread name cleanly and return without terminating the thread.
  constexpr std::uint32_t k_ms_vc_exception_set_thread_name = 0x406D1388U;
  if (code == k_ms_vc_exception_set_thread_name) {
    if (mem != nullptr && mem->IsInitialized() && record_ptr != 0U &&
        IsGuestRangeMapped(*mem, record_ptr, 0x20U)) {
      const auto num_params = mem->Read<std::uint32_t>(record_ptr + 0x10U);
      const auto info_type = mem->Read<std::uint32_t>(record_ptr + 0x14U);
      if (num_params >= 3U && info_type == 0x1000U) {
        const auto name_ptr = mem->Read<std::uint32_t>(record_ptr + 0x18U);
        const auto target_tid = mem->Read<std::uint32_t>(record_ptr + 0x1CU);
        if (name_ptr != 0U && IsGuestRangeMapped(*mem, name_ptr, 1U)) {
          const std::string thread_name = ReadGuestString(*mem, name_ptr, 128U);
          if (!thread_name.empty()) {
            if (target_tid == 0xFFFFFFFFU) {
              if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
                cur->set_name(thread_name);
              }
            } else if (ObjectRef<XThread> target = ks.GetThreadById(target_tid); target) {
              target->set_name(thread_name);
            }
          }
        }
      }
    }
    ReturnU32(ctx, 0U);
    return;
  }

  XELLO_LOG_WARN(base::LogCategory::kKernel, "Guest RtlRaiseException(code=0x{:08X})", code);

  if (mem == nullptr || !mem->IsInitialized() || record_ptr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }

  ScopedActiveExceptionDispatch dispatch_guard(&ctx);

  // Walk .pdata frames to dispatch SEH / C++ exception handlers before giving up.
  ScopedKernelAlloc guest_ctx_alloc(&ks, k_guest_ppc_context_bytes);
  ScopedKernelAlloc disp_ctx_alloc(&ks, k_guest_dispatcher_context_bytes);
  ScopedKernelAlloc rt_fn_alloc(&ks, 8U, 4U);

  auto frame_sp = static_cast<std::uint32_t>(ctx.r[1]);
  auto control_pc = static_cast<std::uint32_t>(ctx.lr);
  std::uint32_t frames_walked = 0U;
  bool handled = false;

  while (frames_walked < k_max_unwind_frames && IsValidGuestStackAddress(*mem, frame_sp)) {
    const XexModule* owning_mod = nullptr;
    const PdataFunction* fn =
        (control_pc != 0U) ? FindPdataEntry(ks, control_pc, &owning_mod) : nullptr;
    if (fn != nullptr && fn->has_exception_handler && fn->begin_address >= 8U &&
        IsGuestRangeReadable(*mem, fn->begin_address - 8U, 8U)) {
      const auto handler_addr = mem->Read<std::uint32_t>(fn->begin_address - 8U);
      const auto handler_data = mem->Read<std::uint32_t>(fn->begin_address - 4U);
      if (handler_addr != 0U && IsValidGuestCodeAddress(ks, *mem, handler_addr)) {
        PopulateFrameDispatchStructs(*mem, *fn, owning_mod, ctx, control_pc, frame_sp, handler_data,
                                     guest_ctx_alloc.addr, rt_fn_alloc.addr, disp_ctx_alloc.addr);
        const std::uint32_t disp_res = InvokeGuestSehCallback(
            ks, ctx, handler_addr, record_ptr, frame_sp, guest_ctx_alloc.addr, disp_ctx_alloc.addr,
            k_exception_continue_search);
        if (dispatch_guard.state.unwound_to_handler) {
          // CSpecificHandler already performed RtlUnwind onto `ctx` (r1, lr,
          // dynamic_blr_target_pc, r3, and restored callee-saved registers).
          return;
        }
        if (disp_res == k_exception_continue_execution) {
          handled = true;
          break;
        }
      }
    }

    const auto caller_sp = mem->Read<std::uint32_t>(frame_sp);
    if (caller_sp <= frame_sp || (caller_sp - frame_sp) > k_max_single_frame_bytes ||
        !IsValidGuestStackAddress(*mem, caller_sp)) {
      break;
    }
    const std::uint32_t saved_lr = ReadSavedLrFromGuestFrame(ks, *mem, caller_sp);
    frame_sp = caller_sp;
    if (saved_lr != 0U) {
      control_pc = saved_lr;
    }
    ++frames_walked;
  }

  if (!handled) {
    if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr && frames_walked > 0U) {
      cur->Terminate(code);
    }
  }
  ReturnU32(ctx, 0U);
}

void RtlUnwind(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t target_frame = ArgGuestAddr(ctx, 0U);
  const std::uint32_t target_ip = ArgGuestAddr(ctx, 1U);
  const std::uint32_t supplied_exc_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint64_t return_value = ArgU64(ctx, 3U);
  PerformRtlUnwind(ks, ctx, target_frame, target_ip, supplied_exc_ptr, return_value);
}

void CSpecificHandler(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  // Xbox 360 __C_specific_handler(ExceptionRecord, EstablisherFrame, ContextRecord,
  //                               DispatcherContext) -> EXCEPTION_DISPOSITION.
  // DispatcherContext->HandlerData points to big-endian C_SCOPE_TABLE:
  //   uint32_t Count;
  //   struct ScopeRecord { uint32_t BeginAddress, EndAddress, HandlerAddress, JumpTarget; }[Count];
  memory::Memory* mem = ks.memory();
  const std::uint32_t exc_rec_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t establisher_frame = ArgGuestAddr(ctx, 1U);
  const std::uint32_t guest_ctx_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t disp_ctx_ptr = ArgGuestAddr(ctx, 3U);

  if (mem == nullptr || !mem->IsInitialized() || exc_rec_ptr == 0U || disp_ctx_ptr == 0U ||
      !IsGuestRangeReadable(*mem, exc_rec_ptr, 8U) ||
      !IsGuestRangeReadable(*mem, disp_ctx_ptr, 0x14U)) {
    ReturnU32(ctx, k_exception_continue_search);
    return;
  }

  const auto exc_code = mem->Read<std::uint32_t>(exc_rec_ptr + 0x00U);
  const auto exc_flags = mem->Read<std::uint32_t>(exc_rec_ptr + 0x04U);
  const auto control_pc = mem->Read<std::uint32_t>(disp_ctx_ptr + 0x00U);
  const auto scope_table_ptr = mem->Read<std::uint32_t>(disp_ctx_ptr + 0x10U);

  if (scope_table_ptr == 0U || !IsGuestRangeReadable(*mem, scope_table_ptr, 4U)) {
    ReturnU32(ctx, k_exception_continue_search);
    return;
  }

  const auto scope_count = mem->Read<std::uint32_t>(scope_table_ptr);
  if (scope_count == 0U || scope_count > k_max_scope_records) {
    ReturnU32(ctx, k_exception_continue_search);
    return;
  }
  const std::uint32_t records_bytes = scope_count * 16U;
  if (!IsGuestRangeReadable(*mem, scope_table_ptr + 4U, records_bytes)) {
    ReturnU32(ctx, k_exception_continue_search);
    return;
  }

  const bool is_unwinding = (exc_flags & k_exception_unwind_mask) != 0U;

  if (!is_unwinding) {
    // Phase 1: Exception search — match [BeginAddress, EndAddress) with JumpTarget != 0.
    ScopedKernelAlloc exc_ptrs_alloc(&ks, 8U, 4U);
    if (exc_ptrs_alloc.addr != 0U) {
      mem->Write<std::uint32_t>(exc_ptrs_alloc.addr + 0x00U, exc_rec_ptr);
      mem->Write<std::uint32_t>(exc_ptrs_alloc.addr + 0x04U, guest_ctx_ptr);
    }

    for (std::uint32_t i = 0U; i < scope_count; ++i) {
      const std::uint32_t rec_va = scope_table_ptr + 4U + (i * 16U);
      const auto begin_addr = mem->Read<std::uint32_t>(rec_va + 0x00U);
      const auto end_addr = mem->Read<std::uint32_t>(rec_va + 0x04U);
      const auto handler_addr = mem->Read<std::uint32_t>(rec_va + 0x08U);
      const auto jump_target = mem->Read<std::uint32_t>(rec_va + 0x0CU);

      if (jump_target == 0U || control_pc < begin_addr || control_pc >= end_addr) {
        continue;
      }

      std::int32_t disposition = 0;  // EXCEPTION_CONTINUE_SEARCH
      if (handler_addr == k_exception_execute_handler) {
        disposition = 1;  // EXCEPTION_EXECUTE_HANDLER
      } else if (handler_addr != 0U && IsValidGuestCodeAddress(ks, *mem, handler_addr)) {
        const std::uint32_t filter_ret = InvokeGuestSehCallback(
            ks, ctx, handler_addr, exc_ptrs_alloc.addr, establisher_frame, 0U, 0U, 0U);
        disposition = static_cast<std::int32_t>(filter_ret);
      }

      if (disposition < 0) {
        // EXCEPTION_CONTINUE_EXECUTION (-1): resume execution at faulting point.
        ReturnU32(ctx, k_exception_continue_execution);
        return;
      }
      if (disposition > 0) {
        // EXCEPTION_EXECUTE_HANDLER (> 0): unwind stack to EstablisherFrame and jump to
        // JumpTarget with ExceptionCode in r3.
        if (ActiveExceptionDispatch* active = g_active_exception_dispatch;
            active != nullptr && active->live_ctx != nullptr) {
          PerformRtlUnwind(ks, *active->live_ctx, establisher_frame, jump_target, exc_rec_ptr,
                           static_cast<std::uint64_t>(exc_code));
          active->unwound_to_handler = true;
          ReturnU32(ctx, k_exception_continue_execution);
          return;
        }
        PerformRtlUnwind(ks, ctx, establisher_frame, jump_target, exc_rec_ptr,
                         static_cast<std::uint64_t>(exc_code));
        return;
      }
    }
    ReturnU32(ctx, k_exception_continue_search);
    return;
  }

  // Phase 2: Unwind — invoke matching __finally termination funclets (JumpTarget == 0).
  const ActiveUnwindContext* active_unwind = g_active_unwind_context;
  const bool is_target_frame_unwind =
      (active_unwind != nullptr && active_unwind->target_frame == establisher_frame &&
       active_unwind->target_ip != 0U);

  for (std::uint32_t i = 0U; i < scope_count; ++i) {
    const std::uint32_t rec_va = scope_table_ptr + 4U + (i * 16U);
    const auto begin_addr = mem->Read<std::uint32_t>(rec_va + 0x00U);
    const auto end_addr = mem->Read<std::uint32_t>(rec_va + 0x04U);
    const auto handler_addr = mem->Read<std::uint32_t>(rec_va + 0x08U);
    const auto jump_target = mem->Read<std::uint32_t>(rec_va + 0x0CU);

    if (jump_target != 0U || control_pc < begin_addr || control_pc >= end_addr) {
      continue;
    }
    // When unwinding within the target frame to an intra-frame __except JumpTarget, stop/skip
    // any outer __finally scope that encloses JumpTarget itself.
    if (is_target_frame_unwind && active_unwind->target_ip >= begin_addr &&
        active_unwind->target_ip < end_addr) {
      continue;
    }
    if (handler_addr != 0U && handler_addr != k_exception_execute_handler &&
        IsValidGuestCodeAddress(ks, *mem, handler_addr)) {
      (void)InvokeGuestSehCallback(ks, ctx, handler_addr, /*arg0=*/1U, establisher_frame, 0U, 0U,
                                   0U);
    }
  }

  ReturnU32(ctx, k_exception_continue_search);
}

}  // namespace xello::kernel::xboxkrnl
