// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/clock.h"
#include "xello/cpu/a64/detail/a64_lowerer_mem.h"
#include "xello/memory/dirty_tracker.h"
#include "xello/memory/mmio.h"

#include <cstdint>

namespace xello::cpu::a64 {

extern "C" std::uint64_t XelloA64LoadClockHelper() noexcept {
  return base::QueryGuestTickCount();
}

void A64LowererBase::EmitTranslateEaToX17(const Xbyak_aarch64::WReg& ea_w, hir::MemFlags flags) {
  using namespace Xbyak_aarch64;
  CodeGenerator& cg = Asm();
  // Always zero-extend 32-bit guest EA into 64-bit x17.
  if (ea_w.getIdx() != reg_idx_scratch1) {
    cg.mov(cg.w17, ea_w);
  } else {
    cg.mov(cg.w17, cg.w17);
  }

  // Elide branchless 0xE0000000 +0x1000 prefix whenever HIR proved ea < 0xE0000000.
  if (hir::HasMemFlag(flags, hir::MemFlags::kKnownVirtualLow) ||
      hir::HasMemFlag(flags, hir::MemFlags::kKnownPhysicalDirect)) {
    return;
  }

  // Verified 64-bit branchless 0xE0000000 (+0x1000) translation:
  //   top 3 bits == 7 iff ea in [0xE0000000, 0xFFFFFFFF].
  //   64-bit add #0x1000 prevents 0xFFFFF000 wrap-to-zero (lands cleanly in 16 KiB guard tail).
  cg.lsr(cg.w16, cg.w17, 29U);
  cg.cmp(cg.w16, 7U);
  cg.add(cg.x16, cg.x17, 1U, 12U);
  cg.csel(cg.x17, cg.x16, cg.x17, EQ);
}

void A64LowererBase::EmitDirtyMarkAfterStore(const Xbyak_aarch64::WReg& /*ea_w*/,
                                             hir::MemFlags flags, std::uint32_t access_bytes,
                                             bool single_page_guaranteed) {
  using namespace Xbyak_aarch64;
  CodeGenerator& cg = Asm();

  // Elide dirty marking completely when HIR statically proved ea < 0xA0000000.
  if (hir::HasMemFlag(flags, hir::MemFlags::kKnownVirtualLow)) {
    return;
  }

  const bool multi_page = !single_page_guaranteed && (access_bytes > 1U);
  const bool need_guard = !hir::HasMemFlag(flags, hir::MemFlags::kKnownPhysicalDirect);

  std::size_t skip_br_idx = 0U;
  if (need_guard) {
    if (multi_page) {
      EmitAddImmSafe(cg.x16, cg.x17, static_cast<std::int64_t>(access_bytes - 1U));
      cg.lsr(cg.x16, cg.x16, 29U);
    } else {
      cg.lsr(cg.x16, cg.x17, 29U);
    }
    cg.cmp(cg.x16, 5U);
    skip_br_idx = cg.getSize() / sizeof(std::uint32_t);
    cg.dd(0U);
  }

  // Strict store-before-dirty with release ordering (C-6): STLRB WZR, [x16] guarantees the
  // preceding guest STR / DC ZVA / LSE store is globally visible before GPU SWPALB can observe
  // dirty == 0 and flip the byte back to 1.
  cg.ubfx(cg.x16, cg.x17, 12U, 17U);
  cg.add(cg.x16, cg.x22, cg.x16);
  cg.stlrb(cg.wzr, ptr(cg.x16));
  if (multi_page) {
    EmitAddImmSafe(cg.x16, cg.x17, static_cast<std::int64_t>(access_bytes - 1U));
    cg.ubfx(cg.x16, cg.x16, 12U, 17U);
    cg.add(cg.x16, cg.x22, cg.x16);
    cg.stlrb(cg.wzr, ptr(cg.x16));
  }

  if (need_guard) {
    const std::size_t after_pos = cg.getSize() / sizeof(std::uint32_t);
    cg.rewrite(skip_br_idx,
               0x54000000U |
                   ((static_cast<std::uint32_t>(after_pos - skip_br_idx) & 0x7FFFFU) << 5U) |
                   static_cast<std::uint32_t>(LO));
  }
}

template void A64HirInstructionLowerer<Tier1RelocPolicy>::EmitBeginLseInFlight(
    const Xbyak_aarch64::XReg&);
template void A64HirInstructionLowerer<Tier1RelocPolicy>::EmitEndLseInFlight(
    const Xbyak_aarch64::XReg&, bool);
template bool A64HirInstructionLowerer<Tier1RelocPolicy>::EmitMemInstr(const hir::HIRInstr*);

}  // namespace xello::cpu::a64
