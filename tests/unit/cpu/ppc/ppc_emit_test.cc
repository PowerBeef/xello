// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/hir/hir_module.h"
#include "xello/cpu/hir/hir_opcodes.h"
#include "xello/cpu/hir/hir_types.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/cpu/ppc/ppc_decoder.h"
#include "xello/cpu/ppc/ppc_frontend.h"
#include "xello/cpu/ppc/ppc_opcode.h"
#include "xello/kernel/xex_module.h"
#include "xello/memory/memory.h"
#include "xello/vfs/virtual_file_system.h"

#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

namespace xello::cpu::ppc {
namespace {

constexpr std::uint32_t k_nop = 0x60000000U;
constexpr std::uint32_t k_blr = 0x4E800020U;
constexpr std::uint32_t k_bctr = 0x4E800420U;
constexpr std::uint32_t k_bctrl = 0x4E800421U;

constexpr std::uint32_t EncD(std::uint32_t op, std::uint32_t rt, std::uint32_t ra,
                             std::int32_t imm) noexcept {
  return (op << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(imm) & 0xFFFFU);
}

constexpr std::uint32_t EncX(std::uint32_t op, std::uint32_t rt, std::uint32_t ra, std::uint32_t rb,
                             std::uint32_t xo, bool rc = false) noexcept {
  return (op << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | ((rb & 0x1FU) << 11U) |
         ((xo & 0x3FFU) << 1U) | (rc ? 1U : 0U);
}

constexpr std::uint32_t EncA(std::uint32_t op, std::uint32_t frt, std::uint32_t fra,
                             std::uint32_t frb, std::uint32_t frc, std::uint32_t xo,
                             bool rc = false) noexcept {
  return (op << 26U) | ((frt & 0x1FU) << 21U) | ((fra & 0x1FU) << 16U) | ((frb & 0x1FU) << 11U) |
         ((frc & 0x1FU) << 6U) | ((xo & 0x1FU) << 1U) | (rc ? 1U : 0U);
}

constexpr std::uint32_t EncB(std::int32_t rel_bytes, bool aa = false, bool lk = false) noexcept {
  return (18U << 26U) | (static_cast<std::uint32_t>(rel_bytes) & 0x03FFFFFCU) | (aa ? 2U : 0U) |
         (lk ? 1U : 0U);
}

constexpr std::uint32_t EncBc(std::uint32_t bo, std::uint32_t bi, std::int32_t rel_bytes,
                              bool aa = false, bool lk = false) noexcept {
  return (16U << 26U) | ((bo & 0x1FU) << 21U) | ((bi & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(rel_bytes) & 0xFFFCU) | (aa ? 2U : 0U) | (lk ? 1U : 0U);
}

constexpr std::uint32_t EncBclr(std::uint32_t bo, std::uint32_t bi, bool lk = false) noexcept {
  return (19U << 26U) | ((bo & 0x1FU) << 21U) | ((bi & 0x1FU) << 16U) | (16U << 1U) |
         (lk ? 1U : 0U);
}

constexpr std::uint32_t EncBcctr(std::uint32_t bo, std::uint32_t bi, bool lk = false) noexcept {
  return (19U << 26U) | ((bo & 0x1FU) << 21U) | ((bi & 0x1FU) << 16U) | (528U << 1U) |
         (lk ? 1U : 0U);
}

constexpr std::uint32_t EncSpr(std::uint32_t reg, std::uint32_t spr, bool is_mt,
                               std::uint32_t xo) noexcept {
  const std::uint32_t lo5 = spr & 0x1FU;
  const std::uint32_t hi5 = (spr >> 5U) & 0x1FU;
  (void)is_mt;
  return (31U << 26U) | ((reg & 0x1FU) << 21U) | (lo5 << 16U) | (hi5 << 11U) |
         ((xo & 0x3FFU) << 1U);
}

constexpr std::uint32_t EncVd128(std::uint32_t vd) noexcept {
  return ((vd & 0x1FU) << 21U) | ((vd & 0x60U) >> 3U);
}

constexpr std::uint32_t EncVa128(std::uint32_t va) noexcept {
  return ((va & 0x1FU) << 16U) | (va & 0x20U) | ((va & 0x40U) << 4U);
}

constexpr std::uint32_t EncVb128(std::uint32_t vb) noexcept {
  return ((vb & 0x1FU) << 11U) | ((vb & 0x60U) >> 5U);
}

constexpr std::uint32_t EncVx128(std::uint32_t op, std::uint32_t vd, std::uint32_t va,
                                 std::uint32_t vb, std::uint32_t xop) noexcept {
  return (op << 26U) | EncVd128(vd) | EncVa128(va) | EncVb128(vb) | (xop & 0x3D0U);
}

constexpr std::uint32_t EncVx128Ls(std::uint32_t vd, std::uint32_t ra, std::uint32_t rb,
                                   std::uint32_t xop) noexcept {
  return (4U << 26U) | EncVd128(vd) | ((ra & 0x1FU) << 16U) | ((rb & 0x1FU) << 11U) |
         (xop & 0x7F3U);
}

constexpr std::uint32_t EncVx128_3(std::uint32_t vd, std::uint32_t uimm5, std::uint32_t vb,
                                   std::uint32_t xop) noexcept {
  return (6U << 26U) | EncVd128(vd) | ((uimm5 & 0x1FU) << 16U) | EncVb128(vb) | (xop & 0x7F0U);
}

std::size_t CountHirOpcode(const hir::HIRModule& mod, hir::Opcode op) noexcept {
  std::size_t count = 0U;
  for (const hir::HIRBlock* b = mod.EntryBlock(); b != nullptr; b = b->next) {
    for (const hir::HIRInstr* i = b->instr_head; i != nullptr; i = i->next) {
      if (i->opcode == op) {
        ++count;
      }
    }
  }
  return count;
}

const hir::HIRInstr* FindFirstHirOpcode(const hir::HIRModule& mod, hir::Opcode op) noexcept {
  for (const hir::HIRBlock* b = mod.EntryBlock(); b != nullptr; b = b->next) {
    for (const hir::HIRInstr* i = b->instr_head; i != nullptr; i = i->next) {
      if (i->opcode == op) {
        return i;
      }
    }
  }
  return nullptr;
}

void WriteWords(memory::Memory& mem, std::uint32_t base, std::span<const std::uint32_t> words) {
  for (std::size_t i = 0U; i < words.size(); ++i) {
    mem.Write<std::uint32_t>(base + static_cast<std::uint32_t>(i * 4U), words[i]);
  }
}

TEST_CASE("PPC frontend achieves 100% PpcOpcode coverage with valid raw and optimized HIR",
          "[ppc][emit]") {
  // Systematically harvest one valid encoding for EVERY PpcOpcode in the decoder tables,
  // then verify 100% of PpcOpcode enum values (excluding kUnknown) lower cleanly to valid HIR
  // both before and after PassManager::RunDefaultPipeline().
  std::unordered_map<PpcOpcode, std::uint32_t> opcode_samples;

  const auto record = [&](std::uint32_t raw) {
    const DecodedInstr dec = DecodeInstruction(raw, 0x82001000U);
    if (dec.IsValid() && !opcode_samples.contains(dec.opcode)) {
      opcode_samples.emplace(dec.opcode, raw);
    }
  };

  // Direct primary opcodes (D, I, B, SC, M, DS forms).
  for (std::uint32_t prim = 0U; prim < 64U; ++prim) {
    if (prim == 4U || prim == 5U || prim == 6U || prim == 19U || prim == 30U || prim == 31U ||
        prim == 59U || prim == 63U) {
      continue;
    }
    if (prim == 17U) {
      record((17U << 26U) | 2U);  // sc
      continue;
    }
    if (prim == 58U || prim == 62U) {
      for (std::uint32_t ds_xo = 0U; ds_xo < 4U; ++ds_xo) {
        record((prim << 26U) | (3U << 21U) | (4U << 16U) | 0x10U | ds_xo);
      }
      continue;
    }
    if (prim == 16U) {
      record(EncBc(12U, 2U, 4));
      continue;
    }
    if (prim == 18U) {
      record(EncB(4));
      continue;
    }
    // Generic D/M-form with r3, r4, imm=4.
    record((prim << 26U) | (3U << 21U) | (4U << 16U) | (5U << 11U) | (2U << 6U) | (10U << 1U));
  }

  // Primary 4: VA-form, VX/VXR-form, VMX128_1 loads/stores, VX128_5 (vsldoi128).
  record((4U << 26U) | EncVd128(65U) | EncVa128(66U) | EncVb128(67U) | (3U << 6U) | 0x10U);
  for (std::uint32_t va_xo = 0U; va_xo < 16U; ++va_xo) {
    record((4U << 26U) | (3U << 21U) | (4U << 16U) | (5U << 11U) | (6U << 6U) | 0x20U | va_xo);
  }
  for (std::uint32_t ls_slot = 0U; ls_slot < 32U; ++ls_slot) {
    record(EncVx128Ls(70U, 3U, 4U, (ls_slot << 6U) | 3U));
  }
  for (std::uint32_t vx_xo = 0U; vx_xo < 2048U; ++vx_xo) {
    if ((vx_xo & 0x10U) != 0U || (vx_xo & 0x30U) == 0x20U || (vx_xo & 0x33U) == 0x03U) {
      continue;
    }
    record((4U << 26U) | (3U << 21U) | (4U << 16U) | (5U << 11U) | vx_xo);
  }

  // Primary 5: vperm128 + all 24 VX128 primary-5 ops.
  record((5U << 26U) | EncVd128(80U) | EncVa128(81U) | EncVb128(82U) | (3U << 6U));
  for (std::uint32_t slot = 0U; slot < 16U; ++slot) {
    for (std::uint32_t b4 = 0U; b4 < 2U; ++b4) {
      const std::uint32_t xop = (slot << 6U) | (b4 << 4U);
      record(EncVx128(5U, 90U, 91U, 92U, xop));
    }
  }

  // Primary 6: VX128 compares/minmax/merge/unpack, word shifts, vpermwi128/vpkd3d128/vrlimi128,
  // VX128_3. Slots 14 & 15 distinguish byte unpacks (0x380/0x3C0: vupkhsb128/vupklsb128) from
  // halfword unpacks (0x7A0/0x7E0: vupkhsh128/vupklsh128) via bits 10 and 5 (0x420).
  for (std::uint32_t slot = 0U; slot < 14U; ++slot) {
    record((6U << 26U) | EncVd128(100U) | EncVa128(101U) | EncVb128(102U) | (slot << 6U));
  }
  record((6U << 26U) | EncVd128(100U) | EncVb128(102U) | 0x380U);  // vupkhsb128
  record((6U << 26U) | EncVd128(100U) | EncVb128(102U) | 0x3C0U);  // vupklsb128
  record((6U << 26U) | EncVd128(100U) | EncVb128(102U) | 0x7A0U);  // vupkhsh128
  record((6U << 26U) | EncVd128(100U) | EncVb128(102U) | 0x7E0U);  // vupklsh128
  for (const std::uint32_t xop : {80U, 208U, 336U, 464U}) {
    record(EncVx128(6U, 105U, 106U, 107U, xop));
  }
  // vpermwi128, vpkd3d128, vrlimi128
  record((6U << 26U) | EncVd128(110U) | EncVb128(111U) | 0x210U);
  record((6U << 26U) | EncVd128(110U) | EncVb128(111U) | 0x610U);
  record((6U << 26U) | EncVd128(110U) | EncVb128(111U) | 0x710U);
  for (std::uint32_t slot = 0U; slot < 32U; ++slot) {
    record(EncVx128_3(120U, 2U, 121U, (slot << 6U) | 0x30U));
  }

  // Primary 19.
  for (std::uint32_t xo = 0U; xo < 1024U; ++xo) {
    record(EncX(19U, 20U, 2U, 3U, xo));
  }

  // Primary 30 (64-bit MD/MDS rotates).
  for (std::uint32_t md = 0U; md < 4U; ++md) {
    record((30U << 26U) | (3U << 21U) | (4U << 16U) | (5U << 11U) | (6U << 6U) | (md << 2U));
  }
  record((30U << 26U) | (3U << 21U) | (4U << 16U) | (5U << 11U) | (6U << 6U) | (8U << 1U));
  record((30U << 26U) | (3U << 21U) | (4U << 16U) | (5U << 11U) | (6U << 6U) | (9U << 1U));

  // Primary 31 (plus sub-field refinements: dcbz128, mfocrf, mtocrf, lwsync, ptesync).
  for (std::uint32_t xo = 0U; xo < 1024U; ++xo) {
    record(EncX(31U, 3U, 4U, 5U, xo));
  }
  record(EncX(31U, 1U, 4U, 5U, 1014U));  // dcbz128 (bit 21 == 1)
  record(EncX(31U, 0U, 4U, 5U, 1014U));  // dcbz    (bit 21 == 0)
  record((31U << 26U) | (3U << 21U) | (1U << 20U) | (0x80U << 12U) | (19U << 1U));   // mfocrf
  record((31U << 26U) | (3U << 21U) | (1U << 20U) | (0x80U << 12U) | (144U << 1U));  // mtocrf
  record((31U << 26U) | (0U << 21U) | (598U << 1U));                                 // sync
  record((31U << 26U) | (1U << 21U) | (598U << 1U));                                 // lwsync
  record((31U << 26U) | (2U << 21U) | (598U << 1U));                                 // ptesync

  // Primary 59 & 63 (FPU A-form & X-form).
  for (std::uint32_t xo = 0U; xo < 32U; ++xo) {
    record(EncA(59U, 1U, 2U, 3U, 4U, xo));
    record(EncA(63U, 1U, 2U, 3U, 4U, xo));
  }
  for (std::uint32_t xo = 0U; xo < 1024U; ++xo) {
    record(EncX(63U, 1U, 2U, 3U, xo));
  }

  constexpr std::size_t k_expected_opcodes = static_cast<std::size_t>(PpcOpcode::kOpcodeCount) - 1U;
  REQUIRE(opcode_samples.size() == k_expected_opcodes);

  hir::HIRBuilder builder;
  PpcFrontendOptions opts_raw{};
  opts_raw.optimize = false;
  opts_raw.validate_hir = true;

  PpcFrontendOptions opts_opt{};
  opts_opt.optimize = true;
  opts_opt.validate_hir = true;

  for (std::size_t i = 1U; i < static_cast<std::size_t>(PpcOpcode::kOpcodeCount); ++i) {
    const auto op = static_cast<PpcOpcode>(i);
    INFO("Testing PpcOpcode #" << i << " (" << OpcodeName(op) << ")");
    REQUIRE(opcode_samples.contains(op));
    const std::array<std::uint32_t, 2> slice{opcode_samples.at(op), k_blr};

    const PpcTranslateResult res_raw =
        PpcFrontend::TranslateInstructionSlice(slice, 0x82001000U, builder, opts_raw);
    REQUIRE(res_raw.ok);
    REQUIRE(res_raw.unimplemented_opcodes.empty());

    const PpcTranslateResult res_opt =
        PpcFrontend::TranslateInstructionSlice(slice, 0x82001000U, builder, opts_opt);
    REQUIRE(res_opt.ok);
    REQUIRE(res_opt.unimplemented_opcodes.empty());
  }
}

TEST_CASE("PPC frontend annotates r1/r13 stack/TLS accesses as kKnownVirtualLow (not r2/r7)",
          "[ppc][emit]") {
  // stwu r1, -0x40(r1)
  // lwz  r3, 0x10(r1)    -> kKnownVirtualLow | kBigEndian
  // lwz  r4, 0x20(r2)    -> kBigEndian ONLY (r2 may be reused as scratch / physical ptr; C-5!)
  // lwz  r5, 0x30(r13)   -> kKnownVirtualLow | kBigEndian
  // lwz  r6, 0x0(r7)     -> kBigEndian ONLY (r7 is unproven!)
  // stw  r3, 0x18(r1)    -> kKnownVirtualLow | kBigEndian
  // blr
  const std::array<std::uint32_t, 7> code{
      EncD(37U, 1U, 1U, -0x40),  // stwu r1, -0x40(r1)
      EncD(32U, 3U, 1U, 0x10),   // lwz  r3, 0x10(r1)
      EncD(32U, 4U, 2U, 0x20),   // lwz  r4, 0x20(r2)
      EncD(32U, 5U, 13U, 0x30),  // lwz  r5, 0x30(r13)
      EncD(32U, 6U, 7U, 0),      // lwz  r6, 0(r7)
      EncD(36U, 3U, 1U, 0x18),   // stw  r3, 0x18(r1)
      k_blr,
  };

  hir::HIRBuilder builder;
  PpcFrontendOptions opts{};
  opts.optimize = true;
  opts.validate_hir = true;
  const PpcTranslateResult res =
      PpcFrontend::TranslateInstructionSlice(code, 0x82002000U, builder, opts);
  REQUIRE(res.ok);

  std::size_t vlow_loads = 0U;
  std::size_t unproven_loads = 0U;
  std::size_t vlow_stores = 0U;
  for (const hir::HIRBlock* blk = builder.Module().EntryBlock(); blk != nullptr; blk = blk->next) {
    for (const hir::HIRInstr* ins = blk->instr_head; ins != nullptr; ins = ins->next) {
      const auto mf = static_cast<hir::MemFlags>(ins->flags);
      if (ins->opcode == hir::Opcode::kLoad) {
        CHECK(hir::HasMemFlag(mf, hir::MemFlags::kBigEndian));
        if (hir::HasMemFlag(mf, hir::MemFlags::kKnownVirtualLow)) {
          ++vlow_loads;
        } else {
          ++unproven_loads;
        }
      } else if (ins->opcode == hir::Opcode::kStore) {
        CHECK(hir::HasMemFlag(mf, hir::MemFlags::kBigEndian));
        if (hir::HasMemFlag(mf, hir::MemFlags::kKnownVirtualLow)) {
          ++vlow_stores;
        }
      }
    }
  }
  CHECK(vlow_loads == 2U);
  CHECK(unproven_loads == 2U);
  CHECK(vlow_stores == 2U);
}

TEST_CASE("PPC ALU emitter: arithmetic, carry/overflow, rotates, shifts, CR, SPR, and timebase",
          "[ppc][emit]") {
  const std::vector<std::uint32_t> code = {
      k_nop,
      EncD(14U, 3U, 0U, 100),                     // li r3, 100
      EncD(15U, 4U, 0U, 0x1234),                  // lis r4, 0x1234
      EncD(14U, 5U, 3U, -20),                     // addi r5, r3, -20
      EncD(15U, 6U, 4U, 1),                       // addis r6, r4, 1
      EncD(12U, 7U, 3U, 5),                       // addic r7, r3, 5
      EncD(13U, 8U, 3U, -1),                      // addic. r8, r3, -1
      EncD(8U, 9U, 3U, 0),                        // subfic r9, r3, 0
      EncD(7U, 10U, 3U, 7),                       // mulli r10, r3, 7
      EncX(31U, 11U, 3U, 5U, 266U | 512U, true),  // addo.
      EncX(31U, 11U, 3U, 5U, 10U | 512U, true),   // addco.
      EncX(31U, 11U, 3U, 5U, 138U | 512U, true),  // addeo.
      EncX(31U, 11U, 3U, 0U, 234U | 512U, true),  // addmeo.
      EncX(31U, 11U, 3U, 0U, 202U | 512U, true),  // addzeo.
      EncX(31U, 11U, 3U, 5U, 40U | 512U, true),   // subfo.
      EncX(31U, 11U, 3U, 5U, 8U | 512U, true),    // subfco.
      EncX(31U, 11U, 3U, 5U, 136U | 512U, true),  // subfeo.
      EncX(31U, 11U, 3U, 0U, 232U | 512U, true),  // subfmeo.
      EncX(31U, 11U, 3U, 0U, 200U | 512U, true),  // subfzeo.
      EncX(31U, 11U, 3U, 0U, 104U | 512U, true),  // nego.
      EncX(31U, 11U, 3U, 5U, 235U | 512U, true),  // mullwo.
      EncX(31U, 11U, 3U, 5U, 75U, true),          // mulhw.
      EncX(31U, 11U, 3U, 5U, 11U, true),          // mulhwu.
      EncX(31U, 11U, 3U, 5U, 233U | 512U, true),  // mulldo.
      EncX(31U, 11U, 3U, 5U, 73U, true),          // mulhd.
      EncX(31U, 11U, 3U, 5U, 9U, true),           // mulhdu.
      EncX(31U, 11U, 3U, 5U, 491U | 512U, true),  // divwo.
      EncX(31U, 11U, 3U, 5U, 459U | 512U, true),  // divwuo.
      EncX(31U, 11U, 3U, 5U, 489U | 512U, true),  // divdo.
      EncX(31U, 11U, 3U, 5U, 457U | 512U, true),  // divduo.
      EncD(11U, 0U, 3U, 10),                      // cmpwi cr0, r3, 10
      EncD(11U, 1U, 3U, -1),                      // cmpdi cr0, r3, -1
      EncD(10U, 4U, 3U, 10U),                     // cmplwi cr1, r3, 10
      EncD(10U, 5U, 3U, 10U),                     // cmpldi cr1, r3, 10
      EncX(31U, 0U, 3U, 5U, 0U),                  // cmpw
      EncX(31U, 1U, 3U, 5U, 0U),                  // cmpd
      EncX(31U, 0U, 3U, 5U, 32U),                 // cmplw
      EncX(31U, 1U, 3U, 5U, 32U),                 // cmpld
      EncX(31U, 3U, 4U, 5U, 508U),                // cmpb
      EncD(24U, 3U, 4U, 0xFF),                    // ori
      EncD(25U, 3U, 4U, 0xFF),                    // oris
      EncD(26U, 3U, 4U, 0xFF),                    // xori
      EncD(27U, 3U, 4U, 0xFF),                    // xoris
      EncD(28U, 3U, 4U, 0xFF),                    // andi.
      EncD(29U, 3U, 4U, 0xFF),                    // andis.
      EncX(31U, 3U, 4U, 5U, 28U, true),           // and.
      EncX(31U, 3U, 4U, 5U, 60U, true),           // andc.
      EncX(31U, 3U, 4U, 3U, 444U, true),          // mr. (or with rs==rb)
      EncX(31U, 3U, 4U, 5U, 444U, true),          // or.
      EncX(31U, 3U, 4U, 5U, 412U, true),          // orc.
      EncX(31U, 3U, 4U, 5U, 316U, true),          // xor.
      EncX(31U, 3U, 4U, 5U, 476U, true),          // nand.
      EncX(31U, 3U, 4U, 5U, 124U, true),          // nor.
      EncX(31U, 3U, 4U, 5U, 284U, true),          // eqv.
      EncX(31U, 3U, 4U, 0U, 954U, true),          // extsb.
      EncX(31U, 3U, 4U, 0U, 922U, true),          // extsh.
      EncX(31U, 3U, 4U, 0U, 986U, true),          // extsw.
      EncX(31U, 3U, 4U, 0U, 26U, true),           // cntlzw.
      EncX(31U, 3U, 4U, 0U, 58U, true),           // cntlzd.
      EncX(31U, 3U, 4U, 0U, 122U),                // popcntb
      // Rotates (non-wrapping mb <= me, wrapping mb > me, sh == 0, 64-bit MD/MDS)
      (21U << 26U) | (3U << 21U) | (4U << 16U) | (0U << 11U) | (4U << 6U) | (20U << 1U) | 1U,
      (21U << 26U) | (3U << 21U) | (4U << 16U) | (4U << 11U) | (28U << 6U) | (3U << 1U) | 1U,
      (20U << 26U) | (3U << 21U) | (4U << 16U) | (8U << 11U) | (8U << 6U) | (15U << 1U) | 1U,
      (23U << 26U) | (3U << 21U) | (4U << 16U) | (5U << 11U) | (0U << 6U) | (31U << 1U) | 1U,
      (30U << 26U) | (3U << 21U) | (4U << 16U) | (0U << 11U) | (32U << 6U) | (0U << 2U) | 1U,
      (30U << 26U) | (3U << 21U) | (4U << 16U) | (4U << 11U) | (16U << 6U) | (1U << 2U) | 1U,
      (30U << 26U) | (3U << 21U) | (4U << 16U) | (4U << 11U) | (8U << 6U) | (2U << 2U) | 1U,
      (30U << 26U) | (3U << 21U) | (4U << 16U) | (4U << 11U) | (8U << 6U) | (3U << 2U) | 1U,
      (30U << 26U) | (3U << 21U) | (4U << 16U) | (5U << 11U) | (8U << 6U) | (8U << 1U) | 1U,
      (30U << 26U) | (3U << 21U) | (4U << 16U) | (5U << 11U) | (8U << 6U) | (9U << 1U) | 1U,
      // Shifts (incl. srawi/sradi with sh=0 and sh>0)
      EncX(31U, 3U, 4U, 5U, 24U, true),   // slw.
      EncX(31U, 3U, 4U, 5U, 536U, true),  // srw.
      EncX(31U, 3U, 4U, 5U, 792U, true),  // sraw.
      EncX(31U, 3U, 4U, 0U, 824U, true),  // srawi. sh=0
      EncX(31U, 3U, 4U, 4U, 824U, true),  // srawi. sh=4
      EncX(31U, 3U, 4U, 5U, 27U, true),   // sld.
      EncX(31U, 3U, 4U, 5U, 539U, true),  // srd.
      EncX(31U, 3U, 4U, 5U, 794U, true),  // srad.
      EncX(31U, 3U, 4U, 0U, 826U, true),  // sradi. sh=0
      EncX(31U, 3U, 4U, 8U, 827U, true),  // sradi. sh=40
      // CR logical & CR moves
      EncX(19U, 4U, 8U, 0U, 0U),                                                 // mcrf
      EncX(19U, 2U, 3U, 4U, 33U),                                                // crnor
      EncX(19U, 2U, 3U, 4U, 129U),                                               // crandc
      EncX(19U, 2U, 3U, 4U, 193U),                                               // crxor
      EncX(19U, 2U, 3U, 4U, 225U),                                               // crnand
      EncX(19U, 2U, 3U, 4U, 257U),                                               // crand
      EncX(19U, 2U, 3U, 4U, 289U),                                               // creqv
      EncX(19U, 2U, 3U, 4U, 417U),                                               // crorc
      EncX(19U, 2U, 3U, 4U, 449U),                                               // cror
      EncX(31U, 3U, 0U, 0U, 19U),                                                // mfcr
      (31U << 26U) | (3U << 21U) | (1U << 20U) | (0x00U << 12U) | (19U << 1U),   // mfocrf crm=0
      (31U << 26U) | (3U << 21U) | (1U << 20U) | (0x01U << 12U) | (19U << 1U),   // mfocrf CR7
      (31U << 26U) | (3U << 21U) | (1U << 20U) | (0x80U << 12U) | (19U << 1U),   // mfocrf CR0
      (31U << 26U) | (3U << 21U) | (0xFFU << 12U) | (144U << 1U),                // mtcrf all
      (31U << 26U) | (3U << 21U) | (1U << 20U) | (0x10U << 12U) | (144U << 1U),  // mtocrf CR3
      EncX(31U, 8U, 0U, 0U, 512U),                                               // mcrxr
      // SPRs (XER, LR, CTR, VRSAVE, TBL, TBU, PVR, unknown) + mftb/mftbu + MSR
      EncSpr(3U, 1U, false, 339U),
      EncSpr(3U, 8U, false, 339U),
      EncSpr(3U, 9U, false, 339U),
      EncSpr(3U, 256U, false, 339U),
      EncSpr(3U, 268U, false, 339U),
      EncSpr(3U, 269U, false, 339U),
      EncSpr(3U, 287U, false, 339U),
      EncSpr(3U, 999U, false, 339U),
      EncSpr(3U, 1U, true, 467U),
      EncSpr(3U, 8U, true, 467U),
      EncSpr(3U, 9U, true, 467U),
      EncSpr(3U, 256U, true, 467U),
      EncSpr(4U, 268U, false, 371U),  // mftb
      EncSpr(5U, 269U, false, 371U),  // mftbu
      EncX(31U, 6U, 0U, 0U, 83U),     // mfmsr
      EncX(31U, 6U, 0U, 0U, 146U),    // mtmsr
      EncX(31U, 6U, 0U, 0U, 178U),    // mtmsrd
      k_blr,
  };

  hir::HIRBuilder builder;
  PpcFrontendOptions opts{};
  opts.optimize = true;
  opts.validate_hir = true;
  opts.store_all_context_values = true;
  const PpcTranslateResult res =
      PpcFrontend::TranslateInstructionSlice(code, 0x82003000U, builder, opts);
  REQUIRE(res.ok);
  CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kLoadClock) == 4U);  // TBL+TBU+mftb+mftbu
  CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kCountLeadingZeros) == 2U);
}

TEST_CASE("PPC FPU emitter: FEAT_FRINTTS saturating converts, A-form operand order, and FPSCR",
          "[ppc][emit]") {
  const std::vector<std::uint32_t> code = {
      EncA(63U, 1U, 2U, 3U, 4U, 21U, true),  // fadd.
      EncA(63U, 1U, 2U, 3U, 4U, 20U, true),  // fsub.
      EncA(63U, 1U, 2U, 3U, 4U, 25U, true),  // fmul. (uses frc=f4)
      EncA(63U, 1U, 2U, 3U, 4U, 18U, true),  // fdiv.
      EncA(63U, 1U, 2U, 3U, 4U, 29U, true),  // fmadd.
      EncA(63U, 1U, 2U, 3U, 4U, 28U, true),  // fmsub.
      EncA(63U, 1U, 2U, 3U, 4U, 31U, true),  // fnmadd.
      EncA(63U, 1U, 2U, 3U, 4U, 30U, true),  // fnmsub.
      EncA(59U, 1U, 2U, 3U, 4U, 21U, true),  // fadds.
      EncA(59U, 1U, 2U, 3U, 4U, 20U, true),  // fsubs.
      EncA(59U, 1U, 2U, 3U, 4U, 25U, true),  // fmuls.
      EncA(59U, 1U, 2U, 3U, 4U, 18U, true),  // fdivs.
      EncA(59U, 1U, 2U, 3U, 4U, 29U, true),  // fmadds.
      EncA(59U, 1U, 2U, 3U, 4U, 28U, true),  // fmsubs.
      EncA(59U, 1U, 2U, 3U, 4U, 31U, true),  // fnmadds.
      EncA(59U, 1U, 2U, 3U, 4U, 30U, true),  // fnmsubs.
      EncA(63U, 1U, 0U, 2U, 0U, 22U, true),  // fsqrt.
      EncA(59U, 1U, 0U, 2U, 0U, 22U, true),  // fsqrts.
      EncA(63U, 1U, 0U, 2U, 0U, 24U, true),  // fre.
      EncA(59U, 1U, 0U, 2U, 0U, 24U, true),  // fres.
      EncA(63U, 1U, 0U, 2U, 0U, 26U, true),  // frsqrte.
      EncA(59U, 1U, 0U, 2U, 0U, 26U, true),  // frsqrtes.
      EncA(63U, 1U, 2U, 3U, 4U, 23U, true),  // fsel.
      EncX(63U, 1U, 0U, 2U, 72U, true),      // fmr.
      EncX(63U, 1U, 0U, 2U, 40U, true),      // fneg.
      EncX(63U, 1U, 0U, 2U, 264U, true),     // fabs.
      EncX(63U, 1U, 0U, 2U, 136U, true),     // fnabs.
      EncX(63U, 1U, 0U, 2U, 12U, true),      // frsp.
      EncX(63U, 5U, 0U, 2U, 14U, true),      // fctiw.
      EncX(63U, 6U, 0U, 2U, 15U, true),      // fctiwz.
      EncX(63U, 7U, 0U, 2U, 814U, true),     // fctid.
      EncX(63U, 8U, 0U, 2U, 815U, true),     // fctidz.
      EncX(63U, 9U, 0U, 8U, 846U, true),     // fcfid.
      EncX(63U, 8U, 2U, 3U, 0U),             // fcmpu cr2, f2, f3
      EncX(63U, 12U, 2U, 3U, 32U),           // fcmpo cr3, f2, f3
      EncX(63U, 10U, 0U, 0U, 583U, true),    // mffs.
      EncX(63U, 4U, 0U, 0U, 64U),            // mcrfs cr1, fpscr0 (clears exception bits)
      EncX(63U, 4U, 28U, 0U, 64U),           // mcrfs cr1, fpscr7 (no clearable bits)
      (63U << 26U) | (28U << 21U) | (3U << 12U) | (134U << 1U) | 1U,    // mtfsfi. 7, 3
      (63U << 26U) | (0xFFU << 17U) | (2U << 11U) | (711U << 1U) | 1U,  // mtfsf. 0xFF, f2
      EncX(63U, 31U, 0U, 0U, 70U, true),                                // mtfsb0. 31
      EncX(63U, 30U, 0U, 0U, 38U, true),                                // mtfsb1. 30
      k_blr,
  };

  hir::HIRBuilder builder;
  PpcFrontendOptions opts{};
  opts.optimize = false;
  opts.validate_hir = true;
  const PpcTranslateResult res =
      PpcFrontend::TranslateInstructionSlice(code, 0x82004000U, builder, opts);
  REQUIRE(res.ok);

  // Verify saturating float-to-int conversions carry ConvertFlags::kSaturate for ARM64
  // FEAT_FRINTTS.
  std::size_t sat_f2i_count = 0U;
  std::size_t to_zero_sat_count = 0U;
  for (const hir::HIRBlock* blk = builder.Module().EntryBlock(); blk != nullptr; blk = blk->next) {
    for (const hir::HIRInstr* ins = blk->instr_head; ins != nullptr; ins = ins->next) {
      if (ins->opcode == hir::Opcode::kConvert &&
          hir::HasConvertFlag(hir::UnpackConvertFlags(ins->flags), hir::ConvertFlags::kSaturate)) {
        ++sat_f2i_count;
        if (hir::UnpackConvertRounding(ins->flags) == hir::RoundingMode::kToZero) {
          ++to_zero_sat_count;
        }
      }
    }
  }
  CHECK(sat_f2i_count == 4U);      // fctiw, fctiwz, fctid, fctidz
  CHECK(to_zero_sat_count == 2U);  // fctiwz, fctidz
  CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kFpSelect) == 1U);
}

TEST_CASE("PPC memory emitter: little-endian *brx, LL/SC atomics, dcbz128, barriers, and strings",
          "[ppc][emit]") {
  const std::vector<std::uint32_t> code = {
      EncX(31U, 3U, 4U, 5U, 790U),                // lhbrx (little-endian)
      EncX(31U, 3U, 4U, 5U, 534U),                // lwbrx (little-endian)
      EncX(31U, 3U, 4U, 5U, 532U),                // ldbrx (little-endian)
      EncX(31U, 3U, 4U, 5U, 918U),                // sthbrx (little-endian)
      EncX(31U, 3U, 4U, 5U, 662U),                // stwbrx (little-endian)
      EncX(31U, 3U, 4U, 5U, 660U),                // stdbrx (little-endian)
      EncX(31U, 3U, 4U, 5U, 20U),                 // lwarx
      EncX(31U, 3U, 4U, 5U, 150U),                // stwcx.
      EncX(31U, 3U, 4U, 5U, 84U),                 // ldarx
      EncX(31U, 3U, 4U, 5U, 214U),                // stdcx.
      EncX(31U, 0U, 4U, 5U, 1014U),               // dcbz
      EncX(31U, 1U, 4U, 5U, 1014U),               // dcbz128
      (31U << 26U) | (0U << 21U) | (598U << 1U),  // sync
      (31U << 26U) | (1U << 21U) | (598U << 1U),  // lwsync
      (31U << 26U) | (2U << 21U) | (598U << 1U),  // ptesync
      EncX(31U, 0U, 0U, 0U, 854U),                // eieio
      EncX(19U, 0U, 0U, 0U, 150U),                // isync
      EncD(46U, 28U, 1U, 0x10),                   // lmw r28, 0x10(r1)
      EncD(47U, 28U, 1U, 0x10),                   // stmw r28, 0x10(r1)
      EncX(31U, 6U, 4U, 0U, 597U),                // lswi r6, r4, 32 (nb==0 -> 32 bytes)
      EncX(31U, 6U, 4U, 5U, 597U),                // lswi r6, r4, 5
      EncX(31U, 6U, 4U, 0U, 725U),                // stswi r6, r4, 32
      EncX(31U, 6U, 4U, 5U, 725U),                // stswi r6, r4, 5
      EncX(31U, 6U, 4U, 5U, 533U),                // lswx
      EncX(31U, 6U, 4U, 5U, 661U),                // stswx
      EncX(31U, 2U, 4U, 5U, 983U),                // stfiwx
      EncD(32U, 3U, 0U, 0x100),                   // lwz r3, 0x100(0) (ra==0)
      EncX(31U, 3U, 0U, 5U, 23U),                 // lwzx r3, 0, r5 (ra==0)
      k_blr,
  };

  hir::HIRBuilder builder;
  PpcFrontendOptions opts{};
  opts.optimize = true;
  opts.validate_hir = true;
  const PpcTranslateResult res =
      PpcFrontend::TranslateInstructionSlice(code, 0x82005000U, builder, opts);
  REQUIRE(res.ok);

  CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kLoadAcquireReserve) == 2U);
  CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kStoreReleaseConditional) == 2U);
  CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kMemsetZero128) == 2U);
  CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kFence) == 5U);
}

TEST_CASE("PPC VMX128 emitter: 7-bit registers, D3D pack/unpack modes, CR6 compares, and shifts",
          "[ppc][emit]") {
  std::vector<std::uint32_t> code = {
      // 7-bit VMX128 register access (v96..v127)
      EncVx128(5U, 127U, 96U, 97U, 16U),   // vaddfp128 v127, v96, v97
      EncVx128(5U, 126U, 96U, 97U, 208U),  // vmaddfp128 v126, v96, v97
      EncVx128(5U, 125U, 96U, 97U, 272U),  // vmaddcfp128 v125, v96, v97
      EncVx128(5U, 124U, 96U, 97U, 336U),  // vnmsubfp128 v124, v96, v97
      EncVx128(5U, 123U, 96U, 97U, 400U),  // vmsum3fp128 v123, v96, v97
      EncVx128(5U, 122U, 96U, 97U, 464U),  // vmsum4fp128 v122, v96, v97
      EncVx128(5U, 121U, 96U, 96U, 720U),  // vor128 v121, v96, v96 (vmr128 idiom)
      // Compare with Rc=1 (CR6 update) for both AltiVec and VMX128, incl. vcmpbfp.
      (4U << 26U) | (3U << 21U) | (4U << 16U) | (5U << 11U) | 198U | 0x400U,        // vcmpeqfp.
      (4U << 26U) | (3U << 21U) | (4U << 16U) | (5U << 11U) | 966U | 0x400U,        // vcmpbfp.
      (6U << 26U) | EncVd128(110U) | EncVa128(111U) | EncVb128(112U) | (1U << 6U),  // vcmpeqfp128.
      (6U << 26U) | EncVd128(110U) | EncVa128(111U) | EncVb128(112U) | (7U << 6U),  // vcmpbfp128.
      // vrlimi128 with rot == 0 and rot == 2
      (6U << 26U) | EncVd128(100U) | (0xAU << 16U) | EncVb128(101U) | (0U << 6U) | 0x710U,
      (6U << 26U) | EncVd128(100U) | (0x5U << 16U) | EncVb128(101U) | (2U << 6U) | 0x710U,
  };

  // Sweep all 8 d3d_type values x pack/rot variants for vpkd3d128 & vupkd3d128.
  for (std::uint32_t t = 0U; t < 8U; ++t) {
    const std::uint32_t pack = t & 3U;
    const std::uint32_t rot = (t + 1U) & 3U;
    const std::uint32_t uimm = (t << 2U) | pack;
    code.push_back((6U << 26U) | EncVd128(115U) | (uimm << 16U) | EncVb128(116U) | (rot << 6U) |
                   0x610U);                                                // vpkd3d128
    code.push_back(EncVx128_3(117U, t << 2U, 118U, (31U << 6U) | 0x30U));  // vupkd3d128
  }
  code.push_back(k_blr);

  hir::HIRBuilder builder;
  PpcFrontendOptions opts{};
  opts.optimize = true;
  opts.validate_hir = true;
  opts.store_all_context_values = true;
  const PpcTranslateResult res =
      PpcFrontend::TranslateInstructionSlice(code, 0x82006000U, builder, opts);
  REQUIRE(res.ok);

  // Confirm v127 context offset (OffsetOfVr(127)) was actually emitted!
  bool saw_v127_store = false;
  for (const hir::HIRBlock* blk = builder.Module().EntryBlock(); blk != nullptr; blk = blk->next) {
    for (const hir::HIRInstr* ins = blk->instr_head; ins != nullptr; ins = ins->next) {
      if (ins->opcode == hir::Opcode::kStoreContext &&
          ins->src1.offset == static_cast<std::uint64_t>(OffsetOfVr(127U))) {
        saw_v127_store = true;
      }
    }
  }
  CHECK(saw_v127_store);
  CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kVecDotProduct3) == 1U);
  CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kVecDotProduct4) == 1U);
  CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kVecCompareCr6) == 4U);
  CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kVecPack) == 8U);
  CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kVecUnpack) == 8U);

  // Verify vpkd3d128 slot-mask placement matches Xenon d3d_pack clear (0/1) vs merge (2/3)
  // semantics and A64 VecPack out[0] / out[0..1] convention.
  PpcFrontendOptions raw_opts{};
  raw_opts.optimize = false;
  raw_opts.validate_hir = true;

  // 32-bit pack clear mode (kD3dColor, d3d_pack=0, rot=0) -> zero rhs, NO VecSelect.
  const std::array<std::uint32_t, 2> pk32_clear0{
      (6U << 26U) | EncVd128(10U) | (0U << 16U) | EncVb128(11U) | (0U << 6U) | 0x610U,
      k_blr,
  };
  REQUIRE(PpcFrontend::TranslateInstructionSlice(pk32_clear0, 0x82006100U, builder, raw_opts).ok);
  const hir::HIRInstr* pack_clr0 = FindFirstHirOpcode(builder.Module(), hir::Opcode::kVecPack);
  REQUIRE(pack_clr0 != nullptr);
  CHECK(static_cast<hir::PackType>(pack_clr0->flags & 0xFFU) == hir::PackType::kD3dColor);
  CHECK(pack_clr0->src2.value->IsConstant());
  CHECK(pack_clr0->src2.value->ConstantVec128().IsZero());
  CHECK(FindFirstHirOpcode(builder.Module(), hir::Opcode::kVecSelect) == nullptr);

  // 32-bit pack merge mode (kD3dColor, d3d_pack=2, rot=0) -> select mask targets word 3.
  const std::array<std::uint32_t, 2> pk32_merge_rot0{
      (6U << 26U) | EncVd128(10U) | (2U << 16U) | EncVb128(11U) | (0U << 6U) | 0x610U,
      k_blr,
  };
  REQUIRE(
      PpcFrontend::TranslateInstructionSlice(pk32_merge_rot0, 0x82006140U, builder, raw_opts).ok);
  const hir::HIRInstr* sel32 = FindFirstHirOpcode(builder.Module(), hir::Opcode::kVecSelect);
  REQUIRE(sel32 != nullptr);
  REQUIRE(sel32->src1.value->IsConstant());
  CHECK(sel32->src1.value->ConstantVec128().AsU32() ==
        std::array<std::uint32_t, 4>{0U, 0U, 0U, 0xFFFFFFFFU});

  // 64-bit pack merge mode (kFloat16_4: d3d_type=5, d3d_pack=3, rot=1) -> select mask words 1 & 2.
  const std::array<std::uint32_t, 2> pk64_rot1{
      (6U << 26U) | EncVd128(10U) | (((5U << 2U) | 3U) << 16U) | EncVb128(11U) | (1U << 6U) |
          0x610U,
      k_blr,
  };
  REQUIRE(PpcFrontend::TranslateInstructionSlice(pk64_rot1, 0x82006200U, builder, raw_opts).ok);
  const hir::HIRInstr* sel64 = FindFirstHirOpcode(builder.Module(), hir::Opcode::kVecSelect);
  REQUIRE(sel64 != nullptr);
  REQUIRE(sel64->src1.value->IsConstant());
  CHECK(sel64->src1.value->ConstantVec128().AsU32() ==
        std::array<std::uint32_t, 4>{0U, 0xFFFFFFFFU, 0xFFFFFFFFU, 0U});

  // Full overwrite (kFloat16_4: d3d_type=5, d3d_pack=1, rot=0) -> zero rhs, no VecSelect.
  const std::array<std::uint32_t, 2> pk64_overwrite{
      (6U << 26U) | EncVd128(10U) | (((5U << 2U) | 1U) << 16U) | EncVb128(11U) | (0U << 6U) |
          0x610U,
      k_blr,
  };
  REQUIRE(
      PpcFrontend::TranslateInstructionSlice(pk64_overwrite, 0x82006300U, builder, raw_opts).ok);
  const hir::HIRInstr* pack_ow = FindFirstHirOpcode(builder.Module(), hir::Opcode::kVecPack);
  REQUIRE(pack_ow != nullptr);
  CHECK(pack_ow->src2.value->IsConstant());
  CHECK(pack_ow->src2.value->ConstantVec128().IsZero());
  CHECK(FindFirstHirOpcode(builder.Module(), hir::Opcode::kVecSelect) == nullptr);

  // Verify d3d_pack NEVER alters signedness of d3d_type (NORMSHORT2 = kShort2 for ALL pack 0..3!).
  for (std::uint32_t pack = 0U; pack < 4U; ++pack) {
    const std::array<std::uint32_t, 2> pk_s2{
        (6U << 26U) | EncVd128(10U) | (((1U << 2U) | pack) << 16U) | EncVb128(11U) | (0U << 6U) |
            0x610U,
        k_blr,
    };
    REQUIRE(
        PpcFrontend::TranslateInstructionSlice(pk_s2, 0x82006340U + (pack * 8U), builder, raw_opts)
            .ok);
    const hir::HIRInstr* pk = FindFirstHirOpcode(builder.Module(), hir::Opcode::kVecPack);
    REQUIRE(pk != nullptr);
    CHECK(static_cast<hir::PackType>(pk->flags & 0xFFU) == hir::PackType::kShort2);
    const hir::HIRInstr* sel = FindFirstHirOpcode(builder.Module(), hir::Opcode::kVecSelect);
    CHECK((sel != nullptr) == ((pack & 2U) != 0U));
  }

  // Verify REV32 post-pack halfword swap on ALL integer AltiVec/VMX128 packs & vpkpx.
  constexpr std::array<std::uint8_t, 16> k_expected_swap_h16{2U,  3U,  0U, 1U, 6U,  7U,  4U,  5U,
                                                             10U, 11U, 8U, 9U, 14U, 15U, 12U, 13U};
  const std::array<std::uint32_t, 17> int_pack_insns{
      (4U << 26U) | (3U << 21U) | (4U << 16U) | (5U << 11U) | 14U,   // vpkuhum
      (4U << 26U) | (3U << 21U) | (4U << 16U) | (5U << 11U) | 78U,   // vpkuwum
      (4U << 26U) | (3U << 21U) | (4U << 16U) | (5U << 11U) | 142U,  // vpkuhus
      (4U << 26U) | (3U << 21U) | (4U << 16U) | (5U << 11U) | 206U,  // vpkuwus
      (4U << 26U) | (3U << 21U) | (4U << 16U) | (5U << 11U) | 270U,  // vpkshus
      (4U << 26U) | (3U << 21U) | (4U << 16U) | (5U << 11U) | 334U,  // vpkswus
      (4U << 26U) | (3U << 21U) | (4U << 16U) | (5U << 11U) | 398U,  // vpkshss
      (4U << 26U) | (3U << 21U) | (4U << 16U) | (5U << 11U) | 462U,  // vpkswss
      (4U << 26U) | (3U << 21U) | (4U << 16U) | (5U << 11U) | 782U,  // vpkpx
      EncVx128(5U, 100U, 101U, 102U, 768U),                          // vpkuhum128
      EncVx128(5U, 100U, 101U, 102U, 896U),                          // vpkuwum128
      EncVx128(5U, 100U, 101U, 102U, 832U),                          // vpkuhus128
      EncVx128(5U, 100U, 101U, 102U, 960U),                          // vpkuwus128
      EncVx128(5U, 100U, 101U, 102U, 576U),                          // vpkshus128
      EncVx128(5U, 100U, 101U, 102U, 704U),                          // vpkswus128
      EncVx128(5U, 100U, 101U, 102U, 512U),                          // vpkshss128
      EncVx128(5U, 100U, 101U, 102U, 640U),                          // vpkswss128
  };
  for (std::uint32_t raw : int_pack_insns) {
    const std::array<std::uint32_t, 2> slice{raw, k_blr};
    REQUIRE(PpcFrontend::TranslateInstructionSlice(slice, 0x82006400U, builder, raw_opts).ok);
    const hir::HIRInstr* pack_ins = FindFirstHirOpcode(builder.Module(), hir::Opcode::kVecPack);
    const hir::HIRInstr* perm_ins = FindFirstHirOpcode(builder.Module(), hir::Opcode::kVecPermute);
    REQUIRE(pack_ins != nullptr);
    REQUIRE(perm_ins != nullptr);
    CHECK(perm_ins->src1.value == pack_ins->dest);
    CHECK(perm_ins->src2.value == pack_ins->dest);
    REQUIRE(perm_ins->src3.value->IsConstant());
    CHECK(perm_ins->src3.value->ConstantVec128().AsU8() == k_expected_swap_h16);
  }

  // Verify REV32 post-unpack word-pair swizzle (0xB1) on ALL integer unpacks & vupk*px.
  const std::array<std::uint32_t, 8> int_unpack_insns{
      (4U << 26U) | (3U << 21U) | (5U << 11U) | 526U,  // vupkhsb
      (4U << 26U) | (3U << 21U) | (5U << 11U) | 654U,  // vupklsb
      (4U << 26U) | (3U << 21U) | (5U << 11U) | 590U,  // vupkhsh
      (4U << 26U) | (3U << 21U) | (5U << 11U) | 718U,  // vupklsh
      (4U << 26U) | (3U << 21U) | (5U << 11U) | 846U,  // vupkhpx
      (4U << 26U) | (3U << 21U) | (5U << 11U) | 974U,  // vupklpx
      EncVx128(6U, 100U, 0U, 102U, 896U),              // vupkhsb128
      EncVx128(6U, 100U, 0U, 102U, 960U),              // vupklsb128
  };
  for (std::uint32_t raw : int_unpack_insns) {
    const std::array<std::uint32_t, 2> slice{raw, k_blr};
    REQUIRE(PpcFrontend::TranslateInstructionSlice(slice, 0x82006500U, builder, raw_opts).ok);
    const hir::HIRInstr* unpk_ins = FindFirstHirOpcode(builder.Module(), hir::Opcode::kVecUnpack);
    const hir::HIRInstr* swiz_ins = FindFirstHirOpcode(builder.Module(), hir::Opcode::kVecSwizzle);
    REQUIRE(unpk_ins != nullptr);
    REQUIRE(swiz_ins != nullptr);
    CHECK(swiz_ins->src1.value == unpk_ins->dest);
    CHECK(swiz_ins->src2.imm_u64 == 0xB1U);
  }
}

TEST_CASE("PPC control emitter: all BO modes, traps, switch tables, and TranslateFunction CFG",
          "[ppc][emit]") {
  // Part A: Exercise all BO combinations, LK=1 idioms, traps, sc, rfid.
  const std::vector<std::uint32_t> slice_code = {
      EncB(4, false, true),                 // bl .+4 (get-PC idiom, no Call emitted!)
      EncB(0x1000, false, true),            // bl external
      EncBc(20U, 0U, 4, false, true),       // bcl 20, 0, .+4 (uncond link to next pc)
      EncBc(20U, 0U, 0x400, false, true),   // bcl 20, 0, ext
      EncBc(12U, 2U, 0x400, false, true),   // conditional bcl
      EncBc(16U, 0U, 0x200, false, false),  // bdnz external tail call
      EncBc(18U, 0U, 0x200, false, false),  // bdz external tail call
      EncBc(0U, 2U, 0x200, false, false),   // bdnzf (both CTR + CR false)
      EncBc(8U, 2U, 0x200, false, false),   // bdnzt (both CTR + CR true)
      EncBc(6U, 2U, 0x200, false, false),   // bc unlikely hint
      EncBc(7U, 2U, 0x200, false, false),   // bc likely hint
      EncBclr(12U, 2U, false),              // beqlr
      EncBclr(20U, 0U, true),               // blrl
      EncBclr(4U, 2U, true),                // bnelrl
      EncBcctr(12U, 2U, false),             // beqctr
      EncBcctr(20U, 0U, true),              // bctrl
      EncBcctr(4U, 2U, true),               // bnectrl
      (17U << 26U) | (2U << 5U) | 2U,       // sc 2
      EncD(3U, 0U, 3U, 0),                  // twi 0 (nop)
      EncD(3U, 0x15U, 3U, 42),              // twi conditional (LT|EQ|LGT)
      EncD(2U, 0x0AU, 3U, -1),              // tdi conditional (GT|LLT)
      EncX(31U, 0x04U, 3U, 4U, 4U),         // tw conditional
      EncX(31U, 0x1EU, 3U, 4U, 68U),        // td conditional
      EncD(3U, 31U, 0U, 0x16),              // twi 31 (unconditional trap)
  };

  hir::HIRBuilder builder;
  PpcFrontendOptions opts{};
  opts.optimize = true;
  opts.validate_hir = true;
  opts.enable_trace = true;
  const PpcTranslateResult slice_res =
      PpcFrontend::TranslateInstructionSlice(slice_code, 0x82007000U, builder, opts);
  REQUIRE(slice_res.ok);
  CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kCallExtern) == 1U);
  CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kComment) > 0U);

  // Part B: Full TranslateFunction() with Xbox 360 MSVC switch table + backward loop + fall-off.
  memory::Memory mem;
  REQUIRE(mem.Initialize());
  constexpr std::uint32_t k_code_base = 0x82020000U;
  constexpr std::uint32_t k_table_addr = 0x82021000U;
  REQUIRE(mem.AllocateAt(k_code_base, 0x10000U, memory::PageAccess::kExecuteReadWrite));

  // Switch function:
  //   0x00: cmplwi cr0, r3, 2
  //   0x04: bc 12, 1, +0x24     (bgt -> default at 0x28)
  //   0x08: lis r4, 0x8202
  //   0x0C: ori r4, r4, 0x1000
  //   0x10: rlwinm r5, r3, 2, 0, 29
  //   0x14: lwzx r6, r4, r5
  //   0x18: mtctr r6
  //   0x1C: bctr                (switch table -> 0x20, 0x24, 0x28)
  //   0x20: li r3, 10; blr
  //   0x28: li r3, 20; blr
  //   0x30: li r3, 30           (falls off end_addr -> emits tail call!)
  const std::vector<std::uint32_t> fn_words = {
      EncD(10U, 0U, 3U, 2),                                                  // 0x00
      EncBc(12U, 1U, 0x2C),                                                  // 0x04 -> 0x30
      EncD(15U, 4U, 0U, static_cast<std::int16_t>(0x8202)),                  // 0x08
      EncD(24U, 4U, 4U, 0x1000),                                             // 0x0C
      (21U << 26U) | (3U << 21U) | (5U << 16U) | (2U << 11U) | (29U << 1U),  // 0x10
      EncX(31U, 6U, 4U, 5U, 23U),                                            // 0x14
      EncSpr(6U, 9U, true, 467U),                                            // 0x18
      k_bctr,                                                                // 0x1C
      EncD(14U, 3U, 0U, 10),                                                 // 0x20
      k_blr,                                                                 // 0x24
      EncD(14U, 3U, 0U, 20),                                                 // 0x28
      k_blr,                                                                 // 0x2C
      EncD(14U, 3U, 0U, 30),                                                 // 0x30 (falls off!)
  };
  WriteWords(mem, k_code_base, fn_words);
  const std::array<std::uint32_t, 3> sw_table{
      k_code_base + 0x20U,
      k_code_base + 0x28U,
      k_code_base + 0x30U,
  };
  WriteWords(mem, k_table_addr, sw_table);

  opts.enable_trace = false;
  const PpcTranslateResult fn_res = PpcFrontend::TranslateFunction(
      mem, k_code_base, k_code_base + static_cast<std::uint32_t>(fn_words.size() * 4U), builder,
      opts);
  REQUIRE(fn_res.ok);
  REQUIRE(fn_res.instruction_count == fn_words.size());
  // Switch table dispatch keeps all 3 case targets alive even after ControlFlowSimplification!
  CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kReturn) >= 2U);
  CHECK(FindFirstHirOpcode(builder.Module(), hir::Opcode::kCallIndirect) != nullptr);
  // Fall-off-end block at 0x30 terminates cleanly via kTail | kNoReturn Call to end_addr.
  CHECK(FindFirstHirOpcode(builder.Module(), hir::Opcode::kCall) != nullptr);
}

TEST_CASE("PPC frontend rejects empty slices, misaligned PCs, and unknown opcodes cleanly",
          "[ppc][emit]") {
  hir::HIRBuilder builder;
  PpcFrontendOptions opts{};

  const PpcTranslateResult empty_res =
      PpcFrontend::TranslateInstructionSlice({}, 0x82000000U, builder, opts);
  CHECK_FALSE(empty_res.ok);
  CHECK_FALSE(empty_res.error.empty());

  const std::array<std::uint32_t, 1> misalign_code{k_blr};
  const PpcTranslateResult misalign_res =
      PpcFrontend::TranslateInstructionSlice(misalign_code, 0x82000002U, builder, opts);
  CHECK_FALSE(misalign_res.ok);

  const std::array<std::uint32_t, 2> unknown_code{0x00000000U, k_blr};
  const PpcTranslateResult unk_res =
      PpcFrontend::TranslateInstructionSlice(unknown_code, 0x82000000U, builder, opts);
  CHECK_FALSE(unk_res.ok);
  REQUIRE(unk_res.unimplemented_opcodes.size() == 1U);
  CHECK(unk_res.unimplemented_opcodes[0] == 0x00000000U);

  // Uninitialized Memory returns clean failure.
  memory::Memory uninit_mem;
  const PpcTranslateResult uninit_res =
      PpcFrontend::TranslateFunction(uninit_mem, 0x82000000U, 0x82000010U, builder, opts);
  CHECK_FALSE(uninit_res.ok);

  // Unconditional backward branch where entry_block is NOT lowest PC in slice (testing entry
  // ordering guarantee in TranslateCfgImpl).
  const std::array<std::uint32_t, 2> uncond_bc_slice{
      EncBc(20U, 0U, 4),  // unconditional bc -> next
      k_blr,
  };
  CHECK(PpcFrontend::TranslateInstructionSlice(uncond_bc_slice, 0x82000000U, builder, opts).ok);

  // Unconditional bc targeting external address (tail call).
  const std::array<std::uint32_t, 1> ext_bc_slice{
      EncBc(20U, 0U, 0x200),
  };
  CHECK(PpcFrontend::TranslateInstructionSlice(ext_bc_slice, 0x82000000U, builder, opts).ok);

  // Standalone bctrl / blr without extra instructions.
  const std::array<std::uint32_t, 2> bctrl_slice{k_bctrl, k_blr};
  CHECK(PpcFrontend::TranslateInstructionSlice(bctrl_slice, 0x82000000U, builder, opts).ok);
}

struct LiveHirSweepStats {
  std::string label;
  std::size_t function_count = 0U;
  std::uint64_t hir_blocks = 0U;
  std::uint64_t ppc_insns = 0U;
  std::size_t unimplemented_count = 0U;
  std::size_t validation_failures = 0U;
  double elapsed_sec = 0.0;
};

LiveHirSweepStats SweepModuleHir(const memory::Memory& mem, const kernel::XexModule& mod,
                                 const std::string& label) {
  LiveHirSweepStats stats{};
  stats.label = label;

  hir::HIRBuilder builder;
  PpcFrontendOptions opts{};
  opts.optimize = true;
  opts.validate_hir = true;

  const auto t0 = std::chrono::steady_clock::now();
  for (const kernel::PdataFunction& fn : mod.pdata_functions()) {
    if (fn.begin_address == 0U || fn.end_address <= fn.begin_address) {
      continue;
    }
    ++stats.function_count;
    const PpcTranslateResult res =
        PpcFrontend::TranslateFunction(mem, fn.begin_address, fn.end_address, builder, opts);
    stats.ppc_insns += res.instruction_count;
    stats.hir_blocks += res.block_count;
    stats.unimplemented_count += res.unimplemented_opcodes.size();
    if (!res.ok) {
      ++stats.validation_failures;
      if (stats.validation_failures <= 10U) {
        std::cout << "  [FAIL] " << label << " fn=0x" << std::hex << fn.begin_address << "..0x"
                  << fn.end_address << std::dec << ": " << res.error << "\n";
      }
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  stats.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
  return stats;
}

TEST_CASE("PPC live read-only retail corpus HIR-lowering and validation sweep (env-gated)",
          "[ppc][emit][live-corpus]") {
  const char* games_dir_env = std::getenv("XELLO_LIVE_GAMES_DIR");
  const char* sysupdate_dir_env = std::getenv("XELLO_LIVE_SYSTEM_UPDATE_DIR");
  if ((games_dir_env == nullptr || games_dir_env[0] == '\0') &&
      (sysupdate_dir_env == nullptr || sysupdate_dir_env[0] == '\0')) {
    SKIP("Set XELLO_LIVE_GAMES_DIR / XELLO_LIVE_SYSTEM_UPDATE_DIR to run live HIR sweep");
  }

  std::uint64_t total_funcs = 0U;
  std::uint64_t total_blocks = 0U;
  std::uint64_t total_insns = 0U;
  std::size_t total_unimpl = 0U;
  std::size_t total_val_fail = 0U;

  const auto report = [&](const LiveHirSweepStats& s) {
    std::cout << "[ppc-hir-sweep] " << s.label << ": funcs=" << s.function_count
              << " hir_blocks=" << s.hir_blocks << " ppc_insns=" << s.ppc_insns
              << " unimpl=" << s.unimplemented_count << " val_fail=" << s.validation_failures
              << " time=" << s.elapsed_sec << "s\n";
    total_funcs += s.function_count;
    total_blocks += s.hir_blocks;
    total_insns += s.ppc_insns;
    total_unimpl += s.unimplemented_count;
    total_val_fail += s.validation_failures;
  };

  if (games_dir_env != nullptr && games_dir_env[0] != '\0') {
    const std::filesystem::path games_dir(games_dir_env);
    REQUIRE(std::filesystem::exists(games_dir));

    std::vector<std::filesystem::path> isos;
    for (const auto& entry : std::filesystem::directory_iterator(games_dir)) {
      if (entry.is_regular_file() && entry.path().extension() == ".iso") {
        isos.push_back(entry.path());
      }
    }
    std::ranges::sort(isos);
    REQUIRE_FALSE(isos.empty());

    for (const auto& iso_path : isos) {
      vfs::VirtualFileSystem vfs;
      const vfs::AutoMountResult mount =
          vfs.AutoMountPackage(iso_path, vfs::kCdromDevicePath, /*host_dir_read_only=*/true);
      REQUIRE(mount.status == vfs::VfsStatus::kSuccess);

      memory::Memory mem;
      REQUIRE(mem.Initialize());

      kernel::XexModule mod;
      const kernel::XexLoadResult res = mod.LoadFromVfs(R"(game:\default.xex)", vfs, &mem);
      REQUIRE(res.ok());
      REQUIRE_FALSE(mod.pdata_functions().empty());

      report(SweepModuleHir(mem, mod, iso_path.filename().string()));
    }
  }

  if (sysupdate_dir_env != nullptr && sysupdate_dir_env[0] != '\0') {
    const std::filesystem::path dash_path = std::filesystem::path(sysupdate_dir_env) / "dash.xex";
    REQUIRE(std::filesystem::exists(dash_path));

    memory::Memory mem;
    REQUIRE(mem.Initialize());

    kernel::XexModule mod;
    const kernel::XexLoadResult res = mod.LoadFromHostFile(dash_path, &mem);
    REQUIRE(res.ok());
    REQUIRE_FALSE(mod.pdata_functions().empty());

    report(SweepModuleHir(mem, mod, "SystemUpdate/dash.xex"));
  }

  std::cout << "[ppc-hir-sweep] TOTAL: funcs=" << total_funcs << " hir_blocks=" << total_blocks
            << " ppc_insns=" << total_insns << " unimpl=" << total_unimpl
            << " val_fail=" << total_val_fail << "\n";
  REQUIRE(total_unimpl == 0U);
  REQUIRE(total_val_fail == 0U);
}

namespace {

// Minimal pure-C++ straight-line HIR interpreter for bit-exact PPC frontend semantic checks
// (verifies rotate-mask bitfields and single-precision FPU arithmetic independently of A64).
struct MiniHirState {
  PPCContext ctx{};
  std::unordered_map<std::uint32_t, std::uint64_t> values;
  std::unordered_map<std::uint32_t, std::uint8_t> carry_flags;

  std::uint64_t EvalVal(const hir::HIRValue* v) const {
    if (v->IsConstant()) {
      return v->ConstantMaskedUint64();
    }
    return values.at(v->ordinal);
  }

  std::int64_t EvalSigned(const hir::HIRValue* v) const {
    const std::uint32_t bits = hir::TypeBitSize(v->type);
    const std::uint64_t raw = EvalVal(v) & xello::base::BitMask<std::uint64_t>(bits);
    if (bits >= 64U) {
      return static_cast<std::int64_t>(raw);
    }
    const std::uint32_t sh = 64U - bits;
    return static_cast<std::int64_t>(raw << sh) >> sh;
  }

  double EvalF64(const hir::HIRValue* v) const { return std::bit_cast<double>(EvalVal(v)); }

  float EvalF32(const hir::HIRValue* v) const {
    return std::bit_cast<float>(static_cast<std::uint32_t>(EvalVal(v)));
  }

  void RunSingleBlock(const hir::HIRModule& mod) {
    REQUIRE(mod.BlockCount() == 1U);
    const auto* blk = mod.EntryBlock();
    for (const hir::HIRInstr* i = blk->instr_head; i != nullptr; i = i->next) {
      switch (i->opcode) {
        case hir::Opcode::kNop:
        case hir::Opcode::kComment:
        case hir::Opcode::kReturn:
          break;
        case hir::Opcode::kLoadContext: {
          const auto off = static_cast<std::size_t>(i->src1.offset);
          const std::uint32_t sz = hir::TypeByteSize(i->dest->type);
          std::uint64_t raw = 0ULL;
          std::memcpy(&raw, reinterpret_cast<const std::byte*>(&ctx) + off, sz);
          values[i->dest->ordinal] = raw;
          break;
        }
        case hir::Opcode::kStoreContext: {
          const auto off = static_cast<std::size_t>(i->src1.offset);
          const std::uint32_t sz = hir::TypeByteSize(i->src2.value->type);
          const std::uint64_t raw = EvalVal(i->src2.value);
          std::memcpy(reinterpret_cast<std::byte*>(&ctx) + off, &raw, sz);
          break;
        }
        case hir::Opcode::kAssign:
          values[i->dest->ordinal] = EvalVal(i->src1.value);
          break;
        case hir::Opcode::kTruncate: {
          const auto mask = xello::base::BitMask<std::uint64_t>(hir::TypeBitSize(i->dest->type));
          values[i->dest->ordinal] = EvalVal(i->src1.value) & mask;
          break;
        }
        case hir::Opcode::kZeroExtend: {
          const auto mask =
              xello::base::BitMask<std::uint64_t>(hir::TypeBitSize(i->src1.value->type));
          values[i->dest->ordinal] = EvalVal(i->src1.value) & mask;
          break;
        }
        case hir::Opcode::kAnd:
          values[i->dest->ordinal] = EvalVal(i->src1.value) & EvalVal(i->src2.value);
          break;
        case hir::Opcode::kOr:
          values[i->dest->ordinal] = EvalVal(i->src1.value) | EvalVal(i->src2.value);
          break;
        case hir::Opcode::kNot: {
          const auto mask = xello::base::BitMask<std::uint64_t>(hir::TypeBitSize(i->dest->type));
          values[i->dest->ordinal] = (~EvalVal(i->src1.value)) & mask;
          break;
        }
        case hir::Opcode::kAdd: {
          const std::uint32_t bits = hir::TypeBitSize(i->dest->type);
          const auto mask = xello::base::BitMask<std::uint64_t>(bits);
          const unsigned __int128 sum =
              static_cast<unsigned __int128>(EvalVal(i->src1.value) & mask) +
              static_cast<unsigned __int128>(EvalVal(i->src2.value) & mask);
          values[i->dest->ordinal] = static_cast<std::uint64_t>(sum) & mask;
          carry_flags[i->dest->ordinal] = static_cast<std::uint8_t>((sum >> bits) != 0U ? 1U : 0U);
          break;
        }
        case hir::Opcode::kSub: {
          const std::uint32_t bits = hir::TypeBitSize(i->dest->type);
          const auto mask = xello::base::BitMask<std::uint64_t>(bits);
          const std::uint64_t lhs = EvalVal(i->src1.value) & mask;
          const std::uint64_t rhs = EvalVal(i->src2.value) & mask;
          values[i->dest->ordinal] = (lhs - rhs) & mask;
          carry_flags[i->dest->ordinal] = static_cast<std::uint8_t>(lhs >= rhs ? 1U : 0U);
          break;
        }
        case hir::Opcode::kAddWithCarry: {
          const std::uint32_t bits = hir::TypeBitSize(i->dest->type);
          const auto mask = xello::base::BitMask<std::uint64_t>(bits);
          const std::uint64_t cin = (EvalVal(i->src3.value) != 0ULL) ? 1ULL : 0ULL;
          const unsigned __int128 sum =
              static_cast<unsigned __int128>(EvalVal(i->src1.value) & mask) +
              static_cast<unsigned __int128>(EvalVal(i->src2.value) & mask) +
              static_cast<unsigned __int128>(cin);
          values[i->dest->ordinal] = static_cast<std::uint64_t>(sum) & mask;
          carry_flags[i->dest->ordinal] = static_cast<std::uint8_t>((sum >> bits) != 0U ? 1U : 0U);
          break;
        }
        case hir::Opcode::kDidCarry:
          values[i->dest->ordinal] = carry_flags.at(i->src1.value->ordinal);
          break;
        case hir::Opcode::kShl: {
          const std::uint32_t bits = hir::TypeBitSize(i->dest->type);
          const auto mask = xello::base::BitMask<std::uint64_t>(bits);
          values[i->dest->ordinal] =
              (EvalVal(i->src1.value) << (EvalVal(i->src2.value) & (bits - 1U))) & mask;
          break;
        }
        case hir::Opcode::kSha: {
          const std::uint32_t bits = hir::TypeBitSize(i->dest->type);
          const auto mask = xello::base::BitMask<std::uint64_t>(bits);
          values[i->dest->ordinal] =
              static_cast<std::uint64_t>(EvalSigned(i->src1.value) >>
                                         (EvalVal(i->src2.value) & (bits - 1U))) &
              mask;
          break;
        }
        case hir::Opcode::kRotateLeft: {
          const int sh = static_cast<int>(EvalVal(i->src2.value));
          if (i->dest->type == hir::TypeName::kInt32) {
            values[i->dest->ordinal] =
                std::rotl(static_cast<std::uint32_t>(EvalVal(i->src1.value)), sh);
          } else {
            values[i->dest->ordinal] = std::rotl(EvalVal(i->src1.value), sh);
          }
          break;
        }
        case hir::Opcode::kBitfieldExtract: {
          const hir::BitfieldImm bf = hir::UnpackBitfieldImm(i->src2.imm_u64);
          const auto field_mask = xello::base::BitMask<std::uint64_t>(bf.width);
          const auto type_mask =
              xello::base::BitMask<std::uint64_t>(hir::TypeBitSize(i->dest->type));
          const std::uint64_t src = EvalVal(i->src1.value) & type_mask;
          values[i->dest->ordinal] = (((src >> bf.src_lsb) & field_mask) << bf.dst_lsb) & type_mask;
          break;
        }
        case hir::Opcode::kBitfieldInsert: {
          const hir::BitfieldImm bf = hir::UnpackBitfieldImm(i->src3.imm_u64);
          const auto field_mask = xello::base::BitMask<std::uint64_t>(bf.width);
          const auto type_mask =
              xello::base::BitMask<std::uint64_t>(hir::TypeBitSize(i->dest->type));
          const std::uint64_t dst_mask = (field_mask << bf.dst_lsb) & type_mask;
          const std::uint64_t base = EvalVal(i->src1.value) & type_mask;
          const std::uint64_t src = EvalVal(i->src2.value) & type_mask;
          const std::uint64_t ins = (((src >> bf.src_lsb) & field_mask) << bf.dst_lsb) & type_mask;
          values[i->dest->ordinal] = (base & ~dst_mask) | ins;
          break;
        }
        case hir::Opcode::kCompareSlt:
          values[i->dest->ordinal] =
              (EvalSigned(i->src1.value) < EvalSigned(i->src2.value)) ? 1ULL : 0ULL;
          break;
        case hir::Opcode::kCompareSgt:
          values[i->dest->ordinal] =
              (EvalSigned(i->src1.value) > EvalSigned(i->src2.value)) ? 1ULL : 0ULL;
          break;
        case hir::Opcode::kCompareEq: {
          const auto mask =
              xello::base::BitMask<std::uint64_t>(hir::TypeBitSize(i->src1.value->type));
          values[i->dest->ordinal] =
              ((EvalVal(i->src1.value) & mask) == (EvalVal(i->src2.value) & mask)) ? 1ULL : 0ULL;
          break;
        }
        case hir::Opcode::kSelect: {
          const auto mask = xello::base::BitMask<std::uint64_t>(hir::TypeBitSize(i->dest->type));
          values[i->dest->ordinal] =
              ((EvalVal(i->src1.value) != 0ULL) ? EvalVal(i->src2.value) : EvalVal(i->src3.value)) &
              mask;
          break;
        }
        case hir::Opcode::kConvert: {
          if (i->src1.value->type == hir::TypeName::kFloat64 &&
              i->dest->type == hir::TypeName::kFloat32) {
            const auto f = static_cast<float>(EvalF64(i->src1.value));
            values[i->dest->ordinal] = std::bit_cast<std::uint32_t>(f);
          } else if (i->src1.value->type == hir::TypeName::kFloat32 &&
                     i->dest->type == hir::TypeName::kFloat64) {
            const auto d = static_cast<double>(EvalF32(i->src1.value));
            values[i->dest->ordinal] = std::bit_cast<std::uint64_t>(d);
          } else {
            FAIL("Unexpected kConvert types in MiniHirState");
          }
          break;
        }
        case hir::Opcode::kFpAdd:
          values[i->dest->ordinal] =
              std::bit_cast<std::uint64_t>(EvalF64(i->src1.value) + EvalF64(i->src2.value));
          break;
        case hir::Opcode::kFpSub:
          values[i->dest->ordinal] =
              std::bit_cast<std::uint64_t>(EvalF64(i->src1.value) - EvalF64(i->src2.value));
          break;
        case hir::Opcode::kFpMul:
          values[i->dest->ordinal] =
              std::bit_cast<std::uint64_t>(EvalF64(i->src1.value) * EvalF64(i->src2.value));
          break;
        case hir::Opcode::kFpDiv:
          values[i->dest->ordinal] =
              std::bit_cast<std::uint64_t>(EvalF64(i->src1.value) / EvalF64(i->src2.value));
          break;
        case hir::Opcode::kFpMulAdd:
          values[i->dest->ordinal] = std::bit_cast<std::uint64_t>(
              std::fma(EvalF64(i->src1.value), EvalF64(i->src2.value), EvalF64(i->src3.value)));
          break;
        case hir::Opcode::kFpMulSub:
          values[i->dest->ordinal] = std::bit_cast<std::uint64_t>(
              std::fma(EvalF64(i->src1.value), EvalF64(i->src2.value), -EvalF64(i->src3.value)));
          break;
        case hir::Opcode::kFpNeg:
          if (i->dest->type == hir::TypeName::kFloat32) {
            values[i->dest->ordinal] = std::bit_cast<std::uint32_t>(-EvalF32(i->src1.value));
          } else {
            values[i->dest->ordinal] = std::bit_cast<std::uint64_t>(-EvalF64(i->src1.value));
          }
          break;
        case hir::Opcode::kFpSqrt:
          values[i->dest->ordinal] =
              std::bit_cast<std::uint64_t>(std::sqrt(EvalF64(i->src1.value)));
          break;
        default:
          FAIL("Unhandled opcode in MiniHirState: " << hir::OpcodeName(i->opcode));
      }
    }
  }
};

constexpr std::uint64_t RefPpcMask64(std::uint32_t mb, std::uint32_t me) noexcept {
  const std::uint64_t m_begin = (~0ULL) >> (mb & 63U);
  const std::uint64_t m_end = (~0ULL) << (63U - (me & 63U));
  return (mb <= me) ? (m_begin & m_end) : (m_begin | m_end);
}

constexpr std::uint32_t EncMForm(std::uint32_t op, std::uint32_t rs, std::uint32_t ra,
                                 std::uint32_t sh, std::uint32_t mb, std::uint32_t me,
                                 bool rc = false) noexcept {
  return (op << 26U) | ((rs & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | ((sh & 0x1FU) << 11U) |
         ((mb & 0x1FU) << 6U) | ((me & 0x1FU) << 1U) | (rc ? 1U : 0U);
}

constexpr std::uint32_t EncMdForm(std::uint32_t rs, std::uint32_t ra, std::uint32_t sh,
                                  std::uint32_t mb_or_me, std::uint32_t xo,
                                  bool rc = false) noexcept {
  const std::uint32_t sh_lo = sh & 0x1FU;
  const std::uint32_t sh_hi = (sh >> 5U) & 1U;
  const std::uint32_t m_split = ((mb_or_me & 0x1FU) << 1U) | ((mb_or_me >> 5U) & 1U);
  return (30U << 26U) | ((rs & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | (sh_lo << 11U) |
         (m_split << 5U) | ((xo & 0x7U) << 2U) | (sh_hi << 1U) | (rc ? 1U : 0U);
}

}  // namespace

TEST_CASE("CPU-OPT-1: Exhaustive PPC rotate-mask lowering matches PowerISA 2.02 bit-for-bit",
          "[ppc][emit][bitfield]") {
  constexpr std::array<std::uint64_t, 3> k_src_vals{
      0xDEADBEEFCAFEBABEULL,
      0x800000017FFFFFFEULL,
      0x0123456789ABCDEFULL,
  };
  constexpr std::uint64_t k_init_ra = 0xFEDCBA9876543210ULL;

  hir::HIRBuilder builder;
  PpcFrontendOptions opts{};
  opts.optimize = true;
  opts.validate_hir = true;

  // 1. Sweep rlwinm & rlwimi across representative & boundary (sh, mb, me) tuples.
  constexpr std::array<std::uint32_t, 7> k_sh32{0U, 1U, 4U, 15U, 20U, 28U, 31U};
  constexpr std::array<std::uint32_t, 7> k_m32{0U, 1U, 8U, 15U, 24U, 27U, 31U};

  std::size_t rlwinm_bf_count = 0U;
  std::size_t rlwimi_bf_count = 0U;

  for (const std::uint32_t sh : k_sh32) {
    for (const std::uint32_t mb : k_m32) {
      for (const std::uint32_t me : k_m32) {
        const std::uint64_t mask64 = RefPpcMask64(mb + 32U, me + 32U);
        const bool non_wrap = (mb <= me);
        const std::uint32_t dst_lsb = 31U - me;
        const std::uint32_t width = non_wrap ? ((me - mb) + 1U) : 0U;
        const std::uint32_t src_lsb = (dst_lsb + 32U - sh) & 31U;
        const bool expect_bfm =
            non_wrap && (src_lsb + width <= 32U) && (dst_lsb == 0U || src_lsb == 0U);

        // rlwinm (with Rc=1 on sh==4 to also verify CR0 accuracy!)
        {
          const bool rc = (sh == 4U && mb == 0U && me == 27U);
          const std::array<std::uint32_t, 2> slice{EncMForm(21U, 4U, 3U, sh, mb, me, rc), k_blr};
          const PpcTranslateResult tr =
              PpcFrontend::TranslateInstructionSlice(slice, 0x82010000U, builder, opts);
          REQUIRE(tr.ok);

          if (non_wrap && sh == 0U) {
            CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kRotateLeft) == 0U);
            CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kAnd) == 1U);
          } else if (expect_bfm) {
            CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kBitfieldExtract) == 1U);
            CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kRotateLeft) == 0U);
            CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kAnd) == 0U);
            ++rlwinm_bf_count;
          }

          for (const std::uint64_t rs : k_src_vals) {
            MiniHirState st;
            st.ctx.r[4] = rs;
            st.ctx.r[3] = k_init_ra;
            st.RunSingleBlock(builder.Module());

            const std::uint32_t rot32 =
                std::rotl(static_cast<std::uint32_t>(rs), static_cast<int>(sh));
            const std::uint64_t wide =
                (static_cast<std::uint64_t>(rot32) << 32U) | static_cast<std::uint64_t>(rot32);
            const std::uint64_t expected = wide & mask64;
            REQUIRE(st.ctx.r[3] == expected);
            if (rc) {
              const auto sres = static_cast<std::int32_t>(static_cast<std::uint32_t>(expected));
              const std::uint32_t exp_cr0 =
                  (sres < 0 ? 8U : 0U) | (sres > 0 ? 4U : 0U) | (sres == 0 ? 2U : 0U);
              CHECK(st.ctx.cr_fields[0] == exp_cr0);
            }
          }
        }

        // rlwimi (verify rA[63:32] preservation for all mb <= me and replication for mb > me!)
        {
          const std::array<std::uint32_t, 2> slice{EncMForm(20U, 4U, 3U, sh, mb, me, false), k_blr};
          const PpcTranslateResult tr =
              PpcFrontend::TranslateInstructionSlice(slice, 0x82010100U, builder, opts);
          REQUIRE(tr.ok);

          if (expect_bfm) {
            CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kBitfieldInsert) == 1U);
            CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kRotateLeft) == 0U);
            CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kAnd) == 0U);
            CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kOr) == 0U);
            ++rlwimi_bf_count;
          }

          for (const std::uint64_t rs : k_src_vals) {
            MiniHirState st;
            st.ctx.r[4] = rs;
            st.ctx.r[3] = k_init_ra;
            st.RunSingleBlock(builder.Module());

            const std::uint32_t rot32 =
                std::rotl(static_cast<std::uint32_t>(rs), static_cast<int>(sh));
            const std::uint64_t wide =
                (static_cast<std::uint64_t>(rot32) << 32U) | static_cast<std::uint64_t>(rot32);
            const std::uint64_t expected = (wide & mask64) | (k_init_ra & ~mask64);
            REQUIRE(st.ctx.r[3] == expected);
          }
        }
      }
    }
  }
  CHECK(rlwinm_bf_count >= 25U);
  CHECK(rlwimi_bf_count >= 30U);

  // 2. Sweep 64-bit rldicl (xo=0), rldicr (xo=1), rldic (xo=2), rldimi (xo=3).
  constexpr std::array<std::uint32_t, 7> k_sh64{0U, 1U, 7U, 31U, 32U, 48U, 63U};
  constexpr std::array<std::uint32_t, 7> k_m64{0U, 1U, 15U, 31U, 32U, 48U, 63U};
  std::size_t rld_extract_count = 0U;
  std::size_t rld_insert_count = 0U;

  for (const std::uint32_t xo : {0U, 1U, 2U, 3U}) {
    for (const std::uint32_t sh : k_sh64) {
      for (const std::uint32_t m : k_m64) {
        const std::array<std::uint32_t, 2> slice{EncMdForm(4U, 3U, sh, m, xo, false), k_blr};
        const PpcTranslateResult tr =
            PpcFrontend::TranslateInstructionSlice(slice, 0x82010200U, builder, opts);
        REQUIRE(tr.ok);

        rld_extract_count += CountHirOpcode(builder.Module(), hir::Opcode::kBitfieldExtract);
        rld_insert_count += CountHirOpcode(builder.Module(), hir::Opcode::kBitfieldInsert);

        const std::uint32_t mb = (xo == 1U) ? 0U : m;
        const std::uint32_t me = (xo == 0U) ? 63U : ((xo == 1U) ? m : (63U - sh));
        const std::uint64_t mask = RefPpcMask64(mb, me);

        for (const std::uint64_t rs : k_src_vals) {
          MiniHirState st;
          st.ctx.r[4] = rs;
          st.ctx.r[3] = k_init_ra;
          st.RunSingleBlock(builder.Module());

          const std::uint64_t rot = std::rotl(rs, static_cast<int>(sh));
          const std::uint64_t expected =
              (xo == 3U) ? ((rot & mask) | (k_init_ra & ~mask)) : (rot & mask);
          REQUIRE(st.ctx.r[3] == expected);
        }
      }
    }
  }
  CHECK(rld_extract_count > 30U);
  CHECK(rld_insert_count > 15U);
}

TEST_CASE("CPU-OPT-2 & CPU-OPT-5: Real PPC big-endian LL/SC loops fuse into FEAT_LSE atomics",
          "[ppc][emit][atomic]") {
  hir::HIRBuilder builder;
  PpcFrontendOptions opts{};
  opts.optimize = true;
  opts.validate_hir = true;

  // Helper: encode `bne- -12` (BO=4, BI=2 [CR0.EQ], rel=-12).
  constexpr std::uint32_t k_bne_loop = EncBc(4U, 2U, -12);
  constexpr std::uint32_t k_lwarx_r5_r3 = EncX(31U, 5U, 0U, 3U, 20U);
  constexpr std::uint32_t k_stwcx_r6_r3 = EncX(31U, 6U, 0U, 3U, 150U);
  constexpr std::uint32_t k_stwcx_r5_r3 = EncX(31U, 5U, 0U, 3U, 150U);
  constexpr std::uint32_t k_ldarx_r5_r3 = EncX(31U, 5U, 0U, 3U, 84U);
  constexpr std::uint32_t k_stdcx_r6_r3 = EncX(31U, 6U, 0U, 3U, 214U);

  auto verify_fuses = [&](const std::array<std::uint32_t, 5>& code, hir::Opcode expected_op,
                          hir::TypeName expected_type) {
    const PpcTranslateResult tr =
        PpcFrontend::TranslateInstructionSlice(code, 0x82020000U, builder, opts);
    REQUIRE(tr.ok);
    CHECK(CountHirOpcode(builder.Module(), expected_op) == 1U);
    CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kLoadAcquireReserve) == 0U);
    CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kStoreReleaseConditional) == 0U);
    const hir::HIRInstr* fused = FindFirstHirOpcode(builder.Module(), expected_op);
    REQUIRE(fused != nullptr);
    CHECK(hir::HasMemFlag(static_cast<hir::MemFlags>(fused->flags), hir::MemFlags::kBigEndian));
    CHECK(fused->dest->type == expected_type);
  };

  // InterlockedIncrement: lwarx r5, 0, r3; addi r6, r5, 1; stwcx. r6, 0, r3; bne- -12; blr
  verify_fuses({k_lwarx_r5_r3, EncD(14U, 6U, 5U, 1), k_stwcx_r6_r3, k_bne_loop, k_blr},
               hir::Opcode::kAtomicAdd, hir::TypeName::kInt32);

  // In-place InterlockedDecrement: lwarx r5, 0, r3; addi r5, r5, -1; stwcx. r5, 0, r3; bne-; blr
  verify_fuses({k_lwarx_r5_r3, EncD(14U, 5U, 5U, -1), k_stwcx_r5_r3, k_bne_loop, k_blr},
               hir::Opcode::kAtomicAdd, hir::TypeName::kInt32);

  // Bitmask OR: lwarx r5, 0, r3; ori r6, r5, 0x80; stwcx. r6, 0, r3; bne- -12; blr
  verify_fuses({k_lwarx_r5_r3, EncD(24U, 5U, 6U, 0x80), k_stwcx_r6_r3, k_bne_loop, k_blr},
               hir::Opcode::kAtomicOr, hir::TypeName::kInt32);

  // Bitmask AND: lwarx r5, 0, r3; and r6, r5, r4; stwcx. r6, 0, r3; bne- -12; blr
  verify_fuses({k_lwarx_r5_r3, EncX(31U, 5U, 6U, 4U, 28U), k_stwcx_r6_r3, k_bne_loop, k_blr},
               hir::Opcode::kAtomicAnd, hir::TypeName::kInt32);

  // Bitmask ANDC: lwarx r5, 0, r3; andc r6, r5, r4; stwcx. r6, 0, r3; bne- -12; blr
  verify_fuses({k_lwarx_r5_r3, EncX(31U, 5U, 6U, 4U, 60U), k_stwcx_r6_r3, k_bne_loop, k_blr},
               hir::Opcode::kAtomicAnd, hir::TypeName::kInt32);

  // Bitmask XOR: lwarx r5, 0, r3; xori r6, r5, 0xFF; stwcx. r6, 0, r3; bne- -12; blr
  verify_fuses({k_lwarx_r5_r3, EncD(26U, 5U, 6U, 0xFF), k_stwcx_r6_r3, k_bne_loop, k_blr},
               hir::Opcode::kAtomicXor, hir::TypeName::kInt32);

  // 64-bit ldarx + or + stdcx. -> 64-bit kAtomicOr.be
  verify_fuses({k_ldarx_r5_r3, EncX(31U, 5U, 6U, 4U, 444U), k_stdcx_r6_r3, k_bne_loop, k_blr},
               hir::Opcode::kAtomicOr, hir::TypeName::kInt64);

  // Negative safety test: addic writes XER.CA (DidCarry) -> MUST NOT fuse!
  const std::array<std::uint32_t, 5> addic_loop{
      k_lwarx_r5_r3, EncD(12U, 6U, 5U, 1),  // addic r6, r5, 1 (sets XER.CA via DidCarry!)
      k_stwcx_r6_r3, k_bne_loop,           k_blr,
  };
  const PpcTranslateResult tr_carry =
      PpcFrontend::TranslateInstructionSlice(addic_loop, 0x82020100U, builder, opts);
  REQUIRE(tr_carry.ok);
  CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kAtomicAdd) == 0U);
  CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kLoadAcquireReserve) == 1U);
}

TEST_CASE("M-4: Single-precision PPC FPU ops compute in full f64 and round once (no double-round)",
          "[ppc][emit][fpu][m4]") {
  hir::HIRBuilder builder;
  PpcFrontendOptions opts{};
  opts.optimize = false;
  opts.validate_hir = true;

  auto run_fpu = [&](std::uint32_t raw_insn, double fa, double fb, double fc) -> double {
    const std::array<std::uint32_t, 2> slice{raw_insn, k_blr};
    const PpcTranslateResult tr =
        PpcFrontend::TranslateInstructionSlice(slice, 0x82030000U, builder, opts);
    REQUIRE(tr.ok);

    // Structural M-4 check: every kFpAdd/Sub/Mul/Div/MulAdd/MulSub operates directly on kFloat64,
    // and only a single (f64->f32, f32->f64) rounding pair follows.
    std::size_t f64_to_f32_count = 0U;
    std::size_t f32_to_f64_count = 0U;
    for (const hir::HIRBlock* blk = builder.Module().EntryBlock(); blk != nullptr;
         blk = blk->next) {
      for (const hir::HIRInstr* ins = blk->instr_head; ins != nullptr; ins = ins->next) {
        if (ins->opcode == hir::Opcode::kFpAdd || ins->opcode == hir::Opcode::kFpSub ||
            ins->opcode == hir::Opcode::kFpMul || ins->opcode == hir::Opcode::kFpDiv ||
            ins->opcode == hir::Opcode::kFpMulAdd || ins->opcode == hir::Opcode::kFpMulSub ||
            ins->opcode == hir::Opcode::kFpSqrt) {
          CHECK(ins->dest->type == hir::TypeName::kFloat64);
        } else if (ins->opcode == hir::Opcode::kConvert) {
          if (ins->src1.value->type == hir::TypeName::kFloat64 &&
              ins->dest->type == hir::TypeName::kFloat32) {
            ++f64_to_f32_count;
          } else if (ins->src1.value->type == hir::TypeName::kFloat32 &&
                     ins->dest->type == hir::TypeName::kFloat64) {
            ++f32_to_f64_count;
          }
        }
      }
    }
    CHECK(f64_to_f32_count == 1U);
    CHECK(f32_to_f64_count == 1U);

    MiniHirState st;
    st.ctx.f[2] = fa;
    st.ctx.f[3] = fb;
    st.ctx.f[4] = fc;
    st.RunSingleBlock(builder.Module());
    return st.ctx.f[1];
  };

  // Double-rounding witness: float32 has 23 mantissa bits (FLT_EPSILON = 2^-23).
  // a = 1.0 + 2^-24 is exact in f64, and rounds to even (1.0f) if pre-converted to f32;
  // adding b = 2^-24 in f32 would stay at 1.0f, whereas full f64 computes 1.0 + 2^-23 (exact f32!).
  const double two_m24 = std::ldexp(1.0, -24);
  const double two_m23 = std::ldexp(1.0, -23);
  CHECK(run_fpu(EncA(59U, 1U, 2U, 3U, 0U, 21U), 1.0 + two_m24, two_m24, 0.0) == (1.0 + two_m23));
  CHECK(run_fpu(EncA(59U, 1U, 2U, 3U, 0U, 20U), 1.0 + two_m24, -two_m24, 0.0) == (1.0 + two_m23));

  // Premature overflow/underflow witnesses: 2^130 > FLT_MAX (~2^128) and 2^-130 < FLT_MIN
  // (~2^-126), both exact powers of 2 in f64 so pre-converting to f32 would yield Inf/NaN/0!
  const double big = std::ldexp(1.0, 130);
  const double tiny = std::ldexp(1.0, -130);
  CHECK(run_fpu(EncA(59U, 1U, 2U, 3U, 0U, 21U), big, -big, 0.0) == 0.0);                 // fadds
  CHECK(run_fpu(EncA(59U, 1U, 2U, 3U, 0U, 20U), big, big, 0.0) == 0.0);                  // fsubs
  CHECK(run_fpu(EncA(59U, 1U, 2U, 0U, 4U, 25U), big, 0.0, tiny) == 1.0);                 // fmuls
  CHECK(run_fpu(EncA(59U, 1U, 2U, 3U, 0U, 18U), big, big, 0.0) == 1.0);                  // fdivs
  CHECK(run_fpu(EncA(59U, 1U, 2U, 3U, 4U, 29U), big, 2.0, tiny) == 3.0);                 // fmadds
  CHECK(run_fpu(EncA(59U, 1U, 2U, 3U, 4U, 28U), big, 1.0, tiny) == 0.0);                 // fmsubs
  CHECK(run_fpu(EncA(59U, 1U, 2U, 3U, 4U, 31U), big, 2.0, tiny) == -3.0);                // fnmadds
  CHECK(run_fpu(EncA(59U, 1U, 2U, 3U, 4U, 30U), big, 4.0, tiny) == 3.0);                 // fnmsubs
  CHECK(run_fpu(EncA(59U, 1U, 0U, 3U, 0U, 22U), 0.0, big, 0.0) == std::ldexp(1.0, 65));  // fsqrts
}

TEST_CASE("MSR[SF]=0 32-bit XER.CA: Diablo III (*p != -1) idiom and all carrying/extended ops",
          "[ppc][emit][alu][xer_ca]") {
  hir::HIRBuilder builder;

  // 1. Retail Xbox 360 MSVC (*r25 != -1) idiom (Diablo III 0x82827394..0x828273C4):
  //    lwz r11, 0(r25) -> zero-extended 32-bit value in r11
  //    addi   r11, r11, 1      ; if *r25 == -1 -> r11 = 0x00000001_00000000 (low 32b == 0)
  //    addic  r9, r11, -1      ; r9 = 0x00000000_FFFFFFFF; 32-bit XER.CA = 0 iff low32(r11) == 0
  //    subfe. r23, r9, r11     ; r23 = ~r9 + r11 + CA = CA (0 iff *r25 == -1, 1 otherwise)
  const std::array<std::uint32_t, 4> msvc_ne_neg1{
      EncD(14U, 11U, 11U, 1),               // addi   r11, r11, 1
      EncD(12U, 9U, 11U, -1),               // addic  r9, r11, -1
      EncX(31U, 23U, 9U, 11U, 136U, true),  // subfe. r23, r9, r11
      k_blr,
  };
  for (const bool optimize : {false, true}) {
    PpcFrontendOptions opts{};
    opts.optimize = optimize;
    opts.validate_hir = true;
    const PpcTranslateResult tr =
        PpcFrontend::TranslateInstructionSlice(msvc_ne_neg1, 0x828273A4U, builder, opts);
    REQUIRE(tr.ok);

    const std::array<std::uint32_t, 6> probe_words{0xFFFFFFFFU, 0x00000000U, 0xFFFFFFFEU,
                                                   0x00000001U, 0x7FFFFFFFU, 0x80000000U};
    for (const std::uint32_t w : probe_words) {
      MiniHirState st;
      st.ctx.r[11] = static_cast<std::uint64_t>(w);  // Zero-extended as produced by lwz.
      st.RunSingleBlock(builder.Module());

      const bool is_neg1 = (w == 0xFFFFFFFFU);
      CHECK(st.ctx.r[11] == static_cast<std::uint64_t>(w) + 1ULL);
      CHECK(st.ctx.r[9] == static_cast<std::uint64_t>(w));
      CHECK(st.ctx.r[23] == (is_neg1 ? 0ULL : 1ULL));
      CHECK(st.ctx.xer_ca == (is_neg1 ? 0U : 1U));
      CHECK(st.ctx.cr_fields[0] == (is_neg1 ? cr_eq_mask : cr_gt_mask));
    }
  }

  // 2. Verify all 11 carrying/extended instructions keep 64-bit GPR outputs while updating XER.CA
  //    from carry out of bit 32 (MSR[SF]=0) even when upper 32 bits differ from low 32 bits.
  auto run_one = [&](std::uint32_t raw_insn, std::uint64_t ra, std::uint64_t rb,
                     std::uint8_t ca_in) -> MiniHirState {
    PpcFrontendOptions opts{};
    opts.optimize = false;
    opts.validate_hir = true;
    const std::array<std::uint32_t, 2> slice{raw_insn, k_blr};
    const PpcTranslateResult tr =
        PpcFrontend::TranslateInstructionSlice(slice, 0x82040000U, builder, opts);
    REQUIRE(tr.ok);
    MiniHirState st;
    st.ctx.r[3] = ra;
    st.ctx.r[4] = rb;
    st.ctx.xer_ca = ca_in;
    st.RunSingleBlock(builder.Module());
    return st;
  };

  // addic / addic.: 0x1_00000000 + (-1) -> 0x0_FFFFFFFF, 32-bit CA=0 & 32-bit CR0=LT (-1 < 0)!
  {
    const auto st = run_one(EncD(13U, 5U, 3U, -1), 0x0000000100000000ULL, 0ULL, 1U);
    CHECK(st.ctx.r[5] == 0x00000000FFFFFFFFULL);
    CHECK(st.ctx.xer_ca == 0U);
    CHECK(st.ctx.cr_fields[0] == cr_lt_mask);  // MSR[SF]=0 signed 32-bit CR0 < 0
  }
  // Gears of War 2 (4D53082D, 0x82355DA4): `subf. r5, r3, r4` where r4=0, r3=1 -> 0x0_FFFFFFFF
  // (when r4 had upper32=1, r5=0x0_FFFFFFFF) must set CR0=LT (< 0) under MSR[SF]=0, NOT GT!
  {
    const auto st = run_one(EncX(31U, 5U, 3U, 4U, 40U, true), 1ULL, 0x0000000100000000ULL, 0U);
    CHECK(st.ctx.r[5] == 0x00000000FFFFFFFFULL);
    CHECK(st.ctx.cr_fields[0] == cr_lt_mask);
  }
  // `andis. r5, r3, 0x8000` on 0x00000000_80001234 -> 0x0_80000000 -> MSR[SF]=0 CR0=LT!
  {
    const auto st = run_one(EncD(29U, 3U, 5U, -0x8000), 0x0000000080001234ULL, 0ULL, 0U);
    CHECK(st.ctx.r[5] == 0x0000000080000000ULL);
    CHECK(st.ctx.cr_fields[0] == cr_lt_mask);
  }
  // 64-bit `rldicr.` with upper32 non-zero and low32 == 0 -> MSR[SF]=0 CR0=EQ!
  {
    const std::uint32_t rldicr_dot =
        (30U << 26U) | (3U << 21U) | (5U << 16U) | (0U << 11U) | (31U << 6U) | (1U << 2U) | 1U;
    const auto st = run_one(rldicr_dot, 0x1234567800000000ULL, 0ULL, 0U);
    CHECK(st.ctx.r[5] == 0x1234567800000000ULL);
    CHECK(st.ctx.cr_fields[0] == cr_eq_mask);
  }
  // subfic: 0 - 0x1_00000000 -> -0x1_00000000, 32-bit CA=(0 >=u 0)=1 (64-bit would be 0!)
  {
    const auto st = run_one(EncD(8U, 5U, 3U, 0), 0x0000000100000000ULL, 0ULL, 0U);
    CHECK(st.ctx.r[5] == 0xFFFFFFFF00000000ULL);
    CHECK(st.ctx.xer_ca == 1U);
  }
  // addc: 0xF0F00000_00000005 + 0x0FF00000_0000000A -> wraps 64b, but 5+10 does NOT carry 32b!
  {
    const auto st =
        run_one(EncX(31U, 5U, 3U, 4U, 10U), 0xF0F0000000000005ULL, 0x0FF000000000000AULL, 1U);
    CHECK(st.ctx.r[5] == (0xF0F0000000000005ULL + 0x0FF000000000000AULL));
    CHECK(st.ctx.xer_ca == 0U);
  }
  // addc: 0x00000000_FFFFFFFF + 1 -> does NOT wrap 64b, DOES carry 32b!
  {
    const auto st =
        run_one(EncX(31U, 5U, 3U, 4U, 10U), 0x00000000FFFFFFFFULL, 0x0000000000000001ULL, 0U);
    CHECK(st.ctx.r[5] == 0x0000000100000000ULL);
    CHECK(st.ctx.xer_ca == 1U);
  }
  // subfc: r4(0x0FF0..._000A) - r3(0xF0F0..._0005) -> 10 >=u 5 -> 32-bit CA=1!
  {
    const auto st =
        run_one(EncX(31U, 5U, 3U, 4U, 8U), 0xF0F0000000000005ULL, 0x0FF000000000000AULL, 0U);
    CHECK(st.ctx.r[5] == (0x0FF000000000000AULL - 0xF0F0000000000005ULL));
    CHECK(st.ctx.xer_ca == 1U);
  }
  // adde: 0x00000000_FFFFFFFF + 0 + CA=1 -> 0x1_00000000, 32-bit CA=1!
  {
    const auto st = run_one(EncX(31U, 5U, 3U, 4U, 138U), 0x00000000FFFFFFFFULL, 0ULL, 1U);
    CHECK(st.ctx.r[5] == 0x0000000100000000ULL);
    CHECK(st.ctx.xer_ca == 1U);
  }
  // addze: 0x00000000_FFFFFFFF + 0 + CA=1 -> 0x1_00000000, 32-bit CA=1!
  {
    const auto st = run_one(EncX(31U, 5U, 3U, 0U, 202U), 0x00000000FFFFFFFFULL, 0ULL, 1U);
    CHECK(st.ctx.r[5] == 0x0000000100000000ULL);
    CHECK(st.ctx.xer_ca == 1U);
  }
  // addme: 0x00000001_00000000 + (-1) + CA=0 -> 0x0_FFFFFFFF, 32-bit CA=0!
  {
    const auto st = run_one(EncX(31U, 5U, 3U, 0U, 234U), 0x0000000100000000ULL, 0ULL, 0U);
    CHECK(st.ctx.r[5] == 0x00000000FFFFFFFFULL);
    CHECK(st.ctx.xer_ca == 0U);
  }
  // subfze: ~0x00000001_00000000 + 0 + CA=1 -> ~0x1_00000000 + 1; low32(~0 + 1) carries 32b!
  {
    const auto st = run_one(EncX(31U, 5U, 3U, 0U, 200U), 0x0000000100000000ULL, 0ULL, 1U);
    CHECK(st.ctx.r[5] == (~0x0000000100000000ULL + 1ULL));
    CHECK(st.ctx.xer_ca == 1U);
  }
  // subfme: ~0x00000000_FFFFFFFF + (-1) + CA=0 -> low32(0 + 0xFFFFFFFF + 0) -> 32-bit CA=0!
  {
    const auto st = run_one(EncX(31U, 5U, 3U, 0U, 232U), 0x00000000FFFFFFFFULL, 0ULL, 0U);
    CHECK(st.ctx.r[5] == (~0x00000000FFFFFFFFULL - 1ULL));
    CHECK(st.ctx.xer_ca == 0U);
  }
}

TEST_CASE("VMX128 vpermwi128, vupkd3d128, and vpkd3d128 HIR lowering matches Xenon hardware",
          "[ppc][emit][vmx128][d3d]") {
  hir::HIRBuilder builder;
  PpcFrontendOptions opts{};
  opts.optimize = false;
  opts.validate_hir = true;

  // 1. Authentic Xbox 360 XMMatrixIdentity vpermwi128 words emit exact VecSwizzle masks selecting
  //    (W,Z,Z,Z), (Z,W,Z,Z), (Z,Z,W,Z), (Z,Z,Z,W) from v60 = (3.0, 3.0, 0.0, 1.0).
  const std::array<std::pair<std::uint32_t, std::uint8_t>, 4> identity_rows = {{
      {0x1BEAE3D5U, 0xABU},  // perm=0xEA (3,2,2,2) -> swiz [W=2,Z=2,Y=2,X=3] = 0b10_10_10_11 = 0xAB
      {0x1BDAE355U, 0xAEU},  // perm=0xBA (2,3,2,2) -> swiz [W=2,Z=2,Y=3,X=2] = 0b10_10_11_10 = 0xAE
      {0x1BAEE355U, 0xBAU},  // perm=0xAE (2,2,3,2) -> swiz [W=2,Z=3,Y=2,X=2] = 0b10_11_10_10 = 0xBA
      {0x1B8BE355U, 0xEAU},  // perm=0xAB (2,2,2,3) -> swiz [W=3,Z=2,Y=2,X=2] = 0b11_10_10_10 = 0xEA
  }};
  for (const auto& [raw_word, expected_swiz] : identity_rows) {
    const std::array<std::uint32_t, 2> slice{raw_word, k_blr};
    const PpcTranslateResult tr =
        PpcFrontend::TranslateInstructionSlice(slice, 0x82090338U, builder, opts);
    REQUIRE(tr.ok);
    const hir::HIRInstr* swiz_ins = nullptr;
    for (const hir::HIRInstr* ins = builder.Module().EntryBlock()->instr_head; ins != nullptr;
         ins = ins->next) {
      if (ins->opcode == hir::Opcode::kVecSwizzle) {
        swiz_ins = ins;
      }
    }
    REQUIRE(swiz_ins != nullptr);
    CHECK(swiz_ins->src2.imm_u64 == expected_swiz);
  }

  // 2. vupkd3d128 decodes d3d_type from raw[20:18] (uimm = d3d_type << 2): uimm=4 -> kShort2
  //    (NORMSHORT2, Z=0.0f W=1.0f), uimm=20 -> kFloat16_4, etc.
  const std::array<hir::PackType, 8> expected_types = {
      hir::PackType::kD3dColor,  hir::PackType::kShort2,      hir::PackType::kSint2101010,
      hir::PackType::kFloat16_2, hir::PackType::kShort4,      hir::PackType::kFloat16_4,
      hir::PackType::kUShort4,   hir::PackType::kUint2101010,
  };
  for (std::uint32_t t = 0U; t < 8U; ++t) {
    const std::array<std::uint32_t, 2> slice{
        EncVx128_3(60U, t << 2U, 61U, (31U << 6U) | 0x30U),
        k_blr,
    };
    const PpcTranslateResult tr =
        PpcFrontend::TranslateInstructionSlice(slice, 0x82090360U, builder, opts);
    REQUIRE(tr.ok);
    const hir::HIRInstr* unpk = nullptr;
    for (const hir::HIRInstr* ins = builder.Module().EntryBlock()->instr_head; ins != nullptr;
         ins = ins->next) {
      if (ins->opcode == hir::Opcode::kVecUnpack) {
        unpk = ins;
      }
    }
    REQUIRE(unpk != nullptr);
    CHECK(static_cast<hir::PackType>(unpk->flags) == expected_types[t]);
  }

  // 3. vpkd3d128 merge mask targets word (3 - rot) & 3 (32-bit) and words (2 - rot) & 3,
  //    (3 - rot) & 3 (64-bit), matching Xenon unrotated out[3] / out[2..3] placement.
  auto check_pack_merge_mask = [&](std::uint32_t d3d_type, std::uint32_t d3d_pack,
                                   std::uint32_t rot, std::array<std::uint32_t, 4> expected_mask) {
    const std::uint32_t uimm = (d3d_type << 2U) | (d3d_pack & 3U);
    const std::uint32_t raw =
        (6U << 26U) | EncVd128(8U) | (uimm << 16U) | EncVb128(62U) | ((rot & 3U) << 6U) | 0x610U;
    const std::array<std::uint32_t, 2> slice{raw, k_blr};
    const PpcTranslateResult tr =
        PpcFrontend::TranslateInstructionSlice(slice, 0x821746D4U, builder, opts);
    REQUIRE(tr.ok);
    const hir::HIRInstr* sel = nullptr;
    for (const hir::HIRInstr* ins = builder.Module().EntryBlock()->instr_head; ins != nullptr;
         ins = ins->next) {
      if (ins->opcode == hir::Opcode::kVecSelect) {
        sel = ins;
      }
    }
    REQUIRE(sel != nullptr);
    REQUIRE(sel->src1.value->IsConstant());
    const auto got = sel->src1.value->ConstantVec128().AsU32();
    CHECK(got == expected_mask);
  };
  constexpr std::uint32_t k_m = 0xFFFFFFFFU;
  // 32-bit D3DCOLOR (type=0, pack=3 merge): rot=0 -> w3, rot=1 -> w2, rot=2 -> w1, rot=3 -> w0
  check_pack_merge_mask(0U, 3U, 0U, {0U, 0U, 0U, k_m});
  check_pack_merge_mask(0U, 3U, 1U, {0U, 0U, k_m, 0U});
  check_pack_merge_mask(0U, 3U, 2U, {0U, k_m, 0U, 0U});
  check_pack_merge_mask(0U, 3U, 3U, {k_m, 0U, 0U, 0U});
  // 64-bit FLOAT16_4 (type=5, pack=2 merge): rot=0 -> w2,w3; rot=1 -> w1,w2; rot=2 -> w0,w1; rot=3
  // -> w3,w0
  check_pack_merge_mask(5U, 2U, 0U, {0U, 0U, k_m, k_m});
  check_pack_merge_mask(5U, 2U, 1U, {0U, k_m, k_m, 0U});
  check_pack_merge_mask(5U, 2U, 2U, {k_m, k_m, 0U, 0U});
  check_pack_merge_mask(5U, 2U, 3U, {k_m, 0U, 0U, k_m});
}

TEST_CASE("CPU-OPT-9 & CPU-OPT-13: NEON cmpb lowering and O(log2 N) switch binary search",
          "[cpu][ppc][sprint5]") {
  SECTION("CPU-OPT-9: cmpb lowers to 4 SIMD ops (VecSplat x2 + VecCompareEq + VecExtract)") {
    hir::HIRBuilder builder;
    PpcFrontendOptions opts{};
    opts.optimize = false;
    opts.validate_hir = true;

    // cmpb r5, r3, r4; blr (X-form op=31, RS=3, RA=5, RB=4, xo=508)
    const std::array<std::uint32_t, 2> slice{EncX(31U, 3U, 5U, 4U, 508U), k_blr};
    const PpcTranslateResult tr =
        PpcFrontend::TranslateInstructionSlice(slice, 0x82180000U, builder, opts);
    REQUIRE(tr.ok);

    CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kVecSplat) == 2U);
    CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kVecCompareEq) == 1U);
    CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kVecExtract) == 1U);
    CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kShr) == 0U);

    std::size_t total_instrs = 0U;
    for (const hir::HIRInstr* i = builder.Module().EntryBlock()->instr_head; i != nullptr;
         i = i->next) {
      ++total_instrs;
    }
    // cmpb (7 ops) + unconditional dynamic-blr epilogue check (12 ops) <= 20 ops (vs ~45-op loop).
    CHECK(total_instrs <= 20U);
    CHECK(OffsetOfDynamicBlrTargetPc() == 428U);
  }

  SECTION(
      "CPU-OPT-13: >= 6 recovered switch targets emit O(log2 N) binary search + HIRSwitchTable") {
    memory::Memory mem;
    REQUIRE(mem.Initialize());
    constexpr std::uint32_t k_base = 0x82190000U;
    REQUIRE(mem.AllocateAt(k_base, 0x10000U, memory::PageAccess::kExecuteReadWrite));

    constexpr std::uint32_t k_fn = k_base;
    constexpr std::uint32_t k_tbl = k_base + 0x0100U;
    // 8-case 32-bit pointer switch table:
    //   0x00: cmplwi cr0, r3, 7
    //   0x04: bc 12, 1, +0x64   (bgt -> default at 0x68)
    //   0x08: lis r10, 0x8219
    //   0x0C: ori r10, r10, 0x0100
    //   0x10: rlwinm r11, r3, 2, 0, 29
    //   0x14: lwzx r12, r10, r11
    //   0x18: mtspr CTR(9), r12
    //   0x1C: bctr
    //   0x20..0x5C: 8 cases (each: li r3, 100+i; blr)
    //   0x60..0x64: padding nop; b +4
    //   0x68: li r3, -1; blr (default)
    std::vector<std::uint32_t> code = {
        EncD(10U, 0U, 3U, 7),         // 0x00: cmplwi cr0, r3, 7
        EncBc(12U, 1U, 0x64),         // 0x04: bgt -> 0x68
        EncD(15U, 10U, 0U, -0x7DE7),  // 0x08: lis r10, 0x8219
        EncD(24U, 10U, 10U, 0x0100),  // 0x0C: ori r10, r10, 0x0100
        (21U << 26U) | (3U << 21U) | (11U << 16U) | (2U << 11U) | (29U << 1U),  // 0x10: slwi 2
        EncX(31U, 12U, 10U, 11U, 23U),  // 0x14: lwzx r12, r10, r11
        EncSpr(12U, 9U, true, 467U),    // 0x18: mtctr r12
        k_bctr,                         // 0x1C: bctr
    };
    std::vector<std::uint32_t> tbl_entries;
    for (std::uint32_t i = 0U; i < 8U; ++i) {
      tbl_entries.push_back(k_fn + 0x20U + i * 8U);
      code.push_back(EncD(14U, 3U, 0U, static_cast<std::int32_t>(100U + i)));
      code.push_back(k_blr);
    }
    code.push_back(k_nop);                  // 0x60
    code.push_back(k_nop);                  // 0x64
    code.push_back(EncD(14U, 3U, 0U, -1));  // 0x68: default
    code.push_back(k_blr);                  // 0x6C

    WriteWords(mem, k_fn, code);
    WriteWords(mem, k_tbl, tbl_entries);

    const PpcFunctionCfg scanned = ScanFunction(mem, k_fn, k_tbl);
    REQUIRE(scanned.switch_tables.size() == 1U);

    hir::HIRBuilder builder;
    PpcFrontendOptions opts{};
    opts.optimize = true;
    opts.validate_hir = true;
    const PpcTranslateResult tr = PpcFrontend::TranslateFunction(mem, k_fn, k_tbl, builder, opts);
    REQUIRE(tr.ok);
    REQUIRE(builder.Module().SwitchTables().size() == 1U);
    const hir::HIRSwitchTable& st = builder.Module().SwitchTables()[0];
    CHECK(st.cases.size() == 8U);
    CHECK(st.root_cmp != nullptr);
    CHECK(st.default_label != nullptr);
    // Balanced binary search uses CompareUlt pivots to partition the 8 sorted case targets.
    CHECK(CountHirOpcode(builder.Module(), hir::Opcode::kCompareUlt) >= 3U);
  }
}

}  // namespace
}  // namespace xello::cpu::ppc
