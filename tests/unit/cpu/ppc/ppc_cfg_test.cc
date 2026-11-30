// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/cpu/ppc/ppc_cfg.h"

#include "xmetal/memory/memory.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <vector>

namespace xmetal::cpu::ppc {
namespace {

constexpr std::uint32_t k_nop = 0x60000000U;
constexpr std::uint32_t k_blr = 0x4E800020U;
constexpr std::uint32_t k_bctr = 0x4E800420U;
constexpr std::uint32_t k_invalid_word = 0x00000000U;

constexpr std::uint32_t EncB(std::int32_t rel_bytes, bool lk = false) noexcept {
  return (18U << 26U) | (static_cast<std::uint32_t>(rel_bytes) & 0x03FFFFFCU) | (lk ? 1U : 0U);
}

constexpr std::uint32_t EncBc(std::uint32_t bo, std::uint32_t bi, std::int32_t rel_bytes,
                              bool lk = false) noexcept {
  return (16U << 26U) | ((bo & 0x1FU) << 21U) | ((bi & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(rel_bytes) & 0xFFFCU) | (lk ? 1U : 0U);
}

constexpr std::uint32_t EncLis(std::uint32_t rd, std::uint16_t hi) noexcept {
  return (15U << 26U) | ((rd & 0x1FU) << 21U) | hi;
}

constexpr std::uint32_t EncAddi(std::uint32_t rd, std::uint32_t ra, std::int16_t imm) noexcept {
  return (14U << 26U) | ((rd & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(imm) & 0xFFFFU);
}

constexpr std::uint32_t EncOri(std::uint32_t ra, std::uint32_t rs, std::uint16_t imm) noexcept {
  return (24U << 26U) | ((rs & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | imm;
}

constexpr std::uint32_t EncCmplwi(std::uint32_t bf, std::uint32_t ra, std::uint16_t uimm) noexcept {
  return (10U << 26U) | ((bf & 0x7U) << 23U) | ((ra & 0x1FU) << 16U) | uimm;
}

constexpr std::uint32_t EncRlwinm(std::uint32_t ra, std::uint32_t rs, std::uint32_t sh,
                                  std::uint32_t mb, std::uint32_t me) noexcept {
  return (21U << 26U) | ((rs & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | ((sh & 0x1FU) << 11U) |
         ((mb & 0x1FU) << 6U) | ((me & 0x1FU) << 1U);
}

constexpr std::uint32_t EncX31(std::uint32_t rt, std::uint32_t ra, std::uint32_t rb,
                               std::uint32_t xo) noexcept {
  return (31U << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | ((rb & 0x1FU) << 11U) |
         ((xo & 0x3FFU) << 1U);
}

constexpr std::uint32_t EncMtctr(std::uint32_t rs) noexcept {
  // mtspr 9, rs
  return (31U << 26U) | ((rs & 0x1FU) << 21U) | (9U << 16U) | (467U << 1U);
}

void WriteCode(memory::Memory& mem, std::uint32_t base, const std::vector<std::uint32_t>& words) {
  for (std::size_t i = 0U; i < words.size(); ++i) {
    mem.Write<std::uint32_t>(base + static_cast<std::uint32_t>(i * 4U), words[i]);
  }
}

TEST_CASE("PPC CFG scanner: diamond control flow, loop splitting, calls, and dead data skipping",
          "[ppc][cfg]") {
  memory::Memory mem;
  REQUIRE(mem.Initialize());
  constexpr std::uint32_t k_base = 0x82010000U;
  REQUIRE(mem.AllocateAt(k_base, 0x10000U, memory::PageAccess::kExecuteReadWrite));

  // Function layout at k_base:
  //   0x00: cmplwi cr0, r3, 0
  //   0x04: bc 12, 2, +0x10   (beq -> 0x14)
  //   0x08: bl +0x1000        (external call -> k_base + 0x1008; falls through to 0x0C)
  //   0x0C: addi r3, r3, 1
  //   0x10: b +0x0C           (-> 0x1C)
  //   0x14: addi r3, r3, -1
  //   0x18: bc 4, 2, -0x04    (bne -> 0x14, backward branch into 0x14!)
  //   0x1C: blr
  //   0x20: 0x00000000        (inline constant pool data — unreachable, MUST be skipped!)
  //   0x24: 0xDEADBEEF        (unreachable data — MUST be skipped!)
  const std::vector<std::uint32_t> code = {
      EncCmplwi(0U, 3U, 0U),  // 0x00
      EncBc(12U, 2U, 0x10),   // 0x04 -> 0x14
      EncB(0x1000, true),     // 0x08 (bl external)
      EncAddi(3U, 3U, 1),     // 0x0C
      EncB(0x0C),             // 0x10 -> 0x1C
      EncAddi(3U, 3U, -1),    // 0x14
      EncBc(4U, 2U, -4),      // 0x18 -> 0x14
      k_blr,                  // 0x1C
      k_invalid_word,         // 0x20 (dead data)
      0xDEADBEEFU,            // 0x24 (dead data)
  };
  WriteCode(mem, k_base, code);

  const PpcFunctionCfg cfg =
      ScanFunction(mem, k_base, k_base + static_cast<std::uint32_t>(code.size() * 4U));
  REQUIRE_FALSE(cfg.HasUnknownOpcodes());
  REQUIRE(cfg.instruction_count == 8U);
  REQUIRE(cfg.blocks.size() == 4U);

  // Blocks sorted by start_addr: [0x00..0x08), [0x08..0x14), [0x14..0x1C), [0x1C..0x20).
  REQUIRE(cfg.blocks[0].start_addr == k_base + 0x00U);
  REQUIRE(cfg.blocks[0].end_addr == k_base + 0x08U);
  REQUIRE(cfg.blocks[1].start_addr == k_base + 0x08U);
  REQUIRE(cfg.blocks[1].end_addr == k_base + 0x14U);
  REQUIRE(cfg.blocks[2].start_addr == k_base + 0x14U);
  REQUIRE(cfg.blocks[2].end_addr == k_base + 0x1CU);
  REQUIRE(cfg.blocks[3].start_addr == k_base + 0x1CU);
  REQUIRE(cfg.blocks[3].end_addr == k_base + 0x20U);

  const auto has_edge = [&](std::uint32_t from, std::uint32_t to, PpcCfgEdgeKind kind) {
    return std::ranges::any_of(cfg.edges, [&](const PpcCfgEdge& e) {
      return e.from_block_start == from && e.to_addr == to && e.kind == kind;
    });
  };
  REQUIRE(has_edge(k_base + 0x00U, k_base + 0x14U, PpcCfgEdgeKind::kConditionalBranch));
  REQUIRE(has_edge(k_base + 0x00U, k_base + 0x08U, PpcCfgEdgeKind::kFallthrough));
  REQUIRE(has_edge(k_base + 0x08U, k_base + 0x1008U, PpcCfgEdgeKind::kExternalCall));
  REQUIRE(has_edge(k_base + 0x08U, k_base + 0x1CU, PpcCfgEdgeKind::kUnconditionalBranch));
  REQUIRE(has_edge(k_base + 0x14U, k_base + 0x14U, PpcCfgEdgeKind::kConditionalBranch));
  REQUIRE(has_edge(k_base + 0x14U, k_base + 0x1CU, PpcCfgEdgeKind::kFallthrough));
}

TEST_CASE("PPC CFG scanner: mid-block split by backward jump, traps, tail calls, and edge cases",
          "[ppc][cfg]") {
  memory::Memory uninit_mem;
  REQUIRE(ScanFunction(uninit_mem, 0x82000000U, 0x82000100U).blocks.empty());

  memory::Memory mem;
  REQUIRE(mem.Initialize());
  constexpr std::uint32_t k_base = 0x82020000U;
  REQUIRE(mem.AllocateAt(k_base, 0x10000U, memory::PageAccess::kExecuteReadWrite));

  // Unaligned or inverted bounds return empty CFG cleanly.
  REQUIRE(ScanFunction(mem, k_base + 2U, k_base + 0x40U).blocks.empty());
  REQUIRE(ScanFunction(mem, k_base + 0x40U, k_base + 0x40U).blocks.empty());

  // Function where a backward branch jumps to the middle of the entry block (0x04):
  //   0x00: nop
  //   0x04: addi r3, r3, 1       <-- target of backward jump from 0x0C!
  //   0x08: cmplwi cr0, r3, 10
  //   0x0C: bc 4, 2, -0x08       (-> 0x04)
  //   0x10: bclr 12, 2           (conditional return -> falls through to 0x14)
  //   0x14: b +0x2000            (external tail call)
  //   0x18: 0x00000000           (dead padding)
  const std::vector<std::uint32_t> code = {
      k_nop,                   // 0x00
      EncAddi(3U, 3U, 1),      // 0x04
      EncCmplwi(0U, 3U, 10U),  // 0x08
      EncBc(4U, 2U, -8),       // 0x0C -> 0x04
      0x4D820020U,             // 0x10 (beqlr)
      EncB(0x40000, false),    // 0x14 (external tail call outside mapped range)
      k_invalid_word,          // 0x18 (unreachable)
  };
  WriteCode(mem, k_base, code);

  // Also test open-ended end_addr == 0.
  const PpcFunctionCfg cfg = ScanFunction(mem, k_base, 0U);
  REQUIRE_FALSE(cfg.HasUnknownOpcodes());
  REQUIRE(cfg.instruction_count == 6U);
  REQUIRE(cfg.blocks.size() == 4U);
  REQUIRE(cfg.blocks[0].start_addr == k_base + 0x00U);
  REQUIRE(cfg.blocks[0].end_addr == k_base + 0x04U);
  REQUIRE(cfg.blocks[1].start_addr == k_base + 0x04U);
  REQUIRE(cfg.blocks[1].end_addr == k_base + 0x10U);
  REQUIRE(cfg.blocks[2].start_addr == k_base + 0x10U);
  REQUIRE(cfg.blocks[2].end_addr == k_base + 0x14U);
  REQUIRE(cfg.blocks[3].start_addr == k_base + 0x14U);
  REQUIRE(cfg.blocks[3].end_addr == k_base + 0x18U);

  // Reachable unknown opcode is recorded cleanly.
  constexpr std::uint32_t k_bad_fn = k_base + 0x200U;
  WriteCode(mem, k_bad_fn, {k_nop, k_invalid_word, k_blr});
  const PpcFunctionCfg bad_cfg = ScanFunction(mem, k_bad_fn, k_bad_fn + 12U);
  REQUIRE(bad_cfg.HasUnknownOpcodes());
  REQUIRE(bad_cfg.unknown_opcodes.size() == 1U);
  REQUIRE(bad_cfg.unknown_opcodes[0].pc == k_bad_fn + 4U);
  REQUIRE(bad_cfg.unknown_opcodes[0].raw == k_invalid_word);
}

TEST_CASE("PPC CFG scanner: recovers Xbox 360 MSVC 32-bit, 16-bit, 8-bit, and stride switch tables",
          "[ppc][cfg][switch]") {
  memory::Memory mem;
  REQUIRE(mem.Initialize());
  constexpr std::uint32_t k_base = 0x82040000U;
  REQUIRE(mem.AllocateAt(k_base, 0x10000U, memory::PageAccess::kExecuteReadWrite));

  // ---- Pattern A: 32-bit absolute pointer table (lwzx + mtctr + bctr) ----
  {
    constexpr std::uint32_t k_fn = k_base + 0x0000U;
    constexpr std::uint32_t k_tbl = k_base + 0x0040U;
    const std::vector<std::uint32_t> code = {
        EncCmplwi(0U, 3U, 2U),            // 0x00: 3 cases (0..2)
        EncBc(12U, 1U, 0x38),             // 0x04: bgt -> default (0x3C)
        EncLis(10U, 0x8204U),             // 0x08
        EncOri(10U, 10U, 0x0040U),        // 0x0C: r10 = k_tbl
        EncRlwinm(11U, 3U, 2U, 0U, 29U),  // 0x10: r11 = r3 * 4
        EncX31(12U, 10U, 11U, 23U),       // 0x14: lwzx r12, r10, r11
        EncMtctr(12U),                    // 0x18: mtctr r12
        k_bctr,                           // 0x1C: bctr
        EncAddi(3U, 0U, 10),              // 0x20: case 0
        k_blr,                            // 0x24
        EncAddi(3U, 0U, 20),              // 0x28: case 1
        k_blr,                            // 0x2C
        EncAddi(3U, 0U, 30),              // 0x30: case 2
        k_blr,                            // 0x34
        k_invalid_word,                   // 0x38: dead padding!
        k_blr,                            // 0x3C: default
    };
    WriteCode(mem, k_fn, code);
    WriteCode(mem, k_tbl, {k_fn + 0x20U, k_fn + 0x28U, k_fn + 0x30U});

    const PpcFunctionCfg cfg = ScanFunction(mem, k_fn, k_tbl);
    REQUIRE_FALSE(cfg.HasUnknownOpcodes());
    REQUIRE(cfg.switch_tables.size() == 1U);
    REQUIRE(cfg.switch_tables[0].entry_size == 4U);
    REQUIRE(cfg.switch_tables[0].targets.size() == 3U);
    REQUIRE(cfg.switch_tables[0].targets[0] == k_fn + 0x20U);
    REQUIRE(cfg.switch_tables[0].targets[1] == k_fn + 0x28U);
    REQUIRE(cfg.switch_tables[0].targets[2] == k_fn + 0x30U);
    REQUIRE(cfg.instruction_count == 15U);  // 8 dispatch + 6 case + 1 default (0x38 skipped!)
  }

  // ---- Pattern B: 16-bit offset table (lhzx + add base + mtctr + bctr) ----
  {
    constexpr std::uint32_t k_fn = k_base + 0x0100U;
    constexpr std::uint32_t k_tbl = k_base + 0x0180U;
    const std::vector<std::uint32_t> code = {
        EncCmplwi(0U, 3U, 1U),            // 0x00: 2 cases
        EncBc(12U, 1U, 0x38),             // 0x04: bgt -> default (0x3C)
        EncLis(10U, 0x8204U),             // 0x08
        EncOri(10U, 10U, 0x0180U),        // 0x0C: r10 = k_tbl
        EncRlwinm(11U, 3U, 1U, 0U, 30U),  // 0x10: r11 = r3 * 2
        EncX31(12U, 10U, 11U, 279U),      // 0x14: lhzx r12, r10, r11
        EncLis(9U, 0x8204U),              // 0x18
        EncOri(9U, 9U, 0x0100U),          // 0x1C: r9 = k_fn
        EncX31(12U, 9U, 12U, 266U),       // 0x20: add r12, r9, r12
        EncMtctr(12U),                    // 0x24: mtctr r12
        k_bctr,                           // 0x28: bctr
        EncAddi(3U, 0U, 1),               // 0x2C: case 0
        k_blr,                            // 0x30
        EncAddi(3U, 0U, 2),               // 0x34: case 1
        k_blr,                            // 0x38
        k_blr,                            // 0x3C: default
    };
    WriteCode(mem, k_fn, code);
    mem.Write<std::uint16_t>(k_tbl + 0U, 0x002CU);
    mem.Write<std::uint16_t>(k_tbl + 2U, 0x0034U);

    const PpcFunctionCfg cfg = ScanFunction(mem, k_fn, k_tbl);
    REQUIRE_FALSE(cfg.HasUnknownOpcodes());
    REQUIRE(cfg.switch_tables.size() == 1U);
    REQUIRE(cfg.switch_tables[0].entry_size == 2U);
    REQUIRE(cfg.switch_tables[0].targets.size() == 2U);
    REQUIRE(cfg.switch_tables[0].targets[0] == k_fn + 0x2CU);
    REQUIRE(cfg.switch_tables[0].targets[1] == k_fn + 0x34U);
  }

  // ---- Pattern C: 8-bit shifted offset table (lbzx + slwi 2 + add base + mtctr + bctr) ----
  {
    constexpr std::uint32_t k_fn = k_base + 0x0200U;
    constexpr std::uint32_t k_tbl = k_base + 0x0280U;
    const std::vector<std::uint32_t> code = {
        EncCmplwi(0U, 3U, 1U),             // 0x00: 2 cases
        EncBc(12U, 1U, 0x38),              // 0x04: bgt -> default (0x3C)
        EncLis(10U, 0x8204U),              // 0x08
        EncOri(10U, 10U, 0x0280U),         // 0x0C: r10 = k_tbl
        EncX31(12U, 10U, 3U, 87U),         // 0x10: lbzx r12, r10, r3
        EncRlwinm(12U, 12U, 2U, 0U, 29U),  // 0x14: r12 <<= 2
        EncLis(9U, 0x8204U),               // 0x18
        EncOri(9U, 9U, 0x0200U),           // 0x1C: r9 = k_fn
        EncX31(12U, 9U, 12U, 266U),        // 0x20: add r12, r9, r12
        EncMtctr(12U),                     // 0x24
        k_bctr,                            // 0x28
        EncAddi(3U, 0U, 7),                // 0x2C: case 0 (0x2C >> 2 = 11)
        k_blr,                             // 0x30
        EncAddi(3U, 0U, 8),                // 0x34: case 1 (0x34 >> 2 = 13)
        k_blr,                             // 0x38
        k_blr,                             // 0x3C: default
    };
    WriteCode(mem, k_fn, code);
    mem.Write<std::uint8_t>(k_tbl + 0U, 11U);
    mem.Write<std::uint8_t>(k_tbl + 1U, 13U);

    const PpcFunctionCfg cfg = ScanFunction(mem, k_fn, k_tbl);
    REQUIRE_FALSE(cfg.HasUnknownOpcodes());
    REQUIRE(cfg.switch_tables.size() == 1U);
    REQUIRE(cfg.switch_tables[0].entry_size == 1U);
    REQUIRE(cfg.switch_tables[0].shift == 2U);
    REQUIRE(cfg.switch_tables[0].targets.size() == 2U);
    REQUIRE(cfg.switch_tables[0].targets[0] == k_fn + 0x2CU);
    REQUIRE(cfg.switch_tables[0].targets[1] == k_fn + 0x34U);
  }

  // ---- Pattern D: Computed stride jump table (base + (idx << 3) + mtctr + bctr) ----
  {
    constexpr std::uint32_t k_fn = k_base + 0x0300U;
    const std::vector<std::uint32_t> code = {
        EncCmplwi(0U, 3U, 1U),            // 0x00: 2 cases
        EncBc(12U, 1U, 0x2C),             // 0x04: bgt -> default (0x30)
        EncLis(9U, 0x8204U),              // 0x08
        EncOri(9U, 9U, 0x0320U),          // 0x0C: r9 = k_fn + 0x20
        EncRlwinm(11U, 3U, 3U, 0U, 28U),  // 0x10: r11 = r3 * 8
        EncX31(12U, 9U, 11U, 266U),       // 0x14: add r12, r9, r11
        EncMtctr(12U),                    // 0x18
        k_bctr,                           // 0x1C
        EncAddi(3U, 0U, 100),             // 0x20: case 0
        k_blr,                            // 0x24
        EncAddi(3U, 0U, 200),             // 0x28: case 1
        k_blr,                            // 0x2C
        k_blr,                            // 0x30: default
    };
    WriteCode(mem, k_fn, code);

    const PpcFunctionCfg cfg = ScanFunction(mem, k_fn, k_fn + 0x34U);
    REQUIRE_FALSE(cfg.HasUnknownOpcodes());
    REQUIRE(cfg.switch_tables.size() == 1U);
    REQUIRE(cfg.switch_tables[0].entry_size == 0U);
    REQUIRE(cfg.switch_tables[0].shift == 3U);
    REQUIRE(cfg.switch_tables[0].targets.size() == 2U);
    REQUIRE(cfg.switch_tables[0].targets[0] == k_fn + 0x20U);
    REQUIRE(cfg.switch_tables[0].targets[1] == k_fn + 0x28U);
  }

  // ---- Pattern E: Signed 16-bit lhax + addis/addi + mr + rldicl + swapped operands + blt ----
  {
    constexpr std::uint32_t k_fn = k_base + 0x0400U;
    constexpr std::uint32_t k_tbl = k_base + 0x04A0U;
    // Also test a function in physical mirror 0xA0000000!
    const std::uint32_t phys_fn =
        mem.AllocatePhysical(0x10000U, 0x10000U, memory::PageAccess::kExecuteReadWrite);
    REQUIRE(phys_fn >= 0xA0000000U);
    WriteCode(mem, phys_fn, {k_nop, k_blr});
    const PpcFunctionCfg phys_cfg = ScanFunction(mem, phys_fn, phys_fn + 8U);
    REQUIRE(phys_cfg.instruction_count == 2U);
    REQUIRE_FALSE(phys_cfg.HasUnknownOpcodes());

    const std::vector<std::uint32_t> code = {
        EncAddi(3U, 3U, -5),                            // 0x00: index bias
        EncX31(3U, 4U, 3U, 444U),                       // 0x04: mr r4, r3
        (30U << 26U) | (4U << 21U) | (4U << 16U) | 0U,  // 0x08: rldicl r4, r4, 0, 0
        EncCmplwi(0U, 4U, 2U),                          // 0x0C: cr0 vs 2
        EncBc(4U, 0U, 0x6C),                            // 0x10: bge (subbit 0 -> 2 entries) -> 0x7C
        EncAddi(5U, 0U, 0x04A0),                        // 0x14: li r5, 0x04A0
        (15U << 26U) | (5U << 21U) | (5U << 16U) | 0x8204U,  // 0x18: addis r5, r5, 0x8204
        EncRlwinm(6U, 4U, 1U, 0U, 30U),                      // 0x1C: r6 = r4 * 2
        EncX31(7U, 6U, 5U, 343U),  // 0x20: lhax r7, r6, r5 (swapped base/idx!)
        EncLis(8U, 0x8204U),       // 0x24
        EncAddi(8U, 8U, 0x0400),   // 0x28: r8 = k_fn (addis + addi)
        EncX31(9U, 7U, 8U, 266U),  // 0x2C: add r9, r7, r8 (swapped disp/base!)
        EncMtctr(9U),              // 0x30
        k_bctr,                    // 0x34
        EncAddi(3U, 0U, 11),       // 0x38: case 0
        k_blr,                     // 0x3C
        EncAddi(3U, 0U, 22),       // 0x40: case 1
        k_blr,                     // 0x44
        // Unconditional bc, bcl, conditional bcctr, external conditional bc, indirect bctr,
        // and fallthrough into an existing block.
        EncBc(12U, 2U, 0x1000, true),  // 0x48: bcl external (falls through)
        EncBc(20U, 0U, 8),             // 0x4C: uncond bc -> 0x54
        k_invalid_word,                // 0x50: dead
        EncBc(4U, 2U, 0x2000),         // 0x54: cond bc external tail call
        0x4D820420U,                   // 0x58: cond bcctr (falls through)
        EncMtctr(3U),                  // 0x5C: unknown ctr target
        k_bctr,                        // 0x60: indirect bctr (no switch table!)
        EncBc(20U, 0U, 0x2000),        // 0x64: uncond bc external tail call
        k_nop,                         // 0x68
        k_blr,                         // 0x6C
        k_nop,                         // 0x70
        k_nop,                         // 0x74
        k_nop,                         // 0x78
        EncBc(12U, 2U, -0x34),         // 0x7C: default -> jumps to 0x48
        k_blr,                         // 0x80
    };
    WriteCode(mem, k_fn, code);
    mem.Write<std::int16_t>(k_tbl + 0U, 0x0038);
    mem.Write<std::int16_t>(k_tbl + 2U, 0x0040);

    const PpcFunctionCfg cfg = ScanFunction(mem, k_fn, k_tbl);
    REQUIRE_FALSE(cfg.HasUnknownOpcodes());
    REQUIRE(cfg.switch_tables.size() == 1U);
    REQUIRE(cfg.switch_tables[0].targets.size() == 2U);
    REQUIRE(cfg.switch_tables[0].targets[0] == k_fn + 0x38U);
    REQUIRE(cfg.switch_tables[0].targets[1] == k_fn + 0x40U);
  }

  // ---- Pattern F: Non-table bctr, unbounded stride, out-of-range targets, & sym-val edge ops ----
  {
    constexpr std::uint32_t k_fn = k_base + 0x0600U;
    constexpr std::uint32_t k_bad_tbl = k_base + 0x0680U;
    const std::vector<std::uint32_t> code = {
        EncLis(10U, 0x8204U),                                     // 0x00
        EncOri(10U, 10U, 0x0680U),                                // 0x04: r10 = k_bad_tbl
        EncOri(11U, 3U, 0U),                                      // 0x08: ori copy
        EncOri(12U, 3U, 5U),                                      // 0x0C: ori non-zero clears
        EncX31(13U, 13U, 14U, 444U),                              // 0x10: or non-mr clears
        EncX31(14U, 3U, 4U, 28U),                                 // 0x14: and default clears rd
        EncRlwinm(15U, 3U, 10U, 0U, 20U),                         // 0x18: sh > 6 clears
        (30U << 26U) | (3U << 21U) | (16U << 16U) | (1U << 11U),  // 0x1C: rldicl sh != 0 clears
        (15U << 26U) | (17U << 21U) | (3U << 16U) | 1U,           // 0x20: addis unknown base clears
        EncX31(18U, 3U, 4U, 23U),                                 // 0x24: lwzx unknown clears
        EncX31(19U, 3U, 4U, 266U),                                // 0x28: add unknown clears
        EncX31(20U, 10U, 3U, 23U),  // 0x2C: lwzx from bad table (0xDEADBEEF)
        EncMtctr(20U),              // 0x30
        k_bctr,                     // 0x34: table target invalid -> nullopt
    };
    WriteCode(mem, k_fn, code);
    WriteCode(mem, k_bad_tbl, {0xDEADBEEFU});

    const PpcFunctionCfg cfg = ScanFunction(mem, k_fn, k_bad_tbl);
    REQUIRE_FALSE(cfg.HasUnknownOpcodes());
    REQUIRE(cfg.switch_tables.empty());

    // Unbounded stride jump table without cmplwi guard must not fabricate targets.
    constexpr std::uint32_t k_stride_no_bound = k_base + 0x0700U;
    WriteCode(mem, k_stride_no_bound,
              {
                  EncLis(9U, 0x8204U),
                  EncOri(9U, 9U, 0x0718U),
                  EncRlwinm(11U, 3U, 3U, 0U, 28U),
                  EncX31(12U, 9U, 11U, 266U),
                  EncMtctr(12U),
                  k_bctr,
              });
    const PpcFunctionCfg unbounded_cfg =
        ScanFunction(mem, k_stride_no_bound, k_stride_no_bound + 0x40U);
    REQUIRE(unbounded_cfg.switch_tables.empty());
  }
}

}  // namespace
}  // namespace xmetal::cpu::ppc
