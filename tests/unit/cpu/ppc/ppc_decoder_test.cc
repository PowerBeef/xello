// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/ppc/ppc_decoder.h"

#include "xello/cpu/ppc/ppc_opcode.h"

#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <string>

namespace xello::cpu::ppc {
namespace {

// Encoding helpers for constructing exact 32-bit PPC64 / AltiVec / VMX128 test words.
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

TEST_CASE("PPC decoder: branches, CR, traps, and system instructions", "[ppc][decoder]") {
  // b +0x20 from 0x82001000
  const DecodedInstr b_rel = DecodeInstruction(0x48000020U, 0x82001000U);
  REQUIRE(b_rel.opcode == PpcOpcode::kB);
  REQUIRE(b_rel.is_branch);
  REQUIRE(b_rel.is_terminator);
  REQUIRE(b_rel.IsUnconditionalBranch());
  REQUIRE_FALSE(b_rel.IsCall());
  REQUIRE(b_rel.branch_target == 0x82001020U);
  REQUIRE(Disassemble(b_rel) == "b 0x82001020");

  // bl -0x10 from 0x82001000
  const DecodedInstr bl_neg = DecodeInstruction(0x4BFFFFF1U, 0x82001000U);
  REQUIRE(bl_neg.opcode == PpcOpcode::kB);
  REQUIRE(bl_neg.lk_bit);
  REQUIRE(bl_neg.IsCall());
  REQUIRE_FALSE(bl_neg.is_terminator);
  REQUIRE(bl_neg.branch_target == 0x82000FF0U);
  REQUIRE(Disassemble(bl_neg) == "bl 0x82000FF0");

  // bla absolute address 0x00001234
  const DecodedInstr bla = DecodeInstruction(0x48001237U, 0x82001000U);
  REQUIRE(bla.aa_bit);
  REQUIRE(bla.lk_bit);
  REQUIRE(bla.branch_target == 0x00001234U);
  REQUIRE(Disassemble(bla) == "bla 0x1234");

  // bc 12, 2, +0x10 (beq)
  const DecodedInstr beq = DecodeInstruction(0x41820010U, 0x82002000U);
  REQUIRE(beq.opcode == PpcOpcode::kBc);
  REQUIRE(beq.bo == 12U);
  REQUIRE(beq.bi == 2U);
  REQUIRE(beq.is_branch);
  REQUIRE(beq.is_terminator);
  REQUIRE_FALSE(beq.IsUnconditionalBranch());
  REQUIRE(beq.branch_target == 0x82002010U);
  REQUIRE(Disassemble(beq) == "bc 12, 2, 0x82002010");

  // blr (0x4E800020) and bctrl (0x4E800421) and conditional bclr
  const DecodedInstr blr = DecodeInstruction(0x4E800020U, 0x82000000U);
  REQUIRE(blr.opcode == PpcOpcode::kBclr);
  REQUIRE(blr.IsUnconditionalBranch());
  REQUIRE(blr.is_terminator);
  REQUIRE(Disassemble(blr) == "blr");

  const DecodedInstr bctrl = DecodeInstruction(0x4E800421U, 0x82000000U);
  REQUIRE(bctrl.opcode == PpcOpcode::kBcctr);
  REQUIRE(bctrl.lk_bit);
  REQUIRE_FALSE(bctrl.is_terminator);
  REQUIRE(Disassemble(bctrl) == "bctrl");

  const DecodedInstr bctr = DecodeInstruction(0x4E800420U, 0x82000000U);
  REQUIRE(bctr.opcode == PpcOpcode::kBcctr);
  REQUIRE(bctr.is_terminator);
  REQUIRE(Disassemble(bctr) == "bctr");

  const DecodedInstr beqlr = DecodeInstruction(0x4D820020U, 0x82000000U);
  REQUIRE(beqlr.opcode == PpcOpcode::kBclr);
  REQUIRE_FALSE(beqlr.IsUnconditionalBranch());
  REQUIRE(Disassemble(beqlr) == "bclr 12, 2");

  // sc, rfid, isync, mcrf, crxor
  REQUIRE(DecodeInstruction(0x44000002U).opcode == PpcOpcode::kSc);
  REQUIRE(Disassemble(0x44000002U) == "sc");
  REQUIRE(Disassemble(0x44000042U) == "sc 2");
  REQUIRE(DecodeInstruction(0x4C000024U).opcode == PpcOpcode::kRfid);
  REQUIRE(DecodeInstruction(0x4C000024U).is_terminator);
  REQUIRE(DecodeInstruction(0x4C00012CU).opcode == PpcOpcode::kIsync);
  REQUIRE(Disassemble(0x4C00012CU) == "isync");
  REQUIRE(Disassemble(EncX(19U, 4U, 8U, 0U, 0U)) == "mcrf cr1, cr2");
  REQUIRE(Disassemble(EncX(19U, 6U, 6U, 6U, 193U)) == "crxor 6, 6, 6");

  // Traps: conditional vs unconditional terminator (TO == 31)
  const DecodedInstr twi_cond = DecodeInstruction(EncD(3U, 4U, 3U, 0));
  REQUIRE(twi_cond.opcode == PpcOpcode::kTwi);
  REQUIRE_FALSE(twi_cond.is_terminator);
  REQUIRE(Disassemble(twi_cond) == "twi 4, r3, 0x0");

  const DecodedInstr twi_uncond = DecodeInstruction(EncD(3U, 31U, 0U, 0x16));
  REQUIRE(twi_uncond.opcode == PpcOpcode::kTwi);
  REQUIRE(twi_uncond.is_terminator);

  const DecodedInstr tdi_uncond = DecodeInstruction(EncD(2U, 31U, 5U, -4));
  REQUIRE(tdi_uncond.opcode == PpcOpcode::kTdi);
  REQUIRE(tdi_uncond.is_terminator);
  REQUIRE(tdi_uncond.simm == -4);

  const DecodedInstr tw_uncond = DecodeInstruction(EncX(31U, 31U, 0U, 0U, 4U));
  REQUIRE(tw_uncond.opcode == PpcOpcode::kTw);
  REQUIRE(tw_uncond.is_terminator);
  REQUIRE(Disassemble(tw_uncond) == "tw 31, r0, r0");

  const DecodedInstr td_cond = DecodeInstruction(EncX(31U, 16U, 3U, 4U, 68U));
  REQUIRE(td_cond.opcode == PpcOpcode::kTd);
  REQUIRE_FALSE(td_cond.is_terminator);
}

TEST_CASE("PPC decoder: integer ALU, compare, rotate/shift, and 64-bit MD/MDS forms",
          "[ppc][decoder]") {
  // nop, li, lis, addi, mr, addo., neg
  REQUIRE(Disassemble(0x60000000U) == "nop");
  REQUIRE(Disassemble(EncD(14U, 3U, 0U, -16)) == "li r3, -0x10");
  REQUIRE(Disassemble(EncD(15U, 4U, 0U, 0x8200)) == "lis r4, -0x7E00");
  REQUIRE(Disassemble(EncD(14U, 1U, 1U, -0x80)) == "addi r1, r1, -0x80");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 3U, 444U)) == "mr r4, r3");

  const DecodedInstr addo_dot = DecodeInstruction(EncX(31U, 5U, 6U, 7U, 266U | 512U, true));
  REQUIRE(addo_dot.opcode == PpcOpcode::kAdd);
  REQUIRE(addo_dot.oe_bit);
  REQUIRE(addo_dot.rc_bit);
  REQUIRE(Disassemble(addo_dot) == "addo. r5, r6, r7");

  const DecodedInstr nego = DecodeInstruction(EncX(31U, 8U, 9U, 0U, 104U | 512U, false));
  REQUIRE(nego.opcode == PpcOpcode::kNeg);
  REQUIRE(nego.oe_bit);
  REQUIRE(Disassemble(nego) == "nego r8, r9");

  // Compares (32-bit and 64-bit)
  REQUIRE(Disassemble(EncD(11U, 0U, 3U, 10)) == "cmpwi cr0, r3, 0xA");
  REQUIRE(Disassemble(EncD(11U, 1U, 3U, -1)) == "cmpdi cr0, r3, -0x1");
  REQUIRE(Disassemble(EncD(10U, 8U, 5U, 0xFF)) == "cmplwi cr2, r5, 0xFF");
  REQUIRE(Disassemble(EncX(31U, 5U, 3U, 4U, 0U)) == "cmpd cr1, r3, r4");
  REQUIRE(Disassemble(EncX(31U, 0U, 3U, 4U, 32U)) == "cmplw cr0, r3, r4");

  // Logical & bit ops
  REQUIRE(Disassemble(EncD(28U, 3U, 4U, 0xFF)) == "andi. r4, r3, 0xFF");
  REQUIRE(DecodeInstruction(EncD(28U, 3U, 4U, 0xFF)).rc_bit);
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 0U, 26U, true)) == "cntlzw. r4, r3");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 0U, 58U, false)) == "cntlzd r4, r3");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 0U, 122U, false)) == "popcntb r4, r3");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 0U, 954U, false)) == "extsb r4, r3");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 0U, 922U, false)) == "extsh r4, r3");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 0U, 986U, false)) == "extsw r4, r3");

  // 32-bit rotates (rlwinm, rlwimi, rlwnm)
  const DecodedInstr rlwinm = DecodeInstruction((21U << 26U) | (3U << 21U) | (4U << 16U) |
                                                (2U << 11U) | (0U << 6U) | (29U << 1U) | 1U);
  REQUIRE(rlwinm.opcode == PpcOpcode::kRlwinm);
  REQUIRE(rlwinm.rs == 3U);
  REQUIRE(rlwinm.ra == 4U);
  REQUIRE(rlwinm.sh == 2U);
  REQUIRE(rlwinm.mb == 0U);
  REQUIRE(rlwinm.me == 29U);
  REQUIRE(rlwinm.rc_bit);
  REQUIRE(Disassemble(rlwinm) == "rlwinm. r4, r3, 2, 0, 29");

  const DecodedInstr rlwnm = DecodeInstruction((23U << 26U) | (5U << 21U) | (6U << 16U) |
                                               (7U << 11U) | (8U << 6U) | (15U << 1U));
  REQUIRE(rlwnm.opcode == PpcOpcode::kRlwnm);
  REQUIRE(Disassemble(rlwnm) == "rlwnm r6, r5, r7, 8, 15");

  // 64-bit MD/MDS rotates with sh >= 32 and mb/me >= 32!
  // rldicl r3, r3, 36, 48 -> sh = 36 (low5=4, bit1=1), mb = 48 (low5=16, bit5=1)
  const std::uint32_t raw_rldicl = (30U << 26U) | (3U << 21U) | (3U << 16U) | (4U << 11U) |
                                   (16U << 6U) | (1U << 5U) | (0U << 2U) | (1U << 1U);
  const DecodedInstr rldicl = DecodeInstruction(raw_rldicl);
  REQUIRE(rldicl.opcode == PpcOpcode::kRldicl);
  REQUIRE(rldicl.sh == 36U);
  REQUIRE(rldicl.mb == 48U);
  REQUIRE(Disassemble(rldicl) == "rldicl r3, r3, 36, 48");

  // rldicr r4, r5, 32, 31
  const std::uint32_t raw_rldicr = (30U << 26U) | (5U << 21U) | (4U << 16U) | (0U << 11U) |
                                   (31U << 6U) | (1U << 2U) | (1U << 1U);
  const DecodedInstr rldicr = DecodeInstruction(raw_rldicr);
  REQUIRE(rldicr.opcode == PpcOpcode::kRldicr);
  REQUIRE(rldicr.sh == 32U);
  REQUIRE(rldicr.me == 31U);
  REQUIRE(Disassemble(rldicr) == "rldicr r4, r5, 32, 31");

  // rldic, rldimi, rldcl, rldcr
  REQUIRE(DecodeInstruction((30U << 26U) | (2U << 2U)).opcode == PpcOpcode::kRldic);
  REQUIRE(DecodeInstruction((30U << 26U) | (3U << 2U)).opcode == PpcOpcode::kRldimi);
  const DecodedInstr rldcl = DecodeInstruction((30U << 26U) | (8U << 1U) | (1U << 5U) | (3U << 6U));
  REQUIRE(rldcl.opcode == PpcOpcode::kRldcl);
  REQUIRE(rldcl.mb == 35U);
  REQUIRE(Disassemble(rldcl) == "rldcl r0, r0, r0, 35");

  const DecodedInstr rldcr = DecodeInstruction((30U << 26U) | (9U << 1U) | (1U << 5U) | (5U << 6U));
  REQUIRE(rldcr.opcode == PpcOpcode::kRldcr);
  REQUIRE(rldcr.me == 37U);
  REQUIRE(Disassemble(rldcr) == "rldcr r0, r0, r0, 37");

  // sradi with sh = 40 (sh[5] = 1 -> XO = 827)
  const DecodedInstr sradi_hi = DecodeInstruction(EncX(31U, 3U, 4U, 8U, 827U, true));
  REQUIRE(sradi_hi.opcode == PpcOpcode::kSradi);
  REQUIRE(sradi_hi.sh == 40U);
  REQUIRE(sradi_hi.rc_bit);
  REQUIRE(Disassemble(sradi_hi) == "sradi. r4, r3, 40");
}

TEST_CASE("PPC decoder: memory, atomics, cache/barriers, dcbz128, SPR, and CR move",
          "[ppc][decoder]") {
  // DS-form ld/ldu/lwa/std/stdu
  const DecodedInstr ld = DecodeInstruction((58U << 26U) | (3U << 21U) | (1U << 16U) | 0xFFF8U);
  REQUIRE(ld.opcode == PpcOpcode::kLd);
  REQUIRE(ld.simm == -8);
  REQUIRE(Disassemble(ld) == "ld r3, -0x8(r1)");
  REQUIRE(DecodeInstruction((58U << 26U) | 1U).opcode == PpcOpcode::kLdu);
  REQUIRE(DecodeInstruction((58U << 26U) | 2U).opcode == PpcOpcode::kLwa);
  REQUIRE(DecodeInstruction((58U << 26U) | 3U).opcode == PpcOpcode::kUnknown);
  REQUIRE(DecodeInstruction((62U << 26U) | 0U).opcode == PpcOpcode::kStd);
  REQUIRE(DecodeInstruction((62U << 26U) | 1U).opcode == PpcOpcode::kStdu);
  REQUIRE(DecodeInstruction((62U << 26U) | 2U).opcode == PpcOpcode::kUnknown);

  // LL/SC atomics
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 20U)) == "lwarx r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 84U)) == "ldarx r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 150U, true)) == "stwcx. r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 214U, true)) == "stdcx. r3, r4, r5");

  // Xenon dcbz vs dcbz128 (PPC bit 10 == host bit 21)
  const DecodedInstr dcbz = DecodeInstruction(EncX(31U, 0U, 3U, 4U, 1014U));
  REQUIRE(dcbz.opcode == PpcOpcode::kDcbz);
  REQUIRE(Disassemble(dcbz) == "dcbz r3, r4");

  const DecodedInstr dcbz128 = DecodeInstruction(EncX(31U, 1U, 3U, 4U, 1014U));
  REQUIRE(dcbz128.opcode == PpcOpcode::kDcbz128);
  REQUIRE(Disassemble(dcbz128) == "dcbz128 r3, r4");

  // sync / lwsync / ptesync / eieio / dcbt / dcbf / dcbst / icbi / dst / dss
  REQUIRE(Disassemble(EncX(31U, 0U, 0U, 0U, 598U)) == "sync");
  REQUIRE(Disassemble(EncX(31U, 1U, 0U, 0U, 598U)) == "lwsync");
  REQUIRE(Disassemble(EncX(31U, 2U, 0U, 0U, 598U)) == "ptesync");
  REQUIRE(Disassemble(EncX(31U, 0U, 0U, 0U, 854U)) == "eieio");
  REQUIRE(Disassemble(EncX(31U, 0U, 3U, 4U, 278U)) == "dcbt r3, r4");
  REQUIRE(Disassemble(EncX(31U, 8U, 3U, 4U, 278U)) == "dcbt r3, r4, 8");
  REQUIRE(Disassemble(EncX(31U, 16U, 3U, 4U, 342U)) == "dstt r3, r4, 0");
  REQUIRE(Disassemble(EncX(31U, 16U, 0U, 0U, 822U)) == "dssall");
  REQUIRE(Disassemble(EncX(31U, 2U, 0U, 0U, 822U)) == "dss 2");

  // mflr / mtlr / mfctr / mtctr / mfxer / mtxer / mfspr(VRSAVE=256) / mftb(268)
  REQUIRE(Disassemble(0x7C0802A6U) == "mflr r0");
  REQUIRE(Disassemble(0x7C0803A6U) == "mtlr r0");
  REQUIRE(Disassemble(0x7C0902A6U) == "mfctr r0");
  REQUIRE(Disassemble(0x7C0903A6U) == "mtctr r0");
  REQUIRE(Disassemble(0x7C0102A6U) == "mfxer r0");
  REQUIRE(Disassemble(0x7C0103A6U) == "mtxer r0");
  const DecodedInstr mfvrsave = DecodeInstruction(0x7C6042A6U);
  REQUIRE(mfvrsave.opcode == PpcOpcode::kMfspr);
  REQUIRE(mfvrsave.spr == 256U);
  REQUIRE(Disassemble(mfvrsave) == "mfspr r3, 256");

  const DecodedInstr mftb = DecodeInstruction(0x7C6C42E6U);
  REQUIRE(mftb.opcode == PpcOpcode::kMftb);
  REQUIRE(mftb.spr == 268U);
  REQUIRE(Disassemble(mftb) == "mftb r3, 268");

  // mfcr / mfocrf / mtcrf / mtocrf
  REQUIRE(Disassemble(EncX(31U, 3U, 0U, 0U, 19U)) == "mfcr r3");
  const DecodedInstr mfocrf =
      DecodeInstruction((31U << 26U) | (3U << 21U) | (1U << 20U) | (0x80U << 12U) | (19U << 1U));
  REQUIRE(mfocrf.opcode == PpcOpcode::kMfocrf);
  REQUIRE(mfocrf.crm == 0x80U);
  REQUIRE(Disassemble(mfocrf) == "mfocrf r3, 0x80");

  const DecodedInstr mtcrf =
      DecodeInstruction((31U << 26U) | (4U << 21U) | (0xFFU << 12U) | (144U << 1U));
  REQUIRE(mtcrf.opcode == PpcOpcode::kMtcrf);
  REQUIRE(Disassemble(mtcrf) == "mtcrf 0xFF, r4");

  const DecodedInstr mtocrf =
      DecodeInstruction((31U << 26U) | (4U << 21U) | (1U << 20U) | (0x40U << 12U) | (144U << 1U));
  REQUIRE(mtocrf.opcode == PpcOpcode::kMtocrf);
  REQUIRE(Disassemble(mtocrf) == "mtocrf 0x40, r4");
}

TEST_CASE("PPC decoder: FPU and FPSCR instructions", "[ppc][decoder]") {
  REQUIRE(Disassemble(EncD(48U, 1U, 3U, 16)) == "lfs f1, 0x10(r3)");
  REQUIRE(Disassemble(EncD(54U, 2U, 1U, -8)) == "stfd f2, -0x8(r1)");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 599U)) == "lfdx f3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 983U)) == "stfiwx f3, r4, r5");

  // Single-precision A-form (primary 59)
  REQUIRE(Disassemble(EncA(59U, 1U, 2U, 3U, 0U, 21U)) == "fadds f1, f2, f3");
  REQUIRE(Disassemble(EncA(59U, 1U, 2U, 0U, 3U, 25U, true)) == "fmuls. f1, f2, f3");
  REQUIRE(Disassemble(EncA(59U, 1U, 2U, 4U, 3U, 29U)) == "fmadds f1, f2, f3, f4");
  REQUIRE(Disassemble(EncA(59U, 1U, 0U, 2U, 0U, 24U)) == "fres f1, f2");
  REQUIRE(Disassemble(EncA(59U, 1U, 0U, 2U, 0U, 22U)) == "fsqrts f1, f2");

  // Double-precision A-form & X-form (primary 63)
  REQUIRE(Disassemble(EncA(63U, 1U, 2U, 4U, 3U, 23U)) == "fsel f1, f2, f3, f4");
  REQUIRE(Disassemble(EncA(63U, 1U, 0U, 2U, 0U, 26U)) == "frsqrte f1, f2");
  REQUIRE(Disassemble(EncX(63U, 4U, 1U, 2U, 0U)) == "fcmpu cr1, f1, f2");
  REQUIRE(Disassemble(EncX(63U, 0U, 1U, 2U, 32U)) == "fcmpo cr0, f1, f2");
  REQUIRE(Disassemble(EncX(63U, 5U, 0U, 6U, 15U)) == "fctiwz f5, f6");
  REQUIRE(Disassemble(EncX(63U, 5U, 0U, 6U, 815U)) == "fctidz f5, f6");
  REQUIRE(Disassemble(EncX(63U, 5U, 0U, 6U, 846U)) == "fcfid f5, f6");
  REQUIRE(Disassemble(EncX(63U, 1U, 0U, 0U, 583U)) == "mffs f1");
  REQUIRE(Disassemble(EncX(63U, 4U, 8U, 0U, 64U)) == "mcrfs cr1, cr2");
  REQUIRE(Disassemble((63U << 26U) | (0xFFU << 17U) | (2U << 11U) | (711U << 1U)) ==
          "mtfsf 0xFF, f2");
  REQUIRE(Disassemble((63U << 26U) | (7U << 23U) | (3U << 12U) | (134U << 1U)) == "mtfsfi cr7, 3");
  REQUIRE(Disassemble(EncX(63U, 31U, 0U, 0U, 70U, true)) == "mtfsb0. 31");
  REQUIRE(Disassemble(EncX(63U, 29U, 0U, 0U, 38U)) == "mtfsb1 29");
}

TEST_CASE("PPC decoder: standard AltiVec and full 7-bit Xbox 360 VMX128 encoding",
          "[ppc][decoder][vmx128]") {
  // Standard AltiVec memory (primary 31), VA-form, VX-form, VXR-form (primary 4)
  REQUIRE(Disassemble(EncX(31U, 12U, 3U, 4U, 103U)) == "lvx v12, r3, r4");
  REQUIRE(Disassemble(EncX(31U, 12U, 3U, 4U, 519U)) == "lvlx v12, r3, r4");
  REQUIRE(Disassemble(EncX(31U, 12U, 3U, 4U, 935U)) == "stvrxl v12, r3, r4");

  const DecodedInstr vperm =
      DecodeInstruction((4U << 26U) | (1U << 21U) | (2U << 16U) | (3U << 11U) | (4U << 6U) | 43U);
  REQUIRE(vperm.opcode == PpcOpcode::kVperm);
  REQUIRE(Disassemble(vperm) == "vperm v1, v2, v3, v4");

  const DecodedInstr vsldoi =
      DecodeInstruction((4U << 26U) | (1U << 21U) | (2U << 16U) | (3U << 11U) | (12U << 6U) | 44U);
  REQUIRE(vsldoi.opcode == PpcOpcode::kVsldoi);
  REQUIRE(vsldoi.sh == 12U);
  REQUIRE(Disassemble(vsldoi) == "vsldoi v1, v2, v3, 12");

  const DecodedInstr vcmpeqfp_rc =
      DecodeInstruction((4U << 26U) | (5U << 21U) | (6U << 16U) | (7U << 11U) | 198U | 0x400U);
  REQUIRE(vcmpeqfp_rc.opcode == PpcOpcode::kVcmpeqfp);
  REQUIRE(vcmpeqfp_rc.rc_bit);
  REQUIRE(Disassemble(vcmpeqfp_rc) == "vcmpeqfp. v5, v6, v7");

  const DecodedInstr vspltisw =
      DecodeInstruction((4U << 26U) | (3U << 21U) | (0x1FU << 16U) | 908U);
  REQUIRE(vspltisw.opcode == PpcOpcode::kVspltisw);
  REQUIRE(vspltisw.simm == -1);
  REQUIRE(Disassemble(vspltisw) == "vspltisw v3, -1");

  REQUIRE(Disassemble((4U << 26U) | (2U << 21U) | 1540U) == "mfvscr v2");
  REQUIRE(Disassemble((4U << 26U) | (2U << 11U) | 1604U) == "mtvscr v2");

  // ---- VMX128 Primary 4 VX128_1 Load/Store across full 7-bit v0..v127 ----
  for (const std::uint32_t vd : {0U, 31U, 32U, 63U, 64U, 95U, 96U, 127U}) {
    const DecodedInstr lvx128 = DecodeInstruction(EncVx128Ls(vd, 11U, 1U, 195U));
    REQUIRE(lvx128.opcode == PpcOpcode::kLvx128);
    REQUIRE(lvx128.vd == vd);
    REQUIRE(lvx128.ra == 11U);
    REQUIRE(lvx128.rb == 1U);
    REQUIRE(Disassemble(lvx128) == ("lvx128 v" + std::to_string(vd) + ", r11, r1"));

    const DecodedInstr stvx128 = DecodeInstruction(EncVx128Ls(vd, 3U, 4U, 451U));
    REQUIRE(stvx128.opcode == PpcOpcode::kStvx128);
    REQUIRE(stvx128.vd == vd);
  }
  REQUIRE(DecodeInstruction(EncVx128Ls(99U, 3U, 4U, 1027U)).opcode == PpcOpcode::kLvlx128);
  REQUIRE(DecodeInstruction(EncVx128Ls(99U, 3U, 4U, 1091U)).opcode == PpcOpcode::kLvrx128);
  REQUIRE(DecodeInstruction(EncVx128Ls(99U, 3U, 4U, 1283U)).opcode == PpcOpcode::kStvlx128);
  REQUIRE(DecodeInstruction(EncVx128Ls(99U, 3U, 4U, 1347U)).opcode == PpcOpcode::kStvrx128);

  // ---- VMX128 Primary 4 VX128_5: vsldoi128 with 7-bit VD, VA, VB and SHB ----
  const std::uint32_t raw_vsldoi128 =
      (4U << 26U) | EncVd128(127U) | EncVa128(97U) | EncVb128(65U) | (11U << 6U) | 0x10U;
  const DecodedInstr vsldoi128 = DecodeInstruction(raw_vsldoi128);
  REQUIRE(vsldoi128.opcode == PpcOpcode::kVsldoi128);
  REQUIRE(vsldoi128.vd == 127U);
  REQUIRE(vsldoi128.va == 97U);
  REQUIRE(vsldoi128.vb == 65U);
  REQUIRE(vsldoi128.sh == 11U);
  REQUIRE(Disassemble(vsldoi128) == "vsldoi128 v127, v97, v65, 11");

  // ---- VMX128 Primary 5: vperm128 + FP/dot/pack/logic with 7-bit registers ----
  const std::uint32_t raw_vperm128 =
      (5U << 26U) | EncVd128(100U) | EncVa128(73U) | EncVb128(42U) | (6U << 6U);
  const DecodedInstr vperm128 = DecodeInstruction(raw_vperm128);
  REQUIRE(vperm128.opcode == PpcOpcode::kVperm128);
  REQUIRE(vperm128.vd == 100U);
  REQUIRE(vperm128.va == 73U);
  REQUIRE(vperm128.vb == 42U);
  REQUIRE(vperm128.vc == 6U);
  REQUIRE(Disassemble(vperm128) == "vperm128 v100, v73, v42, v6");

  const DecodedInstr vmsum4 = DecodeInstruction(EncVx128(5U, 120U, 88U, 64U, 464U));
  REQUIRE(vmsum4.opcode == PpcOpcode::kVmsum4fp128);
  REQUIRE(vmsum4.vd == 120U);
  REQUIRE(vmsum4.va == 88U);
  REQUIRE(vmsum4.vb == 64U);
  REQUIRE(Disassemble(vmsum4) == "vmsum4fp128 v120, v88, v64");

  REQUIRE(DecodeInstruction(EncVx128(5U, 33U, 66U, 99U, 16U)).opcode == PpcOpcode::kVaddfp128);
  REQUIRE(DecodeInstruction(EncVx128(5U, 33U, 66U, 99U, 208U)).opcode == PpcOpcode::kVmaddfp128);
  REQUIRE(DecodeInstruction(EncVx128(5U, 33U, 66U, 99U, 272U)).opcode == PpcOpcode::kVmaddcfp128);
  REQUIRE(DecodeInstruction(EncVx128(5U, 33U, 66U, 99U, 400U)).opcode == PpcOpcode::kVmsum3fp128);
  REQUIRE(DecodeInstruction(EncVx128(5U, 33U, 66U, 99U, 512U)).opcode == PpcOpcode::kVpkshss128);
  REQUIRE(DecodeInstruction(EncVx128(5U, 33U, 66U, 99U, 528U)).opcode == PpcOpcode::kVand128);
  REQUIRE(DecodeInstruction(EncVx128(5U, 33U, 66U, 99U, 848U)).opcode == PpcOpcode::kVsel128);
  REQUIRE(DecodeInstruction(EncVx128(5U, 33U, 66U, 99U, 976U)).opcode == PpcOpcode::kVsro128);

  // ---- VMX128 Primary 6: compares (Rc=0/1), vpermwi128, vpkd3d128, vrlimi128, VX128_3 ----
  const DecodedInstr vcmpge_rc = DecodeInstruction(EncVx128(6U, 70U, 80U, 90U, 192U));
  REQUIRE(vcmpge_rc.opcode == PpcOpcode::kVcmpgefp128);
  REQUIRE(vcmpge_rc.rc_bit);
  REQUIRE(vcmpge_rc.vd == 70U);
  REQUIRE(vcmpge_rc.va == 80U);
  REQUIRE(vcmpge_rc.vb == 90U);
  REQUIRE(Disassemble(vcmpge_rc) == "vcmpgefp128. v70, v80, v90");

  // vpermwi128 v105, v77, 0xE4 (0xE4 = 0b111_00100 -> hi3=7 in bits 8:6, lo5=4 in bits 20:16)
  const std::uint32_t raw_vpermwi128 =
      (6U << 26U) | EncVd128(105U) | EncVb128(77U) | (0x04U << 16U) | (0x7U << 6U) | 528U;
  const DecodedInstr vpermwi = DecodeInstruction(raw_vpermwi128);
  REQUIRE(vpermwi.opcode == PpcOpcode::kVpermwi128);
  REQUIRE(vpermwi.vd == 105U);
  REQUIRE(vpermwi.vb == 77U);
  REQUIRE(vpermwi.perm == 0xE4U);
  REQUIRE(Disassemble(vpermwi) == "vpermwi128 v105, v77, 0xE4");

  // Authentic Xbox 360 XMMatrixIdentity vpermwi128 bit patterns (0xEA, 0xBA, 0xAE, 0xAB)
  const std::array<std::pair<std::uint32_t, std::uint8_t>, 6> retail_vpermwi = {{
      {0x1BEAE3D5U, 0xEAU},  // (W,Z,Z,Z)
      {0x1BDAE355U, 0xBAU},  // (Z,W,Z,Z)
      {0x1BAEE355U, 0xAEU},  // (Z,Z,W,Z)
      {0x1B8BE355U, 0xABU},  // (Z,Z,Z,W)
      {0x19ABFB51U, 0xABU},
      {0x1981FA11U, 0x01U},
  }};
  for (const auto& [raw_word, expected_perm] : retail_vpermwi) {
    const DecodedInstr d = DecodeInstruction(raw_word);
    REQUIRE(d.opcode == PpcOpcode::kVpermwi128);
    CHECK(d.perm == expected_perm);
  }

  // vpkd3d128 v127, v64, type=5, pack=2, rot=3
  const std::uint32_t raw_vpkd3d128 =
      (6U << 26U) | EncVd128(127U) | EncVb128(64U) | (5U << 18U) | (2U << 16U) | (3U << 6U) | 1552U;
  const DecodedInstr vpkd3d = DecodeInstruction(raw_vpkd3d128);
  REQUIRE(vpkd3d.opcode == PpcOpcode::kVpkd3d128);
  REQUIRE(vpkd3d.vd == 127U);
  REQUIRE(vpkd3d.vb == 64U);
  REQUIRE(vpkd3d.d3d_type == 5U);
  REQUIRE(vpkd3d.d3d_pack == 2U);
  REQUIRE(vpkd3d.d3d_rot == 3U);
  REQUIRE(Disassemble(vpkd3d) == "vpkd3d128 v127, v64, 5, 2, 3");

  // vrlimi128 v50, v100, 15, 2
  const std::uint32_t raw_vrlimi128 =
      (6U << 26U) | EncVd128(50U) | EncVb128(100U) | (15U << 16U) | (2U << 6U) | 1808U;
  const DecodedInstr vrlimi = DecodeInstruction(raw_vrlimi128);
  REQUIRE(vrlimi.opcode == PpcOpcode::kVrlimi128);
  REQUIRE(vrlimi.vd == 50U);
  REQUIRE(vrlimi.vb == 100U);
  REQUIRE(vrlimi.uimm == 15U);
  REQUIRE(vrlimi.d3d_rot == 2U);
  REQUIRE(Disassemble(vrlimi) == "vrlimi128 v50, v100, 15, 2");

  // VX128_3: vcfpsxws128, vrefp128, vspltw128, vspltisw128, vupkd3d128
  const DecodedInstr vcfpsxws = DecodeInstruction(EncVx128_3(80U, 7U, 45U, 560U));
  REQUIRE(vcfpsxws.opcode == PpcOpcode::kVcfpsxws128);
  REQUIRE(vcfpsxws.uimm == 7U);
  REQUIRE(Disassemble(vcfpsxws) == "vcfpsxws128 v80, v45, 7");

  const DecodedInstr vrefp128 = DecodeInstruction(EncVx128_3(90U, 0U, 120U, 1584U));
  REQUIRE(vrefp128.opcode == PpcOpcode::kVrefp128);
  REQUIRE(Disassemble(vrefp128) == "vrefp128 v90, v120");

  const DecodedInstr vspltisw128 = DecodeInstruction(EncVx128_3(111U, 0x1EU, 0U, 1904U));
  REQUIRE(vspltisw128.opcode == PpcOpcode::kVspltisw128);
  REQUIRE(vspltisw128.simm == -2);
  REQUIRE(Disassemble(vspltisw128) == "vspltisw128 v111, -2");

  // vupkd3d128: 3-bit d3d_type lives in bits [20:18] (uimm = d3d_type << 2, matching vpkd3d128).
  const DecodedInstr vupkd3d = DecodeInstruction(EncVx128_3(64U, 3U << 2U, 127U, 2032U));
  REQUIRE(vupkd3d.opcode == PpcOpcode::kVupkd3d128);
  REQUIRE(vupkd3d.d3d_type == 3U);
  REQUIRE(Disassemble(vupkd3d) == "vupkd3d128 v64, v127, 3");
  for (std::uint32_t t = 0U; t < 8U; ++t) {
    const DecodedInstr d = DecodeInstruction(EncVx128_3(64U, t << 2U, 127U, 2032U));
    REQUIRE(d.opcode == PpcOpcode::kVupkd3d128);
    CHECK(d.d3d_type == t);
  }

  // VX128 Primary 6 word shifts/rotates (bit 4 == 1, bit 9 == 0) across full 7-bit v0..v127!
  const DecodedInstr vrlw128 = DecodeInstruction(EncVx128(6U, 99U, 101U, 103U, 80U));
  REQUIRE(vrlw128.opcode == PpcOpcode::kVrlw128);
  REQUIRE(vrlw128.vd == 99U);
  REQUIRE(vrlw128.va == 101U);
  REQUIRE(vrlw128.vb == 103U);
  REQUIRE(Disassemble(vrlw128) == "vrlw128 v99, v101, v103");
  REQUIRE(DecodeInstruction(EncVx128(6U, 33U, 66U, 99U, 208U)).opcode == PpcOpcode::kVslw128);
  REQUIRE(DecodeInstruction(EncVx128(6U, 33U, 66U, 99U, 336U)).opcode == PpcOpcode::kVsraw128);
  REQUIRE(DecodeInstruction(EncVx128(6U, 33U, 66U, 99U, 464U)).opcode == PpcOpcode::kVsrw128);
}

TEST_CASE("PPC decoder: unknown opcodes, metadata bounds, and full disasm branch coverage",
          "[ppc][decoder]") {
  // Invalid primary opcodes & invalid sub-opcodes
  for (const std::uint32_t bad :
       {0x00000000U, 0x04000000U, (4U << 26U) | 0x23U, (4U << 26U) | (5U << 6U) | 0x03U,
        (4U << 26U) | 0x7C0U, (6U << 26U) | 0x010U, (6U << 26U) | (30U << 6U) | 0x030U,
        (6U << 26U) | 0x410U, (17U << 26U), (19U << 26U) | (500U << 1U), (30U << 26U) | (15U << 1U),
        (31U << 26U) | (1023U << 1U), (59U << 26U) | (1U << 1U), (63U << 26U) | (1U << 1U)}) {
    const DecodedInstr d = DecodeInstruction(bad);
    REQUIRE_FALSE(d.IsValid());
    REQUIRE(d.opcode == PpcOpcode::kUnknown);
    REQUIRE(Disassemble(d).starts_with(".long 0x"));
  }

  // OOB enum metadata guards
  const auto oob = static_cast<PpcOpcode>(0xFFFFU);
  REQUIRE(OpcodeName(oob) == "unknown");
  REQUIRE(OpcodeCategory(oob) == PpcOpcodeCategory::kUnknown);

  // Additional disasm / decoder branch coverage for system & misc instructions
  REQUIRE(Disassemble(EncX(31U, 3U, 0U, 0U, 83U)) == "mfmsr r3");
  REQUIRE(Disassemble(EncX(31U, 3U, 1U, 0U, 146U)) == "mtmsr r3, 1");
  REQUIRE(Disassemble(EncX(31U, 3U, 0U, 0U, 178U)) == "mtmsrd r3");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 0U, 595U)) == "mfsr r3, 4");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 0U, 210U)) == "mtsr 4, r3");
  REQUIRE(Disassemble(EncX(31U, 3U, 0U, 4U, 659U)) == "mfsrin r3, r4");
  REQUIRE(Disassemble(EncX(31U, 3U, 0U, 4U, 242U)) == "mtsrin r3, r4");
  REQUIRE(Disassemble(EncX(31U, 0U, 0U, 4U, 306U)) == "tlbie r4");
  REQUIRE(Disassemble(EncX(31U, 0U, 0U, 0U, 370U)) == "tlbia");
  REQUIRE(Disassemble(EncX(31U, 4U, 0U, 0U, 512U)) == "mcrxr cr1");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 8U, 597U)) == "lswi r3, r4, 8");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 8U, 725U)) == "stswi r3, r4, 8");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 508U)) == "cmpb r4, r3, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 824U)) == "srawi r4, r3, 5");
  REQUIRE(Disassemble(EncD(32U, 3U, 4U, 0x10)) == "lwz r3, 0x10(r4)");
  REQUIRE(Disassemble(EncD(36U, 3U, 4U, -0x10)) == "stw r3, -0x10(r4)");
  REQUIRE(Disassemble(EncD(24U, 3U, 4U, 0x1234)) == "ori r4, r3, 0x1234");
  REQUIRE(Disassemble(EncD(25U, 3U, 4U, 0x1234)) == "oris r4, r3, 0x1234");
  REQUIRE(Disassemble(EncD(26U, 3U, 4U, 0x1234)) == "xori r4, r3, 0x1234");
  REQUIRE(Disassemble(EncD(27U, 3U, 4U, 0x1234)) == "xoris r4, r3, 0x1234");
  REQUIRE(Disassemble(EncD(29U, 3U, 4U, 0x1234)) == "andis. r4, r3, 0x1234");
  REQUIRE(Disassemble(EncD(7U, 3U, 4U, 5)) == "mulli r3, r4, 0x5");
  REQUIRE(Disassemble(EncD(8U, 3U, 4U, 5)) == "subfic r3, r4, 0x5");
  REQUIRE(Disassemble(EncD(12U, 3U, 4U, 5)) == "addic r3, r4, 0x5");
  REQUIRE(Disassemble(EncD(13U, 3U, 4U, 5)) == "addic. r3, r4, 0x5");
  REQUIRE(Disassemble(EncD(33U, 3U, 4U, 4)) == "lwzu r3, 0x4(r4)");
  REQUIRE(Disassemble(EncD(34U, 3U, 4U, 4)) == "lbz r3, 0x4(r4)");
  REQUIRE(Disassemble(EncD(35U, 3U, 4U, 4)) == "lbzu r3, 0x4(r4)");
  REQUIRE(Disassemble(EncD(37U, 3U, 4U, 4)) == "stwu r3, 0x4(r4)");
  REQUIRE(Disassemble(EncD(38U, 3U, 4U, 4)) == "stb r3, 0x4(r4)");
  REQUIRE(Disassemble(EncD(39U, 3U, 4U, 4)) == "stbu r3, 0x4(r4)");
  REQUIRE(Disassemble(EncD(40U, 3U, 4U, 4)) == "lhz r3, 0x4(r4)");
  REQUIRE(Disassemble(EncD(41U, 3U, 4U, 4)) == "lhzu r3, 0x4(r4)");
  REQUIRE(Disassemble(EncD(42U, 3U, 4U, 4)) == "lha r3, 0x4(r4)");
  REQUIRE(Disassemble(EncD(43U, 3U, 4U, 4)) == "lhau r3, 0x4(r4)");
  REQUIRE(Disassemble(EncD(44U, 3U, 4U, 4)) == "sth r3, 0x4(r4)");
  REQUIRE(Disassemble(EncD(45U, 3U, 4U, 4)) == "sthu r3, 0x4(r4)");
  REQUIRE(Disassemble(EncD(46U, 3U, 4U, 4)) == "lmw r3, 0x4(r4)");
  REQUIRE(Disassemble(EncD(47U, 3U, 4U, 4)) == "stmw r3, 0x4(r4)");
  REQUIRE(Disassemble(EncD(49U, 3U, 4U, 4)) == "lfsu f3, 0x4(r4)");
  REQUIRE(Disassemble(EncD(50U, 3U, 4U, 4)) == "lfd f3, 0x4(r4)");
  REQUIRE(Disassemble(EncD(51U, 3U, 4U, 4)) == "lfdu f3, 0x4(r4)");
  REQUIRE(Disassemble(EncD(52U, 3U, 4U, 4)) == "stfs f3, 0x4(r4)");
  REQUIRE(Disassemble(EncD(53U, 3U, 4U, 4)) == "stfsu f3, 0x4(r4)");
  REQUIRE(Disassemble(EncD(55U, 3U, 4U, 4)) == "stfdu f3, 0x4(r4)");
  REQUIRE(Disassemble((20U << 26U) | (3U << 21U) | (4U << 16U) | (1U << 11U) | (2U << 6U) |
                      (3U << 1U)) == "rlwimi r4, r3, 1, 2, 3");

  // Exercise remaining decoder & disassembler instruction families for full branch coverage.
  REQUIRE(Disassemble(EncX(19U, 0U, 0U, 0U, 18U)) == "rfid");
  REQUIRE(Disassemble(EncX(19U, 1U, 2U, 3U, 33U)) == "crnor 1, 2, 3");
  REQUIRE(Disassemble(EncX(19U, 1U, 2U, 3U, 129U)) == "crandc 1, 2, 3");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 8U)) == "subfc r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 10U)) == "addc r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 40U)) == "subf r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 9U)) == "mulhdu r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 28U)) == "and r4, r3, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 60U)) == "andc r4, r3, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 444U)) == "or r4, r3, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 412U)) == "orc r4, r3, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 316U)) == "xor r4, r3, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 476U)) == "nand r4, r3, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 124U)) == "nor r4, r3, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 284U)) == "eqv r4, r3, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 87U)) == "lbzx r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 119U)) == "lbzux r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 279U)) == "lhzx r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 311U)) == "lhzux r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 343U)) == "lhax r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 375U)) == "lhaux r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 23U)) == "lwzx r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 55U)) == "lwzux r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 341U)) == "lwax r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 373U)) == "lwaux r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 21U)) == "ldx r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 53U)) == "ldux r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 790U)) == "lhbrx r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 534U)) == "lwbrx r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 532U)) == "ldbrx r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 533U)) == "lswx r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 215U)) == "stbx r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 247U)) == "stbux r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 407U)) == "sthx r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 439U)) == "sthux r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 151U)) == "stwx r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 183U)) == "stwux r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 149U)) == "stdx r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 181U)) == "stdux r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 918U)) == "sthbrx r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 662U)) == "stwbrx r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 660U)) == "stdbrx r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 661U)) == "stswx r3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 0U, 4U, 5U, 86U)) == "dcbf r4, r5");
  REQUIRE(Disassemble(EncX(31U, 0U, 4U, 5U, 54U)) == "dcbst r4, r5");
  REQUIRE(Disassemble(EncX(31U, 0U, 4U, 5U, 470U)) == "dcbi r4, r5");
  REQUIRE(Disassemble(0x7C6043A6U) == "mtspr 256, r3");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 535U)) == "lfsx f3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 567U)) == "lfsux f3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 663U)) == "stfsx f3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 695U)) == "stfsux f3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 727U)) == "stfdx f3, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 3U, 4U, 5U, 759U)) == "stfdux f3, r4, r5");
  REQUIRE(Disassemble(EncA(63U, 1U, 2U, 3U, 0U, 21U)) == "fadd f1, f2, f3");
  REQUIRE(Disassemble(EncA(63U, 1U, 2U, 0U, 3U, 25U)) == "fmul f1, f2, f3");
  REQUIRE(Disassemble(EncA(63U, 1U, 0U, 2U, 0U, 22U)) == "fsqrt f1, f2");
  REQUIRE(Disassemble(EncX(31U, 2U, 4U, 5U, 6U)) == "lvsl v2, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 2U, 4U, 5U, 38U)) == "lvsr v2, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 2U, 4U, 5U, 7U)) == "lvebx v2, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 2U, 4U, 5U, 39U)) == "lvehx v2, r4, r5");
  REQUIRE(Disassemble(EncX(31U, 2U, 4U, 5U, 71U)) == "lvewx v2, r4, r5");
  REQUIRE(Disassemble((4U << 26U) | (1U << 21U) | (2U << 16U) | (3U << 11U) | (4U << 6U) | 32U) ==
          "vmhaddshs v1, v2, v3, v4");
  REQUIRE(Disassemble((4U << 26U) | (1U << 21U) | (2U << 16U) | (3U << 11U) | (4U << 6U) | 42U) ==
          "vsel v1, v2, v3, v4");
  REQUIRE(Disassemble((4U << 26U) | (1U << 21U) | (2U << 16U) | (3U << 11U) | 524U) ==
          "vspltb v1, v3, 2");
  REQUIRE(Disassemble((4U << 26U) | (1U << 21U) | (2U << 16U) | (3U << 11U) | 588U) ==
          "vsplth v1, v3, 2");
  REQUIRE(Disassemble((4U << 26U) | (1U << 21U) | (2U << 16U) | (3U << 11U) | 652U) ==
          "vspltw v1, v3, 2");
  REQUIRE(Disassemble((4U << 26U) | (1U << 21U) | (2U << 16U) | (3U << 11U) | 778U) ==
          "vcfux v1, v3, 2");
  REQUIRE(Disassemble((4U << 26U) | (1U << 21U) | (2U << 16U) | 780U) == "vspltisb v1, 2");
  REQUIRE(Disassemble((4U << 26U) | (1U << 21U) | (2U << 16U) | 844U) == "vspltish v1, 2");
  REQUIRE(Disassemble((4U << 26U) | (1U << 21U) | (3U << 11U) | 266U) == "vrefp v1, v3");
  REQUIRE(Disassemble((4U << 26U) | (1U << 21U) | (3U << 11U) | 526U) == "vupkhsb v1, v3");
  REQUIRE(Disassemble((4U << 26U) | (1U << 21U) | (3U << 11U) | 974U) == "vupklpx v1, v3");
}

TEST_CASE("PPC decoder: VMX128 Primary-6 unary unpacks (vupkhsb/lsb vs vupkhsh/lsh)",
          "[ppc][decoder][vmx128]") {
  // Raw retail XDK encodings (Diablo III Bink deblocking filter 0x82D3D710 & audio/image unpacks):
  //   0x380 (b10=0, b5=0) -> vupkhsb128 (signed bytes -> 16-bit halfwords)
  //   0x3C0 (b10=0, b5=0) -> vupklsb128 (signed bytes -> 16-bit halfwords)
  //   0x7A0 (b10=1, b5=1) -> vupkhsh128 (signed halfwords -> 32-bit words)
  //   0x7E0 (b10=1, b5=1) -> vupklsh128 (signed halfwords -> 32-bit words)
  const DecodedInstr d_hsh = DecodeInstruction(0x19A08FA4U);
  REQUIRE(d_hsh.opcode == PpcOpcode::kVupkhsh128);
  REQUIRE(d_hsh.vd == 45U);
  REQUIRE(d_hsh.va == 0U);
  REQUIRE(d_hsh.vb == 17U);
  REQUIRE(Disassemble(d_hsh) == "vupkhsh128 v45, v17");

  const DecodedInstr d_lsh = DecodeInstruction(0x19C08FE4U);
  REQUIRE(d_lsh.opcode == PpcOpcode::kVupklsh128);
  REQUIRE(d_lsh.vd == 46U);
  REQUIRE(d_lsh.va == 0U);
  REQUIRE(d_lsh.vb == 17U);
  REQUIRE(Disassemble(d_lsh) == "vupklsh128 v46, v17");

  const DecodedInstr d_hsh2 = DecodeInstruction(0x1B00E7A5U);
  REQUIRE(d_hsh2.opcode == PpcOpcode::kVupkhsh128);
  REQUIRE(d_hsh2.vd == 56U);
  REQUIRE(d_hsh2.va == 0U);
  REQUIRE(d_hsh2.vb == 60U);
  REQUIRE(Disassemble(d_hsh2) == "vupkhsh128 v56, v60");

  const DecodedInstr d_lsh2 = DecodeInstruction(0x1AE0E7E5U);
  REQUIRE(d_lsh2.opcode == PpcOpcode::kVupklsh128);
  REQUIRE(d_lsh2.vd == 55U);
  REQUIRE(d_lsh2.va == 0U);
  REQUIRE(d_lsh2.vb == 60U);
  REQUIRE(Disassemble(d_lsh2) == "vupklsh128 v55, v60");

  const DecodedInstr d_hsb = DecodeInstruction(0x1AA0D385U);
  REQUIRE(d_hsb.opcode == PpcOpcode::kVupkhsb128);
  REQUIRE(d_hsb.vd == 53U);
  REQUIRE(d_hsb.va == 0U);
  REQUIRE(d_hsb.vb == 58U);
  REQUIRE(Disassemble(d_hsb) == "vupkhsb128 v53, v58");

  const DecodedInstr d_lsb = DecodeInstruction(0x1B6013C4U);
  REQUIRE(d_lsb.opcode == PpcOpcode::kVupklsb128);
  REQUIRE(d_lsb.vd == 59U);
  REQUIRE(d_lsb.va == 0U);
  REQUIRE(d_lsb.vb == 2U);
  REQUIRE(Disassemble(d_lsb) == "vupklsb128 v59, v2");

  // Reserved mixed bit-10/bit-5 patterns (0x3A0, 0x3E0, 0x780, 0x7C0) must decode as kUnknown.
  for (const std::uint32_t reserved_xo : {0x3A0U, 0x3E0U, 0x780U, 0x7C0U}) {
    const std::uint32_t raw = (6U << 26U) | (1U << 21U) | (2U << 11U) | reserved_xo;
    CHECK(DecodeInstruction(raw).opcode == PpcOpcode::kUnknown);
  }
}

}  // namespace
}  // namespace xello::cpu::ppc
