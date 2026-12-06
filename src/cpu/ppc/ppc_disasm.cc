// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/ppc/ppc_decoder.h"

#include <cstdio>
#include <string>
#include <string_view>

namespace xello::cpu::ppc {

namespace {

std::string FormatHex32(std::uint32_t value) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%X", value);
  return {buf};
}

std::string FormatHex8(std::uint32_t value) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%02X", value & 0xFFU);
  return {buf};
}

std::string FormatSignedDisp(std::int32_t value) {
  char buf[24];
  if (value < 0) {
    std::snprintf(buf, sizeof(buf), "-0x%X", static_cast<unsigned>(-value));
  } else {
    std::snprintf(buf, sizeof(buf), "0x%X", static_cast<unsigned>(value));
  }
  return {buf};
}

std::string RegGpr(std::uint8_t r) {
  return "r" + std::to_string(r);
}

std::string RegFpr(std::uint8_t f) {
  return "f" + std::to_string(f);
}

std::string RegVr(std::uint8_t v) {
  return "v" + std::to_string(v);
}

std::string RegCr(std::uint8_t cr) {
  return "cr" + std::to_string(cr);
}

std::string FormatMemDisp(std::int32_t disp, std::uint8_t ra) {
  return FormatSignedDisp(disp) + "(" + RegGpr(ra) + ")";
}

std::string FormatWithModifiers(std::string_view base, bool oe, bool rc) {
  std::string out(base);
  if (oe) {
    out.push_back('o');
  }
  if (rc && !base.ends_with('.')) {
    out.push_back('.');
  }
  return out;
}

std::string FormatBranchMnemonic(std::string_view base, bool lk, bool aa) {
  std::string out(base);
  if (lk) {
    out.push_back('l');
  }
  if (aa) {
    out.push_back('a');
  }
  return out;
}

}  // namespace

std::string Disassemble(const DecodedInstr& instr) {
  const PpcOpcode op = instr.opcode;
  if (op == PpcOpcode::kUnknown) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), ".long 0x%08X", instr.raw);
    return {buf};
  }

  // Canonical simplified mnemonics for readability.
  if (op == PpcOpcode::kOri && instr.rs == 0U && instr.ra == 0U && instr.uimm == 0U) {
    return "nop";
  }
  if (op == PpcOpcode::kAddi && instr.ra == 0U) {
    return "li " + RegGpr(instr.rd) + ", " + FormatSignedDisp(instr.simm);
  }
  if (op == PpcOpcode::kAddis && instr.ra == 0U) {
    return "lis " + RegGpr(instr.rd) + ", " + FormatSignedDisp(instr.simm);
  }
  if (op == PpcOpcode::kOr && instr.rs == instr.rb) {
    return FormatWithModifiers("mr", false, instr.rc_bit) + " " + RegGpr(instr.ra) + ", " +
           RegGpr(instr.rs);
  }
  if (op == PpcOpcode::kBclr && instr.IsUnconditionalBranch()) {
    return instr.lk_bit ? "blrl" : "blr";
  }
  if (op == PpcOpcode::kBcctr && instr.IsUnconditionalBranch()) {
    return instr.lk_bit ? "bctrl" : "bctr";
  }
  if (op == PpcOpcode::kMfspr) {
    if (instr.spr == 8U) {
      return "mflr " + RegGpr(instr.rd);
    }
    if (instr.spr == 9U) {
      return "mfctr " + RegGpr(instr.rd);
    }
    if (instr.spr == 1U) {
      return "mfxer " + RegGpr(instr.rd);
    }
  }
  if (op == PpcOpcode::kMtspr) {
    if (instr.spr == 8U) {
      return "mtlr " + RegGpr(instr.rs);
    }
    if (instr.spr == 9U) {
      return "mtctr " + RegGpr(instr.rs);
    }
    if (instr.spr == 1U) {
      return "mtxer " + RegGpr(instr.rs);
    }
  }

  const std::string_view base_name = OpcodeName(op);

  switch (op) {
    // ---- Branches ----
    case PpcOpcode::kB:
      return FormatBranchMnemonic("b", instr.lk_bit, instr.aa_bit) + " " +
             FormatHex32(instr.branch_target);

    case PpcOpcode::kBc:
      return FormatBranchMnemonic("bc", instr.lk_bit, instr.aa_bit) + " " +
             std::to_string(instr.bo) + ", " + std::to_string(instr.bi) + ", " +
             FormatHex32(instr.branch_target);

    case PpcOpcode::kBclr:
    case PpcOpcode::kBcctr:
      return FormatBranchMnemonic(base_name, instr.lk_bit, false) + " " + std::to_string(instr.bo) +
             ", " + std::to_string(instr.bi);

    case PpcOpcode::kSc:
      return instr.uimm == 0U ? "sc" : ("sc " + std::to_string(instr.uimm));

    case PpcOpcode::kRfid:
    case PpcOpcode::kIsync:
    case PpcOpcode::kSync:
    case PpcOpcode::kLwsync:
    case PpcOpcode::kPtesync:
    case PpcOpcode::kEieio:
    case PpcOpcode::kTlbia:
    case PpcOpcode::kTlbsync:
    case PpcOpcode::kSlbia:
      return std::string(base_name);

    // ---- Condition Register Logical ----
    case PpcOpcode::kMcrf:
    case PpcOpcode::kMcrfs:
      return std::string(base_name) + " " + RegCr(instr.rd) + ", " + RegCr(instr.ra);

    case PpcOpcode::kCrnor:
    case PpcOpcode::kCrandc:
    case PpcOpcode::kCrxor:
    case PpcOpcode::kCrnand:
    case PpcOpcode::kCrand:
    case PpcOpcode::kCreqv:
    case PpcOpcode::kCrorc:
    case PpcOpcode::kCror:
      return std::string(base_name) + " " + std::to_string(instr.rd) + ", " +
             std::to_string(instr.ra) + ", " + std::to_string(instr.rb);

    // ---- Traps ----
    case PpcOpcode::kTwi:
    case PpcOpcode::kTdi:
      return std::string(base_name) + " " + std::to_string(instr.bo) + ", " + RegGpr(instr.ra) +
             ", " + FormatSignedDisp(instr.simm);

    case PpcOpcode::kTw:
    case PpcOpcode::kTd:
      return std::string(base_name) + " " + std::to_string(instr.bo) + ", " + RegGpr(instr.ra) +
             ", " + RegGpr(instr.rb);

    // ---- Integer Compare ----
    case PpcOpcode::kCmpi:
      return std::string(instr.l_bit != 0U ? "cmpdi " : "cmpwi ") + RegCr(instr.rd) + ", " +
             RegGpr(instr.ra) + ", " + FormatSignedDisp(instr.simm);

    case PpcOpcode::kCmpli:
      return std::string(instr.l_bit != 0U ? "cmpldi " : "cmplwi ") + RegCr(instr.rd) + ", " +
             RegGpr(instr.ra) + ", " + FormatHex32(instr.uimm);

    case PpcOpcode::kCmp:
      return std::string(instr.l_bit != 0U ? "cmpd " : "cmpw ") + RegCr(instr.rd) + ", " +
             RegGpr(instr.ra) + ", " + RegGpr(instr.rb);

    case PpcOpcode::kCmpl:
      return std::string(instr.l_bit != 0U ? "cmpld " : "cmplw ") + RegCr(instr.rd) + ", " +
             RegGpr(instr.ra) + ", " + RegGpr(instr.rb);

    // ---- Integer Arithmetic Immediate ----
    case PpcOpcode::kAddi:
    case PpcOpcode::kAddis:
    case PpcOpcode::kAddic:
    case PpcOpcode::kAddicDot:
    case PpcOpcode::kSubfic:
    case PpcOpcode::kMulli:
      return std::string(base_name) + " " + RegGpr(instr.rd) + ", " + RegGpr(instr.ra) + ", " +
             FormatSignedDisp(instr.simm);

    // ---- Integer Arithmetic 2-Operand ----
    case PpcOpcode::kNeg:
    case PpcOpcode::kAddme:
    case PpcOpcode::kAddze:
    case PpcOpcode::kSubfme:
    case PpcOpcode::kSubfze:
      return FormatWithModifiers(base_name, instr.oe_bit, instr.rc_bit) + " " + RegGpr(instr.rd) +
             ", " + RegGpr(instr.ra);

    // ---- Integer Arithmetic 3-Operand ----
    case PpcOpcode::kAdd:
    case PpcOpcode::kAddc:
    case PpcOpcode::kAdde:
    case PpcOpcode::kSubf:
    case PpcOpcode::kSubfc:
    case PpcOpcode::kSubfe:
    case PpcOpcode::kMullw:
    case PpcOpcode::kMulhw:
    case PpcOpcode::kMulhwu:
    case PpcOpcode::kMulld:
    case PpcOpcode::kMulhd:
    case PpcOpcode::kMulhdu:
    case PpcOpcode::kDivw:
    case PpcOpcode::kDivwu:
    case PpcOpcode::kDivd:
    case PpcOpcode::kDivdu:
      return FormatWithModifiers(base_name, instr.oe_bit, instr.rc_bit) + " " + RegGpr(instr.rd) +
             ", " + RegGpr(instr.ra) + ", " + RegGpr(instr.rb);

    // ---- Integer Logical Immediate ----
    case PpcOpcode::kOri:
    case PpcOpcode::kOris:
    case PpcOpcode::kXori:
    case PpcOpcode::kXoris:
    case PpcOpcode::kAndiDot:
    case PpcOpcode::kAndisDot:
      return std::string(base_name) + " " + RegGpr(instr.ra) + ", " + RegGpr(instr.rs) + ", " +
             FormatHex32(instr.uimm);

    // ---- Integer Logical / Shift Register 3-Operand (ra, rs, rb) ----
    case PpcOpcode::kAnd:
    case PpcOpcode::kAndc:
    case PpcOpcode::kOr:
    case PpcOpcode::kOrc:
    case PpcOpcode::kXor:
    case PpcOpcode::kNand:
    case PpcOpcode::kNor:
    case PpcOpcode::kEqv:
    case PpcOpcode::kCmpb:
    case PpcOpcode::kSlw:
    case PpcOpcode::kSrw:
    case PpcOpcode::kSraw:
    case PpcOpcode::kSld:
    case PpcOpcode::kSrd:
    case PpcOpcode::kSrad:
      return FormatWithModifiers(base_name, false, instr.rc_bit) + " " + RegGpr(instr.ra) + ", " +
             RegGpr(instr.rs) + ", " + RegGpr(instr.rb);

    // ---- Integer Unary Bit Ops (ra, rs) ----
    case PpcOpcode::kExtsb:
    case PpcOpcode::kExtsh:
    case PpcOpcode::kExtsw:
    case PpcOpcode::kCntlzw:
    case PpcOpcode::kCntlzd:
    case PpcOpcode::kPopcntb:
      return FormatWithModifiers(base_name, false, instr.rc_bit) + " " + RegGpr(instr.ra) + ", " +
             RegGpr(instr.rs);

    // ---- Integer Shift Immediate ----
    case PpcOpcode::kSrawi:
    case PpcOpcode::kSradi:
      return FormatWithModifiers(base_name, false, instr.rc_bit) + " " + RegGpr(instr.ra) + ", " +
             RegGpr(instr.rs) + ", " + std::to_string(instr.sh);

    // ---- Integer Rotate & Mask ----
    case PpcOpcode::kRlwimi:
    case PpcOpcode::kRlwinm:
      return FormatWithModifiers(base_name, false, instr.rc_bit) + " " + RegGpr(instr.ra) + ", " +
             RegGpr(instr.rs) + ", " + std::to_string(instr.sh) + ", " + std::to_string(instr.mb) +
             ", " + std::to_string(instr.me);

    case PpcOpcode::kRlwnm:
      return FormatWithModifiers(base_name, false, instr.rc_bit) + " " + RegGpr(instr.ra) + ", " +
             RegGpr(instr.rs) + ", " + RegGpr(instr.rb) + ", " + std::to_string(instr.mb) + ", " +
             std::to_string(instr.me);

    case PpcOpcode::kRldicl:
    case PpcOpcode::kRldic:
    case PpcOpcode::kRldimi:
      return FormatWithModifiers(base_name, false, instr.rc_bit) + " " + RegGpr(instr.ra) + ", " +
             RegGpr(instr.rs) + ", " + std::to_string(instr.sh) + ", " + std::to_string(instr.mb);

    case PpcOpcode::kRldicr:
      return FormatWithModifiers(base_name, false, instr.rc_bit) + " " + RegGpr(instr.ra) + ", " +
             RegGpr(instr.rs) + ", " + std::to_string(instr.sh) + ", " + std::to_string(instr.me);

    case PpcOpcode::kRldcl:
      return FormatWithModifiers(base_name, false, instr.rc_bit) + " " + RegGpr(instr.ra) + ", " +
             RegGpr(instr.rs) + ", " + RegGpr(instr.rb) + ", " + std::to_string(instr.mb);

    case PpcOpcode::kRldcr:
      return FormatWithModifiers(base_name, false, instr.rc_bit) + " " + RegGpr(instr.ra) + ", " +
             RegGpr(instr.rs) + ", " + RegGpr(instr.rb) + ", " + std::to_string(instr.me);

    // ---- Integer D/DS-form Loads ----
    case PpcOpcode::kLbz:
    case PpcOpcode::kLbzu:
    case PpcOpcode::kLhz:
    case PpcOpcode::kLhzu:
    case PpcOpcode::kLha:
    case PpcOpcode::kLhau:
    case PpcOpcode::kLwz:
    case PpcOpcode::kLwzu:
    case PpcOpcode::kLwa:
    case PpcOpcode::kLd:
    case PpcOpcode::kLdu:
    case PpcOpcode::kLmw:
      return std::string(base_name) + " " + RegGpr(instr.rd) + ", " +
             FormatMemDisp(instr.simm, instr.ra);

    // ---- Integer D/DS-form Stores ----
    case PpcOpcode::kStb:
    case PpcOpcode::kStbu:
    case PpcOpcode::kSth:
    case PpcOpcode::kSthu:
    case PpcOpcode::kStw:
    case PpcOpcode::kStwu:
    case PpcOpcode::kStd:
    case PpcOpcode::kStdu:
    case PpcOpcode::kStmw:
      return std::string(base_name) + " " + RegGpr(instr.rs) + ", " +
             FormatMemDisp(instr.simm, instr.ra);

    // ---- Integer Indexed Loads & LL ----
    case PpcOpcode::kLbzx:
    case PpcOpcode::kLbzux:
    case PpcOpcode::kLhzx:
    case PpcOpcode::kLhzux:
    case PpcOpcode::kLhax:
    case PpcOpcode::kLhaux:
    case PpcOpcode::kLwzx:
    case PpcOpcode::kLwzux:
    case PpcOpcode::kLwax:
    case PpcOpcode::kLwaux:
    case PpcOpcode::kLdx:
    case PpcOpcode::kLdux:
    case PpcOpcode::kLhbrx:
    case PpcOpcode::kLwbrx:
    case PpcOpcode::kLdbrx:
    case PpcOpcode::kLswx:
    case PpcOpcode::kLwarx:
    case PpcOpcode::kLdarx:
    case PpcOpcode::kEciwx:
      return std::string(base_name) + " " + RegGpr(instr.rd) + ", " + RegGpr(instr.ra) + ", " +
             RegGpr(instr.rb);

    // ---- Integer Indexed Stores & SC ----
    case PpcOpcode::kStbx:
    case PpcOpcode::kStbux:
    case PpcOpcode::kSthx:
    case PpcOpcode::kSthux:
    case PpcOpcode::kStwx:
    case PpcOpcode::kStwux:
    case PpcOpcode::kStdx:
    case PpcOpcode::kStdux:
    case PpcOpcode::kSthbrx:
    case PpcOpcode::kStwbrx:
    case PpcOpcode::kStdbrx:
    case PpcOpcode::kStswx:
    case PpcOpcode::kStwcxDot:
    case PpcOpcode::kStdcxDot:
    case PpcOpcode::kEcowx:
      return std::string(base_name) + " " + RegGpr(instr.rs) + ", " + RegGpr(instr.ra) + ", " +
             RegGpr(instr.rb);

    case PpcOpcode::kLswi:
      return "lswi " + RegGpr(instr.rd) + ", " + RegGpr(instr.ra) + ", " +
             std::to_string(instr.uimm);

    case PpcOpcode::kStswi:
      return "stswi " + RegGpr(instr.rs) + ", " + RegGpr(instr.ra) + ", " +
             std::to_string(instr.uimm);

    // ---- Cache & Stream Control ----
    case PpcOpcode::kDcbf:
    case PpcOpcode::kDcbst:
    case PpcOpcode::kDcbi:
    case PpcOpcode::kDcbz:
    case PpcOpcode::kDcbz128:
    case PpcOpcode::kIcbi:
      return std::string(base_name) + " " + RegGpr(instr.ra) + ", " + RegGpr(instr.rb);

    case PpcOpcode::kDcbt:
    case PpcOpcode::kDcbtst:
      return std::string(base_name) + " " + RegGpr(instr.ra) + ", " + RegGpr(instr.rb) +
             (instr.l_bit != 0U ? (", " + std::to_string(instr.l_bit)) : "");

    case PpcOpcode::kDst:
    case PpcOpcode::kDstst:
      return std::string(base_name) + (instr.l_bit != 0U ? "t " : " ") + RegGpr(instr.ra) + ", " +
             RegGpr(instr.rb) + ", " + std::to_string(instr.uimm);

    case PpcOpcode::kDss:
      return instr.l_bit != 0U ? "dssall" : ("dss " + std::to_string(instr.uimm));

    // ---- System / SPR / CR / MSR ----
    case PpcOpcode::kMfcr:
    case PpcOpcode::kMfmsr:
      return std::string(base_name) + " " + RegGpr(instr.rd);

    case PpcOpcode::kMfocrf:
      return "mfocrf " + RegGpr(instr.rd) + ", " + FormatHex8(instr.crm);

    case PpcOpcode::kMtcrf:
    case PpcOpcode::kMtocrf:
      return std::string(base_name) + " " + FormatHex8(instr.crm) + ", " + RegGpr(instr.rs);

    case PpcOpcode::kMcrxr:
      return "mcrxr " + RegCr(instr.rd);

    case PpcOpcode::kMfspr:
    case PpcOpcode::kMftb:
      return std::string(base_name) + " " + RegGpr(instr.rd) + ", " + std::to_string(instr.spr);

    case PpcOpcode::kMtspr:
      return "mtspr " + std::to_string(instr.spr) + ", " + RegGpr(instr.rs);

    case PpcOpcode::kMtmsr:
    case PpcOpcode::kMtmsrd:
      return std::string(base_name) + " " + RegGpr(instr.rs) + (instr.l_bit != 0U ? ", 1" : "");

    case PpcOpcode::kMfsr:
      return "mfsr " + RegGpr(instr.rd) + ", " + std::to_string(instr.uimm);

    case PpcOpcode::kMtsr:
      return "mtsr " + std::to_string(instr.uimm) + ", " + RegGpr(instr.rs);

    case PpcOpcode::kMfsrin:
    case PpcOpcode::kSlbmfev:
    case PpcOpcode::kSlbmfee:
      return std::string(base_name) + " " + RegGpr(instr.rd) + ", " + RegGpr(instr.rb);

    case PpcOpcode::kMtsrin:
    case PpcOpcode::kSlbmte:
      return std::string(base_name) + " " + RegGpr(instr.rs) + ", " + RegGpr(instr.rb);

    case PpcOpcode::kTlbie:
    case PpcOpcode::kSlbie:
      return std::string(base_name) + " " + RegGpr(instr.rb);

    // ---- Floating-Point Loads & Stores ----
    case PpcOpcode::kLfs:
    case PpcOpcode::kLfsu:
    case PpcOpcode::kLfd:
    case PpcOpcode::kLfdu:
      return std::string(base_name) + " " + RegFpr(instr.rd) + ", " +
             FormatMemDisp(instr.simm, instr.ra);

    case PpcOpcode::kStfs:
    case PpcOpcode::kStfsu:
    case PpcOpcode::kStfd:
    case PpcOpcode::kStfdu:
      return std::string(base_name) + " " + RegFpr(instr.rs) + ", " +
             FormatMemDisp(instr.simm, instr.ra);

    case PpcOpcode::kLfsx:
    case PpcOpcode::kLfsux:
    case PpcOpcode::kLfdx:
    case PpcOpcode::kLfdux:
      return std::string(base_name) + " " + RegFpr(instr.rd) + ", " + RegGpr(instr.ra) + ", " +
             RegGpr(instr.rb);

    case PpcOpcode::kStfsx:
    case PpcOpcode::kStfsux:
    case PpcOpcode::kStfdx:
    case PpcOpcode::kStfdux:
    case PpcOpcode::kStfiwx:
      return std::string(base_name) + " " + RegFpr(instr.rs) + ", " + RegGpr(instr.ra) + ", " +
             RegGpr(instr.rb);

    // ---- Floating-Point Arithmetic, Compare & FPSCR ----
    case PpcOpcode::kFadd:
    case PpcOpcode::kFadds:
    case PpcOpcode::kFsub:
    case PpcOpcode::kFsubs:
    case PpcOpcode::kFdiv:
    case PpcOpcode::kFdivs:
      return FormatWithModifiers(base_name, false, instr.rc_bit) + " " + RegFpr(instr.rd) + ", " +
             RegFpr(instr.ra) + ", " + RegFpr(instr.rb);

    case PpcOpcode::kFmul:
    case PpcOpcode::kFmuls:
      return FormatWithModifiers(base_name, false, instr.rc_bit) + " " + RegFpr(instr.rd) + ", " +
             RegFpr(instr.ra) + ", " + RegFpr(instr.rc);

    case PpcOpcode::kFsel:
    case PpcOpcode::kFmadd:
    case PpcOpcode::kFmadds:
    case PpcOpcode::kFmsub:
    case PpcOpcode::kFmsubs:
    case PpcOpcode::kFnmadd:
    case PpcOpcode::kFnmadds:
    case PpcOpcode::kFnmsub:
    case PpcOpcode::kFnmsubs:
      return FormatWithModifiers(base_name, false, instr.rc_bit) + " " + RegFpr(instr.rd) + ", " +
             RegFpr(instr.ra) + ", " + RegFpr(instr.rc) + ", " + RegFpr(instr.rb);

    case PpcOpcode::kFsqrt:
    case PpcOpcode::kFsqrts:
    case PpcOpcode::kFres:
    case PpcOpcode::kFre:
    case PpcOpcode::kFrsqrte:
    case PpcOpcode::kFrsqrtes:
    case PpcOpcode::kFmr:
    case PpcOpcode::kFneg:
    case PpcOpcode::kFabs:
    case PpcOpcode::kFnabs:
    case PpcOpcode::kFrsp:
    case PpcOpcode::kFctiw:
    case PpcOpcode::kFctiwz:
    case PpcOpcode::kFctid:
    case PpcOpcode::kFctidz:
    case PpcOpcode::kFcfid:
      return FormatWithModifiers(base_name, false, instr.rc_bit) + " " + RegFpr(instr.rd) + ", " +
             RegFpr(instr.rb);

    case PpcOpcode::kFcmpu:
    case PpcOpcode::kFcmpo:
      return std::string(base_name) + " " + RegCr(instr.rd) + ", " + RegFpr(instr.ra) + ", " +
             RegFpr(instr.rb);

    case PpcOpcode::kMffs:
      return FormatWithModifiers("mffs", false, instr.rc_bit) + " " + RegFpr(instr.rd);

    case PpcOpcode::kMtfsfi:
      return FormatWithModifiers("mtfsfi", false, instr.rc_bit) + " " + RegCr(instr.rd) + ", " +
             std::to_string(instr.uimm);

    case PpcOpcode::kMtfsf:
      return FormatWithModifiers("mtfsf", false, instr.rc_bit) + " " + FormatHex8(instr.crm) +
             ", " + RegFpr(instr.rb);

    case PpcOpcode::kMtfsb0:
    case PpcOpcode::kMtfsb1:
      return FormatWithModifiers(base_name, false, instr.rc_bit) + " " + std::to_string(instr.rd);

    // ---- AltiVec & VMX128 Loads / Stores ----
    case PpcOpcode::kLvsl:
    case PpcOpcode::kLvsr:
    case PpcOpcode::kLvebx:
    case PpcOpcode::kLvehx:
    case PpcOpcode::kLvewx:
    case PpcOpcode::kLvx:
    case PpcOpcode::kLvxl:
    case PpcOpcode::kLvlx:
    case PpcOpcode::kLvlxl:
    case PpcOpcode::kLvrx:
    case PpcOpcode::kLvrxl:
    case PpcOpcode::kStvebx:
    case PpcOpcode::kStvehx:
    case PpcOpcode::kStvewx:
    case PpcOpcode::kStvx:
    case PpcOpcode::kStvxl:
    case PpcOpcode::kStvlx:
    case PpcOpcode::kStvlxl:
    case PpcOpcode::kStvrx:
    case PpcOpcode::kStvrxl:
    case PpcOpcode::kLvsl128:
    case PpcOpcode::kLvsr128:
    case PpcOpcode::kLvewx128:
    case PpcOpcode::kLvx128:
    case PpcOpcode::kLvxl128:
    case PpcOpcode::kLvlx128:
    case PpcOpcode::kLvlxl128:
    case PpcOpcode::kLvrx128:
    case PpcOpcode::kLvrxl128:
    case PpcOpcode::kStvewx128:
    case PpcOpcode::kStvx128:
    case PpcOpcode::kStvxl128:
    case PpcOpcode::kStvlx128:
    case PpcOpcode::kStvlxl128:
    case PpcOpcode::kStvrx128:
    case PpcOpcode::kStvrxl128:
      return std::string(base_name) + " " + RegVr(instr.vd) + ", " + RegGpr(instr.ra) + ", " +
             RegGpr(instr.rb);

    // ---- 4-Operand Vector Instructions (vD, vA, vB, vC) ----
    case PpcOpcode::kVmhaddshs:
    case PpcOpcode::kVmhraddshs:
    case PpcOpcode::kVmladduhm:
    case PpcOpcode::kVmsumubm:
    case PpcOpcode::kVmsummbm:
    case PpcOpcode::kVmsumuhm:
    case PpcOpcode::kVmsumuhs:
    case PpcOpcode::kVmsumshm:
    case PpcOpcode::kVmsumshs:
    case PpcOpcode::kVsel:
    case PpcOpcode::kVperm:
    case PpcOpcode::kVmaddfp:
    case PpcOpcode::kVnmsubfp:
    case PpcOpcode::kVperm128:
      return std::string(base_name) + " " + RegVr(instr.vd) + ", " + RegVr(instr.va) + ", " +
             RegVr(instr.vb) + ", " + RegVr(instr.vc);

    // ---- Shift Left Double by Octet Immediate (vD, vA, vB, SHB) ----
    case PpcOpcode::kVsldoi:
    case PpcOpcode::kVsldoi128:
      return std::string(base_name) + " " + RegVr(instr.vd) + ", " + RegVr(instr.va) + ", " +
             RegVr(instr.vb) + ", " + std::to_string(instr.sh);

    // ---- Special VMX128 Immediate / D3D Instructions ----
    case PpcOpcode::kVpermwi128:
      return "vpermwi128 " + RegVr(instr.vd) + ", " + RegVr(instr.vb) + ", " +
             FormatHex8(instr.perm);

    case PpcOpcode::kVpkd3d128:
      return "vpkd3d128 " + RegVr(instr.vd) + ", " + RegVr(instr.vb) + ", " +
             std::to_string(instr.d3d_type) + ", " + std::to_string(instr.d3d_pack) + ", " +
             std::to_string(instr.d3d_rot);

    case PpcOpcode::kVrlimi128:
      return "vrlimi128 " + RegVr(instr.vd) + ", " + RegVr(instr.vb) + ", " +
             std::to_string(instr.uimm) + ", " + std::to_string(instr.d3d_rot);

    case PpcOpcode::kVupkd3d128:
      return "vupkd3d128 " + RegVr(instr.vd) + ", " + RegVr(instr.vb) + ", " +
             std::to_string(instr.d3d_type);

    case PpcOpcode::kVspltb:
    case PpcOpcode::kVsplth:
    case PpcOpcode::kVspltw:
    case PpcOpcode::kVspltw128:
    case PpcOpcode::kVcfux:
    case PpcOpcode::kVcfsx:
    case PpcOpcode::kVctuxs:
    case PpcOpcode::kVctsxs:
    case PpcOpcode::kVcfpsxws128:
    case PpcOpcode::kVcfpuxws128:
    case PpcOpcode::kVcsxwfp128:
    case PpcOpcode::kVcuxwfp128:
      return std::string(base_name) + " " + RegVr(instr.vd) + ", " + RegVr(instr.vb) + ", " +
             std::to_string(instr.uimm);

    case PpcOpcode::kVspltisb:
    case PpcOpcode::kVspltish:
    case PpcOpcode::kVspltisw:
    case PpcOpcode::kVspltisw128:
      return std::string(base_name) + " " + RegVr(instr.vd) + ", " + std::to_string(instr.simm);

    case PpcOpcode::kMfvscr:
      return "mfvscr " + RegVr(instr.vd);

    case PpcOpcode::kMtvscr:
      return "mtvscr " + RegVr(instr.vb);

    // ---- Unary Vector Instructions (vD, vB) ----
    case PpcOpcode::kVrefp:
    case PpcOpcode::kVrsqrtefp:
    case PpcOpcode::kVexptefp:
    case PpcOpcode::kVlogefp:
    case PpcOpcode::kVrfin:
    case PpcOpcode::kVrfiz:
    case PpcOpcode::kVrfip:
    case PpcOpcode::kVrfim:
    case PpcOpcode::kVupkhsb:
    case PpcOpcode::kVupkhsh:
    case PpcOpcode::kVupklsb:
    case PpcOpcode::kVupklsh:
    case PpcOpcode::kVupkhpx:
    case PpcOpcode::kVupklpx:
    case PpcOpcode::kVrefp128:
    case PpcOpcode::kVrsqrtefp128:
    case PpcOpcode::kVexptefp128:
    case PpcOpcode::kVlogefp128:
    case PpcOpcode::kVrfim128:
    case PpcOpcode::kVrfin128:
    case PpcOpcode::kVrfip128:
    case PpcOpcode::kVrfiz128:
    case PpcOpcode::kVupkhsb128:
    case PpcOpcode::kVupklsb128:
    case PpcOpcode::kVupkhsh128:
    case PpcOpcode::kVupklsh128:
      return std::string(base_name) + " " + RegVr(instr.vd) + ", " + RegVr(instr.vb);

    // ---- Default: 3-Operand Vector Instructions (vD, vA, vB) with optional Rc dot ----
    default:
      return FormatWithModifiers(base_name, false, instr.rc_bit) + " " + RegVr(instr.vd) + ", " +
             RegVr(instr.va) + ", " + RegVr(instr.vb);
  }
}

std::string Disassemble(std::uint32_t raw, std::uint32_t pc) {
  return Disassemble(DecodeInstruction(raw, pc));
}

}  // namespace xello::cpu::ppc
