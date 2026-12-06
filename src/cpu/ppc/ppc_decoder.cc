// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/ppc/ppc_decoder.h"

#include "xello/base/bit_ops.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace xello::cpu::ppc {

namespace {

using xello::base::SignExtend;

struct OpcodeMeta {
  PpcOpcode opcode;
  std::string_view name;
  PpcOpcodeCategory category;
  constexpr OpcodeMeta(PpcOpcode op, std::string_view n, PpcOpcodeCategory cat) noexcept
      : opcode(op), name(n), category(cat) {}
};

constexpr auto opcode_meta_table = std::to_array<OpcodeMeta>({
    {PpcOpcode::kUnknown, "unknown", PpcOpcodeCategory::kUnknown},

    // Branch & Flow Control
    {PpcOpcode::kB, "b", PpcOpcodeCategory::kBranch},
    {PpcOpcode::kBc, "bc", PpcOpcodeCategory::kBranch},
    {PpcOpcode::kBclr, "bclr", PpcOpcodeCategory::kBranch},
    {PpcOpcode::kBcctr, "bcctr", PpcOpcodeCategory::kBranch},
    {PpcOpcode::kSc, "sc", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kRfid, "rfid", PpcOpcodeCategory::kSystem},

    // Condition Register Logical
    {PpcOpcode::kMcrf, "mcrf", PpcOpcodeCategory::kCr},
    {PpcOpcode::kCrnor, "crnor", PpcOpcodeCategory::kCr},
    {PpcOpcode::kCrandc, "crandc", PpcOpcodeCategory::kCr},
    {PpcOpcode::kCrxor, "crxor", PpcOpcodeCategory::kCr},
    {PpcOpcode::kCrnand, "crnand", PpcOpcodeCategory::kCr},
    {PpcOpcode::kCrand, "crand", PpcOpcodeCategory::kCr},
    {PpcOpcode::kCreqv, "creqv", PpcOpcodeCategory::kCr},
    {PpcOpcode::kCrorc, "crorc", PpcOpcodeCategory::kCr},
    {PpcOpcode::kCror, "cror", PpcOpcodeCategory::kCr},

    // Traps
    {PpcOpcode::kTwi, "twi", PpcOpcodeCategory::kTrap},
    {PpcOpcode::kTdi, "tdi", PpcOpcodeCategory::kTrap},
    {PpcOpcode::kTw, "tw", PpcOpcodeCategory::kTrap},
    {PpcOpcode::kTd, "td", PpcOpcodeCategory::kTrap},

    // Integer Arithmetic
    {PpcOpcode::kAddi, "addi", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kAddis, "addis", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kAddic, "addic", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kAddicDot, "addic.", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kSubfic, "subfic", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kMulli, "mulli", PpcOpcodeCategory::kIntegerMulDiv},
    {PpcOpcode::kAdd, "add", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kAddc, "addc", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kAdde, "adde", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kAddme, "addme", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kAddze, "addze", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kSubf, "subf", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kSubfc, "subfc", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kSubfe, "subfe", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kSubfme, "subfme", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kSubfze, "subfze", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kNeg, "neg", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kMullw, "mullw", PpcOpcodeCategory::kIntegerMulDiv},
    {PpcOpcode::kMulhw, "mulhw", PpcOpcodeCategory::kIntegerMulDiv},
    {PpcOpcode::kMulhwu, "mulhwu", PpcOpcodeCategory::kIntegerMulDiv},
    {PpcOpcode::kMulld, "mulld", PpcOpcodeCategory::kIntegerMulDiv},
    {PpcOpcode::kMulhd, "mulhd", PpcOpcodeCategory::kIntegerMulDiv},
    {PpcOpcode::kMulhdu, "mulhdu", PpcOpcodeCategory::kIntegerMulDiv},
    {PpcOpcode::kDivw, "divw", PpcOpcodeCategory::kIntegerMulDiv},
    {PpcOpcode::kDivwu, "divwu", PpcOpcodeCategory::kIntegerMulDiv},
    {PpcOpcode::kDivd, "divd", PpcOpcodeCategory::kIntegerMulDiv},
    {PpcOpcode::kDivdu, "divdu", PpcOpcodeCategory::kIntegerMulDiv},

    // Integer Compare
    {PpcOpcode::kCmpi, "cmpi", PpcOpcodeCategory::kIntegerCompare},
    {PpcOpcode::kCmpli, "cmpli", PpcOpcodeCategory::kIntegerCompare},
    {PpcOpcode::kCmp, "cmp", PpcOpcodeCategory::kIntegerCompare},
    {PpcOpcode::kCmpl, "cmpl", PpcOpcodeCategory::kIntegerCompare},
    {PpcOpcode::kCmpb, "cmpb", PpcOpcodeCategory::kIntegerAlu},

    // Integer Logical & Bit Manipulation
    {PpcOpcode::kOri, "ori", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kOris, "oris", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kXori, "xori", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kXoris, "xoris", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kAndiDot, "andi.", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kAndisDot, "andis.", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kAnd, "and", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kAndc, "andc", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kOr, "or", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kOrc, "orc", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kXor, "xor", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kNand, "nand", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kNor, "nor", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kEqv, "eqv", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kExtsb, "extsb", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kExtsh, "extsh", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kExtsw, "extsw", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kCntlzw, "cntlzw", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kCntlzd, "cntlzd", PpcOpcodeCategory::kIntegerAlu},
    {PpcOpcode::kPopcntb, "popcntb", PpcOpcodeCategory::kIntegerAlu},

    // Integer Rotate & Shift
    {PpcOpcode::kRlwimi, "rlwimi", PpcOpcodeCategory::kIntegerShiftRotate},
    {PpcOpcode::kRlwinm, "rlwinm", PpcOpcodeCategory::kIntegerShiftRotate},
    {PpcOpcode::kRlwnm, "rlwnm", PpcOpcodeCategory::kIntegerShiftRotate},
    {PpcOpcode::kRldicl, "rldicl", PpcOpcodeCategory::kIntegerShiftRotate},
    {PpcOpcode::kRldicr, "rldicr", PpcOpcodeCategory::kIntegerShiftRotate},
    {PpcOpcode::kRldic, "rldic", PpcOpcodeCategory::kIntegerShiftRotate},
    {PpcOpcode::kRldimi, "rldimi", PpcOpcodeCategory::kIntegerShiftRotate},
    {PpcOpcode::kRldcl, "rldcl", PpcOpcodeCategory::kIntegerShiftRotate},
    {PpcOpcode::kRldcr, "rldcr", PpcOpcodeCategory::kIntegerShiftRotate},
    {PpcOpcode::kSlw, "slw", PpcOpcodeCategory::kIntegerShiftRotate},
    {PpcOpcode::kSrw, "srw", PpcOpcodeCategory::kIntegerShiftRotate},
    {PpcOpcode::kSraw, "sraw", PpcOpcodeCategory::kIntegerShiftRotate},
    {PpcOpcode::kSrawi, "srawi", PpcOpcodeCategory::kIntegerShiftRotate},
    {PpcOpcode::kSld, "sld", PpcOpcodeCategory::kIntegerShiftRotate},
    {PpcOpcode::kSrd, "srd", PpcOpcodeCategory::kIntegerShiftRotate},
    {PpcOpcode::kSrad, "srad", PpcOpcodeCategory::kIntegerShiftRotate},
    {PpcOpcode::kSradi, "sradi", PpcOpcodeCategory::kIntegerShiftRotate},

    // Integer Loads & Stores
    {PpcOpcode::kLbz, "lbz", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLbzu, "lbzu", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLbzx, "lbzx", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLbzux, "lbzux", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLhz, "lhz", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLhzu, "lhzu", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLhzx, "lhzx", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLhzux, "lhzux", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLha, "lha", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLhau, "lhau", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLhax, "lhax", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLhaux, "lhaux", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLwz, "lwz", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLwzu, "lwzu", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLwzx, "lwzx", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLwzux, "lwzux", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLwa, "lwa", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLwax, "lwax", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLwaux, "lwaux", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLd, "ld", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLdu, "ldu", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLdx, "ldx", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLdux, "ldux", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLhbrx, "lhbrx", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLwbrx, "lwbrx", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLdbrx, "ldbrx", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLmw, "lmw", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLswi, "lswi", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLswx, "lswx", PpcOpcodeCategory::kLoadStore},

    {PpcOpcode::kStb, "stb", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStbu, "stbu", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStbx, "stbx", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStbux, "stbux", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kSth, "sth", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kSthu, "sthu", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kSthx, "sthx", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kSthux, "sthux", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStw, "stw", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStwu, "stwu", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStwx, "stwx", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStwux, "stwux", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStd, "std", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStdu, "stdu", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStdx, "stdx", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStdux, "stdux", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kSthbrx, "sthbrx", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStwbrx, "stwbrx", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStdbrx, "stdbrx", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStmw, "stmw", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStswi, "stswi", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStswx, "stswx", PpcOpcodeCategory::kLoadStore},

    // Atomics (LL/SC)
    {PpcOpcode::kLwarx, "lwarx", PpcOpcodeCategory::kAtomic},
    {PpcOpcode::kLdarx, "ldarx", PpcOpcodeCategory::kAtomic},
    {PpcOpcode::kStwcxDot, "stwcx.", PpcOpcodeCategory::kAtomic},
    {PpcOpcode::kStdcxDot, "stdcx.", PpcOpcodeCategory::kAtomic},

    // Cache Control & Barriers
    {PpcOpcode::kSync, "sync", PpcOpcodeCategory::kCacheSync},
    {PpcOpcode::kLwsync, "lwsync", PpcOpcodeCategory::kCacheSync},
    {PpcOpcode::kPtesync, "ptesync", PpcOpcodeCategory::kCacheSync},
    {PpcOpcode::kEieio, "eieio", PpcOpcodeCategory::kCacheSync},
    {PpcOpcode::kIsync, "isync", PpcOpcodeCategory::kCacheSync},
    {PpcOpcode::kDcbf, "dcbf", PpcOpcodeCategory::kCacheSync},
    {PpcOpcode::kDcbst, "dcbst", PpcOpcodeCategory::kCacheSync},
    {PpcOpcode::kDcbt, "dcbt", PpcOpcodeCategory::kCacheSync},
    {PpcOpcode::kDcbtst, "dcbtst", PpcOpcodeCategory::kCacheSync},
    {PpcOpcode::kDcbi, "dcbi", PpcOpcodeCategory::kCacheSync},
    {PpcOpcode::kDcbz, "dcbz", PpcOpcodeCategory::kCacheSync},
    {PpcOpcode::kDcbz128, "dcbz128", PpcOpcodeCategory::kCacheSync},
    {PpcOpcode::kIcbi, "icbi", PpcOpcodeCategory::kCacheSync},
    {PpcOpcode::kDst, "dst", PpcOpcodeCategory::kCacheSync},
    {PpcOpcode::kDstst, "dstst", PpcOpcodeCategory::kCacheSync},
    {PpcOpcode::kDss, "dss", PpcOpcodeCategory::kCacheSync},

    // System / SPR / CR / MSR / Timebase
    {PpcOpcode::kMfcr, "mfcr", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kMfocrf, "mfocrf", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kMtcrf, "mtcrf", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kMtocrf, "mtocrf", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kMcrxr, "mcrxr", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kMfspr, "mfspr", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kMtspr, "mtspr", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kMftb, "mftb", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kMfmsr, "mfmsr", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kMtmsr, "mtmsr", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kMtmsrd, "mtmsrd", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kMfsr, "mfsr", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kMtsr, "mtsr", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kMfsrin, "mfsrin", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kMtsrin, "mtsrin", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kTlbie, "tlbie", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kTlbia, "tlbia", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kTlbsync, "tlbsync", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kSlbie, "slbie", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kSlbia, "slbia", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kSlbmte, "slbmte", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kSlbmfev, "slbmfev", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kSlbmfee, "slbmfee", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kEciwx, "eciwx", PpcOpcodeCategory::kSystem},
    {PpcOpcode::kEcowx, "ecowx", PpcOpcodeCategory::kSystem},

    // Floating-Point Loads & Stores
    {PpcOpcode::kLfs, "lfs", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLfsu, "lfsu", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLfsx, "lfsx", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLfsux, "lfsux", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLfd, "lfd", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLfdu, "lfdu", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLfdx, "lfdx", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kLfdux, "lfdux", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStfs, "stfs", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStfsu, "stfsu", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStfsx, "stfsx", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStfsux, "stfsux", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStfd, "stfd", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStfdu, "stfdu", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStfdx, "stfdx", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStfdux, "stfdux", PpcOpcodeCategory::kLoadStore},
    {PpcOpcode::kStfiwx, "stfiwx", PpcOpcodeCategory::kLoadStore},

    // Floating-Point Arithmetic, Conversion & Compare
    {PpcOpcode::kFadd, "fadd", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFadds, "fadds", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFsub, "fsub", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFsubs, "fsubs", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFmul, "fmul", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFmuls, "fmuls", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFdiv, "fdiv", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFdivs, "fdivs", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFsqrt, "fsqrt", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFsqrts, "fsqrts", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFres, "fres", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFre, "fre", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFrsqrte, "frsqrte", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFrsqrtes, "frsqrtes", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFsel, "fsel", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFmadd, "fmadd", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFmadds, "fmadds", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFmsub, "fmsub", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFmsubs, "fmsubs", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFnmadd, "fnmadd", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFnmadds, "fnmadds", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFnmsub, "fnmsub", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFnmsubs, "fnmsubs", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFmr, "fmr", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFneg, "fneg", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFabs, "fabs", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFnabs, "fnabs", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFrsp, "frsp", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFctiw, "fctiw", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFctiwz, "fctiwz", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFctid, "fctid", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFctidz, "fctidz", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFcfid, "fcfid", PpcOpcodeCategory::kFpu},
    {PpcOpcode::kFcmpu, "fcmpu", PpcOpcodeCategory::kFpuCompare},
    {PpcOpcode::kFcmpo, "fcmpo", PpcOpcodeCategory::kFpuCompare},

    // FPSCR Control
    {PpcOpcode::kMffs, "mffs", PpcOpcodeCategory::kFpscr},
    {PpcOpcode::kMcrfs, "mcrfs", PpcOpcodeCategory::kFpscr},
    {PpcOpcode::kMtfsfi, "mtfsfi", PpcOpcodeCategory::kFpscr},
    {PpcOpcode::kMtfsf, "mtfsf", PpcOpcodeCategory::kFpscr},
    {PpcOpcode::kMtfsb0, "mtfsb0", PpcOpcodeCategory::kFpscr},
    {PpcOpcode::kMtfsb1, "mtfsb1", PpcOpcodeCategory::kFpscr},

    // Standard AltiVec Loads & Stores
    {PpcOpcode::kLvsl, "lvsl", PpcOpcodeCategory::kAltiVecLoadStore},
    {PpcOpcode::kLvsr, "lvsr", PpcOpcodeCategory::kAltiVecLoadStore},
    {PpcOpcode::kLvebx, "lvebx", PpcOpcodeCategory::kAltiVecLoadStore},
    {PpcOpcode::kLvehx, "lvehx", PpcOpcodeCategory::kAltiVecLoadStore},
    {PpcOpcode::kLvewx, "lvewx", PpcOpcodeCategory::kAltiVecLoadStore},
    {PpcOpcode::kLvx, "lvx", PpcOpcodeCategory::kAltiVecLoadStore},
    {PpcOpcode::kLvxl, "lvxl", PpcOpcodeCategory::kAltiVecLoadStore},
    {PpcOpcode::kLvlx, "lvlx", PpcOpcodeCategory::kAltiVecLoadStore},
    {PpcOpcode::kLvlxl, "lvlxl", PpcOpcodeCategory::kAltiVecLoadStore},
    {PpcOpcode::kLvrx, "lvrx", PpcOpcodeCategory::kAltiVecLoadStore},
    {PpcOpcode::kLvrxl, "lvrxl", PpcOpcodeCategory::kAltiVecLoadStore},
    {PpcOpcode::kStvebx, "stvebx", PpcOpcodeCategory::kAltiVecLoadStore},
    {PpcOpcode::kStvehx, "stvehx", PpcOpcodeCategory::kAltiVecLoadStore},
    {PpcOpcode::kStvewx, "stvewx", PpcOpcodeCategory::kAltiVecLoadStore},
    {PpcOpcode::kStvx, "stvx", PpcOpcodeCategory::kAltiVecLoadStore},
    {PpcOpcode::kStvxl, "stvxl", PpcOpcodeCategory::kAltiVecLoadStore},
    {PpcOpcode::kStvlx, "stvlx", PpcOpcodeCategory::kAltiVecLoadStore},
    {PpcOpcode::kStvlxl, "stvlxl", PpcOpcodeCategory::kAltiVecLoadStore},
    {PpcOpcode::kStvrx, "stvrx", PpcOpcodeCategory::kAltiVecLoadStore},
    {PpcOpcode::kStvrxl, "stvrxl", PpcOpcodeCategory::kAltiVecLoadStore},

    // Standard AltiVec VA & VX/VXR
    {PpcOpcode::kVmhaddshs, "vmhaddshs", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmhraddshs, "vmhraddshs", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmladduhm, "vmladduhm", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmsumubm, "vmsumubm", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmsummbm, "vmsummbm", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmsumuhm, "vmsumuhm", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmsumuhs, "vmsumuhs", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmsumshm, "vmsumshm", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmsumshs, "vmsumshs", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsel, "vsel", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVperm, "vperm", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsldoi, "vsldoi", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmaddfp, "vmaddfp", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVnmsubfp, "vnmsubfp", PpcOpcodeCategory::kAltiVec},

    {PpcOpcode::kVaddubm, "vaddubm", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVadduhm, "vadduhm", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVadduwm, "vadduwm", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVaddcuw, "vaddcuw", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVaddubs, "vaddubs", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVadduhs, "vadduhs", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVadduws, "vadduws", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVaddsbs, "vaddsbs", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVaddshs, "vaddshs", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVaddsws, "vaddsws", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsububm, "vsububm", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsubuhm, "vsubuhm", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsubuwm, "vsubuwm", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsubcuw, "vsubcuw", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsububs, "vsububs", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsubuhs, "vsubuhs", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsubuws, "vsubuws", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsubsbs, "vsubsbs", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsubshs, "vsubshs", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsubsws, "vsubsws", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmaxub, "vmaxub", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmaxuh, "vmaxuh", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmaxuw, "vmaxuw", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmaxsb, "vmaxsb", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmaxsh, "vmaxsh", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmaxsw, "vmaxsw", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVminub, "vminub", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVminuh, "vminuh", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVminuw, "vminuw", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVminsb, "vminsb", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVminsh, "vminsh", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVminsw, "vminsw", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVavgub, "vavgub", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVavguh, "vavguh", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVavguw, "vavguw", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVavgsb, "vavgsb", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVavgsh, "vavgsh", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVavgsw, "vavgsw", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVrlb, "vrlb", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVrlh, "vrlh", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVrlw, "vrlw", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVslb, "vslb", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVslh, "vslh", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVslw, "vslw", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsl, "vsl", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsrb, "vsrb", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsrh, "vsrh", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsrw, "vsrw", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsr, "vsr", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsrab, "vsrab", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsrah, "vsrah", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsraw, "vsraw", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVand, "vand", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVandc, "vandc", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVor, "vor", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVxor, "vxor", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVnor, "vnor", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kMfvscr, "mfvscr", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kMtvscr, "mtvscr", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVcmpequb, "vcmpequb", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVcmpequh, "vcmpequh", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVcmpequw, "vcmpequw", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVcmpeqfp, "vcmpeqfp", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVcmpgefp, "vcmpgefp", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVcmpgtub, "vcmpgtub", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVcmpgtuh, "vcmpgtuh", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVcmpgtuw, "vcmpgtuw", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVcmpgtfp, "vcmpgtfp", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVcmpgtsb, "vcmpgtsb", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVcmpgtsh, "vcmpgtsh", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVcmpgtsw, "vcmpgtsw", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVcmpbfp, "vcmpbfp", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmuloub, "vmuloub", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmulouh, "vmulouh", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmulosb, "vmulosb", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmulosh, "vmulosh", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmuleub, "vmuleub", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmuleuh, "vmuleuh", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmulesb, "vmulesb", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmulesh, "vmulesh", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsum4ubs, "vsum4ubs", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsum4sbs, "vsum4sbs", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsum4shs, "vsum4shs", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsum2sws, "vsum2sws", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsumsws, "vsumsws", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVaddfp, "vaddfp", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsubfp, "vsubfp", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVrefp, "vrefp", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVrsqrtefp, "vrsqrtefp", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVexptefp, "vexptefp", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVlogefp, "vlogefp", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVrfin, "vrfin", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVrfiz, "vrfiz", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVrfip, "vrfip", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVrfim, "vrfim", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVcfux, "vcfux", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVcfsx, "vcfsx", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVctuxs, "vctuxs", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVctsxs, "vctsxs", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmaxfp, "vmaxfp", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVminfp, "vminfp", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmrghb, "vmrghb", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmrghh, "vmrghh", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmrghw, "vmrghw", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmrglb, "vmrglb", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmrglh, "vmrglh", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVmrglw, "vmrglw", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVspltb, "vspltb", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsplth, "vsplth", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVspltw, "vspltw", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVspltisb, "vspltisb", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVspltish, "vspltish", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVspltisw, "vspltisw", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVslo, "vslo", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVsro, "vsro", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVpkuhum, "vpkuhum", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVpkuwum, "vpkuwum", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVpkuhus, "vpkuhus", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVpkuwus, "vpkuwus", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVpkshus, "vpkshus", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVpkswus, "vpkswus", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVpkshss, "vpkshss", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVpkswss, "vpkswss", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVupkhsb, "vupkhsb", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVupkhsh, "vupkhsh", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVupklsb, "vupklsb", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVupklsh, "vupklsh", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVpkpx, "vpkpx", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVupkhpx, "vupkhpx", PpcOpcodeCategory::kAltiVec},
    {PpcOpcode::kVupklpx, "vupklpx", PpcOpcodeCategory::kAltiVec},

    // VMX128 Loads & Stores (Primary Opcode 4, VX128_1)
    {PpcOpcode::kLvsl128, "lvsl128", PpcOpcodeCategory::kVmx128LoadStore},
    {PpcOpcode::kLvsr128, "lvsr128", PpcOpcodeCategory::kVmx128LoadStore},
    {PpcOpcode::kLvewx128, "lvewx128", PpcOpcodeCategory::kVmx128LoadStore},
    {PpcOpcode::kLvx128, "lvx128", PpcOpcodeCategory::kVmx128LoadStore},
    {PpcOpcode::kLvxl128, "lvxl128", PpcOpcodeCategory::kVmx128LoadStore},
    {PpcOpcode::kLvlx128, "lvlx128", PpcOpcodeCategory::kVmx128LoadStore},
    {PpcOpcode::kLvlxl128, "lvlxl128", PpcOpcodeCategory::kVmx128LoadStore},
    {PpcOpcode::kLvrx128, "lvrx128", PpcOpcodeCategory::kVmx128LoadStore},
    {PpcOpcode::kLvrxl128, "lvrxl128", PpcOpcodeCategory::kVmx128LoadStore},
    {PpcOpcode::kStvewx128, "stvewx128", PpcOpcodeCategory::kVmx128LoadStore},
    {PpcOpcode::kStvx128, "stvx128", PpcOpcodeCategory::kVmx128LoadStore},
    {PpcOpcode::kStvxl128, "stvxl128", PpcOpcodeCategory::kVmx128LoadStore},
    {PpcOpcode::kStvlx128, "stvlx128", PpcOpcodeCategory::kVmx128LoadStore},
    {PpcOpcode::kStvlxl128, "stvlxl128", PpcOpcodeCategory::kVmx128LoadStore},
    {PpcOpcode::kStvrx128, "stvrx128", PpcOpcodeCategory::kVmx128LoadStore},
    {PpcOpcode::kStvrxl128, "stvrxl128", PpcOpcodeCategory::kVmx128LoadStore},

    // VMX128 Shift-Double (Primary Opcode 4, VX128_5)
    {PpcOpcode::kVsldoi128, "vsldoi128", PpcOpcodeCategory::kVmx128},

    // VMX128 Primary Opcode 5
    {PpcOpcode::kVperm128, "vperm128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVaddfp128, "vaddfp128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVsubfp128, "vsubfp128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVmulfp128, "vmulfp128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVmaddfp128, "vmaddfp128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVmaddcfp128, "vmaddcfp128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVnmsubfp128, "vnmsubfp128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVmsum3fp128, "vmsum3fp128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVmsum4fp128, "vmsum4fp128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVpkshss128, "vpkshss128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVand128, "vand128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVpkshus128, "vpkshus128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVandc128, "vandc128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVpkswss128, "vpkswss128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVnor128, "vnor128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVpkswus128, "vpkswus128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVor128, "vor128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVpkuhum128, "vpkuhum128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVxor128, "vxor128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVpkuhus128, "vpkuhus128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVsel128, "vsel128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVpkuwum128, "vpkuwum128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVslo128, "vslo128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVpkuwus128, "vpkuwus128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVsro128, "vsro128", PpcOpcodeCategory::kVmx128},

    // VMX128 Primary Opcode 6
    {PpcOpcode::kVcmpeqfp128, "vcmpeqfp128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVcmpgefp128, "vcmpgefp128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVcmpgtfp128, "vcmpgtfp128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVcmpbfp128, "vcmpbfp128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVcmpequw128, "vcmpequw128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVmaxfp128, "vmaxfp128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVminfp128, "vminfp128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVmrghw128, "vmrghw128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVmrglw128, "vmrglw128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVupkhsb128, "vupkhsb128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVupklsb128, "vupklsb128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVupkhsh128, "vupkhsh128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVupklsh128, "vupklsh128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVrlw128, "vrlw128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVslw128, "vslw128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVsraw128, "vsraw128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVsrw128, "vsrw128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVpermwi128, "vpermwi128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVpkd3d128, "vpkd3d128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVrlimi128, "vrlimi128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVcfpsxws128, "vcfpsxws128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVcfpuxws128, "vcfpuxws128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVcsxwfp128, "vcsxwfp128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVcuxwfp128, "vcuxwfp128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVrfim128, "vrfim128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVrfin128, "vrfin128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVrfip128, "vrfip128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVrfiz128, "vrfiz128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVrefp128, "vrefp128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVrsqrtefp128, "vrsqrtefp128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVexptefp128, "vexptefp128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVlogefp128, "vlogefp128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVspltw128, "vspltw128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVspltisw128, "vspltisw128", PpcOpcodeCategory::kVmx128},
    {PpcOpcode::kVupkd3d128, "vupkd3d128", PpcOpcodeCategory::kVmx128},
});

consteval bool ValidateOpcodeMetaTable() {
  if (opcode_meta_table.size() != static_cast<std::size_t>(PpcOpcode::kOpcodeCount)) {
    return false;
  }
  for (std::size_t i = 0U; i < opcode_meta_table.size(); ++i) {
    if (static_cast<std::size_t>(opcode_meta_table[i].opcode) != i) {
      return false;
    }
  }
  return true;
}

static_assert(ValidateOpcodeMetaTable(), "opcode_meta_table must match PpcOpcode enum 1:1");

// ---- 7-bit VMX128 register extractors ----

[[nodiscard]] constexpr std::uint8_t ExtractVd128(std::uint32_t raw) noexcept {
  return static_cast<std::uint8_t>(((raw >> 21U) & 0x1FU) | ((raw << 3U) & 0x60U));
}

[[nodiscard]] constexpr std::uint8_t ExtractVa128(std::uint32_t raw) noexcept {
  return static_cast<std::uint8_t>(((raw >> 16U) & 0x1FU) | (raw & 0x20U) | ((raw >> 4U) & 0x40U));
}

[[nodiscard]] constexpr std::uint8_t ExtractVb128(std::uint32_t raw) noexcept {
  return static_cast<std::uint8_t>(((raw >> 11U) & 0x1FU) | ((raw << 5U) & 0x60U));
}

[[nodiscard]] constexpr std::uint16_t ExtractSpr(std::uint32_t raw) noexcept {
  return static_cast<std::uint16_t>((((raw >> 11U) & 0x1FU) << 5U) | ((raw >> 16U) & 0x1FU));
}

// ---- Compile-time table builders ----

consteval std::array<PpcOpcode, 16> BuildTable4Va() {
  std::array<PpcOpcode, 16> t{};
  t[0] = PpcOpcode::kVmhaddshs;   // 32
  t[1] = PpcOpcode::kVmhraddshs;  // 33
  t[2] = PpcOpcode::kVmladduhm;   // 34
  t[4] = PpcOpcode::kVmsumubm;    // 36
  t[5] = PpcOpcode::kVmsummbm;    // 37
  t[6] = PpcOpcode::kVmsumuhm;    // 38
  t[7] = PpcOpcode::kVmsumuhs;    // 39
  t[8] = PpcOpcode::kVmsumshm;    // 40
  t[9] = PpcOpcode::kVmsumshs;    // 41
  t[10] = PpcOpcode::kVsel;       // 42
  t[11] = PpcOpcode::kVperm;      // 43
  t[12] = PpcOpcode::kVsldoi;     // 44
  t[14] = PpcOpcode::kVmaddfp;    // 46
  t[15] = PpcOpcode::kVnmsubfp;   // 47
  return t;
}

consteval std::array<PpcOpcode, 32> BuildTable4Vmx128Ls() {
  std::array<PpcOpcode, 32> t{};
  // Indexed by (raw >> 6) & 0x1F when (raw & 0x33) == 0x03.
  t[0] = PpcOpcode::kLvsl128;     // 3
  t[1] = PpcOpcode::kLvsr128;     // 67
  t[2] = PpcOpcode::kLvewx128;    // 131
  t[3] = PpcOpcode::kLvx128;      // 195
  t[6] = PpcOpcode::kStvewx128;   // 387
  t[7] = PpcOpcode::kStvx128;     // 451
  t[11] = PpcOpcode::kLvxl128;    // 707
  t[15] = PpcOpcode::kStvxl128;   // 963
  t[16] = PpcOpcode::kLvlx128;    // 1027
  t[17] = PpcOpcode::kLvrx128;    // 1091
  t[20] = PpcOpcode::kStvlx128;   // 1283
  t[21] = PpcOpcode::kStvrx128;   // 1347
  t[24] = PpcOpcode::kLvlxl128;   // 1539
  t[25] = PpcOpcode::kLvrxl128;   // 1603
  t[28] = PpcOpcode::kStvlxl128;  // 1795
  t[29] = PpcOpcode::kStvrxl128;  // 1859
  return t;
}

consteval std::array<PpcOpcode, 2048> BuildTable4Vx() {
  std::array<PpcOpcode, 2048> t{};
  // Add / Sub
  t[0] = PpcOpcode::kVaddubm;
  t[64] = PpcOpcode::kVadduhm;
  t[128] = PpcOpcode::kVadduwm;
  t[384] = PpcOpcode::kVaddcuw;
  t[512] = PpcOpcode::kVaddubs;
  t[576] = PpcOpcode::kVadduhs;
  t[640] = PpcOpcode::kVadduws;
  t[768] = PpcOpcode::kVaddsbs;
  t[832] = PpcOpcode::kVaddshs;
  t[896] = PpcOpcode::kVaddsws;
  t[1024] = PpcOpcode::kVsububm;
  t[1088] = PpcOpcode::kVsubuhm;
  t[1152] = PpcOpcode::kVsubuwm;
  t[1408] = PpcOpcode::kVsubcuw;
  t[1536] = PpcOpcode::kVsububs;
  t[1600] = PpcOpcode::kVsubuhs;
  t[1664] = PpcOpcode::kVsubuws;
  t[1792] = PpcOpcode::kVsubsbs;
  t[1856] = PpcOpcode::kVsubshs;
  t[1920] = PpcOpcode::kVsubsws;

  // Max / Min / Avg
  t[2] = PpcOpcode::kVmaxub;
  t[66] = PpcOpcode::kVmaxuh;
  t[130] = PpcOpcode::kVmaxuw;
  t[258] = PpcOpcode::kVmaxsb;
  t[322] = PpcOpcode::kVmaxsh;
  t[386] = PpcOpcode::kVmaxsw;
  t[514] = PpcOpcode::kVminub;
  t[578] = PpcOpcode::kVminuh;
  t[642] = PpcOpcode::kVminuw;
  t[770] = PpcOpcode::kVminsb;
  t[834] = PpcOpcode::kVminsh;
  t[898] = PpcOpcode::kVminsw;
  t[1026] = PpcOpcode::kVavgub;
  t[1090] = PpcOpcode::kVavguh;
  t[1154] = PpcOpcode::kVavguw;
  t[1282] = PpcOpcode::kVavgsb;
  t[1346] = PpcOpcode::kVavgsh;
  t[1410] = PpcOpcode::kVavgsw;

  // Rotate / Shift / Logic / VSCR
  t[4] = PpcOpcode::kVrlb;
  t[68] = PpcOpcode::kVrlh;
  t[132] = PpcOpcode::kVrlw;
  t[260] = PpcOpcode::kVslb;
  t[324] = PpcOpcode::kVslh;
  t[388] = PpcOpcode::kVslw;
  t[452] = PpcOpcode::kVsl;
  t[516] = PpcOpcode::kVsrb;
  t[580] = PpcOpcode::kVsrh;
  t[644] = PpcOpcode::kVsrw;
  t[708] = PpcOpcode::kVsr;
  t[772] = PpcOpcode::kVsrab;
  t[836] = PpcOpcode::kVsrah;
  t[900] = PpcOpcode::kVsraw;
  t[1028] = PpcOpcode::kVand;
  t[1092] = PpcOpcode::kVandc;
  t[1156] = PpcOpcode::kVor;
  t[1220] = PpcOpcode::kVxor;
  t[1284] = PpcOpcode::kVnor;
  t[1540] = PpcOpcode::kMfvscr;
  t[1604] = PpcOpcode::kMtvscr;

  // VXR Compares (Rc=0 and Rc=1 via | 0x400)
  const auto set_vxr = [&](std::uint32_t xo, PpcOpcode op) {
    t[xo] = op;
    t[xo | 0x400U] = op;
  };
  set_vxr(6U, PpcOpcode::kVcmpequb);
  set_vxr(70U, PpcOpcode::kVcmpequh);
  set_vxr(134U, PpcOpcode::kVcmpequw);
  set_vxr(198U, PpcOpcode::kVcmpeqfp);
  set_vxr(454U, PpcOpcode::kVcmpgefp);
  set_vxr(518U, PpcOpcode::kVcmpgtub);
  set_vxr(582U, PpcOpcode::kVcmpgtuh);
  set_vxr(646U, PpcOpcode::kVcmpgtuw);
  set_vxr(710U, PpcOpcode::kVcmpgtfp);
  set_vxr(774U, PpcOpcode::kVcmpgtsb);
  set_vxr(838U, PpcOpcode::kVcmpgtsh);
  set_vxr(902U, PpcOpcode::kVcmpgtsw);
  set_vxr(966U, PpcOpcode::kVcmpbfp);

  // Multiply / Sum across
  t[8] = PpcOpcode::kVmuloub;
  t[72] = PpcOpcode::kVmulouh;
  t[264] = PpcOpcode::kVmulosb;
  t[328] = PpcOpcode::kVmulosh;
  t[520] = PpcOpcode::kVmuleub;
  t[584] = PpcOpcode::kVmuleuh;
  t[776] = PpcOpcode::kVmulesb;
  t[840] = PpcOpcode::kVmulesh;
  t[1544] = PpcOpcode::kVsum4ubs;
  t[1608] = PpcOpcode::kVsum4shs;
  t[1672] = PpcOpcode::kVsum2sws;
  t[1800] = PpcOpcode::kVsum4sbs;
  t[1928] = PpcOpcode::kVsumsws;

  // FP Arithmetic / Estimate / Round / Convert
  t[10] = PpcOpcode::kVaddfp;
  t[74] = PpcOpcode::kVsubfp;
  t[266] = PpcOpcode::kVrefp;
  t[330] = PpcOpcode::kVrsqrtefp;
  t[394] = PpcOpcode::kVexptefp;
  t[458] = PpcOpcode::kVlogefp;
  t[522] = PpcOpcode::kVrfin;
  t[586] = PpcOpcode::kVrfiz;
  t[650] = PpcOpcode::kVrfip;
  t[714] = PpcOpcode::kVrfim;
  t[778] = PpcOpcode::kVcfux;
  t[842] = PpcOpcode::kVcfsx;
  t[906] = PpcOpcode::kVctuxs;
  t[970] = PpcOpcode::kVctsxs;
  t[1034] = PpcOpcode::kVmaxfp;
  t[1098] = PpcOpcode::kVminfp;

  // Merge / Splat / Shift by Octet
  t[12] = PpcOpcode::kVmrghb;
  t[76] = PpcOpcode::kVmrghh;
  t[140] = PpcOpcode::kVmrghw;
  t[268] = PpcOpcode::kVmrglb;
  t[332] = PpcOpcode::kVmrglh;
  t[396] = PpcOpcode::kVmrglw;
  t[524] = PpcOpcode::kVspltb;
  t[588] = PpcOpcode::kVsplth;
  t[652] = PpcOpcode::kVspltw;
  t[780] = PpcOpcode::kVspltisb;
  t[844] = PpcOpcode::kVspltish;
  t[908] = PpcOpcode::kVspltisw;
  t[1036] = PpcOpcode::kVslo;
  t[1100] = PpcOpcode::kVsro;

  // Pack / Unpack
  t[14] = PpcOpcode::kVpkuhum;
  t[78] = PpcOpcode::kVpkuwum;
  t[142] = PpcOpcode::kVpkuhus;
  t[206] = PpcOpcode::kVpkuwus;
  t[270] = PpcOpcode::kVpkshus;
  t[334] = PpcOpcode::kVpkswus;
  t[398] = PpcOpcode::kVpkshss;
  t[462] = PpcOpcode::kVpkswss;
  t[526] = PpcOpcode::kVupkhsb;
  t[590] = PpcOpcode::kVupkhsh;
  t[654] = PpcOpcode::kVupklsb;
  t[718] = PpcOpcode::kVupklsh;
  t[782] = PpcOpcode::kVpkpx;
  t[846] = PpcOpcode::kVupkhpx;
  t[974] = PpcOpcode::kVupklpx;
  return t;
}

consteval std::array<PpcOpcode, 32> BuildTable5() {
  std::array<PpcOpcode, 32> t{};
  // Indexed by ((((raw >> 6) & 0xF) << 1) | ((raw >> 4) & 1)) when (raw & 0x210) != 0.
  t[(0U << 1U) | 1U] = PpcOpcode::kVaddfp128;    // 16
  t[(1U << 1U) | 1U] = PpcOpcode::kVsubfp128;    // 80
  t[(2U << 1U) | 1U] = PpcOpcode::kVmulfp128;    // 144
  t[(3U << 1U) | 1U] = PpcOpcode::kVmaddfp128;   // 208
  t[(4U << 1U) | 1U] = PpcOpcode::kVmaddcfp128;  // 272
  t[(5U << 1U) | 1U] = PpcOpcode::kVnmsubfp128;  // 336
  t[(6U << 1U) | 1U] = PpcOpcode::kVmsum3fp128;  // 400
  t[(7U << 1U) | 1U] = PpcOpcode::kVmsum4fp128;  // 464

  t[(8U << 1U) | 0U] = PpcOpcode::kVpkshss128;   // 512
  t[(8U << 1U) | 1U] = PpcOpcode::kVand128;      // 528
  t[(9U << 1U) | 0U] = PpcOpcode::kVpkshus128;   // 576
  t[(9U << 1U) | 1U] = PpcOpcode::kVandc128;     // 592
  t[(10U << 1U) | 0U] = PpcOpcode::kVpkswss128;  // 640
  t[(10U << 1U) | 1U] = PpcOpcode::kVnor128;     // 656
  t[(11U << 1U) | 0U] = PpcOpcode::kVpkswus128;  // 704
  t[(11U << 1U) | 1U] = PpcOpcode::kVor128;      // 720
  t[(12U << 1U) | 0U] = PpcOpcode::kVpkuhum128;  // 768
  t[(12U << 1U) | 1U] = PpcOpcode::kVxor128;     // 784
  t[(13U << 1U) | 0U] = PpcOpcode::kVpkuhus128;  // 832
  t[(13U << 1U) | 1U] = PpcOpcode::kVsel128;     // 848
  t[(14U << 1U) | 0U] = PpcOpcode::kVpkuwum128;  // 896
  t[(14U << 1U) | 1U] = PpcOpcode::kVslo128;     // 912
  t[(15U << 1U) | 0U] = PpcOpcode::kVpkuwus128;  // 960
  t[(15U << 1U) | 1U] = PpcOpcode::kVsro128;     // 976
  return t;
}

consteval std::array<PpcOpcode, 16> BuildTable6Vx() {
  std::array<PpcOpcode, 16> t{};
  // Indexed by (raw >> 6) & 0xF when (raw & 0x10) == 0.
  t[0] = PpcOpcode::kVcmpeqfp128;  // 0 (Rc=0)
  t[1] = PpcOpcode::kVcmpeqfp128;  // 64 (Rc=1)
  t[2] = PpcOpcode::kVcmpgefp128;  // 128 (Rc=0)
  t[3] = PpcOpcode::kVcmpgefp128;  // 192 (Rc=1)
  t[4] = PpcOpcode::kVcmpgtfp128;  // 256 (Rc=0)
  t[5] = PpcOpcode::kVcmpgtfp128;  // 320 (Rc=1)
  t[6] = PpcOpcode::kVcmpbfp128;   // 384 (Rc=0)
  t[7] = PpcOpcode::kVcmpbfp128;   // 448 (Rc=1)
  t[8] = PpcOpcode::kVcmpequw128;  // 512 (Rc=0)
  t[9] = PpcOpcode::kVcmpequw128;  // 576 (Rc=1)
  t[10] = PpcOpcode::kVmaxfp128;   // 640
  t[11] = PpcOpcode::kVminfp128;   // 704
  t[12] = PpcOpcode::kVmrghw128;   // 768
  t[13] = PpcOpcode::kVmrglw128;   // 832
  t[14] = PpcOpcode::kVupkhsb128;  // 896
  t[15] = PpcOpcode::kVupklsb128;  // 960
  return t;
}

consteval std::array<PpcOpcode, 32> BuildTable6Vx3() {
  std::array<PpcOpcode, 32> t{};
  // Indexed by (raw >> 6) & 0x1F when (raw & 0x30) == 0x30.
  t[8] = PpcOpcode::kVcfpsxws128;    // 560  (0x230)
  t[9] = PpcOpcode::kVcfpuxws128;    // 624  (0x270)
  t[10] = PpcOpcode::kVcsxwfp128;    // 688  (0x2B0)
  t[11] = PpcOpcode::kVcuxwfp128;    // 752  (0x2F0)
  t[12] = PpcOpcode::kVrfim128;      // 816  (0x330)
  t[13] = PpcOpcode::kVrfin128;      // 880  (0x370)
  t[14] = PpcOpcode::kVrfip128;      // 944  (0x3B0)
  t[15] = PpcOpcode::kVrfiz128;      // 1008 (0x3F0)
  t[24] = PpcOpcode::kVrefp128;      // 1584 (0x630)
  t[25] = PpcOpcode::kVrsqrtefp128;  // 1648 (0x670)
  t[26] = PpcOpcode::kVexptefp128;   // 1712 (0x6B0)
  t[27] = PpcOpcode::kVlogefp128;    // 1776 (0x6F0)
  t[28] = PpcOpcode::kVspltw128;     // 1840 (0x730)
  t[29] = PpcOpcode::kVspltisw128;   // 1904 (0x770)
  t[31] = PpcOpcode::kVupkd3d128;    // 2032 (0x7F0)
  return t;
}

consteval std::array<PpcOpcode, 1024> BuildTable19() {
  std::array<PpcOpcode, 1024> t{};
  t[0] = PpcOpcode::kMcrf;
  t[16] = PpcOpcode::kBclr;
  t[18] = PpcOpcode::kRfid;
  t[33] = PpcOpcode::kCrnor;
  t[129] = PpcOpcode::kCrandc;
  t[150] = PpcOpcode::kIsync;
  t[193] = PpcOpcode::kCrxor;
  t[225] = PpcOpcode::kCrnand;
  t[257] = PpcOpcode::kCrand;
  t[289] = PpcOpcode::kCreqv;
  t[417] = PpcOpcode::kCrorc;
  t[449] = PpcOpcode::kCror;
  t[528] = PpcOpcode::kBcctr;
  return t;
}

consteval std::array<PpcOpcode, 1024> BuildTable31() {
  std::array<PpcOpcode, 1024> t{};

  // Compares & Traps
  t[0] = PpcOpcode::kCmp;
  t[4] = PpcOpcode::kTw;
  t[32] = PpcOpcode::kCmpl;
  t[68] = PpcOpcode::kTd;
  t[508] = PpcOpcode::kCmpb;

  // XO-form arithmetic (set both OE=0 and OE=1 where supported by PPC 2.02)
  const auto set_xo = [&](std::uint32_t xo, PpcOpcode op) {
    t[xo] = op;
    t[xo | 512U] = op;
  };
  set_xo(8U, PpcOpcode::kSubfc);
  t[9] = PpcOpcode::kMulhdu;
  set_xo(10U, PpcOpcode::kAddc);
  t[11] = PpcOpcode::kMulhwu;
  set_xo(40U, PpcOpcode::kSubf);
  t[73] = PpcOpcode::kMulhd;
  t[75] = PpcOpcode::kMulhw;
  set_xo(104U, PpcOpcode::kNeg);
  set_xo(136U, PpcOpcode::kSubfe);
  set_xo(138U, PpcOpcode::kAdde);
  set_xo(200U, PpcOpcode::kSubfze);
  set_xo(202U, PpcOpcode::kAddze);
  set_xo(232U, PpcOpcode::kSubfme);
  set_xo(233U, PpcOpcode::kMulld);
  set_xo(234U, PpcOpcode::kAddme);
  set_xo(235U, PpcOpcode::kMullw);
  set_xo(266U, PpcOpcode::kAdd);
  set_xo(457U, PpcOpcode::kDivdu);
  set_xo(459U, PpcOpcode::kDivwu);
  set_xo(489U, PpcOpcode::kDivd);
  set_xo(491U, PpcOpcode::kDivw);

  // CR / SPR / MSR / System
  t[19] = PpcOpcode::kMfcr;  // Refined to kMfocrf when bit 20 == 1
  t[83] = PpcOpcode::kMfmsr;
  t[144] = PpcOpcode::kMtcrf;  // Refined to kMtocrf when bit 20 == 1
  t[146] = PpcOpcode::kMtmsr;
  t[178] = PpcOpcode::kMtmsrd;
  t[210] = PpcOpcode::kMtsr;
  t[242] = PpcOpcode::kMtsrin;
  t[306] = PpcOpcode::kTlbie;
  t[310] = PpcOpcode::kEciwx;
  t[339] = PpcOpcode::kMfspr;
  t[370] = PpcOpcode::kTlbia;
  t[371] = PpcOpcode::kMftb;
  t[402] = PpcOpcode::kSlbmte;
  t[434] = PpcOpcode::kSlbie;
  t[438] = PpcOpcode::kEcowx;
  t[467] = PpcOpcode::kMtspr;
  t[498] = PpcOpcode::kSlbia;
  t[512] = PpcOpcode::kMcrxr;
  t[566] = PpcOpcode::kTlbsync;
  t[595] = PpcOpcode::kMfsr;
  t[659] = PpcOpcode::kMfsrin;
  t[851] = PpcOpcode::kSlbmfev;
  t[915] = PpcOpcode::kSlbmfee;

  // Indexed Loads / Stores & Atomics
  t[20] = PpcOpcode::kLwarx;
  t[21] = PpcOpcode::kLdx;
  t[23] = PpcOpcode::kLwzx;
  t[53] = PpcOpcode::kLdux;
  t[55] = PpcOpcode::kLwzux;
  t[84] = PpcOpcode::kLdarx;
  t[87] = PpcOpcode::kLbzx;
  t[119] = PpcOpcode::kLbzux;
  t[149] = PpcOpcode::kStdx;
  t[150] = PpcOpcode::kStwcxDot;
  t[151] = PpcOpcode::kStwx;
  t[181] = PpcOpcode::kStdux;
  t[183] = PpcOpcode::kStwux;
  t[214] = PpcOpcode::kStdcxDot;
  t[215] = PpcOpcode::kStbx;
  t[247] = PpcOpcode::kStbux;
  t[279] = PpcOpcode::kLhzx;
  t[311] = PpcOpcode::kLhzux;
  t[341] = PpcOpcode::kLwax;
  t[343] = PpcOpcode::kLhax;
  t[373] = PpcOpcode::kLwaux;
  t[375] = PpcOpcode::kLhaux;
  t[407] = PpcOpcode::kSthx;
  t[439] = PpcOpcode::kSthux;
  t[532] = PpcOpcode::kLdbrx;
  t[533] = PpcOpcode::kLswx;
  t[534] = PpcOpcode::kLwbrx;
  t[535] = PpcOpcode::kLfsx;
  t[567] = PpcOpcode::kLfsux;
  t[597] = PpcOpcode::kLswi;
  t[599] = PpcOpcode::kLfdx;
  t[631] = PpcOpcode::kLfdux;
  t[660] = PpcOpcode::kStdbrx;
  t[661] = PpcOpcode::kStswx;
  t[662] = PpcOpcode::kStwbrx;
  t[663] = PpcOpcode::kStfsx;
  t[695] = PpcOpcode::kStfsux;
  t[725] = PpcOpcode::kStswi;
  t[727] = PpcOpcode::kStfdx;
  t[759] = PpcOpcode::kStfdux;
  t[790] = PpcOpcode::kLhbrx;
  t[918] = PpcOpcode::kSthbrx;
  t[983] = PpcOpcode::kStfiwx;

  // AltiVec Memory & Data Streams
  t[6] = PpcOpcode::kLvsl;
  t[7] = PpcOpcode::kLvebx;
  t[38] = PpcOpcode::kLvsr;
  t[39] = PpcOpcode::kLvehx;
  t[71] = PpcOpcode::kLvewx;
  t[103] = PpcOpcode::kLvx;
  t[135] = PpcOpcode::kStvebx;
  t[167] = PpcOpcode::kStvehx;
  t[199] = PpcOpcode::kStvewx;
  t[231] = PpcOpcode::kStvx;
  t[342] = PpcOpcode::kDst;
  t[359] = PpcOpcode::kLvxl;
  t[374] = PpcOpcode::kDstst;
  t[487] = PpcOpcode::kStvxl;
  t[519] = PpcOpcode::kLvlx;
  t[551] = PpcOpcode::kLvrx;
  t[647] = PpcOpcode::kStvlx;
  t[679] = PpcOpcode::kStvrx;
  t[775] = PpcOpcode::kLvlxl;
  t[807] = PpcOpcode::kLvrxl;
  t[822] = PpcOpcode::kDss;
  t[903] = PpcOpcode::kStvlxl;
  t[935] = PpcOpcode::kStvrxl;

  // Logic / Bit Ops / Shifts / Sign-Extend
  t[24] = PpcOpcode::kSlw;
  t[26] = PpcOpcode::kCntlzw;
  t[27] = PpcOpcode::kSld;
  t[28] = PpcOpcode::kAnd;
  t[58] = PpcOpcode::kCntlzd;
  t[60] = PpcOpcode::kAndc;
  t[122] = PpcOpcode::kPopcntb;
  t[124] = PpcOpcode::kNor;
  t[284] = PpcOpcode::kEqv;
  t[316] = PpcOpcode::kXor;
  t[412] = PpcOpcode::kOrc;
  t[444] = PpcOpcode::kOr;
  t[476] = PpcOpcode::kNand;
  t[536] = PpcOpcode::kSrw;
  t[539] = PpcOpcode::kSrd;
  t[792] = PpcOpcode::kSraw;
  t[794] = PpcOpcode::kSrad;
  t[824] = PpcOpcode::kSrawi;
  t[826] = PpcOpcode::kSradi;
  t[827] = PpcOpcode::kSradi;
  t[922] = PpcOpcode::kExtsh;
  t[954] = PpcOpcode::kExtsb;
  t[986] = PpcOpcode::kExtsw;

  // Cache & Barriers
  t[54] = PpcOpcode::kDcbst;
  t[86] = PpcOpcode::kDcbf;
  t[246] = PpcOpcode::kDcbtst;
  t[278] = PpcOpcode::kDcbt;
  t[470] = PpcOpcode::kDcbi;
  t[598] = PpcOpcode::kSync;  // Refined to kLwsync / kPtesync via L field
  t[854] = PpcOpcode::kEieio;
  t[982] = PpcOpcode::kIcbi;
  t[1014] = PpcOpcode::kDcbz;  // Refined to kDcbz128 when PPC bit 10 == 1
  return t;
}

consteval std::array<PpcOpcode, 32> BuildTable59() {
  std::array<PpcOpcode, 32> t{};
  t[18] = PpcOpcode::kFdivs;
  t[20] = PpcOpcode::kFsubs;
  t[21] = PpcOpcode::kFadds;
  t[22] = PpcOpcode::kFsqrts;
  t[24] = PpcOpcode::kFres;
  t[25] = PpcOpcode::kFmuls;
  t[26] = PpcOpcode::kFrsqrtes;
  t[28] = PpcOpcode::kFmsubs;
  t[29] = PpcOpcode::kFmadds;
  t[30] = PpcOpcode::kFnmsubs;
  t[31] = PpcOpcode::kFnmadds;
  return t;
}

consteval std::array<PpcOpcode, 32> BuildTable63A() {
  std::array<PpcOpcode, 32> t{};
  t[18] = PpcOpcode::kFdiv;
  t[20] = PpcOpcode::kFsub;
  t[21] = PpcOpcode::kFadd;
  t[22] = PpcOpcode::kFsqrt;
  t[23] = PpcOpcode::kFsel;
  t[24] = PpcOpcode::kFre;
  t[25] = PpcOpcode::kFmul;
  t[26] = PpcOpcode::kFrsqrte;
  t[28] = PpcOpcode::kFmsub;
  t[29] = PpcOpcode::kFmadd;
  t[30] = PpcOpcode::kFnmsub;
  t[31] = PpcOpcode::kFnmadd;
  return t;
}

consteval std::array<PpcOpcode, 1024> BuildTable63X() {
  std::array<PpcOpcode, 1024> t{};
  t[0] = PpcOpcode::kFcmpu;
  t[12] = PpcOpcode::kFrsp;
  t[14] = PpcOpcode::kFctiw;
  t[15] = PpcOpcode::kFctiwz;
  t[32] = PpcOpcode::kFcmpo;
  t[38] = PpcOpcode::kMtfsb1;
  t[40] = PpcOpcode::kFneg;
  t[64] = PpcOpcode::kMcrfs;
  t[70] = PpcOpcode::kMtfsb0;
  t[72] = PpcOpcode::kFmr;
  t[134] = PpcOpcode::kMtfsfi;
  t[136] = PpcOpcode::kFnabs;
  t[264] = PpcOpcode::kFabs;
  t[583] = PpcOpcode::kMffs;
  t[711] = PpcOpcode::kMtfsf;
  t[814] = PpcOpcode::kFctid;
  t[815] = PpcOpcode::kFctidz;
  t[846] = PpcOpcode::kFcfid;
  return t;
}

constexpr auto table_4_va = BuildTable4Va();
constexpr auto table_4_vmx128_ls = BuildTable4Vmx128Ls();
constexpr auto table_4_vx = BuildTable4Vx();
constexpr auto table_5 = BuildTable5();
constexpr auto table_6_vx = BuildTable6Vx();
constexpr auto table_6_vx3 = BuildTable6Vx3();
constexpr auto table_19 = BuildTable19();
constexpr auto table_31 = BuildTable31();
constexpr auto table_59 = BuildTable59();
constexpr auto table_63_a = BuildTable63A();
constexpr auto table_63_x = BuildTable63X();

[[nodiscard]] bool IsXoFormWithOe(std::uint32_t xo) noexcept {
  switch (xo & 0x1FFU) {
    case 8U:
    case 10U:
    case 40U:
    case 104U:
    case 136U:
    case 138U:
    case 200U:
    case 202U:
    case 232U:
    case 233U:
    case 234U:
    case 235U:
    case 266U:
    case 457U:
    case 459U:
    case 489U:
    case 491U:
      return true;
    default:
      return false;
  }
}

void DecodePrimary4(std::uint32_t raw, DecodedInstr& out) noexcept {
  // 1. VMX128 VX128_5: vsldoi128 (bit 4 == 1).
  if ((raw & 0x010U) != 0U) {
    out.opcode = PpcOpcode::kVsldoi128;
    out.vd = ExtractVd128(raw);
    out.va = ExtractVa128(raw);
    out.vb = ExtractVb128(raw);
    out.sh = static_cast<std::uint8_t>((raw >> 6U) & 0xFU);
    return;
  }

  // 2. Standard AltiVec VA-form ((raw & 0x30) == 0x20, xo in 32..47).
  if ((raw & 0x030U) == 0x020U) {
    const PpcOpcode op = table_4_va[raw & 0xFU];
    out.opcode = op;
    if (op == PpcOpcode::kUnknown) {
      return;
    }
    out.vd = static_cast<std::uint8_t>((raw >> 21U) & 0x1FU);
    out.va = static_cast<std::uint8_t>((raw >> 16U) & 0x1FU);
    out.vb = static_cast<std::uint8_t>((raw >> 11U) & 0x1FU);
    if (op == PpcOpcode::kVsldoi) {
      out.sh = static_cast<std::uint8_t>((raw >> 6U) & 0xFU);
    } else {
      out.vc = static_cast<std::uint8_t>((raw >> 6U) & 0x1FU);
    }
    return;
  }

  // 3. VMX128 VX128_1 Load/Store ((raw & 0x33) == 0x03).
  if ((raw & 0x033U) == 0x003U) {
    const PpcOpcode op = table_4_vmx128_ls[(raw >> 6U) & 0x1FU];
    out.opcode = op;
    if (op == PpcOpcode::kUnknown) {
      return;
    }
    out.vd = ExtractVd128(raw);
    out.ra = static_cast<std::uint8_t>((raw >> 16U) & 0x1FU);
    out.rb = static_cast<std::uint8_t>((raw >> 11U) & 0x1FU);
    return;
  }

  // 4. Standard AltiVec VX / VXR form.
  const std::uint32_t xo = raw & 0x7FFU;
  const PpcOpcode op = table_4_vx[xo];
  out.opcode = op;
  if (op == PpcOpcode::kUnknown) {
    return;
  }

  out.vd = static_cast<std::uint8_t>((raw >> 21U) & 0x1FU);
  out.va = static_cast<std::uint8_t>((raw >> 16U) & 0x1FU);
  out.vb = static_cast<std::uint8_t>((raw >> 11U) & 0x1FU);

  // VXR compare instructions store Rc in bit 10 (0x400).
  if ((xo & 0x3FU) == 6U) {
    out.rc_bit = (raw & 0x400U) != 0U;
  }

  switch (op) {
    case PpcOpcode::kVspltb:
    case PpcOpcode::kVsplth:
    case PpcOpcode::kVspltw:
    case PpcOpcode::kVcfux:
    case PpcOpcode::kVcfsx:
    case PpcOpcode::kVctuxs:
    case PpcOpcode::kVctsxs:
      out.uimm = (raw >> 16U) & 0x1FU;
      break;
    case PpcOpcode::kVspltisb:
    case PpcOpcode::kVspltish:
    case PpcOpcode::kVspltisw:
      out.simm = static_cast<std::int32_t>(SignExtend<5>((raw >> 16U) & 0x1FU));
      break;
    default:
      break;
  }
}

void DecodePrimary5(std::uint32_t raw, DecodedInstr& out) noexcept {
  // VX128_2: vperm128 when (raw & 0x210) == 0.
  if ((raw & 0x210U) == 0U) {
    out.opcode = PpcOpcode::kVperm128;
    out.vd = ExtractVd128(raw);
    out.va = ExtractVa128(raw);
    out.vb = ExtractVb128(raw);
    out.vc = static_cast<std::uint8_t>((raw >> 6U) & 0x7U);
    return;
  }

  // VX128 (mask 0x3D0): 24 opcodes covering all remaining primary-5 slots.
  const std::uint32_t idx = (((raw >> 6U) & 0xFU) << 1U) | ((raw >> 4U) & 1U);
  const PpcOpcode op = table_5[idx];
  out.opcode = op;
  if (op == PpcOpcode::kUnknown) {
    return;
  }
  out.vd = ExtractVd128(raw);
  out.va = ExtractVa128(raw);
  out.vb = ExtractVb128(raw);
}

void DecodePrimary6(std::uint32_t raw, DecodedInstr& out) noexcept {
  // 1. VX128 (bit 4 == 0): compares, min/max, merge, unpack.
  if ((raw & 0x010U) == 0U) {
    const std::uint32_t slot = (raw >> 6U) & 0xFU;
    if (slot == 14U || slot == 15U) {
      // Unary unpacks (no VA operand; raw[20:16] == 0). Xenon differentiates byte vs. halfword
      // unpacks via bits 10 and 5 (raw & 0x420):
      //   0x380 (896)  / 0x3C0 (960)  -> vupkhsb128 / vupklsb128 (signed bytes -> halfwords)
      //   0x7A0 (1952) / 0x7E0 (2016) -> vupkhsh128 / vupklsh128 (signed halfwords -> words)
      const std::uint32_t variant = raw & 0x420U;
      PpcOpcode op = PpcOpcode::kUnknown;
      if (variant == 0x000U) {
        op = (slot == 14U) ? PpcOpcode::kVupkhsb128 : PpcOpcode::kVupklsb128;
      } else if (variant == 0x420U) {
        op = (slot == 14U) ? PpcOpcode::kVupkhsh128 : PpcOpcode::kVupklsh128;
      } else {
        return;
      }
      out.opcode = op;
      out.vd = ExtractVd128(raw);
      out.vb = ExtractVb128(raw);
      return;
    }
    const PpcOpcode op = table_6_vx[slot];
    out.opcode = op;
    out.vd = ExtractVd128(raw);
    out.va = ExtractVa128(raw);
    out.vb = ExtractVb128(raw);
    if (slot < 10U) {
      out.rc_bit = (slot & 1U) != 0U;
    }
    return;
  }

  // 2. VX128 word rotate/shift (bit 4 == 1, bit 9 == 0): vrlw128, vslw128, vsraw128, vsrw128.
  if ((raw & 0x200U) == 0U) {
    PpcOpcode op = PpcOpcode::kUnknown;
    switch (raw & 0x3D0U) {
      case 80U:  // 0x050
        op = PpcOpcode::kVrlw128;
        break;
      case 208U:  // 0x0D0
        op = PpcOpcode::kVslw128;
        break;
      case 336U:  // 0x150
        op = PpcOpcode::kVsraw128;
        break;
      case 464U:  // 0x1D0
        op = PpcOpcode::kVsrw128;
        break;
      default:
        return;
    }
    out.opcode = op;
    out.vd = ExtractVd128(raw);
    out.va = ExtractVa128(raw);
    out.vb = ExtractVb128(raw);
    return;
  }

  // 3. VX128_P & VX128_4 (bit 4 == 1, bit 9 == 1, bit 5 == 0).
  // Every pattern here maps to vpermwi128 (bit10=0), vpkd3d128 (bit10=1,bit8=0), or
  // vrlimi128 (bit10=1,bit8=1).
  if ((raw & 0x020U) == 0U) {
    out.vd = ExtractVd128(raw);
    out.vb = ExtractVb128(raw);
    if ((raw & 0x400U) == 0U) {
      out.opcode = PpcOpcode::kVpermwi128;
      // Xenon vpermwi128 8-bit perm: high 3 bits [7:5] in raw[8:6], low 5 bits [4:0] in raw[20:16].
      out.perm = static_cast<std::uint8_t>(((raw >> 1U) & 0xE0U) | ((raw >> 16U) & 0x1FU));
    } else if ((raw & 0x100U) == 0U) {
      out.opcode = PpcOpcode::kVpkd3d128;
      out.uimm = (raw >> 16U) & 0x1FU;
      out.d3d_type = static_cast<std::uint8_t>((raw >> 18U) & 0x7U);
      out.d3d_pack = static_cast<std::uint8_t>((raw >> 16U) & 0x3U);
      out.d3d_rot = static_cast<std::uint8_t>((raw >> 6U) & 0x3U);
    } else {
      out.opcode = PpcOpcode::kVrlimi128;
      out.uimm = (raw >> 16U) & 0x1FU;
      out.d3d_rot = static_cast<std::uint8_t>((raw >> 6U) & 0x3U);
    }
    return;
  }

  // 3. VX128_3 (bit 4 == 1, bit 5 == 1): converts, rounds, estimates, splats, vupkd3d128.
  const std::uint32_t slot = (raw >> 6U) & 0x1FU;
  const PpcOpcode op = table_6_vx3[slot];
  out.opcode = op;
  if (op == PpcOpcode::kUnknown) {
    return;
  }
  out.vd = ExtractVd128(raw);
  out.vb = ExtractVb128(raw);

  switch (op) {
    case PpcOpcode::kVcfpsxws128:
    case PpcOpcode::kVcfpuxws128:
    case PpcOpcode::kVcsxwfp128:
    case PpcOpcode::kVcuxwfp128:
    case PpcOpcode::kVspltw128:
      out.uimm = (raw >> 16U) & 0x1FU;
      break;
    case PpcOpcode::kVupkd3d128:
      out.uimm = (raw >> 16U) & 0x1FU;
      // Xenon vupkd3d128 3-bit format type lives in raw[20:18] (same field as vpkd3d128).
      out.d3d_type = static_cast<std::uint8_t>((raw >> 18U) & 0x7U);
      break;
    case PpcOpcode::kVspltisw128:
      out.simm = static_cast<std::int32_t>(SignExtend<5>((raw >> 16U) & 0x1FU));
      break;
    default:
      break;
  }
}

void DecodePrimary19(std::uint32_t raw, DecodedInstr& out) noexcept {
  const std::uint32_t xo = (raw >> 1U) & 0x3FFU;
  const PpcOpcode op = table_19[xo];
  out.opcode = op;
  if (op == PpcOpcode::kUnknown) {
    return;
  }

  switch (op) {
    case PpcOpcode::kMcrf:
      out.rd = static_cast<std::uint8_t>((raw >> 23U) & 0x7U);
      out.ra = static_cast<std::uint8_t>((raw >> 18U) & 0x7U);
      break;
    case PpcOpcode::kBclr:
    case PpcOpcode::kBcctr:
      out.bo = static_cast<std::uint8_t>((raw >> 21U) & 0x1FU);
      out.bi = static_cast<std::uint8_t>((raw >> 16U) & 0x1FU);
      out.l_bit = static_cast<std::uint8_t>((raw >> 11U) & 0x3U);  // BH hint
      out.lk_bit = (raw & 1U) != 0U;
      out.is_branch = true;
      // Normal unconditional calls (bctrl, blrl) return to pc+4; returns/indirect jumps/
      // conditional branches terminate the basic block.
      out.is_terminator = !out.lk_bit || ((out.bo & 0x14U) != 0x14U);
      break;
    case PpcOpcode::kRfid:
      out.is_terminator = true;
      break;
    case PpcOpcode::kIsync:
      break;
    default:
      // CR logical instructions (crnor, crandc, crxor, crnand, crand, creqv, crorc, cror).
      out.rd = static_cast<std::uint8_t>((raw >> 21U) & 0x1FU);
      out.ra = static_cast<std::uint8_t>((raw >> 16U) & 0x1FU);
      out.rb = static_cast<std::uint8_t>((raw >> 11U) & 0x1FU);
      break;
  }
}

void DecodePrimary30(std::uint32_t raw, DecodedInstr& out) noexcept {
  out.rs = static_cast<std::uint8_t>((raw >> 21U) & 0x1FU);
  out.ra = static_cast<std::uint8_t>((raw >> 16U) & 0x1FU);
  out.rc_bit = (raw & 1U) != 0U;

  const auto m6 = static_cast<std::uint8_t>(((raw >> 6U) & 0x1FU) | (raw & 0x20U));
  const std::uint32_t md_xo = (raw >> 2U) & 0x7U;
  if (md_xo < 4U) {
    out.sh = static_cast<std::uint8_t>(((raw >> 11U) & 0x1FU) | (((raw >> 1U) & 1U) << 5U));
    switch (md_xo) {
      case 0U:
        out.opcode = PpcOpcode::kRldicl;
        out.mb = m6;
        break;
      case 1U:
        out.opcode = PpcOpcode::kRldicr;
        out.me = m6;
        break;
      case 2U:
        out.opcode = PpcOpcode::kRldic;
        out.mb = m6;
        break;
      case 3U:
        out.opcode = PpcOpcode::kRldimi;
        out.mb = m6;
        break;
      default:
        break;
    }
    return;
  }

  const std::uint32_t mds_xo = (raw >> 1U) & 0xFU;
  out.rb = static_cast<std::uint8_t>((raw >> 11U) & 0x1FU);
  if (mds_xo == 8U) {
    out.opcode = PpcOpcode::kRldcl;
    out.mb = m6;
  } else if (mds_xo == 9U) {
    out.opcode = PpcOpcode::kRldcr;
    out.me = m6;
  }
}

void DecodePrimary31(std::uint32_t raw, DecodedInstr& out) noexcept {
  const std::uint32_t xo = (raw >> 1U) & 0x3FFU;
  PpcOpcode op = table_31[xo];
  if (op == PpcOpcode::kUnknown) {
    return;
  }

  // Xenon / PPC 2.02 sub-field refinements.
  if (op == PpcOpcode::kDcbz && ((raw & 0x00200000U) != 0U)) {
    op = PpcOpcode::kDcbz128;
  } else if (op == PpcOpcode::kMfcr && ((raw & 0x00100000U) != 0U)) {
    op = PpcOpcode::kMfocrf;
  } else if (op == PpcOpcode::kMtcrf && ((raw & 0x00100000U) != 0U)) {
    op = PpcOpcode::kMtocrf;
  } else if (op == PpcOpcode::kSync) {
    const std::uint32_t l_field = (raw >> 21U) & 0x3U;
    out.l_bit = static_cast<std::uint8_t>(l_field);
    if (l_field == 1U) {
      op = PpcOpcode::kLwsync;
    } else if (l_field == 2U) {
      op = PpcOpcode::kPtesync;
    }
  }

  out.opcode = op;
  const auto reg_d_or_s = static_cast<std::uint8_t>((raw >> 21U) & 0x1FU);
  const auto reg_a = static_cast<std::uint8_t>((raw >> 16U) & 0x1FU);
  const auto reg_b = static_cast<std::uint8_t>((raw >> 11U) & 0x1FU);

  switch (op) {
    case PpcOpcode::kCmp:
    case PpcOpcode::kCmpl:
      out.rd = static_cast<std::uint8_t>((raw >> 23U) & 0x7U);
      out.l_bit = static_cast<std::uint8_t>((raw >> 21U) & 1U);
      out.ra = reg_a;
      out.rb = reg_b;
      break;

    case PpcOpcode::kTw:
    case PpcOpcode::kTd:
      out.bo = reg_d_or_s;
      out.ra = reg_a;
      out.rb = reg_b;
      out.is_terminator = (out.bo == 31U);
      break;

    case PpcOpcode::kMfspr:
    case PpcOpcode::kMftb:
      out.rd = reg_d_or_s;
      out.spr = ExtractSpr(raw);
      break;

    case PpcOpcode::kMtspr:
      out.rs = reg_d_or_s;
      out.spr = ExtractSpr(raw);
      break;

    case PpcOpcode::kMfcr:
    case PpcOpcode::kMfmsr:
      out.rd = reg_d_or_s;
      break;

    case PpcOpcode::kMfocrf:
      out.rd = reg_d_or_s;
      out.crm = static_cast<std::uint8_t>((raw >> 12U) & 0xFFU);
      break;

    case PpcOpcode::kMtcrf:
    case PpcOpcode::kMtocrf:
      out.rs = reg_d_or_s;
      out.crm = static_cast<std::uint8_t>((raw >> 12U) & 0xFFU);
      break;

    case PpcOpcode::kMcrxr:
      out.rd = static_cast<std::uint8_t>((raw >> 23U) & 0x7U);
      break;

    case PpcOpcode::kMtmsr:
    case PpcOpcode::kMtmsrd:
      out.rs = reg_d_or_s;
      out.l_bit = static_cast<std::uint8_t>((raw >> 16U) & 1U);
      break;

    case PpcOpcode::kMfsr:
      out.rd = reg_d_or_s;
      out.uimm = (raw >> 16U) & 0xFU;
      break;

    case PpcOpcode::kMtsr:
      out.rs = reg_d_or_s;
      out.uimm = (raw >> 16U) & 0xFU;
      break;

    case PpcOpcode::kMfsrin:
    case PpcOpcode::kSlbmfev:
    case PpcOpcode::kSlbmfee:
      out.rd = reg_d_or_s;
      out.rb = reg_b;
      break;

    case PpcOpcode::kMtsrin:
    case PpcOpcode::kSlbmte:
      out.rs = reg_d_or_s;
      out.rb = reg_b;
      break;

    case PpcOpcode::kTlbie:
    case PpcOpcode::kSlbie:
      out.rb = reg_b;
      out.l_bit = static_cast<std::uint8_t>((raw >> 21U) & 1U);
      break;

    case PpcOpcode::kTlbia:
    case PpcOpcode::kTlbsync:
    case PpcOpcode::kSlbia:
    case PpcOpcode::kSync:
    case PpcOpcode::kLwsync:
    case PpcOpcode::kPtesync:
    case PpcOpcode::kEieio:
      break;

    case PpcOpcode::kDcbt:
    case PpcOpcode::kDcbtst:
      out.l_bit = reg_d_or_s;  // TH hint
      out.ra = reg_a;
      out.rb = reg_b;
      break;

    case PpcOpcode::kDcbf:
    case PpcOpcode::kDcbst:
    case PpcOpcode::kDcbi:
    case PpcOpcode::kDcbz:
    case PpcOpcode::kDcbz128:
    case PpcOpcode::kIcbi:
      out.ra = reg_a;
      out.rb = reg_b;
      break;

    case PpcOpcode::kDst:
    case PpcOpcode::kDstst:
    case PpcOpcode::kDss:
      out.l_bit = static_cast<std::uint8_t>((raw >> 25U) & 1U);  // T or A bit
      out.uimm = (raw >> 21U) & 0x3U;                            // STRM
      out.ra = reg_a;
      out.rb = reg_b;
      break;

    case PpcOpcode::kSrawi:
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.sh = reg_b;
      out.rc_bit = (raw & 1U) != 0U;
      break;

    case PpcOpcode::kSradi:
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.sh = static_cast<std::uint8_t>(reg_b | (((raw >> 1U) & 1U) << 5U));
      out.rc_bit = (raw & 1U) != 0U;
      break;

    case PpcOpcode::kAnd:
    case PpcOpcode::kAndc:
    case PpcOpcode::kOr:
    case PpcOpcode::kOrc:
    case PpcOpcode::kXor:
    case PpcOpcode::kNand:
    case PpcOpcode::kNor:
    case PpcOpcode::kEqv:
    case PpcOpcode::kSlw:
    case PpcOpcode::kSrw:
    case PpcOpcode::kSraw:
    case PpcOpcode::kSld:
    case PpcOpcode::kSrd:
    case PpcOpcode::kSrad:
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.rb = reg_b;
      out.rc_bit = (raw & 1U) != 0U;
      break;

    case PpcOpcode::kCmpb:
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.rb = reg_b;
      break;

    case PpcOpcode::kExtsb:
    case PpcOpcode::kExtsh:
    case PpcOpcode::kExtsw:
    case PpcOpcode::kCntlzw:
    case PpcOpcode::kCntlzd:
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.rc_bit = (raw & 1U) != 0U;
      break;

    case PpcOpcode::kPopcntb:
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      break;

    case PpcOpcode::kLswi:
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.uimm = reg_b;
      break;

    case PpcOpcode::kStswi:
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.uimm = reg_b;
      break;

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
    case PpcOpcode::kStfsx:
    case PpcOpcode::kStfsux:
    case PpcOpcode::kStfdx:
    case PpcOpcode::kStfdux:
    case PpcOpcode::kStfiwx:
    case PpcOpcode::kEcowx:
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.rb = reg_b;
      break;

    case PpcOpcode::kStwcxDot:
    case PpcOpcode::kStdcxDot:
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.rb = reg_b;
      out.rc_bit = true;
      break;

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
      out.vd = reg_d_or_s;
      out.ra = reg_a;
      out.rb = reg_b;
      break;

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
    case PpcOpcode::kLfsx:
    case PpcOpcode::kLfsux:
    case PpcOpcode::kLfdx:
    case PpcOpcode::kLfdux:
    case PpcOpcode::kLwarx:
    case PpcOpcode::kLdarx:
    case PpcOpcode::kEciwx:
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.rb = reg_b;
      break;

    default:
      // XO-form integer arithmetic & mul/div.
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.rb = reg_b;
      out.rc_bit = (raw & 1U) != 0U;
      out.oe_bit = IsXoFormWithOe(xo) && ((xo & 512U) != 0U);
      break;
  }
}

void DecodePrimary59(std::uint32_t raw, DecodedInstr& out) noexcept {
  const std::uint32_t xo = (raw >> 1U) & 0x1FU;
  const PpcOpcode op = table_59[xo];
  out.opcode = op;
  if (op == PpcOpcode::kUnknown) {
    return;
  }
  out.rd = static_cast<std::uint8_t>((raw >> 21U) & 0x1FU);
  out.ra = static_cast<std::uint8_t>((raw >> 16U) & 0x1FU);
  out.rb = static_cast<std::uint8_t>((raw >> 11U) & 0x1FU);
  out.rc = static_cast<std::uint8_t>((raw >> 6U) & 0x1FU);
  out.rc_bit = (raw & 1U) != 0U;
}

void DecodePrimary63(std::uint32_t raw, DecodedInstr& out) noexcept {
  const std::uint32_t a_xo = (raw >> 1U) & 0x1FU;
  const PpcOpcode a_op = table_63_a[a_xo];
  if (a_op != PpcOpcode::kUnknown) {
    out.opcode = a_op;
    out.rd = static_cast<std::uint8_t>((raw >> 21U) & 0x1FU);
    out.ra = static_cast<std::uint8_t>((raw >> 16U) & 0x1FU);
    out.rb = static_cast<std::uint8_t>((raw >> 11U) & 0x1FU);
    out.rc = static_cast<std::uint8_t>((raw >> 6U) & 0x1FU);
    out.rc_bit = (raw & 1U) != 0U;
    return;
  }

  const std::uint32_t x_xo = (raw >> 1U) & 0x3FFU;
  const PpcOpcode x_op = table_63_x[x_xo];
  out.opcode = x_op;
  if (x_op == PpcOpcode::kUnknown) {
    return;
  }

  switch (x_op) {
    case PpcOpcode::kFcmpu:
    case PpcOpcode::kFcmpo:
      out.rd = static_cast<std::uint8_t>((raw >> 23U) & 0x7U);
      out.ra = static_cast<std::uint8_t>((raw >> 16U) & 0x1FU);
      out.rb = static_cast<std::uint8_t>((raw >> 11U) & 0x1FU);
      break;
    case PpcOpcode::kMcrfs:
      out.rd = static_cast<std::uint8_t>((raw >> 23U) & 0x7U);
      out.ra = static_cast<std::uint8_t>((raw >> 18U) & 0x7U);
      break;
    case PpcOpcode::kMtfsfi:
      out.rd = static_cast<std::uint8_t>((raw >> 23U) & 0x7U);
      out.uimm = (raw >> 12U) & 0xFU;
      out.rc_bit = (raw & 1U) != 0U;
      break;
    case PpcOpcode::kMtfsf:
      out.crm = static_cast<std::uint8_t>((raw >> 17U) & 0xFFU);
      out.rb = static_cast<std::uint8_t>((raw >> 11U) & 0x1FU);
      out.rc_bit = (raw & 1U) != 0U;
      break;
    case PpcOpcode::kMtfsb0:
    case PpcOpcode::kMtfsb1:
    case PpcOpcode::kMffs:
      out.rd = static_cast<std::uint8_t>((raw >> 21U) & 0x1FU);
      out.rc_bit = (raw & 1U) != 0U;
      break;
    default:
      // Unary FP ops (fmr, fneg, fabs, fnabs, frsp, fctiw*, fctid*, fcfid).
      out.rd = static_cast<std::uint8_t>((raw >> 21U) & 0x1FU);
      out.rb = static_cast<std::uint8_t>((raw >> 11U) & 0x1FU);
      out.rc_bit = (raw & 1U) != 0U;
      break;
  }
}

}  // namespace

std::string_view OpcodeName(PpcOpcode opcode) noexcept {
  const auto index = static_cast<std::size_t>(opcode);
  if (index >= opcode_meta_table.size()) {
    return "unknown";
  }
  return opcode_meta_table[index].name;
}

PpcOpcodeCategory OpcodeCategory(PpcOpcode opcode) noexcept {
  const auto index = static_cast<std::size_t>(opcode);
  if (index >= opcode_meta_table.size()) {
    return PpcOpcodeCategory::kUnknown;
  }
  return opcode_meta_table[index].category;
}

DecodedInstr DecodeInstruction(std::uint32_t raw, std::uint32_t pc) noexcept {
  DecodedInstr out{};
  out.raw = raw;
  out.pc = pc;

  const std::uint32_t primary = (raw >> 26U) & 0x3FU;
  const auto reg_d_or_s = static_cast<std::uint8_t>((raw >> 21U) & 0x1FU);
  const auto reg_a = static_cast<std::uint8_t>((raw >> 16U) & 0x1FU);
  const auto simm16 = static_cast<std::int32_t>(SignExtend<16>(raw & 0xFFFFU));
  const std::uint32_t uimm16 = raw & 0xFFFFU;

  switch (primary) {
    case 2U:  // tdi
      out.opcode = PpcOpcode::kTdi;
      out.bo = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      out.is_terminator = (out.bo == 31U);
      break;

    case 3U:  // twi
      out.opcode = PpcOpcode::kTwi;
      out.bo = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      out.is_terminator = (out.bo == 31U);
      break;

    case 4U:
      DecodePrimary4(raw, out);
      break;

    case 5U:
      DecodePrimary5(raw, out);
      break;

    case 6U:
      DecodePrimary6(raw, out);
      break;

    case 7U:  // mulli
      out.opcode = PpcOpcode::kMulli;
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;

    case 8U:  // subfic
      out.opcode = PpcOpcode::kSubfic;
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;

    case 10U:  // cmpli
      out.opcode = PpcOpcode::kCmpli;
      out.rd = static_cast<std::uint8_t>((raw >> 23U) & 0x7U);
      out.l_bit = static_cast<std::uint8_t>((raw >> 21U) & 1U);
      out.ra = reg_a;
      out.uimm = uimm16;
      break;

    case 11U:  // cmpi
      out.opcode = PpcOpcode::kCmpi;
      out.rd = static_cast<std::uint8_t>((raw >> 23U) & 0x7U);
      out.l_bit = static_cast<std::uint8_t>((raw >> 21U) & 1U);
      out.ra = reg_a;
      out.simm = simm16;
      break;

    case 12U:  // addic
      out.opcode = PpcOpcode::kAddic;
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;

    case 13U:  // addic.
      out.opcode = PpcOpcode::kAddicDot;
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      out.rc_bit = true;
      break;

    case 14U:  // addi
      out.opcode = PpcOpcode::kAddi;
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;

    case 15U:  // addis
      out.opcode = PpcOpcode::kAddis;
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;

    case 16U: {  // bc / bca / bcl / bcla
      out.opcode = PpcOpcode::kBc;
      out.bo = reg_d_or_s;
      out.bi = reg_a;
      out.aa_bit = ((raw >> 1U) & 1U) != 0U;
      out.lk_bit = (raw & 1U) != 0U;
      out.simm = static_cast<std::int32_t>(SignExtend<16>(raw & 0xFFFCU));
      out.branch_target =
          out.aa_bit ? static_cast<std::uint32_t>(out.simm)
                     : static_cast<std::uint32_t>(pc + static_cast<std::uint32_t>(out.simm));
      out.is_branch = true;
      out.is_terminator = true;
      break;
    }

    case 17U:  // sc
      if ((raw & 0x2U) != 0U) {
        out.opcode = PpcOpcode::kSc;
        out.uimm = (raw >> 5U) & 0x7FU;
      }
      break;

    case 18U: {  // b / ba / bl / bla
      out.opcode = PpcOpcode::kB;
      out.aa_bit = ((raw >> 1U) & 1U) != 0U;
      out.lk_bit = (raw & 1U) != 0U;
      out.simm = static_cast<std::int32_t>(SignExtend<26>(raw & 0x03FFFFFCU));
      out.branch_target =
          out.aa_bit ? static_cast<std::uint32_t>(out.simm)
                     : static_cast<std::uint32_t>(pc + static_cast<std::uint32_t>(out.simm));
      out.is_branch = true;
      out.is_terminator = !out.lk_bit;
      break;
    }

    case 19U:
      DecodePrimary19(raw, out);
      break;

    case 20U:  // rlwimi
      out.opcode = PpcOpcode::kRlwimi;
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.sh = static_cast<std::uint8_t>((raw >> 11U) & 0x1FU);
      out.mb = static_cast<std::uint8_t>((raw >> 6U) & 0x1FU);
      out.me = static_cast<std::uint8_t>((raw >> 1U) & 0x1FU);
      out.rc_bit = (raw & 1U) != 0U;
      break;

    case 21U:  // rlwinm
      out.opcode = PpcOpcode::kRlwinm;
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.sh = static_cast<std::uint8_t>((raw >> 11U) & 0x1FU);
      out.mb = static_cast<std::uint8_t>((raw >> 6U) & 0x1FU);
      out.me = static_cast<std::uint8_t>((raw >> 1U) & 0x1FU);
      out.rc_bit = (raw & 1U) != 0U;
      break;

    case 23U:  // rlwnm
      out.opcode = PpcOpcode::kRlwnm;
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.rb = static_cast<std::uint8_t>((raw >> 11U) & 0x1FU);
      out.mb = static_cast<std::uint8_t>((raw >> 6U) & 0x1FU);
      out.me = static_cast<std::uint8_t>((raw >> 1U) & 0x1FU);
      out.rc_bit = (raw & 1U) != 0U;
      break;

    case 24U:  // ori
      out.opcode = PpcOpcode::kOri;
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.uimm = uimm16;
      break;

    case 25U:  // oris
      out.opcode = PpcOpcode::kOris;
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.uimm = uimm16;
      break;

    case 26U:  // xori
      out.opcode = PpcOpcode::kXori;
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.uimm = uimm16;
      break;

    case 27U:  // xoris
      out.opcode = PpcOpcode::kXoris;
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.uimm = uimm16;
      break;

    case 28U:  // andi.
      out.opcode = PpcOpcode::kAndiDot;
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.uimm = uimm16;
      out.rc_bit = true;
      break;

    case 29U:  // andis.
      out.opcode = PpcOpcode::kAndisDot;
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.uimm = uimm16;
      out.rc_bit = true;
      break;

    case 30U:
      DecodePrimary30(raw, out);
      break;

    case 31U:
      DecodePrimary31(raw, out);
      break;

    case 32U:  // lwz
      out.opcode = PpcOpcode::kLwz;
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 33U:  // lwzu
      out.opcode = PpcOpcode::kLwzu;
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 34U:  // lbz
      out.opcode = PpcOpcode::kLbz;
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 35U:  // lbzu
      out.opcode = PpcOpcode::kLbzu;
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 36U:  // stw
      out.opcode = PpcOpcode::kStw;
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 37U:  // stwu
      out.opcode = PpcOpcode::kStwu;
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 38U:  // stb
      out.opcode = PpcOpcode::kStb;
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 39U:  // stbu
      out.opcode = PpcOpcode::kStbu;
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 40U:  // lhz
      out.opcode = PpcOpcode::kLhz;
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 41U:  // lhzu
      out.opcode = PpcOpcode::kLhzu;
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 42U:  // lha
      out.opcode = PpcOpcode::kLha;
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 43U:  // lhau
      out.opcode = PpcOpcode::kLhau;
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 44U:  // sth
      out.opcode = PpcOpcode::kSth;
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 45U:  // sthu
      out.opcode = PpcOpcode::kSthu;
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 46U:  // lmw
      out.opcode = PpcOpcode::kLmw;
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 47U:  // stmw
      out.opcode = PpcOpcode::kStmw;
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 48U:  // lfs
      out.opcode = PpcOpcode::kLfs;
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 49U:  // lfsu
      out.opcode = PpcOpcode::kLfsu;
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 50U:  // lfd
      out.opcode = PpcOpcode::kLfd;
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 51U:  // lfdu
      out.opcode = PpcOpcode::kLfdu;
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 52U:  // stfs
      out.opcode = PpcOpcode::kStfs;
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 53U:  // stfsu
      out.opcode = PpcOpcode::kStfsu;
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 54U:  // stfd
      out.opcode = PpcOpcode::kStfd;
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;
    case 55U:  // stfdu
      out.opcode = PpcOpcode::kStfdu;
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.simm = simm16;
      break;

    case 58U: {  // DS-form: ld / ldu / lwa
      const std::uint32_t ds_xo = raw & 0x3U;
      if (ds_xo == 0U) {
        out.opcode = PpcOpcode::kLd;
      } else if (ds_xo == 1U) {
        out.opcode = PpcOpcode::kLdu;
      } else if (ds_xo == 2U) {
        out.opcode = PpcOpcode::kLwa;
      } else {
        break;
      }
      out.rd = reg_d_or_s;
      out.ra = reg_a;
      out.simm = static_cast<std::int32_t>(SignExtend<16>(raw & 0xFFFCU));
      break;
    }

    case 59U:
      DecodePrimary59(raw, out);
      break;

    case 62U: {  // DS-form: std / stdu
      const std::uint32_t ds_xo = raw & 0x3U;
      if (ds_xo == 0U) {
        out.opcode = PpcOpcode::kStd;
      } else if (ds_xo == 1U) {
        out.opcode = PpcOpcode::kStdu;
      } else {
        break;
      }
      out.rs = reg_d_or_s;
      out.ra = reg_a;
      out.simm = static_cast<std::int32_t>(SignExtend<16>(raw & 0xFFFCU));
      break;
    }

    case 63U:
      DecodePrimary63(raw, out);
      break;

    default:
      break;
  }

  return out;
}

}  // namespace xello::cpu::ppc
