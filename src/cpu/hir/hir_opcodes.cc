// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/hir/hir_opcodes.h"

#include <array>
#include <cstddef>

namespace xello::cpu::hir {

namespace {

using OF = OpcodeFlags;
using OK = OperandKind;

consteval OpcodeInfo MakeOp(Opcode op, std::string_view name, OpcodeFlags flags, OperandKind src1,
                            OperandKind src2, OperandKind src3) noexcept {
  return OpcodeInfo{
      .opcode = op,
      .name = name,
      .flags = flags,
      .src1 = src1,
      .src2 = src2,
      .src3 = src3,
  };
}

constexpr std::array<OpcodeInfo, opcode_count> k_opcode_table = {
    // Constants & conversions
    MakeOp(Opcode::kComment, "comment", OF::kHasSideEffects, OK::kString, OK::kNone, OK::kNone),
    MakeOp(Opcode::kNop, "nop", OF::kNone, OK::kNone, OK::kNone, OK::kNone),
    MakeOp(Opcode::kAssign, "assign", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kCast, "cast", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kZeroExtend, "zero_extend", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kSignExtend, "sign_extend", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kTruncate, "truncate", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kConvert, "convert", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kRound, "round", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kByteSwap, "byte_swap", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),

    // Integer ALU & Bit ops
    MakeOp(Opcode::kAdd, "add", OF::kHasDest | OF::kIsCommutative, OK::kValue, OK::kValue,
           OK::kNone),
    MakeOp(Opcode::kAddWithCarry, "add_carry", OF::kHasDest, OK::kValue, OK::kValue, OK::kValue),
    MakeOp(Opcode::kSub, "sub", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kMul, "mul", OF::kHasDest | OF::kIsCommutative, OK::kValue, OK::kValue,
           OK::kNone),
    MakeOp(Opcode::kMulHi, "mul_hi", OF::kHasDest | OF::kIsCommutative, OK::kValue, OK::kValue,
           OK::kNone),
    MakeOp(Opcode::kDiv, "div", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kNeg, "neg", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kAbs, "abs", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kAnd, "and", OF::kHasDest | OF::kIsCommutative, OK::kValue, OK::kValue,
           OK::kNone),
    MakeOp(Opcode::kOr, "or", OF::kHasDest | OF::kIsCommutative, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kXor, "xor", OF::kHasDest | OF::kIsCommutative, OK::kValue, OK::kValue,
           OK::kNone),
    MakeOp(Opcode::kNot, "not", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kShl, "shl", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kShr, "shr", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kSha, "sha", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kRotateLeft, "rotl", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kCountLeadingZeros, "clz", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kPopCount, "popcnt", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kSelect, "select", OF::kHasDest, OK::kValue, OK::kValue, OK::kValue),
    MakeOp(Opcode::kCompareEq, "cmp_eq", OF::kHasDest | OF::kIsCommutative, OK::kValue, OK::kValue,
           OK::kNone),
    MakeOp(Opcode::kCompareNe, "cmp_ne", OF::kHasDest | OF::kIsCommutative, OK::kValue, OK::kValue,
           OK::kNone),
    MakeOp(Opcode::kCompareSlt, "cmp_slt", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kCompareSle, "cmp_sle", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kCompareSgt, "cmp_sgt", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kCompareSge, "cmp_sge", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kCompareUlt, "cmp_ult", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kCompareUle, "cmp_ule", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kCompareUgt, "cmp_ugt", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kCompareUge, "cmp_uge", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kDidCarry, "did_carry", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kDidSaturate, "did_saturate", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kExtractBit, "extract_bit", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kSetBit, "set_bit", OF::kHasDest, OK::kValue, OK::kValue, OK::kValue),
    MakeOp(Opcode::kBitfieldExtract, "bf_extract", OF::kHasDest, OK::kValue, OK::kImmediate,
           OK::kNone),
    MakeOp(Opcode::kBitfieldInsert, "bf_insert", OF::kHasDest, OK::kValue, OK::kValue,
           OK::kImmediate),

    // Scalar FPU
    MakeOp(Opcode::kFpAdd, "fp_add", OF::kHasDest | OF::kIsCommutative, OK::kValue, OK::kValue,
           OK::kNone),
    MakeOp(Opcode::kFpSub, "fp_sub", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kFpMul, "fp_mul", OF::kHasDest | OF::kIsCommutative, OK::kValue, OK::kValue,
           OK::kNone),
    MakeOp(Opcode::kFpDiv, "fp_div", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kFpMulAdd, "fp_madd", OF::kHasDest, OK::kValue, OK::kValue, OK::kValue),
    MakeOp(Opcode::kFpMulSub, "fp_msub", OF::kHasDest, OK::kValue, OK::kValue, OK::kValue),
    MakeOp(Opcode::kFpNeg, "fp_neg", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kFpAbs, "fp_abs", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kFpSqrt, "fp_sqrt", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kFpRecip, "fp_recip", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kFpRsqrt, "fp_rsqrt", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kFpMin, "fp_min", OF::kHasDest | OF::kIsCommutative, OK::kValue, OK::kValue,
           OK::kNone),
    MakeOp(Opcode::kFpMax, "fp_max", OF::kHasDest | OF::kIsCommutative, OK::kValue, OK::kValue,
           OK::kNone),
    MakeOp(Opcode::kFpCompareEq, "fp_cmp_eq", OF::kHasDest | OF::kIsCommutative, OK::kValue,
           OK::kValue, OK::kNone),
    MakeOp(Opcode::kFpCompareLt, "fp_cmp_lt", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kFpCompareLe, "fp_cmp_le", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kFpCompareGt, "fp_cmp_gt", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kFpCompareGe, "fp_cmp_ge", OF::kHasDest, OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kFpCompareUnordered, "fp_cmp_unord", OF::kHasDest | OF::kIsCommutative,
           OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kFpSelect, "fp_select", OF::kHasDest, OK::kValue, OK::kValue, OK::kValue),
    MakeOp(Opcode::kFpIsNan, "fp_is_nan", OF::kHasDest, OK::kValue, OK::kNone, OK::kNone),

    // 128-bit SIMD (VMX128 -> NEON)
    MakeOp(Opcode::kVecLoadConst, "vec_load_const", OF::kHasDest | OF::kIsVector, OK::kValue,
           OK::kNone, OK::kNone),
    MakeOp(Opcode::kVecSplat, "vec_splat", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kImmediate,
           OK::kNone),
    MakeOp(Opcode::kVecExtract, "vec_extract", OF::kHasDest | OF::kIsVector, OK::kValue,
           OK::kImmediate, OK::kNone),
    MakeOp(Opcode::kVecInsert, "vec_insert", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kValue,
           OK::kImmediate),
    MakeOp(Opcode::kVecPermute, "vec_permute",
           OF::kHasDest | OF::kIsVector | OF::kPrefersAdjacentSrc12, OK::kValue, OK::kValue,
           OK::kValue),
    MakeOp(Opcode::kVecSwizzle, "vec_swizzle", OF::kHasDest | OF::kIsVector, OK::kValue,
           OK::kImmediate, OK::kNone),
    MakeOp(Opcode::kVecShiftLeft, "vec_shl", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kValue,
           OK::kNone),
    MakeOp(Opcode::kVecShiftRight, "vec_shr", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kValue,
           OK::kNone),
    MakeOp(Opcode::kVecShiftArithRight, "vec_sha", OF::kHasDest | OF::kIsVector, OK::kValue,
           OK::kValue, OK::kNone),
    MakeOp(Opcode::kVecAdd, "vec_add", OF::kHasDest | OF::kIsVector | OF::kIsCommutative,
           OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kVecSub, "vec_sub", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kValue,
           OK::kNone),
    MakeOp(Opcode::kVecMul, "vec_mul", OF::kHasDest | OF::kIsVector | OF::kIsCommutative,
           OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kVecMulAdd, "vec_madd", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kValue,
           OK::kValue),
    MakeOp(Opcode::kVecNeg, "vec_neg", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kNone,
           OK::kNone),
    MakeOp(Opcode::kVecAbs, "vec_abs", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kNone,
           OK::kNone),
    MakeOp(Opcode::kVecMin, "vec_min", OF::kHasDest | OF::kIsVector | OF::kIsCommutative,
           OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kVecMax, "vec_max", OF::kHasDest | OF::kIsVector | OF::kIsCommutative,
           OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kVecAnd, "vec_and", OF::kHasDest | OF::kIsVector | OF::kIsCommutative,
           OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kVecAndNot, "vec_andnot", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kValue,
           OK::kNone),
    MakeOp(Opcode::kVecOr, "vec_or", OF::kHasDest | OF::kIsVector | OF::kIsCommutative, OK::kValue,
           OK::kValue, OK::kNone),
    MakeOp(Opcode::kVecXor, "vec_xor", OF::kHasDest | OF::kIsVector | OF::kIsCommutative,
           OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kVecNot, "vec_not", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kNone,
           OK::kNone),
    MakeOp(Opcode::kVecSelect, "vec_select", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kValue,
           OK::kValue),
    MakeOp(Opcode::kVecCompareEq, "vec_cmp_eq", OF::kHasDest | OF::kIsVector | OF::kIsCommutative,
           OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kVecCompareGt, "vec_cmp_gt", OF::kHasDest | OF::kIsVector, OK::kValue,
           OK::kValue, OK::kNone),
    MakeOp(Opcode::kVecCompareGe, "vec_cmp_ge", OF::kHasDest | OF::kIsVector, OK::kValue,
           OK::kValue, OK::kNone),
    MakeOp(Opcode::kVecCompareCr6, "vec_cmp_cr6", OF::kHasDest | OF::kIsVector, OK::kValue,
           OK::kNone, OK::kNone),
    MakeOp(Opcode::kVecDotProduct3, "vec_dot3", OF::kHasDest | OF::kIsVector | OF::kIsCommutative,
           OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kVecDotProduct4, "vec_dot4", OF::kHasDest | OF::kIsVector | OF::kIsCommutative,
           OK::kValue, OK::kValue, OK::kNone),
    MakeOp(Opcode::kVecFloor, "vec_floor", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kNone,
           OK::kNone),
    MakeOp(Opcode::kVecCeil, "vec_ceil", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kNone,
           OK::kNone),
    MakeOp(Opcode::kVecTrunc, "vec_trunc", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kNone,
           OK::kNone),
    MakeOp(Opcode::kVecRound, "vec_round", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kNone,
           OK::kNone),
    MakeOp(Opcode::kVecRecip, "vec_recip", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kNone,
           OK::kNone),
    MakeOp(Opcode::kVecRsqrt, "vec_rsqrt", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kNone,
           OK::kNone),
    MakeOp(Opcode::kVecLog2, "vec_log2", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kNone,
           OK::kNone),
    MakeOp(Opcode::kVecExp2, "vec_exp2", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kNone,
           OK::kNone),
    MakeOp(Opcode::kVecConvertI2F, "vec_cvt_i2f", OF::kHasDest | OF::kIsVector, OK::kValue,
           OK::kNone, OK::kNone),
    MakeOp(Opcode::kVecConvertF2I, "vec_cvt_f2i", OF::kHasDest | OF::kIsVector, OK::kValue,
           OK::kNone, OK::kNone),
    MakeOp(Opcode::kVecPack, "vec_pack", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kValue,
           OK::kNone),
    MakeOp(Opcode::kVecUnpack, "vec_unpack", OF::kHasDest | OF::kIsVector, OK::kValue, OK::kNone,
           OK::kNone),

    // Context, Guest Memory & Synchronization
    MakeOp(Opcode::kLoadContext, "load_context", OF::kHasDest | OF::kIsContext, OK::kOffset,
           OK::kNone, OK::kNone),
    MakeOp(Opcode::kStoreContext, "store_context", OF::kHasSideEffects | OF::kIsContext,
           OK::kOffset, OK::kValue, OK::kNone),
    MakeOp(Opcode::kLoad, "load", OF::kHasDest | OF::kIsMemory, OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kStore, "store", OF::kHasSideEffects | OF::kIsMemory, OK::kValue, OK::kValue,
           OK::kNone),
    MakeOp(Opcode::kMemsetZero128, "memset_zero_128", OF::kHasSideEffects | OF::kIsMemory,
           OK::kValue, OK::kNone, OK::kNone),
    MakeOp(Opcode::kLoadAcquireReserve, "load_acq_reserve",
           OF::kHasDest | OF::kHasSideEffects | OF::kIsMemory | OF::kIsAtomic, OK::kValue,
           OK::kNone, OK::kNone),
    MakeOp(Opcode::kStoreReleaseConditional, "store_rel_cond",
           OF::kHasDest | OF::kHasSideEffects | OF::kIsMemory | OF::kIsAtomic, OK::kValue,
           OK::kValue, OK::kNone),
    MakeOp(Opcode::kAtomicCompareExchange, "atomic_cmpxchg",
           OF::kHasDest | OF::kHasSideEffects | OF::kIsMemory | OF::kIsAtomic, OK::kValue,
           OK::kValue, OK::kValue),
    MakeOp(Opcode::kAtomicAdd, "atomic_add",
           OF::kHasDest | OF::kHasSideEffects | OF::kIsMemory | OF::kIsAtomic, OK::kValue,
           OK::kValue, OK::kNone),
    MakeOp(Opcode::kAtomicExchange, "atomic_xchg",
           OF::kHasDest | OF::kHasSideEffects | OF::kIsMemory | OF::kIsAtomic, OK::kValue,
           OK::kValue, OK::kNone),
    MakeOp(Opcode::kAtomicOr, "atomic_or",
           OF::kHasDest | OF::kHasSideEffects | OF::kIsMemory | OF::kIsAtomic, OK::kValue,
           OK::kValue, OK::kNone),
    MakeOp(Opcode::kAtomicAnd, "atomic_and",
           OF::kHasDest | OF::kHasSideEffects | OF::kIsMemory | OF::kIsAtomic, OK::kValue,
           OK::kValue, OK::kNone),
    MakeOp(Opcode::kAtomicXor, "atomic_xor",
           OF::kHasDest | OF::kHasSideEffects | OF::kIsMemory | OF::kIsAtomic, OK::kValue,
           OK::kValue, OK::kNone),
    MakeOp(Opcode::kFence, "fence", OF::kHasSideEffects | OF::kIsAtomic, OK::kNone, OK::kNone,
           OK::kNone),
    MakeOp(Opcode::kLoadClock, "load_clock", OF::kHasDest | OF::kHasSideEffects, OK::kNone,
           OK::kNone, OK::kNone),

    // Control Flow
    MakeOp(Opcode::kBranch, "br", OF::kHasSideEffects | OF::kIsTerminator | OF::kIsBranch,
           OK::kLabel, OK::kNone, OK::kNone),
    MakeOp(Opcode::kBranchTrue, "br_true", OF::kHasSideEffects | OF::kIsTerminator | OF::kIsBranch,
           OK::kValue, OK::kLabel, OK::kNone),
    MakeOp(Opcode::kBranchFalse, "br_false",
           OF::kHasSideEffects | OF::kIsTerminator | OF::kIsBranch, OK::kValue, OK::kLabel,
           OK::kNone),
    MakeOp(Opcode::kCall, "call", OF::kHasSideEffects | OF::kIsCall, OK::kSymbol, OK::kNone,
           OK::kNone),
    MakeOp(Opcode::kCallIndirect, "call_indirect", OF::kHasSideEffects | OF::kIsCall, OK::kValue,
           OK::kNone, OK::kNone),
    MakeOp(Opcode::kCallExtern, "call_extern", OF::kHasSideEffects | OF::kIsCall, OK::kSymbol,
           OK::kNone, OK::kNone),
    MakeOp(Opcode::kReturn, "return", OF::kHasSideEffects | OF::kIsTerminator, OK::kNone, OK::kNone,
           OK::kNone),
    MakeOp(Opcode::kLocalUnwindTarget, "local_unwind_target", OF::kHasSideEffects, OK::kOffset,
           OK::kNone, OK::kNone),
    MakeOp(Opcode::kLocalUnwindDispatch, "local_unwind_dispatch",
           OF::kHasSideEffects | OF::kIsTerminator, OK::kNone, OK::kNone, OK::kNone),
    MakeOp(Opcode::kTrap, "trap", OF::kHasSideEffects | OF::kIsTerminator, OK::kImmediate,
           OK::kNone, OK::kNone),
    MakeOp(Opcode::kDebugBreak, "debug_break", OF::kHasSideEffects, OK::kNone, OK::kNone,
           OK::kNone),
};

consteval bool VerifyOpcodeTableOrder() {
  for (std::size_t i = 0U; i < opcode_count; ++i) {
    if (static_cast<std::size_t>(k_opcode_table[i].opcode) != i) {
      return false;
    }
  }
  return true;
}

static_assert(VerifyOpcodeTableOrder(), "Opcode table index mismatch with Opcode enum.");

}  // namespace

const OpcodeInfo& GetOpcodeInfo(Opcode opcode) noexcept {
  const auto index = static_cast<std::size_t>(opcode);
  if (index >= opcode_count) {
    return k_opcode_table[static_cast<std::size_t>(Opcode::kNop)];
  }
  return k_opcode_table[index];
}

std::string_view OpcodeName(Opcode opcode) noexcept {
  return GetOpcodeInfo(opcode).name;
}

}  // namespace xello::cpu::hir
