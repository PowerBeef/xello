// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstdint>
#include <string_view>

namespace xello::cpu::hir {

// Platform-agnostic SSA HIR opcodes designed for both PPC64/VMX128 lowering
// and Apple Silicon ARM64/NEON code generation.
enum class Opcode : std::uint16_t {
  // Constants & conversions
  kComment = 0,
  kNop,
  kAssign,
  kCast,
  kZeroExtend,
  kSignExtend,
  kTruncate,
  kConvert,
  kRound,
  kByteSwap,

  // Integer ALU & Bit ops
  kAdd,
  kAddWithCarry,
  kSub,
  kMul,
  kMulHi,
  kDiv,
  kNeg,
  kAbs,
  kAnd,
  kOr,
  kXor,
  kNot,
  kShl,
  kShr,
  kSha,
  kRotateLeft,
  kCountLeadingZeros,
  kPopCount,
  kSelect,
  kCompareEq,
  kCompareNe,
  kCompareSlt,
  kCompareSle,
  kCompareSgt,
  kCompareSge,
  kCompareUlt,
  kCompareUle,
  kCompareUgt,
  kCompareUge,
  kDidCarry,
  kDidSaturate,
  kExtractBit,
  kSetBit,
  kBitfieldExtract,
  kBitfieldInsert,

  // Scalar FPU
  kFpAdd,
  kFpSub,
  kFpMul,
  kFpDiv,
  kFpMulAdd,
  kFpMulSub,
  kFpNeg,
  kFpAbs,
  kFpSqrt,
  kFpRecip,
  kFpRsqrt,
  kFpMin,
  kFpMax,
  kFpCompareEq,
  kFpCompareLt,
  kFpCompareLe,
  kFpCompareGt,
  kFpCompareGe,
  kFpCompareUnordered,
  kFpSelect,
  kFpIsNan,

  // 128-bit SIMD (VMX128 -> NEON)
  kVecLoadConst,
  kVecSplat,
  kVecExtract,
  kVecInsert,
  kVecPermute,
  kVecSwizzle,
  kVecShiftLeft,
  kVecShiftRight,
  kVecShiftArithRight,
  kVecAdd,
  kVecSub,
  kVecMul,
  kVecMulAdd,
  kVecNeg,
  kVecAbs,
  kVecMin,
  kVecMax,
  kVecAnd,
  kVecAndNot,
  kVecOr,
  kVecXor,
  kVecNot,
  kVecSelect,
  kVecCompareEq,
  kVecCompareGt,
  kVecCompareGe,
  kVecCompareCr6,
  kVecDotProduct3,
  kVecDotProduct4,
  kVecFloor,
  kVecCeil,
  kVecTrunc,
  kVecRound,
  kVecRecip,
  kVecRsqrt,
  kVecLog2,
  kVecExp2,
  kVecConvertI2F,
  kVecConvertF2I,
  kVecPack,
  kVecUnpack,

  // Context, Guest Memory & Synchronization
  kLoadContext,
  kStoreContext,
  kLoad,
  kStore,
  kMemsetZero128,
  kLoadAcquireReserve,
  kStoreReleaseConditional,
  kAtomicCompareExchange,
  kAtomicAdd,
  kAtomicExchange,
  kAtomicOr,
  kAtomicAnd,
  kAtomicXor,
  kFence,
  kLoadClock,

  // Control Flow
  kBranch,
  kBranchTrue,
  kBranchFalse,
  kCall,
  kCallIndirect,
  kCallExtern,
  kReturn,
  kLocalUnwindTarget,
  kLocalUnwindDispatch,
  kTrap,
  kDebugBreak,

  kCount,
};

inline constexpr std::size_t opcode_count = static_cast<std::size_t>(Opcode::kCount);

enum class OperandKind : std::uint8_t {
  kNone = 0,
  kValue = 1,
  kOffset = 2,
  kLabel = 3,
  kImmediate = 4,
  kSymbol = 5,
  kString = 6,
};

enum class OpcodeFlags : std::uint16_t {
  kNone = 0U,
  kHasDest = 1U << 0U,
  kHasSideEffects = 1U << 1U,
  kIsTerminator = 1U << 2U,
  kIsBranch = 1U << 3U,
  kIsCall = 1U << 4U,
  kIsMemory = 1U << 5U,
  kIsAtomic = 1U << 6U,
  kIsContext = 1U << 7U,
  kIsCommutative = 1U << 8U,
  kIsVector = 1U << 9U,
  kPrefersAdjacentSrc12 = 1U << 10U,  // NEON TBL {vN, vN+1} adjacency hint
};

[[nodiscard]] constexpr OpcodeFlags operator|(OpcodeFlags lhs, OpcodeFlags rhs) noexcept {
  return static_cast<OpcodeFlags>(static_cast<std::uint16_t>(lhs) |
                                  static_cast<std::uint16_t>(rhs));
}

[[nodiscard]] constexpr bool HasOpcodeFlag(OpcodeFlags flags, OpcodeFlags test) noexcept {
  return (static_cast<std::uint16_t>(flags) & static_cast<std::uint16_t>(test)) != 0U;
}

struct OpcodeInfo {
  Opcode opcode = Opcode::kNop;
  std::string_view name;
  OpcodeFlags flags = OpcodeFlags::kNone;
  OperandKind src1 = OperandKind::kNone;
  OperandKind src2 = OperandKind::kNone;
  OperandKind src3 = OperandKind::kNone;

  [[nodiscard]] constexpr bool HasDest() const noexcept {
    return HasOpcodeFlag(flags, OpcodeFlags::kHasDest);
  }
  [[nodiscard]] constexpr bool HasSideEffects() const noexcept {
    return HasOpcodeFlag(flags, OpcodeFlags::kHasSideEffects);
  }
  [[nodiscard]] constexpr bool IsTerminator() const noexcept {
    return HasOpcodeFlag(flags, OpcodeFlags::kIsTerminator);
  }
  [[nodiscard]] constexpr bool IsBranch() const noexcept {
    return HasOpcodeFlag(flags, OpcodeFlags::kIsBranch);
  }
  [[nodiscard]] constexpr bool IsCall() const noexcept {
    return HasOpcodeFlag(flags, OpcodeFlags::kIsCall);
  }
  [[nodiscard]] constexpr bool IsMemory() const noexcept {
    return HasOpcodeFlag(flags, OpcodeFlags::kIsMemory);
  }
  [[nodiscard]] constexpr bool IsAtomic() const noexcept {
    return HasOpcodeFlag(flags, OpcodeFlags::kIsAtomic);
  }
  [[nodiscard]] constexpr bool IsContext() const noexcept {
    return HasOpcodeFlag(flags, OpcodeFlags::kIsContext);
  }
  [[nodiscard]] constexpr bool IsCommutative() const noexcept {
    return HasOpcodeFlag(flags, OpcodeFlags::kIsCommutative);
  }
  [[nodiscard]] constexpr bool IsVector() const noexcept {
    return HasOpcodeFlag(flags, OpcodeFlags::kIsVector);
  }
  [[nodiscard]] constexpr bool PrefersAdjacentSrc12() const noexcept {
    return HasOpcodeFlag(flags, OpcodeFlags::kPrefersAdjacentSrc12);
  }
};

[[nodiscard]] const OpcodeInfo& GetOpcodeInfo(Opcode opcode) noexcept;
[[nodiscard]] std::string_view OpcodeName(Opcode opcode) noexcept;

}  // namespace xello::cpu::hir
