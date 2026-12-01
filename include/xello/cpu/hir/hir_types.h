// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace xello::cpu::hir {

// Typed SSA value categories shared across guest frontends and host backends.
enum class TypeName : std::uint8_t {
  kVoid = 0,
  kInt8 = 1,
  kInt16 = 2,
  kInt32 = 3,
  kInt64 = 4,
  kFloat32 = 5,
  kFloat64 = 6,
  kVec128 = 7,
};

[[nodiscard]] constexpr std::string_view TypeNameString(TypeName type) noexcept {
  switch (type) {
    case TypeName::kVoid:
      return "void";
    case TypeName::kInt8:
      return "i8";
    case TypeName::kInt16:
      return "i16";
    case TypeName::kInt32:
      return "i32";
    case TypeName::kInt64:
      return "i64";
    case TypeName::kFloat32:
      return "f32";
    case TypeName::kFloat64:
      return "f64";
    case TypeName::kVec128:
      return "v128";
  }
  return "invalid";
}

[[nodiscard]] constexpr std::uint32_t TypeBitSize(TypeName type) noexcept {
  switch (type) {
    case TypeName::kVoid:
      return 0U;
    case TypeName::kInt8:
      return 8U;
    case TypeName::kInt16:
      return 16U;
    case TypeName::kInt32:
    case TypeName::kFloat32:
      return 32U;
    case TypeName::kInt64:
    case TypeName::kFloat64:
      return 64U;
    case TypeName::kVec128:
      return 128U;
  }
  return 0U;
}

[[nodiscard]] constexpr std::uint32_t TypeByteSize(TypeName type) noexcept {
  return TypeBitSize(type) / 8U;
}

[[nodiscard]] constexpr bool IsIntegerType(TypeName type) noexcept {
  return type == TypeName::kInt8 || type == TypeName::kInt16 || type == TypeName::kInt32 ||
         type == TypeName::kInt64;
}

[[nodiscard]] constexpr bool IsFloatType(TypeName type) noexcept {
  return type == TypeName::kFloat32 || type == TypeName::kFloat64;
}

[[nodiscard]] constexpr bool IsVectorType(TypeName type) noexcept {
  return type == TypeName::kVec128;
}

[[nodiscard]] constexpr bool IsScalarType(TypeName type) noexcept {
  return IsIntegerType(type) || IsFloatType(type);
}

// 16-byte aligned 128-bit SIMD constant / value representation (UB-free std::bit_cast accessors).
struct alignas(16) Vec128 {
  std::array<std::uint8_t, 16> bytes{};

  [[nodiscard]] static constexpr Vec128 Zero() noexcept { return Vec128{}; }

  [[nodiscard]] static constexpr Vec128 FromBytes(std::array<std::uint8_t, 16> raw) noexcept {
    Vec128 v;
    v.bytes = raw;
    return v;
  }

  [[nodiscard]] static constexpr Vec128 FromU64(std::uint64_t lo, std::uint64_t hi) noexcept {
    Vec128 v;
    v.bytes = std::bit_cast<std::array<std::uint8_t, 16>>(std::array<std::uint64_t, 2>{lo, hi});
    return v;
  }

  [[nodiscard]] static constexpr Vec128 FromU32(std::uint32_t x, std::uint32_t y, std::uint32_t z,
                                                std::uint32_t w) noexcept {
    Vec128 v;
    v.bytes = std::bit_cast<std::array<std::uint8_t, 16>>(std::array<std::uint32_t, 4>{x, y, z, w});
    return v;
  }

  [[nodiscard]] static constexpr Vec128 FromF32(float x, float y, float z, float w) noexcept {
    Vec128 v;
    v.bytes = std::bit_cast<std::array<std::uint8_t, 16>>(std::array<float, 4>{x, y, z, w});
    return v;
  }

  [[nodiscard]] static constexpr Vec128 SplatU8(std::uint8_t val) noexcept {
    Vec128 v;
    v.bytes.fill(val);
    return v;
  }

  [[nodiscard]] static constexpr Vec128 SplatU32(std::uint32_t val) noexcept {
    return FromU32(val, val, val, val);
  }

  [[nodiscard]] static constexpr Vec128 SplatF32(float val) noexcept {
    return FromF32(val, val, val, val);
  }

  [[nodiscard]] constexpr std::array<std::uint8_t, 16> AsU8() const noexcept { return bytes; }

  [[nodiscard]] constexpr std::array<std::int8_t, 16> AsI8() const noexcept {
    return std::bit_cast<std::array<std::int8_t, 16>>(bytes);
  }

  [[nodiscard]] constexpr std::array<std::uint16_t, 8> AsU16() const noexcept {
    return std::bit_cast<std::array<std::uint16_t, 8>>(bytes);
  }

  [[nodiscard]] constexpr std::array<std::int16_t, 8> AsI16() const noexcept {
    return std::bit_cast<std::array<std::int16_t, 8>>(bytes);
  }

  [[nodiscard]] constexpr std::array<std::uint32_t, 4> AsU32() const noexcept {
    return std::bit_cast<std::array<std::uint32_t, 4>>(bytes);
  }

  [[nodiscard]] constexpr std::array<std::int32_t, 4> AsI32() const noexcept {
    return std::bit_cast<std::array<std::int32_t, 4>>(bytes);
  }

  [[nodiscard]] constexpr std::array<std::uint64_t, 2> AsU64() const noexcept {
    return std::bit_cast<std::array<std::uint64_t, 2>>(bytes);
  }

  [[nodiscard]] constexpr std::array<std::int64_t, 2> AsI64() const noexcept {
    return std::bit_cast<std::array<std::int64_t, 2>>(bytes);
  }

  [[nodiscard]] constexpr std::array<float, 4> AsF32() const noexcept {
    return std::bit_cast<std::array<float, 4>>(bytes);
  }

  [[nodiscard]] constexpr std::array<double, 2> AsF64() const noexcept {
    return std::bit_cast<std::array<double, 2>>(bytes);
  }

  [[nodiscard]] constexpr bool IsZero() const noexcept {
    const auto u = AsU64();
    return u[0] == 0ULL && u[1] == 0ULL;
  }

  [[nodiscard]] constexpr bool IsAllOnes() const noexcept {
    const auto u = AsU64();
    return u[0] == ~0ULL && u[1] == ~0ULL;
  }

  friend constexpr bool operator==(const Vec128& lhs, const Vec128& rhs) noexcept = default;
};

static_assert(sizeof(Vec128) == 16U);
static_assert(alignof(Vec128) == 16U);
static_assert(std::is_trivially_copyable_v<Vec128>);

// Floating-point rounding modes for kConvert and kRound.
enum class RoundingMode : std::uint8_t {
  kToNearest = 0,  // Round to nearest, ties to even
  kToZero = 1,     // Truncate toward zero
  kToPosInf = 2,   // Ceiling (+infinity)
  kToNegInf = 3,   // Floor (-infinity)
  kDynamic = 4,    // Use active guest/host FPSCR rounding mode
};

[[nodiscard]] constexpr std::string_view RoundingModeName(RoundingMode mode) noexcept {
  switch (mode) {
    case RoundingMode::kToNearest:
      return "rn";
    case RoundingMode::kToZero:
      return "rz";
    case RoundingMode::kToPosInf:
      return "rp";
    case RoundingMode::kToNegInf:
      return "rm";
    case RoundingMode::kDynamic:
      return "dyn";
  }
  return "rn";
}

// Bitmask flags for kConvert (supports PPC saturating float-to-int lowering via FEAT_FRINTTS).
enum class ConvertFlags : std::uint8_t {
  kNone = 0U,
  kUnsigned = 1U << 0U,
  kSaturate = 1U << 1U,
  kSaturateUnsigned = (1U << 0U) | (1U << 1U),
};

[[nodiscard]] constexpr ConvertFlags operator|(ConvertFlags lhs, ConvertFlags rhs) noexcept {
  return static_cast<ConvertFlags>(static_cast<std::uint8_t>(lhs) | static_cast<std::uint8_t>(rhs));
}

[[nodiscard]] constexpr ConvertFlags operator&(ConvertFlags lhs, ConvertFlags rhs) noexcept {
  return static_cast<ConvertFlags>(static_cast<std::uint8_t>(lhs) & static_cast<std::uint8_t>(rhs));
}

[[nodiscard]] constexpr bool HasConvertFlag(ConvertFlags flags, ConvertFlags test) noexcept {
  return (static_cast<std::uint8_t>(flags) & static_cast<std::uint8_t>(test)) != 0U;
}

// Packing/unpacking of kConvert flags into HIRInstr::flags (uint16_t):
//   bits [0..3]: RoundingMode
//   bits [4..7]: ConvertFlags
[[nodiscard]] constexpr std::uint16_t PackConvertFlags(RoundingMode mode,
                                                       ConvertFlags flags) noexcept {
  return static_cast<std::uint16_t>((static_cast<std::uint16_t>(mode) & 0x0FU) |
                                    ((static_cast<std::uint16_t>(flags) & 0x0FU) << 4U));
}

[[nodiscard]] constexpr RoundingMode UnpackConvertRounding(std::uint16_t raw_flags) noexcept {
  return static_cast<RoundingMode>(raw_flags & 0x0FU);
}

[[nodiscard]] constexpr ConvertFlags UnpackConvertFlags(std::uint16_t raw_flags) noexcept {
  return static_cast<ConvertFlags>((raw_flags >> 4U) & 0x0FU);
}

// Bitfield descriptor packed into Operand::imm_u64 for kBitfieldExtract / kBitfieldInsert:
//   bits [0..7]  : src_lsb (0..W-1, LSB-0 starting bit in src)
//   bits [8..15] : dst_lsb (0..W-1, LSB-0 starting bit in dest)
//   bits [16..23]: width   (1..W, number of contiguous bits)
// Invariant (validated by HIRValidator):
//   type in {kInt32, kInt64} with W = TypeBitSize(type),
//   1 <= width <= W, src_lsb + width <= W, dst_lsb + width <= W,
//   and (src_lsb == 0 || dst_lsb == 0) (1-to-1 single-instruction ARM64 UBFM / BFM).
struct BitfieldImm {
  std::uint8_t src_lsb = 0U;
  std::uint8_t dst_lsb = 0U;
  std::uint8_t width = 1U;
};

[[nodiscard]] constexpr std::uint64_t PackBitfieldImm(std::uint8_t src_lsb, std::uint8_t dst_lsb,
                                                      std::uint8_t width) noexcept {
  return static_cast<std::uint64_t>(src_lsb) | (static_cast<std::uint64_t>(dst_lsb) << 8U) |
         (static_cast<std::uint64_t>(width) << 16U);
}

[[nodiscard]] constexpr BitfieldImm UnpackBitfieldImm(std::uint64_t packed) noexcept {
  return BitfieldImm{
      .src_lsb = static_cast<std::uint8_t>(packed & 0xFFU),
      .dst_lsb = static_cast<std::uint8_t>((packed >> 8U) & 0xFFU),
      .width = static_cast<std::uint8_t>((packed >> 16U) & 0xFFU),
  };
}

// Arithmetic signedness/saturation flags for scalar kMulHi / kDiv and vector ops.
enum class ArithFlags : std::uint8_t {
  kNone = 0U,
  kUnsigned = 1U << 0U,
  kSaturate = 1U << 1U,
  kRecordCr6 = 1U << 2U,  // Vector compare sets CR6 all/none predicate summary
};

[[nodiscard]] constexpr ArithFlags operator|(ArithFlags lhs, ArithFlags rhs) noexcept {
  return static_cast<ArithFlags>(static_cast<std::uint8_t>(lhs) | static_cast<std::uint8_t>(rhs));
}

[[nodiscard]] constexpr bool HasArithFlag(ArithFlags flags, ArithFlags test) noexcept {
  return (static_cast<std::uint8_t>(flags) & static_cast<std::uint8_t>(test)) != 0U;
}

// Element lane types for 128-bit SIMD operations.
enum class VecLaneType : std::uint8_t {
  kInt8 = 0,
  kInt16 = 1,
  kInt32 = 2,
  kInt64 = 3,
  kUint8 = 4,
  kUint16 = 5,
  kUint32 = 6,
  kUint64 = 7,
  kFloat32 = 8,
  kFloat64 = 9,
};

[[nodiscard]] constexpr std::string_view VecLaneTypeName(VecLaneType lane) noexcept {
  switch (lane) {
    case VecLaneType::kInt8:
      return "i8";
    case VecLaneType::kInt16:
      return "i16";
    case VecLaneType::kInt32:
      return "i32";
    case VecLaneType::kInt64:
      return "i64";
    case VecLaneType::kUint8:
      return "u8";
    case VecLaneType::kUint16:
      return "u16";
    case VecLaneType::kUint32:
      return "u32";
    case VecLaneType::kUint64:
      return "u64";
    case VecLaneType::kFloat32:
      return "f32";
    case VecLaneType::kFloat64:
      return "f64";
  }
  return "i32";
}

[[nodiscard]] constexpr std::uint32_t VecLaneCount(VecLaneType lane) noexcept {
  switch (lane) {
    case VecLaneType::kInt8:
    case VecLaneType::kUint8:
      return 16U;
    case VecLaneType::kInt16:
    case VecLaneType::kUint16:
      return 8U;
    case VecLaneType::kInt32:
    case VecLaneType::kUint32:
    case VecLaneType::kFloat32:
      return 4U;
    case VecLaneType::kInt64:
    case VecLaneType::kUint64:
    case VecLaneType::kFloat64:
      return 2U;
  }
  return 4U;
}

[[nodiscard]] constexpr TypeName VecLaneScalarType(VecLaneType lane) noexcept {
  switch (lane) {
    case VecLaneType::kInt8:
    case VecLaneType::kUint8:
      return TypeName::kInt8;
    case VecLaneType::kInt16:
    case VecLaneType::kUint16:
      return TypeName::kInt16;
    case VecLaneType::kInt32:
    case VecLaneType::kUint32:
      return TypeName::kInt32;
    case VecLaneType::kInt64:
    case VecLaneType::kUint64:
      return TypeName::kInt64;
    case VecLaneType::kFloat32:
      return TypeName::kFloat32;
    case VecLaneType::kFloat64:
      return TypeName::kFloat64;
  }
  return TypeName::kInt32;
}

// Shift granularity for kVecShiftLeft / kVecShiftRight / kVecShiftArithRight.
enum class VecShiftMode : std::uint8_t {
  kPerLane = 0,  // Shift each element lane independently
  kByte128 = 1,  // 128-bit octet shift (vslo / vsro / vsldoi)
  kBit128 = 2,   // 128-bit bit shift (vsl / vsr)
};

// Pack vector flags into HIRInstr::flags (uint16_t):
//   bits [0..3]: VecLaneType
//   bits [4..7]: ArithFlags
//   bits [8..9]: VecShiftMode (or shift immediate for VecConvertI2F/F2I in bits [8..13])
[[nodiscard]] constexpr std::uint16_t PackVecFlags(
    VecLaneType lane, ArithFlags arith = ArithFlags::kNone,
    VecShiftMode shift_mode = VecShiftMode::kPerLane) noexcept {
  return static_cast<std::uint16_t>((static_cast<std::uint16_t>(lane) & 0x0FU) |
                                    ((static_cast<std::uint16_t>(arith) & 0x0FU) << 4U) |
                                    ((static_cast<std::uint16_t>(shift_mode) & 0x03U) << 8U));
}

[[nodiscard]] constexpr std::uint16_t PackVecConvertFlags(ArithFlags arith,
                                                          std::uint8_t fixed_point_shift) noexcept {
  return static_cast<std::uint16_t>(
      ((static_cast<std::uint16_t>(arith) & 0x0FU) << 4U) |
      ((static_cast<std::uint16_t>(fixed_point_shift) & 0x3FU) << 8U));
}

[[nodiscard]] constexpr VecLaneType UnpackVecLaneType(std::uint16_t raw_flags) noexcept {
  return static_cast<VecLaneType>(raw_flags & 0x0FU);
}

[[nodiscard]] constexpr ArithFlags UnpackVecArithFlags(std::uint16_t raw_flags) noexcept {
  return static_cast<ArithFlags>((raw_flags >> 4U) & 0x0FU);
}

[[nodiscard]] constexpr VecShiftMode UnpackVecShiftMode(std::uint16_t raw_flags) noexcept {
  return static_cast<VecShiftMode>((raw_flags >> 8U) & 0x03U);
}

[[nodiscard]] constexpr std::uint8_t UnpackVecConvertShift(std::uint16_t raw_flags) noexcept {
  return static_cast<std::uint8_t>((raw_flags >> 8U) & 0x3FU);
}

// Vector pack/unpack formats including Xbox 360 VMX128 D3D vertex formats.
enum class PackType : std::uint8_t {
  kD3dColor = 0,         // D3DCOLOR (4x unorm8 ARGB)
  kFloat16_2 = 1,        // FLOAT16_2 (2x IEEE fp16)
  kFloat16_4 = 2,        // FLOAT16_4 (4x IEEE fp16)
  kUint2101010 = 3,      // UINT_2_10_10_10 (2:10:10:10 unsigned)
  kSint2101010 = 4,      // SINT_2_10_10_10 (2:10:10:10 signed / HENDEC3N)
  kShort2 = 5,           // SHORT_2 (2x int16)
  kShort4 = 6,           // SHORT_4 (4x int16)
  kUShort2 = 7,          // USHORT_2 (2x uint16)
  kUShort4 = 8,          // USHORT_4 (4x uint16)
  kInt8Saturate = 9,     // 16 -> 8 signed saturate (vpkshss)
  kUint8Saturate = 10,   // 16 -> 8 unsigned saturate (vpkshus)
  kInt16Saturate = 11,   // 32 -> 16 signed saturate (vpkswss)
  kUint16Saturate = 12,  // 32 -> 16 unsigned saturate (vpkswus)
  kUint8Wrap = 13,       // 16 -> 8 low-byte wrap (vpkuhum)
  kUint16Wrap = 14,      // 32 -> 16 low-half wrap (vpkuwum)
  kSbyteHi = 15,         // Unpack high 8 signed bytes -> 8x int16 (vupkhsb)
  kSbyteLo = 16,         // Unpack low 8 signed bytes -> 8x int16 (vupklsb)
  kShortHi = 17,         // Unpack high 4 signed shorts -> 4x int32 (vupkhsh)
  kShortLo = 18,         // Unpack low 4 signed shorts -> 4x int32 (vupklsh)
};

[[nodiscard]] constexpr std::string_view PackTypeName(PackType type) noexcept {
  switch (type) {
    case PackType::kD3dColor:
      return "d3dcolor";
    case PackType::kFloat16_2:
      return "float16_2";
    case PackType::kFloat16_4:
      return "float16_4";
    case PackType::kUint2101010:
      return "uint_2101010";
    case PackType::kSint2101010:
      return "sint_2101010";
    case PackType::kShort2:
      return "short_2";
    case PackType::kShort4:
      return "short_4";
    case PackType::kUShort2:
      return "ushort_2";
    case PackType::kUShort4:
      return "ushort_4";
    case PackType::kInt8Saturate:
      return "i8_sat";
    case PackType::kUint8Saturate:
      return "u8_sat";
    case PackType::kInt16Saturate:
      return "i16_sat";
    case PackType::kUint16Saturate:
      return "u16_sat";
    case PackType::kUint8Wrap:
      return "u8_wrap";
    case PackType::kUint16Wrap:
      return "u16_wrap";
    case PackType::kSbyteHi:
      return "sbyte_hi";
    case PackType::kSbyteLo:
      return "sbyte_lo";
    case PackType::kShortHi:
      return "short_hi";
    case PackType::kShortLo:
      return "short_lo";
  }
  return "unknown";
}

// Memory access flags for kLoad / kStore / kMemsetZero128 / atomics.
enum class MemFlags : std::uint16_t {
  kNone = 0U,
  kBigEndian = 1U << 0U,            // Fused big-endian access (LDR/STR + REV*)
  kKnownVirtualLow = 1U << 1U,      // Proven ea < 0xA0000000 (elides +0x1000 & dirty mark)
  kKnownPhysicalDirect = 1U << 2U,  // Proven 0xA0000000 <= ea < 0xE0000000 (elides +0x1000)
  kVolatile = 1U << 3U,             // MMIO / non-eliminable / ordered
  kUnaligned = 1U << 4U,
};

[[nodiscard]] constexpr MemFlags operator|(MemFlags lhs, MemFlags rhs) noexcept {
  return static_cast<MemFlags>(static_cast<std::uint16_t>(lhs) | static_cast<std::uint16_t>(rhs));
}

[[nodiscard]] constexpr MemFlags operator&(MemFlags lhs, MemFlags rhs) noexcept {
  return static_cast<MemFlags>(static_cast<std::uint16_t>(lhs) & static_cast<std::uint16_t>(rhs));
}

[[nodiscard]] constexpr MemFlags operator^(MemFlags lhs, MemFlags rhs) noexcept {
  return static_cast<MemFlags>(static_cast<std::uint16_t>(lhs) ^ static_cast<std::uint16_t>(rhs));
}

[[nodiscard]] constexpr bool HasMemFlag(MemFlags flags, MemFlags test) noexcept {
  return (static_cast<std::uint16_t>(flags) & static_cast<std::uint16_t>(test)) != 0U;
}

// Memory & instruction synchronization barrier kinds (maps to ARM64 DMB/ISB).
enum class FenceKind : std::uint8_t {
  kFull = 0,         // sync   -> DMB ISH
  kLight = 1,        // lwsync -> DMB ISH / release-acquire
  kDevice = 2,       // eieio  -> DMB ISHST / DMB ISH
  kInstruction = 3,  // isync  -> ISB (+ DMB ISHLD)
};

[[nodiscard]] constexpr std::string_view FenceKindName(FenceKind kind) noexcept {
  switch (kind) {
    case FenceKind::kFull:
      return "full";
    case FenceKind::kLight:
      return "light";
    case FenceKind::kDevice:
      return "device";
    case FenceKind::kInstruction:
      return "instruction";
  }
  return "full";
}

// Branch likelihood hints for kBranchTrue / kBranchFalse.
enum class BranchFlags : std::uint8_t {
  kNone = 0U,
  kLikely = 1U << 0U,
  kUnlikely = 1U << 1U,
};

// Call behavior flags for kCall / kCallIndirect / kCallExtern.
enum class CallFlags : std::uint8_t {
  kNone = 0U,
  kTail = 1U << 0U,
  kNoReturn = 1U << 1U,
};

[[nodiscard]] constexpr CallFlags operator|(CallFlags lhs, CallFlags rhs) noexcept {
  return static_cast<CallFlags>(static_cast<std::uint8_t>(lhs) | static_cast<std::uint8_t>(rhs));
}

[[nodiscard]] constexpr bool HasCallFlag(CallFlags flags, CallFlags test) noexcept {
  return (static_cast<std::uint8_t>(flags) & static_cast<std::uint8_t>(test)) != 0U;
}

// Register allocation classes (generic to host register files, tuned for ARM64 GPR + NEON).
enum class RegClass : std::uint8_t {
  kNone = 0,
  kGpr = 1,
  kVec = 2,
};

inline constexpr std::uint8_t invalid_reg_index = 0xFFU;
inline constexpr std::int32_t invalid_spill_slot = -1;

// Assigned physical register or spill slot written by RegisterAllocationPass.
struct AssignedReg {
  RegClass reg_class = RegClass::kNone;
  std::uint8_t reg_index = invalid_reg_index;
  std::int32_t spill_slot = invalid_spill_slot;

  [[nodiscard]] constexpr bool IsAllocated() const noexcept {
    return reg_class != RegClass::kNone && reg_index != invalid_reg_index;
  }

  [[nodiscard]] constexpr bool IsSpilled() const noexcept { return spill_slot >= 0; }

  [[nodiscard]] constexpr bool IsValid() const noexcept { return IsAllocated() || IsSpilled(); }

  friend constexpr bool operator==(const AssignedReg& lhs,
                                   const AssignedReg& rhs) noexcept = default;
};

}  // namespace xello::cpu::hir
