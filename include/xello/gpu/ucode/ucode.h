// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/base/bit_ops.h"

#include <array>
#include <cstdint>
#include <string_view>

namespace xello::gpu::ucode {

// Hardware architectural limits of the ATI Xenos R500 shader processor.
inline constexpr std::uint32_t max_gpr_count = 64U;
inline constexpr std::uint32_t max_float_constants = 256U;
inline constexpr std::uint32_t max_bool_constants = 256U;
inline constexpr std::uint32_t max_loop_constants = 32U;
inline constexpr std::uint32_t max_vertex_fetch_slots = 96U;
inline constexpr std::uint32_t max_texture_fetch_slots = 32U;
inline constexpr std::uint32_t max_interpolators = 16U;
inline constexpr std::uint32_t max_color_targets = 4U;
inline constexpr std::uint32_t max_clause_instructions = 6U;
inline constexpr std::uint32_t max_microcode_slots = 4096U;

// Special Xenos ALU export register indices (valid when export_data == true).
inline constexpr std::uint32_t export_mem_addr = 32U;
inline constexpr std::uint32_t export_mem_data_first = 33U;
inline constexpr std::uint32_t export_mem_data_last = 37U;
inline constexpr std::uint32_t export_depth = 61U;
inline constexpr std::uint32_t export_position = 62U;
inline constexpr std::uint32_t export_point_size = 63U;

// Sentinel IrExportStmt::source_ssa_id values for Xenos export_data constant lanes:
//   - (vector_write_mask == 0 && scalar_write_mask == 0 && scalar_dest_rel == 1) -> 0.0f
//   - (vector_write_mask == 1 && scalar_write_mask == 1)                         -> 1.0f
inline constexpr std::uint32_t export_const_zero_ssa_id = 0xFFFFFFFEU;
inline constexpr std::uint32_t export_const_one_ssa_id = 0xFFFFFFFFU;

enum class ShaderType : std::uint8_t {
  kVertex = 0U,
  kPixel = 1U,
};

enum class Endian : std::uint8_t {
  kNone = 0U,
  k8in16 = 1U,
  k8in32 = 2U,
  k16in32 = 3U,
};

// Xenos CF word 1 bit 11 (address_mode): 0 = ADDRESS_ABSOLUTE, 1 = ADDRESS_RELATIVE.
enum class AddressingMode : std::uint8_t {
  kAbsolute = 0U,
  kRelative = 1U,
};

enum class ControlFlowOpcode : std::uint8_t {
  kNop = 0U,
  kExec = 1U,
  kExecEnd = 2U,
  kCondExec = 3U,
  kCondExecEnd = 4U,
  kCondExecPred = 5U,
  kCondExecPredEnd = 6U,
  kLoopStart = 7U,
  kLoopEnd = 8U,
  kCondCall = 9U,
  kReturn = 10U,
  kCondJmp = 11U,
  kAlloc = 12U,
  kCondExecPredClean = 13U,
  kCondExecPredCleanEnd = 14U,
  kMarkVsFetchDone = 15U,
};

enum class AllocType : std::uint8_t {
  kNone = 0U,
  kPosition = 1U,
  kInterpolators = 2U,
  kMemory = 3U,
};

// 5-bit Vector ALU opcodes (0..29).
enum class AluVectorOpcode : std::uint8_t {
  kAdd = 0U,
  kMul = 1U,
  kMax = 2U,
  kMin = 3U,
  kSeq = 4U,
  kSgt = 5U,
  kSge = 6U,
  kSne = 7U,
  kFrac = 8U,
  kTrunc = 9U,
  kFloor = 10U,
  kMulAdd = 11U,
  kCndEq = 12U,
  kCndGe = 13U,
  kCndGt = 14U,
  kDot4 = 15U,
  kDot3 = 16U,
  kDot2Add = 17U,
  kCube = 18U,
  kMax4 = 19U,
  kPredSetEqPush = 20U,
  kPredSetNePush = 21U,
  kPredSetGtPush = 22U,
  kPredSetGePush = 23U,
  kKillEq = 24U,
  kKillGt = 25U,
  kKillGe = 26U,
  kKillNe = 27U,
  kDst = 28U,
  kMovA = 29U,
};

// 6-bit Scalar ALU opcodes (0..50).
enum class AluScalarOpcode : std::uint8_t {
  kAdds = 0U,
  kAddPrev = 1U,
  kMuls = 2U,
  kMulPrev = 3U,
  kMulPrev2 = 4U,
  kMaxs = 5U,
  kMins = 6U,
  kSeqs = 7U,
  kSgts = 8U,
  kSges = 9U,
  kSnes = 10U,
  kFracs = 11U,
  kTruncs = 12U,
  kFloors = 13U,
  kExpIeee = 14U,
  kLogClamp = 15U,
  kLogIeee = 16U,
  kRecipClamp = 17U,
  kRecipFf = 18U,
  kRecipIeee = 19U,
  kRecipSqClamp = 20U,
  kRecipSqFf = 21U,
  kRecipSqIeee = 22U,
  kMovAs = 23U,
  kMovAFloor = 24U,
  kSubs = 25U,
  kSubPrev = 26U,
  kPredSetEq = 27U,
  kPredSetNe = 28U,
  kPredSetGt = 29U,
  kPredSetGe = 30U,
  kPredSetInv = 31U,
  kPredSetPop = 32U,
  kPredSetClr = 33U,
  kPredSetRestore = 34U,
  kKillEq = 35U,
  kKillGt = 36U,
  kKillGe = 37U,
  kKillNe = 38U,
  kKillOne = 39U,
  kSqrtIeee = 40U,
  kReserved41 = 41U,
  kMulConst0 = 42U,
  kMulConst1 = 43U,
  kAddConst0 = 44U,
  kAddConst1 = 45U,
  kSubConst0 = 46U,
  kSubConst1 = 47U,
  kSin = 48U,
  kCos = 49U,
  kRetainPrev = 50U,
};

// 5-bit Fetch opcodes.
enum class FetchOpcode : std::uint8_t {
  kVertexFetch = 0U,
  kTextureFetch = 1U,
  kGetTextureBorderColorFrac = 16U,
  kGetTextureComputedLod = 17U,
  kGetTextureGradients = 18U,
  kGetTextureWeights = 19U,
  kSetTextureLod = 24U,
  kSetTextureGradientsH = 25U,
  kSetTextureGradientsV = 26U,
};

// 6-bit Xenos R500 Vertex / Data Formats used in vfetch.
enum class VertexFormat : std::uint8_t {
  kUndefined = 0U,
  k8 = 2U,
  k8_8_8_8 = 6U,
  k2_10_10_10 = 7U,
  k8_8 = 10U,
  k10_11_11 = 16U,
  k11_11_10 = 17U,
  k16 = 24U,
  k16_16 = 25U,
  k16_16_16_16 = 26U,
  k16Float = 30U,
  k16_16Float = 31U,
  k16_16_16_16Float = 32U,
  k32 = 33U,
  k32_32 = 34U,
  k32_32_32_32 = 35U,
  k32Float = 36U,
  k32_32Float = 37U,
  k32_32_32_32Float = 38U,
  k32_32_32Float = 57U,
};

enum class TextureDimension : std::uint8_t {
  k1D = 0U,
  k2D = 1U,
  k3D = 2U,
  kCube = 3U,
};

enum class TextureFilter : std::uint8_t {
  kPoint = 0U,
  kLinear = 1U,
  kBaseMap = 2U,
  kUseFetchConst = 3U,
};

enum class AnisoFilter : std::uint8_t {
  kDisabled = 0U,
  kMax1to1 = 1U,
  kMax2to1 = 2U,
  kMax4to1 = 3U,
  kMax8to1 = 4U,
  kMax16to1 = 5U,
  kUseFetchConst = 7U,
};

// Swizzle channel selector (3-bit for fetch dst_swiz; 0..3 for ALU/fetch src_swiz).
enum class SwizzleChannel : std::uint8_t {
  kX = 0U,
  kY = 1U,
  kZ = 2U,
  kW = 3U,
  kZero = 4U,
  kOne = 5U,
  kUnused = 6U,
  kKeep = 7U,
};

enum class AluPredicateSelect : std::uint8_t {
  kNone = 0U,
  kConst = 1U,
  kNotEqual = 2U,  // Execute when !p0
  kEqual = 3U,     // Execute when p0
};

// Xenos ALU word 1 bit 29 (addressing_mode): 0 = loop counter aL, 1 = address register a0.
enum class RelativeRegister : std::uint8_t {
  kLoopAL = 0U,
  kAddressA0 = 1U,
};

// Packed 48-bit Control Flow instruction word.
struct RawControlFlowWord {
  std::uint32_t dword_0 = 0U;
  std::uint16_t dword_1 = 0U;

  [[nodiscard]] constexpr bool operator==(const RawControlFlowWord&) const noexcept = default;
};

// Packed 96-bit microcode instruction slot (either 2x 48-bit CF or 1x ALU/Fetch).
struct RawInstructionSlot {
  std::uint32_t dword_0 = 0U;
  std::uint32_t dword_1 = 0U;
  std::uint32_t dword_2 = 0U;

  [[nodiscard]] constexpr bool operator==(const RawInstructionSlot&) const noexcept = default;
};

// Unpacks two 48-bit Control Flow instructions from a 96-bit slot.
[[nodiscard]] constexpr std::array<RawControlFlowWord, 2U> UnpackControlFlowPair(
    const RawInstructionSlot& slot) noexcept {
  RawControlFlowWord a{};
  a.dword_0 = slot.dword_0;
  a.dword_1 = static_cast<std::uint16_t>(slot.dword_1 & 0xFFFFU);

  RawControlFlowWord b{};
  b.dword_0 = (slot.dword_1 >> 16U) | (slot.dword_2 << 16U);
  b.dword_1 = static_cast<std::uint16_t>(slot.dword_2 >> 16U);

  return {a, b};
}

// Packs two 48-bit Control Flow instructions into a 96-bit slot.
[[nodiscard]] constexpr RawInstructionSlot PackControlFlowPair(
    const RawControlFlowWord& a, const RawControlFlowWord& b) noexcept {
  RawInstructionSlot slot{};
  slot.dword_0 = a.dword_0;
  slot.dword_1 = static_cast<std::uint32_t>(a.dword_1) | ((b.dword_0 & 0xFFFFU) << 16U);
  slot.dword_2 = (b.dword_0 >> 16U) | (static_cast<std::uint32_t>(b.dword_1) << 16U);
  return slot;
}

// Decoded Control Flow instruction (covers all 16 CF opcodes).
struct ControlFlowInstruction {
  ControlFlowOpcode opcode = ControlFlowOpcode::kNop;
  AddressingMode addressing_mode = AddressingMode::kAbsolute;

  // Exec / Loop / Call / Jmp target address (96-bit slot index for Exec; CF index for
  // Loop/Call/Jmp).
  std::uint32_t address = 0U;

  // Exec clause fields.
  std::uint8_t count = 0U;       // Number of instructions in clause (0..6)
  std::uint16_t serialize = 0U;  // 12-bit sequence: 2 bits/instr (bit0=fetch, bit1=serialize)
  std::uint8_t vc = 0U;          // 6-bit vertex cache field
  bool is_yield = false;
  bool is_predicate_clean = false;

  // Condition / predication fields (CondExec*, CondCall, CondJmp, LoopEnd).
  std::uint8_t bool_addr = 0U;    // Boolean constant index (0..255)
  bool condition = false;         // Expected bool/predicate value (0=false, 1=true)
  bool is_predicated = false;     // Uses p0 instead of bool constant
  bool is_unconditional = false;  // Force call/jmp regardless of condition
  bool direction = false;         // Relative jump direction (0=forward, 1=backward)

  // Loop fields (LoopStart, LoopEnd).
  std::uint8_t loop_id = 0U;         // Loop constant index (0..31)
  bool is_repeat = false;            // LoopStart: repeat previous loop count
  bool is_predicated_break = false;  // LoopEnd: break when p0 == condition

  // Alloc fields (Alloc).
  AllocType alloc_type = AllocType::kNone;
  std::uint8_t alloc_size = 0U;  // Encoded size (number of vectors = alloc_size + 1)
  bool is_unserialized = false;  // Alloc no_serial bit
  bool alloc_mode = false;

  [[nodiscard]] constexpr bool IsClauseFetch(std::uint32_t index) const noexcept {
    if (index >= max_clause_instructions) {
      return false;
    }
    return ((static_cast<std::uint32_t>(serialize) >> (index * 2U)) & 0x1U) != 0U;
  }

  [[nodiscard]] constexpr bool IsClauseSerialized(std::uint32_t index) const noexcept {
    if (index >= max_clause_instructions) {
      return false;
    }
    return ((static_cast<std::uint32_t>(serialize) >> ((index * 2U) + 1U)) & 0x1U) != 0U;
  }

  [[nodiscard]] constexpr bool operator==(const ControlFlowInstruction&) const noexcept = default;
};

// Decoded Dual-Issue Vector + Scalar ALU instruction (96 bits).
struct AluInstruction {
  AluVectorOpcode vector_opc = AluVectorOpcode::kAdd;
  AluScalarOpcode scalar_opc = AluScalarOpcode::kRetainPrev;

  std::uint8_t vector_dest = 0U;
  bool vector_dest_rel = false;
  std::uint8_t vector_write_mask = 0U;
  bool vector_clamp = false;

  std::uint8_t scalar_dest = 0U;
  bool scalar_dest_rel = false;
  std::uint8_t scalar_write_mask = 0U;
  bool scalar_clamp = false;

  bool export_data = false;
  bool abs_constants = false;

  // Source operands 1, 2, 3 (index 0=src1, 1=src2, 2=src3).
  std::array<std::uint8_t, 3U> src_reg = {0U, 0U, 0U};
  std::array<bool, 3U> src_is_const = {false, false, false};  // true => float const, false => GPR
  std::array<bool, 3U> src_rel_addr = {false, false, false};  // GPR bit 6 (or const slot rel)
  std::array<bool, 3U> src_abs = {false, false, false};       // GPR bit 7 (or abs_constants)
  std::array<std::uint8_t, 3U> src_swiz = {0U, 0U, 0U};       // Raw 8-bit Xenos additive swizzle
  std::array<bool, 3U> src_negate = {false, false, false};

  AluPredicateSelect pred_select = AluPredicateSelect::kNone;
  bool pred_condition = false;  // Valid when is_predicated() == true
  RelativeRegister relative_addressing = RelativeRegister::kAddressA0;
  bool const_0_rel_abs = false;
  bool const_1_rel_abs = false;

  [[nodiscard]] constexpr bool is_predicated() const noexcept {
    return pred_select == AluPredicateSelect::kNotEqual ||
           pred_select == AluPredicateSelect::kEqual;
  }

  [[nodiscard]] constexpr bool has_vector_op() const noexcept {
    return vector_write_mask != 0U || vector_opc == AluVectorOpcode::kKillEq ||
           vector_opc == AluVectorOpcode::kKillGt || vector_opc == AluVectorOpcode::kKillGe ||
           vector_opc == AluVectorOpcode::kKillNe ||
           vector_opc == AluVectorOpcode::kPredSetEqPush ||
           vector_opc == AluVectorOpcode::kPredSetNePush ||
           vector_opc == AluVectorOpcode::kPredSetGtPush ||
           vector_opc == AluVectorOpcode::kPredSetGePush || vector_opc == AluVectorOpcode::kMovA;
  }

  [[nodiscard]] constexpr bool has_scalar_op() const noexcept {
    if (scalar_write_mask != 0U) {
      return true;
    }
    const auto raw_opc = static_cast<std::uint8_t>(scalar_opc);
    return scalar_opc != AluScalarOpcode::kRetainPrev &&
           scalar_opc != AluScalarOpcode::kReserved41 &&
           raw_opc <= static_cast<std::uint8_t>(AluScalarOpcode::kRetainPrev);
  }

  [[nodiscard]] constexpr bool operator==(const AluInstruction&) const noexcept = default;
};

// Decoded Vertex Fetch instruction (vfetch_full / vfetch_mini, 96 bits).
struct VertexFetchInstruction {
  FetchOpcode opcode = FetchOpcode::kVertexFetch;
  std::uint8_t src_reg = 0U;
  bool src_reg_am = false;
  std::uint8_t src_swiz = 0U;  // 2-bit channel index (0..3)

  std::uint8_t dst_reg = 0U;
  bool dst_reg_am = false;
  std::uint16_t dst_swiz = 0x688U;  // Default xyzw (0 | 1<<3 | 2<<6 | 3<<9)

  std::uint8_t const_index = 0U;      // 5 bits (0..31)
  std::uint8_t const_index_sel = 0U;  // 2 bits (0..2); slot = const_index * 3 + const_index_sel
  std::uint8_t prefetch_count = 0U;

  VertexFormat format = VertexFormat::kUndefined;
  bool is_signed = false;     // format_comp_all (0=unsigned, 1=signed)
  bool is_normalized = true;  // !num_format_all (0=normalized, 1=unnormalized/integer)
  bool signed_rf_mode = false;
  bool is_index_rounded = false;
  std::int8_t exp_adjust = 0;  // Signed 6-bit (-32..+31)
  bool is_mini_fetch = false;

  std::uint8_t stride = 0U;  // Dword stride (0..255)
  std::int32_t offset = 0;   // Signed 23-bit dword offset [-4194304, 4194303]

  bool pred_select = false;
  bool pred_condition = false;

  [[nodiscard]] constexpr std::uint32_t fetch_slot() const noexcept {
    return static_cast<std::uint32_t>(const_index) * 3U +
           static_cast<std::uint32_t>(const_index_sel);
  }

  [[nodiscard]] constexpr bool operator==(const VertexFetchInstruction&) const noexcept = default;
};

// Decoded Texture Fetch / Query instruction (tfetch / getCompTexLOD / getGradients / getWeights).
struct TextureFetchInstruction {
  FetchOpcode opcode = FetchOpcode::kTextureFetch;
  std::uint8_t src_reg = 0U;
  bool src_reg_am = false;
  std::uint8_t src_swiz = 0x24U;  // 6 bits: 3x 2-bit (x=0, y=1, z=2 -> 0 | 1<<2 | 2<<4 = 0x24)

  std::uint8_t dst_reg = 0U;
  bool dst_reg_am = false;
  std::uint16_t dst_swiz = 0x688U;  // 12 bits: 4x 3-bit (xyzw)

  std::uint8_t const_index = 0U;  // 5 bits (0..31)
  TextureDimension dimension = TextureDimension::k2D;

  bool fetch_valid_only = false;
  bool unnormalized_coords = false;

  TextureFilter mag_filter = TextureFilter::kUseFetchConst;
  TextureFilter min_filter = TextureFilter::kUseFetchConst;
  TextureFilter mip_filter = TextureFilter::kUseFetchConst;
  AnisoFilter aniso_filter = AnisoFilter::kUseFetchConst;
  std::uint8_t arbitrary_filter = 0U;
  TextureFilter vol_mag_filter = TextureFilter::kUseFetchConst;
  TextureFilter vol_min_filter = TextureFilter::kUseFetchConst;

  bool use_computed_lod = true;
  bool use_register_lod = false;
  bool use_register_gradients = false;
  bool sample_location = false;
  std::int8_t lod_bias = 0;  // Signed 7-bit fixed-point (S3.4)

  std::int8_t offset_x = 0;  // Signed 5-bit fixed-point (S4.1, steps of 0.5 texel)
  std::int8_t offset_y = 0;
  std::int8_t offset_z = 0;

  bool pred_select = false;
  bool pred_condition = false;

  [[nodiscard]] constexpr bool operator==(const TextureFetchInstruction&) const noexcept = default;
};

// Unified decoded fetch slot.
struct FetchInstruction {
  FetchOpcode opcode = FetchOpcode::kVertexFetch;
  bool is_vertex_fetch = true;
  VertexFetchInstruction vfetch{};
  TextureFetchInstruction tfetch{};

  [[nodiscard]] constexpr bool operator==(const FetchInstruction&) const noexcept = default;
};

// Classification helpers.
[[nodiscard]] constexpr bool IsControlFlowExec(ControlFlowOpcode opc) noexcept {
  switch (opc) {
    case ControlFlowOpcode::kExec:
    case ControlFlowOpcode::kExecEnd:
    case ControlFlowOpcode::kCondExec:
    case ControlFlowOpcode::kCondExecEnd:
    case ControlFlowOpcode::kCondExecPred:
    case ControlFlowOpcode::kCondExecPredEnd:
    case ControlFlowOpcode::kCondExecPredClean:
    case ControlFlowOpcode::kCondExecPredCleanEnd:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] constexpr bool IsControlFlowEnd(ControlFlowOpcode opc) noexcept {
  switch (opc) {
    case ControlFlowOpcode::kExecEnd:
    case ControlFlowOpcode::kCondExecEnd:
    case ControlFlowOpcode::kCondExecPredEnd:
    case ControlFlowOpcode::kCondExecPredCleanEnd:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] constexpr bool IsControlFlowCondExec(ControlFlowOpcode opc) noexcept {
  return opc == ControlFlowOpcode::kCondExec || opc == ControlFlowOpcode::kCondExecEnd;
}

[[nodiscard]] constexpr bool IsControlFlowPredicatedExec(ControlFlowOpcode opc) noexcept {
  switch (opc) {
    case ControlFlowOpcode::kCondExecPred:
    case ControlFlowOpcode::kCondExecPredEnd:
    case ControlFlowOpcode::kCondExecPredClean:
    case ControlFlowOpcode::kCondExecPredCleanEnd:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] constexpr bool IsAluVectorKill(AluVectorOpcode opc) noexcept {
  return opc == AluVectorOpcode::kKillEq || opc == AluVectorOpcode::kKillGt ||
         opc == AluVectorOpcode::kKillGe || opc == AluVectorOpcode::kKillNe;
}

[[nodiscard]] constexpr bool IsAluVectorPredPush(AluVectorOpcode opc) noexcept {
  return opc == AluVectorOpcode::kPredSetEqPush || opc == AluVectorOpcode::kPredSetNePush ||
         opc == AluVectorOpcode::kPredSetGtPush || opc == AluVectorOpcode::kPredSetGePush;
}

[[nodiscard]] constexpr bool IsAluScalarKill(AluScalarOpcode opc) noexcept {
  return opc == AluScalarOpcode::kKillEq || opc == AluScalarOpcode::kKillGt ||
         opc == AluScalarOpcode::kKillGe || opc == AluScalarOpcode::kKillNe ||
         opc == AluScalarOpcode::kKillOne;
}

[[nodiscard]] constexpr bool IsAluScalarPredOp(AluScalarOpcode opc) noexcept {
  return opc == AluScalarOpcode::kPredSetEq || opc == AluScalarOpcode::kPredSetNe ||
         opc == AluScalarOpcode::kPredSetGt || opc == AluScalarOpcode::kPredSetGe ||
         opc == AluScalarOpcode::kPredSetInv || opc == AluScalarOpcode::kPredSetPop ||
         opc == AluScalarOpcode::kPredSetClr || opc == AluScalarOpcode::kPredSetRestore;
}

[[nodiscard]] constexpr bool IsAluScalarConstOp(AluScalarOpcode opc) noexcept {
  return opc == AluScalarOpcode::kMulConst0 || opc == AluScalarOpcode::kMulConst1 ||
         opc == AluScalarOpcode::kAddConst0 || opc == AluScalarOpcode::kAddConst1 ||
         opc == AluScalarOpcode::kSubConst0 || opc == AluScalarOpcode::kSubConst1;
}

[[nodiscard]] constexpr bool IsAluScalarReserved(AluScalarOpcode opc) noexcept {
  const auto raw_opc = static_cast<std::uint8_t>(opc);
  return opc == AluScalarOpcode::kReserved41 ||
         raw_opc > static_cast<std::uint8_t>(AluScalarOpcode::kRetainPrev);
}

[[nodiscard]] constexpr std::uint32_t AluVectorOperandCount(AluVectorOpcode opc) noexcept {
  if (static_cast<std::uint8_t>(opc) > static_cast<std::uint8_t>(AluVectorOpcode::kMovA)) {
    return 0U;
  }
  switch (opc) {
    case AluVectorOpcode::kFrac:
    case AluVectorOpcode::kTrunc:
    case AluVectorOpcode::kFloor:
    case AluVectorOpcode::kMax4:
      return 1U;
    case AluVectorOpcode::kMulAdd:
    case AluVectorOpcode::kCndEq:
    case AluVectorOpcode::kCndGe:
    case AluVectorOpcode::kCndGt:
    case AluVectorOpcode::kDot2Add:
      return 3U;
    default:
      return 2U;
  }
}

[[nodiscard]] constexpr std::uint32_t AluScalarOperandCount(AluScalarOpcode opc) noexcept {
  if (IsAluScalarReserved(opc)) {
    return 0U;
  }
  switch (opc) {
    case AluScalarOpcode::kPredSetClr:
    case AluScalarOpcode::kRetainPrev:
      return 0U;
    case AluScalarOpcode::kAdds:
    case AluScalarOpcode::kMuls:
    case AluScalarOpcode::kMaxs:
    case AluScalarOpcode::kMins:
    case AluScalarOpcode::kMovAs:
    case AluScalarOpcode::kMovAFloor:
    case AluScalarOpcode::kSubs:
    case AluScalarOpcode::kMulConst0:
    case AluScalarOpcode::kMulConst1:
    case AluScalarOpcode::kAddConst0:
    case AluScalarOpcode::kAddConst1:
    case AluScalarOpcode::kSubConst0:
    case AluScalarOpcode::kSubConst1:
      return 2U;
    default:
      return 1U;
  }
}

// Xenos ALU 8-bit source swizzle uses additive encoding:
//   channel[i] = (((raw_swiz >> (2 * i)) & 3) + i) & 3
// so raw_swiz == 0x00 represents identity (.xyzw).
[[nodiscard]] constexpr std::array<SwizzleChannel, 4U> DecodeAluSwizzle(
    std::uint8_t raw_swiz) noexcept {
  std::array<SwizzleChannel, 4U> out{};
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    const std::uint32_t delta = (static_cast<std::uint32_t>(raw_swiz) >> (i * 2U)) & 0x3U;
    out[i] = static_cast<SwizzleChannel>((delta + i) & 0x3U);
  }
  return out;
}

[[nodiscard]] constexpr std::uint8_t EncodeAluSwizzle(
    const std::array<SwizzleChannel, 4U>& channels) noexcept {
  std::uint32_t raw = 0U;
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    const std::uint32_t ch = static_cast<std::uint32_t>(channels[i]) & 0x3U;
    const std::uint32_t delta = (ch + 4U - i) & 0x3U;
    raw |= (delta << (i * 2U));
  }
  return static_cast<std::uint8_t>(raw);
}

// Fetch destination swizzle uses direct 3-bit selectors per XYZW lane.
[[nodiscard]] constexpr std::array<SwizzleChannel, 4U> DecodeFetchDstSwizzle(
    std::uint16_t raw_swiz) noexcept {
  const std::uint32_t s = raw_swiz;
  return {
      static_cast<SwizzleChannel>(s & 0x7U),
      static_cast<SwizzleChannel>((s >> 3U) & 0x7U),
      static_cast<SwizzleChannel>((s >> 6U) & 0x7U),
      static_cast<SwizzleChannel>((s >> 9U) & 0x7U),
  };
}

[[nodiscard]] constexpr std::uint16_t EncodeFetchDstSwizzle(
    const std::array<SwizzleChannel, 4U>& channels) noexcept {
  return static_cast<std::uint16_t>((static_cast<std::uint32_t>(channels[0]) & 0x7U) |
                                    ((static_cast<std::uint32_t>(channels[1]) & 0x7U) << 3U) |
                                    ((static_cast<std::uint32_t>(channels[2]) & 0x7U) << 6U) |
                                    ((static_cast<std::uint32_t>(channels[3]) & 0x7U) << 9U));
}

// Texture fetch 6-bit source swizzle uses direct 2-bit selectors for XYZ.
[[nodiscard]] constexpr std::array<SwizzleChannel, 3U> DecodeTextureSrcSwizzle(
    std::uint8_t raw_swiz) noexcept {
  const std::uint32_t s = raw_swiz;
  return {
      static_cast<SwizzleChannel>(s & 0x3U),
      static_cast<SwizzleChannel>((s >> 2U) & 0x3U),
      static_cast<SwizzleChannel>((s >> 4U) & 0x3U),
  };
}

[[nodiscard]] constexpr std::uint8_t EncodeTextureSrcSwizzle(
    const std::array<SwizzleChannel, 3U>& channels) noexcept {
  return static_cast<std::uint8_t>((static_cast<std::uint32_t>(channels[0]) & 0x3U) |
                                   ((static_cast<std::uint32_t>(channels[1]) & 0x3U) << 2U) |
                                   ((static_cast<std::uint32_t>(channels[2]) & 0x3U) << 4U));
}

[[nodiscard]] constexpr std::uint32_t VertexFormatComponentCount(VertexFormat fmt) noexcept {
  switch (fmt) {
    case VertexFormat::k8:
    case VertexFormat::k16:
    case VertexFormat::k16Float:
    case VertexFormat::k32:
    case VertexFormat::k32Float:
      return 1U;
    case VertexFormat::k8_8:
    case VertexFormat::k16_16:
    case VertexFormat::k16_16Float:
    case VertexFormat::k32_32:
    case VertexFormat::k32_32Float:
      return 2U;
    case VertexFormat::k10_11_11:
    case VertexFormat::k11_11_10:
    case VertexFormat::k32_32_32Float:
      return 3U;
    case VertexFormat::k8_8_8_8:
    case VertexFormat::k2_10_10_10:
    case VertexFormat::k16_16_16_16:
    case VertexFormat::k16_16_16_16Float:
    case VertexFormat::k32_32_32_32:
    case VertexFormat::k32_32_32_32Float:
      return 4U;
    default:
      return 0U;
  }
}

[[nodiscard]] constexpr std::uint32_t VertexFormatByteSize(VertexFormat fmt) noexcept {
  switch (fmt) {
    case VertexFormat::k8:
      return 1U;
    case VertexFormat::k8_8:
    case VertexFormat::k16:
    case VertexFormat::k16Float:
      return 2U;
    case VertexFormat::k8_8_8_8:
    case VertexFormat::k2_10_10_10:
    case VertexFormat::k10_11_11:
    case VertexFormat::k11_11_10:
    case VertexFormat::k16_16:
    case VertexFormat::k16_16Float:
    case VertexFormat::k32:
    case VertexFormat::k32Float:
      return 4U;
    case VertexFormat::k16_16_16_16:
    case VertexFormat::k16_16_16_16Float:
    case VertexFormat::k32_32:
    case VertexFormat::k32_32Float:
      return 8U;
    case VertexFormat::k32_32_32Float:
      return 12U;
    case VertexFormat::k32_32_32_32:
    case VertexFormat::k32_32_32_32Float:
      return 16U;
    default:
      return 0U;
  }
}

[[nodiscard]] constexpr bool VertexFormatIsPacked3Component(VertexFormat fmt) noexcept {
  return fmt == VertexFormat::k32_32_32Float;
}

// Bit-exact encode / decode functions for all Xenos R500 microcode instruction formats.
[[nodiscard]] ControlFlowInstruction DecodeControlFlow(RawControlFlowWord raw) noexcept;
[[nodiscard]] RawControlFlowWord EncodeControlFlow(const ControlFlowInstruction& instr) noexcept;

[[nodiscard]] AluInstruction DecodeAlu(const RawInstructionSlot& slot) noexcept;
[[nodiscard]] RawInstructionSlot EncodeAlu(const AluInstruction& instr) noexcept;

[[nodiscard]] VertexFetchInstruction DecodeVertexFetch(const RawInstructionSlot& slot) noexcept;
[[nodiscard]] RawInstructionSlot EncodeVertexFetch(const VertexFetchInstruction& instr) noexcept;

[[nodiscard]] TextureFetchInstruction DecodeTextureFetch(const RawInstructionSlot& slot) noexcept;
[[nodiscard]] RawInstructionSlot EncodeTextureFetch(const TextureFetchInstruction& instr) noexcept;

[[nodiscard]] FetchInstruction DecodeFetch(const RawInstructionSlot& slot) noexcept;
[[nodiscard]] RawInstructionSlot EncodeFetch(const FetchInstruction& instr) noexcept;

// Mnemonic helpers for diagnostics and disassembly.
[[nodiscard]] std::string_view ControlFlowOpcodeName(ControlFlowOpcode opc) noexcept;
[[nodiscard]] std::string_view AllocTypeName(AllocType type) noexcept;
[[nodiscard]] std::string_view AluVectorOpcodeName(AluVectorOpcode opc) noexcept;
[[nodiscard]] std::string_view AluScalarOpcodeName(AluScalarOpcode opc) noexcept;
[[nodiscard]] std::string_view FetchOpcodeName(FetchOpcode opc) noexcept;
[[nodiscard]] std::string_view VertexFormatName(VertexFormat fmt) noexcept;
[[nodiscard]] std::string_view TextureDimensionName(TextureDimension dim) noexcept;
[[nodiscard]] std::string_view TextureFilterName(TextureFilter filter) noexcept;
[[nodiscard]] char SwizzleChannelChar(SwizzleChannel ch) noexcept;

}  // namespace xello::gpu::ucode
