// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/ucode/ucode_decoder.h"

#include "xello/base/bit_ops.h"
#include "xello/base/crc32.h"
#include "xello/base/endian.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <format>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace xello::gpu::ucode {

namespace {

using xello::base::ExtractBits;
using xello::base::InsertBits;
using xello::base::LoadBigEndian;
using xello::base::SignExtend;

std::string FormatWriteMask(std::uint8_t mask) {
  static constexpr std::array<char, 4U> k_chars = {'x', 'y', 'z', 'w'};
  std::string out;
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    if ((mask & (1U << i)) != 0U) {
      out.push_back(k_chars[i]);
    }
  }
  return out;
}

std::string FormatAluSwizzle(std::uint8_t raw_swiz) {
  const auto channels = DecodeAluSwizzle(raw_swiz);
  if (channels[0] == SwizzleChannel::kX && channels[1] == SwizzleChannel::kY &&
      channels[2] == SwizzleChannel::kZ && channels[3] == SwizzleChannel::kW) {
    return {};
  }
  std::string out = ".";
  for (const auto ch : channels) {
    out.push_back(SwizzleChannelChar(ch));
  }
  return out;
}

std::string FormatFetchDstSwizzle(std::uint16_t raw_swiz) {
  const auto channels = DecodeFetchDstSwizzle(raw_swiz);
  std::string out = ".";
  for (const auto ch : channels) {
    out.push_back(SwizzleChannelChar(ch));
  }
  return out;
}

std::string FormatTextureSrcSwizzle(std::uint8_t raw_swiz, TextureDimension dim) {
  const auto channels = DecodeTextureSrcSwizzle(raw_swiz);
  const std::uint32_t count =
      (dim == TextureDimension::k1D) ? 1U : ((dim == TextureDimension::k2D) ? 2U : 3U);
  std::string out = ".";
  for (std::uint32_t i = 0U; i < count; ++i) {
    out.push_back(SwizzleChannelChar(channels[i]));
  }
  return out;
}

std::string FormatAluExportDest(std::uint8_t dst, ShaderType type) {
  if (dst == export_position) {
    return "oPos";
  }
  if (dst == export_point_size) {
    return "oPts";
  }
  if (dst == export_depth) {
    return "oDepth";
  }
  if (dst == export_mem_addr) {
    return "eA";
  }
  if (dst >= export_mem_data_first && dst <= export_mem_data_last) {
    return std::format("eM{}", dst - export_mem_data_first);
  }
  if (type == ShaderType::kPixel && dst < max_color_targets) {
    return std::format("oC{}", dst);
  }
  if (type == ShaderType::kVertex && dst < max_interpolators) {
    return std::format("o{}", dst);
  }
  return std::format("export{}", dst);
}

std::string FormatAluSource(const AluInstruction& alu, std::uint32_t idx, bool scalar_mode) {
  const std::uint8_t reg = alu.src_reg[idx];
  const bool is_const = alu.src_is_const[idx];
  const bool rel = alu.src_rel_addr[idx];
  const bool is_abs = alu.src_abs[idx];
  const bool neg = alu.src_negate[idx];
  const char* rel_name = (alu.relative_addressing == RelativeRegister::kLoopAL) ? "aL" : "a0";

  std::string base;
  if (is_const) {
    base = rel ? std::format("c[{}+{}]", reg, rel_name) : std::format("c{}", reg);
  } else {
    base = rel ? std::format("r[{}+{}]", reg, rel_name) : std::format("r{}", reg);
  }

  if (scalar_mode) {
    const auto swiz = DecodeAluSwizzle(alu.src_swiz[idx]);
    const std::uint32_t ops = AluScalarOperandCount(alu.scalar_opc);
    if (ops >= 2U && !IsAluScalarConstOp(alu.scalar_opc)) {
      base.push_back('.');
      base.push_back(SwizzleChannelChar(swiz[0]));
      base.push_back(SwizzleChannelChar(swiz[1]));
    } else {
      base.push_back('.');
      base.push_back(SwizzleChannelChar(swiz[0]));
    }
  } else {
    base += FormatAluSwizzle(alu.src_swiz[idx]);
  }

  if (is_abs) {
    base = std::format("|{}|", base);
  }
  if (neg) {
    base = "-" + base;
  }
  return base;
}

std::string ExtractDebugString(std::span<const std::uint8_t> blob, std::uint32_t offset) {
  if (offset == 0U || offset >= blob.size()) {
    return {};
  }
  const std::size_t max_scan = std::min<std::size_t>(blob.size() - offset, 256U);
  std::string out;
  for (std::size_t i = 0U; i < max_scan; ++i) {
    const auto ch = static_cast<unsigned char>(blob[offset + i]);
    if (ch == 0U) {
      break;
    }
    if (std::isprint(ch) != 0) {
      out.push_back(static_cast<char>(ch));
    } else if (!out.empty()) {
      break;
    }
  }
  return out;
}

// Validates whether a candidate microcode slice decodes cleanly as a Xenos shader.
bool ValidateMicrocodeSlice(std::span<const std::uint32_t> dwords, ShaderType type) noexcept {
  if (dwords.size() < 3U || (dwords.size() % 3U) != 0U) {
    return false;
  }
  const auto total_slots = static_cast<std::uint32_t>(dwords.size() / 3U);
  if (total_slots > max_microcode_slots) {
    return false;
  }

  // First CF pair at slot 0 must contain at least one sensible non-garbage CF opcode
  // and any EXEC instruction must point within [1, total_slots).
  std::uint32_t min_clause_slot = total_slots;
  bool found_exec = false;
  bool found_end = false;
  for (std::uint32_t slot = 0U; slot < min_clause_slot; ++slot) {
    const RawInstructionSlot raw{
        .dword_0 = dwords[slot * 3U],
        .dword_1 = dwords[slot * 3U + 1U],
        .dword_2 = dwords[slot * 3U + 2U],
    };
    const auto pair = UnpackControlFlowPair(raw);
    for (const auto& cf_word : pair) {
      const ControlFlowInstruction cf = DecodeControlFlow(cf_word);
      if (IsControlFlowExec(cf.opcode)) {
        if (cf.count > max_clause_instructions) {
          return false;
        }
        if (cf.count > 0U && (cf.address == 0U || cf.address + cf.count > total_slots)) {
          return false;
        }
        if (cf.address > 0U) {
          min_clause_slot = std::min(min_clause_slot, cf.address);
        }
        found_exec = true;
        if (IsControlFlowEnd(cf.opcode)) {
          found_end = true;
        }
      }
    }
  }
  (void)type;
  return found_exec && found_end;
}

[[nodiscard]] constexpr std::array<bool, 3U> AluActiveSourceMask(
    const AluInstruction& alu) noexcept {
  const std::uint32_t vec_ops = alu.has_vector_op() ? AluVectorOperandCount(alu.vector_opc) : 0U;
  const bool scalar_uses_src3 = alu.has_scalar_op() && (AluScalarOperandCount(alu.scalar_opc) > 0U);
  return {
      vec_ops >= 1U,
      vec_ops >= 2U,
      vec_ops >= 3U || scalar_uses_src3,
  };
}

[[nodiscard]] constexpr bool AluScalarConstUsesSlot1(AluScalarOpcode opc) noexcept {
  return opc == AluScalarOpcode::kMulConst1 || opc == AluScalarOpcode::kAddConst1 ||
         opc == AluScalarOpcode::kSubConst1;
}

}  // namespace

ControlFlowInstruction DecodeControlFlow(RawControlFlowWord raw) noexcept {
  ControlFlowInstruction cf{};
  const std::uint32_t w0 = raw.dword_0;
  const std::uint32_t w1 = raw.dword_1;

  cf.opcode = static_cast<ControlFlowOpcode>(ExtractBits(w1, 12U, 4U));
  cf.addressing_mode = static_cast<AddressingMode>(ExtractBits(w1, 11U, 1U));

  switch (cf.opcode) {
    case ControlFlowOpcode::kExec:
    case ControlFlowOpcode::kExecEnd:
    case ControlFlowOpcode::kCondExec:
    case ControlFlowOpcode::kCondExecEnd:
    case ControlFlowOpcode::kCondExecPred:
    case ControlFlowOpcode::kCondExecPredEnd:
    case ControlFlowOpcode::kCondExecPredClean:
    case ControlFlowOpcode::kCondExecPredCleanEnd: {
      cf.address = ExtractBits(w0, 0U, 12U);
      cf.count = static_cast<std::uint8_t>(ExtractBits(w0, 12U, 3U));
      cf.is_yield = ExtractBits(w0, 15U, 1U) != 0U;
      cf.serialize = static_cast<std::uint16_t>(ExtractBits(w0, 16U, 12U));
      const std::uint32_t vc_lo = ExtractBits(w0, 28U, 4U);
      const std::uint32_t vc_hi = ExtractBits(w1, 0U, 2U);
      cf.vc = static_cast<std::uint8_t>(vc_lo | (vc_hi << 4U));
      cf.bool_addr = static_cast<std::uint8_t>(ExtractBits(w1, 2U, 8U));
      const bool bit10 = ExtractBits(w1, 10U, 1U) != 0U;
      cf.is_predicated = IsControlFlowPredicatedExec(cf.opcode);
      if (cf.opcode == ControlFlowOpcode::kExec || cf.opcode == ControlFlowOpcode::kExecEnd) {
        cf.is_predicate_clean = bit10;
        cf.condition = false;
      } else {
        cf.condition = bit10;
        cf.is_predicate_clean = (cf.opcode == ControlFlowOpcode::kCondExecPredClean ||
                                 cf.opcode == ControlFlowOpcode::kCondExecPredCleanEnd);
      }
      break;
    }

    case ControlFlowOpcode::kLoopStart: {
      cf.address = ExtractBits(w0, 0U, 13U);
      cf.is_repeat = ExtractBits(w0, 13U, 1U) != 0U;
      cf.loop_id = static_cast<std::uint8_t>(ExtractBits(w0, 16U, 8U));
      break;
    }

    case ControlFlowOpcode::kLoopEnd: {
      cf.address = ExtractBits(w0, 0U, 13U);
      cf.loop_id = static_cast<std::uint8_t>(ExtractBits(w0, 16U, 8U));
      cf.is_predicated_break = ExtractBits(w1, 0U, 1U) != 0U;
      cf.condition = ExtractBits(w1, 10U, 1U) != 0U;
      break;
    }

    case ControlFlowOpcode::kCondCall:
    case ControlFlowOpcode::kCondJmp: {
      cf.address = ExtractBits(w0, 0U, 13U);
      cf.is_unconditional = ExtractBits(w0, 13U, 1U) != 0U;
      cf.is_predicated = ExtractBits(w0, 14U, 1U) != 0U;
      cf.direction = ExtractBits(w1, 0U, 1U) != 0U;
      cf.bool_addr = static_cast<std::uint8_t>(ExtractBits(w1, 2U, 8U));
      cf.condition = ExtractBits(w1, 10U, 1U) != 0U;
      break;
    }

    case ControlFlowOpcode::kAlloc: {
      cf.alloc_size = static_cast<std::uint8_t>(ExtractBits(w0, 0U, 4U));
      cf.is_unserialized = ExtractBits(w1, 8U, 1U) != 0U;
      cf.alloc_type = static_cast<AllocType>(ExtractBits(w1, 9U, 2U));
      cf.alloc_mode = ExtractBits(w1, 11U, 1U) != 0U;
      cf.addressing_mode = AddressingMode::kAbsolute;
      break;
    }

    case ControlFlowOpcode::kNop:
    case ControlFlowOpcode::kReturn:
    case ControlFlowOpcode::kMarkVsFetchDone:
      cf.addressing_mode = AddressingMode::kAbsolute;
      break;
  }

  return cf;
}

RawControlFlowWord EncodeControlFlow(const ControlFlowInstruction& cf) noexcept {
  std::uint32_t w0 = 0U;
  std::uint32_t w1 = 0U;

  w1 = InsertBits(w1, static_cast<std::uint32_t>(cf.opcode), 12U, 4U);
  if (cf.opcode != ControlFlowOpcode::kAlloc && cf.opcode != ControlFlowOpcode::kNop &&
      cf.opcode != ControlFlowOpcode::kReturn && cf.opcode != ControlFlowOpcode::kMarkVsFetchDone) {
    w1 = InsertBits(w1, static_cast<std::uint32_t>(cf.addressing_mode), 11U, 1U);
  }

  switch (cf.opcode) {
    case ControlFlowOpcode::kExec:
    case ControlFlowOpcode::kExecEnd:
    case ControlFlowOpcode::kCondExec:
    case ControlFlowOpcode::kCondExecEnd:
    case ControlFlowOpcode::kCondExecPred:
    case ControlFlowOpcode::kCondExecPredEnd:
    case ControlFlowOpcode::kCondExecPredClean:
    case ControlFlowOpcode::kCondExecPredCleanEnd: {
      w0 = InsertBits(w0, cf.address, 0U, 12U);
      w0 = InsertBits(w0, static_cast<std::uint32_t>(cf.count), 12U, 3U);
      w0 = InsertBits(w0, cf.is_yield ? 1U : 0U, 15U, 1U);
      w0 = InsertBits(w0, static_cast<std::uint32_t>(cf.serialize), 16U, 12U);
      w0 = InsertBits(w0, static_cast<std::uint32_t>(cf.vc) & 0xFU, 28U, 4U);
      w1 = InsertBits(w1, (static_cast<std::uint32_t>(cf.vc) >> 4U) & 0x3U, 0U, 2U);
      w1 = InsertBits(w1, static_cast<std::uint32_t>(cf.bool_addr), 2U, 8U);
      const bool bit10 =
          (cf.opcode == ControlFlowOpcode::kExec || cf.opcode == ControlFlowOpcode::kExecEnd)
              ? cf.is_predicate_clean
              : cf.condition;
      w1 = InsertBits(w1, bit10 ? 1U : 0U, 10U, 1U);
      break;
    }

    case ControlFlowOpcode::kLoopStart: {
      w0 = InsertBits(w0, cf.address, 0U, 13U);
      w0 = InsertBits(w0, cf.is_repeat ? 1U : 0U, 13U, 1U);
      w0 = InsertBits(w0, static_cast<std::uint32_t>(cf.loop_id), 16U, 8U);
      break;
    }

    case ControlFlowOpcode::kLoopEnd: {
      w0 = InsertBits(w0, cf.address, 0U, 13U);
      w0 = InsertBits(w0, static_cast<std::uint32_t>(cf.loop_id), 16U, 8U);
      w1 = InsertBits(w1, cf.is_predicated_break ? 1U : 0U, 0U, 1U);
      w1 = InsertBits(w1, cf.condition ? 1U : 0U, 10U, 1U);
      break;
    }

    case ControlFlowOpcode::kCondCall:
    case ControlFlowOpcode::kCondJmp: {
      w0 = InsertBits(w0, cf.address, 0U, 13U);
      w0 = InsertBits(w0, cf.is_unconditional ? 1U : 0U, 13U, 1U);
      w0 = InsertBits(w0, cf.is_predicated ? 1U : 0U, 14U, 1U);
      w1 = InsertBits(w1, cf.direction ? 1U : 0U, 0U, 1U);
      w1 = InsertBits(w1, static_cast<std::uint32_t>(cf.bool_addr), 2U, 8U);
      w1 = InsertBits(w1, cf.condition ? 1U : 0U, 10U, 1U);
      break;
    }

    case ControlFlowOpcode::kAlloc: {
      w0 = InsertBits(w0, static_cast<std::uint32_t>(cf.alloc_size), 0U, 4U);
      w1 = InsertBits(w1, cf.is_unserialized ? 1U : 0U, 8U, 1U);
      w1 = InsertBits(w1, static_cast<std::uint32_t>(cf.alloc_type), 9U, 2U);
      w1 = InsertBits(w1, cf.alloc_mode ? 1U : 0U, 11U, 1U);
      break;
    }

    case ControlFlowOpcode::kNop:
    case ControlFlowOpcode::kReturn:
    case ControlFlowOpcode::kMarkVsFetchDone:
      break;
  }

  return RawControlFlowWord{.dword_0 = w0, .dword_1 = static_cast<std::uint16_t>(w1 & 0xFFFFU)};
}

AluInstruction DecodeAlu(const RawInstructionSlot& slot) noexcept {
  AluInstruction alu{};
  const std::uint32_t d0 = slot.dword_0;
  const std::uint32_t d1 = slot.dword_1;
  const std::uint32_t d2 = slot.dword_2;

  alu.vector_dest = static_cast<std::uint8_t>(ExtractBits(d0, 0U, 6U));
  alu.vector_dest_rel = ExtractBits(d0, 6U, 1U) != 0U;
  alu.abs_constants = ExtractBits(d0, 7U, 1U) != 0U;
  alu.scalar_dest = static_cast<std::uint8_t>(ExtractBits(d0, 8U, 6U));
  alu.scalar_dest_rel = ExtractBits(d0, 14U, 1U) != 0U;
  alu.export_data = ExtractBits(d0, 15U, 1U) != 0U;
  alu.vector_write_mask = static_cast<std::uint8_t>(ExtractBits(d0, 16U, 4U));
  alu.scalar_write_mask = static_cast<std::uint8_t>(ExtractBits(d0, 20U, 4U));
  alu.vector_clamp = ExtractBits(d0, 24U, 1U) != 0U;
  alu.scalar_clamp = ExtractBits(d0, 25U, 1U) != 0U;
  alu.scalar_opc = static_cast<AluScalarOpcode>(ExtractBits(d0, 26U, 6U));

  alu.src_swiz[2] = static_cast<std::uint8_t>(ExtractBits(d1, 0U, 8U));
  alu.src_swiz[1] = static_cast<std::uint8_t>(ExtractBits(d1, 8U, 8U));
  alu.src_swiz[0] = static_cast<std::uint8_t>(ExtractBits(d1, 16U, 8U));
  alu.src_negate[2] = ExtractBits(d1, 24U, 1U) != 0U;
  alu.src_negate[1] = ExtractBits(d1, 25U, 1U) != 0U;
  alu.src_negate[0] = ExtractBits(d1, 26U, 1U) != 0U;
  alu.pred_select = static_cast<AluPredicateSelect>(ExtractBits(d1, 27U, 2U));
  alu.pred_condition = (alu.pred_select == AluPredicateSelect::kEqual);
  alu.relative_addressing = static_cast<RelativeRegister>(ExtractBits(d1, 29U, 1U));
  alu.const_1_rel_abs = ExtractBits(d1, 30U, 1U) != 0U;
  alu.const_0_rel_abs = ExtractBits(d1, 31U, 1U) != 0U;

  const std::array<std::uint32_t, 3U> raw_regs = {
      ExtractBits(d2, 16U, 8U),  // src1
      ExtractBits(d2, 8U, 8U),   // src2
      ExtractBits(d2, 0U, 8U),   // src3
  };
  alu.vector_opc = static_cast<AluVectorOpcode>(ExtractBits(d2, 24U, 5U));

  // Xenos sel bits: 0 = float constant, 1 = GPR.
  const std::array<bool, 3U> is_const = {
      ExtractBits(d2, 31U, 1U) == 0U,  // src1_sel
      ExtractBits(d2, 30U, 1U) == 0U,  // src2_sel
      ExtractBits(d2, 29U, 1U) == 0U,  // src3_sel
  };

  const std::array<bool, 3U> src_active = AluActiveSourceMask(alu);
  bool has_c0 = false;
  std::uint32_t c0_reg = 0U;
  // S6-GPU-04: Xenos scalar-const ops targeting port c0 (addsc0/subsc0/mulsc0/etc.) always own
  // constant read port c0 at operand slot i == 2 (regardless of src3_sel, which is bit 1 of the
  // scalar temp GPR). Pre-scan slot 2 so vector constant operands at i == 0..1 with a distinct
  // register index route to port c1 (`const_1_rel_abs`).
  if (src_active[2] && alu.has_scalar_op() && IsAluScalarConstOp(alu.scalar_opc) &&
      !AluScalarConstUsesSlot1(alu.scalar_opc)) {
    has_c0 = true;
    c0_reg = raw_regs[2];
  }
  for (std::uint32_t i = 0U; i < 3U; ++i) {
    alu.src_is_const[i] = is_const[i];
    if (is_const[i]) {
      alu.src_reg[i] = static_cast<std::uint8_t>(raw_regs[i]);
      if (src_active[i]) {
        bool use_const_1 = false;
        if (i == 2U && alu.has_scalar_op() && IsAluScalarConstOp(alu.scalar_opc)) {
          use_const_1 = AluScalarConstUsesSlot1(alu.scalar_opc);
          if (!use_const_1 && !has_c0) {
            has_c0 = true;
            c0_reg = raw_regs[i];
          }
        } else if (!has_c0) {
          has_c0 = true;
          c0_reg = raw_regs[i];
          use_const_1 = false;
        } else {
          // Xenos R500 shares constant read port c0 when multiple vector operands reference the
          // same constant register index; only a distinct constant index consumes port c1.
          use_const_1 = (raw_regs[i] != c0_reg);
        }
        const bool slot_flag = use_const_1 ? alu.const_1_rel_abs : alu.const_0_rel_abs;
        if (alu.abs_constants) {
          alu.src_abs[i] = slot_flag;
          alu.src_rel_addr[i] = false;
        } else {
          alu.src_abs[i] = false;
          alu.src_rel_addr[i] = slot_flag;
        }
      } else {
        alu.src_abs[i] = false;
        alu.src_rel_addr[i] = false;
      }
    } else {
      alu.src_reg[i] = static_cast<std::uint8_t>(raw_regs[i] & 0x3FU);
      alu.src_rel_addr[i] = ((raw_regs[i] >> 6U) & 0x1U) != 0U;
      alu.src_abs[i] = ((raw_regs[i] >> 7U) & 0x1U) != 0U;
    }
  }

  return alu;
}

RawInstructionSlot EncodeAlu(const AluInstruction& alu) noexcept {
  std::uint32_t d0 = 0U;
  std::uint32_t d1 = 0U;
  std::uint32_t d2 = 0U;

  d0 = InsertBits(d0, static_cast<std::uint32_t>(alu.vector_dest), 0U, 6U);
  d0 = InsertBits(d0, alu.vector_dest_rel ? 1U : 0U, 6U, 1U);
  d0 = InsertBits(d0, alu.abs_constants ? 1U : 0U, 7U, 1U);
  d0 = InsertBits(d0, static_cast<std::uint32_t>(alu.scalar_dest), 8U, 6U);
  d0 = InsertBits(d0, alu.scalar_dest_rel ? 1U : 0U, 14U, 1U);
  d0 = InsertBits(d0, alu.export_data ? 1U : 0U, 15U, 1U);
  d0 = InsertBits(d0, static_cast<std::uint32_t>(alu.vector_write_mask), 16U, 4U);
  d0 = InsertBits(d0, static_cast<std::uint32_t>(alu.scalar_write_mask), 20U, 4U);
  d0 = InsertBits(d0, alu.vector_clamp ? 1U : 0U, 24U, 1U);
  d0 = InsertBits(d0, alu.scalar_clamp ? 1U : 0U, 25U, 1U);
  d0 = InsertBits(d0, static_cast<std::uint32_t>(alu.scalar_opc), 26U, 6U);

  d1 = InsertBits(d1, static_cast<std::uint32_t>(alu.src_swiz[2]), 0U, 8U);
  d1 = InsertBits(d1, static_cast<std::uint32_t>(alu.src_swiz[1]), 8U, 8U);
  d1 = InsertBits(d1, static_cast<std::uint32_t>(alu.src_swiz[0]), 16U, 8U);
  d1 = InsertBits(d1, alu.src_negate[2] ? 1U : 0U, 24U, 1U);
  d1 = InsertBits(d1, alu.src_negate[1] ? 1U : 0U, 25U, 1U);
  d1 = InsertBits(d1, alu.src_negate[0] ? 1U : 0U, 26U, 1U);

  AluPredicateSelect effective_pred = alu.pred_select;
  if (effective_pred == AluPredicateSelect::kNotEqual && alu.pred_condition) {
    effective_pred = AluPredicateSelect::kEqual;
  } else if (effective_pred == AluPredicateSelect::kEqual && !alu.pred_condition) {
    effective_pred = AluPredicateSelect::kNotEqual;
  }
  d1 = InsertBits(d1, static_cast<std::uint32_t>(effective_pred), 27U, 2U);
  d1 = InsertBits(d1, static_cast<std::uint32_t>(alu.relative_addressing), 29U, 1U);

  const std::array<bool, 3U> src_active = AluActiveSourceMask(alu);
  bool c0_rel_abs = alu.const_0_rel_abs;
  bool c1_rel_abs = alu.const_1_rel_abs;
  bool has_c0 = false;
  std::uint32_t c0_reg = 0U;
  // Mirror DecodeAlu c0 reservation for scalar-const ops targeting port c0 (mulsc0/addsc0/subsc0).
  if (src_active[2] && alu.has_scalar_op() && IsAluScalarConstOp(alu.scalar_opc) &&
      !AluScalarConstUsesSlot1(alu.scalar_opc)) {
    has_c0 = true;
    c0_reg = alu.src_is_const[2]
                 ? static_cast<std::uint32_t>(alu.src_reg[2])
                 : (static_cast<std::uint32_t>(alu.src_reg[2] & 0x3FU) |
                    (alu.src_rel_addr[2] ? (1U << 6U) : 0U) | (alu.src_abs[2] ? (1U << 7U) : 0U));
  }
  std::array<std::uint32_t, 3U> raw_regs = {0U, 0U, 0U};
  for (std::uint32_t i = 0U; i < 3U; ++i) {
    if (alu.src_is_const[i]) {
      raw_regs[i] = alu.src_reg[i];
      if (src_active[i]) {
        const bool flag_val = alu.abs_constants ? alu.src_abs[i] : alu.src_rel_addr[i];
        bool use_const_1 = false;
        if (i == 2U && alu.has_scalar_op() && IsAluScalarConstOp(alu.scalar_opc)) {
          use_const_1 = AluScalarConstUsesSlot1(alu.scalar_opc);
          if (!use_const_1 && !has_c0) {
            has_c0 = true;
            c0_reg = raw_regs[i];
          }
        } else if (!has_c0) {
          has_c0 = true;
          c0_reg = raw_regs[i];
          use_const_1 = false;
        } else {
          use_const_1 = (raw_regs[i] != c0_reg);
        }
        if (flag_val) {
          if (use_const_1) {
            c1_rel_abs = true;
          } else {
            c0_rel_abs = true;
          }
        }
      }
    } else {
      raw_regs[i] = static_cast<std::uint32_t>(alu.src_reg[i] & 0x3FU) |
                    (alu.src_rel_addr[i] ? (1U << 6U) : 0U) | (alu.src_abs[i] ? (1U << 7U) : 0U);
    }
  }
  d1 = InsertBits(d1, c1_rel_abs ? 1U : 0U, 30U, 1U);
  d1 = InsertBits(d1, c0_rel_abs ? 1U : 0U, 31U, 1U);

  d2 = InsertBits(d2, raw_regs[2], 0U, 8U);
  d2 = InsertBits(d2, raw_regs[1], 8U, 8U);
  d2 = InsertBits(d2, raw_regs[0], 16U, 8U);
  d2 = InsertBits(d2, static_cast<std::uint32_t>(alu.vector_opc), 24U, 5U);
  d2 = InsertBits(d2, alu.src_is_const[2] ? 0U : 1U, 29U, 1U);
  d2 = InsertBits(d2, alu.src_is_const[1] ? 0U : 1U, 30U, 1U);
  d2 = InsertBits(d2, alu.src_is_const[0] ? 0U : 1U, 31U, 1U);

  return RawInstructionSlot{.dword_0 = d0, .dword_1 = d1, .dword_2 = d2};
}

VertexFetchInstruction DecodeVertexFetch(const RawInstructionSlot& slot) noexcept {
  VertexFetchInstruction vf{};
  const std::uint32_t d0 = slot.dword_0;
  const std::uint32_t d1 = slot.dword_1;
  const std::uint32_t d2 = slot.dword_2;

  vf.opcode = static_cast<FetchOpcode>(ExtractBits(d0, 0U, 5U));
  vf.src_reg = static_cast<std::uint8_t>(ExtractBits(d0, 5U, 6U));
  vf.src_reg_am = ExtractBits(d0, 11U, 1U) != 0U;
  vf.dst_reg = static_cast<std::uint8_t>(ExtractBits(d0, 12U, 6U));
  vf.dst_reg_am = ExtractBits(d0, 18U, 1U) != 0U;
  const bool must_be_one = ExtractBits(d0, 19U, 1U) != 0U;
  vf.const_index = static_cast<std::uint8_t>(ExtractBits(d0, 20U, 5U));
  vf.const_index_sel = static_cast<std::uint8_t>(ExtractBits(d0, 25U, 2U));
  vf.prefetch_count = static_cast<std::uint8_t>(ExtractBits(d0, 27U, 3U));
  vf.src_swiz = static_cast<std::uint8_t>(ExtractBits(d0, 30U, 2U));

  vf.dst_swiz = static_cast<std::uint16_t>(ExtractBits(d1, 0U, 12U));
  vf.is_signed = ExtractBits(d1, 12U, 1U) != 0U;
  vf.is_normalized = ExtractBits(d1, 13U, 1U) == 0U;
  vf.signed_rf_mode = ExtractBits(d1, 14U, 1U) != 0U;
  vf.is_index_rounded = ExtractBits(d1, 15U, 1U) != 0U;
  vf.format = static_cast<VertexFormat>(ExtractBits(d1, 16U, 6U));
  vf.exp_adjust = static_cast<std::int8_t>(SignExtend<6U>(ExtractBits(d1, 22U, 6U)));
  vf.is_mini_fetch = (ExtractBits(d1, 30U, 1U) != 0U) || !must_be_one;
  vf.pred_select = ExtractBits(d1, 31U, 1U) != 0U;

  vf.stride = static_cast<std::uint8_t>(ExtractBits(d2, 0U, 8U));
  vf.offset = static_cast<std::int32_t>(SignExtend<23U>(ExtractBits(d2, 8U, 23U)));
  vf.pred_condition = ExtractBits(d2, 31U, 1U) != 0U;

  return vf;
}

RawInstructionSlot EncodeVertexFetch(const VertexFetchInstruction& vf) noexcept {
  std::uint32_t d0 = 0U;
  std::uint32_t d1 = 0U;
  std::uint32_t d2 = 0U;

  d0 = InsertBits(d0, static_cast<std::uint32_t>(vf.opcode), 0U, 5U);
  d0 = InsertBits(d0, static_cast<std::uint32_t>(vf.src_reg), 5U, 6U);
  d0 = InsertBits(d0, vf.src_reg_am ? 1U : 0U, 11U, 1U);
  d0 = InsertBits(d0, static_cast<std::uint32_t>(vf.dst_reg), 12U, 6U);
  d0 = InsertBits(d0, vf.dst_reg_am ? 1U : 0U, 18U, 1U);
  d0 = InsertBits(d0, vf.is_mini_fetch ? 0U : 1U, 19U, 1U);
  d0 = InsertBits(d0, static_cast<std::uint32_t>(vf.const_index), 20U, 5U);
  d0 = InsertBits(d0, static_cast<std::uint32_t>(vf.const_index_sel), 25U, 2U);
  d0 = InsertBits(d0, static_cast<std::uint32_t>(vf.prefetch_count), 27U, 3U);
  d0 = InsertBits(d0, static_cast<std::uint32_t>(vf.src_swiz), 30U, 2U);

  d1 = InsertBits(d1, static_cast<std::uint32_t>(vf.dst_swiz), 0U, 12U);
  d1 = InsertBits(d1, vf.is_signed ? 1U : 0U, 12U, 1U);
  d1 = InsertBits(d1, vf.is_normalized ? 0U : 1U, 13U, 1U);
  d1 = InsertBits(d1, vf.signed_rf_mode ? 1U : 0U, 14U, 1U);
  d1 = InsertBits(d1, vf.is_index_rounded ? 1U : 0U, 15U, 1U);
  d1 = InsertBits(d1, static_cast<std::uint32_t>(vf.format), 16U, 6U);
  d1 =
      InsertBits(d1, static_cast<std::uint32_t>(static_cast<std::int32_t>(vf.exp_adjust)), 22U, 6U);
  d1 = InsertBits(d1, vf.is_mini_fetch ? 1U : 0U, 30U, 1U);
  d1 = InsertBits(d1, vf.pred_select ? 1U : 0U, 31U, 1U);

  d2 = InsertBits(d2, static_cast<std::uint32_t>(vf.stride), 0U, 8U);
  d2 = InsertBits(d2, static_cast<std::uint32_t>(vf.offset), 8U, 23U);
  d2 = InsertBits(d2, vf.pred_condition ? 1U : 0U, 31U, 1U);

  return RawInstructionSlot{.dword_0 = d0, .dword_1 = d1, .dword_2 = d2};
}

TextureFetchInstruction DecodeTextureFetch(const RawInstructionSlot& slot) noexcept {
  TextureFetchInstruction tf{};
  const std::uint32_t d0 = slot.dword_0;
  const std::uint32_t d1 = slot.dword_1;
  const std::uint32_t d2 = slot.dword_2;

  tf.opcode = static_cast<FetchOpcode>(ExtractBits(d0, 0U, 5U));
  tf.src_reg = static_cast<std::uint8_t>(ExtractBits(d0, 5U, 6U));
  tf.src_reg_am = ExtractBits(d0, 11U, 1U) != 0U;
  tf.dst_reg = static_cast<std::uint8_t>(ExtractBits(d0, 12U, 6U));
  tf.dst_reg_am = ExtractBits(d0, 18U, 1U) != 0U;
  tf.fetch_valid_only = ExtractBits(d0, 19U, 1U) != 0U;
  tf.const_index = static_cast<std::uint8_t>(ExtractBits(d0, 20U, 5U));
  tf.unnormalized_coords = ExtractBits(d0, 25U, 1U) != 0U;
  tf.src_swiz = static_cast<std::uint8_t>(ExtractBits(d0, 26U, 6U));

  tf.dst_swiz = static_cast<std::uint16_t>(ExtractBits(d1, 0U, 12U));
  tf.mag_filter = static_cast<TextureFilter>(ExtractBits(d1, 12U, 2U));
  tf.min_filter = static_cast<TextureFilter>(ExtractBits(d1, 14U, 2U));
  tf.mip_filter = static_cast<TextureFilter>(ExtractBits(d1, 16U, 2U));
  tf.aniso_filter = static_cast<AnisoFilter>(ExtractBits(d1, 18U, 3U));
  tf.arbitrary_filter = static_cast<std::uint8_t>(ExtractBits(d1, 21U, 3U));
  tf.vol_mag_filter = static_cast<TextureFilter>(ExtractBits(d1, 24U, 2U));
  tf.vol_min_filter = static_cast<TextureFilter>(ExtractBits(d1, 26U, 2U));
  tf.use_computed_lod = ExtractBits(d1, 28U, 1U) != 0U;
  tf.use_register_lod = ExtractBits(d1, 29U, 1U) != 0U;
  // d1[30] is unused/reserved in Xenos texture fetch instructions.
  tf.pred_select = ExtractBits(d1, 31U, 1U) != 0U;

  tf.use_register_gradients = ExtractBits(d2, 0U, 1U) != 0U;
  tf.sample_location = ExtractBits(d2, 1U, 1U) != 0U;
  tf.lod_bias = static_cast<std::int8_t>(SignExtend<7U>(ExtractBits(d2, 2U, 7U)));
  // d2[13:9] is unused/reserved (5 bits).
  tf.dimension = static_cast<TextureDimension>(ExtractBits(d2, 14U, 2U));
  tf.offset_x = static_cast<std::int8_t>(SignExtend<5U>(ExtractBits(d2, 16U, 5U)));
  tf.offset_y = static_cast<std::int8_t>(SignExtend<5U>(ExtractBits(d2, 21U, 5U)));
  tf.offset_z = static_cast<std::int8_t>(SignExtend<5U>(ExtractBits(d2, 26U, 5U)));
  tf.pred_condition = ExtractBits(d2, 31U, 1U) != 0U;

  return tf;
}

RawInstructionSlot EncodeTextureFetch(const TextureFetchInstruction& tf) noexcept {
  std::uint32_t d0 = 0U;
  std::uint32_t d1 = 0U;
  std::uint32_t d2 = 0U;

  d0 = InsertBits(d0, static_cast<std::uint32_t>(tf.opcode), 0U, 5U);
  d0 = InsertBits(d0, static_cast<std::uint32_t>(tf.src_reg), 5U, 6U);
  d0 = InsertBits(d0, tf.src_reg_am ? 1U : 0U, 11U, 1U);
  d0 = InsertBits(d0, static_cast<std::uint32_t>(tf.dst_reg), 12U, 6U);
  d0 = InsertBits(d0, tf.dst_reg_am ? 1U : 0U, 18U, 1U);
  d0 = InsertBits(d0, tf.fetch_valid_only ? 1U : 0U, 19U, 1U);
  d0 = InsertBits(d0, static_cast<std::uint32_t>(tf.const_index), 20U, 5U);
  d0 = InsertBits(d0, tf.unnormalized_coords ? 1U : 0U, 25U, 1U);
  d0 = InsertBits(d0, static_cast<std::uint32_t>(tf.src_swiz), 26U, 6U);

  d1 = InsertBits(d1, static_cast<std::uint32_t>(tf.dst_swiz), 0U, 12U);
  d1 = InsertBits(d1, static_cast<std::uint32_t>(tf.mag_filter), 12U, 2U);
  d1 = InsertBits(d1, static_cast<std::uint32_t>(tf.min_filter), 14U, 2U);
  d1 = InsertBits(d1, static_cast<std::uint32_t>(tf.mip_filter), 16U, 2U);
  d1 = InsertBits(d1, static_cast<std::uint32_t>(tf.aniso_filter), 18U, 3U);
  d1 = InsertBits(d1, static_cast<std::uint32_t>(tf.arbitrary_filter), 21U, 3U);
  d1 = InsertBits(d1, static_cast<std::uint32_t>(tf.vol_mag_filter), 24U, 2U);
  d1 = InsertBits(d1, static_cast<std::uint32_t>(tf.vol_min_filter), 26U, 2U);
  d1 = InsertBits(d1, tf.use_computed_lod ? 1U : 0U, 28U, 1U);
  d1 = InsertBits(d1, tf.use_register_lod ? 1U : 0U, 29U, 1U);
  d1 = InsertBits(d1, tf.pred_select ? 1U : 0U, 31U, 1U);

  d2 = InsertBits(d2, tf.use_register_gradients ? 1U : 0U, 0U, 1U);
  d2 = InsertBits(d2, tf.sample_location ? 1U : 0U, 1U, 1U);
  d2 = InsertBits(d2, static_cast<std::uint32_t>(static_cast<std::int32_t>(tf.lod_bias)), 2U, 7U);
  d2 = InsertBits(d2, static_cast<std::uint32_t>(tf.dimension), 14U, 2U);
  d2 = InsertBits(d2, static_cast<std::uint32_t>(static_cast<std::int32_t>(tf.offset_x)), 16U, 5U);
  d2 = InsertBits(d2, static_cast<std::uint32_t>(static_cast<std::int32_t>(tf.offset_y)), 21U, 5U);
  d2 = InsertBits(d2, static_cast<std::uint32_t>(static_cast<std::int32_t>(tf.offset_z)), 26U, 5U);
  d2 = InsertBits(d2, tf.pred_condition ? 1U : 0U, 31U, 1U);

  return RawInstructionSlot{.dword_0 = d0, .dword_1 = d1, .dword_2 = d2};
}

FetchInstruction DecodeFetch(const RawInstructionSlot& slot) noexcept {
  FetchInstruction out{};
  const auto opc = static_cast<FetchOpcode>(ExtractBits(slot.dword_0, 0U, 5U));
  out.opcode = opc;
  if (opc == FetchOpcode::kVertexFetch) {
    out.is_vertex_fetch = true;
    out.vfetch = DecodeVertexFetch(slot);
  } else {
    out.is_vertex_fetch = false;
    out.tfetch = DecodeTextureFetch(slot);
  }
  return out;
}

RawInstructionSlot EncodeFetch(const FetchInstruction& fetch) noexcept {
  if (fetch.is_vertex_fetch) {
    return EncodeVertexFetch(fetch.vfetch);
  }
  return EncodeTextureFetch(fetch.tfetch);
}

std::string_view ControlFlowOpcodeName(ControlFlowOpcode opc) noexcept {
  switch (opc) {
    case ControlFlowOpcode::kNop:
      return "nop";
    case ControlFlowOpcode::kExec:
      return "exec";
    case ControlFlowOpcode::kExecEnd:
      return "exece";
    case ControlFlowOpcode::kCondExec:
      return "cexec";
    case ControlFlowOpcode::kCondExecEnd:
      return "cexece";
    case ControlFlowOpcode::kCondExecPred:
      return "cexecpred";
    case ControlFlowOpcode::kCondExecPredEnd:
      return "cexecprede";
    case ControlFlowOpcode::kLoopStart:
      return "loop";
    case ControlFlowOpcode::kLoopEnd:
      return "endloop";
    case ControlFlowOpcode::kCondCall:
      return "ccall";
    case ControlFlowOpcode::kReturn:
      return "ret";
    case ControlFlowOpcode::kCondJmp:
      return "cjmp";
    case ControlFlowOpcode::kAlloc:
      return "alloc";
    case ControlFlowOpcode::kCondExecPredClean:
      return "cexecpred_clean";
    case ControlFlowOpcode::kCondExecPredCleanEnd:
      return "cexecprede_clean";
    case ControlFlowOpcode::kMarkVsFetchDone:
      return "markvsfetchdone";
  }
  return "cf_unknown";
}

std::string_view AllocTypeName(AllocType type) noexcept {
  switch (type) {
    case AllocType::kNone:
      return "none";
    case AllocType::kPosition:
      return "position";
    case AllocType::kInterpolators:
      return "interpolators";
    case AllocType::kMemory:
      return "export";
  }
  return "unknown";
}

std::string_view AluVectorOpcodeName(AluVectorOpcode opc) noexcept {
  switch (opc) {
    case AluVectorOpcode::kAdd:
      return "add";
    case AluVectorOpcode::kMul:
      return "mul";
    case AluVectorOpcode::kMax:
      return "max";
    case AluVectorOpcode::kMin:
      return "min";
    case AluVectorOpcode::kSeq:
      return "seq";
    case AluVectorOpcode::kSgt:
      return "sgt";
    case AluVectorOpcode::kSge:
      return "sge";
    case AluVectorOpcode::kSne:
      return "sne";
    case AluVectorOpcode::kFrac:
      return "frc";
    case AluVectorOpcode::kTrunc:
      return "trunc";
    case AluVectorOpcode::kFloor:
      return "floor";
    case AluVectorOpcode::kMulAdd:
      return "mad";
    case AluVectorOpcode::kCndEq:
      return "cndeq";
    case AluVectorOpcode::kCndGe:
      return "cndge";
    case AluVectorOpcode::kCndGt:
      return "cndgt";
    case AluVectorOpcode::kDot4:
      return "dp4";
    case AluVectorOpcode::kDot3:
      return "dp3";
    case AluVectorOpcode::kDot2Add:
      return "dp2add";
    case AluVectorOpcode::kCube:
      return "cube";
    case AluVectorOpcode::kMax4:
      return "max4";
    case AluVectorOpcode::kPredSetEqPush:
      return "setp_eq_push";
    case AluVectorOpcode::kPredSetNePush:
      return "setp_ne_push";
    case AluVectorOpcode::kPredSetGtPush:
      return "setp_gt_push";
    case AluVectorOpcode::kPredSetGePush:
      return "setp_ge_push";
    case AluVectorOpcode::kKillEq:
      return "kill_eq";
    case AluVectorOpcode::kKillGt:
      return "kill_gt";
    case AluVectorOpcode::kKillGe:
      return "kill_ge";
    case AluVectorOpcode::kKillNe:
      return "kill_ne";
    case AluVectorOpcode::kDst:
      return "dst";
    case AluVectorOpcode::kMovA:
      return "maxa";
  }
  return "vec_unknown";
}

std::string_view AluScalarOpcodeName(AluScalarOpcode opc) noexcept {
  switch (opc) {
    case AluScalarOpcode::kAdds:
      return "adds";
    case AluScalarOpcode::kAddPrev:
      return "adds_prev";
    case AluScalarOpcode::kMuls:
      return "muls";
    case AluScalarOpcode::kMulPrev:
      return "muls_prev";
    case AluScalarOpcode::kMulPrev2:
      return "muls_prev2";
    case AluScalarOpcode::kMaxs:
      return "maxs";
    case AluScalarOpcode::kMins:
      return "mins";
    case AluScalarOpcode::kSeqs:
      return "seqs";
    case AluScalarOpcode::kSgts:
      return "sgts";
    case AluScalarOpcode::kSges:
      return "sges";
    case AluScalarOpcode::kSnes:
      return "snes";
    case AluScalarOpcode::kFracs:
      return "frcs";
    case AluScalarOpcode::kTruncs:
      return "truncs";
    case AluScalarOpcode::kFloors:
      return "floors";
    case AluScalarOpcode::kExpIeee:
      return "exp";
    case AluScalarOpcode::kLogClamp:
      return "logc";
    case AluScalarOpcode::kLogIeee:
      return "log";
    case AluScalarOpcode::kRecipClamp:
      return "rcpc";
    case AluScalarOpcode::kRecipFf:
      return "rcpf";
    case AluScalarOpcode::kRecipIeee:
      return "rcp";
    case AluScalarOpcode::kRecipSqClamp:
      return "rsqc";
    case AluScalarOpcode::kRecipSqFf:
      return "rsqf";
    case AluScalarOpcode::kRecipSqIeee:
      return "rsq";
    case AluScalarOpcode::kMovAs:
      return "maxas";
    case AluScalarOpcode::kMovAFloor:
      return "maxasf";
    case AluScalarOpcode::kSubs:
      return "subs";
    case AluScalarOpcode::kSubPrev:
      return "subs_prev";
    case AluScalarOpcode::kPredSetEq:
      return "setp_eq";
    case AluScalarOpcode::kPredSetNe:
      return "setp_ne";
    case AluScalarOpcode::kPredSetGt:
      return "setp_gt";
    case AluScalarOpcode::kPredSetGe:
      return "setp_ge";
    case AluScalarOpcode::kPredSetInv:
      return "setp_inv";
    case AluScalarOpcode::kPredSetPop:
      return "setp_pop";
    case AluScalarOpcode::kPredSetClr:
      return "setp_clr";
    case AluScalarOpcode::kPredSetRestore:
      return "setp_rstr";
    case AluScalarOpcode::kKillEq:
      return "kills_eq";
    case AluScalarOpcode::kKillGt:
      return "kills_gt";
    case AluScalarOpcode::kKillGe:
      return "kills_ge";
    case AluScalarOpcode::kKillNe:
      return "kills_ne";
    case AluScalarOpcode::kKillOne:
      return "kills_one";
    case AluScalarOpcode::kSqrtIeee:
      return "sqrt";
    case AluScalarOpcode::kReserved41:
      return "sca_reserved41";
    case AluScalarOpcode::kMulConst0:
      return "mulsc0";
    case AluScalarOpcode::kMulConst1:
      return "mulsc1";
    case AluScalarOpcode::kAddConst0:
      return "addsc0";
    case AluScalarOpcode::kAddConst1:
      return "addsc1";
    case AluScalarOpcode::kSubConst0:
      return "subsc0";
    case AluScalarOpcode::kSubConst1:
      return "subsc1";
    case AluScalarOpcode::kSin:
      return "sin";
    case AluScalarOpcode::kCos:
      return "cos";
    case AluScalarOpcode::kRetainPrev:
      return "retain_prev";
  }
  return "sca_unknown";
}

std::string_view FetchOpcodeName(FetchOpcode opc) noexcept {
  switch (opc) {
    case FetchOpcode::kVertexFetch:
      return "vfetch";
    case FetchOpcode::kTextureFetch:
      return "tfetch";
    case FetchOpcode::kGetTextureBorderColorFrac:
      return "getBCF";
    case FetchOpcode::kGetTextureComputedLod:
      return "getCompTexLOD";
    case FetchOpcode::kGetTextureGradients:
      return "getGradients";
    case FetchOpcode::kGetTextureWeights:
      return "getWeights";
    case FetchOpcode::kSetTextureLod:
      return "setTexLOD";
    case FetchOpcode::kSetTextureGradientsH:
      return "setGradientH";
    case FetchOpcode::kSetTextureGradientsV:
      return "setGradientV";
  }
  return "fetch_unknown";
}

std::string_view VertexFormatName(VertexFormat fmt) noexcept {
  switch (fmt) {
    case VertexFormat::kUndefined:
      return "FMT_UNDEFINED";
    case VertexFormat::k8:
      return "FMT_8";
    case VertexFormat::k8_8_8_8:
      return "FMT_8_8_8_8";
    case VertexFormat::k2_10_10_10:
      return "FMT_2_10_10_10";
    case VertexFormat::k8_8:
      return "FMT_8_8";
    case VertexFormat::k10_11_11:
      return "FMT_10_11_11";
    case VertexFormat::k11_11_10:
      return "FMT_11_11_10";
    case VertexFormat::k16:
      return "FMT_16";
    case VertexFormat::k16_16:
      return "FMT_16_16";
    case VertexFormat::k16_16_16_16:
      return "FMT_16_16_16_16";
    case VertexFormat::k16Float:
      return "FMT_16_FLOAT";
    case VertexFormat::k16_16Float:
      return "FMT_16_16_FLOAT";
    case VertexFormat::k16_16_16_16Float:
      return "FMT_16_16_16_16_FLOAT";
    case VertexFormat::k32:
      return "FMT_32";
    case VertexFormat::k32_32:
      return "FMT_32_32";
    case VertexFormat::k32_32_32_32:
      return "FMT_32_32_32_32";
    case VertexFormat::k32Float:
      return "FMT_32_FLOAT";
    case VertexFormat::k32_32Float:
      return "FMT_32_32_FLOAT";
    case VertexFormat::k32_32_32_32Float:
      return "FMT_32_32_32_32_FLOAT";
    case VertexFormat::k32_32_32Float:
      return "FMT_32_32_32_FLOAT";
  }
  return "FMT_UNKNOWN";
}

std::string_view TextureDimensionName(TextureDimension dim) noexcept {
  switch (dim) {
    case TextureDimension::k1D:
      return "1D";
    case TextureDimension::k2D:
      return "2D";
    case TextureDimension::k3D:
      return "3D";
    case TextureDimension::kCube:
      return "Cube";
  }
  return "Unknown";
}

std::string_view TextureFilterName(TextureFilter filter) noexcept {
  switch (filter) {
    case TextureFilter::kPoint:
      return "point";
    case TextureFilter::kLinear:
      return "linear";
    case TextureFilter::kBaseMap:
      return "basemap";
    case TextureFilter::kUseFetchConst:
      return "const";
  }
  return "unknown";
}

char SwizzleChannelChar(SwizzleChannel ch) noexcept {
  switch (ch) {
    case SwizzleChannel::kX:
      return 'x';
    case SwizzleChannel::kY:
      return 'y';
    case SwizzleChannel::kZ:
      return 'z';
    case SwizzleChannel::kW:
      return 'w';
    case SwizzleChannel::kZero:
      return '0';
    case SwizzleChannel::kOne:
      return '1';
    case SwizzleChannel::kUnused:
      return '?';
    case SwizzleChannel::kKeep:
      return '_';
  }
  return '?';
}

const DecodedClause* DecodedShader::FindClause(std::uint32_t cf_index) const noexcept {
  for (const auto& clause : clauses) {
    if (clause.cf_index == cf_index) {
      return &clause;
    }
  }
  return nullptr;
}

std::uint64_t ComputeUcodeHash(std::span<const std::uint32_t> dwords, ShaderType type) noexcept {
  // Combine 64-bit FNV-1a with hardware FEAT_CRC32C for low collision rate and determinism.
  std::uint64_t fnv = 14695981039346656037ULL ^ static_cast<std::uint64_t>(type);
  for (const std::uint32_t w : dwords) {
    fnv ^= static_cast<std::uint64_t>(w);
    fnv *= 1099511628211ULL;
  }
  const std::uint32_t crc =
      xello::base::Crc32c(dwords.data(), dwords.size() * sizeof(std::uint32_t),
                          static_cast<std::uint32_t>(type) ^ 0x58454E4FU);
  return fnv ^ (static_cast<std::uint64_t>(crc) << 32U) ^ static_cast<std::uint64_t>(crc);
}

DecodeResult DecodeShader(std::span<const std::uint32_t> dwords, ShaderType type,
                          DecodeOptions options) {
  DecodeResult result{};
  if (dwords.empty()) {
    result.error = "Empty microcode buffer.";
    return result;
  }
  if ((dwords.size() % 3U) != 0U) {
    result.error = std::format("Microcode dword count ({}) is not a multiple of 3 (96-bit slots).",
                               dwords.size());
    return result;
  }

  const auto total_slots = static_cast<std::uint32_t>(dwords.size() / 3U);
  if (total_slots > max_microcode_slots) {
    result.error = std::format("Microcode slot count ({}) exceeds Xenos architectural limit ({}).",
                               total_slots, max_microcode_slots);
    return result;
  }

  DecodedShader& shader = result.shader;
  shader.shader_type = type;
  shader.raw_dwords.resize(dwords.size());
  if (options.swap_big_endian) {
    for (std::size_t i = 0U; i < dwords.size(); ++i) {
      shader.raw_dwords[i] = xello::base::ByteSwap(dwords[i]);
    }
  } else {
    std::ranges::copy(dwords, shader.raw_dwords.begin());
  }
  shader.ucode_hash = ComputeUcodeHash(shader.raw_dwords, type);

  // Pass 1: Walk 96-bit CF pairs starting at slot 0 until the lowest referenced clause slot.
  std::uint32_t min_clause_slot = total_slots;
  for (std::uint32_t slot = 0U; slot < min_clause_slot; ++slot) {
    const RawInstructionSlot raw_slot{
        .dword_0 = shader.raw_dwords[slot * 3U],
        .dword_1 = shader.raw_dwords[slot * 3U + 1U],
        .dword_2 = shader.raw_dwords[slot * 3U + 2U],
    };
    const auto pair = UnpackControlFlowPair(raw_slot);
    for (const auto& cf_word : pair) {
      const ControlFlowInstruction cf = DecodeControlFlow(cf_word);
      shader.cf_instructions.push_back(cf);
      if (IsControlFlowExec(cf.opcode) && cf.address > 0U && cf.address < min_clause_slot) {
        min_clause_slot = cf.address;
      }
    }
  }

  // Pass 2: Decode ALU / Fetch clauses referenced by every Exec CF instruction.
  for (std::uint32_t cf_idx = 0U; cf_idx < shader.cf_instructions.size(); ++cf_idx) {
    const ControlFlowInstruction& cf = shader.cf_instructions[cf_idx];
    if (!IsControlFlowExec(cf.opcode)) {
      continue;
    }

    DecodedClause clause{};
    clause.cf_index = cf_idx;
    clause.cf = cf;

    if (cf.count > max_clause_instructions) {
      shader.warnings.push_back(std::format("CF[{}] count {} exceeds max {}; clamping.", cf_idx,
                                            cf.count, max_clause_instructions));
    }
    const std::uint32_t instr_count = std::min<std::uint32_t>(cf.count, max_clause_instructions);

    for (std::uint32_t i = 0U; i < instr_count; ++i) {
      const std::uint32_t slot_idx = cf.address + i;
      if (slot_idx >= total_slots) {
        result.error = std::format("CF[{}] references out-of-bounds slot {} (total slots {}).",
                                   cf_idx, slot_idx, total_slots);
        return result;
      }
      const RawInstructionSlot raw_slot{
          .dword_0 = shader.raw_dwords[slot_idx * 3U],
          .dword_1 = shader.raw_dwords[slot_idx * 3U + 1U],
          .dword_2 = shader.raw_dwords[slot_idx * 3U + 2U],
      };

      ClauseInstruction ci{};
      ci.slot_index = slot_idx;
      ci.is_fetch = cf.IsClauseFetch(i);
      ci.is_serialized = cf.IsClauseSerialized(i);
      if (ci.is_fetch) {
        ci.fetch = DecodeFetch(raw_slot);
      } else {
        ci.alu = DecodeAlu(raw_slot);
      }
      clause.instructions.push_back(ci);
    }

    shader.clauses.push_back(std::move(clause));
  }

  result.ok = true;
  return result;
}

DecodeResult DecodeShaderBytes(std::span<const std::uint8_t> bytes, ShaderType type,
                               bool big_endian) {
  DecodeResult result{};
  if (bytes.empty() || (bytes.size() % 4U) != 0U) {
    result.error = std::format("Microcode byte length ({}) must be non-empty and 4-byte aligned.",
                               bytes.size());
    return result;
  }

  std::vector<std::uint32_t> dwords(bytes.size() / 4U);
  for (std::size_t i = 0U; i < dwords.size(); ++i) {
    dwords[i] = big_endian ? LoadBigEndian<std::uint32_t>(bytes.data() + i * 4U)
                           : xello::base::LoadLittleEndian<std::uint32_t>(bytes.data() + i * 4U);
  }
  return DecodeShader(dwords, type, DecodeOptions{.swap_big_endian = false});
}

std::string DisassembleControlFlow(const ControlFlowInstruction& cf, std::uint32_t cf_index) {
  std::ostringstream oss;
  oss << std::format("{:02}: {}", cf_index, ControlFlowOpcodeName(cf.opcode));

  switch (cf.opcode) {
    case ControlFlowOpcode::kExec:
    case ControlFlowOpcode::kExecEnd:
    case ControlFlowOpcode::kCondExec:
    case ControlFlowOpcode::kCondExecEnd:
    case ControlFlowOpcode::kCondExecPred:
    case ControlFlowOpcode::kCondExecPredEnd:
    case ControlFlowOpcode::kCondExecPredClean:
    case ControlFlowOpcode::kCondExecPredCleanEnd: {
      oss << std::format(" addr={} cnt={}", cf.address, cf.count);
      if (IsControlFlowCondExec(cf.opcode)) {
        oss << std::format(" bool=b{} cond={}", cf.bool_addr, cf.condition ? 1 : 0);
      } else if (IsControlFlowPredicatedExec(cf.opcode)) {
        oss << std::format(" pred={}p0", cf.condition ? "" : "!");
      }
      if (cf.is_yield) {
        oss << " yield";
      }
      if (cf.is_predicate_clean) {
        oss << " clean";
      }
      if (cf.serialize != 0U) {
        oss << std::format(" seq=0x{:03X}", cf.serialize);
      }
      break;
    }

    case ControlFlowOpcode::kLoopStart: {
      oss << std::format(" aL{} addr={}", cf.loop_id, cf.address);
      if (cf.is_repeat) {
        oss << " repeat";
      }
      break;
    }

    case ControlFlowOpcode::kLoopEnd: {
      oss << std::format(" aL{} addr={}", cf.loop_id, cf.address);
      if (cf.is_predicated_break) {
        oss << std::format(" break_if={}p0", cf.condition ? "" : "!");
      }
      break;
    }

    case ControlFlowOpcode::kCondCall:
    case ControlFlowOpcode::kCondJmp: {
      oss << std::format(" addr={}", cf.address);
      if (cf.is_unconditional) {
        oss << " uncond";
      } else if (cf.is_predicated) {
        oss << std::format(" pred={}p0", cf.condition ? "" : "!");
      } else {
        oss << std::format(" bool=b{} cond={}", cf.bool_addr, cf.condition ? 1 : 0);
      }
      break;
    }

    case ControlFlowOpcode::kAlloc: {
      oss << std::format(" {} size={}", AllocTypeName(cf.alloc_type),
                         static_cast<std::uint32_t>(cf.alloc_size) + 1U);
      if (cf.is_unserialized) {
        oss << " no_serial";
      }
      break;
    }

    case ControlFlowOpcode::kNop:
    case ControlFlowOpcode::kReturn:
    case ControlFlowOpcode::kMarkVsFetchDone:
      break;
  }

  return oss.str();
}

std::string DisassembleAlu(const AluInstruction& alu, ShaderType type) {
  std::ostringstream oss;
  if (alu.is_predicated()) {
    oss << (alu.pred_condition ? "(p0) " : "(!p0) ");
  }

  const bool has_vec = alu.has_vector_op();
  const bool has_sca = alu.has_scalar_op();
  const char* rel_name = (alu.relative_addressing == RelativeRegister::kLoopAL) ? "aL" : "a0";

  if (has_vec) {
    oss << AluVectorOpcodeName(alu.vector_opc);
    if (alu.vector_clamp) {
      oss << "_sat";
    }
    oss << ' ';
    if (alu.export_data) {
      oss << FormatAluExportDest(alu.vector_dest, type);
    } else if (alu.vector_dest_rel) {
      oss << std::format("r[{}+{}]", alu.vector_dest, rel_name);
    } else {
      oss << std::format("r{}", alu.vector_dest);
    }
    if (alu.vector_write_mask != 0U && alu.vector_write_mask != 0xFU) {
      oss << '.' << FormatWriteMask(alu.vector_write_mask);
    } else if (alu.vector_write_mask == 0U) {
      oss << ".__";
    }
    const std::uint32_t op_count = AluVectorOperandCount(alu.vector_opc);
    for (std::uint32_t i = 0U; i < op_count; ++i) {
      oss << ", " << FormatAluSource(alu, i, false);
    }
  }

  if (has_vec && has_sca) {
    oss << " || ";
  }

  if (has_sca) {
    oss << AluScalarOpcodeName(alu.scalar_opc);
    if (alu.scalar_clamp) {
      oss << "_sat";
    }
    oss << ' ';
    if (alu.export_data) {
      oss << FormatAluExportDest(alu.scalar_dest, type);
    } else if (alu.scalar_dest_rel) {
      oss << std::format("r[{}+{}]", alu.scalar_dest, rel_name);
    } else {
      oss << std::format("r{}", alu.scalar_dest);
    }
    if (alu.scalar_write_mask != 0U) {
      oss << '.' << FormatWriteMask(alu.scalar_write_mask);
    } else {
      oss << ".__";
    }
    if (AluScalarOperandCount(alu.scalar_opc) > 0U) {
      oss << ", " << FormatAluSource(alu, 2U, true);
    }
  }

  if (!has_vec && !has_sca) {
    oss << "alu_nop";
  }

  return oss.str();
}

std::string DisassembleFetch(const FetchInstruction& fetch) {
  std::ostringstream oss;
  if (fetch.is_vertex_fetch) {
    const auto& vf = fetch.vfetch;
    if (vf.pred_select) {
      oss << (vf.pred_condition ? "(p0) " : "(!p0) ");
    }
    oss << (vf.is_mini_fetch ? "vfetch_mini " : "vfetch_full ");
    oss << std::format("r{}{}", vf.dst_reg, FormatFetchDstSwizzle(vf.dst_swiz));
    if (!vf.is_mini_fetch) {
      oss << std::format(", r{}.{}, vf{}", vf.src_reg,
                         SwizzleChannelChar(static_cast<SwizzleChannel>(vf.src_swiz)),
                         vf.fetch_slot());
    }
    oss << std::format(" fmt={} {} {} stride={} offset={}", VertexFormatName(vf.format),
                       vf.is_signed ? "signed" : "unsigned", vf.is_normalized ? "norm" : "unnorm",
                       vf.stride, vf.offset);
    if (vf.exp_adjust != 0) {
      oss << std::format(" exp={}", vf.exp_adjust);
    }
  } else {
    const auto& tf = fetch.tfetch;
    if (tf.pred_select) {
      oss << (tf.pred_condition ? "(p0) " : "(!p0) ");
    }
    oss << std::format("{}{} r{}{}, r{}{}, tf{}", FetchOpcodeName(tf.opcode),
                       TextureDimensionName(tf.dimension), tf.dst_reg,
                       FormatFetchDstSwizzle(tf.dst_swiz), tf.src_reg,
                       FormatTextureSrcSwizzle(tf.src_swiz, tf.dimension), tf.const_index);
    if (tf.unnormalized_coords) {
      oss << " unnorm";
    }
    if (tf.use_register_lod) {
      oss << " reg_lod";
    }
    if (tf.use_register_gradients) {
      oss << " reg_grad";
    }
    if (tf.offset_x != 0 || tf.offset_y != 0 || tf.offset_z != 0) {
      oss << std::format(" offset=({:.1f},{:.1f},{:.1f})", static_cast<double>(tf.offset_x) * 0.5,
                         static_cast<double>(tf.offset_y) * 0.5,
                         static_cast<double>(tf.offset_z) * 0.5);
    }
  }
  return oss.str();
}

std::string DisassembleShader(const DecodedShader& shader) {
  std::ostringstream oss;
  oss << std::format("; Xenos {} Shader | hash=0x{:016X} | slots={} | cf={}\n",
                     shader.shader_type == ShaderType::kVertex ? "Vertex" : "Pixel",
                     shader.ucode_hash, shader.raw_dwords.size() / 3U,
                     shader.cf_instructions.size());

  for (std::uint32_t i = 0U; i < shader.cf_instructions.size(); ++i) {
    const auto& cf = shader.cf_instructions[i];
    oss << DisassembleControlFlow(cf, i) << '\n';
    if (const DecodedClause* clause = shader.FindClause(i); clause != nullptr) {
      for (const auto& ci : clause->instructions) {
        oss << std::format("    [{:03}] ", ci.slot_index);
        if (ci.is_fetch) {
          oss << DisassembleFetch(ci.fetch);
        } else {
          oss << DisassembleAlu(ci.alu, shader.shader_type);
        }
        if (ci.is_serialized) {
          oss << " ; sync";
        }
        oss << '\n';
      }
    }
  }

  return oss.str();
}

std::optional<ExtractedShader> ParseXenosShaderContainer(std::span<const std::uint8_t> blob,
                                                         std::uint32_t guest_address) {
  if (blob.size() < shader_container_header_size) {
    return std::nullopt;
  }

  ShaderContainerHeader hdr{};
  hdr.magic = LoadBigEndian<std::uint32_t>(blob.data() + 0x00U);
  if (hdr.magic != shader_container_magic_pixel && hdr.magic != shader_container_magic_vertex) {
    return std::nullopt;
  }

  const ShaderType type =
      (hdr.magic == shader_container_magic_vertex) ? ShaderType::kVertex : ShaderType::kPixel;
  hdr.virtual_size = LoadBigEndian<std::uint32_t>(blob.data() + 0x04U);
  hdr.physical_size = LoadBigEndian<std::uint32_t>(blob.data() + 0x08U);
  hdr.debug_info_offset = LoadBigEndian<std::uint32_t>(blob.data() + 0x0CU);
  hdr.constant_table_offset = LoadBigEndian<std::uint32_t>(blob.data() + 0x10U);
  hdr.definitions_offset = LoadBigEndian<std::uint32_t>(blob.data() + 0x14U);
  hdr.shader_desc_offset = LoadBigEndian<std::uint32_t>(blob.data() + 0x18U);
  hdr.reserved_0 = LoadBigEndian<std::uint32_t>(blob.data() + 0x1CU);
  hdr.reserved_1 = LoadBigEndian<std::uint32_t>(blob.data() + 0x20U);

  // Sanity-check header fields to reject accidental magic collisions in arbitrary memory.
  constexpr std::uint32_t max_section_bytes = 2U * 1024U * 1024U;
  if (hdr.virtual_size < shader_container_header_size || hdr.virtual_size > max_section_bytes ||
      hdr.physical_size < 12U || hdr.physical_size > max_section_bytes) {
    return std::nullopt;
  }
  const std::size_t total_size =
      static_cast<std::size_t>(hdr.virtual_size) + static_cast<std::size_t>(hdr.physical_size);
  if (total_size > blob.size()) {
    return std::nullopt;
  }

  // Determine microcode offset and byte size inside the physical block.
  std::uint32_t phys_ucode_offset = 0U;
  std::uint32_t phys_ucode_size = hdr.physical_size;

  // Xbox 360 XDK containers store a shader description table at shader_desc_offset (within the
  // virtual block) where the first two big-endian uint32 fields may encode (ucode_offset,
  // ucode_size) or (ucode_size, ...). Probe cleanly with strict bounds checks.
  auto try_extract = [&](std::uint32_t ucode_off,
                         std::uint32_t ucode_bytes) -> std::optional<std::vector<std::uint32_t>> {
    if (ucode_bytes < 12U || ucode_off >= hdr.physical_size ||
        static_cast<std::size_t>(ucode_off) + static_cast<std::size_t>(ucode_bytes) >
            static_cast<std::size_t>(hdr.physical_size)) {
      return std::nullopt;
    }
    const std::uint32_t aligned_bytes = (ucode_bytes / 12U) * 12U;
    if (aligned_bytes < 12U) {
      return std::nullopt;
    }
    const std::uint8_t* ptr = blob.data() + static_cast<std::size_t>(hdr.virtual_size) +
                              static_cast<std::size_t>(ucode_off);
    const std::size_t dword_count = aligned_bytes / 4U;

    // Try big-endian 32-bit words (standard Xbox 360 memory order) first.
    std::vector<std::uint32_t> dwords(dword_count);
    for (std::size_t i = 0U; i < dword_count; ++i) {
      dwords[i] = LoadBigEndian<std::uint32_t>(ptr + i * 4U);
    }
    if (ValidateMicrocodeSlice(dwords, type)) {
      return dwords;
    }

    // Fallback: little-endian 32-bit words (pre-swapped shader packs).
    for (std::size_t i = 0U; i < dword_count; ++i) {
      dwords[i] = xello::base::LoadLittleEndian<std::uint32_t>(ptr + i * 4U);
    }
    if (ValidateMicrocodeSlice(dwords, type)) {
      return dwords;
    }

    return std::nullopt;
  };

  std::optional<std::vector<std::uint32_t>> ucode_dwords;

  // Probe descriptor-provided (offset, size) first when shader_desc_offset is valid.
  if (hdr.shader_desc_offset >= shader_container_header_size &&
      static_cast<std::size_t>(hdr.shader_desc_offset) + 8U <=
          static_cast<std::size_t>(hdr.virtual_size)) {
    const auto desc_w0 = LoadBigEndian<std::uint32_t>(blob.data() + hdr.shader_desc_offset);
    const auto desc_w1 = LoadBigEndian<std::uint32_t>(blob.data() + hdr.shader_desc_offset + 4U);
    // Pattern A: (ucode_offset, ucode_size) inside physical section.
    ucode_dwords = try_extract(desc_w0, desc_w1);
    if (!ucode_dwords.has_value()) {
      // Pattern B: (ucode_size, ucode_offset) or physical microcode directly at offset 0.
      ucode_dwords = try_extract(desc_w1, desc_w0);
    }
    if (!ucode_dwords.has_value() && desc_w0 > 0U && desc_w0 <= hdr.physical_size) {
      // Pattern C: XDK shader description where literal constants precede microcode at
      // (physical_size - desc_w0) or at offset 0 with size desc_w0.
      ucode_dwords = try_extract(0U, desc_w0);
    }
    if (!ucode_dwords.has_value() && desc_w1 > 0U && desc_w1 <= hdr.physical_size) {
      ucode_dwords = try_extract(hdr.physical_size - desc_w1, desc_w1);
    }
  }

  // Direct physical section fallback (works for compact containers & stripped microcode blobs).
  if (!ucode_dwords.has_value()) {
    ucode_dwords = try_extract(phys_ucode_offset, phys_ucode_size);
  }

  // Last-resort scan for 16-byte-aligned literal-constant prefix inside the physical block.
  if (!ucode_dwords.has_value() && hdr.physical_size > 16U) {
    const std::uint32_t max_prefix = std::min<std::uint32_t>(hdr.physical_size - 12U, 4096U);
    for (std::uint32_t off = 16U; off <= max_prefix; off += 16U) {
      ucode_dwords = try_extract(off, hdr.physical_size - off);
      if (ucode_dwords.has_value()) {
        break;
      }
    }
  }

  if (!ucode_dwords.has_value()) {
    return std::nullopt;
  }

  ExtractedShader out{};
  out.guest_address = guest_address;
  out.shader_type = type;
  out.header = hdr;
  out.ucode_hash = ComputeUcodeHash(*ucode_dwords, type);
  out.ucode_dwords = std::move(*ucode_dwords);
  out.debug_name = ExtractDebugString(blob, hdr.debug_info_offset);
  return out;
}

std::vector<ExtractedShader> ExtractXenosShadersFromGuestMemory(
    std::span<const std::uint8_t> memory, std::uint32_t base_guest_address,
    std::size_t max_shaders) {
  std::vector<ExtractedShader> shaders;
  if (memory.size() < shader_container_header_size || max_shaders == 0U) {
    return shaders;
  }

  // Xbox 360 shader containers are 4-byte aligned in memory.
  std::size_t offset = 0U;
  while (offset + shader_container_header_size <= memory.size() && shaders.size() < max_shaders) {
    const auto word = LoadBigEndian<std::uint32_t>(memory.data() + offset);
    if (word == shader_container_magic_pixel || word == shader_container_magic_vertex) {
      const auto sub = memory.subspan(offset);
      const std::uint32_t guest_addr = base_guest_address + static_cast<std::uint32_t>(offset);
      if (auto parsed = ParseXenosShaderContainer(sub, guest_addr); parsed.has_value()) {
        const std::size_t advance = static_cast<std::size_t>(parsed->header.virtual_size) +
                                    static_cast<std::size_t>(parsed->header.physical_size);
        shaders.push_back(std::move(*parsed));
        offset += std::max<std::size_t>((advance + 3U) & ~std::size_t{3U}, 4U);
        continue;
      }
    }
    offset += 4U;
  }

  return shaders;
}

}  // namespace xello::gpu::ucode
