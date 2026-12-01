// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstdint>
#include <string_view>

namespace xello::gpu {

// PM4 packet header type bits [30..31].
enum class Pm4PacketType : std::uint8_t {
  kType0 = 0U,  // Sequential/single register write burst
  kType1 = 1U,  // Unused on Xenos R500
  kType2 = 2U,  // 1-word filler NOP (0x80000000)
  kType3 = 3U,  // Structured command packet with 8-bit opcode
};

// Xenos R500 PM4 Type-3 command opcodes (header bits [8..15]).
// Note: 0x45 is PM4_COND_WRITE on Xenos/a2xx (predicated execution uses Type-3 header bit 0 +
// PM4_SET_BIN_MASK/SELECT, PM4_SET_PREDICATION 0x20, and PM4_COND_EXEC 0x44).
enum class Pm4Opcode : std::uint8_t {
  kNop = 0x10U,
  kSetPredication = 0x20U,
  kRegRmw = 0x21U,
  kDrawIndx = 0x22U,
  kVizQuery = 0x23U,
  kWaitForIdle = 0x26U,
  kImLoad = 0x27U,
  kImLoadImmediate = 0x2BU,
  kSetConstant = 0x2DU,
  kLoadAluConstant = 0x2FU,
  kDrawIndxBin = 0x34U,
  kDrawIndx2Bin = 0x35U,
  kDrawIndx2 = 0x36U,
  kIndirectBufferPfd = 0x37U,
  kInvalidateState = 0x3BU,
  kWaitRegMem = 0x3CU,
  kMemWrite = 0x3DU,
  kRegToMem = 0x3EU,
  kIndirectBuffer = 0x3FU,
  kCondExec = 0x44U,
  kCondWrite = 0x45U,
  kEventWrite = 0x46U,
  kMeInit = 0x48U,
  kSetBinMask = 0x50U,
  kSetBinSelect = 0x51U,
  kInterrupt = 0x54U,
  kSetConstant2 = 0x55U,
  kSetShaderConstants = 0x56U,
  kEventWriteShd = 0x58U,
  kEventWriteCfl = 0x59U,
  kEventWriteExt = 0x5AU,
  kEventWriteZpd = 0x5BU,
  kContextUpdate = 0x5EU,
  kSetProtectedMode = 0x5FU,
  kSetBinMaskLo = 0x60U,
  kSetBinMaskHi = 0x61U,
  kSetBinSelectLo = 0x62U,
  kSetBinSelectHi = 0x63U,
  kXeSwap = 0x64U,
};

// PM4_SET_PREDICATION (0x20) predicate operation selector (word 1 bits [19..16]).
enum class Pm4PredicationOp : std::uint8_t {
  kClear = 0U,      // Disable predication
  kZPass = 1U,      // Occlusion / Z-pass sample count predication
  kPrimCount = 2U,  // Stream-out / primitive count predication
  kBool = 3U,       // Boolean non-zero memory predication
};

// PM4_SET_CONSTANT target bank selector (word 0 bits [16..23]).
enum class Pm4SetConstantType : std::uint8_t {
  kAlu = 0U,       // 0x4000 + offset (512 x float4 ALU constants)
  kFetch = 1U,     // 0x4800 + offset (32 texture / 96 vertex fetch constants)
  kBool = 2U,      // 0x4900 + offset (8 x 32-bit boolean constant words)
  kLoop = 3U,      // 0x4908 + offset (32 loop constants)
  kRegister = 4U,  // 0x2000 + offset (3D pipeline registers)
};

// 3-bit comparison function used by PM4_WAIT_REG_MEM and PM4_COND_WRITE.
enum class Pm4WaitCompareFunc : std::uint8_t {
  kAlwaysFail = 0U,
  kLessThan = 1U,
  kLessThanEqual = 2U,
  kEqual = 3U,
  kNotEqual = 4U,
  kGreaterThanEqual = 5U,
  kGreaterThan = 6U,
  kAlwaysPass = 7U,
};

// Optional magic tag ('SWAP') in PM4_XE_SWAP word 0.
inline constexpr std::uint32_t pm4_xe_swap_magic = 0x53574150U;
inline constexpr std::uint32_t pm4_type2_nop_word = 0x80000000U;

// Canonical VdSwap ring-buffer packet (64 bytes = 16 dwords, host order before guest byte-swap):
//   [0]     Type-3 header (PM4_XE_SWAP, 10 payload dwords)
//   [1]     pm4_xe_swap_magic ('SWAP')
//   [2]     frontbuffer_ptr (guest physical / mirror address of the resolved frontbuffer)
//   [3]     frontbuffer width (pixels)
//   [4]     frontbuffer height (pixels)
//   [5..10] SQ_TEX 6-dword frontbuffer texture fetch constant (VdSwap arg 1)
//   [11..15] Type-2 PM4_NOP filler (0x80000000)
// CommandProcessor::ExecuteXeSwap also accepts legacy 1-, 3- and 4-dword payloads.
inline constexpr std::uint32_t pm4_xe_swap_fetch_words = 6U;
inline constexpr std::uint32_t pm4_xe_swap_payload_dwords = 4U + pm4_xe_swap_fetch_words;  // 10
inline constexpr std::uint32_t pm4_xe_swap_packet_dwords = 16U;                            // 64 B
// Retail Xbox 360 d3d9.lib reserves 64 dwords (256 B) at the VdSwap command-buffer slot; callers
// must NOP-fill the trailing 48 dwords unconditionally so recycled IB memory never desyncs CP.
inline constexpr std::uint32_t pm4_xe_swap_retail_slot_dwords = 64U;  // 256 B

// PM4_SET_PREDICATION word 1 control bits (R500/R600/Xenos convention).
inline constexpr std::uint32_t pm4_predication_draw_visible = 1U << 8U;
inline constexpr std::uint32_t pm4_predication_continue = 1U << 31U;

// PM4_VIZ_QUERY (0x23) & PM4_EVENT_WRITE_ZPD (0x5B) visibility query bitfields & sentinels.
inline constexpr std::uint32_t pm4_viz_query_id_mask = 0x3FU;
inline constexpr std::uint32_t pm4_viz_query_end_bit = 1U << 8U;
inline constexpr std::uint32_t pm4_viz_query_done_bit = 1U << 31U;
inline constexpr std::uint32_t pm4_zpd_sentinel = 0xFFFFFEEDU;

// Packet header decoding helpers.
[[nodiscard]] constexpr Pm4PacketType Pm4GetPacketType(std::uint32_t header) noexcept {
  return static_cast<Pm4PacketType>((header >> 30U) & 0x3U);
}

[[nodiscard]] constexpr std::uint32_t Pm4GetType0BaseIndex(std::uint32_t header) noexcept {
  return header & 0x7FFFU;
}

[[nodiscard]] constexpr bool Pm4GetType0OneRegWrite(std::uint32_t header) noexcept {
  return ((header >> 15U) & 0x1U) != 0U;
}

[[nodiscard]] constexpr std::uint32_t Pm4GetType0Count(std::uint32_t header) noexcept {
  return ((header >> 16U) & 0x3FFFU) + 1U;
}

[[nodiscard]] constexpr Pm4Opcode Pm4GetType3Opcode(std::uint32_t header) noexcept {
  return static_cast<Pm4Opcode>((header >> 8U) & 0xFFU);
}

[[nodiscard]] constexpr std::uint32_t Pm4GetType3Count(std::uint32_t header) noexcept {
  return ((header >> 16U) & 0x3FFFU) + 1U;
}

[[nodiscard]] constexpr bool Pm4GetType3Predicate(std::uint32_t header) noexcept {
  return (header & 0x1U) != 0U;
}

// Packet header encoding helpers.
[[nodiscard]] constexpr std::uint32_t Pm4MakeType0Header(std::uint32_t base_index,
                                                         std::uint32_t count,
                                                         bool one_reg_write = false) noexcept {
  const std::uint32_t count_field = (count > 0U) ? ((count - 1U) & 0x3FFFU) : 0U;
  return (count_field << 16U) | (one_reg_write ? (1U << 15U) : 0U) | (base_index & 0x7FFFU);
}

[[nodiscard]] constexpr std::uint32_t Pm4MakeType2Nop() noexcept {
  return pm4_type2_nop_word;
}

[[nodiscard]] constexpr std::uint32_t Pm4MakeType3Header(Pm4Opcode opcode, std::uint32_t count,
                                                         bool predicate = false) noexcept {
  const std::uint32_t count_field = (count > 0U) ? ((count - 1U) & 0x3FFFU) : 0U;
  return (3U << 30U) | (count_field << 16U) | (static_cast<std::uint32_t>(opcode) << 8U) |
         (predicate ? 1U : 0U);
}

// Builds the canonical 16-dword VdSwap PM4_XE_SWAP packet (host order; the kernel writes each
// dword big-endian into the guest ring-buffer slot handed to VdSwap).
[[nodiscard]] constexpr std::array<std::uint32_t, pm4_xe_swap_packet_dwords> Pm4MakeXeSwapPacket(
    std::uint32_t frontbuffer_ptr, std::uint32_t width, std::uint32_t height,
    const std::array<std::uint32_t, pm4_xe_swap_fetch_words>& fetch_words) noexcept {
  std::array<std::uint32_t, pm4_xe_swap_packet_dwords> packet{};
  packet[0] = Pm4MakeType3Header(Pm4Opcode::kXeSwap, pm4_xe_swap_payload_dwords);
  packet[1] = pm4_xe_swap_magic;
  packet[2] = frontbuffer_ptr;
  packet[3] = width;
  packet[4] = height;
  for (std::uint32_t i = 0U; i < pm4_xe_swap_fetch_words; ++i) {
    packet[5U + i] = fetch_words[i];
  }
  for (std::uint32_t i = 1U + pm4_xe_swap_payload_dwords; i < pm4_xe_swap_packet_dwords; ++i) {
    packet[i] = pm4_type2_nop_word;
  }
  return packet;
}

// PM4_VIZ_QUERY word 0 encoding/decoding helpers.
[[nodiscard]] constexpr std::uint32_t Pm4GetVizQueryId(std::uint32_t word0) noexcept {
  return word0 & pm4_viz_query_id_mask;
}

[[nodiscard]] constexpr bool Pm4GetVizQueryEnd(std::uint32_t word0) noexcept {
  return (word0 & pm4_viz_query_end_bit) != 0U;
}

[[nodiscard]] constexpr std::uint32_t Pm4MakeVizQueryWord(std::uint32_t query_id,
                                                          bool is_end) noexcept {
  return (query_id & pm4_viz_query_id_mask) | (is_end ? pm4_viz_query_end_bit : 0U);
}

// PM4_SET_PREDICATION word 1 encoding/decoding helpers.
[[nodiscard]] constexpr Pm4PredicationOp Pm4GetPredicationOp(std::uint32_t control) noexcept {
  return static_cast<Pm4PredicationOp>((control >> 16U) & 0xFU);
}

[[nodiscard]] constexpr bool Pm4GetPredicationDrawVisible(std::uint32_t control) noexcept {
  return (control & pm4_predication_draw_visible) != 0U;
}

[[nodiscard]] constexpr bool Pm4GetPredicationContinue(std::uint32_t control) noexcept {
  return (control & pm4_predication_continue) != 0U;
}

[[nodiscard]] constexpr std::uint32_t Pm4MakePredicationControl(
    Pm4PredicationOp op, bool draw_visible = true, bool continue_predication = false) noexcept {
  return (static_cast<std::uint32_t>(op) << 16U) |
         (draw_visible ? pm4_predication_draw_visible : 0U) |
         (continue_predication ? pm4_predication_continue : 0U);
}

[[nodiscard]] constexpr bool Pm4EvaluateCompare(Pm4WaitCompareFunc func, std::uint32_t masked_value,
                                                std::uint32_t reference) noexcept {
  switch (func) {
    case Pm4WaitCompareFunc::kAlwaysFail:
      return false;
    case Pm4WaitCompareFunc::kLessThan:
      return masked_value < reference;
    case Pm4WaitCompareFunc::kLessThanEqual:
      return masked_value <= reference;
    case Pm4WaitCompareFunc::kEqual:
      return masked_value == reference;
    case Pm4WaitCompareFunc::kNotEqual:
      return masked_value != reference;
    case Pm4WaitCompareFunc::kGreaterThanEqual:
      return masked_value >= reference;
    case Pm4WaitCompareFunc::kGreaterThan:
      return masked_value > reference;
    case Pm4WaitCompareFunc::kAlwaysPass:
      return true;
  }
  return false;
}

[[nodiscard]] constexpr std::string_view Pm4OpcodeName(Pm4Opcode opcode) noexcept {
  switch (opcode) {
    case Pm4Opcode::kNop:
      return "PM4_NOP";
    case Pm4Opcode::kSetPredication:
      return "PM4_SET_PREDICATION";
    case Pm4Opcode::kRegRmw:
      return "PM4_REG_RMW";
    case Pm4Opcode::kDrawIndx:
      return "PM4_DRAW_INDX";
    case Pm4Opcode::kVizQuery:
      return "PM4_VIZ_QUERY";
    case Pm4Opcode::kWaitForIdle:
      return "PM4_WAIT_FOR_IDLE";
    case Pm4Opcode::kImLoad:
      return "PM4_IM_LOAD";
    case Pm4Opcode::kImLoadImmediate:
      return "PM4_IM_LOAD_IMMEDIATE";
    case Pm4Opcode::kSetConstant:
      return "PM4_SET_CONSTANT";
    case Pm4Opcode::kLoadAluConstant:
      return "PM4_LOAD_ALU_CONSTANT";
    case Pm4Opcode::kDrawIndxBin:
      return "PM4_DRAW_INDX_BIN";
    case Pm4Opcode::kDrawIndx2Bin:
      return "PM4_DRAW_INDX_2_BIN";
    case Pm4Opcode::kDrawIndx2:
      return "PM4_DRAW_INDX_2";
    case Pm4Opcode::kIndirectBufferPfd:
      return "PM4_INDIRECT_BUFFER_PFD";
    case Pm4Opcode::kInvalidateState:
      return "PM4_INVALIDATE_STATE";
    case Pm4Opcode::kWaitRegMem:
      return "PM4_WAIT_REG_MEM";
    case Pm4Opcode::kMemWrite:
      return "PM4_MEM_WRITE";
    case Pm4Opcode::kRegToMem:
      return "PM4_REG_TO_MEM";
    case Pm4Opcode::kIndirectBuffer:
      return "PM4_INDIRECT_BUFFER";
    case Pm4Opcode::kInterrupt:
      return "PM4_INTERRUPT";
    case Pm4Opcode::kCondExec:
      return "PM4_COND_EXEC";
    case Pm4Opcode::kCondWrite:
      return "PM4_COND_WRITE";
    case Pm4Opcode::kEventWrite:
      return "PM4_EVENT_WRITE";
    case Pm4Opcode::kMeInit:
      return "PM4_ME_INIT";
    case Pm4Opcode::kSetBinMask:
      return "PM4_SET_BIN_MASK";
    case Pm4Opcode::kSetBinSelect:
      return "PM4_SET_BIN_SELECT";
    case Pm4Opcode::kSetConstant2:
      return "PM4_SET_CONSTANT2";
    case Pm4Opcode::kSetShaderConstants:
      return "PM4_SET_SHADER_CONSTANTS";
    case Pm4Opcode::kEventWriteShd:
      return "PM4_EVENT_WRITE_SHD";
    case Pm4Opcode::kEventWriteCfl:
      return "PM4_EVENT_WRITE_CFL";
    case Pm4Opcode::kEventWriteExt:
      return "PM4_EVENT_WRITE_EXT";
    case Pm4Opcode::kEventWriteZpd:
      return "PM4_EVENT_WRITE_ZPD";
    case Pm4Opcode::kContextUpdate:
      return "PM4_CONTEXT_UPDATE";
    case Pm4Opcode::kSetProtectedMode:
      return "PM4_SET_PROTECTED_MODE";
    case Pm4Opcode::kSetBinMaskLo:
      return "PM4_SET_BIN_MASK_LO";
    case Pm4Opcode::kSetBinMaskHi:
      return "PM4_SET_BIN_MASK_HI";
    case Pm4Opcode::kSetBinSelectLo:
      return "PM4_SET_BIN_SELECT_LO";
    case Pm4Opcode::kSetBinSelectHi:
      return "PM4_SET_BIN_SELECT_HI";
    case Pm4Opcode::kXeSwap:
      return "PM4_XE_SWAP";
  }
  return "PM4_UNKNOWN";
}

}  // namespace xello::gpu
