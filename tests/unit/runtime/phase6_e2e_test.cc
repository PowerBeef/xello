// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/apu/audio_system.h"
#include "xmetal/apu/auhal_audio_system.h"
#include "xmetal/apu/xma_context.h"
#include "xmetal/apu/xma_decoder.h"
#include "xmetal/base/bit_ops.h"
#include "xmetal/base/endian.h"
#include "xmetal/bridge/xmetal_bridge.h"
#include "xmetal/cpu/ppc/ppc_context.h"
#include "xmetal/gpu/common/graphics_system.h"
#include "xmetal/hid/gamepad_mapping.h"
#include "xmetal/hid/keyboard_driver.h"
#include "xmetal/hid/mac_input_system.h"
#include "xmetal/hid/xinput_state.h"
#include "xmetal/kernel/kernel_state.h"
#include "xmetal/kernel/xboxkrnl.h"
#include "xmetal/kernel/xex_headers.h"
#include "xmetal/memory/memory.h"
#include "xmetal/runtime/emulator.h"
#include "xmetal/runtime/telemetry.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace {

using xmetal::base::AlignUp;
using xmetal::base::StoreBigEndian;
using xmetal::base::StoreLittleEndian;
using namespace xmetal::kernel;
using namespace xmetal::runtime;

// ============================================================================
// Minimal Big-Endian PPC64 Encoders & Synthetic XEX2 Builder for Phase 6 E2E
// ============================================================================

[[nodiscard]] constexpr std::uint32_t PpcAddi(std::uint32_t rd, std::uint32_t ra,
                                              std::int16_t simm) noexcept {
  return (14U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(simm));
}

[[nodiscard]] constexpr std::uint32_t PpcAddis(std::uint32_t rd, std::uint32_t ra,
                                               std::int16_t simm) noexcept {
  return (15U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(simm));
}

[[nodiscard]] constexpr std::uint32_t PpcOri(std::uint32_t ra, std::uint32_t rs,
                                             std::uint16_t uimm) noexcept {
  return (24U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) | uimm;
}

[[nodiscard]] constexpr std::uint32_t PpcOr(std::uint32_t ra, std::uint32_t rs,
                                            std::uint32_t rb) noexcept {
  return (31U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) | ((rb & 31U) << 11U) |
         (444U << 1U);
}

[[nodiscard]] constexpr std::uint32_t PpcMr(std::uint32_t rd, std::uint32_t rs) noexcept {
  return PpcOr(rd, rs, rs);
}

[[nodiscard]] constexpr std::uint32_t PpcLwz(std::uint32_t rd, std::uint32_t ra,
                                             std::int16_t disp) noexcept {
  return (32U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(disp));
}

[[nodiscard]] constexpr std::uint32_t PpcStw(std::uint32_t rs, std::uint32_t ra,
                                             std::int16_t disp) noexcept {
  return (36U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(disp));
}

[[nodiscard]] constexpr std::uint32_t PpcStd(std::uint32_t rs, std::uint32_t ra,
                                             std::int16_t disp) noexcept {
  return (62U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) |
         (static_cast<std::uint32_t>(static_cast<std::uint16_t>(disp)) & 0xFFFCU);
}

[[nodiscard]] constexpr std::uint32_t PpcStdu(std::uint32_t rs, std::uint32_t ra,
                                              std::int16_t disp) noexcept {
  return PpcStd(rs, ra, disp) | 1U;
}

[[nodiscard]] constexpr std::uint32_t PpcLd(std::uint32_t rd, std::uint32_t ra,
                                            std::int16_t disp) noexcept {
  return (58U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         (static_cast<std::uint32_t>(static_cast<std::uint16_t>(disp)) & 0xFFFCU);
}

[[nodiscard]] constexpr std::uint32_t PpcMflr(std::uint32_t rd) noexcept {
  return (31U << 26U) | ((rd & 31U) << 21U) | (8U << 16U) | (339U << 1U);
}

[[nodiscard]] constexpr std::uint32_t PpcMtlr(std::uint32_t rs) noexcept {
  return (31U << 26U) | ((rs & 31U) << 21U) | (8U << 16U) | (467U << 1U);
}

[[nodiscard]] constexpr std::uint32_t PpcBl(std::uint32_t pc, std::uint32_t target) noexcept {
  const std::uint32_t delta = target - pc;
  return (18U << 26U) | (delta & 0x03FFFFFCU) | 1U;
}

[[nodiscard]] constexpr std::uint32_t PpcCmpwi(std::uint32_t ra, std::int16_t simm) noexcept {
  return (11U << 26U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(simm));
}

[[nodiscard]] constexpr std::uint32_t PpcBeq(std::uint32_t pc, std::uint32_t target) noexcept {
  const std::uint32_t delta = target - pc;
  return (16U << 26U) | (12U << 21U) | (2U << 16U) | (delta & 0xFFFCU);
}

[[nodiscard]] constexpr std::uint32_t PpcBne(std::uint32_t pc, std::uint32_t target) noexcept {
  const std::uint32_t delta = target - pc;
  return (16U << 26U) | (4U << 21U) | (2U << 16U) | (delta & 0xFFFCU);
}

constexpr std::uint32_t k_ppc_blr = 0x4E800020U;

struct PpcCodeWriter {
  std::uint32_t base_va = 0U;
  std::vector<std::uint32_t> words;

  [[nodiscard]] std::uint32_t CurrentPc() const noexcept {
    return base_va + static_cast<std::uint32_t>(words.size() * 4U);
  }

  void Emit(std::uint32_t word) { words.push_back(word); }

  void LoadU32(std::uint32_t rd, std::uint32_t val) {
    const auto hi = static_cast<std::int16_t>((val >> 16U) & 0xFFFFU);
    const auto lo = static_cast<std::uint16_t>(val & 0xFFFFU);
    Emit(PpcAddis(rd, 0U, hi));
    if (lo != 0U) {
      Emit(PpcOri(rd, rd, lo));
    }
  }

  void Call(std::uint32_t target_va) { Emit(PpcBl(CurrentPc(), target_va)); }
};

struct SyntheticImport {
  std::string library;
  std::uint16_t ordinal = 0U;
  std::uint32_t thunk_va = 0U;
};

struct PdataSpec {
  std::uint32_t begin_rva = 0U;
  std::uint32_t insn_count = 0U;
};

constexpr std::uint32_t k_img_base = 0x82000000U;
constexpr std::uint32_t k_img_size = 0xA000U;
constexpr std::uint32_t k_main_rva = 0x1000U;
constexpr std::uint32_t k_audio_cb_rva = 0x1A00U;
constexpr std::uint32_t k_main_va = k_img_base + k_main_rva;
constexpr std::uint32_t k_audio_cb_va = k_img_base + k_audio_cb_rva;
constexpr std::uint32_t k_data_va = k_img_base + 0x4000U;
constexpr std::uint32_t k_phase6_title_id = 0x584D0006U;
constexpr std::uint32_t k_phase6_media_id = 0xA0D10606U;

// Guest RAM addresses inside .data (0x82004000..0x82008FFF).
constexpr std::uint32_t k_speaker_cfg_va = k_data_va + 0x0000U;
constexpr std::uint32_t k_client_idx_va = k_data_va + 0x0004U;
constexpr std::uint32_t k_audio_cb_struct_va = k_data_va + 0x0008U;
constexpr std::uint32_t k_audio_cb_hits_va = k_data_va + 0x0010U;
constexpr std::uint32_t k_xma_ctx_va = k_data_va + 0x0014U;
constexpr std::uint32_t k_xma_create_status_va = k_data_va + 0x0018U;
constexpr std::uint32_t k_xma_init_status_va = k_data_va + 0x001CU;
constexpr std::uint32_t k_xma_enable_status_va = k_data_va + 0x0020U;
constexpr std::uint32_t k_xma_disable_status_va = k_data_va + 0x0024U;
constexpr std::uint32_t k_xma_release_status_va = k_data_va + 0x0028U;
constexpr std::uint32_t k_xma_pkt_meta_va = k_data_va + 0x0030U;
constexpr std::uint32_t k_xma_write_off_va = k_data_va + 0x0034U;
constexpr std::uint32_t k_xma_read_off_va = k_data_va + 0x0038U;
constexpr std::uint32_t k_xma_still_valid_va = k_data_va + 0x003CU;
constexpr std::uint32_t k_xaudio_reg_status_va = k_data_va + 0x0040U;
constexpr std::uint32_t k_xaudio_sub_status_va = k_data_va + 0x0044U;
constexpr std::uint32_t k_xaudio_unreg_status_va = k_data_va + 0x0048U;
constexpr std::uint32_t k_input_caps_status_va = k_data_va + 0x0050U;
constexpr std::uint32_t k_input_get_status_va = k_data_va + 0x0054U;
constexpr std::uint32_t k_input_set_status_va = k_data_va + 0x0058U;
constexpr std::uint32_t k_input_state_va = k_data_va + 0x0060U;
constexpr std::uint32_t k_input_caps_va = k_data_va + 0x0070U;
constexpr std::uint32_t k_input_vib_va = k_data_va + 0x0090U;
constexpr std::uint32_t k_delay_interval_va = k_data_va + 0x0098U;
constexpr std::uint32_t k_completion_sentinel_va = k_data_va + 0x00A0U;

constexpr std::uint32_t k_xma_init_struct_va = k_data_va + 0x0100U;
constexpr std::uint32_t k_xma_in_pkt_va = k_data_va + 0x0800U;      // 2,048 B XMA2 input packet
constexpr std::uint32_t k_xma_out_buf_va = k_data_va + 0x1000U;     // 4,096 B XMA decoded PCM16
constexpr std::uint32_t k_xaudio_samples_va = k_data_va + 0x2000U;  // 6,144 B XAudio float32 frame

constexpr std::uint32_t k_done_sentinel = 0x50483621U;  // "PH6!"

void WriteBitToPacket(std::array<std::uint8_t, xmetal::apu::xma_packet_size_bytes>& pkt,
                      std::uint32_t bit_index, std::uint32_t bit_val) noexcept {
  const std::uint32_t byte_idx = bit_index >> 3U;
  const std::uint32_t shift = 7U - (bit_index & 7U);
  if (bit_val != 0U) {
    pkt[byte_idx] |= static_cast<std::uint8_t>(1U << shift);
  } else {
    pkt[byte_idx] &= static_cast<std::uint8_t>(~(1U << shift));
  }
}

void WriteBitsToPacket(std::array<std::uint8_t, xmetal::apu::xma_packet_size_bytes>& pkt,
                       std::uint32_t* cursor, std::uint32_t value, std::uint32_t count) noexcept {
  for (std::uint32_t i = 0U; i < count; ++i) {
    const std::uint32_t bit = (value >> (count - 1U - i)) & 1U;
    WriteBitToPacket(pkt, (*cursor)++, bit);
  }
}

[[nodiscard]] std::array<std::uint8_t, xmetal::apu::xma_packet_size_bytes> MakeValidXma2Packet(
    std::uint8_t metadata) noexcept {
  std::array<std::uint8_t, xmetal::apu::xma_packet_size_bytes> pkt{};
  const xmetal::apu::XmaPacketHeader hdr{
      .frame_count = 2U,
      .frame_offset_in_bits = 0U,
      .packet_metadata = static_cast<std::uint8_t>(metadata & 0x07U),
      .packet_skip_count = xmetal::apu::xma_packet_skip_eos,
  };
  StoreBigEndian<std::uint32_t>(pkt.data(), xmetal::apu::PackXmaPacketHeader(hdr));

  std::uint32_t cur = xmetal::apu::xma_packet_header_bits;
  const auto emit_mono_frame = [&](bool more_frames) {
    WriteBitsToPacket(pkt, &cur, 31U, 15U);  // 15-bit frame length prefix
    WriteBitsToPacket(pkt, &cur, 1U, 1U);    // fixed_channel_layout = 1
    WriteBitsToPacket(pkt, &cur, 0U, 1U);    // subframe_len = 512
    WriteBitsToPacket(pkt, &cur, 0U, 8U);    // drc_gain = 0
    WriteBitsToPacket(pkt, &cur, 0U, 5U);    // has_trim/ext/reserved/transmit_coefs/pad
    WriteBitsToPacket(pkt, &cur, more_frames ? 1U : 0U, 1U);
  };
  emit_mono_frame(true);
  emit_mono_frame(false);
  WriteBitsToPacket(pkt, &cur, xmetal::apu::xma_end_of_stream_sentinel, 15U);
  return pkt;
}

std::vector<std::byte> WrapPeIntoXex2(std::vector<std::byte> pe,
                                      std::vector<SyntheticImport>& imports,
                                      const std::vector<PdataSpec>& pdatas) {
  auto* pe_u8 = reinterpret_cast<std::uint8_t*>(pe.data());

  StoreLittleEndian<std::uint16_t>(pe_u8 + 0x00U, 0x5A4DU);
  constexpr std::uint32_t k_pe_off = 0x80U;
  StoreLittleEndian<std::uint32_t>(pe_u8 + 0x3CU, k_pe_off);
  StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_off, 0x00004550U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 4U, 0x01F2U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 6U, 4U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 20U, 0xE0U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 22U, 0x0102U);

  const std::size_t opt_off = k_pe_off + 24U;
  StoreLittleEndian<std::uint16_t>(pe_u8 + opt_off + 0U, 0x010BU);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 16U, k_main_rva);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 28U, k_img_base);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 56U, k_img_size);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 92U, 16U);

  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 0U, 0x9000U);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 4U,
                                   static_cast<std::uint32_t>(pdatas.size() * 8U));

  const auto write_sec = [&](std::size_t idx, std::string_view name, std::uint32_t va,
                             std::uint32_t sz, std::uint32_t chars) {
    std::uint8_t* s = pe_u8 + opt_off + 0xE0U + (idx * 40U);
    const std::size_t copy_len = std::min<std::size_t>(name.size(), 8U);
    std::copy_n(reinterpret_cast<const std::uint8_t*>(name.data()), copy_len, s);
    StoreLittleEndian<std::uint32_t>(s + 8U, sz);
    StoreLittleEndian<std::uint32_t>(s + 12U, va);
    StoreLittleEndian<std::uint32_t>(s + 16U, sz);
    StoreLittleEndian<std::uint32_t>(s + 20U, va);
    StoreLittleEndian<std::uint32_t>(s + 36U, chars);
  };
  write_sec(0U, ".text", 0x1000U, 0x2000U, 0x60000020U);
  write_sec(1U, ".rdata", 0x3000U, 0x1000U, 0x40000040U);
  write_sec(2U, ".data", 0x4000U, 0x5000U, 0xC0000040U);
  write_sec(3U, ".pdata", 0x9000U, 0x1000U, 0x40000040U);

  for (std::size_t i = 0U; i < pdatas.size(); ++i) {
    std::uint8_t* p = pe_u8 + 0x9000U + (i * 8U);
    StoreBigEndian<std::uint32_t>(p + 0U, k_img_base + pdatas[i].begin_rva);
    const std::uint32_t packed = 1U | ((pdatas[i].insn_count & 0x3FFFFFU) << 8U) | (1U << 30U);
    StoreBigEndian<std::uint32_t>(p + 4U, packed);
  }

  std::vector<std::string> unique_libs;
  const auto get_lib_idx = [&](const std::string& lib) -> std::uint16_t {
    for (std::size_t i = 0U; i < unique_libs.size(); ++i) {
      if (unique_libs[i] == lib) {
        return static_cast<std::uint16_t>(i);
      }
    }
    unique_libs.push_back(lib);
    return static_cast<std::uint16_t>(unique_libs.size() - 1U);
  };

  std::vector<std::vector<std::uint32_t>> records_by_lib;
  std::uint32_t next_iat_rva = 0x3000U;
  std::uint32_t next_thunk_rva = 0x2000U;
  for (SyntheticImport& imp : imports) {
    const std::uint16_t lib_idx = get_lib_idx(imp.library);
    if (records_by_lib.size() <= lib_idx) {
      records_by_lib.resize(static_cast<std::size_t>(lib_idx) + 1U);
    }
    const std::uint32_t iat_va = k_img_base + next_iat_rva;
    const std::uint32_t thunk_va = k_img_base + next_thunk_rva;
    imp.thunk_va = thunk_va;
    StoreBigEndian<std::uint32_t>(
        pe_u8 + next_iat_rva,
        (0x00U << 24U) | (static_cast<std::uint32_t>(lib_idx) << 16U) | imp.ordinal);
    StoreBigEndian<std::uint32_t>(
        pe_u8 + next_thunk_rva,
        (0x01U << 24U) | (static_cast<std::uint32_t>(lib_idx) << 16U) | imp.ordinal);
    records_by_lib[lib_idx].push_back(iat_va);
    records_by_lib[lib_idx].push_back(thunk_va);
    next_iat_rva += 4U;
    next_thunk_rva += 16U;
  }

  std::vector<std::byte> hdr;
  const auto append_zeros = [&](std::size_t n) -> std::size_t {
    const std::size_t off = hdr.size();
    hdr.resize(off + n, std::byte{0});
    return off;
  };
  const auto align_hdr = [&](std::size_t align) {
    hdr.resize(AlignUp<std::size_t>(hdr.size(), align), std::byte{0});
  };

  constexpr std::uint32_t k_opt_count = 7U;
  (void)append_zeros(sizeof(Xex2RawHeader) + (k_opt_count * sizeof(Xex2RawOptHeader)));
  std::vector<Xex2OptHeader> opts;
  const auto add_opt = [&](Xex2OptHeaderKey key, std::uint32_t val) {
    opts.push_back(Xex2OptHeader{.key = static_cast<std::uint32_t>(key), .value = val});
  };

  align_hdr(4U);
  const auto fmt_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(8U);
  StoreBigEndian<std::uint32_t>(hdr.data() + fmt_off + 0U, 8U);
  StoreBigEndian<std::uint16_t>(hdr.data() + fmt_off + 4U,
                                static_cast<std::uint16_t>(Xex2EncryptionType::kNotEncrypted));
  StoreBigEndian<std::uint16_t>(hdr.data() + fmt_off + 6U,
                                static_cast<std::uint16_t>(Xex2CompressionType::kNone));
  add_opt(Xex2OptHeaderKey::kBaseFileFormat, fmt_off);

  add_opt(Xex2OptHeaderKey::kEntryPoint, k_main_va);
  add_opt(Xex2OptHeaderKey::kImageBaseAddress, k_img_base);
  add_opt(Xex2OptHeaderKey::kDefaultStackSize, 0x20000U);

  align_hdr(4U);
  const auto exec_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(Xex2RawExecutionInfo));
  const std::uint32_t ver_raw = (2U << 28U) | (17559U << 8U);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x00U, k_phase6_media_id);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x04U, ver_raw);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x08U, ver_raw);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x0CU, k_phase6_title_id);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x14U, k_phase6_title_id);
  add_opt(Xex2OptHeaderKey::kExecutionInfo, exec_off);

  align_hdr(4U);
  const auto pe_name_off = static_cast<std::uint32_t>(hdr.size());
  constexpr std::string_view pe_name = "xmetal_phase6_e2e.exe";
  const auto pe_name_sz =
      AlignUp<std::uint32_t>(static_cast<std::uint32_t>(4U + pe_name.size() + 1U), 4U);
  (void)append_zeros(pe_name_sz);
  StoreBigEndian<std::uint32_t>(hdr.data() + pe_name_off, pe_name_sz);
  std::memcpy(hdr.data() + pe_name_off + 4U, pe_name.data(), pe_name.size());
  add_opt(Xex2OptHeaderKey::kOriginalPeName, pe_name_off);

  align_hdr(4U);
  const auto imp_off = static_cast<std::uint32_t>(hdr.size());
  std::vector<std::byte> str_tbl;
  for (const std::string& lib : unique_libs) {
    const std::size_t off = str_tbl.size();
    const auto padded = AlignUp<std::size_t>(lib.size() + 1U, 4U);
    str_tbl.resize(off + padded, std::byte{0});
    std::memcpy(str_tbl.data() + off, lib.c_str(), lib.size() + 1U);
  }
  std::vector<std::byte> lib_entries;
  for (std::size_t li = 0U; li < unique_libs.size(); ++li) {
    const auto& recs = records_by_lib[li];
    const auto entry_sz = static_cast<std::uint32_t>(0x28U + (recs.size() * 4U));
    const std::size_t off = lib_entries.size();
    lib_entries.resize(off + entry_sz, std::byte{0});
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x00U, entry_sz);
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x18U, static_cast<std::uint32_t>(li));
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x1CU, ver_raw);
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x20U, ver_raw);
    StoreBigEndian<std::uint16_t>(lib_entries.data() + off + 0x24U, static_cast<std::uint16_t>(li));
    StoreBigEndian<std::uint16_t>(lib_entries.data() + off + 0x26U,
                                  static_cast<std::uint16_t>(recs.size()));
    for (std::size_t r = 0U; r < recs.size(); ++r) {
      StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x28U + (r * 4U), recs[r]);
    }
  }
  const auto imp_total = static_cast<std::uint32_t>(12U + str_tbl.size() + lib_entries.size());
  (void)append_zeros(imp_total);
  StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 0U, imp_total);
  StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 4U,
                                static_cast<std::uint32_t>(str_tbl.size()));
  StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 8U,
                                static_cast<std::uint32_t>(unique_libs.size()));
  if (!str_tbl.empty()) {
    std::memcpy(hdr.data() + imp_off + 12U, str_tbl.data(), str_tbl.size());
  }
  if (!lib_entries.empty()) {
    std::memcpy(hdr.data() + imp_off + 12U + str_tbl.size(), lib_entries.data(),
                lib_entries.size());
  }
  add_opt(Xex2OptHeaderKey::kImportLibraries, imp_off);
  REQUIRE(opts.size() == k_opt_count);

  align_hdr(16U);
  const auto sec_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(Xex2RawSecurityInfo));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x000U, sizeof(Xex2RawSecurityInfo));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x004U, k_img_size);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x10CU,
                                static_cast<std::uint32_t>(Xex2ImageFlags::kPageSize4KB));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x110U, k_img_base);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x128U,
                                static_cast<std::uint32_t>(unique_libs.size()));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x178U, 0xFFFFFFFFU);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x17CU, 0x000000FFU);

  align_hdr(0x100U);
  const auto pe_data_offset = static_cast<std::uint32_t>(hdr.size());

  StoreBigEndian<std::uint32_t>(hdr.data() + 0x00U, kXex2Magic);
  StoreBigEndian<std::uint32_t>(
      hdr.data() + 0x04U,
      static_cast<std::uint32_t>(Xex2ModuleFlags::kTitle | Xex2ModuleFlags::kUserMode));
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x08U, pe_data_offset);
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x10U, sec_off);
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x14U, k_opt_count);
  for (std::size_t i = 0U; i < opts.size(); ++i) {
    const std::size_t off = sizeof(Xex2RawHeader) + (i * sizeof(Xex2RawOptHeader));
    StoreBigEndian<std::uint32_t>(hdr.data() + off + 0U, opts[i].key);
    StoreBigEndian<std::uint32_t>(hdr.data() + off + 4U, opts[i].value);
  }

  hdr.insert(hdr.end(), pe.begin(), pe.end());
  return hdr;
}

std::vector<std::byte> BuildPhase6E2eXex2() {
  std::vector<SyntheticImport> imports = {
      {.library = "xboxkrnl.exe", .ordinal = 0x01FFU, .thunk_va = 0U},  // 0: XAudioGetSpeakerConfig
      {.library = "xboxkrnl.exe",
       .ordinal = 0x01F3U,
       .thunk_va = 0U},  // 1: XAudioRegisterRender...
      {.library = "xboxkrnl.exe", .ordinal = 0x01F5U, .thunk_va = 0U},  // 2: XAudioSubmitRender...
      {.library = "xboxkrnl.exe", .ordinal = 0x01F4U, .thunk_va = 0U},  // 3: XAudioUnregister...
      {.library = "xboxkrnl.exe", .ordinal = 0x0224U, .thunk_va = 0U},  // 4: XMACreateContext
      {.library = "xboxkrnl.exe", .ordinal = 0x0225U, .thunk_va = 0U},  // 5: XMAInitializeContext
      {.library = "xboxkrnl.exe", .ordinal = 0x0232U, .thunk_va = 0U},  // 6: XMASetInputBuffer0
      {.library = "xboxkrnl.exe", .ordinal = 0x0234U, .thunk_va = 0U},  // 7: XMAGetPacketMetadata
      {.library = "xboxkrnl.exe",
       .ordinal = 0x022CU,
       .thunk_va = 0U},  // 8: XMASetOutputBufferValid
      {.library = "xboxkrnl.exe", .ordinal = 0x0227U, .thunk_va = 0U},  // 9: XMAEnableContext
      {.library = "xboxkrnl.exe",
       .ordinal = 0x022FU,
       .thunk_va = 0U},  // 10: XMAIsInputBuffer0Valid
      {.library = "xboxkrnl.exe",
       .ordinal = 0x0229U,
       .thunk_va = 0U},  // 11: XMAGetOutputBufferWriteOffset
      {.library = "xboxkrnl.exe",
       .ordinal = 0x022AU,
       .thunk_va = 0U},  // 12: XMASetOutputBufferReadOffset
      {.library = "xboxkrnl.exe",
       .ordinal = 0x022BU,
       .thunk_va = 0U},  // 13: XMAGetOutputBufferReadOffset
      {.library = "xboxkrnl.exe", .ordinal = 0x0235U, .thunk_va = 0U},  // 14: XMABlockWhileInUse
      {.library = "xboxkrnl.exe", .ordinal = 0x0228U, .thunk_va = 0U},  // 15: XMADisableContext
      {.library = "xboxkrnl.exe", .ordinal = 0x0226U, .thunk_va = 0U},  // 16: XMAReleaseContext
      {.library = "xboxkrnl.exe",
       .ordinal = 0x005AU,
       .thunk_va = 0U},                                            // 17: KeDelayExecutionThread
      {.library = "xam.xex", .ordinal = 0x0190U, .thunk_va = 0U},  // 18: XamInputGetCapabilities
      {.library = "xam.xex", .ordinal = 0x0191U, .thunk_va = 0U},  // 19: XamInputGetState
      {.library = "xam.xex", .ordinal = 0x0192U, .thunk_va = 0U},  // 20: XamInputSetState
      {.library = "xboxkrnl.exe",
       .ordinal = 0x001AU,
       .thunk_va = 0U},  // 21: ExTerminateTitleProcess
  };

  const auto thunk = [&](std::size_t idx) -> std::uint32_t {
    return k_img_base + 0x2000U + static_cast<std::uint32_t>(idx * 16U);
  };

  // --- Guest Audio Render DPC callback at k_audio_cb_va ---
  // Increments [k_audio_cb_hits_va] and returns.
  PpcCodeWriter audio_cb{.base_va = k_audio_cb_va, .words = {}};
  audio_cb.LoadU32(6U, k_audio_cb_hits_va);
  audio_cb.Emit(PpcLwz(7U, 6U, 0));
  audio_cb.Emit(PpcAddi(7U, 7U, 1));
  audio_cb.Emit(PpcStw(7U, 6U, 0));
  audio_cb.Emit(k_ppc_blr);

  // --- MainThread at k_main_va ---
  PpcCodeWriter main{.base_va = k_main_va, .words = {}};
  main.Emit(PpcMflr(0U));
  main.Emit(PpcStdu(1U, 1U, -0xA0));
  main.Emit(PpcStd(0U, 1U, 0x90));
  main.Emit(PpcStd(27U, 1U, 0x78));
  main.Emit(PpcStd(28U, 1U, 0x80));
  main.Emit(PpcStd(29U, 1U, 0x88));

  // 1. XAudioGetSpeakerConfig(&k_speaker_cfg_va)
  main.LoadU32(3U, k_speaker_cfg_va);
  main.Call(thunk(0U));

  // 2. XAudioRegisterRenderDriverClient(&k_audio_cb_struct_va, &k_client_idx_va)
  main.LoadU32(3U, k_audio_cb_struct_va);
  main.LoadU32(4U, k_client_idx_va);
  main.Call(thunk(1U));
  main.LoadU32(29U, k_xaudio_reg_status_va);
  main.Emit(PpcStw(3U, 29U, 0));

  // 3. XMACreateContext(&k_xma_ctx_va)
  main.LoadU32(3U, k_xma_ctx_va);
  main.Call(thunk(4U));
  main.LoadU32(29U, k_xma_create_status_va);
  main.Emit(PpcStw(3U, 29U, 0));

  // Load xma_ctx into r27.
  main.LoadU32(29U, k_xma_ctx_va);
  main.Emit(PpcLwz(27U, 29U, 0));

  // 4. XMAInitializeContext(xma_ctx, &k_xma_init_struct_va)
  main.Emit(PpcMr(3U, 27U));
  main.LoadU32(4U, k_xma_init_struct_va);
  main.Call(thunk(5U));
  main.LoadU32(29U, k_xma_init_status_va);
  main.Emit(PpcStw(3U, 29U, 0));

  // 5. XMASetInputBuffer0(xma_ctx, k_xma_in_pkt_va, 1)
  main.Emit(PpcMr(3U, 27U));
  main.LoadU32(4U, k_xma_in_pkt_va);
  main.Emit(PpcAddi(5U, 0U, 1));
  main.Call(thunk(6U));

  // 6. XMAGetPacketMetadata(xma_ctx) -> store in k_xma_pkt_meta_va
  main.Emit(PpcMr(3U, 27U));
  main.Call(thunk(7U));
  main.LoadU32(29U, k_xma_pkt_meta_va);
  main.Emit(PpcStw(3U, 29U, 0));

  // 7. XMASetOutputBufferValid(xma_ctx) + XMAEnableContext(xma_ctx)
  main.Emit(PpcMr(3U, 27U));
  main.Call(thunk(8U));

  main.Emit(PpcMr(3U, 27U));
  main.Call(thunk(9U));
  main.LoadU32(29U, k_xma_enable_status_va);
  main.Emit(PpcStw(3U, 29U, 0));

  // 8. Bounded poll loop waiting for live libavcodec.dylib XmaDecoder worker to decode the packet.
  main.Emit(PpcAddi(28U, 0U, 500));
  const std::uint32_t poll_loop_pc = main.CurrentPc();
  main.Emit(PpcMr(3U, 27U));
  main.Call(thunk(10U));  // XMAIsInputBuffer0Valid(xma_ctx)
  main.Emit(PpcCmpwi(3U, 0));
  const std::size_t beq_done_idx = main.words.size();
  main.Emit(0U);  // Patched below with beq poll_done_pc

  // KeDelayExecutionThread(0, 0, &k_delay_interval_va) (1 ms)
  main.Emit(PpcAddi(3U, 0U, 0));
  main.Emit(PpcAddi(4U, 0U, 0));
  main.LoadU32(5U, k_delay_interval_va);
  main.Call(thunk(17U));
  main.Emit(PpcAddi(28U, 28U, -1));
  main.Emit(PpcCmpwi(28U, 0));
  main.Emit(PpcBne(main.CurrentPc(), poll_loop_pc));

  const std::uint32_t poll_done_pc = main.CurrentPc();
  main.words[beq_done_idx] =
      PpcBeq(k_main_va + static_cast<std::uint32_t>(beq_done_idx * 4U), poll_done_pc);

  // Record final XMAIsInputBuffer0Valid + write/read offsets.
  main.Emit(PpcMr(3U, 27U));
  main.Call(thunk(10U));
  main.LoadU32(29U, k_xma_still_valid_va);
  main.Emit(PpcStw(3U, 29U, 0));

  main.Emit(PpcMr(3U, 27U));
  main.Call(thunk(11U));  // XMAGetOutputBufferWriteOffset
  main.LoadU32(29U, k_xma_write_off_va);
  main.Emit(PpcStw(3U, 29U, 0));

  // XMASetOutputBufferReadOffset(xma_ctx, write_off)
  main.Emit(PpcMr(4U, 3U));
  main.Emit(PpcMr(3U, 27U));
  main.Call(thunk(12U));

  main.Emit(PpcMr(3U, 27U));
  main.Call(thunk(13U));  // XMAGetOutputBufferReadOffset
  main.LoadU32(29U, k_xma_read_off_va);
  main.Emit(PpcStw(3U, 29U, 0));

  // XMABlockWhileInUse + XMADisableContext + XMAReleaseContext
  main.Emit(PpcMr(3U, 27U));
  main.Call(thunk(14U));

  main.Emit(PpcMr(3U, 27U));
  main.Call(thunk(15U));
  main.LoadU32(29U, k_xma_disable_status_va);
  main.Emit(PpcStw(3U, 29U, 0));

  main.Emit(PpcMr(3U, 27U));
  main.Call(thunk(16U));
  main.LoadU32(29U, k_xma_release_status_va);
  main.Emit(PpcStw(3U, 29U, 0));

  // 9. Submit 4 live 6-ch x 256-sample XAudio2 frames through AuhalAudioSystem!
  main.Emit(PpcAddi(28U, 0U, 4));
  const std::uint32_t sub_loop_pc = main.CurrentPc();
  main.LoadU32(29U, k_client_idx_va);
  main.Emit(PpcLwz(3U, 29U, 0));
  main.LoadU32(4U, k_xaudio_samples_va);
  main.Call(thunk(2U));
  main.LoadU32(29U, k_xaudio_sub_status_va);
  main.Emit(PpcStw(3U, 29U, 0));
  main.Emit(PpcAddi(28U, 28U, -1));
  main.Emit(PpcCmpwi(28U, 0));
  main.Emit(PpcBne(main.CurrentPc(), sub_loop_pc));

  // XAudioUnregisterRenderDriverClient(client_idx)
  main.LoadU32(29U, k_client_idx_va);
  main.Emit(PpcLwz(3U, 29U, 0));
  main.Call(thunk(3U));
  main.LoadU32(29U, k_xaudio_unreg_status_va);
  main.Emit(PpcStw(3U, 29U, 0));

  // 10. XamInputGetCapabilities(0, 1, &k_input_caps_va)
  main.Emit(PpcAddi(3U, 0U, 0));
  main.Emit(PpcAddi(4U, 0U, 1));
  main.LoadU32(5U, k_input_caps_va);
  main.Call(thunk(18U));
  main.LoadU32(29U, k_input_caps_status_va);
  main.Emit(PpcStw(3U, 29U, 0));

  // 11. XamInputGetState(0, 0, &k_input_state_va)
  main.Emit(PpcAddi(3U, 0U, 0));
  main.Emit(PpcAddi(4U, 0U, 0));
  main.LoadU32(5U, k_input_state_va);
  main.Call(thunk(19U));
  main.LoadU32(29U, k_input_get_status_va);
  main.Emit(PpcStw(3U, 29U, 0));

  // 12. XamInputSetState(0, 0, &k_input_vib_va, 0) (dual-motor rumble!)
  main.Emit(PpcAddi(3U, 0U, 0));
  main.Emit(PpcAddi(4U, 0U, 0));
  main.LoadU32(5U, k_input_vib_va);
  main.Emit(PpcAddi(6U, 0U, 0));
  main.Call(thunk(20U));
  main.LoadU32(29U, k_input_set_status_va);
  main.Emit(PpcStw(3U, 29U, 0));

  // 13. Write completion sentinel & terminate cleanly.
  main.LoadU32(4U, k_done_sentinel);
  main.LoadU32(29U, k_completion_sentinel_va);
  main.Emit(PpcStw(4U, 29U, 0));

  main.Emit(PpcAddi(3U, 0U, 0));
  main.Call(thunk(21U));

  main.Emit(PpcAddi(3U, 0U, 0));
  main.Emit(PpcLd(29U, 1U, 0x88));
  main.Emit(PpcLd(28U, 1U, 0x80));
  main.Emit(PpcLd(27U, 1U, 0x78));
  main.Emit(PpcLd(0U, 1U, 0x90));
  main.Emit(PpcAddi(1U, 1U, 0xA0));
  main.Emit(PpcMtlr(0U));
  main.Emit(k_ppc_blr);

  // Assemble PE32 image sections.
  std::vector<std::byte> pe(k_img_size, std::byte{0});
  auto* pe_u8 = reinterpret_cast<std::uint8_t*>(pe.data());

  for (std::size_t i = 0U; i < main.words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(pe_u8 + k_main_rva + (i * 4U), main.words[i]);
  }
  for (std::size_t i = 0U; i < audio_cb.words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(pe_u8 + k_audio_cb_rva + (i * 4U), audio_cb.words[i]);
  }

  // .data initialization: audio callback struct, XMA_CONTEXT_INIT, valid XMA2 packet, XAudio frame,
  // vibration command, and 1 ms KeDelayExecutionThread interval.
  StoreBigEndian<std::uint32_t>(pe_u8 + (k_audio_cb_struct_va - k_img_base) + 0U, k_audio_cb_va);
  StoreBigEndian<std::uint32_t>(pe_u8 + (k_audio_cb_struct_va - k_img_base) + 4U, 0x41554436U);

  const std::uint32_t init_off = k_xma_init_struct_va - k_img_base;
  StoreBigEndian<std::uint32_t>(pe_u8 + init_off + 0x14U, k_xma_out_buf_va);  // output_buffer_ptr
  StoreBigEndian<std::uint32_t>(pe_u8 + init_off + 0x18U,
                                16U);  // output_buffer_block_count (16*256=4096 B)
  StoreBigEndian<std::uint32_t>(pe_u8 + init_off + 0x20U, 8U);  // subframe_decode_count
  StoreBigEndian<std::uint32_t>(pe_u8 + init_off + 0x24U, 1U);  // channel_count (mono)
  StoreBigEndian<std::uint32_t>(pe_u8 + init_off + 0x28U, 3U);  // sample_rate (48 kHz)

  const auto xma2_pkt = MakeValidXma2Packet(/*metadata=*/5U);
  std::memcpy(pe_u8 + (k_xma_in_pkt_va - k_img_base), xma2_pkt.data(), xma2_pkt.size());

  // 6-ch x 256-sample big-endian float32 sine wave for XAudioSubmitRenderDriverFrame.
  for (std::uint32_t ch = 0U; ch < xmetal::apu::xaudio_channels; ++ch) {
    for (std::uint32_t i = 0U; i < xmetal::apu::xaudio_frame_samples; ++i) {
      const float s = (ch < 2U) ? (0.2F * std::sin(0.1F * static_cast<float>(i))) : 0.0F;
      const std::size_t idx =
          (static_cast<std::size_t>(ch) * xmetal::apu::xaudio_frame_samples) + i;
      StoreBigEndian<float>(pe_u8 + (k_xaudio_samples_va - k_img_base) + (idx * sizeof(float)), s);
    }
  }

  StoreBigEndian<std::uint16_t>(pe_u8 + (k_input_vib_va - k_img_base) + 0U, 0x8000U);
  StoreBigEndian<std::uint16_t>(pe_u8 + (k_input_vib_va - k_img_base) + 2U, 0x4000U);
  StoreBigEndian<std::int64_t>(pe_u8 + (k_delay_interval_va - k_img_base), -10000LL);  // 1 ms

  const std::vector<PdataSpec> pdatas = {
      {.begin_rva = k_main_rva, .insn_count = static_cast<std::uint32_t>(main.words.size())},
      {.begin_rva = k_audio_cb_rva,
       .insn_count = static_cast<std::uint32_t>(audio_cb.words.size())},
  };
  return WrapPeIntoXex2(std::move(pe), imports, pdatas);
}

[[nodiscard]] xmetal::cpu::ppc::PPCContext MakeKernelCtx(
    std::initializer_list<std::uint64_t> args) {
  xmetal::cpu::ppc::PPCContext ctx{};
  std::size_t idx = 3U;
  for (const std::uint64_t val : args) {
    if (idx <= 10U) {
      ctx.r[idx++] = val;
    }
  }
  return ctx;
}

}  // namespace

TEST_CASE("Phase 6 E2E synthetic PPC64 XEX2 runs on live AUHAL + XMA2 + GameController/Keyboard",
          "[runtime][phase6][e2e]") {
  REQUIRE(xmetal::apu::HasXma2Decoder());

  const std::vector<std::byte> xex_bytes = BuildPhase6E2eXex2();

  EmulatorConfig cfg{};
  cfg.gpu_backend = GpuBackendKind::kNull;
  cfg.audio_backend = AudioBackendKind::kAuhal;
  cfg.input_backend = InputBackendKind::kGameController;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = true;

  Emulator emulator;
  REQUIRE(emulator.Initialize(cfg));
  REQUIRE(emulator.audio_system() != nullptr);
  REQUIRE(emulator.input_system() != nullptr);
  CHECK(emulator.audio_system()->BackendName() == "auhal");
  CHECK(emulator.input_system()->BackendName() == "gamecontroller");

  auto* auhal = dynamic_cast<xmetal::apu::AuhalAudioSystem*>(emulator.audio_system());
  auto* mac_input = dynamic_cast<xmetal::hid::MacInputSystem*>(emulator.input_system());
  REQUIRE(auhal != nullptr);
  REQUIRE(mac_input != nullptr);
  CHECK(auhal->xma_decoder() != nullptr);
  CHECK(auhal->xma_decoder()->IsMmioRegistered());

  // Mute hardware output so automated E2E tests remain completely silent.
  auhal->SetMuted(true);

  // Verify Guide button callback fires end-to-end before launching guest code.
  std::atomic<std::uint32_t> guide_presses{0U};
  std::atomic<std::uint32_t> guide_releases{0U};
  mac_input->SetGuideButtonCallback([&](std::uint32_t /*user_index*/, bool pressed) {
    if (pressed) {
      guide_presses.fetch_add(1U, std::memory_order_acq_rel);
    } else {
      guide_releases.fetch_add(1U, std::memory_order_acq_rel);
    }
  });

  const auto slot0_info = mac_input->GetControllerInfo(0U);
  const bool slot0_is_keyboard = (slot0_info.kind == xmetal::hid::ControllerKind::kKeyboard);
  if (slot0_is_keyboard) {
    (void)mac_input->SetKeyState(xmetal::hid::mac_vk_escape, true);
    (void)mac_input->SetKeyState(xmetal::hid::mac_vk_escape, false);
  } else {
    mac_input->gc_driver().TriggerGuideButtonForTesting(0U, true);
    mac_input->gc_driver().TriggerGuideButtonForTesting(0U, false);
  }
  CHECK(guide_presses.load(std::memory_order_acquire) == 1U);
  CHECK(guide_releases.load(std::memory_order_acquire) == 1U);

  // Hold Button A (Z) + Left Stick +Y (W) on live keyboard fallback so guest XamInputGetState
  // observes authentic live input from MacInputSystem!
  if (slot0_is_keyboard) {
    (void)mac_input->SetKeyState(xmetal::hid::mac_vk_z, true);
    (void)mac_input->SetKeyState(xmetal::hid::mac_vk_w, true);
  } else {
    xmetal::hid::XInputGamepad gp{};
    gp.buttons = xmetal::hid::xinput_button_a;
    gp.thumb_ly = 32767;
    mac_input->SetVirtualState(0U, gp);
  }

  const BootReport report = emulator.LaunchXexBuffer("phase6_e2e.xex", xex_bytes, 5000U);
  INFO("stop_reason=" << report.stop_reason);
  REQUIRE(report.ok);
  CHECK_FALSE(report.crashed);
  CHECK(report.exit_code == 0U);
  CHECK(report.audio_frames >= 4U);

  const xmetal::memory::Memory& mem = *emulator.memory();
  CHECK(mem.Read<std::uint32_t>(k_completion_sentinel_va) == k_done_sentinel);
  CHECK(mem.Read<std::uint32_t>(k_speaker_cfg_va) == xmetal::apu::default_speaker_config);
  CHECK(mem.Read<std::uint32_t>(k_xaudio_reg_status_va) == x_status_success);
  CHECK(mem.Read<std::uint32_t>(k_xaudio_sub_status_va) == x_status_success);
  CHECK(mem.Read<std::uint32_t>(k_xaudio_unreg_status_va) == x_status_success);

  // Verify live XMA2 hardware decode via xboxkrnl XMA* -> XmaDecoder -> libavcodec.dylib!
  CHECK(mem.Read<std::uint32_t>(k_xma_create_status_va) == x_status_success);
  CHECK(mem.Read<std::uint32_t>(k_xma_init_status_va) == x_status_success);
  CHECK(mem.Read<std::uint32_t>(k_xma_enable_status_va) == x_status_success);
  CHECK(mem.Read<std::uint32_t>(k_xma_disable_status_va) == x_status_success);
  CHECK(mem.Read<std::uint32_t>(k_xma_release_status_va) == x_status_success);
  CHECK(mem.Read<std::uint32_t>(k_xma_pkt_meta_va) == 5U);
  CHECK(mem.Read<std::uint32_t>(k_xma_still_valid_va) == 0U);
  const std::uint32_t xma_write_off = mem.Read<std::uint32_t>(k_xma_write_off_va);
  const std::uint32_t xma_read_off = mem.Read<std::uint32_t>(k_xma_read_off_va);
  CHECK(xma_write_off > 0U);
  CHECK(xma_read_off == xma_write_off);

  const auto xma_stats = auhal->xma_decoder()->CaptureStats();
  CHECK(xma_stats.frames_decoded >= 2U);
  CHECK(xma_stats.subframes_written > 0U);
  CHECK(xma_stats.muted_contexts == 0U);

  // Verify guest XamInputGetCapabilities, XamInputGetState (live keyboard), & XamInputSetState.
  CHECK(mem.Read<std::uint32_t>(k_input_caps_status_va) == 0U);
  CHECK(mem.Read<std::uint32_t>(k_input_get_status_va) == 0U);
  CHECK(mem.Read<std::uint32_t>(k_input_set_status_va) == 0U);

  const auto guest_buttons = mem.Read<std::uint16_t>(k_input_state_va + 4U);
  const auto guest_thumb_ly = mem.Read<std::int16_t>(k_input_state_va + 10U);
  CHECK((guest_buttons & xmetal::hid::xinput_button_a) != 0U);
  CHECK(guest_thumb_ly > 20000);

  const xmetal::hid::XInputVibration last_vib = mac_input->GetLastVibration(0U);
  CHECK(last_vib.left_motor_speed == 0x8000U);
  CHECK(last_vib.right_motor_speed == 0x4000U);

  // Verify live Emulator::CaptureTelemetry() exposes all Phase 6 APU & HID metrics.
  const TelemetrySnapshot telem = emulator.CaptureTelemetry();
  CHECK(telem.title_id == k_phase6_title_id);
  CHECK(telem.audio_frames >= 4U);
  CHECK(telem.xma_frames_decoded >= 2U);
  CHECK(telem.xma_muted_contexts == 0U);
  CHECK(telem.connected_controllers >= 1U);
  CHECK(telem.input_poll_max_us < 4000.0);

  if (slot0_is_keyboard) {
    (void)mac_input->SetKeyState(xmetal::hid::mac_vk_z, false);
    (void)mac_input->SetKeyState(xmetal::hid::mac_vk_w, false);
  } else {
    mac_input->ClearVirtualState(0U);
  }
  mac_input->SetGuideButtonCallback(nullptr);

  // Verify clean teardown and deterministic re-initialization (0 leaked threads/MMIO hooks).
  emulator.Shutdown();
  CHECK_FALSE(emulator.IsInitialized());
  CHECK(emulator.audio_system() == nullptr);
  CHECK(emulator.input_system() == nullptr);
  CHECK(emulator.memory() == nullptr);

  REQUIRE(emulator.Initialize(cfg));
  CHECK(emulator.IsInitialized());
  auto* auhal2 = dynamic_cast<xmetal::apu::AuhalAudioSystem*>(emulator.audio_system());
  REQUIRE(auhal2 != nullptr);
  CHECK(auhal2->xma_decoder()->IsMmioRegistered());
  emulator.Shutdown();
  CHECK_FALSE(emulator.IsInitialized());
}

TEST_CASE("xboxkrnl XMA ordinals delegate all 21 operations cleanly to live XmaDecoder",
          "[runtime][phase6][xma]") {
  EmulatorConfig cfg{};
  cfg.gpu_backend = GpuBackendKind::kNull;
  cfg.audio_backend = AudioBackendKind::kAuhal;
  cfg.input_backend = InputBackendKind::kNull;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;

  Emulator emulator;
  REQUIRE(emulator.Initialize(cfg));
  auto* auhal = dynamic_cast<xmetal::apu::AuhalAudioSystem*>(emulator.audio_system());
  REQUIRE(auhal != nullptr);
  auhal->SetMuted(true);

  xmetal::memory::Memory& mem = *emulator.memory();
  KernelState& ks = *emulator.kernel_state();

  const std::uint32_t scratch =
      mem.AllocatePhysical(0x10000U, 4096U, xmetal::memory::PageAccess::kReadWrite);
  REQUIRE(scratch != 0U);

  const std::uint32_t out_ctx_va = scratch + 0x0000U;
  const std::uint32_t init_va = scratch + 0x0100U;
  const std::uint32_t loop_va = scratch + 0x0200U;
  const std::uint32_t buf0_va = scratch + 0x1000U;
  const std::uint32_t buf1_va = scratch + 0x2000U;
  const std::uint32_t out_buf_va = scratch + 0x3000U;

  const auto pkt = MakeValidXma2Packet(/*metadata=*/3U);
  mem.CopyToGuest(buf0_va, pkt.data(), pkt.size());
  mem.CopyToGuest(buf1_va, pkt.data(), pkt.size());

  // 1. Create & Initialize context with live XmaDecoder.
  auto ctx = MakeKernelCtx({out_ctx_va});
  xboxkrnl::XMACreateContext(ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const std::uint32_t xma_ctx = mem.Read<std::uint32_t>(out_ctx_va);
  REQUIRE(xma_ctx != 0U);

  mem.Write<std::uint32_t>(init_va + 0x14U, out_buf_va);
  mem.Write<std::uint32_t>(init_va + 0x18U, 8U);
  mem.Write<std::uint32_t>(init_va + 0x20U, 4U);
  mem.Write<std::uint32_t>(init_va + 0x24U, 2U);      // stereo
  mem.Write<std::uint32_t>(init_va + 0x28U, 44100U);  // Hz -> code 2
  ctx = MakeKernelCtx({xma_ctx, init_va});
  xboxkrnl::XMAInitializeContext(ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  const auto init_data = xmetal::apu::XmaContextData::LoadFromGuest(mem, xma_ctx);
  CHECK(init_data.output_buffer_ptr == out_buf_va);
  CHECK(init_data.output_buffer_block_count == 8U);
  CHECK(init_data.is_stereo);
  CHECK(init_data.sample_rate == 2U);

  // 2. Buffer 0/1 setters, validators, packet metadata, loop data, and read offsets.
  ctx = MakeKernelCtx({xma_ctx, buf0_va, 1U});
  xboxkrnl::XMASetInputBuffer0(ks, ctx);
  ctx = MakeKernelCtx({xma_ctx});
  xboxkrnl::XMAIsInputBuffer0Valid(ks, ctx);
  CHECK(ctx.r[3] == 1ULL);

  ctx = MakeKernelCtx({xma_ctx, buf1_va, 1U});
  xboxkrnl::XMASetInputBuffer1(ks, ctx);
  ctx = MakeKernelCtx({xma_ctx});
  xboxkrnl::XMAIsInputBuffer1Valid(ks, ctx);
  CHECK(ctx.r[3] == 1ULL);

  ctx = MakeKernelCtx({xma_ctx});
  xboxkrnl::XMASetInputBuffer0Valid(ks, ctx);
  ctx = MakeKernelCtx({xma_ctx});
  xboxkrnl::XMASetInputBuffer1Valid(ks, ctx);

  ctx = MakeKernelCtx({xma_ctx});
  xboxkrnl::XMAGetPacketMetadata(ks, ctx);
  CHECK(ctx.r[3] == 3ULL);

  mem.Write<std::uint32_t>(loop_va + 0U, 32U);
  mem.Write<std::uint32_t>(loop_va + 4U, 63U);
  mem.Write<std::uint8_t>(loop_va + 8U, 2U);
  mem.Write<std::uint8_t>(loop_va + 9U, 3U);
  mem.Write<std::uint8_t>(loop_va + 10U, 1U);
  ctx = MakeKernelCtx({xma_ctx, loop_va});
  xboxkrnl::XMASetLoopData(ks, ctx);
  const auto loop_data = xmetal::apu::XmaContextData::LoadFromGuest(mem, xma_ctx);
  CHECK(loop_data.loop_start == 32U);
  CHECK(loop_data.loop_end == 63U);
  CHECK(loop_data.loop_count == 2U);
  CHECK(loop_data.loop_subframe_end == 3U);
  CHECK(loop_data.loop_subframe_start == 1U);

  ctx = MakeKernelCtx({xma_ctx, 64U});
  xboxkrnl::XMASetInputBufferReadOffset(ks, ctx);
  ctx = MakeKernelCtx({xma_ctx});
  xboxkrnl::XMAGetInputBufferReadOffset(ks, ctx);
  CHECK(ctx.r[3] == 64ULL);

  ctx = MakeKernelCtx({xma_ctx});
  xboxkrnl::XMASetOutputBufferValid(ks, ctx);
  ctx = MakeKernelCtx({xma_ctx});
  xboxkrnl::XMAIsOutputBufferValid(ks, ctx);
  CHECK(ctx.r[3] == 1ULL);

  ctx = MakeKernelCtx({xma_ctx, 5U});
  xboxkrnl::XMASetOutputBufferReadOffset(ks, ctx);
  ctx = MakeKernelCtx({xma_ctx});
  xboxkrnl::XMAGetOutputBufferReadOffset(ks, ctx);
  CHECK(ctx.r[3] == 5ULL);

  ctx = MakeKernelCtx({xma_ctx});
  xboxkrnl::XMAEnableContext(ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = MakeKernelCtx({xma_ctx});
  xboxkrnl::XMABlockWhileInUse(ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = MakeKernelCtx({xma_ctx});
  xboxkrnl::XMAGetOutputBufferWriteOffset(ks, ctx);
  ctx = MakeKernelCtx({xma_ctx});
  xboxkrnl::XMADisableContext(ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = MakeKernelCtx({xma_ctx});
  xboxkrnl::XMAReleaseContext(ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  // Invalid context guards return clean error statuses.
  ctx = MakeKernelCtx({0U});
  xboxkrnl::XMAEnableContext(ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);
  ctx = MakeKernelCtx({0U});
  xboxkrnl::XMADisableContext(ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);
  ctx = MakeKernelCtx({0U});
  xboxkrnl::XMAReleaseContext(ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);

  (void)mem.Deallocate(scratch);
  emulator.Shutdown();
}

TEST_CASE("TelemetryCollector and XMetalBridge C99 ABI expose live Phase 6 APU and HID metrics",
          "[runtime][phase6][bridge]") {
  // 1. TelemetryCollector live APU + HID capture and JSON/Summary serialization.
  xmetal::gpu::NullGraphicsSystem gfx(
      xmetal::gpu::NullGraphicsConfig{.enable_vblank_thread = false});
  xmetal::apu::AuhalAudioSystem apu(xmetal::apu::AuhalAudioConfig{
      .enable_pump_thread = false,
      .enable_xma_worker = false,
      .headless_mode = true,
      .respect_cvars = false,
      .mute = true,
  });
  xmetal::hid::MacInputSystem hid(xmetal::hid::MacInputConfig{});
  REQUIRE(gfx.Initialize(nullptr));
  REQUIRE(apu.Initialize(nullptr));
  REQUIRE(hid.Initialize());

  xmetal::hid::XInputState st{};
  (void)hid.GetState(0U, &st);

  TelemetryCollector collector;
  collector.SetTitleInfo(0x4D530919U, 0x00000001U);
  const TelemetrySnapshot snap = collector.Capture(&gfx, &apu, &hid);
  CHECK(snap.audio_latency_ms <= 10.67);
  CHECK(snap.xma_muted_contexts == 0U);
  CHECK(snap.connected_controllers >= 1U);
  CHECK(snap.input_poll_max_us < 4000.0);

  const std::string json = FormatTelemetryJson(snap);
  CHECK(json.find("\"audio_latency_ms\":") != std::string::npos);
  CHECK(json.find("\"xma_frames_decoded\":") != std::string::npos);
  CHECK(json.find("\"connected_controllers\":") != std::string::npos);
  CHECK(json.find("\"guide_button_action\":") != std::string::npos);

  const std::string summary = FormatTelemetrySummary(snap);
  CHECK(summary.find("audio_ms=") != std::string::npos);
  CHECK(summary.find("controllers=") != std::string::npos);
  CHECK(summary.find("guide=") != std::string::npos);

  hid.Shutdown();
  apu.Shutdown();
  gfx.Shutdown();

  // 2. Pure C99 XMetalBridge API round-trip.
  XMetalEngine* engine = xmetal_engine_create();
  REQUIRE(engine != nullptr);

  XMetalAudioTelemetry audio_t{};
  REQUIRE(xmetal_engine_get_audio_telemetry(engine, &audio_t) == 0);
  CHECK(audio_t.xma_muted_contexts == 0U);
  CHECK(audio_t.latency_ms <= 10.67);
  CHECK(audio_t.hardware_buffer_frames > 0U);

  REQUIRE(xmetal_engine_set_audio_muted(engine, 1U) == 0);
  REQUIRE(xmetal_engine_set_audio_force_stereo(engine, 1U) == 0);
  REQUIRE(xmetal_engine_get_audio_telemetry(engine, &audio_t) == 0);
  CHECK(audio_t.muted == 1U);
  CHECK(audio_t.force_stereo == 1U);
  REQUIRE(xmetal_engine_set_audio_muted(engine, 0U) == 0);
  REQUIRE(xmetal_engine_set_audio_force_stereo(engine, 0U) == 0);

  XMetalInputTelemetry input_t{};
  REQUIRE(xmetal_engine_get_input_telemetry(engine, &input_t) == 0);
  CHECK(input_t.connected_controllers >= 1U);
  CHECK(input_t.poll_max_us < 4000.0);

  XMetalControllerInfo ctrl_info{};
  REQUIRE(xmetal_engine_get_controller_info(engine, 0U, &ctrl_info) == 0);
  CHECK(ctrl_info.connected == 1U);
  CHECK(ctrl_info.user_index == 0U);
  CHECK(std::strlen(ctrl_info.vendor_name) > 0U);
  XMetalControllerInfo slot1_info{};
  REQUIRE(xmetal_engine_get_controller_info(engine, 1U, &slot1_info) == 0);
  CHECK(slot1_info.user_index == 1U);
  CHECK(xmetal_engine_get_controller_info(engine, 99U, &ctrl_info) != 0);
  CHECK(xmetal_engine_get_controller_info(engine, 0U, nullptr) != 0);
  CHECK(xmetal_engine_get_controller_info(nullptr, 0U, &ctrl_info) != 0);

  const XMetalGuideButtonAction action = xmetal_engine_query_guide_button_action(engine);
  CHECK(static_cast<std::uint32_t>(action) <=
        static_cast<std::uint32_t>(XMETAL_GUIDE_BUTTON_ACTION_DISABLED));

  struct GuideHits {
    std::atomic<std::uint32_t> pressed{0U};
    std::atomic<std::uint32_t> released{0U};
  } hits{};

  const auto cb = [](std::uint32_t /*user_index*/, std::uint8_t pressed, void* ud) {
    auto* h = static_cast<GuideHits*>(ud);
    if (pressed != 0U) {
      h->pressed.fetch_add(1U, std::memory_order_acq_rel);
    } else {
      h->released.fetch_add(1U, std::memory_order_acq_rel);
    }
  };
  REQUIRE(xmetal_engine_set_guide_button_callback(engine, cb, &hits) == 0);
  REQUIRE(xmetal_engine_set_keyboard_key(engine, xmetal::hid::mac_vk_escape, 1U) == 0);
  REQUIRE(xmetal_engine_set_keyboard_key(engine, xmetal::hid::mac_vk_escape, 0U) == 0);
  if (ctrl_info.controller_kind ==
      static_cast<std::uint8_t>(xmetal::hid::ControllerKind::kKeyboard)) {
    CHECK(hits.pressed.load(std::memory_order_acquire) == 1U);
    CHECK(hits.released.load(std::memory_order_acquire) == 1U);
  }
  REQUIRE(xmetal_engine_set_guide_button_callback(engine, nullptr, nullptr) == 0);

  // Exhaustive null-engine & null-output parameter guard checks across the C99 bridge ABI.
  CHECK(xmetal_query_host_telemetry(nullptr) != 0);
  CHECK(xmetal_engine_get_audio_telemetry(nullptr, &audio_t) != 0);
  CHECK(xmetal_engine_get_audio_telemetry(engine, nullptr) != 0);
  CHECK(xmetal_engine_get_input_telemetry(nullptr, &input_t) != 0);
  CHECK(xmetal_engine_get_input_telemetry(engine, nullptr) != 0);
  CHECK(xmetal_engine_set_audio_muted(nullptr, 1U) != 0);
  CHECK(xmetal_engine_set_audio_force_stereo(nullptr, 1U) != 0);
  CHECK(xmetal_engine_query_guide_button_action(nullptr) == XMETAL_GUIDE_BUTTON_ACTION_UNKNOWN);
  CHECK(xmetal_engine_set_keyboard_key(nullptr, xmetal::hid::mac_vk_z, 1U) != 0);
  CHECK(xmetal_engine_set_guide_button_callback(nullptr, cb, &hits) != 0);
  CHECK(xmetal_engine_open_guide_button_settings(nullptr, nullptr, 0U) != 0);

  char tiny_err_buf[1]{'X'};
  CHECK(xmetal_engine_open_guide_button_settings(nullptr, tiny_err_buf, sizeof(tiny_err_buf)) != 0);
  CHECK(tiny_err_buf[0] == '\0');

  char err_buf[64]{};
  CHECK(xmetal_engine_open_guide_button_settings(nullptr, err_buf, sizeof(err_buf)) != 0);
  CHECK(std::strlen(err_buf) > 0U);

  xmetal_engine_destroy(nullptr);
  xmetal_engine_destroy(engine);
}
