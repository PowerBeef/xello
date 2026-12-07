// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/audio_system.h"
#include "xello/base/bit_ops.h"
#include "xello/base/clock.h"
#include "xello/base/endian.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/gpu/metal4/edram_rov.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/hid/input_system.h"
#include "xello/hid/xinput_state.h"
#include "xello/kernel/content_manager.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xam.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xex_headers.h"
#include "xello/memory/memory.h"
#include "xello/net/network_system.h"
#include "xello/runtime/emulator.h"
#include "xello/vfs/virtual_file_system.h"

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

namespace fs = std::filesystem;
using xello::base::AlignUp;
using xello::base::StoreBigEndian;
using xello::base::StoreLittleEndian;
using namespace xello::kernel;
using namespace xello::runtime;

// ============================================================================
// Minimal Big-Endian PPC64 Instruction Encoders for Synthetic Homebrew XEX2s
// ============================================================================

[[nodiscard]] constexpr std::uint32_t PpcAddi(std::uint32_t rd, std::uint32_t ra,
                                              std::int16_t simm) noexcept {
  return (14U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         (static_cast<std::uint32_t>(static_cast<std::uint16_t>(simm)));
}

[[nodiscard]] constexpr std::uint32_t PpcAddis(std::uint32_t rd, std::uint32_t ra,
                                               std::int16_t simm) noexcept {
  return (15U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         (static_cast<std::uint32_t>(static_cast<std::uint16_t>(simm)));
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
         (static_cast<std::uint32_t>(static_cast<std::uint16_t>(disp)));
}

[[nodiscard]] constexpr std::uint32_t PpcStw(std::uint32_t rs, std::uint32_t ra,
                                             std::int16_t disp) noexcept {
  return (36U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) |
         (static_cast<std::uint32_t>(static_cast<std::uint16_t>(disp)));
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

[[nodiscard]] constexpr std::uint32_t PpcB(std::uint32_t pc, std::uint32_t target) noexcept {
  const std::uint32_t delta = target - pc;
  return (18U << 26U) | (delta & 0x03FFFFFCU);
}

[[nodiscard]] constexpr std::uint32_t PpcCmpwi(std::uint32_t ra, std::int16_t simm) noexcept {
  return (11U << 26U) | ((ra & 31U) << 16U) |
         (static_cast<std::uint32_t>(static_cast<std::uint16_t>(simm)));
}

[[nodiscard]] constexpr std::uint32_t PpcBne(std::uint32_t pc, std::uint32_t target) noexcept {
  const std::uint32_t delta = target - pc;
  return (16U << 26U) | (4U << 21U) | (2U << 16U) | (delta & 0xFFFCU);
}

constexpr std::uint32_t ppc_blr = 0x4E800020U;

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
  bool is_variable = false;
};

struct PdataSpec {
  std::uint32_t begin_rva = 0U;
  std::uint32_t insn_count = 0U;
};

constexpr std::uint32_t k_img_base = 0x82000000U;
constexpr std::uint32_t k_img_size = 0x6000U;
constexpr std::uint32_t k_main_rva = 0x1000U;
constexpr std::uint32_t k_worker_rva = 0x1800U;
constexpr std::uint32_t k_main_va = k_img_base + k_main_rva;
constexpr std::uint32_t k_worker_va = k_img_base + k_worker_rva;
constexpr std::uint32_t k_data_va = k_img_base + 0x4000U;
constexpr std::uint32_t k_rdata_va = k_img_base + 0x3000U;
constexpr std::uint32_t k_homebrew_title_id = 0x584D0001U;
constexpr std::uint32_t k_homebrew_media_id = 0xCAFE1234U;

// Guest RAM addresses inside .data (0x82004000..0x82004FFF) inspected after homebrew execution.
constexpr std::uint32_t k_alloc_base_va = k_data_va + 0x000U;
constexpr std::uint32_t k_alloc_size_va = k_data_va + 0x004U;
constexpr std::uint32_t k_file_handle_va = k_data_va + 0x008U;
constexpr std::uint32_t k_create_iosb_va = k_data_va + 0x010U;
constexpr std::uint32_t k_read_iosb_va = k_data_va + 0x018U;
constexpr std::uint32_t k_read_buf_va = k_data_va + 0x020U;
constexpr std::uint32_t k_worker1_handle_va = k_data_va + 0x060U;
constexpr std::uint32_t k_worker1_tid_va = k_data_va + 0x064U;
constexpr std::uint32_t k_worker1_kthread_va = k_data_va + 0x068U;
constexpr std::uint32_t k_worker2_handle_va = k_data_va + 0x070U;
constexpr std::uint32_t k_worker2_tid_va = k_data_va + 0x074U;
constexpr std::uint32_t k_worker2_kthread_va = k_data_va + 0x078U;
constexpr std::uint32_t k_qpc_t0_va = k_data_va + 0x080U;
constexpr std::uint32_t k_qpc_t1_va = k_data_va + 0x088U;
constexpr std::uint32_t k_signin_state_va = k_data_va + 0x090U;
constexpr std::uint32_t k_input_status_va = k_data_va + 0x094U;
constexpr std::uint32_t k_input_state_va = k_data_va + 0x0A0U;
constexpr std::uint32_t k_nt_alloc_status_va = k_data_va + 0x0C0U;
constexpr std::uint32_t k_nt_create_status_va = k_data_va + 0x0C4U;
constexpr std::uint32_t k_nt_read_status_va = k_data_va + 0x0C8U;
constexpr std::uint32_t k_wait1_status_va = k_data_va + 0x0CCU;
constexpr std::uint32_t k_wait2_status_va = k_data_va + 0x0D0U;
constexpr std::uint32_t k_worker1_out_va = k_data_va + 0x100U;
constexpr std::uint32_t k_worker2_out_va = k_data_va + 0x120U;
constexpr std::uint32_t k_completion_sentinel_va = k_data_va + 0x140U;
constexpr std::uint32_t k_patch_sentinel_va = k_data_va + 0x144U;
constexpr std::uint32_t k_ring_buf_va = k_data_va + 0x400U;
constexpr std::uint32_t k_gpu_wb_va = k_data_va + 0x800U;

// Guest RAM addresses inside .rdata (0x82003400+).
constexpr std::uint32_t k_ansi_str_va = k_rdata_va + 0x400U;
constexpr std::uint32_t k_file_path_va = k_rdata_va + 0x420U;
constexpr std::uint32_t k_obj_attr_va = k_rdata_va + 0x480U;
constexpr std::uint32_t k_dbg_main_fmt_va = k_rdata_va + 0x500U;
constexpr std::uint32_t k_dbg_worker_fmt_va = k_rdata_va + 0x560U;

constexpr std::uint32_t k_worker_magic = 0x574F524BU;  // "WORK"
constexpr std::uint32_t k_done_sentinel = 0x00C0FFEEU;
constexpr std::uint32_t k_patch_orig = 0x11111111U;
constexpr std::uint32_t k_patch_new = 0x42424242U;
constexpr std::string_view k_hello_text = "Hello from Xello VFS!\n";

// Wraps a 24 KiB PE32 image with XEX2 headers and import records into a valid unencrypted XEX2.
std::vector<std::byte> WrapPeIntoXex2(std::vector<std::byte> pe,
                                      std::vector<SyntheticImport>& imports,
                                      const std::vector<PdataSpec>& pdatas,
                                      std::uint32_t title_id = k_homebrew_title_id,
                                      std::uint32_t media_id = k_homebrew_media_id) {
  auto* pe_u8 = reinterpret_cast<std::uint8_t*>(pe.data());

  // DOS + PE32 headers
  StoreLittleEndian<std::uint16_t>(pe_u8 + 0x00U, 0x5A4DU);  // "MZ"
  constexpr std::uint32_t k_pe_off = 0x80U;
  StoreLittleEndian<std::uint32_t>(pe_u8 + 0x3CU, k_pe_off);
  StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_off, 0x00004550U);    // "PE\0\0"
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 4U, 0x01F2U);   // PowerPC BE
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 6U, 4U);        // 4 sections
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 20U, 0xE0U);    // OptionalHeader size
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 22U, 0x0102U);  // Executable

  const std::size_t opt_off = k_pe_off + 24U;
  StoreLittleEndian<std::uint16_t>(pe_u8 + opt_off + 0U, 0x010BU);  // PE32
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 16U, k_main_rva);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 28U, k_img_base);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 56U, k_img_size);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 92U, 16U);

  // DataDirectory[3] = .pdata at RVA 0x5000
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 0U, 0x5000U);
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
  write_sec(0U, ".text", 0x1000U, 0x2000U, 0x60000020U);   // R | X
  write_sec(1U, ".rdata", 0x3000U, 0x1000U, 0x40000040U);  // R
  write_sec(2U, ".data", 0x4000U, 0x1000U, 0xC0000040U);   // R | W
  write_sec(3U, ".pdata", 0x5000U, 0x1000U, 0x40000040U);  // R

  for (std::size_t i = 0U; i < pdatas.size(); ++i) {
    std::uint8_t* p = pe_u8 + 0x5000U + (i * 8U);
    StoreBigEndian<std::uint32_t>(p + 0U, k_img_base + pdatas[i].begin_rva);
    const std::uint32_t packed = 1U | ((pdatas[i].insn_count & 0x3FFFFFU) << 8U) | (1U << 30U);
    StoreBigEndian<std::uint32_t>(p + 4U, packed);
  }

  // Place import IAT slots in .rdata (0x3000+) and PPC thunks in .text (0x2000+).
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
    if (imp.is_variable) {
      imp.thunk_va = iat_va;
      StoreBigEndian<std::uint32_t>(
          pe_u8 + next_iat_rva,
          (0x00U << 24U) | (static_cast<std::uint32_t>(lib_idx) << 16U) | imp.ordinal);
      records_by_lib[lib_idx].push_back(iat_va);
      next_iat_rva += 4U;
    } else {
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
  }

  // Assemble XEX2 headers.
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

  // Opt 1: kBaseFileFormat (raw unencrypted)
  align_hdr(4U);
  const auto fmt_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(8U);
  StoreBigEndian<std::uint32_t>(hdr.data() + fmt_off + 0U, 8U);
  StoreBigEndian<std::uint16_t>(hdr.data() + fmt_off + 4U,
                                static_cast<std::uint16_t>(Xex2EncryptionType::kNotEncrypted));
  StoreBigEndian<std::uint16_t>(hdr.data() + fmt_off + 6U,
                                static_cast<std::uint16_t>(Xex2CompressionType::kNone));
  add_opt(Xex2OptHeaderKey::kBaseFileFormat, fmt_off);

  // Opt 2..5: scalars
  add_opt(Xex2OptHeaderKey::kEntryPoint, k_main_va);
  add_opt(Xex2OptHeaderKey::kImageBaseAddress, k_img_base);
  add_opt(Xex2OptHeaderKey::kDefaultStackSize, 0x20000U);

  // Opt 6: kExecutionInfo
  align_hdr(4U);
  const auto exec_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(Xex2RawExecutionInfo));
  const std::uint32_t ver_raw = (2U << 28U) | (17559U << 8U);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x00U, media_id);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x04U, ver_raw);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x08U, ver_raw);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x0CU, title_id);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x14U, title_id);
  add_opt(Xex2OptHeaderKey::kExecutionInfo, exec_off);

  // Opt 7: kImportLibraries + OriginalPeName
  align_hdr(4U);
  const auto pe_name_off = static_cast<std::uint32_t>(hdr.size());
  constexpr std::string_view pe_name = "xello_homebrew.exe";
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

  // SecurityInfo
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

// Builds a realistic multi-threaded synthetic Xbox 360 homebrew XEX2 exercising xboxkrnl + xam.
std::vector<std::byte> BuildFullHomebrewXex2() {
  std::vector<SyntheticImport> imports = {
      {.library = "xboxkrnl.exe", .ordinal = 0x00CCU, .thunk_va = 0U, .is_variable = false},  // 0
      {.library = "xboxkrnl.exe", .ordinal = 0x00D2U, .thunk_va = 0U, .is_variable = false},  // 1
      {.library = "xboxkrnl.exe", .ordinal = 0x00F0U, .thunk_va = 0U, .is_variable = false},  // 2
      {.library = "xboxkrnl.exe", .ordinal = 0x00CFU, .thunk_va = 0U, .is_variable = false},  // 3
      {.library = "xboxkrnl.exe", .ordinal = 0x000DU, .thunk_va = 0U, .is_variable = false},  // 4
      {.library = "xboxkrnl.exe", .ordinal = 0x0110U, .thunk_va = 0U, .is_variable = false},  // 5
      {.library = "xboxkrnl.exe", .ordinal = 0x00B0U, .thunk_va = 0U, .is_variable = false},  // 6
      {.library = "xboxkrnl.exe", .ordinal = 0x0105U, .thunk_va = 0U, .is_variable = false},  // 7
      {.library = "xboxkrnl.exe", .ordinal = 0x03F0U, .thunk_va = 0U, .is_variable = false},  // 8
      {.library = "xboxkrnl.exe", .ordinal = 0x0003U, .thunk_va = 0U, .is_variable = false},  // 9
      {.library = "xboxkrnl.exe", .ordinal = 0x01C2U, .thunk_va = 0U, .is_variable = false},  // 10
      {.library = "xboxkrnl.exe", .ordinal = 0x01C3U, .thunk_va = 0U, .is_variable = false},  // 11
      {.library = "xboxkrnl.exe", .ordinal = 0x025BU, .thunk_va = 0U, .is_variable = false},  // 12
      {.library = "xam.xex", .ordinal = 0x0210U, .thunk_va = 0U, .is_variable = false},       // 13
      {.library = "xam.xex", .ordinal = 0x0191U, .thunk_va = 0U, .is_variable = false},       // 14
      {.library = "xboxkrnl.exe", .ordinal = 0x001AU, .thunk_va = 0U, .is_variable = false},  // 15
      {.library = "xboxkrnl.exe", .ordinal = 0x00DCU, .thunk_va = 0U, .is_variable = false},  // 16
  };

  // Pre-assign deterministic thunk VAs matching WrapPeIntoXex2's 0x82002000 + i*16 layout.
  const auto thunk = [&](std::size_t idx) -> std::uint32_t {
    return k_img_base + 0x2000U + static_cast<std::uint32_t>(idx * 16U);
  };

  // --- WorkerThread(r3 = out_struct_va) at 0x82001800 ---
  PpcCodeWriter worker{.base_va = k_worker_va, .words = {}};
  worker.Emit(PpcMflr(0U));
  worker.Emit(PpcStdu(1U, 1U, -0x80));
  worker.Emit(PpcStd(0U, 1U, 0x70));
  worker.Emit(PpcStd(31U, 1U, 0x68));
  worker.Emit(PpcMr(31U, 3U));  // r31 = out_struct_va

  // Store magic "WORK" at [r31+0], KPCR r13 at [r31+4].
  worker.LoadU32(4U, k_worker_magic);
  worker.Emit(PpcStw(4U, 31U, 0));
  worker.Emit(PpcStw(13U, 31U, 4));

  // KeQueryPerformanceCounter(0) -> store low32 at [r31+8].
  worker.Emit(PpcAddi(3U, 0U, 0));
  worker.Call(thunk(8U));
  worker.Emit(PpcStw(3U, 31U, 8));

  // DbgPrint(k_dbg_worker_fmt_va, r13)
  worker.LoadU32(3U, k_dbg_worker_fmt_va);
  worker.Emit(PpcMr(4U, 13U));
  worker.Call(thunk(9U));

  worker.Emit(PpcAddi(3U, 0U, 0));
  worker.Emit(PpcLd(31U, 1U, 0x68));
  worker.Emit(PpcLd(0U, 1U, 0x70));
  worker.Emit(PpcAddi(1U, 1U, 0x80));
  worker.Emit(PpcMtlr(0U));
  worker.Emit(ppc_blr);

  // --- MainThread() at 0x82001000 ---
  PpcCodeWriter main{.base_va = k_main_va, .words = {}};
  main.Emit(PpcMflr(0U));
  main.Emit(PpcStdu(1U, 1U, -0xA0));
  main.Emit(PpcStd(0U, 1U, 0x90));
  main.Emit(PpcStd(28U, 1U, 0x80));
  main.Emit(PpcStd(29U, 1U, 0x88));

  // 1. KeQueryPerformanceCounter(0) -> store 64-bit t0 at k_qpc_t0_va.
  main.Emit(PpcAddi(3U, 0U, 0));
  main.Call(thunk(8U));
  main.LoadU32(29U, k_qpc_t0_va);
  main.Emit(PpcStd(3U, 29U, 0));

  // 2. NtAllocateVirtualMemory(&alloc_base, &alloc_size, MEM_COMMIT|MEM_RESERVE, PAGE_READWRITE)
  main.LoadU32(3U, k_alloc_base_va);
  main.LoadU32(4U, k_alloc_size_va);
  main.LoadU32(5U, xboxkrnl::x_mem_commit | xboxkrnl::x_mem_reserve);
  main.LoadU32(6U, xboxkrnl::x_page_readwrite);
  main.Call(thunk(0U));
  main.LoadU32(29U, k_nt_alloc_status_va);
  main.Emit(PpcStw(3U, 29U, 0));

  // 3. NtCreateFile(&file_handle, GENERIC_READ, &obj_attr, &create_iosb, 0, 0, 1, FILE_OPEN,
  //                 FILE_SYNCHRONOUS_IO_NONALERT)
  main.LoadU32(3U, k_file_handle_va);
  main.LoadU32(4U, xboxkrnl::x_generic_read);
  main.LoadU32(5U, k_obj_attr_va);
  main.LoadU32(6U, k_create_iosb_va);
  main.Emit(PpcAddi(7U, 0U, 0));                       // alloc_size = nullptr
  main.Emit(PpcAddi(8U, 0U, 0));                       // file_attributes = 0
  main.Emit(PpcAddi(9U, 0U, 1));                       // share_access = FILE_SHARE_READ
  main.Emit(PpcAddi(10U, 0U, xboxkrnl::x_file_open));  // create_disposition = FILE_OPEN
  main.LoadU32(0U, xboxkrnl::x_file_synchronous_io_nonalert);
  main.Emit(PpcStw(0U, 1U, 0x54));  // stack arg8 (32-bit at r1 + 0x54)
  main.Call(thunk(1U));
  main.LoadU32(29U, k_nt_create_status_va);
  main.Emit(PpcStw(3U, 29U, 0));

  // 4. NtReadFile(file_handle, 0, 0, 0, &read_iosb, read_buf, 64, 0)
  main.LoadU32(29U, k_file_handle_va);
  main.Emit(PpcLwz(3U, 29U, 0));
  main.Emit(PpcAddi(4U, 0U, 0));
  main.Emit(PpcAddi(5U, 0U, 0));
  main.Emit(PpcAddi(6U, 0U, 0));
  main.LoadU32(7U, k_read_iosb_va);
  main.LoadU32(8U, k_read_buf_va);
  main.Emit(PpcAddi(9U, 0U, 64));
  main.Emit(PpcAddi(10U, 0U, 0));
  main.Call(thunk(2U));
  main.LoadU32(29U, k_nt_read_status_va);
  main.Emit(PpcStw(3U, 29U, 0));

  // NtClose(file_handle)
  main.LoadU32(29U, k_file_handle_va);
  main.Emit(PpcLwz(3U, 29U, 0));
  main.Call(thunk(3U));

  // 5. ExCreateThread x2 (worker 1 on HW cpu 1, worker 2 on HW cpu 2)
  main.LoadU32(3U, k_worker1_handle_va);
  main.LoadU32(4U, 0x10000U);
  main.LoadU32(5U, k_worker1_tid_va);
  main.Emit(PpcAddi(6U, 0U, 0));
  main.LoadU32(7U, k_worker_va);
  main.LoadU32(8U, k_worker1_out_va);
  main.LoadU32(9U, 1U << 25U);  // HW thread 1
  main.Call(thunk(4U));

  main.LoadU32(3U, k_worker2_handle_va);
  main.LoadU32(4U, 0x10000U);
  main.LoadU32(5U, k_worker2_tid_va);
  main.Emit(PpcAddi(6U, 0U, 0));
  main.LoadU32(7U, k_worker_va);
  main.LoadU32(8U, k_worker2_out_va);
  main.LoadU32(9U, 1U << 26U);  // HW thread 2
  main.Call(thunk(4U));

  // 6. ObReferenceObjectByHandle -> KeWaitForSingleObject -> ObDereferenceObject -> NtClose (x2)
  const auto emit_join_worker = [&](std::uint32_t handle_va, std::uint32_t kthread_va,
                                    std::uint32_t wait_status_va) {
    main.LoadU32(29U, handle_va);
    main.Emit(PpcLwz(3U, 29U, 0));
    main.Emit(PpcAddi(4U, 0U, 0));
    main.LoadU32(5U, kthread_va);
    main.Call(thunk(5U));

    main.LoadU32(29U, kthread_va);
    main.Emit(PpcLwz(3U, 29U, 0));
    main.Emit(PpcAddi(4U, 0U, 0));
    main.Emit(PpcAddi(5U, 0U, 0));
    main.Emit(PpcAddi(6U, 0U, 0));
    main.Emit(PpcAddi(7U, 0U, 0));
    main.Call(thunk(6U));
    main.LoadU32(29U, wait_status_va);
    main.Emit(PpcStw(3U, 29U, 0));

    main.LoadU32(29U, kthread_va);
    main.Emit(PpcLwz(3U, 29U, 0));
    main.Call(thunk(7U));

    main.LoadU32(29U, handle_va);
    main.Emit(PpcLwz(3U, 29U, 0));
    main.Call(thunk(3U));
  };
  emit_join_worker(k_worker1_handle_va, k_worker1_kthread_va, k_wait1_status_va);
  emit_join_worker(k_worker2_handle_va, k_worker2_kthread_va, k_wait2_status_va);

  // 7. VdInitializeEngines + VdInitializeRingBuffer + 5x VdSwap loop!
  main.LoadU32(3U, k_gpu_wb_va);
  main.Call(thunk(10U));

  main.LoadU32(3U, k_ring_buf_va);
  main.Emit(PpcAddi(4U, 0U, 15));
  main.Call(thunk(11U));

  main.Emit(PpcAddi(28U, 0U, 5));
  const std::uint32_t swap_loop_pc = main.CurrentPc();
  main.LoadU32(3U, 0xA0010000U);
  main.Emit(PpcAddi(4U, 0U, 0));
  main.Emit(PpcAddi(5U, 0U, 0));
  main.Emit(PpcAddi(6U, 0U, 0));
  main.Emit(PpcAddi(7U, 0U, 0));
  main.Emit(PpcAddi(8U, 0U, 0));
  main.Call(thunk(12U));
  main.Emit(PpcAddi(28U, 28U, -1));
  main.Emit(PpcCmpwi(28U, 0));
  main.Emit(PpcBne(main.CurrentPc(), swap_loop_pc));

  // 8. XamUserGetSigninState(0) + XamInputGetState(0, 0, &input_state)
  main.Emit(PpcAddi(3U, 0U, 0));
  main.Call(thunk(13U));
  main.LoadU32(29U, k_signin_state_va);
  main.Emit(PpcStw(3U, 29U, 0));

  main.Emit(PpcAddi(3U, 0U, 0));
  main.Emit(PpcAddi(4U, 0U, 0));
  main.LoadU32(5U, k_input_state_va);
  main.Call(thunk(14U));
  main.LoadU32(29U, k_input_status_va);
  main.Emit(PpcStw(3U, 29U, 0));

  // 9. DbgPrint summary + final KeQueryPerformanceCounter(0)
  main.LoadU32(3U, k_dbg_main_fmt_va);
  main.Emit(PpcAddi(4U, 0U, 5));
  main.LoadU32(29U, k_signin_state_va);
  main.Emit(PpcLwz(5U, 29U, 0));
  main.Call(thunk(9U));

  main.Emit(PpcAddi(3U, 0U, 0));
  main.Call(thunk(8U));
  main.LoadU32(29U, k_qpc_t1_va);
  main.Emit(PpcStd(3U, 29U, 0));

  // Release virtual memory cleanly so zero guest heap blocks remain.
  main.LoadU32(3U, k_alloc_base_va);
  main.LoadU32(4U, k_alloc_size_va);
  main.LoadU32(5U, xboxkrnl::x_mem_release);
  main.Call(thunk(16U));

  // Mark completion sentinel and cleanly terminate title process with exit code 0!
  main.LoadU32(4U, k_done_sentinel);
  main.LoadU32(29U, k_completion_sentinel_va);
  main.Emit(PpcStw(4U, 29U, 0));

  main.Emit(PpcAddi(3U, 0U, 0));
  main.Call(thunk(15U));

  // Epilogue fallback if ExTerminateTitleProcess returned.
  main.Emit(PpcAddi(3U, 0U, 0));
  main.Emit(PpcLd(29U, 1U, 0x88));
  main.Emit(PpcLd(28U, 1U, 0x80));
  main.Emit(PpcLd(0U, 1U, 0x90));
  main.Emit(PpcAddi(1U, 1U, 0xA0));
  main.Emit(PpcMtlr(0U));
  main.Emit(ppc_blr);

  // Assemble PE32 image sections.
  std::vector<std::byte> pe(k_img_size, std::byte{0});
  auto* pe_u8 = reinterpret_cast<std::uint8_t*>(pe.data());

  for (std::size_t i = 0U; i < main.words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(pe_u8 + k_main_rva + (i * 4U), main.words[i]);
  }
  for (std::size_t i = 0U; i < worker.words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(pe_u8 + k_worker_rva + (i * 4U), worker.words[i]);
  }

  // .rdata strings & OBJECT_ATTRIBUTES
  constexpr std::string_view file_path = R"(game:\hello.txt)";
  std::memcpy(pe_u8 + (k_file_path_va - k_img_base), file_path.data(), file_path.size());
  StoreBigEndian<std::uint16_t>(pe_u8 + (k_ansi_str_va - k_img_base) + 0U,
                                static_cast<std::uint16_t>(file_path.size()));
  StoreBigEndian<std::uint16_t>(pe_u8 + (k_ansi_str_va - k_img_base) + 2U,
                                static_cast<std::uint16_t>(file_path.size() + 1U));
  StoreBigEndian<std::uint32_t>(pe_u8 + (k_ansi_str_va - k_img_base) + 4U, k_file_path_va);

  StoreBigEndian<std::uint32_t>(pe_u8 + (k_obj_attr_va - k_img_base) + 0U, 0U);
  StoreBigEndian<std::uint32_t>(pe_u8 + (k_obj_attr_va - k_img_base) + 4U, k_ansi_str_va);
  StoreBigEndian<std::uint32_t>(pe_u8 + (k_obj_attr_va - k_img_base) + 8U, 0U);

  constexpr std::string_view dbg_main = "Xello homebrew boot: swaps=%u signin=%u\n";
  std::memcpy(pe_u8 + (k_dbg_main_fmt_va - k_img_base), dbg_main.data(), dbg_main.size());
  constexpr std::string_view dbg_worker = "Xello worker done (kpcr=0x%08X)\n";
  std::memcpy(pe_u8 + (k_dbg_worker_fmt_va - k_img_base), dbg_worker.data(), dbg_worker.size());

  // .data initial values
  StoreBigEndian<std::uint32_t>(pe_u8 + (k_alloc_base_va - k_img_base), 0U);
  StoreBigEndian<std::uint32_t>(pe_u8 + (k_alloc_size_va - k_img_base), 0x4000U);
  StoreBigEndian<std::uint32_t>(pe_u8 + (k_patch_sentinel_va - k_img_base), k_patch_orig);

  const std::vector<PdataSpec> pdatas = {
      {.begin_rva = k_main_rva, .insn_count = static_cast<std::uint32_t>(main.words.size())},
      {.begin_rva = k_worker_rva, .insn_count = static_cast<std::uint32_t>(worker.words.size())},
  };
  return WrapPeIntoXex2(std::move(pe), imports, pdatas);
}

// Builds a minimal synthetic XEX2 containing raw PPC words at entry_point (0x82001000).
std::vector<std::byte> BuildMinimalPpcXex2(std::span<const std::uint32_t> entry_words,
                                           std::vector<SyntheticImport> imports = {}) {
  std::vector<std::byte> pe(k_img_size, std::byte{0});
  auto* pe_u8 = reinterpret_cast<std::uint8_t*>(pe.data());
  for (std::size_t i = 0U; i < entry_words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(pe_u8 + k_main_rva + (i * 4U), entry_words[i]);
  }
  const std::vector<PdataSpec> pdatas = {
      {.begin_rva = k_main_rva, .insn_count = static_cast<std::uint32_t>(entry_words.size())},
  };
  return WrapPeIntoXex2(std::move(pe), imports, pdatas);
}

[[nodiscard]] std::uint64_t ReadMonotonicRawNs() noexcept {
  struct timespec ts{};
  (void)clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
  return (static_cast<std::uint64_t>(ts.tv_sec) * 1'000'000'000ULL) +
         static_cast<std::uint64_t>(ts.tv_nsec);
}

struct ScopedTempDir {
  fs::path path;

  explicit ScopedTempDir(std::string_view suffix)
      : path(fs::temp_directory_path() / ("xello_e2e_" + std::string(suffix))) {
    std::error_code ec;
    fs::remove_all(path, ec);
    fs::create_directories(path, ec);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }

  ScopedTempDir(const ScopedTempDir&) = delete;
  ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

void WriteBinaryFile(const fs::path& file_path, std::span<const std::byte> bytes) {
  std::ofstream out(file_path, std::ios::out | std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
  REQUIRE(out.good());
}

void WriteTextFile(const fs::path& file_path, std::string_view text) {
  std::ofstream out(file_path, std::ios::out | std::ios::binary | std::ios::trunc);
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  REQUIRE(out.good());
}

}  // namespace

TEST_CASE("Emulator boots multi-threaded synthetic homebrew XEX2 end-to-end",
          "[emulator][homebrew]") {
  ScopedTempDir tmp("homebrew");
  const fs::path game_dir = tmp.path / "game";
  const fs::path profiles_dir = tmp.path / "profiles";
  const fs::path patches_dir = tmp.path / "patches";
  fs::create_directories(game_dir);
  fs::create_directories(profiles_dir);
  fs::create_directories(patches_dir);

  const std::vector<std::byte> xex_bytes = BuildFullHomebrewXex2();
  WriteBinaryFile(game_dir / "default.xex", xex_bytes);
  WriteTextFile(game_dir / "hello.txt", k_hello_text);

  // Per-TitleID profile + load-time binary patch verifying profile/patcher integration.
  WriteTextFile(profiles_dir / "584D0001.toml",
                "title_name = \"Xello Synthetic Homebrew\"\n"
                "title_id = \"584D0001\"\n"
                "[cvars]\n"
                "\"homebrew.test_profile_loaded\" = true\n");
  WriteTextFile(patches_dir / "584D0001 - Homebrew.patch.toml",
                "title_name = \"Xello Synthetic Homebrew\"\n"
                "title_id = \"584D0001\"\n"
                "[[patch]]\n"
                "name = \"Set Patch Sentinel\"\n"
                "is_enabled = true\n"
                "[[patch.be32]]\n"
                "address = 0x82004144\n"
                "value = 0x42424242\n");

  EmulatorConfig cfg{};
  cfg.gpu_backend = GpuBackendKind::kNull;
  cfg.audio_backend = AudioBackendKind::kNull;
  cfg.input_backend = InputBackendKind::kNull;
  cfg.profiles_dir = profiles_dir;
  cfg.patches_dir = patches_dir;
  cfg.enable_vblank_thread = true;
  cfg.enable_audio_pump = true;

  Emulator emu;
  REQUIRE(emu.Initialize(cfg));
  REQUIRE(emu.IsInitialized());

  // Inject virtual controller buttons for XamInputGetState verification.
  xello::hid::XInputGamepad pad{};
  pad.buttons = xello::hid::xinput_button_a | xello::hid::xinput_button_start;
  pad.left_trigger = 200U;
  emu.input_system()->SetVirtualState(0U, pad);

  const BootReport report = emu.LaunchTitle(game_dir, /*run_timeout_ms=*/5000U);

  REQUIRE(report.ok);
  CHECK_FALSE(report.crashed);
  CHECK(report.title_id == k_homebrew_title_id);
  CHECK(report.media_id == k_homebrew_media_id);
  CHECK(report.entry_point == k_main_va);
  CHECK(report.threads_created >= 3U);
  CHECK(report.max_concurrent_threads >= 1U);
  CHECK(report.compiled_functions >= 2U);
  CHECK(report.hle_calls_total >= 20U);
  CHECK(report.swaps == 5U);
  CHECK(report.applied_patches == 1U);
  CHECK(report.unimplemented_ordinals.empty());
  CHECK(report.exit_code == 0U);
  CHECK((report.stop_reason == "title_terminated" || report.stop_reason == "main_thread_exit"));

  // Inspect guest RAM outputs written by JIT-compiled PPC64 code!
  const xello::memory::Memory* mem = emu.memory();
  REQUIRE(mem != nullptr);
  CHECK(mem->Read<std::uint32_t>(k_nt_alloc_status_va) == x_status_success);
  CHECK(mem->Read<std::uint32_t>(k_alloc_base_va) != 0U);
  CHECK(mem->Read<std::uint32_t>(k_alloc_size_va) >= 0x4000U);

  CHECK(mem->Read<std::uint32_t>(k_nt_create_status_va) == x_status_success);
  CHECK(mem->Read<std::uint32_t>(k_nt_read_status_va) == x_status_success);
  CHECK(mem->Read<std::uint32_t>(k_read_iosb_va + 4U) == k_hello_text.size());

  std::string read_back(k_hello_text.size(), '\0');
  mem->CopyFromGuest(read_back.data(), k_read_buf_va, read_back.size());
  CHECK(read_back == k_hello_text);

  // Verify both worker threads ran with distinct r13 KPCR addresses and joined cleanly.
  CHECK(mem->Read<std::uint32_t>(k_wait1_status_va) == x_status_wait_0);
  CHECK(mem->Read<std::uint32_t>(k_wait2_status_va) == x_status_wait_0);
  CHECK(mem->Read<std::uint32_t>(k_worker1_out_va + 0U) == k_worker_magic);
  CHECK(mem->Read<std::uint32_t>(k_worker2_out_va + 0U) == k_worker_magic);
  const auto kpcr1 = mem->Read<std::uint32_t>(k_worker1_out_va + 4U);
  const auto kpcr2 = mem->Read<std::uint32_t>(k_worker2_out_va + 4U);
  CHECK(kpcr1 != 0U);
  CHECK(kpcr2 != 0U);
  CHECK(kpcr1 != kpcr2);
  CHECK(mem->Read<std::uint32_t>(k_worker1_out_va + 8U) != 0U);
  CHECK(mem->Read<std::uint32_t>(k_worker2_out_va + 8U) != 0U);

  // Verify KeQueryPerformanceCounter, XAM sign-in & XAM input state.
  const auto qpc0 = mem->Read<std::uint64_t>(k_qpc_t0_va);
  const auto qpc1 = mem->Read<std::uint64_t>(k_qpc_t1_va);
  CHECK(qpc0 > 0ULL);
  CHECK(qpc1 >= qpc0);

  CHECK(mem->Read<std::uint32_t>(k_signin_state_va) == 1U);
  CHECK(mem->Read<std::uint32_t>(k_input_status_va) == 0U);
  CHECK(mem->Read<std::uint16_t>(k_input_state_va + 4U) ==
        (xello::hid::xinput_button_a | xello::hid::xinput_button_start));
  CHECK(mem->Read<std::uint8_t>(k_input_state_va + 6U) == 200U);

  // Verify completion sentinel and load-time binary patch.
  CHECK(mem->Read<std::uint32_t>(k_completion_sentinel_va) == k_done_sentinel);
  CHECK(mem->Read<std::uint32_t>(k_patch_sentinel_va) == k_patch_new);

  const TelemetrySnapshot snap = emu.CaptureTelemetry();
  CHECK(snap.title_id == k_homebrew_title_id);
  CHECK(snap.swap_count == 5U);
  CHECK(snap.applied_patches == 1U);

  emu.Shutdown();
  CHECK_FALSE(emu.IsInitialized());
}

TEST_CASE("Emulator runs 10 consecutive boot/shutdown cycles with zero leaked resources",
          "[emulator][lifecycle]") {
  ScopedTempDir tmp("lifecycle10");
  const fs::path game_dir = tmp.path / "game";
  fs::create_directories(game_dir);

  const std::vector<std::byte> xex_bytes = BuildFullHomebrewXex2();
  const fs::path xex_path = game_dir / "default.xex";
  WriteBinaryFile(xex_path, xex_bytes);
  WriteTextFile(game_dir / "hello.txt", k_hello_text);

  EmulatorConfig cfg{};
  cfg.enable_vblank_thread = true;
  cfg.enable_audio_pump = true;

  for (int cycle = 0; cycle < 10; ++cycle) {
    Emulator emu;
    REQUIRE(emu.Initialize(cfg));

    // Alternate directory package mount and direct .xex launch across the 10 cycles!
    const fs::path target = ((cycle % 2) == 0) ? game_dir : xex_path;
    const BootReport report = emu.LaunchTitle(target, /*run_timeout_ms=*/5000U);

    REQUIRE(report.ok);
    CHECK_FALSE(report.crashed);
    CHECK(report.swaps == 5U);
    CHECK(report.threads_created >= 3U);
    CHECK(report.unimplemented_ordinals.empty());

    // After guest execution ends, all guest threads are stopped and guest handles were closed.
    KernelState* ks = emu.kernel_state();
    REQUIRE(ks != nullptr);
    CHECK(ks->ActiveThreadCount() == 0U);
    CHECK(ks->object_table().ActiveHandleCount() == 0U);

    // Explicit KernelState teardown verification: 0 handles, 0 objects, 0 threads, 0 heap bytes.
    ks->Shutdown();
    CHECK(ks->ActiveThreadCount() == 0U);
    CHECK(ks->RegisteredThreadCount() == 0U);
    CHECK(ks->object_table().ActiveHandleCount() == 0U);
    CHECK(ks->object_table().ActiveObjectCount() == 0U);
    CHECK(ks->kernel_heap().UsedBytes() == 0U);
    CHECK(ks->kernel_heap().AllocationCount() == 0U);

    emu.Shutdown();
    CHECK_FALSE(emu.IsInitialized());
  }
}

TEST_CASE("KeQueryPerformanceCounter wall-clock drift stays strictly below 0.1%",
          "[emulator][clock]") {
  const char* long_env = std::getenv("XELLO_LONG_CLOCK_TEST");
  const bool run_full_60s = (long_env != nullptr && std::string_view(long_env) == "1");
  const double measure_seconds = run_full_60s ? 60.0 : 2.5;

  // Build a tiny XEX2 whose entry point calls KeQueryPerformanceCounter(0) and returns it in r3.
  std::vector<SyntheticImport> imports = {
      {.library = "xboxkrnl.exe",
       .ordinal = 0x03F0U,
       .thunk_va = 0U,
       .is_variable = false},  // KeQueryPerformanceCounter
  };
  const std::uint32_t qpc_thunk = k_img_base + 0x2000U;

  PpcCodeWriter code{.base_va = k_main_va, .words = {}};
  code.Emit(PpcMflr(0U));
  code.Emit(PpcStdu(1U, 1U, -0x40));
  code.Emit(PpcStd(0U, 1U, 0x30));
  code.Emit(PpcAddi(3U, 0U, 0));
  code.Call(qpc_thunk);
  code.LoadU32(4U, k_qpc_t0_va);
  code.Emit(PpcStd(3U, 4U, 0));
  code.Emit(PpcLd(0U, 1U, 0x30));
  code.Emit(PpcAddi(1U, 1U, 0x40));
  code.Emit(PpcMtlr(0U));
  code.Emit(ppc_blr);

  const std::vector<std::byte> xex = BuildMinimalPpcXex2(code.words, imports);

  EmulatorConfig cfg{};
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;

  Emulator emu;
  REQUIRE(emu.Initialize(cfg));

  // First boot measures guest QPC inside MAP_JIT and leaves the module mapped for direct re-query.
  const BootReport boot = emu.LaunchXexBuffer("clock_probe.xex", xex, /*run_timeout_ms=*/2000U);
  REQUIRE(boot.ok);
  CHECK_FALSE(boot.crashed);

  const std::uint64_t freq = xello::base::QueryGuestTickFrequency();
  REQUIRE(freq == 49'875'000ULL);

  // Sample t0 from guest MAP_JIT execution of KeQueryPerformanceCounter alongside
  // CLOCK_MONOTONIC_RAW.
  xello::cpu::ppc::PPCContext ctx{};
  ctx.virtual_membase = emu.memory()->virtual_membase();
  ctx.physical_membase = emu.memory()->physical_ram_backing_rw();
  ctx.dirty_table_base = emu.memory()->dirty_table_base();
  const std::uint32_t probe_stack = emu.memory()->AllocateVirtual(
      0x10000U, xello::memory::host_page_size_16k, xello::memory::PageAccess::kReadWrite);
  REQUIRE(probe_stack != 0U);
  ctx.r[1] = static_cast<std::uint64_t>(probe_stack) + 0xF000ULL;

  const std::uint64_t host_t0_ns = ReadMonotonicRawNs();
  REQUIRE(emu.a64_backend()->Execute(&ctx, k_main_va));
  const std::uint64_t guest_t0 = ctx.r[3];

  std::this_thread::sleep_for(
      std::chrono::milliseconds(static_cast<std::int64_t>(measure_seconds * 1000.0)));

  const std::uint64_t host_t1_ns = ReadMonotonicRawNs();
  REQUIRE(emu.a64_backend()->Execute(&ctx, k_main_va));
  const std::uint64_t guest_t1 = ctx.r[3];

  const double host_sec = static_cast<double>(host_t1_ns - host_t0_ns) / 1e9;
  const double guest_sec = static_cast<double>(guest_t1 - guest_t0) / static_cast<double>(freq);
  const double drift_pct = std::abs(guest_sec - host_sec) / host_sec * 100.0;

  INFO("Measured " << host_sec << "s host vs " << guest_sec << "s guest (drift=" << drift_pct
                   << "%)");
  CHECK(guest_t1 > guest_t0);
  CHECK(drift_pct < 0.1);

  (void)emu.memory()->Deallocate(probe_stack);
  emu.Shutdown();
}

TEST_CASE("Emulator handles tight PPC spin-loop timeout, guarded guest fault, and error paths",
          "[emulator][safety]") {
  // 1. Uninitialized LaunchTitle fails gracefully.
  {
    Emulator uninit;
    const BootReport r = uninit.LaunchTitle("/nonexistent/path.xex", 100U);
    CHECK_FALSE(r.ok);
    CHECK(r.stop_reason == "emulator_not_initialized");
  }

  // 2. Missing path fails gracefully.
  {
    Emulator emu;
    REQUIRE(emu.Initialize());
    const BootReport r = emu.LaunchTitle("/nonexistent/xello_missing_title.iso", 100U);
    CHECK_FALSE(r.ok);
    CHECK(r.stop_reason == "path_not_found");
    emu.Shutdown();
  }

  // 3. Tight pure-JIT PPC spin-loop (`b .`, 0 HLE calls) cancels cleanly on timeout without
  // hanging!
  {
    const std::array<std::uint32_t, 1> spin_words = {
        PpcB(k_main_va, k_main_va),  // infinite self-branch
    };
    const std::vector<std::byte> spin_xex = BuildMinimalPpcXex2(spin_words);

    EmulatorConfig cfg{};
    cfg.enable_vblank_thread = false;
    cfg.enable_audio_pump = false;

    Emulator emu;
    REQUIRE(emu.Initialize(cfg));

    const auto t0 = std::chrono::steady_clock::now();
    const BootReport r = emu.LaunchXexBuffer("spin_loop.xex", spin_xex, /*run_timeout_ms=*/120U);
    const double wall_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    CHECK(r.ok);
    CHECK_FALSE(r.crashed);
    CHECK(r.stop_reason == "timeout");
    CHECK(r.compiled_functions >= 1U);
    CHECK(wall_ms < 2000.0);

    emu.Shutdown();
  }

  // 4. Guest null-page dereference is caught cleanly by A64ExceptionHandler without host crash!
  {
    const std::array<std::uint32_t, 3> fault_words = {
        PpcAddi(4U, 0U, 0),  // li r4, 0 (unmapped guest page 0x00000000)
        PpcLwz(3U, 4U, 0),   // lwz r3, 0(r4) -> guarded SIGSEGV
        ppc_blr,
    };
    const std::vector<std::byte> fault_xex = BuildMinimalPpcXex2(fault_words);

    EmulatorConfig cfg{};
    cfg.enable_vblank_thread = false;
    cfg.enable_audio_pump = false;

    Emulator emu;
    REQUIRE(emu.Initialize(cfg));

    const BootReport r =
        emu.LaunchXexBuffer("guest_fault.xex", fault_xex, /*run_timeout_ms=*/1000U);
    CHECK(r.ok);
    CHECK(r.crashed);
    CHECK(r.stop_reason.starts_with("guest_fault"));

    emu.Shutdown();
  }
}

TEST_CASE("Emulator handles unimplemented imports, traps, backend fallbacks, and launch edge cases",
          "[emulator][coverage]") {
  CHECK(xello::runtime::ModuleName() == "xello-runtime");
  CHECK(Emulator::LinkedModuleCount() == 15U);
  CHECK(Emulator::LinkedModules().size() == 15U);

  // 1. Unimplemented function + variable imports are stubbed safely and sorted by frequency.
  {
    // First 4 function thunks reside at 0x82002000, +0x10, +0x20, +0x30.
    constexpr std::uint32_t thunk0 = k_img_base + 0x2000U;  // xam.xex @991 (called 2x)
    constexpr std::uint32_t thunk1 = k_img_base + 0x2010U;  // xboxkrnl.exe @992 (called 1x)
    constexpr std::uint32_t thunk2 = k_img_base + 0x2020U;  // xam.xex @990 (called 1x)
    constexpr std::uint32_t thunk3 = k_img_base + 0x2030U;  // xam.xex @993 (called 1x)
    std::vector<SyntheticImport> imports = {
        {.library = "xam.xex", .ordinal = 991U, .thunk_va = 0U, .is_variable = false},
        {.library = "xboxkrnl.exe", .ordinal = 992U, .thunk_va = 0U, .is_variable = false},
        {.library = "xam.xex", .ordinal = 990U, .thunk_va = 0U, .is_variable = false},
        {.library = "xam.xex", .ordinal = 993U, .thunk_va = 0U, .is_variable = false},
        {.library = "xboxkrnl.exe", .ordinal = 994U, .thunk_va = 0U, .is_variable = true},
    };

    PpcCodeWriter w{.base_va = k_main_va, .words = {}};
    w.Emit(PpcMflr(0U));
    w.Emit(PpcStw(0U, 1U, 8));
    w.Emit(PpcAddi(1U, 1U, -64));
    w.Call(thunk0);
    w.Call(thunk0);
    w.Call(thunk1);
    w.Call(thunk2);
    w.Call(thunk3);
    w.Emit(PpcAddi(3U, 0U, 0));
    w.Emit(PpcAddi(1U, 1U, 64));
    w.Emit(PpcLwz(0U, 1U, 8));
    w.Emit(PpcMtlr(0U));
    w.Emit(ppc_blr);

    const std::vector<std::byte> xex = BuildMinimalPpcXex2(w.words, std::move(imports));

    EmulatorConfig cfg{};
    cfg.enable_vblank_thread = false;
    cfg.enable_audio_pump = false;

    Emulator emu;
    REQUIRE(emu.Initialize(cfg));
    const BootReport r = emu.LaunchXexBuffer("unimpl_test.xex", xex, /*run_timeout_ms=*/1000U);
    CHECK(r.ok);
    CHECK_FALSE(r.crashed);
    CHECK(r.unresolved_imports == 5U);
    REQUIRE(r.unimplemented_ordinals.size() == 4U);
    // Highest frequency first (xam.xex @991 x2), then tie-break by library then ordinal.
    CHECK(r.unimplemented_ordinals[0].library == "xam.xex");
    CHECK(r.unimplemented_ordinals[0].ordinal == 991U);
    CHECK(r.unimplemented_ordinals[0].hit_count == 2U);
    CHECK(r.unimplemented_ordinals[1].library == "xam.xex");
    CHECK(r.unimplemented_ordinals[1].ordinal == 990U);
    CHECK(r.unimplemented_ordinals[2].library == "xam.xex");
    CHECK(r.unimplemented_ordinals[2].ordinal == 993U);
    CHECK(r.unimplemented_ordinals[3].library == "xboxkrnl.exe");
    CHECK(r.unimplemented_ordinals[3].ordinal == 992U);
    emu.Shutdown();
  }

  // 2. Guest PPC unconditional trap (twi 31, 0, 0) terminates thread cleanly via TrapHandler.
  {
    const std::array<std::uint32_t, 2> trap_words = {
        0x0FE00000U,  // twi 31, r0, 0 (unconditional PPC trap)
        ppc_blr,
    };
    const std::vector<std::byte> trap_xex = BuildMinimalPpcXex2(trap_words);

    EmulatorConfig cfg{};
    cfg.enable_vblank_thread = false;
    cfg.enable_audio_pump = false;

    Emulator emu;
    REQUIRE(emu.Initialize(cfg));
    const BootReport r = emu.LaunchXexBuffer("trap_test.xex", trap_xex, /*run_timeout_ms=*/1000U);
    CHECK(r.ok);
    CHECK_FALSE(r.crashed);
    CHECK(r.stop_reason == "main_thread_exit");
    emu.Shutdown();
  }

  // 3. Backend fallbacks, dlc_dir/system_update_dir config, double-Initialize, and LaunchTitle
  //    edge cases (custom .xex name, re-launch, empty dir, corrupt XEX, uninitialized buffer).
  {
    ScopedTempDir tmp("edge_cases");
    const fs::path custom_dir = tmp.path / "custom_game";
    const fs::path empty_dir = tmp.path / "empty_game";
    const fs::path dlc_dir = tmp.path / "dlc";
    const fs::path sysupd_dir = tmp.path / "sysupd";
    fs::create_directories(custom_dir);
    fs::create_directories(empty_dir);
    fs::create_directories(dlc_dir);
    fs::create_directories(sysupd_dir);

    const std::array<std::uint32_t, 2> trivial_words = {
        PpcAddi(3U, 0U, 0),
        ppc_blr,
    };
    const std::vector<std::byte> trivial_xex = BuildMinimalPpcXex2(trivial_words);
    const fs::path custom_xex_path = custom_dir / "MyGame.XEX";
    WriteBinaryFile(custom_xex_path, trivial_xex);

    const fs::path corrupt_xex_path = tmp.path / "corrupt.xex";
    WriteTextFile(corrupt_xex_path, "NOT_A_VALID_XEX2_HEADER");

    // Uninitialized LaunchXexBuffer returns error cleanly.
    {
      Emulator uninit;
      const BootReport r = uninit.LaunchXexBuffer("uninit.xex", trivial_xex, 100U);
      CHECK_FALSE(r.ok);
      CHECK(r.stop_reason == "emulator_not_initialized");
    }

    EmulatorConfig cfg{};
    cfg.gpu_backend = GpuBackendKind::kMetal4;
    cfg.audio_backend = AudioBackendKind::kAuhal;
    cfg.input_backend = InputBackendKind::kGameController;
    cfg.dlc_dir = dlc_dir;
    cfg.system_update_dir = sysupd_dir;
    cfg.enable_vblank_thread = false;
    cfg.enable_audio_pump = false;

    Emulator emu;
    REQUIRE(emu.Initialize(cfg));
    // Re-initialize while already initialized cleanly tears down and rebuilds.
    REQUIRE(emu.Initialize(cfg));

    // Corrupt buffer via LaunchXexBuffer.
    const std::array<std::byte, 8> bad_bytes = {std::byte{'B'}, std::byte{'A'}, std::byte{'D'}};
    const BootReport bad_buf = emu.LaunchXexBuffer("bad.xex", bad_bytes, 100U);
    CHECK_FALSE(bad_buf.ok);
    CHECK(bad_buf.stop_reason.starts_with("xex_load_failed"));

    // Empty directory without any .xex fails with no_primary_xex_found.
    const BootReport no_xex = emu.LaunchTitle(empty_dir, 100U);
    CHECK_FALSE(no_xex.ok);
    CHECK(no_xex.stop_reason == "no_primary_xex_found");

    // Corrupt direct .xex file fails with xex_load_failed.
    const BootReport bad_file = emu.LaunchTitle(corrupt_xex_path, 100U);
    CHECK_FALSE(bad_file.ok);
    CHECK(bad_file.stop_reason.starts_with("xex_load_failed"));

    // Directory with non-default .XEX (case-insensitive discovery).
    const BootReport custom_ok = emu.LaunchTitle(custom_dir, 1000U);
    CHECK(custom_ok.ok);
    CHECK_FALSE(custom_ok.crashed);
    CHECK(custom_ok.stop_reason == "main_thread_exit");

    // Re-launching a second title on the same Emulator automatically re-initializes cleanly.
    const BootReport relaunch_ok = emu.LaunchTitle(custom_xex_path, 1000U);
    CHECK(relaunch_ok.ok);
    CHECK_FALSE(relaunch_ok.crashed);
    CHECK(relaunch_ok.stop_reason == "main_thread_exit");

    emu.Shutdown();
  }
}

TEST_CASE("BUG-15: TitleProfile CVars re-sync to live Emulator subsystems on launch",
          "[runtime][profile][bug15]") {
  auto& cvars = xello::base::CVarRegistry::Instance();
  xello::gpu::metal4::RegisterMetalFxCVars();
  xello::kernel::xam::RegisterXamLicenseMaskCVar();

  const std::string prev_upscaler = cvars.Get<std::string>("gpu.upscaler").value_or("spatial");
  const bool prev_hdr_edr = cvars.Get<bool>("gpu.hdr_edr").value_or(true);
  const std::int64_t prev_target_fps = cvars.Get<std::int64_t>("gpu.target_fps").value_or(120);
  const std::int64_t prev_license = cvars.Get<std::int64_t>("xam.license_mask").value_or(-1);
  auto lic_cvar = cvars.Register<std::int64_t>("xam", "license_mask", -1);
  auto upscaler_cvar = cvars.Register<std::string>("gpu", "upscaler", std::string("spatial"));
  auto hdr_cvar = cvars.Register<bool>("gpu", "hdr_edr", true);
  auto fps_cvar = cvars.Register<std::int64_t>("gpu", "target_fps", 120);
  lic_cvar.ResetToDefault();

  ScopedTempDir tmp("bug15_profile_sync");
  const fs::path profiles_dir = tmp.path / "profiles";
  fs::create_directories(profiles_dir);
  WriteTextFile(profiles_dir / "584D0001.toml",
                "title_name = \"BUG-15 Sync Probe\"\n"
                "title_id = \"584D0001\"\n"
                "[cvars.gpu]\n"
                "upscaler = \"temporal\"\n"
                "hdr_edr = false\n"
                "target_fps = 60\n"
                "[cvars.xam]\n"
                "license_mask = 0\n");

  const std::array<std::uint32_t, 2> exit_prog = {
      0x38600000U,  // li r3, 0
      0x4E800020U,  // blr
  };
  const std::vector<std::byte> xex = BuildMinimalPpcXex2(exit_prog);

  EmulatorConfig cfg{};
  cfg.gpu_backend = GpuBackendKind::kNull;
  cfg.audio_backend = AudioBackendKind::kNull;
  cfg.input_backend = InputBackendKind::kNull;
  cfg.profiles_dir = profiles_dir;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;
  cfg.enable_aot_cache = false;

  Emulator emu;
  REQUIRE(emu.Initialize(cfg));
  const BootReport report = emu.LaunchXexBuffer("bug15.xex", xex, 1000U);
  CHECK(report.ok);
  CHECK(emu.GetUpscalerMode() == xello::gpu::metal4::UpscalerMode::kTemporal);
  CHECK_FALSE(emu.IsHdrEdrEnabled());
  CHECK(emu.GetTargetFps() == 60U);
  REQUIRE(emu.kernel_state() != nullptr);
  CHECK(xello::kernel::xam::GetXamState(*emu.kernel_state()).content_manager().license_mask() ==
        0U);
  emu.Shutdown();

  // Restore global CVars cleanly so subsequent tests see baseline defaults.
  upscaler_cvar.ResetToDefault();
  hdr_cvar.ResetToDefault();
  fps_cvar.ResetToDefault();
  lic_cvar.ResetToDefault();
  (void)prev_upscaler;
  (void)prev_hdr_edr;
  (void)prev_target_fps;
  (void)prev_license;
}

TEST_CASE(
    "Emulator mounts embedded VFS STFS package and relaunches title in-place via "
    "XamContentLaunchImageFromFileInternal",
    "[runtime][emulator][e2e]") {
  // 1. Build target XEX2 (TitleID 0x5841144C) that calls ExTerminateTitleProcess(0x5841).
  std::vector<SyntheticImport> target_imports = {
      {.library = "xboxkrnl.exe", .ordinal = 0x001AU},  // ExTerminateTitleProcess
  };
  constexpr std::uint32_t k_first_thunk_va = k_img_base + 0x2000U;
  PpcCodeWriter target_code{.base_va = k_main_va, .words = {}};
  target_code.LoadU32(3U, 0x5841U);
  target_code.Call(k_first_thunk_va);
  target_code.Emit(ppc_blr);

  std::vector<std::byte> target_pe(k_img_size, std::byte{0});
  for (std::size_t i = 0U; i < target_code.words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(target_pe.data() + k_main_rva + (i * 4U), target_code.words[i]);
  }
  const std::vector<PdataSpec> target_pdatas = {
      {.begin_rva = k_main_rva, .insn_count = static_cast<std::uint32_t>(target_code.words.size())},
  };
  const std::vector<std::byte> target_xex =
      WrapPeIntoXex2(std::move(target_pe), target_imports, target_pdatas, 0x5841144CU, 0x639D55D4U);

  // 2. Pack target_xex into a clean-room synthetic read-only PIRS STFS container.
  constexpr std::uint64_t k_block_sz = 4096ULL;
  constexpr std::uint64_t k_hdr_sz = 0xB000ULL;
  const auto xex_blocks =
      static_cast<std::uint32_t>((target_xex.size() + k_block_sz - 1ULL) / k_block_sz);
  // Backing layout (read_only_format = true -> table_size_shift = 0):
  //   backing 0 (0xB000): L0 hash table (1 block)
  //   backing 1 (0xC000): Data block 0 = File Table (1 block)
  //   backing 2..(1+xex_blocks) (0xD000+): Data blocks 1..xex_blocks = default.xex (contiguous)
  const auto stfs_bytes = static_cast<std::size_t>(k_hdr_sz + ((2ULL + xex_blocks) * k_block_sz));
  std::vector<std::byte> stfs(stfs_bytes, std::byte{0});
  auto* stfs_u8 = reinterpret_cast<std::uint8_t*>(stfs.data());
  StoreBigEndian<std::uint32_t>(stfs_u8 + 0x000U, 0x50495253U);  // "PIRS"
  StoreBigEndian<std::uint32_t>(stfs_u8 + 0x340U, static_cast<std::uint32_t>(k_hdr_sz));
  StoreBigEndian<std::uint32_t>(stfs_u8 + 0x344U, 0x000D0000U);  // XBLA / full game package
  StoreBigEndian<std::uint32_t>(stfs_u8 + 0x348U, 2U);           // metadata_version = 2
  StoreBigEndian<std::uint32_t>(stfs_u8 + 0x360U, 0x5841144CU);  // title_id
  StoreBigEndian<std::uint32_t>(stfs_u8 + 0x3A9U, 0U);           // volume_type = STFS

  std::uint8_t* vd = stfs_u8 + 0x379U;
  vd[0] = 0x24U;                                  // descriptor_size
  vd[2] = 0x01U;                                  // read_only_format = true
  StoreLittleEndian<std::uint16_t>(vd + 3U, 1U);  // file_table_block_count = 1
  vd[5] = 0U;                                     // file_table_block_number = 0
  vd[6] = 0U;
  vd[7] = 0U;
  StoreBigEndian<std::uint32_t>(vd + 28U, 1U + xex_blocks);  // total_allocated_blocks
  StoreBigEndian<std::uint32_t>(vd + 32U, 0U);               // total_unallocated_blocks

  // Write slot 0 of File Table at offset 0xC000.
  std::uint8_t* ft = stfs_u8 + k_hdr_sz + k_block_sz;
  constexpr std::string_view inner_name = "default.xex";
  std::memcpy(ft, inner_name.data(), inner_name.size());
  ft[0x28U] = static_cast<std::uint8_t>(0x40U | inner_name.size());  // contiguous | name_len
  ft[0x29U] = static_cast<std::uint8_t>(xex_blocks & 0xFFU);
  ft[0x2AU] = static_cast<std::uint8_t>((xex_blocks >> 8U) & 0xFFU);
  ft[0x2BU] = static_cast<std::uint8_t>((xex_blocks >> 16U) & 0xFFU);
  ft[0x2FU] = 1U;  // start_block = 1 (LE24)
  ft[0x30U] = 0U;
  ft[0x31U] = 0U;
  StoreBigEndian<std::uint16_t>(ft + 0x32U, 0xFFFFU);  // root parent
  StoreBigEndian<std::uint32_t>(ft + 0x34U, static_cast<std::uint32_t>(target_xex.size()));

  std::memcpy(stfs_u8 + k_hdr_sz + (2ULL * k_block_sz), target_xex.data(), target_xex.size());

  // 3. Build launcher XEX2 (TitleID 0x43430840) calling XamContentLaunchImageFromFileInternal
  //    ("game:\\Content\\pkg.pirs", "default.xex").
  std::vector<SyntheticImport> launcher_imports = {
      {.library = "xam.xex", .ordinal = 0x0257U},  // XamContentLaunchImageFromFileInternal
  };
  constexpr std::uint32_t k_pkg_str_va = k_rdata_va + 0x500U;
  constexpr std::uint32_t k_xex_str_va = k_rdata_va + 0x560U;
  PpcCodeWriter launcher_code{.base_va = k_main_va, .words = {}};
  launcher_code.LoadU32(3U, k_pkg_str_va);
  launcher_code.LoadU32(4U, k_xex_str_va);
  launcher_code.Call(k_first_thunk_va);
  launcher_code.Emit(ppc_blr);

  std::vector<std::byte> launcher_pe(k_img_size, std::byte{0});
  for (std::size_t i = 0U; i < launcher_code.words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(launcher_pe.data() + k_main_rva + (i * 4U),
                                  launcher_code.words[i]);
  }
  constexpr std::string_view pkg_path = R"(game:\Content\pkg.pirs)";
  std::memcpy(launcher_pe.data() + (k_pkg_str_va - k_img_base), pkg_path.data(), pkg_path.size());
  std::memcpy(launcher_pe.data() + (k_xex_str_va - k_img_base), inner_name.data(),
              inner_name.size());
  const std::vector<PdataSpec> launcher_pdatas = {
      {.begin_rva = k_main_rva,
       .insn_count = static_cast<std::uint32_t>(launcher_code.words.size())},
  };
  const std::vector<std::byte> launcher_xex = WrapPeIntoXex2(
      std::move(launcher_pe), launcher_imports, launcher_pdatas, 0x43430840U, 0x4D8D9CDEU);

  // 4. Write launcher + embedded PIRS STFS to a temporary disc directory and launch via Emulator.
  ScopedTempDir tmp("stfs_content_relaunch");
  fs::create_directories(tmp.path / "Content");
  WriteBinaryFile(tmp.path / "default.xex", launcher_xex);
  WriteBinaryFile(tmp.path / "Content" / "pkg.pirs", stfs);

  EmulatorConfig cfg{};
  cfg.gpu_backend = GpuBackendKind::kNull;
  cfg.audio_backend = AudioBackendKind::kNull;
  cfg.input_backend = InputBackendKind::kNull;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;
  cfg.enable_aot_cache = false;

  Emulator emu;
  REQUIRE(emu.Initialize(cfg));
  const auto* gfx_before = emu.graphics_system();
  const auto* apu_before = emu.audio_system();
  const auto* hid_before = emu.input_system();

  const BootReport report = emu.LaunchTitle(tmp.path, 3000U);
  CHECK(report.ok);
  CHECK_FALSE(report.crashed);
  CHECK(report.title_id == 0x5841144CU);
  CHECK(report.media_id == 0x639D55D4U);
  CHECK(report.package_format == "STFS (PIRS)");
  CHECK(report.stop_reason == "title_terminated");
  CHECK(report.exit_code == 0x5841U);
  // Subsystem instance pointers must remain stable across in-place title relaunch.
  CHECK(emu.graphics_system() == gfx_before);
  CHECK(emu.audio_system() == apu_before);
  CHECK(emu.input_system() == hid_before);
  // ActiveTitleId must reflect the relaunched STFS title (0x5841144C) while live, then clear on
  // Shutdown().
  CHECK(emu.graphics_system()->ActiveTitleId() == 0x5841144CU);
  emu.Shutdown();
}

TEST_CASE(
    "KRN-NEW-05 & APP-NEW-02: ScopedSharedLifecycleLock + AcquireSubsystemSnapshot and "
    "memory.scribble_heap CVar registration",
    "[runtime][emulator][e2e][sprint5]") {
  auto& cvars = xello::base::CVarRegistry::Instance();
  xello::memory::RegisterMemoryCVars();
  auto scribble_cvar = cvars.Register<bool>("memory", "scribble_heap", false);
  scribble_cvar.ResetToDefault();
  REQUIRE(scribble_cvar.Set(true, xello::base::CVarSource::kProfileToml));

  EmulatorConfig cfg{};
  cfg.gpu_backend = GpuBackendKind::kNull;
  cfg.audio_backend = AudioBackendKind::kNull;
  cfg.input_backend = InputBackendKind::kNull;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;
  cfg.enable_aot_cache = false;

  Emulator emu;
  REQUIRE(emu.Initialize(cfg));
  REQUIRE(emu.memory() != nullptr);
  CHECK(emu.memory()->Config().scribble_heap);

  {
    Emulator::ScopedSharedLifecycleLock guard(emu);
    const Emulator::SubsystemSnapshot snap = emu.AcquireSubsystemSnapshot();
    CHECK(snap.memory.get() == emu.memory());
    CHECK(snap.graphics_system.get() == emu.graphics_system());
    CHECK(snap.audio_system.get() == emu.audio_system());
    CHECK(snap.input_system.get() == emu.input_system());
    CHECK(snap.kernel_state.get() == emu.kernel_state());
  }

  emu.SetResolutionScale(3U);
  CHECK(emu.GetResolutionScale() == 3U);

  emu.Shutdown();
  scribble_cvar.ResetToDefault();
}

TEST_CASE(
    "Sprint #13 [P0-RT-01] & [P1-APP-06]: Layered profiles clear between titles without losing "
    "kGlobalToml and user_profiles_dir overlays bundled profiles",
    "[runtime][emulator][e2e][sprint13]") {
  auto& cvars = xello::base::CVarRegistry::Instance();
  xello::gpu::metal4::RegisterEdramModeCVar();
  xello::gpu::metal4::RegisterReadbackModeCVar();
  xello::gpu::metal4::RegisterResolutionScaleCVar();

  auto edram_cvar = cvars.Register<std::string>("gpu", "edram_mode", std::string("auto"));
  auto readback_cvar = cvars.Register<std::string>("gpu", "readback_mode", std::string("auto"));
  auto scale_cvar = cvars.Register<std::int64_t>("gpu", "resolution_scale", 1);
  auto mute_cvar = cvars.Register<bool>("apu", "mute", false);
  auto stereo_cvar = cvars.Register<bool>("apu", "force_stereo", false);

  struct CleanupGuard {
    xello::base::CVarRegistry& reg;
    ~CleanupGuard() {
      (void)reg.ClearLayer(xello::base::CVarSource::kRuntimeOverride);
      (void)reg.ClearLayer(xello::base::CVarSource::kProfileToml);
      (void)reg.ClearLayer(xello::base::CVarSource::kGlobalToml);
    }
  } cleanup{cvars};

  (void)cvars.ClearLayer(xello::base::CVarSource::kRuntimeOverride);
  (void)cvars.ClearLayer(xello::base::CVarSource::kProfileToml);
  (void)cvars.ClearLayer(xello::base::CVarSource::kGlobalToml);

  // User global preferences must survive Title A -> Title B -> Shutdown intact.
  REQUIRE(edram_cvar.Set("tier_a", xello::base::CVarSource::kGlobalToml));
  REQUIRE(scale_cvar.Set(2, xello::base::CVarSource::kGlobalToml));
  REQUIRE(stereo_cvar.Set(true, xello::base::CVarSource::kGlobalToml));

  ScopedTempDir tmp("sprint13_layered_profiles");
  const fs::path bundled_dir = tmp.path / "bundled_profiles";
  const fs::path user_dir = tmp.path / "user_profiles";
  const fs::path title_a_dir = tmp.path / "title_a";
  const fs::path title_b_dir = tmp.path / "title_b";
  fs::create_directories(bundled_dir);
  fs::create_directories(user_dir);
  fs::create_directories(title_a_dir);
  fs::create_directories(title_b_dir);

  constexpr std::uint32_t k_tid_a = 0x584D00A1U;
  constexpr std::uint32_t k_tid_b = 0x584D00B2U;

  // Bundled profile for Title A sets edram_mode="tier_b", readback_mode="full", apu.mute=true.
  WriteTextFile(bundled_dir / "584D00A1.toml",
                "title_name = \"Title A Bundled\"\n"
                "title_id = \"584D00A1\"\n"
                "[cvars.gpu]\n"
                "edram_mode = \"tier_b\"\n"
                "readback_mode = \"full\"\n"
                "[cvars.apu]\n"
                "mute = true\n");
  // User overlay for Title A overrides ONLY edram_mode="auto", preserving bundled readback & mute.
  WriteTextFile(user_dir / "584D00A1.toml",
                "title_name = \"Title A User\"\n"
                "title_id = \"584D00A1\"\n"
                "[cvars.gpu]\n"
                "edram_mode = \"auto\"\n");

  const auto make_exit_xex = [](std::uint32_t tid, std::uint32_t exit_code) {
    std::vector<SyntheticImport> imports = {
        {.library = "xboxkrnl.exe", .ordinal = 0x001AU},  // ExTerminateTitleProcess
    };
    constexpr std::uint32_t k_first_thunk_va = k_img_base + 0x2000U;
    PpcCodeWriter code{.base_va = k_main_va, .words = {}};
    code.LoadU32(3U, exit_code);
    code.Call(k_first_thunk_va);
    code.Emit(ppc_blr);
    std::vector<std::byte> pe(k_img_size, std::byte{0});
    for (std::size_t i = 0U; i < code.words.size(); ++i) {
      StoreBigEndian<std::uint32_t>(pe.data() + k_main_rva + (i * 4U), code.words[i]);
    }
    const std::vector<PdataSpec> pdatas = {
        {.begin_rva = k_main_rva, .insn_count = static_cast<std::uint32_t>(code.words.size())},
    };
    return WrapPeIntoXex2(std::move(pe), imports, pdatas, tid, 0x00000001U);
  };

  WriteBinaryFile(title_a_dir / "default.xex", make_exit_xex(k_tid_a, 0xAAU));
  WriteBinaryFile(title_b_dir / "default.xex", make_exit_xex(k_tid_b, 0xBBU));

  EmulatorConfig cfg{};
  cfg.gpu_backend = GpuBackendKind::kNull;
  cfg.audio_backend = AudioBackendKind::kNull;
  cfg.input_backend = InputBackendKind::kNull;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;
  cfg.enable_aot_cache = false;
  cfg.profiles_dir = bundled_dir;
  cfg.user_profiles_dir = user_dir;

  Emulator emu;
  REQUIRE(emu.Initialize(cfg));

  // 1. Launch Title A: user overlay overrides edram_mode, bundled readback/mute still apply,
  //    global resolution_scale and force_stereo stay intact.
  std::string seen_a_edram;
  std::string seen_a_readback;
  std::int64_t seen_a_scale = 0;
  bool seen_a_mute = false;
  bool seen_a_stereo = false;
  emu.SetPostProfileAppliedCallback([&]() {
    seen_a_edram = edram_cvar.Get();
    seen_a_readback = readback_cvar.Get();
    seen_a_scale = scale_cvar.Get();
    seen_a_mute = mute_cvar.Get();
    seen_a_stereo = stereo_cvar.Get();
  });

  const BootReport rep_a = emu.LaunchTitle(title_a_dir, 3000U);
  REQUIRE(rep_a.ok);
  CHECK(rep_a.exit_code == 0xAAU);
  CHECK(seen_a_edram == "auto");
  CHECK(seen_a_readback == "full");
  CHECK(seen_a_scale == 2);
  CHECK(seen_a_mute);
  CHECK(seen_a_stereo);

  // 2. Launch Title B (no profile) on the SAME Emulator: Title A's profile must be completely
  //    cleared while kGlobalToml values (edram="tier_a", scale=2, stereo=true) are restored!
  std::string seen_b_edram;
  std::string seen_b_readback;
  std::int64_t seen_b_scale = 0;
  bool seen_b_mute = true;
  bool seen_b_stereo = false;
  emu.SetPostProfileAppliedCallback([&]() {
    seen_b_edram = edram_cvar.Get();
    seen_b_readback = readback_cvar.Get();
    seen_b_scale = scale_cvar.Get();
    seen_b_mute = mute_cvar.Get();
    seen_b_stereo = stereo_cvar.Get();
  });

  const BootReport rep_b = emu.LaunchTitle(title_b_dir, 3000U);
  REQUIRE(rep_b.ok);
  CHECK(rep_b.exit_code == 0xBBU);
  CHECK(seen_b_edram == "tier_a");
  CHECK(edram_cvar.Source() == xello::base::CVarSource::kGlobalToml);
  CHECK(seen_b_readback == "auto");
  CHECK(seen_b_scale == 2);
  CHECK_FALSE(seen_b_mute);
  CHECK(seen_b_stereo);
  CHECK_FALSE(emu.audio_system()->IsMuted());
  CHECK(emu.audio_system()->IsForceStereo());

  // 3. Consecutive LaunchXexBuffer calls reset cleanly via title_launched_ ([P2-BRG-04]).
  emu.SetPostProfileAppliedCallback({});
  const std::vector<std::byte> buf1 = make_exit_xex(k_tid_a, 0x11U);
  const std::vector<std::byte> buf2 = make_exit_xex(k_tid_b, 0x22U);
  const BootReport br1 = emu.LaunchXexBuffer("buf1.xex", buf1, 3000U);
  REQUIRE(br1.ok);
  CHECK(br1.exit_code == 0x11U);
  const BootReport br2 = emu.LaunchXexBuffer("buf2.xex", buf2, 3000U);
  REQUIRE(br2.ok);
  CHECK(br2.exit_code == 0x22U);
  CHECK(edram_cvar.Get() == "tier_a");
  CHECK(edram_cvar.Source() == xello::base::CVarSource::kGlobalToml);

  emu.Shutdown();
  CHECK(edram_cvar.Get() == "tier_a");
  CHECK(edram_cvar.Source() == xello::base::CVarSource::kGlobalToml);
  CHECK(scale_cvar.Get() == 2);
  CHECK_FALSE(mute_cvar.Get());
}

TEST_CASE(
    "Sprint #13 [P1-NET-02] & [P2-HID-04]: Title relaunch calls XNetCleanup, stops rumble, "
    "drains keystrokes, and clears Title A profile",
    "[runtime][emulator][e2e][sprint13]") {
  class SpyNetworkSystem final : public xello::net::INetworkSystem {
   public:
    explicit SpyNetworkSystem(std::atomic<std::uint32_t>* cleanup_counter)
        : cleanup_counter_(cleanup_counter) {}

    bool Initialize() override { return inner_.Initialize(); }
    void Shutdown() override { inner_.Shutdown(); }
    [[nodiscard]] bool IsInitialized() const noexcept override { return inner_.IsInitialized(); }
    [[nodiscard]] xello::net::NetworkMode mode() const noexcept override { return inner_.mode(); }
    [[nodiscard]] std::string_view BackendName() const noexcept override { return "spy"; }
    std::uint32_t Socket(std::int32_t af, std::int32_t type, std::int32_t protocol) override {
      return inner_.Socket(af, type, protocol);
    }
    std::int32_t CloseSocket(std::uint32_t sock) override { return inner_.CloseSocket(sock); }
    std::int32_t ShutdownSocket(std::uint32_t sock, std::int32_t how) override {
      return inner_.ShutdownSocket(sock, how);
    }
    std::int32_t IoctlSocket(std::uint32_t sock, std::uint32_t cmd, std::uint32_t* arg) override {
      return inner_.IoctlSocket(sock, cmd, arg);
    }
    std::int32_t SetSockOpt(std::uint32_t sock, std::int32_t level, std::int32_t optname,
                            std::span<const std::uint8_t> optval) override {
      return inner_.SetSockOpt(sock, level, optname, optval);
    }
    std::int32_t GetSockOpt(std::uint32_t sock, std::int32_t level, std::int32_t optname,
                            std::span<std::uint8_t> optval, std::uint32_t* inout_len) override {
      return inner_.GetSockOpt(sock, level, optname, optval, inout_len);
    }
    std::int32_t GetSockName(std::uint32_t sock, xello::net::SocketAddress* out_addr) override {
      return inner_.GetSockName(sock, out_addr);
    }
    std::int32_t Bind(std::uint32_t sock, const xello::net::SocketAddress& addr) override {
      return inner_.Bind(sock, addr);
    }
    std::int32_t Connect(std::uint32_t sock, const xello::net::SocketAddress& addr) override {
      return inner_.Connect(sock, addr);
    }
    std::int32_t Listen(std::uint32_t sock, std::int32_t backlog) override {
      return inner_.Listen(sock, backlog);
    }
    std::uint32_t Accept(std::uint32_t sock, xello::net::SocketAddress* out_addr) override {
      return inner_.Accept(sock, out_addr);
    }
    std::int32_t Select(xello::net::SelectFdSet* readfds, xello::net::SelectFdSet* writefds,
                        xello::net::SelectFdSet* exceptfds, std::int64_t timeout_us) override {
      return inner_.Select(readfds, writefds, exceptfds, timeout_us);
    }
    std::int32_t Recv(std::uint32_t sock, std::span<std::uint8_t> buf,
                      std::int32_t flags) override {
      return inner_.Recv(sock, buf, flags);
    }
    std::int32_t RecvFrom(std::uint32_t sock, std::span<std::uint8_t> buf, std::int32_t flags,
                          xello::net::SocketAddress* out_from) override {
      return inner_.RecvFrom(sock, buf, flags, out_from);
    }
    std::int32_t Send(std::uint32_t sock, std::span<const std::uint8_t> data,
                      std::int32_t flags) override {
      return inner_.Send(sock, data, flags);
    }
    std::int32_t SendTo(std::uint32_t sock, std::span<const std::uint8_t> data, std::int32_t flags,
                        const xello::net::SocketAddress& to) override {
      return inner_.SendTo(sock, data, flags, to);
    }
    [[nodiscard]] std::int32_t GetLastError() const noexcept override {
      return inner_.GetLastError();
    }
    void SetLastError(std::int32_t error) noexcept override { inner_.SetLastError(error); }
    std::uint32_t XNetStartup() override { return inner_.XNetStartup(); }
    std::uint32_t XNetCleanup() override {
      if (cleanup_counter_ != nullptr) {
        cleanup_counter_->fetch_add(1U, std::memory_order_acq_rel);
      }
      return inner_.XNetCleanup();
    }
    std::uint32_t GetTitleXnAddr(xello::net::XnAddr* out_addr) const override {
      return inner_.GetTitleXnAddr(out_addr);
    }
    [[nodiscard]] std::uint32_t GetEthernetLinkStatus() const noexcept override {
      return inner_.GetEthernetLinkStatus();
    }
    std::uint32_t CreateKey(xello::net::XnKid* out_kid, xello::net::XnKey* out_key) override {
      return inner_.CreateKey(out_kid, out_key);
    }
    std::uint32_t RegisterKey(const xello::net::XnKid& kid, const xello::net::XnKey& key) override {
      return inner_.RegisterKey(kid, key);
    }
    std::uint32_t UnregisterKey(const xello::net::XnKid& kid) override {
      return inner_.UnregisterKey(kid);
    }
    std::uint32_t XnAddrToInAddr(const xello::net::XnAddr& xnaddr, const xello::net::XnKid& kid,
                                 std::uint32_t* out_in_addr) override {
      return inner_.XnAddrToInAddr(xnaddr, kid, out_in_addr);
    }
    std::uint32_t InAddrToXnAddr(std::uint32_t in_addr, xello::net::XnAddr* out_xnaddr,
                                 xello::net::XnKid* out_kid) const override {
      return inner_.InAddrToXnAddr(in_addr, out_xnaddr, out_kid);
    }
    std::uint32_t UnregisterInAddr(std::uint32_t in_addr) override {
      return inner_.UnregisterInAddr(in_addr);
    }
    [[nodiscard]] std::uint32_t GetConnectStatus(std::uint32_t in_addr) const noexcept override {
      return inner_.GetConnectStatus(in_addr);
    }
    std::uint32_t QosListen(const xello::net::XnKid& kid, std::span<const std::uint8_t> data,
                            std::uint32_t bits_per_sec, std::uint32_t flags) override {
      return inner_.QosListen(kid, data, bits_per_sec, flags);
    }
    std::uint32_t QosLookup(std::span<const xello::net::XnAddr> targets,
                            std::span<const xello::net::XnKid> kids,
                            std::span<const xello::net::XnKey> keys, std::uint32_t flags,
                            std::vector<xello::net::QosProbeResult>* out_results) override {
      return inner_.QosLookup(targets, kids, keys, flags, out_results);
    }
    [[nodiscard]] std::vector<xello::net::SystemLinkPeer> DiscoverSystemLinkPeers() const override {
      return inner_.DiscoverSystemLinkPeers();
    }
    bool PublishSystemLinkService(std::string_view service_name, std::uint32_t title_id,
                                  std::uint16_t port) override {
      return inner_.PublishSystemLinkService(service_name, title_id, port);
    }
    void SetRestEndpoint(std::string_view endpoint_url) override {
      inner_.SetRestEndpoint(endpoint_url);
    }
    [[nodiscard]] std::string RestEndpoint() const override { return inner_.RestEndpoint(); }
    [[nodiscard]] bool IsRestConfigured() const noexcept override {
      return inner_.IsRestConfigured();
    }

   private:
    xello::net::NullNetworkSystem inner_;
    std::atomic<std::uint32_t>* cleanup_counter_ = nullptr;
  };

  auto& cvars = xello::base::CVarRegistry::Instance();
  xello::gpu::metal4::RegisterEdramModeCVar();
  auto edram_cvar = cvars.Register<std::string>("gpu", "edram_mode", std::string("auto"));
  struct CleanupGuard {
    xello::base::CVarRegistry& reg;
    ~CleanupGuard() {
      (void)reg.ClearLayer(xello::base::CVarSource::kProfileToml);
      (void)reg.ClearLayer(xello::base::CVarSource::kGlobalToml);
    }
  } cleanup{cvars};
  (void)cvars.ClearLayer(xello::base::CVarSource::kProfileToml);
  REQUIRE(edram_cvar.Set("tier_a", xello::base::CVarSource::kGlobalToml));

  // Target XEX2 (TitleID 0x584D00D2) exits with 0x7777.
  constexpr std::uint32_t k_first_thunk_va = k_img_base + 0x2000U;
  std::vector<SyntheticImport> target_imports = {
      {.library = "xboxkrnl.exe", .ordinal = 0x001AU},  // ExTerminateTitleProcess
  };
  PpcCodeWriter target_code{.base_va = k_main_va, .words = {}};
  target_code.LoadU32(3U, 0x7777U);
  target_code.Call(k_first_thunk_va);
  target_code.Emit(ppc_blr);
  std::vector<std::byte> target_pe(k_img_size, std::byte{0});
  for (std::size_t i = 0U; i < target_code.words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(target_pe.data() + k_main_rva + (i * 4U), target_code.words[i]);
  }
  const std::vector<std::byte> target_xex =
      WrapPeIntoXex2(std::move(target_pe), target_imports,
                     {{.begin_rva = k_main_rva,
                       .insn_count = static_cast<std::uint32_t>(target_code.words.size())}},
                     0x584D00D2U, 0x00000002U);

  // Launcher XEX2 (TitleID 0x584D00D1) relaunches "game:\\next.xex" via XamLoaderLaunchTitle
  // (xam.xex @0x01A4).
  std::vector<SyntheticImport> launcher_imports = {
      {.library = "xam.xex", .ordinal = 0x01A4U},  // XamLoaderLaunchTitle
  };
  constexpr std::uint32_t k_path_va = k_rdata_va + 0x500U;
  PpcCodeWriter launcher_code{.base_va = k_main_va, .words = {}};
  launcher_code.LoadU32(3U, k_path_va);
  launcher_code.LoadU32(4U, 0U);
  launcher_code.Call(k_first_thunk_va);
  launcher_code.Emit(ppc_blr);
  std::vector<std::byte> launcher_pe(k_img_size, std::byte{0});
  for (std::size_t i = 0U; i < launcher_code.words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(launcher_pe.data() + k_main_rva + (i * 4U),
                                  launcher_code.words[i]);
  }
  constexpr std::string_view next_path = R"(game:\next.xex)";
  std::memcpy(launcher_pe.data() + (k_path_va - k_img_base), next_path.data(), next_path.size());
  const std::vector<std::byte> launcher_xex =
      WrapPeIntoXex2(std::move(launcher_pe), launcher_imports,
                     {{.begin_rva = k_main_rva,
                       .insn_count = static_cast<std::uint32_t>(launcher_code.words.size())}},
                     0x584D00D1U, 0x00000001U);

  ScopedTempDir tmp("sprint13_relaunch_cleanup");
  const fs::path prof_dir = tmp.path / "profiles";
  const fs::path disc_dir = tmp.path / "disc";
  fs::create_directories(prof_dir);
  fs::create_directories(disc_dir);
  WriteBinaryFile(disc_dir / "default.xex", launcher_xex);
  WriteBinaryFile(disc_dir / "next.xex", target_xex);
  WriteTextFile(prof_dir / "584D00D1.toml",
                "title_name = \"Launcher\"\n"
                "title_id = \"584D00D1\"\n"
                "[cvars.gpu]\n"
                "edram_mode = \"tier_b\"\n");

  std::atomic<std::uint32_t> xnet_cleanup_calls{0U};
  EmulatorConfig cfg{};
  cfg.gpu_backend = GpuBackendKind::kNull;
  cfg.audio_backend = AudioBackendKind::kNull;
  cfg.input_backend = InputBackendKind::kNull;
  cfg.profiles_dir = prof_dir;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;
  cfg.enable_aot_cache = false;
  cfg.network_factory = [&xnet_cleanup_calls]() {
    return std::make_unique<SpyNetworkSystem>(&xnet_cleanup_calls);
  };

  Emulator emu;
  REQUIRE(emu.Initialize(cfg));
  auto* null_hid = dynamic_cast<xello::hid::NullInputSystem*>(emu.input_system());
  REQUIRE(null_hid != nullptr);

  int callback_stage = 0;
  std::string second_title_edram;
  emu.SetPostProfileAppliedCallback([&]() {
    ++callback_stage;
    if (callback_stage == 1) {
      // Simulate active rumble & pending keystroke during Title A before @0x01A4 relaunch.
      CHECK(edram_cvar.Get() == "tier_b");
      (void)null_hid->SetState(0U, {.left_motor_speed = 40000U, .right_motor_speed = 20000U});
      null_hid->PushVirtualKeystroke(
          {.virtual_key = 0x5800U, .unicode = 0U, .flags = 1U, .user_index = 0U, .hid_code = 0U});
    } else if (callback_stage == 2) {
      second_title_edram = edram_cvar.Get();
    }
  });

  const BootReport rep = emu.LaunchTitle(disc_dir, 3000U);
  REQUIRE(rep.ok);
  CHECK(rep.title_id == 0x584D00D2U);
  CHECK(rep.exit_code == 0x7777U);
  CHECK(xnet_cleanup_calls.load(std::memory_order_acquire) >= 1U);
  CHECK(second_title_edram == "tier_a");
  const xello::hid::XInputVibration vib = null_hid->GetLastVibration(0U);
  CHECK(vib.left_motor_speed == 0U);
  CHECK(vib.right_motor_speed == 0U);
  xello::hid::XInputKeystroke leftover{};
  CHECK(null_hid->GetKeystroke(xello::hid::user_index_any, 0U, &leftover) ==
        xello::hid::InputResult::kEmpty);
  emu.Shutdown();
}

TEST_CASE(
    "Sprint #13 [P0-RT-03]: 3-thread LaunchXexBuffer + InvalidateGuestCodeRange + Shutdown "
    "completes with zero deadlock",
    "[runtime][emulator][e2e][sprint13]") {
  const std::array<std::uint32_t, 2> spin_prog = {
      0x60000000U,  // nop
      0x4BFFFFFCU,  // b -4 (infinite loop)
  };
  const std::vector<std::byte> spin_xex = BuildMinimalPpcXex2(spin_prog);

  for (int iter = 0; iter < 5; ++iter) {
    EmulatorConfig cfg{};
    cfg.gpu_backend = GpuBackendKind::kNull;
    cfg.audio_backend = AudioBackendKind::kNull;
    cfg.input_backend = InputBackendKind::kNull;
    cfg.enable_vblank_thread = false;
    cfg.enable_audio_pump = false;
    cfg.enable_aot_cache = false;

    Emulator emu;
    REQUIRE(emu.Initialize(cfg));

    std::atomic<bool> stop_hammer{false};
    std::atomic<std::uint64_t> invalidations{0U};
    BootReport report{};

    // Thread 1: runs ExecuteLoadedTitle / DrainAndJoinGuestThreads.
    std::thread launcher(
        [&]() { report = emu.LaunchXexBuffer("spin_deadlock_test.xex", spin_xex, 10000U); });

    // Wait until guest main thread is executing.
    const auto wait_start = std::chrono::steady_clock::now();
    while (emu.lifecycle_state() != Emulator::LifecycleState::kRunning &&
           std::chrono::steady_clock::now() - wait_start < std::chrono::seconds(3)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(emu.lifecycle_state() == Emulator::LifecycleState::kRunning);

    // Thread 2: continuously invokes InvalidateGuestCodeRange + CaptureTelemetry + memory_shared().
    std::thread hammer([&]() {
      while (!stop_hammer.load(std::memory_order_acquire)) {
        (void)emu.InvalidateGuestCodeRange(0x82010000U, 0x1000U);
        (void)emu.CaptureTelemetry();
        (void)emu.memory_shared();
        invalidations.fetch_add(1U, std::memory_order_relaxed);
      }
    });

    while (invalidations.load(std::memory_order_relaxed) < 8U &&
           std::chrono::steady_clock::now() - wait_start < std::chrono::seconds(3)) {
      std::this_thread::yield();
    }

    // Thread 3: calls Shutdown() concurrently while Thread 1 runs and Thread 2 hammers.
    const auto t0 = std::chrono::steady_clock::now();
    emu.Shutdown();
    stop_hammer.store(true, std::memory_order_release);
    hammer.join();
    launcher.join();
    const auto shutdown_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();

    CHECK(shutdown_ms < 3000);
    CHECK(emu.lifecycle_state() == Emulator::LifecycleState::kIdle);
    CHECK(report.ok);
    CHECK_FALSE(report.crashed);
  }
}

TEST_CASE(
    "Sprint #13 [P0-RT-04] & [P2-BRG-04]: Pre-load 000B0000 Title Update overrides base "
    "default.xex and LaunchTitle(container, relative_xex) registers disc: symlink",
    "[runtime][emulator][e2e][sprint13]") {
  constexpr std::uint32_t k_tu_tid = 0x584D0099U;
  constexpr std::uint32_t k_first_thunk_va = k_img_base + 0x2000U;
  const auto make_exit_xex = [](std::uint32_t tid, std::uint32_t exit_code) {
    std::vector<SyntheticImport> imports = {
        {.library = "xboxkrnl.exe", .ordinal = 0x001AU},  // ExTerminateTitleProcess
    };
    PpcCodeWriter code{.base_va = k_main_va, .words = {}};
    code.LoadU32(3U, exit_code);
    code.Call(k_first_thunk_va);
    code.Emit(ppc_blr);
    std::vector<std::byte> pe(k_img_size, std::byte{0});
    for (std::size_t i = 0U; i < code.words.size(); ++i) {
      StoreBigEndian<std::uint32_t>(pe.data() + k_main_rva + (i * 4U), code.words[i]);
    }
    return WrapPeIntoXex2(
        std::move(pe), imports,
        {{.begin_rva = k_main_rva, .insn_count = static_cast<std::uint32_t>(code.words.size())}},
        tid, 0x00000001U);
  };

  ScopedTempDir tmp("sprint13_tu_preload");
  const fs::path base_dir = tmp.path / "base_disc";
  const fs::path content_root = tmp.path / "content";
  const fs::path tu_extracted = content_root / "0000000000000000" / "584D0099" / "000B0000" / "tu1";
  fs::create_directories(base_dir / "sub");
  fs::create_directories(tu_extracted);

  // Base default.xex exits with 0x1111; Title Update default.xex exits with 0x2222!
  WriteBinaryFile(base_dir / "default.xex", make_exit_xex(k_tu_tid, 0x1111U));
  WriteBinaryFile(base_dir / "sub" / "alt.xex", make_exit_xex(0x584D009AU, 0x3333U));
  WriteBinaryFile(tu_extracted / "default.xex", make_exit_xex(k_tu_tid, 0x2222U));

  EmulatorConfig cfg{};
  cfg.gpu_backend = GpuBackendKind::kNull;
  cfg.audio_backend = AudioBackendKind::kNull;
  cfg.input_backend = InputBackendKind::kNull;
  cfg.content_root = content_root;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;
  cfg.enable_aot_cache = false;

  Emulator emu;
  REQUIRE(emu.Initialize(cfg));

  // 1. Launching base_dir must mount the 000B0000 TU overlay BEFORE loading game:\default.xex,
  //    producing exit code 0x2222 (from TU) instead of 0x1111 (from base)!
  const BootReport tu_rep = emu.LaunchTitle(base_dir, 3000U);
  REQUIRE(tu_rep.ok);
  CHECK_FALSE(tu_rep.crashed);
  CHECK(tu_rep.title_id == k_tu_tid);
  CHECK(tu_rep.exit_code == 0x2222U);
  REQUIRE(emu.vfs() != nullptr);
  CHECK(emu.vfs()->TitleUpdateOverlayCount() >= 1U);

  // 2. Launching explicit relative XEX inside container registers disc: symlink &
  // active_disc_path_.
  const BootReport rel_rep = emu.LaunchTitle(base_dir, "sub/alt.xex", 3000U);
  REQUIRE(rel_rep.ok);
  CHECK_FALSE(rel_rep.crashed);
  CHECK(rel_rep.title_id == 0x584D009AU);
  CHECK(rel_rep.exit_code == 0x3333U);
  CHECK(emu.ActiveDiscPath() == base_dir.string());
  CHECK(emu.vfs()->ResolveSymbolicLinks("disc:") == std::string(xello::vfs::kCdromDevicePath));

  emu.Shutdown();
}

TEST_CASE(
    "Sprint 14: Disc-embedded 00000002 STFS Marketplace DLC auto-discovered and mounted across "
    "@0x0257 PIRS relaunch",
    "[runtime][emulator][e2e][sprint14]") {
  constexpr std::uint32_t k_launcher_tid = 0x43430840U;
  constexpr std::uint32_t k_target_tid = 0x5841144CU;
  constexpr std::uint32_t k_first_thunk_va = k_img_base + 0x2000U;
  constexpr std::uint32_t k_thunk_stride = 0x10U;

  // Helper building a single-file read-only PIRS STFS container with configurable content_type
  // and title_id.
  const auto make_single_file_stfs = [](std::uint32_t title_id, std::uint32_t content_type,
                                        std::string_view display_name, std::string_view inner_name,
                                        std::span<const std::byte> payload) {
    constexpr std::uint64_t k_block_sz = 4096ULL;
    constexpr std::uint64_t k_hdr_sz = 0xB000ULL;
    const auto payload_blocks = std::max<std::uint32_t>(
        1U, static_cast<std::uint32_t>((payload.size() + k_block_sz - 1ULL) / k_block_sz));
    const auto stfs_bytes =
        static_cast<std::size_t>(k_hdr_sz + ((2ULL + payload_blocks) * k_block_sz));
    std::vector<std::byte> stfs(stfs_bytes, std::byte{0});
    auto* u8 = reinterpret_cast<std::uint8_t*>(stfs.data());
    StoreBigEndian<std::uint32_t>(u8 + 0x000U, 0x50495253U);  // "PIRS"
    StoreBigEndian<std::uint32_t>(u8 + 0x340U, static_cast<std::uint32_t>(k_hdr_sz));
    StoreBigEndian<std::uint32_t>(u8 + 0x344U, content_type);
    StoreBigEndian<std::uint32_t>(u8 + 0x348U, 2U);
    StoreBigEndian<std::uint32_t>(u8 + 0x360U, title_id);
    StoreBigEndian<std::uint32_t>(u8 + 0x3A9U, 0U);  // STFS
    // UTF-16BE display name at 0x411.
    for (std::size_t i = 0U; i < display_name.size() && i < 64U; ++i) {
      StoreBigEndian<std::uint16_t>(u8 + 0x411U + (i * 2U),
                                    static_cast<std::uint16_t>(display_name[i]));
    }
    std::uint8_t* vd = u8 + 0x379U;
    vd[0] = 0x24U;
    vd[2] = 0x01U;  // read_only_format = true
    StoreLittleEndian<std::uint16_t>(vd + 3U, 1U);
    StoreBigEndian<std::uint32_t>(vd + 28U, 1U + payload_blocks);

    std::uint8_t* ft = u8 + k_hdr_sz + k_block_sz;
    std::memcpy(ft, inner_name.data(), inner_name.size());
    ft[0x28U] = static_cast<std::uint8_t>(0x40U | inner_name.size());
    ft[0x29U] = static_cast<std::uint8_t>(payload_blocks & 0xFFU);
    ft[0x2AU] = static_cast<std::uint8_t>((payload_blocks >> 8U) & 0xFFU);
    ft[0x2BU] = static_cast<std::uint8_t>((payload_blocks >> 16U) & 0xFFU);
    ft[0x2FU] = 1U;
    StoreBigEndian<std::uint16_t>(ft + 0x32U, 0xFFFFU);
    StoreBigEndian<std::uint32_t>(ft + 0x34U, static_cast<std::uint32_t>(payload.size()));
    std::memcpy(u8 + k_hdr_sz + (2ULL * k_block_sz), payload.data(), payload.size());
    return stfs;
  };

  // 1. Build target XEX2 (0x5841144C) that:
  //    a) Calls XamContentCreateEnumerator(0, 0, 2 /*kMarketplaceContent*/, 0, 4, &buf_sz, &enum_h)
  //    b) Calls XamEnumerate(enum_h, 0, &items_buf, 0x600, &count, 0)
  //    c) Calls XamContentCreate(0, "ep1", &items_buf, 3 /*OPEN_EXISTING*/, &disp, &lic, 0)
  //    d) Opens "ep1:\\ep1_data.bin" via NtCreateFile, reads 4-byte magic via NtReadFile
  //    e) Closes handles + XamContentClose("ep1") + ExTerminateTitleProcess(magic_word)
  std::vector<SyntheticImport> target_imports = {
      {.library = "xam.xex", .ordinal = 0x025CU},       // [0] XamContentCreateEnumerator
      {.library = "xam.xex", .ordinal = 0x0250U},       // [1] XamEnumerate
      {.library = "xam.xex", .ordinal = 0x0258U},       // [2] XamContentCreate
      {.library = "xam.xex", .ordinal = 0x025AU},       // [3] XamContentClose
      {.library = "xboxkrnl.exe", .ordinal = 0x00D2U},  // [4] NtCreateFile
      {.library = "xboxkrnl.exe", .ordinal = 0x00F0U},  // [5] NtReadFile
      {.library = "xboxkrnl.exe", .ordinal = 0x00CFU},  // [6] NtClose
      {.library = "xboxkrnl.exe", .ordinal = 0x001AU},  // [7] ExTerminateTitleProcess
  };
  const auto thunk_va = [&](std::uint32_t idx) -> std::uint32_t {
    return k_first_thunk_va + (idx * k_thunk_stride);
  };

  constexpr std::uint32_t k_root_str_va = k_rdata_va + 0x500U;
  constexpr std::uint32_t k_file_str_va = k_rdata_va + 0x520U;
  constexpr std::uint32_t k_ansi_str_va = k_data_va + 0x100U;
  constexpr std::uint32_t k_obj_attr_va = k_data_va + 0x110U;
  constexpr std::uint32_t k_buf_sz_va = k_data_va + 0x130U;
  constexpr std::uint32_t k_enum_h_va = k_data_va + 0x134U;
  constexpr std::uint32_t k_count_va = k_data_va + 0x138U;
  constexpr std::uint32_t k_disp_va = k_data_va + 0x13CU;
  constexpr std::uint32_t k_lic_va = k_data_va + 0x140U;
  constexpr std::uint32_t k_file_h_va = k_data_va + 0x144U;
  constexpr std::uint32_t k_iosb_va = k_data_va + 0x150U;
  constexpr std::uint32_t k_read_buf_va = k_data_va + 0x160U;
  constexpr std::uint32_t k_items_buf_va = k_data_va + 0x200U;

  PpcCodeWriter tc{.base_va = k_main_va, .words = {}};
  // XamContentCreateEnumerator(user=0, dev=0, type=2, flags=0, max=4, &buf_sz, &enum_h)
  tc.LoadU32(3U, 0U);
  tc.LoadU32(4U, 0U);
  tc.LoadU32(5U, 2U);
  tc.LoadU32(6U, 0U);
  tc.LoadU32(7U, 4U);
  tc.LoadU32(8U, k_buf_sz_va);
  tc.LoadU32(9U, k_enum_h_va);
  tc.Call(thunk_va(0U));

  // XamEnumerate(enum_h, 0, items_buf, 0x600, &count, 0)
  tc.LoadU32(11U, k_enum_h_va);
  tc.Emit(0x806B0000U);  // lwz r3, 0(r11)
  tc.LoadU32(4U, 0U);
  tc.LoadU32(5U, k_items_buf_va);
  tc.LoadU32(6U, 0x600U);
  tc.LoadU32(7U, k_count_va);
  tc.LoadU32(8U, 0U);
  tc.Call(thunk_va(1U));

  // XamContentCreate(user=0, "ep1", items_buf, 3 /*OPEN_EXISTING*/, &disp, &lic, 0)
  tc.LoadU32(3U, 0U);
  tc.LoadU32(4U, k_root_str_va);
  tc.LoadU32(5U, k_items_buf_va);
  tc.LoadU32(6U, 3U);
  tc.LoadU32(7U, k_disp_va);
  tc.LoadU32(8U, k_lic_va);
  tc.LoadU32(9U, 0U);
  tc.Call(thunk_va(2U));

  // NtCreateFile(&file_h, GENERIC_READ=0x80000000, &obj_attr, &iosb, 0, 0, 1, 1 /*FILE_OPEN*/, 0)
  // Zero the 9th stack arg (`create_options` at `r1 + 0x54`) so scribble-filled stacks never set
  // `FILE_DIRECTORY_FILE`.
  tc.LoadU32(0U, 0U);
  tc.Emit(0x90010054U);  // stw r0, 0x54(r1)
  tc.LoadU32(3U, k_file_h_va);
  tc.LoadU32(4U, 0x80000000U);
  tc.LoadU32(5U, k_obj_attr_va);
  tc.LoadU32(6U, k_iosb_va);
  tc.LoadU32(7U, 0U);
  tc.LoadU32(8U, 0U);
  tc.LoadU32(9U, 1U);
  tc.LoadU32(10U, 1U);
  tc.Call(thunk_va(4U));

  // NtReadFile(file_h, 0, 0, 0, &iosb, read_buf, 4, 0)
  tc.LoadU32(11U, k_file_h_va);
  tc.Emit(0x806B0000U);  // lwz r3, 0(r11)
  tc.LoadU32(4U, 0U);
  tc.LoadU32(5U, 0U);
  tc.LoadU32(6U, 0U);
  tc.LoadU32(7U, k_iosb_va);
  tc.LoadU32(8U, k_read_buf_va);
  tc.LoadU32(9U, 4U);
  tc.LoadU32(10U, 0U);
  tc.Call(thunk_va(5U));

  // NtClose(file_h), NtClose(enum_h), XamContentClose("ep1", 0)
  tc.LoadU32(11U, k_file_h_va);
  tc.Emit(0x806B0000U);
  tc.Call(thunk_va(6U));
  tc.LoadU32(11U, k_enum_h_va);
  tc.Emit(0x806B0000U);
  tc.Call(thunk_va(6U));
  tc.LoadU32(3U, k_root_str_va);
  tc.LoadU32(4U, 0U);
  tc.Call(thunk_va(3U));

  // ExTerminateTitleProcess(*(u32*)read_buf) -> returns exact 4-byte DLC payload magic!
  tc.LoadU32(11U, k_read_buf_va);
  tc.Emit(0x806B0000U);
  tc.Call(thunk_va(7U));
  tc.Emit(ppc_blr);

  std::vector<std::byte> target_pe(k_img_size, std::byte{0});
  for (std::size_t i = 0U; i < tc.words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(target_pe.data() + k_main_rva + (i * 4U), tc.words[i]);
  }
  constexpr std::string_view k_root_name = "ep1";
  constexpr std::string_view k_dlc_file_path = R"(ep1:\ep1_data.bin)";
  std::memcpy(target_pe.data() + (k_root_str_va - k_img_base), k_root_name.data(),
              k_root_name.size());
  std::memcpy(target_pe.data() + (k_file_str_va - k_img_base), k_dlc_file_path.data(),
              k_dlc_file_path.size());
  // Populate ANSI_STRING { Length, MaximumLength, Buffer } & OBJECT_ATTRIBUTES { 0, &ansi, 0 }.
  StoreBigEndian<std::uint16_t>(target_pe.data() + (k_ansi_str_va - k_img_base) + 0U,
                                static_cast<std::uint16_t>(k_dlc_file_path.size()));
  StoreBigEndian<std::uint16_t>(target_pe.data() + (k_ansi_str_va - k_img_base) + 2U,
                                static_cast<std::uint16_t>(k_dlc_file_path.size() + 1U));
  StoreBigEndian<std::uint32_t>(target_pe.data() + (k_ansi_str_va - k_img_base) + 4U,
                                k_file_str_va);
  StoreBigEndian<std::uint32_t>(target_pe.data() + (k_obj_attr_va - k_img_base) + 4U,
                                k_ansi_str_va);

  const std::vector<std::byte> target_xex = WrapPeIntoXex2(
      std::move(target_pe), target_imports,
      {{.begin_rva = k_main_rva, .insn_count = static_cast<std::uint32_t>(tc.words.size())}},
      k_target_tid, 0x639D55D4U);

  const std::vector<std::byte> base_pirs = make_single_file_stfs(
      k_target_tid, 0x000D0000U, "Base Episode Package", "default.xex", target_xex);

  constexpr std::array<std::uint8_t, 4> k_ep1_magic = {0x45U, 0x50U, 0x30U, 0x31U};  // 'EP01'
  const std::vector<std::byte> ep1_dlc =
      make_single_file_stfs(k_target_tid, 0x00000002U, "Episode 1 DLC", "ep1_data.bin",
                            std::as_bytes(std::span(k_ep1_magic)));

  // 2. Build launcher XEX2 (0x43430840) calling @0x0257 on the base PIRS package.
  std::vector<SyntheticImport> launcher_imports = {
      {.library = "xam.xex", .ordinal = 0x0257U},
  };
  constexpr std::uint32_t k_pkg_str_va = k_rdata_va + 0x500U;
  constexpr std::uint32_t k_xex_str_va = k_rdata_va + 0x580U;
  PpcCodeWriter lc{.base_va = k_main_va, .words = {}};
  lc.LoadU32(3U, k_pkg_str_va);
  lc.LoadU32(4U, k_xex_str_va);
  lc.Call(k_first_thunk_va);
  lc.Emit(ppc_blr);

  std::vector<std::byte> launcher_pe(k_img_size, std::byte{0});
  for (std::size_t i = 0U; i < lc.words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(launcher_pe.data() + k_main_rva + (i * 4U), lc.words[i]);
  }
  constexpr std::string_view k_pirs_vfs_path =
      R"(game:\Content\0000000000000000\5841144C\000D0000\BASE00000000000000000000000000000000000001)";
  constexpr std::string_view k_inner_xex = "default.xex";
  std::memcpy(launcher_pe.data() + (k_pkg_str_va - k_img_base), k_pirs_vfs_path.data(),
              k_pirs_vfs_path.size());
  std::memcpy(launcher_pe.data() + (k_xex_str_va - k_img_base), k_inner_xex.data(),
              k_inner_xex.size());
  const std::vector<std::byte> launcher_xex = WrapPeIntoXex2(
      std::move(launcher_pe), launcher_imports,
      {{.begin_rva = k_main_rva, .insn_count = static_cast<std::uint32_t>(lc.words.size())}},
      k_launcher_tid, 0x4D8D9CDEU);

  // 3. Lay out authentic retail disc directory structure with a 42-char 00000002/ STFS DLC pack.
  ScopedTempDir tmp("s14_disc_dlc_relaunch");
  const fs::path base_dir = tmp.path / "Content" / "0000000000000000" / "5841144C" / "000D0000";
  const fs::path dlc_dir = tmp.path / "Content" / "0000000000000000" / "5841144C" / "00000002";
  fs::create_directories(base_dir);
  fs::create_directories(dlc_dir);
  WriteBinaryFile(tmp.path / "default.xex", launcher_xex);
  WriteBinaryFile(base_dir / "BASE00000000000000000000000000000000000001", base_pirs);
  WriteBinaryFile(dlc_dir / "AF91A53C69B3539F64BE4EC685FC58848C04E7C058", ep1_dlc);

  EmulatorConfig cfg{};
  cfg.gpu_backend = GpuBackendKind::kNull;
  cfg.audio_backend = AudioBackendKind::kNull;
  cfg.input_backend = InputBackendKind::kNull;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;
  cfg.enable_aot_cache = false;

  Emulator emu;
  REQUIRE(emu.Initialize(cfg));
  const BootReport rep = emu.LaunchTitle(tmp.path, 5000U);
  REQUIRE(rep.ok);
  CHECK_FALSE(rep.crashed);
  CHECK(rep.title_id == k_target_tid);
  CHECK(rep.stop_reason == "title_terminated");
  // Exact 4-byte magic 'EP01' read from disc-embedded 00000002/ STFS DLC AFTER @0x0257 relaunch!
  CHECK(rep.exit_code == 0x45503031U);
  REQUIRE(emu.vfs() != nullptr);
  CHECK(emu.vfs()->ResolveSymbolicLinks("disc:") == std::string(xello::vfs::kCdromDevicePath));
  REQUIRE(emu.kernel_state() != nullptr);
  CHECK(emu.kernel_state()->object_table().ActiveHandleCount() == 0U);
  emu.Shutdown();
}
