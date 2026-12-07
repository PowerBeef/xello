// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/bit_ops.h"
#include "xello/base/endian.h"
#include "xello/kernel/export_resolver.h"
#include "xello/kernel/xex_headers.h"
#include "xello/kernel/xex_module.h"
#include "xello/memory/memory.h"
#include "xello/vfs/host_path_device.h"
#include "xello/vfs/overlay_device.h"
#include "xello/vfs/virtual_file_system.h"

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using xello::base::AlignUp;
using xello::base::StoreBigEndian;
using xello::base::StoreLittleEndian;
using namespace xello::kernel;

struct SyntheticImportSpec {
  std::string library;
  std::uint16_t ordinal = 0U;
  bool is_variable = false;
  std::uint32_t out_table_va = 0U;
  std::uint32_t out_thunk_va = 0U;
};

struct SyntheticExportSpec {
  std::uint16_t ordinal = 0U;
  std::string name;
  std::uint32_t fn_rva = 0U;
};

struct SyntheticXexOptions {
  std::uint32_t base_address = 0x82000000U;
  std::uint32_t image_size = 0x5000U;  // 20 KiB (>= 5 pages: hdr, .text, .rdata, .data, .pdata)
  std::uint32_t entry_rva = 0x1000U;
  std::uint32_t title_id = 0x4D530919U;
  std::uint32_t media_id = 0x12345678U;
  std::uint32_t version_raw = (2U << 28U) | (0U << 24U) | (17559U << 8U) | 0U;
  std::uint32_t default_stack_size = 0x10000U;
  std::uint32_t default_heap_size = 0x20000U;
  Xex2ModuleFlags module_flags = Xex2ModuleFlags::kTitle | Xex2ModuleFlags::kUserMode;
  std::string original_pe_name = "test_title.exe";
  Xex2EncryptionType encryption = Xex2EncryptionType::kNotEncrypted;
  Xex2CompressionType compression = Xex2CompressionType::kNone;
  Aes128Key master_key = XexKeyRing::kDevkitKey;
  Aes128Key session_key = {0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87,
                           0x98, 0xA9, 0xBA, 0xCB, 0xDC, 0xED, 0xFE, 0x0F};
  std::uint32_t lzx_window_size = 0x8000U;  // 32 KiB (window_bits = 15)
  bool split_lzx_blocks = true;
  std::vector<SyntheticImportSpec> imports;
  std::vector<SyntheticExportSpec> exports;
};

struct SyntheticXexOutput {
  std::vector<std::byte> xex_bytes;
  std::vector<std::byte> expected_pe_image;
  std::vector<SyntheticImportSpec> placed_imports;
};

// Encodes raw bytes as a valid Microsoft LZX Uncompressed Block (block type 3 = 0b011).
std::vector<std::byte> EncodeLzxUncompressedStream(std::span<const std::byte> payload) {
  const auto len = static_cast<std::uint32_t>(payload.size());
  // Bitstream layout (MSB-first within 16-bit little-endian words):
  //   bit 0:     0 (intel_filesize = 0)
  //   bits 1..3: 0b011 (LZX_BLOCKTYPE_UNCOMPRESSED)
  //   bits 4..27: 24-bit uncompressed block length
  //   bits 28..31: 0b0000 alignment pad to 16-bit boundary
  const std::uint16_t word0 = static_cast<std::uint16_t>((3U << 12U) | ((len >> 12U) & 0x0FFFU));
  const std::uint16_t word1 = static_cast<std::uint16_t>((len & 0x0FFFU) << 4U);

  std::vector<std::byte> stream;
  stream.reserve(4U + 12U + payload.size() + 2U);

  const auto push_le16 = [&](std::uint16_t v) {
    stream.push_back(static_cast<std::byte>(v & 0xFFU));
    stream.push_back(static_cast<std::byte>((v >> 8U) & 0xFFU));
  };
  const auto push_le32 = [&](std::uint32_t v) {
    stream.push_back(static_cast<std::byte>(v & 0xFFU));
    stream.push_back(static_cast<std::byte>((v >> 8U) & 0xFFU));
    stream.push_back(static_cast<std::byte>((v >> 16U) & 0xFFU));
    stream.push_back(static_cast<std::byte>((v >> 24U) & 0xFFU));
  };

  push_le16(word0);
  push_le16(word1);
  // Stored R0, R1, R2 (each must be < window_size).
  push_le32(1U);
  push_le32(1U);
  push_le32(1U);

  stream.insert(stream.end(), payload.begin(), payload.end());
  if ((payload.size() & 1U) != 0U) {
    stream.push_back(std::byte{0});
  }
  return stream;
}

SyntheticXexOutput BuildSyntheticXex2(const SyntheticXexOptions& opts) {
  SyntheticXexOutput out{};
  out.placed_imports = opts.imports;

  // 1. Build a virtual-layout PE32 image with .text, .rdata, .data, and .pdata sections.
  std::vector<std::byte> pe(opts.image_size, std::byte{0});
  auto* pe_u8 = reinterpret_cast<std::uint8_t*>(pe.data());

  // DOS header
  StoreLittleEndian<std::uint16_t>(pe_u8 + 0x00U, 0x5A4DU);  // "MZ"
  constexpr std::uint32_t kPeOffset = 0x80U;
  StoreLittleEndian<std::uint32_t>(pe_u8 + 0x3CU, kPeOffset);

  // NT signature + COFF header
  StoreLittleEndian<std::uint32_t>(pe_u8 + kPeOffset, 0x00004550U);    // "PE\0\0"
  StoreLittleEndian<std::uint16_t>(pe_u8 + kPeOffset + 4U, 0x01F2U);   // PowerPC BE
  StoreLittleEndian<std::uint16_t>(pe_u8 + kPeOffset + 6U, 4U);        // NumberOfSections
  StoreLittleEndian<std::uint16_t>(pe_u8 + kPeOffset + 20U, 0xE0U);    // SizeOfOptionalHeader
  StoreLittleEndian<std::uint16_t>(pe_u8 + kPeOffset + 22U, 0x0102U);  // Characteristics

  // PE32 Optional header (224 bytes = 0xE0)
  const std::size_t opt_off = kPeOffset + 24U;
  StoreLittleEndian<std::uint16_t>(pe_u8 + opt_off + 0U, 0x010BU);          // PE32 magic
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 16U, opts.entry_rva);  // AddressOfEntryPoint
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 28U, opts.base_address);  // ImageBase
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 56U, opts.image_size);    // SizeOfImage
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 92U, 16U);  // NumberOfRvaAndSizes

  // DataDirectory[3] = Exception (.pdata at RVA 0x4000, 3 entries = 24 bytes)
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 0U, 0x4000U);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 4U, 24U);

  // Write 4 section headers (.text, .rdata, .data, .pdata)
  const auto write_section = [&](std::size_t idx, const char* name, std::uint32_t va,
                                 std::uint32_t vsize, std::uint32_t chars) {
    std::uint8_t* s = pe_u8 + opt_off + 0xE0U + (idx * 40U);
    std::memcpy(s, name, std::min<std::size_t>(std::strlen(name), 8U));
    StoreLittleEndian<std::uint32_t>(s + 8U, vsize);
    StoreLittleEndian<std::uint32_t>(s + 12U, va);
    StoreLittleEndian<std::uint32_t>(s + 16U, vsize);
    StoreLittleEndian<std::uint32_t>(s + 20U, va);
    StoreLittleEndian<std::uint32_t>(s + 36U, chars);
  };

  write_section(0U, ".text", 0x1000U, 0x1000U, 0x60000020U);   // R | X
  write_section(1U, ".rdata", 0x2000U, 0x1000U, 0x40000040U);  // R
  write_section(2U, ".data", 0x3000U, 0x1000U, 0xC0000040U);   // R | W
  write_section(3U, ".pdata", 0x4000U, 0x1000U, 0x40000040U);  // R

  // Populate .text with sample PPC64 big-endian code (blr = 0x4E800020, nop = 0x60000000)
  StoreBigEndian<std::uint32_t>(pe_u8 + 0x1000U, 0x3860002AU);  // li r3, 42
  StoreBigEndian<std::uint32_t>(pe_u8 + 0x1004U, 0x4E800020U);  // blr
  StoreBigEndian<std::uint32_t>(pe_u8 + 0x1020U, 0x7C0802A6U);  // mflr r0
  StoreBigEndian<std::uint32_t>(pe_u8 + 0x1024U, 0x4E800020U);  // blr

  // Populate .data TLS template bytes at RVA 0x3000
  StoreBigEndian<std::uint32_t>(pe_u8 + 0x3000U, 0xCAFEBABEU);
  StoreBigEndian<std::uint32_t>(pe_u8 + 0x3004U, 0xDEADBEEFU);

  // Populate .pdata (3 Xbox 360 RUNTIME_FUNCTION big-endian entries)
  const auto write_pdata = [&](std::size_t idx, std::uint32_t begin_rva, std::uint8_t prolog,
                               std::uint32_t func_insns, bool has_eh) {
    std::uint8_t* p = pe_u8 + 0x4000U + (idx * 8U);
    StoreBigEndian<std::uint32_t>(p + 0U, opts.base_address + begin_rva);
    const std::uint32_t packed = static_cast<std::uint32_t>(prolog) |
                                 ((func_insns & 0x3FFFFFU) << 8U) | (1U << 30U) |
                                 (has_eh ? (1U << 31U) : 0U);
    StoreBigEndian<std::uint32_t>(p + 4U, packed);
  };
  write_pdata(0U, 0x1000U, 1U, 8U, false);
  write_pdata(1U, 0x1020U, 2U, 16U, true);
  write_pdata(2U, 0x1060U, 4U, 32U, false);

  // Place import IAT slots in .rdata (RVA 0x2000+) and PPC thunks in .text (RVA 0x1200+)
  std::vector<std::string> unique_libs;
  const auto get_lib_index = [&](const std::string& lib) -> std::uint16_t {
    for (std::size_t i = 0U; i < unique_libs.size(); ++i) {
      if (unique_libs[i] == lib) {
        return static_cast<std::uint16_t>(i);
      }
    }
    unique_libs.push_back(lib);
    return static_cast<std::uint16_t>(unique_libs.size() - 1U);
  };

  std::vector<std::vector<std::uint32_t>> records_by_lib;
  std::uint32_t next_iat_rva = 0x2000U;
  std::uint32_t next_thunk_rva = 0x1200U;

  for (auto& imp : out.placed_imports) {
    const std::uint16_t lib_idx = get_lib_index(imp.library);
    if (records_by_lib.size() <= lib_idx) {
      records_by_lib.resize(lib_idx + 1U);
    }

    const std::uint32_t table_va = opts.base_address + next_iat_rva;
    imp.out_table_va = table_va;
    StoreBigEndian<std::uint32_t>(
        pe_u8 + next_iat_rva,
        (0x00U << 24U) | (static_cast<std::uint32_t>(lib_idx) << 16U) | imp.ordinal);
    records_by_lib[lib_idx].push_back(table_va);
    next_iat_rva += 4U;

    if (!imp.is_variable) {
      const std::uint32_t thunk_va = opts.base_address + next_thunk_rva;
      imp.out_thunk_va = thunk_va;
      StoreBigEndian<std::uint32_t>(
          pe_u8 + next_thunk_rva,
          (0x01U << 24U) | (static_cast<std::uint32_t>(lib_idx) << 16U) | imp.ordinal);
      records_by_lib[lib_idx].push_back(thunk_va);
      next_thunk_rva += 16U;
    }
  }

  // Optional DLL export tables (both Xex2ExportTable at RVA 0x2400 and PE Export Directory at
  // 0x2600)
  std::uint32_t xex_export_table_va = 0U;
  if (!opts.exports.empty()) {
    std::uint16_t min_ord = opts.exports[0].ordinal;
    std::uint16_t max_ord = opts.exports[0].ordinal;
    for (const auto& e : opts.exports) {
      min_ord = std::min(min_ord, e.ordinal);
      max_ord = std::max(max_ord, e.ordinal);
    }
    const std::uint32_t span_count = static_cast<std::uint32_t>(max_ord - min_ord) + 1U;

    // XEX2 big-endian export table at RVA 0x2400
    constexpr std::uint32_t kXexExpRva = 0x2400U;
    xex_export_table_va = opts.base_address + kXexExpRva;
    StoreBigEndian<std::uint32_t>(pe_u8 + kXexExpRva + 0x20U, opts.base_address >> 16U);
    StoreBigEndian<std::uint32_t>(pe_u8 + kXexExpRva + 0x24U, span_count);
    StoreBigEndian<std::uint32_t>(pe_u8 + kXexExpRva + 0x28U, min_ord);
    for (const auto& e : opts.exports) {
      const std::uint32_t slot = e.ordinal - min_ord;
      StoreBigEndian<std::uint32_t>(pe_u8 + kXexExpRva + 0x2CU + (slot * 4U), e.fn_rva);
    }

    // PE32 IMAGE_EXPORT_DIRECTORY at RVA 0x2600 (provides export names!)
    constexpr std::uint32_t kPeExpRva = 0x2600U;
    constexpr std::uint32_t kFuncsRva = 0x2640U;
    const std::uint32_t names_rva = kFuncsRva + (span_count * 4U);
    const std::uint32_t ords_rva =
        names_rva + (static_cast<std::uint32_t>(opts.exports.size()) * 4U);
    std::uint32_t str_cursor = ords_rva + (static_cast<std::uint32_t>(opts.exports.size()) * 2U);

    StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + 0U, kPeExpRva);
    StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + 4U, 0x200U);

    StoreLittleEndian<std::uint32_t>(pe_u8 + kPeExpRva + 16U, min_ord);
    StoreLittleEndian<std::uint32_t>(pe_u8 + kPeExpRva + 20U, span_count);
    StoreLittleEndian<std::uint32_t>(pe_u8 + kPeExpRva + 24U,
                                     static_cast<std::uint32_t>(opts.exports.size()));
    StoreLittleEndian<std::uint32_t>(pe_u8 + kPeExpRva + 28U, kFuncsRva);
    StoreLittleEndian<std::uint32_t>(pe_u8 + kPeExpRva + 32U, names_rva);
    StoreLittleEndian<std::uint32_t>(pe_u8 + kPeExpRva + 36U, ords_rva);

    for (std::size_t i = 0U; i < opts.exports.size(); ++i) {
      const auto& e = opts.exports[i];
      const std::uint32_t slot = e.ordinal - min_ord;
      StoreLittleEndian<std::uint32_t>(pe_u8 + kFuncsRva + (slot * 4U), e.fn_rva);
      StoreLittleEndian<std::uint32_t>(pe_u8 + names_rva + (i * 4U), str_cursor);
      StoreLittleEndian<std::uint16_t>(pe_u8 + ords_rva + (i * 2U),
                                       static_cast<std::uint16_t>(slot));
      std::memcpy(pe_u8 + str_cursor, e.name.c_str(), e.name.size() + 1U);
      str_cursor += static_cast<std::uint32_t>(e.name.size() + 1U);
    }
  }

  out.expected_pe_image = pe;

  // 2. Encode payload according to compression + encryption mode.
  std::vector<std::byte> encoded_payload;
  std::vector<Xex2BasicCompressionBlock> basic_blocks;
  Xex2NormalCompressionInfo normal_info{};

  const bool encrypted = (opts.encryption == Xex2EncryptionType::kNormalEncrypted);

  if (opts.compression == Xex2CompressionType::kNone) {
    encoded_payload = pe;
    if (encrypted) {
      Aes128Key iv{};
      auto span_u8 = std::span<std::uint8_t>(
          reinterpret_cast<std::uint8_t*>(encoded_payload.data()), encoded_payload.size());
      REQUIRE(Aes128CbcEncrypt(opts.session_key, iv, span_u8, span_u8));
    }
  } else if (opts.compression == Xex2CompressionType::kBasicCompression) {
    // Split into data + zero-gap + data blocks to exercise multi-block CBC IV chaining + zero fill.
    // Keep non-zero sections in data runs and a zeroed gap in the middle of .text (0x1800..0x2000).
    constexpr std::uint32_t kRun0Data = 0x1800U;
    constexpr std::uint32_t kRun0Zero = 0x0800U;
    const std::uint32_t run1_data = opts.image_size - (kRun0Data + kRun0Zero);
    std::memset(pe.data() + kRun0Data, 0, kRun0Zero);
    out.expected_pe_image = pe;

    basic_blocks.push_back(Xex2BasicCompressionBlock{kRun0Data, kRun0Zero});
    basic_blocks.push_back(Xex2BasicCompressionBlock{run1_data, 0U});

    encoded_payload.resize(kRun0Data + run1_data);
    std::memcpy(encoded_payload.data(), pe.data(), kRun0Data);
    std::memcpy(encoded_payload.data() + kRun0Data, pe.data() + kRun0Data + kRun0Zero, run1_data);

    if (encrypted) {
      Aes128Key iv{};
      auto span_u8 = std::span<std::uint8_t>(
          reinterpret_cast<std::uint8_t*>(encoded_payload.data()), encoded_payload.size());
      REQUIRE(Aes128CbcEncrypt(opts.session_key, iv, span_u8, span_u8));
    }
  } else if (opts.compression == Xex2CompressionType::kNormalCompression) {
    const std::vector<std::byte> lzx_stream = EncodeLzxUncompressedStream(pe);
    normal_info.window_size = opts.lzx_window_size;

    const auto make_block = [](std::span<const std::byte> slice,
                               std::uint32_t next_block_size) -> std::vector<std::byte> {
      // Header (24B) + chunks (max 4096B each) + 2B zero terminator, padded to 16B multiple.
      std::vector<std::byte> blk(24U, std::byte{0});
      StoreBigEndian<std::uint32_t>(blk.data(), next_block_size);
      std::size_t pos = 0U;
      while (pos < slice.size()) {
        const auto chunk =
            static_cast<std::uint16_t>(std::min<std::size_t>(4096U, slice.size() - pos));
        const std::size_t off = blk.size();
        blk.resize(off + 2U + chunk);
        StoreBigEndian<std::uint16_t>(blk.data() + off, chunk);
        std::memcpy(blk.data() + off + 2U, slice.data() + pos, chunk);
        pos += chunk;
      }
      blk.push_back(std::byte{0});
      blk.push_back(std::byte{0});
      const std::size_t aligned = AlignUp<std::size_t>(blk.size(), 16U);
      blk.resize(aligned, std::byte{0});
      return blk;
    };

    if (opts.split_lzx_blocks && lzx_stream.size() > 256U) {
      const std::size_t split = lzx_stream.size() / 2U;
      auto blk1 = make_block(std::span<const std::byte>(lzx_stream).subspan(split), 0U);
      auto blk0 = make_block(std::span<const std::byte>(lzx_stream).subspan(0U, split),
                             static_cast<std::uint32_t>(blk1.size()));
      normal_info.first_block_size = static_cast<std::uint32_t>(blk0.size());
      encoded_payload.insert(encoded_payload.end(), blk0.begin(), blk0.end());
      encoded_payload.insert(encoded_payload.end(), blk1.begin(), blk1.end());
    } else {
      auto blk0 = make_block(lzx_stream, 0U);
      normal_info.first_block_size = static_cast<std::uint32_t>(blk0.size());
      encoded_payload = std::move(blk0);
    }

    if (encrypted) {
      Aes128Key iv{};
      auto span_u8 = std::span<std::uint8_t>(
          reinterpret_cast<std::uint8_t*>(encoded_payload.data()), encoded_payload.size());
      REQUIRE(Aes128CbcEncrypt(opts.session_key, iv, span_u8, span_u8));
    }
  }

  // 3. Assemble XEX2 header, optional headers, and SecurityInfo.
  std::vector<std::byte> hdr;
  const auto append_zeros = [&](std::size_t n) -> std::size_t {
    const std::size_t off = hdr.size();
    hdr.resize(off + n, std::byte{0});
    return off;
  };
  const auto align_hdr = [&](std::size_t align) {
    const std::size_t aligned = AlignUp<std::size_t>(hdr.size(), align);
    hdr.resize(aligned, std::byte{0});
  };

  // Reserve 24B Xex2RawHeader + 10 optional headers (80B).
  constexpr std::uint32_t kOptCount = 10U;
  (void)append_zeros(sizeof(Xex2RawHeader) + (kOptCount * sizeof(Xex2RawOptHeader)));

  std::vector<Xex2OptHeader> opt_entries;
  const auto add_opt = [&](Xex2OptHeaderKey key, std::uint32_t val) {
    opt_entries.push_back(Xex2OptHeader{static_cast<std::uint32_t>(key), val});
  };

  // Opt 1: kBaseFileFormat
  align_hdr(4U);
  const auto fmt_off = static_cast<std::uint32_t>(hdr.size());
  if (opts.compression == Xex2CompressionType::kBasicCompression) {
    const auto sz = static_cast<std::uint32_t>(8U + (basic_blocks.size() * 8U));
    (void)append_zeros(sz);
    StoreBigEndian<std::uint32_t>(hdr.data() + fmt_off + 0U, sz);
    StoreBigEndian<std::uint16_t>(hdr.data() + fmt_off + 4U,
                                  static_cast<std::uint16_t>(opts.encryption));
    StoreBigEndian<std::uint16_t>(hdr.data() + fmt_off + 6U,
                                  static_cast<std::uint16_t>(opts.compression));
    for (std::size_t i = 0U; i < basic_blocks.size(); ++i) {
      StoreBigEndian<std::uint32_t>(hdr.data() + fmt_off + 8U + (i * 8U),
                                    basic_blocks[i].data_size);
      StoreBigEndian<std::uint32_t>(hdr.data() + fmt_off + 12U + (i * 8U),
                                    basic_blocks[i].zero_size);
    }
  } else if (opts.compression == Xex2CompressionType::kNormalCompression) {
    const std::uint32_t sz = 8U + sizeof(Xex2RawNormalCompressionInfo);
    (void)append_zeros(sz);
    StoreBigEndian<std::uint32_t>(hdr.data() + fmt_off + 0U, sz);
    StoreBigEndian<std::uint16_t>(hdr.data() + fmt_off + 4U,
                                  static_cast<std::uint16_t>(opts.encryption));
    StoreBigEndian<std::uint16_t>(hdr.data() + fmt_off + 6U,
                                  static_cast<std::uint16_t>(opts.compression));
    StoreBigEndian<std::uint32_t>(hdr.data() + fmt_off + 8U, normal_info.window_size);
    StoreBigEndian<std::uint32_t>(hdr.data() + fmt_off + 12U, normal_info.first_block_size);
  } else {
    (void)append_zeros(8U);
    StoreBigEndian<std::uint32_t>(hdr.data() + fmt_off + 0U, 8U);
    StoreBigEndian<std::uint16_t>(hdr.data() + fmt_off + 4U,
                                  static_cast<std::uint16_t>(opts.encryption));
    StoreBigEndian<std::uint16_t>(hdr.data() + fmt_off + 6U,
                                  static_cast<std::uint16_t>(opts.compression));
  }
  add_opt(Xex2OptHeaderKey::kBaseFileFormat, fmt_off);

  // Opt 2..5: inline scalars
  add_opt(Xex2OptHeaderKey::kEntryPoint, opts.base_address + opts.entry_rva);
  add_opt(Xex2OptHeaderKey::kImageBaseAddress, opts.base_address);
  add_opt(Xex2OptHeaderKey::kDefaultStackSize, opts.default_stack_size);
  add_opt(Xex2OptHeaderKey::kDefaultHeapSize, opts.default_heap_size);

  // Opt 6: kExecutionInfo
  align_hdr(4U);
  const auto exec_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(Xex2RawExecutionInfo));
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x00U, opts.media_id);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x04U, opts.version_raw);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x08U, opts.version_raw);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x0CU, opts.title_id);
  hdr[exec_off + 0x10U] = std::byte{0};  // platform
  hdr[exec_off + 0x11U] = std::byte{0};  // executable_type
  hdr[exec_off + 0x12U] = std::byte{1};  // disc_number
  hdr[exec_off + 0x13U] = std::byte{2};  // disc_count
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x14U, opts.title_id);
  add_opt(Xex2OptHeaderKey::kExecutionInfo, exec_off);

  // Opt 7: kTlsInfo
  align_hdr(4U);
  const auto tls_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(Xex2RawTlsInfo));
  StoreBigEndian<std::uint32_t>(hdr.data() + tls_off + 0x00U, 16U);
  StoreBigEndian<std::uint32_t>(hdr.data() + tls_off + 0x04U, opts.base_address + 0x3000U);
  StoreBigEndian<std::uint32_t>(hdr.data() + tls_off + 0x08U, 0x100U);
  StoreBigEndian<std::uint32_t>(hdr.data() + tls_off + 0x0CU, 0x08U);
  add_opt(Xex2OptHeaderKey::kTlsInfo, tls_off);

  // Opt 8: kOriginalPeName
  align_hdr(4U);
  const auto pe_name_off = static_cast<std::uint32_t>(hdr.size());
  const std::uint32_t pe_name_sz = AlignUp<std::uint32_t>(
      static_cast<std::uint32_t>(4U + opts.original_pe_name.size() + 1U), 4U);
  (void)append_zeros(pe_name_sz);
  StoreBigEndian<std::uint32_t>(hdr.data() + pe_name_off, pe_name_sz);
  std::memcpy(hdr.data() + pe_name_off + 4U, opts.original_pe_name.c_str(),
              opts.original_pe_name.size() + 1U);
  add_opt(Xex2OptHeaderKey::kOriginalPeName, pe_name_off);

  // Opt 9: kStaticLibraries (1 synthetic XAPILIB entry)
  align_hdr(4U);
  const auto static_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(4U + sizeof(Xex2RawStaticLibrary));
  StoreBigEndian<std::uint32_t>(hdr.data() + static_off, 4U + sizeof(Xex2RawStaticLibrary));
  std::memcpy(hdr.data() + static_off + 4U, "XAPILIB", 7U);
  StoreBigEndian<std::uint16_t>(hdr.data() + static_off + 12U, 2U);
  StoreBigEndian<std::uint16_t>(hdr.data() + static_off + 14U, 0U);
  StoreBigEndian<std::uint16_t>(hdr.data() + static_off + 16U, 21256U);
  StoreBigEndian<std::uint16_t>(hdr.data() + static_off + 18U, (2U << 13U) | 1U);
  add_opt(Xex2OptHeaderKey::kStaticLibraries, static_off);

  // Opt 10: kImportLibraries
  align_hdr(4U);
  const auto imp_off = static_cast<std::uint32_t>(hdr.size());
  std::vector<std::byte> str_tbl;
  for (const auto& name : unique_libs) {
    const std::size_t off = str_tbl.size();
    const std::size_t padded = AlignUp<std::size_t>(name.size() + 1U, 4U);
    str_tbl.resize(off + padded, std::byte{0});
    std::memcpy(str_tbl.data() + off, name.c_str(), name.size() + 1U);
  }
  std::vector<std::byte> lib_entries;
  for (std::size_t li = 0U; li < unique_libs.size(); ++li) {
    const auto& recs = records_by_lib[li];
    const auto entry_sz = static_cast<std::uint32_t>(0x28U + (recs.size() * 4U));
    const std::size_t off = lib_entries.size();
    lib_entries.resize(off + entry_sz, std::byte{0});
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x00U, entry_sz);
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x18U, static_cast<std::uint32_t>(li));
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x1CU, opts.version_raw);
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x20U, opts.version_raw);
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

  REQUIRE(opt_entries.size() == kOptCount);

  // SecurityInfo
  align_hdr(16U);
  const auto sec_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(Xex2RawSecurityInfo));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x000U, sizeof(Xex2RawSecurityInfo));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x004U, opts.image_size);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x10CU,
                                static_cast<std::uint32_t>(Xex2ImageFlags::kPageSize4KB));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x110U, opts.base_address);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x128U,
                                static_cast<std::uint32_t>(unique_libs.size()));

  Aes128Key encrypted_session_key = opts.session_key;
  if (encrypted) {
    Aes128Key zero_iv{};
    REQUIRE(Aes128CbcEncrypt(opts.master_key, zero_iv, opts.session_key, encrypted_session_key));
  }
  std::memcpy(hdr.data() + sec_off + 0x150U, encrypted_session_key.data(),
              encrypted_session_key.size());
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x160U, xex_export_table_va);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x178U, 0xFFFFFFFFU);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x17CU, 0x000000FFU);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x180U, 0U);

  align_hdr(0x100U);
  const auto pe_data_offset = static_cast<std::uint32_t>(hdr.size());

  // Fill Xex2RawHeader & Xex2RawOptHeader table at start of buffer.
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x00U, kXex2Magic);
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x04U, static_cast<std::uint32_t>(opts.module_flags));
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x08U, pe_data_offset);
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x0CU, 0U);
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x10U, sec_off);
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x14U, kOptCount);

  for (std::size_t i = 0U; i < opt_entries.size(); ++i) {
    const std::size_t off = sizeof(Xex2RawHeader) + (i * sizeof(Xex2RawOptHeader));
    StoreBigEndian<std::uint32_t>(hdr.data() + off + 0U, opt_entries[i].key);
    StoreBigEndian<std::uint32_t>(hdr.data() + off + 4U, opt_entries[i].value);
  }

  out.xex_bytes = std::move(hdr);
  out.xex_bytes.insert(out.xex_bytes.end(), encoded_payload.begin(), encoded_payload.end());
  return out;
}

}  // namespace

TEST_CASE("XexKeyRing hex parsing, default retail key, and TOML loading", "[kernel][xex]") {
  XexKeyRing ring;
  CHECK(ring.HasRetailKey());
  CHECK(*ring.retail_key() == XexKeyRing::kDefaultRetailKey);

  Aes128Key parsed{};
  REQUIRE(XexKeyRing::ParseHexKey("0x00112233-4455-6677:8899AABB CCDDEEFF", &parsed));
  CHECK(parsed[0] == 0x00U);
  CHECK(parsed[1] == 0x11U);
  CHECK(parsed[15] == 0xFFU);

  CHECK_FALSE(XexKeyRing::ParseHexKey("1234", &parsed));
  CHECK_FALSE(XexKeyRing::ParseHexKey("ZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ", &parsed));

  ring.ClearRetailKey();
  CHECK_FALSE(ring.HasRetailKey());
  REQUIRE(ring.SetRetailKeyFromHex("0102030405060708090a0b0c0d0e0f10"));
  CHECK(ring.HasRetailKey());
  CHECK((*ring.retail_key())[0] == 0x01U);
  CHECK((*ring.retail_key())[15] == 0x10U);

  // Verify TOML loading from a temporary file.
  const fs::path tmp_toml = fs::temp_directory_path() / "xello_test_keys.toml";
  {
    std::ofstream f(tmp_toml, std::ios::out | std::ios::trunc);
    f << "[xex]\nretail_key = \"FFEEDDCCBBAA99887766554433221100\"\n";
  }
  XexKeyRing toml_ring = XexKeyRing::WithoutRetailKey();
  REQUIRE(toml_ring.LoadFromTomlFile(tmp_toml));
  REQUIRE(toml_ring.HasRetailKey());
  CHECK((*toml_ring.retail_key())[0] == 0xFFU);
  CHECK((*toml_ring.retail_key())[15] == 0x00U);
  std::error_code ec;
  fs::remove(tmp_toml, ec);
}

TEST_CASE("AES-128-CBC encrypt and decrypt round-trip with multi-block IV chaining",
          "[kernel][xex]") {
  const Aes128Key key = {0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF,
                         0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54, 0x32, 0x10};
  std::array<std::uint8_t, 64> plain{};
  for (std::size_t i = 0U; i < plain.size(); ++i) {
    plain[i] = static_cast<std::uint8_t>(i * 7U + 3U);
  }

  std::array<std::uint8_t, 64> cipher{};
  Aes128Key enc_iv{};
  REQUIRE(Aes128CbcEncrypt(key, enc_iv, plain, cipher));
  CHECK(cipher != plain);

  // Decrypt in two separate 32-byte chunks chaining IV across calls.
  std::array<std::uint8_t, 64> roundtrip{};
  Aes128Key dec_iv{};
  REQUIRE(Aes128CbcDecrypt(key, dec_iv, std::span(cipher).subspan(0, 32),
                           std::span(roundtrip).subspan(0, 32)));
  REQUIRE(Aes128CbcDecrypt(key, dec_iv, std::span(cipher).subspan(32, 32),
                           std::span(roundtrip).subspan(32, 32)));
  CHECK(roundtrip == plain);
}

TEST_CASE("XEX2 raw unencrypted load maps into Memory at 0x82000000 with PE32/.pdata/TLS",
          "[kernel][xex]") {
  SyntheticXexOptions opts{};
  opts.encryption = Xex2EncryptionType::kNotEncrypted;
  opts.compression = Xex2CompressionType::kNone;
  opts.imports = {
      SyntheticImportSpec{"xboxkrnl.exe", 3U, false, 0U, 0U},   // DbgPrint
      SyntheticImportSpec{"xboxkrnl.exe", 342U, true, 0U, 0U},  // XboxHardwareInfo (var)
      SyntheticImportSpec{"xam.xex", 401U, false, 0U, 0U},      // XamInputGetState
  };

  const auto built = BuildSyntheticXex2(opts);

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  XexModule mod;
  const XexLoadResult res = mod.LoadFromBuffer("default.xex", built.xex_bytes, &memory);
  REQUIRE(res.ok());
  CHECK(res.headers_parsed);
  CHECK(res.image_loaded);
  CHECK(res.key_used == XexKeyKind::kNone);
  CHECK(mod.base_address() == 0x82000000U);
  CHECK(mod.entry_point() == 0x82001000U);
  CHECK(mod.title_id() == 0x4D530919U);
  CHECK(mod.media_id() == 0x12345678U);
  CHECK(mod.headers().default_stack_size == 0x10000U);
  CHECK(mod.headers().default_heap_size == 0x20000U);
  CHECK(mod.headers().original_pe_name == "test_title.exe");
  CHECK(mod.headers().sha256_hex.size() == 64U);
  REQUIRE(mod.headers().execution_info.has_value());
  CHECK(mod.headers().execution_info->version.FormatString() == "2.0.17559.0");
  CHECK(mod.headers().execution_info->disc_number == 1U);
  CHECK(mod.headers().execution_info->disc_count == 2U);

  REQUIRE(mod.headers().tls_info.has_value());
  CHECK(mod.headers().tls_info->slot_count == 16U);
  CHECK(mod.headers().tls_info->raw_data_address == 0x82003000U);
  CHECK(mod.headers().tls_info->data_size == 0x100U);
  CHECK(mod.headers().tls_info->raw_data_size == 8U);

  REQUIRE(mod.headers().static_libraries.size() == 1U);
  CHECK(mod.headers().static_libraries[0].name == "XAPILIB");
  CHECK(mod.headers().static_libraries[0].build == 21256U);

  // Verify PE32 sections and per-4 KiB shadow protections.
  REQUIRE(mod.sections().size() == 4U);
  CHECK(mod.sections()[0].name == ".text");
  CHECK(memory.QueryProtect(0x82001000U) == xello::memory::PageAccess::kExecuteRead);
  CHECK(memory.QueryProtect(0x82002000U) == xello::memory::PageAccess::kReadOnly);
  CHECK(memory.QueryProtect(0x82003000U) == xello::memory::PageAccess::kReadWrite);

  // Verify guest memory bytes mapped accurately (big-endian PPC code + TLS template).
  CHECK(memory.Read<std::uint32_t>(0x82001000U) == 0x3860002AU);
  CHECK(memory.Read<std::uint32_t>(0x82001004U) == 0x4E800020U);
  CHECK(memory.Read<std::uint32_t>(0x82003000U) == 0xCAFEBABEU);
  CHECK(memory.Read<std::uint32_t>(0x82003004U) == 0xDEADBEEFU);

  // Verify .pdata function enumeration.
  REQUIRE(mod.pdata_functions().size() == 3U);
  CHECK(mod.pdata_functions()[0].begin_address == 0x82001000U);
  CHECK(mod.pdata_functions()[0].end_address == 0x82001020U);
  CHECK(mod.pdata_functions()[0].prolog_length_insns == 1U);
  CHECK(mod.pdata_functions()[0].function_length_insns == 8U);
  CHECK(mod.pdata_functions()[1].has_exception_handler);
  CHECK(mod.pdata_functions()[2].begin_address == 0x82001060U);

  // Verify XEX2 import extraction.
  REQUIRE(mod.imports().size() == 3U);
  CHECK(mod.imports()[0].library_name == "xboxkrnl.exe");
  CHECK(mod.imports()[0].ordinal == 3U);
  CHECK_FALSE(mod.imports()[0].is_variable);
  CHECK(mod.imports()[0].thunk_guest_addr != 0U);
  CHECK(mod.imports()[1].ordinal == 342U);
  CHECK(mod.imports()[1].is_variable);
  CHECK(mod.imports()[1].thunk_guest_addr == 0U);
  CHECK(mod.imports()[2].library_name == "xam.xex");
  CHECK(mod.imports()[2].ordinal == 401U);

  mod.Unload(memory);
  CHECK_FALSE(mod.is_mapped_in_memory());
}

TEST_CASE("XEX2 devkit-encrypted BasicCompression chains CBC IV and zero-fills gaps",
          "[kernel][xex]") {
  SyntheticXexOptions opts{};
  opts.encryption = Xex2EncryptionType::kNormalEncrypted;
  opts.compression = Xex2CompressionType::kBasicCompression;
  opts.master_key = XexKeyRing::kDevkitKey;

  const auto built = BuildSyntheticXex2(opts);

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  XexModule mod;
  const XexLoadResult res = mod.LoadFromBuffer("devkit_basic.xex", built.xex_bytes, &memory);
  REQUIRE(res.ok());
  CHECK(res.key_used == XexKeyKind::kDevkit);
  CHECK(memory.Read<std::uint32_t>(0x82001000U) == 0x3860002AU);
  // Zero-filled gap at 0x82001800..0x82001FFF
  CHECK(memory.Read<std::uint32_t>(0x82001800U) == 0U);
  CHECK(memory.Read<std::uint32_t>(0x82001FFCU) == 0U);
  // Second data block after the zero gap (verifies CBC IV chained accurately across blocks!)
  CHECK(memory.Read<std::uint32_t>(0x82003000U) == 0xCAFEBABEU);
  CHECK(memory.Read<std::uint32_t>(0x82003004U) == 0xDEADBEEFU);
  REQUIRE(mod.pdata_functions().size() == 3U);
}

TEST_CASE("XEX2 encrypted multi-block LZX decompression via libmspack.dylib",
          "[kernel][xex][lzx]") {
  // Use 0x9000 (36 KiB) to span multiple 32 KiB LZX frames AND multiple XEX2 compressed blocks!
  SyntheticXexOptions opts{};
  opts.image_size = 0x9000U;
  opts.encryption = Xex2EncryptionType::kNormalEncrypted;
  opts.compression = Xex2CompressionType::kNormalCompression;
  opts.lzx_window_size = 0x10000U;  // 64 KiB (window_bits = 16)
  opts.split_lzx_blocks = true;
  opts.master_key = {0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x01, 0x23,
                     0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0x11, 0x22};

  const auto built = BuildSyntheticXex2(opts);

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  // 1. Without a retail key configured, reports kMissingRetailKey while STILL returning all
  //    unencrypted XEX2 header metadata!
  {
    const XexKeyRing no_retail = XexKeyRing::WithoutRetailKey();
    XexModule mod;
    const XexLoadResult res =
        mod.LoadFromBuffer("lzx_custom.xex", built.xex_bytes, &memory, no_retail);
    CHECK(res.status == XexLoadStatus::kMissingRetailKey);
    CHECK(res.headers_parsed);
    CHECK_FALSE(res.image_loaded);
    CHECK(mod.title_id() == 0x4D530919U);
    CHECK(mod.entry_point() == 0x82001000U);
    CHECK(mod.headers().file_format.compression_type == Xex2CompressionType::kNormalCompression);
    CHECK(mod.headers().file_format.normal_info.window_size == 0x10000U);
  }

  // 2. With the matching custom key configured, decrypts multi-block chain and LZX-decompresses
  //    byte-for-byte through libmspack.dylib into guest RAM!
  {
    XexKeyRing ring = XexKeyRing::WithoutRetailKey();
    ring.AddCustomKey("unit_test_custom", opts.master_key);
    XexModule mod;
    const XexLoadResult res = mod.LoadFromBuffer("lzx_custom.xex", built.xex_bytes, &memory, ring);
    REQUIRE(res.ok());
    CHECK(res.key_used == XexKeyKind::kCustom);
    CHECK(mod.image_size() == 0x9000U);
    CHECK(mod.pdata_functions().size() == 3U);

    std::vector<std::byte> guest_copy(0x9000U);
    memory.CopyFromGuest(guest_copy.data(), 0x82000000U, guest_copy.size());
    CHECK(guest_copy == built.expected_pe_image);
    mod.Unload(memory);
  }

  // 3. Also verify built-in default retail key works turnkey on retail-encrypted LZX XEX2!
  {
    SyntheticXexOptions retail_opts = opts;
    retail_opts.master_key = XexKeyRing::kDefaultRetailKey;
    const auto retail_built = BuildSyntheticXex2(retail_opts);
    XexModule mod;
    const XexLoadResult res = mod.LoadFromBuffer("lzx_retail.xex", retail_built.xex_bytes, &memory);
    REQUIRE(res.ok());
    CHECK(res.key_used == XexKeyKind::kRetail);
    CHECK(memory.Read<std::uint32_t>(0x82003000U) == 0xCAFEBABEU);
    mod.Unload(memory);
  }
}

TEST_CASE("ExportResolver Phase-1 metadata and ModuleManager multi-module DLL resolution",
          "[kernel][exports][dll]") {
  ExportResolver resolver;
  resolver.RegisterDefaultPhase1Metadata();

  REQUIRE(resolver.ExportCount("xboxkrnl.exe") >= 150U);
  REQUIRE(resolver.ExportCount("xam.xex") >= 60U);
  REQUIRE(resolver.ExportCount("xbdm.xex") >= 10U);

  const ExportEntry* vd_swap = resolver.FindExport("XBOXKRNL.EXE", 475U);
  REQUIRE(vd_swap != nullptr);
  CHECK(vd_swap->name == "VdSwap");
  CHECK(vd_swap->type == ExportType::kFunction);

  const ExportEntry* hw_info = resolver.FindExport("xboxkrnl.exe", 342U);
  REQUIRE(hw_info != nullptr);
  CHECK(hw_info->name == "XboxHardwareInfo");
  CHECK(hw_info->type == ExportType::kVariable);

  const ExportEntry* xam_input = resolver.FindExportByName("xam.xex", "XamInputGetState");
  REQUIRE(xam_input != nullptr);
  CHECK(xam_input->ordinal == 401U);

  // Build a dependent guest DLL XEX2 ("helper_game.xex") at 0x83000000 exporting ordinals 1 and 2.
  SyntheticXexOptions dll_opts{};
  dll_opts.base_address = 0x83000000U;
  dll_opts.module_flags = Xex2ModuleFlags::kDllModule | Xex2ModuleFlags::kExportsToTitle;
  dll_opts.original_pe_name = "helper_game.dll";
  dll_opts.encryption = Xex2EncryptionType::kNormalEncrypted;
  dll_opts.compression = Xex2CompressionType::kNormalCompression;
  dll_opts.master_key = XexKeyRing::kDefaultRetailKey;
  dll_opts.imports = {
      SyntheticImportSpec{"xboxkrnl.exe", 11U, false, 0U, 0U},  // ExCreateThread
  };
  dll_opts.exports = {
      SyntheticExportSpec{1U, "HelperInit", 0x1000U},
      SyntheticExportSpec{2U, "HelperCompute", 0x1020U},
  };
  const auto dll_built = BuildSyntheticXex2(dll_opts);

  // Build primary title XEX2 ("default.xex") at 0x82000000 importing xboxkrnl, xam, and
  // helper_game.xex!
  SyntheticXexOptions app_opts{};
  app_opts.base_address = 0x82000000U;
  app_opts.encryption = Xex2EncryptionType::kNormalEncrypted;
  app_opts.compression = Xex2CompressionType::kNormalCompression;
  app_opts.master_key = XexKeyRing::kDefaultRetailKey;
  app_opts.imports = {
      SyntheticImportSpec{"xboxkrnl.exe", 475U, false, 0U, 0U},    // VdSwap
      SyntheticImportSpec{"xam.xex", 401U, false, 0U, 0U},         // XamInputGetState
      SyntheticImportSpec{"helper_game.xex", 1U, false, 0U, 0U},   // HelperInit (DLL)
      SyntheticImportSpec{"helper_game.xex", 2U, false, 0U, 0U},   // HelperCompute (DLL)
      SyntheticImportSpec{"xboxkrnl.exe", 65000U, false, 0U, 0U},  // Intentionally unresolved
  };
  const auto app_built = BuildSyntheticXex2(app_opts);

  // Stage both XEX2s inside a temporary host directory and mount via VirtualFileSystem.
  const fs::path tmp_dir = fs::temp_directory_path() / "xello_kernel_dll_test";
  std::error_code ec;
  fs::remove_all(tmp_dir, ec);
  fs::create_directories(tmp_dir, ec);

  const auto write_bin = [](const fs::path& p, const std::vector<std::byte>& data) {
    std::ofstream f(p, std::ios::out | std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    REQUIRE(f.good());
  };
  write_bin(tmp_dir / "default.xex", app_built.xex_bytes);
  write_bin(tmp_dir / "helper_game.xex", dll_built.xex_bytes);

  xello::vfs::VirtualFileSystem vfs;
  const auto mount = vfs.AutoMountPackage(tmp_dir, xello::vfs::kCdromDevicePath, true);
  REQUIRE(mount.status == xello::vfs::VfsStatus::kSuccess);

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  ModuleManager mgr(&memory, &resolver);
  XexKeyRing keys;
  XexLoadResult app_res{};
  XexModule* app_mod = mgr.LoadModuleFromVfs(R"(game:\default.xex)", vfs, keys, &app_res);
  REQUIRE(app_mod != nullptr);
  REQUIRE(app_res.ok());

  const ImportResolutionReport report = mgr.ResolveImports(*app_mod, &vfs, &keys);
  // 5 imports in default.xex + 1 import (ExCreateThread) in auto-loaded helper_game.xex = 6 total!
  CHECK(report.total_imports == 6U);
  CHECK(report.resolved_hle == 3U);
  CHECK(report.resolved_guest_dll == 2U);
  CHECK(report.unresolved == 1U);
  REQUIRE(report.loaded_dependent_modules.size() == 1U);
  CHECK(report.loaded_dependent_modules[0] == "helper_game.xex");

  // Verify helper_game.xex was loaded at 0x83000000 and exports registered cleanly.
  XexModule* dll_mod = mgr.FindModule("helper_game.xex");
  REQUIRE(dll_mod != nullptr);
  CHECK(dll_mod->is_dll());
  CHECK(dll_mod->base_address() == 0x83000000U);
  REQUIRE(dll_mod->FindExportByName("HelperCompute") != nullptr);
  CHECK(dll_mod->FindExportByName("HelperCompute")->guest_address == 0x83001020U);

  // Verify guest RAM IAT slot & 16-byte PPC trampoline for HelperCompute (0x83001020)!
  const XexImportEntry* dll_imp = nullptr;
  for (const auto& imp : app_mod->imports()) {
    if (imp.library_name == "helper_game.xex" && imp.ordinal == 2U) {
      dll_imp = &imp;
      break;
    }
  }
  REQUIRE(dll_imp != nullptr);
  CHECK(dll_imp->resolved);
  CHECK(dll_imp->resolved_name == "HelperCompute");
  CHECK(dll_imp->resolved_target_addr == 0x83001020U);
  CHECK(memory.Read<std::uint32_t>(dll_imp->table_guest_addr) == 0x83001020U);
  CHECK(memory.Read<std::uint32_t>(dll_imp->thunk_guest_addr + 0U) ==
        0x3D608300U);  // lis r11, 0x8300
  CHECK(memory.Read<std::uint32_t>(dll_imp->thunk_guest_addr + 4U) ==
        0x616B1020U);  // ori r11, r11, 0x1020
  CHECK(memory.Read<std::uint32_t>(dll_imp->thunk_guest_addr + 8U) == 0x7D6903A6U);   // mtctr r11
  CHECK(memory.Read<std::uint32_t>(dll_imp->thunk_guest_addr + 12U) == 0x4E800420U);  // bctr

  // Verify original section page protections were restored after patching!
  CHECK(memory.QueryProtect(0x82001000U) == xello::memory::PageAccess::kExecuteRead);
  CHECK(memory.QueryProtect(0x82002000U) == xello::memory::PageAccess::kReadOnly);

  mgr.UnloadAll();
  fs::remove_all(tmp_dir, ec);
}

TEST_CASE("XEX2 parser rejects corrupt magic, truncated headers, and invalid LZX safely",
          "[kernel][xex]") {
  Xex2ParsedHeaders hdrs{};
  std::string err;

  // Empty buffer
  CHECK(ParseXex2Headers({}, &hdrs, &err) == XexLoadStatus::kTruncatedHeader);

  // Bad magic
  std::array<std::byte, 64> bad_magic{};
  bad_magic[0] = std::byte{'N'};
  bad_magic[1] = std::byte{'O'};
  bad_magic[2] = std::byte{'P'};
  bad_magic[3] = std::byte{'E'};
  CHECK(ParseXex2Headers(bad_magic, &hdrs, &err) == XexLoadStatus::kInvalidMagic);

  // Corrupt LZX stream rejected cleanly without crashing libmspack.
  std::array<std::byte, 16> garbage_lzx{};
  garbage_lzx.fill(std::byte{0xFF});
  std::vector<std::byte> out_img;
  CHECK(DecompressXexLzx(garbage_lzx, 0x8000U, 0x1000U, &out_img, &err) ==
        XexLoadStatus::kDecompressionFailed);
}

TEST_CASE("XEX2 resource-only data DLL loads cleanly without PE32 headers", "[kernel][xex]") {
  // Construct a minimal unencrypted resource-only XEX2 DLL (entry_point = 0, no imports,
  // kResourceInfo present, raw dictionary bytes instead of PE32 headers).
  constexpr std::uint32_t kBase = 0x81500000U;
  constexpr std::uint32_t kSize = 0x2000U;
  std::vector<std::byte> buf(0x400U + kSize, std::byte{0});

  // 4 optional headers: kBaseFileFormat, kImageBaseAddress, kResourceInfo, kEntryPoint (0)
  StoreBigEndian<std::uint32_t>(buf.data() + 0x00U, kXex2Magic);
  StoreBigEndian<std::uint32_t>(buf.data() + 0x04U,
                                static_cast<std::uint32_t>(Xex2ModuleFlags::kDllModule));
  StoreBigEndian<std::uint32_t>(buf.data() + 0x08U, 0x400U);  // pe_data_offset
  StoreBigEndian<std::uint32_t>(buf.data() + 0x10U, 0x100U);  // security_offset
  StoreBigEndian<std::uint32_t>(buf.data() + 0x14U, 4U);      // header_count

  // Opt 0: kBaseFileFormat at 0x60
  StoreBigEndian<std::uint32_t>(buf.data() + 0x18U,
                                static_cast<std::uint32_t>(Xex2OptHeaderKey::kBaseFileFormat));
  StoreBigEndian<std::uint32_t>(buf.data() + 0x1CU, 0x60U);
  StoreBigEndian<std::uint32_t>(buf.data() + 0x60U, 8U);  // size
  StoreBigEndian<std::uint16_t>(buf.data() + 0x64U, 0U);  // kNotEncrypted
  StoreBigEndian<std::uint16_t>(buf.data() + 0x66U, 0U);  // kNone (raw)

  // Opt 1: kImageBaseAddress
  StoreBigEndian<std::uint32_t>(buf.data() + 0x20U,
                                static_cast<std::uint32_t>(Xex2OptHeaderKey::kImageBaseAddress));
  StoreBigEndian<std::uint32_t>(buf.data() + 0x24U, kBase);

  // Opt 2: kEntryPoint = 0
  StoreBigEndian<std::uint32_t>(buf.data() + 0x28U,
                                static_cast<std::uint32_t>(Xex2OptHeaderKey::kEntryPoint));
  StoreBigEndian<std::uint32_t>(buf.data() + 0x2CU, 0U);

  // Opt 3: kResourceInfo at 0x70 (4 + 16 = 20 bytes)
  StoreBigEndian<std::uint32_t>(buf.data() + 0x30U,
                                static_cast<std::uint32_t>(Xex2OptHeaderKey::kResourceInfo));
  StoreBigEndian<std::uint32_t>(buf.data() + 0x34U, 0x70U);
  StoreBigEndian<std::uint32_t>(buf.data() + 0x70U, 20U);
  std::memcpy(buf.data() + 0x74U, "DICTDATA", 8U);
  StoreBigEndian<std::uint32_t>(buf.data() + 0x7CU, kBase);
  StoreBigEndian<std::uint32_t>(buf.data() + 0x80U, kSize);

  // SecurityInfo at 0x100
  StoreBigEndian<std::uint32_t>(buf.data() + 0x100U, sizeof(Xex2RawSecurityInfo));
  StoreBigEndian<std::uint32_t>(buf.data() + 0x104U, kSize);
  StoreBigEndian<std::uint32_t>(buf.data() + 0x100U + 0x110U, kBase);

  // Raw non-PE resource payload bytes at 0x400
  StoreBigEndian<std::uint32_t>(buf.data() + 0x400U, 0x44494354U);  // "DICT"

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  XexModule mod;
  const XexLoadResult res = mod.LoadFromBuffer("dict_res.xex", buf, &memory);
  REQUIRE(res.ok());
  CHECK(mod.is_dll());
  CHECK(mod.is_resource_only());
  REQUIRE(mod.headers().resources.size() == 1U);
  CHECK(mod.headers().resources[0].name == "DICTDATA");
  CHECK(memory.Read<std::uint32_t>(kBase) == 0x44494354U);
  mod.Unload(memory);
}

TEST_CASE("XexKeyRing edge cases, TOML variants, default locations, and AES error paths",
          "[kernel][xex]") {
  // ParseHexKey edge cases: nullptr, leading whitespace, uppercase 0X, underscores, invalid chars.
  CHECK_FALSE(XexKeyRing::ParseHexKey("00112233445566778899AABBCCDDEEFF", nullptr));
  Aes128Key parsed{};
  REQUIRE(XexKeyRing::ParseHexKey("   0X00_11:22-33 445566778899aabbccddeeff  ", &parsed));
  CHECK(parsed[0] == 0x00U);
  CHECK(parsed[10] == 0xAAU);
  CHECK(parsed[15] == 0xFFU);
  CHECK_FALSE(XexKeyRing::ParseHexKey("0x00112233445566778899AABBCCDDEEF", &parsed));    // 31 hex
  CHECK_FALSE(XexKeyRing::ParseHexKey("0x00112233445566778899AABBCCDDEEFFF", &parsed));  // 33 hex
  CHECK_FALSE(XexKeyRing::ParseHexKey("00112233445566778899AABBCCDDEEGG", &parsed));

  // SetRetailKey raw span & SetRetailKeyFromHex failure.
  XexKeyRing ring = XexKeyRing::WithoutRetailKey();
  CHECK_FALSE(ring.HasRetailKey());
  CHECK_FALSE(ring.SetRetailKeyFromHex("not-a-key"));
  CHECK_FALSE(ring.HasRetailKey());
  ring.SetRetailKey(parsed);
  REQUIRE(ring.HasRetailKey());
  CHECK(*ring.retail_key() == parsed);

  // LoadFromTomlFile: missing file, malformed TOML, empty TOML, top-level retail_key.
  const fs::path tmp_base = fs::temp_directory_path() / "xello_keyring_edge_test";
  std::error_code ec;
  fs::remove_all(tmp_base, ec);
  fs::create_directories(tmp_base, ec);

  CHECK_FALSE(ring.LoadFromTomlFile(tmp_base / "nonexistent.toml"));
  CHECK_FALSE(ring.LoadFromTomlFile(tmp_base));  // directory, not regular file

  const fs::path bad_toml = tmp_base / "bad.toml";
  {
    std::ofstream f(bad_toml);
    f << "[xex\nretail_key = \n";
  }
  CHECK_FALSE(ring.LoadFromTomlFile(bad_toml));

  const fs::path empty_toml = tmp_base / "empty.toml";
  {
    std::ofstream f(empty_toml);
    f << "[other]\nfoo = 42\n";
  }
  CHECK_FALSE(ring.LoadFromTomlFile(empty_toml));

  const fs::path top_level_toml = tmp_base / "top.toml";
  {
    std::ofstream f(top_level_toml);
    f << "retail_key = \"11223344556677889900AABBCCDDEEFF\"\n";
  }
  XexKeyRing top_ring = XexKeyRing::WithoutRetailKey();
  REQUIRE(top_ring.LoadFromTomlFile(top_level_toml));
  REQUIRE(top_ring.HasRetailKey());
  CHECK((*top_ring.retail_key())[0] == 0x11U);
  CHECK((*top_ring.retail_key())[15] == 0xFFU);

  // LoadFromDefaultLocations: valid explicit hex, malformed explicit hex (falls back), empty hex.
  XexKeyRing explicit_ring = XexKeyRing::WithoutRetailKey();
  REQUIRE(explicit_ring.LoadFromDefaultLocations("AABBCCDDEEFF00112233445566778899"));
  CHECK((*explicit_ring.retail_key())[0] == 0xAAU);

  XexKeyRing fallback_ring = XexKeyRing::WithoutRetailKey();
  REQUIRE(fallback_ring.LoadFromDefaultLocations("malformed_hex"));
  CHECK(fallback_ring.HasRetailKey());

  XexKeyRing default_ring = XexKeyRing::WithoutRetailKey();
  REQUIRE(default_ring.LoadFromDefaultLocations(""));
  CHECK(default_ring.HasRetailKey());

  // AES-128-CBC error branches: size mismatch, empty span, non-16-byte multiple, nullptr session.
  Aes128Key iv{};
  std::array<std::uint8_t, 16> buf16{};
  std::array<std::uint8_t, 15> buf15{};
  std::array<std::uint8_t, 32> buf32{};
  CHECK_FALSE(Aes128CbcEncrypt(parsed, iv, buf16, buf32));
  CHECK_FALSE(Aes128CbcDecrypt(parsed, iv, buf15, buf15));
  CHECK(Aes128CbcEncrypt(parsed, iv, std::span<const std::uint8_t>{}, std::span<std::uint8_t>{}));
  CHECK_FALSE(DecryptXexSessionKey(parsed, buf16, nullptr));

  // Verify enum ToString helpers and flag operators.
  CHECK(ToString(XexKeyKind::kNone) == "none");
  CHECK(ToString(XexKeyKind::kDevkit) == "devkit");
  CHECK(ToString(XexKeyKind::kRetail) == "retail");
  CHECK(ToString(XexKeyKind::kCustom) == "custom");
  CHECK(ToString(Xex2EncryptionType::kNotEncrypted) == "none");
  CHECK(ToString(Xex2EncryptionType::kNormalEncrypted) == "aes128_cbc");
  CHECK(ToString(Xex2CompressionType::kNone) == "raw");
  CHECK(ToString(Xex2CompressionType::kBasicCompression) == "basic");
  CHECK(ToString(Xex2CompressionType::kNormalCompression) == "lzx");
  CHECK(ToString(Xex2CompressionType::kDeltaCompression) == "delta");
  CHECK(ToString(XexLoadStatus::kSuccess) == "ok");
  CHECK(ToString(XexLoadStatus::kIoError) == "io_error");
  CHECK(ToString(XexLoadStatus::kInvalidMagic) == "invalid_magic");
  CHECK(ToString(XexLoadStatus::kTruncatedHeader) == "truncated_header");
  CHECK(ToString(XexLoadStatus::kInvalidOptionalHeader) == "invalid_optional_header");
  CHECK(ToString(XexLoadStatus::kUnsupportedEncryption) == "unsupported_encryption");
  CHECK(ToString(XexLoadStatus::kUnsupportedCompression) == "unsupported_compression");
  CHECK(ToString(XexLoadStatus::kMissingRetailKey) == "missing_retail_key");
  CHECK(ToString(XexLoadStatus::kInvalidKey) == "invalid_key");
  CHECK(ToString(XexLoadStatus::kDecryptionFailed) == "decryption_failed");
  CHECK(ToString(XexLoadStatus::kDecompressionFailed) == "decompression_failed");
  CHECK(ToString(XexLoadStatus::kInvalidPeImage) == "invalid_pe_image");
  CHECK(ToString(XexLoadStatus::kMemoryAllocationFailed) == "memory_allocation_failed");
  CHECK(HasModuleFlag(Xex2ModuleFlags::kTitle | Xex2ModuleFlags::kDllModule,
                      Xex2ModuleFlags::kDllModule));
  CHECK(HasImageFlag(static_cast<std::uint32_t>(Xex2ImageFlags::kPageSize4KB),
                     Xex2ImageFlags::kPageSize4KB));

  fs::remove_all(tmp_base, ec);
}

TEST_CASE("XEX2 header parser covers all optional headers, page descriptors, and error branches",
          "[kernel][xex]") {
  std::string err;
  Xex2ParsedHeaders hdrs{};

  // Null output headers pointer.
  CHECK(ParseXex2Headers({}, nullptr, &err) == XexLoadStatus::kInvalidOptionalHeader);

  // Build a rich XEX2 header containing ALL supported optional headers + page descriptors.
  std::vector<std::byte> rich(0x800U, std::byte{0});
  constexpr std::uint32_t kOptCount = 15U;
  constexpr std::uint32_t kSecOff = 0x300U;
  constexpr std::uint32_t kPeOff = 0x600U;

  StoreBigEndian<std::uint32_t>(rich.data() + 0x00U, kXex2Magic);
  StoreBigEndian<std::uint32_t>(rich.data() + 0x04U,
                                static_cast<std::uint32_t>(Xex2ModuleFlags::kTitle));
  StoreBigEndian<std::uint32_t>(rich.data() + 0x08U, kPeOff);
  StoreBigEndian<std::uint32_t>(rich.data() + 0x10U, kSecOff);
  StoreBigEndian<std::uint32_t>(rich.data() + 0x14U, kOptCount);

  std::uint32_t opt_idx = 0U;
  const auto set_opt = [&](std::uint32_t key, std::uint32_t val) {
    const std::size_t off = sizeof(Xex2RawHeader) + (opt_idx * sizeof(Xex2RawOptHeader));
    StoreBigEndian<std::uint32_t>(rich.data() + off + 0U, key);
    StoreBigEndian<std::uint32_t>(rich.data() + off + 4U, val);
    ++opt_idx;
  };

  // Optional header payloads starting at 0x100.
  // 0x100: BaseFileFormat (raw unencrypted)
  StoreBigEndian<std::uint32_t>(rich.data() + 0x100U, 8U);
  StoreBigEndian<std::uint16_t>(rich.data() + 0x104U, 0U);
  StoreBigEndian<std::uint16_t>(rich.data() + 0x106U, 0U);
  set_opt(static_cast<std::uint32_t>(Xex2OptHeaderKey::kBaseFileFormat), 0x100U);

  // Scalars: EntryPoint, ImageBaseAddress, OriginalBaseAddress, DefaultStack, DefaultHeap,
  // DefaultFsCache, SystemFlags, unknown key
  set_opt(static_cast<std::uint32_t>(Xex2OptHeaderKey::kEntryPoint), 0x82001000U);
  set_opt(static_cast<std::uint32_t>(Xex2OptHeaderKey::kImageBaseAddress), 0x82000000U);
  set_opt(static_cast<std::uint32_t>(Xex2OptHeaderKey::kOriginalBaseAddress), 0x82000000U);
  set_opt(static_cast<std::uint32_t>(Xex2OptHeaderKey::kDefaultStackSize), 0x20000U);
  set_opt(static_cast<std::uint32_t>(Xex2OptHeaderKey::kDefaultHeapSize), 0x40000U);
  set_opt(static_cast<std::uint32_t>(Xex2OptHeaderKey::kDefaultFilesystemCacheSize), 0x10000U);
  set_opt(static_cast<std::uint32_t>(Xex2OptHeaderKey::kSystemFlags), 0x00001234U);

  // 0x110: ChecksumTimestamp (8 bytes)
  StoreBigEndian<std::uint32_t>(rich.data() + 0x110U, 0xAABBCCDDU);
  StoreBigEndian<std::uint32_t>(rich.data() + 0x114U, 0x55667788U);
  set_opt(static_cast<std::uint32_t>(Xex2OptHeaderKey::kChecksumTimestamp), 0x110U);

  // 0x120: BoundingPath (size-prefixed string)
  StoreBigEndian<std::uint32_t>(rich.data() + 0x120U, 20U);
  std::memcpy(rich.data() + 0x124U, "\\Device\\Harddisk", 16U);
  set_opt(static_cast<std::uint32_t>(Xex2OptHeaderKey::kBoundingPath), 0x120U);

  // 0x140: OriginalPeName with invalid size (size <= 4) -> empty string cleanly
  StoreBigEndian<std::uint32_t>(rich.data() + 0x140U, 4U);
  set_opt(static_cast<std::uint32_t>(Xex2OptHeaderKey::kOriginalPeName), 0x140U);

  // 0x150: ExportsByName (8 bytes)
  StoreBigEndian<std::uint32_t>(rich.data() + 0x150U, 0x82002600U);
  StoreBigEndian<std::uint32_t>(rich.data() + 0x154U, 0x100U);
  set_opt(static_cast<std::uint32_t>(Xex2OptHeaderKey::kExportsByName), 0x150U);

  // 0x160: ResourceInfo (4 + 16 = 20 bytes)
  StoreBigEndian<std::uint32_t>(rich.data() + 0x160U, 20U);
  std::memcpy(rich.data() + 0x164U, "XEXRES01", 8U);
  StoreBigEndian<std::uint32_t>(rich.data() + 0x16CU, 0x82004000U);
  StoreBigEndian<std::uint32_t>(rich.data() + 0x170U, 0x400U);
  set_opt(static_cast<std::uint32_t>(Xex2OptHeaderKey::kResourceInfo), 0x160U);

  // 0x180: ImportLibraries with extra NUL 4-byte padding + out-of-range name_index
  StoreBigEndian<std::uint32_t>(rich.data() + 0x180U, 12U + 16U + 0x2CU);
  StoreBigEndian<std::uint32_t>(rich.data() + 0x184U, 16U);  // string_table_size
  StoreBigEndian<std::uint32_t>(rich.data() + 0x188U, 2U);   // string_table_count
  std::memcpy(rich.data() + 0x18CU, "a.x", 4U);
  // 4 bytes of extra NUL padding at 0x190..0x193, then second string at 0x194
  std::memcpy(rich.data() + 0x194U, "b.x", 4U);
  const std::size_t lib_off = 0x180U + 12U + 16U;
  StoreBigEndian<std::uint32_t>(rich.data() + lib_off + 0x00U, 0x2CU);
  StoreBigEndian<std::uint16_t>(rich.data() + lib_off + 0x24U, 99U);  // out-of-range name_index
  StoreBigEndian<std::uint16_t>(rich.data() + lib_off + 0x26U, 1U);   // 1 record
  StoreBigEndian<std::uint32_t>(rich.data() + lib_off + 0x28U, 0x82002000U);
  set_opt(static_cast<std::uint32_t>(Xex2OptHeaderKey::kImportLibraries), 0x180U);

  // Unknown optional header key (exercises default branch)
  set_opt(0x00DEAD00U, 0x12345678U);
  REQUIRE(opt_idx == kOptCount);

  // SecurityInfo at 0x300 with 2 page descriptors!
  StoreBigEndian<std::uint32_t>(rich.data() + kSecOff + 0x000U, sizeof(Xex2RawSecurityInfo));
  StoreBigEndian<std::uint32_t>(rich.data() + kSecOff + 0x004U, 0x5000U);
  StoreBigEndian<std::uint32_t>(rich.data() + kSecOff + 0x110U, 0x82000000U);
  StoreBigEndian<std::uint32_t>(rich.data() + kSecOff + 0x180U, 2U);
  const std::size_t pd_off = kSecOff + sizeof(Xex2RawSecurityInfo);
  StoreBigEndian<std::uint32_t>(rich.data() + pd_off + 0U, (4U << 4U) | 1U);   // 4 pages kData
  StoreBigEndian<std::uint32_t>(rich.data() + pd_off + 24U, (2U << 4U) | 3U);  // 2 pages kReadOnly

  REQUIRE(ParseXex2Headers(rich, &hdrs, &err) == XexLoadStatus::kSuccess);
  CHECK(hdrs.original_base_address == 0x82000000U);
  CHECK(hdrs.default_fs_cache_size == 0x10000U);
  CHECK(hdrs.system_flags == 0x00001234U);
  CHECK(hdrs.checksum == 0xAABBCCDDU);
  CHECK(hdrs.timestamp == 0x55667788U);
  CHECK(hdrs.bounding_path == "\\Device\\Harddisk");
  CHECK(hdrs.original_pe_name.empty());
  REQUIRE(hdrs.pe_export_table.has_value());
  CHECK(hdrs.pe_export_table->address == 0x82002600U);
  REQUIRE(hdrs.resources.size() == 1U);
  CHECK(hdrs.resources[0].name == "XEXRES01");
  REQUIRE(hdrs.import_libraries.string_table.size() == 2U);
  CHECK(hdrs.import_libraries.string_table[1] == "b.x");
  REQUIRE(hdrs.import_libraries.libraries.size() == 1U);
  CHECK(hdrs.import_libraries.libraries[0].name == "unknown_lib_99");
  REQUIRE(hdrs.security_info.page_descriptors.size() == 2U);
  CHECK(hdrs.security_info.page_descriptors[0].page_count == 4U);
  CHECK(hdrs.security_info.page_descriptors[0].info == Xex2PageInfo::kData);
  CHECK(hdrs.security_info.page_descriptors[1].page_count == 2U);

  // Verify EffectiveBaseAddress fallback when image_base_address == 0.
  hdrs.image_base_address = 0U;
  CHECK(hdrs.EffectiveBaseAddress() == 0x82000000U);

  // Targeted header error branches on mutated copies of `rich`:
  {
    auto bad = rich;
    StoreBigEndian<std::uint32_t>(bad.data() + 0x14U, 99999U);  // excessive header_count
    CHECK(ParseXex2Headers(bad, &hdrs, &err) == XexLoadStatus::kTruncatedHeader);
  }
  {
    auto bad = rich;
    StoreBigEndian<std::uint32_t>(bad.data() + 0x14U, 500U);  // opt table exceeds file size
    CHECK(ParseXex2Headers(bad, &hdrs, &err) == XexLoadStatus::kTruncatedHeader);
  }
  {
    auto bad = rich;
    StoreBigEndian<std::uint32_t>(bad.data() + 0x08U, 0xFFFF00U);  // pe_data_offset OOB
    CHECK(ParseXex2Headers(bad, &hdrs, &err) == XexLoadStatus::kTruncatedHeader);
  }
  {
    auto bad = rich;
    StoreBigEndian<std::uint32_t>(bad.data() + 0x10U, 0xFFFF00U);  // security_offset OOB
    CHECK(ParseXex2Headers(bad, &hdrs, &err) == XexLoadStatus::kTruncatedHeader);
  }
  {
    auto bad = rich;
    StoreBigEndian<std::uint32_t>(bad.data() + kSecOff + 0x180U, 100000U);  // excessive page descs
    CHECK(ParseXex2Headers(bad, &hdrs, &err) == XexLoadStatus::kTruncatedHeader);
  }
  {
    auto bad = rich;
    StoreBigEndian<std::uint32_t>(bad.data() + kSecOff + 0x180U, 1000U);  // page descs OOB
    CHECK(ParseXex2Headers(bad, &hdrs, &err) == XexLoadStatus::kTruncatedHeader);
  }
  {
    // FileFormatInfo OOB, invalid size, unsupported encryption/compression, misaligned basic,
    // truncated normal.
    auto bad = rich;
    StoreBigEndian<std::uint32_t>(bad.data() + sizeof(Xex2RawHeader) + 4U, 0xFFF0U);
    CHECK(ParseXex2Headers(bad, &hdrs, &err) == XexLoadStatus::kInvalidOptionalHeader);

    bad = rich;
    StoreBigEndian<std::uint32_t>(bad.data() + 0x100U, 4U);  // info_size < 8
    CHECK(ParseXex2Headers(bad, &hdrs, &err) == XexLoadStatus::kInvalidOptionalHeader);

    bad = rich;
    StoreBigEndian<std::uint16_t>(bad.data() + 0x104U, 9U);  // unsupported encryption
    CHECK(ParseXex2Headers(bad, &hdrs, &err) == XexLoadStatus::kUnsupportedEncryption);

    bad = rich;
    StoreBigEndian<std::uint16_t>(bad.data() + 0x106U, 9U);  // unsupported compression
    CHECK(ParseXex2Headers(bad, &hdrs, &err) == XexLoadStatus::kUnsupportedCompression);

    bad = rich;
    StoreBigEndian<std::uint32_t>(bad.data() + 0x100U, 12U);  // misaligned basic (4 bytes)
    StoreBigEndian<std::uint16_t>(
        bad.data() + 0x106U, static_cast<std::uint16_t>(Xex2CompressionType::kBasicCompression));
    CHECK(ParseXex2Headers(bad, &hdrs, &err) == XexLoadStatus::kInvalidOptionalHeader);

    bad = rich;
    StoreBigEndian<std::uint32_t>(bad.data() + 0x100U, 16U);  // truncated normal (< 36)
    StoreBigEndian<std::uint16_t>(
        bad.data() + 0x106U, static_cast<std::uint16_t>(Xex2CompressionType::kNormalCompression));
    CHECK(ParseXex2Headers(bad, &hdrs, &err) == XexLoadStatus::kInvalidOptionalHeader);
  }
  {
    // ImportLibraries error branches: OOB, bad total_size, bad lib_size, bad record_count.
    const std::size_t imp_opt_off = sizeof(Xex2RawHeader) + (13U * sizeof(Xex2RawOptHeader));
    auto bad = rich;
    StoreBigEndian<std::uint32_t>(bad.data() + imp_opt_off + 4U, 0xFFF0U);
    CHECK(ParseXex2Headers(bad, &hdrs, &err) == XexLoadStatus::kInvalidOptionalHeader);

    bad = rich;
    StoreBigEndian<std::uint32_t>(bad.data() + 0x180U, 8U);  // total_size < 12
    CHECK(ParseXex2Headers(bad, &hdrs, &err) == XexLoadStatus::kInvalidOptionalHeader);

    bad = rich;
    StoreBigEndian<std::uint32_t>(bad.data() + lib_off + 0x00U, 0x10U);  // lib_size < 0x28
    CHECK(ParseXex2Headers(bad, &hdrs, &err) == XexLoadStatus::kInvalidOptionalHeader);

    bad = rich;
    StoreBigEndian<std::uint16_t>(bad.data() + lib_off + 0x26U, 999U);  // record_count > lib_size
    CHECK(ParseXex2Headers(bad, &hdrs, &err) == XexLoadStatus::kInvalidOptionalHeader);
  }
  {
    // OOB checks on ChecksumTimestamp, ExportsByName, ResourceInfo, StaticLibraries, ExecutionInfo,
    // TlsInfo.
    const auto check_opt_oob = [&](std::uint32_t key, std::uint32_t bad_off) {
      std::vector<std::byte> tiny(0x300U, std::byte{0});
      StoreBigEndian<std::uint32_t>(tiny.data() + 0x00U, kXex2Magic);
      StoreBigEndian<std::uint32_t>(tiny.data() + 0x08U, 0x2E0U);
      StoreBigEndian<std::uint32_t>(tiny.data() + 0x10U, 0x100U);
      StoreBigEndian<std::uint32_t>(tiny.data() + 0x14U, 1U);
      StoreBigEndian<std::uint32_t>(tiny.data() + 0x18U, key);
      StoreBigEndian<std::uint32_t>(tiny.data() + 0x1CU, bad_off);
      CHECK(ParseXex2Headers(tiny, &hdrs, &err) == XexLoadStatus::kInvalidOptionalHeader);
    };
    check_opt_oob(static_cast<std::uint32_t>(Xex2OptHeaderKey::kChecksumTimestamp), 0x2FCU);
    check_opt_oob(static_cast<std::uint32_t>(Xex2OptHeaderKey::kExecutionInfo), 0x2FCU);
    check_opt_oob(static_cast<std::uint32_t>(Xex2OptHeaderKey::kTlsInfo), 0x2FCU);
    check_opt_oob(static_cast<std::uint32_t>(Xex2OptHeaderKey::kStaticLibraries), 0x2FEU);
    check_opt_oob(static_cast<std::uint32_t>(Xex2OptHeaderKey::kResourceInfo), 0x2FEU);
    check_opt_oob(static_cast<std::uint32_t>(Xex2OptHeaderKey::kExportsByName), 0x2FCU);

    // StaticLibraries / ResourceInfo with total_size > file size.
    auto check_opt_bad_size = [&](std::uint32_t key) {
      std::vector<std::byte> tiny(0x300U, std::byte{0});
      StoreBigEndian<std::uint32_t>(tiny.data() + 0x00U, kXex2Magic);
      StoreBigEndian<std::uint32_t>(tiny.data() + 0x08U, 0x2E0U);
      StoreBigEndian<std::uint32_t>(tiny.data() + 0x10U, 0x100U);
      StoreBigEndian<std::uint32_t>(tiny.data() + 0x14U, 1U);
      StoreBigEndian<std::uint32_t>(tiny.data() + 0x18U, key);
      StoreBigEndian<std::uint32_t>(tiny.data() + 0x1CU, 0x40U);
      StoreBigEndian<std::uint32_t>(tiny.data() + 0x40U, 0x9999U);
      CHECK(ParseXex2Headers(tiny, &hdrs, &err) == XexLoadStatus::kInvalidOptionalHeader);
    };
    check_opt_bad_size(static_cast<std::uint32_t>(Xex2OptHeaderKey::kStaticLibraries));
    check_opt_bad_size(static_cast<std::uint32_t>(Xex2OptHeaderKey::kResourceInfo));
  }
}

TEST_CASE("XEX2 loader covers unencrypted Basic/LZX, encrypted raw, delta/corrupt, and host I/O",
          "[kernel][xex][lzx]") {
  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  // 1. Unencrypted BasicCompression (exercises unencrypted Basic memcpy path).
  {
    SyntheticXexOptions opts{};
    opts.encryption = Xex2EncryptionType::kNotEncrypted;
    opts.compression = Xex2CompressionType::kBasicCompression;
    const auto built = BuildSyntheticXex2(opts);
    XexModule mod;
    const XexLoadResult res = mod.LoadFromBuffer("unenc_basic.xex", built.xex_bytes, &memory);
    REQUIRE(res.ok());
    CHECK(res.key_used == XexKeyKind::kNone);
    CHECK(memory.Read<std::uint32_t>(0x82003000U) == 0xCAFEBABEU);
    mod.Unload(memory);
  }

  // 2. Unencrypted NormalCompression (LZX) + single-block path + FindSection / FindExportByOrdinal.
  {
    SyntheticXexOptions opts{};
    opts.encryption = Xex2EncryptionType::kNotEncrypted;
    opts.compression = Xex2CompressionType::kNormalCompression;
    opts.split_lzx_blocks = false;
    opts.exports = {
        SyntheticExportSpec{5U, "ExportFive", 0x1000U},
        SyntheticExportSpec{7U, "ExportSeven", 0x1020U},
    };
    const auto built = BuildSyntheticXex2(opts);
    XexModule mod;
    const XexLoadResult res = mod.LoadFromBuffer("unenc_lzx.xex", built.xex_bytes, &memory);
    REQUIRE(res.ok());
    CHECK(mod.sections().size() == 4U);
    REQUIRE(mod.FindExportByOrdinal(5U) != nullptr);
    CHECK(mod.FindExportByOrdinal(5U)->name == "ExportFive");
    CHECK(mod.FindExportByOrdinal(999U) == nullptr);
    CHECK(mod.FindExportByName("exportseven") != nullptr);
    CHECK(mod.FindExportByName("missing_export") == nullptr);

    // Loading a second module at the exact same occupied base address returns
    // kMemoryAllocationFailed cleanly!
    XexModule collide_mod;
    const XexLoadResult collide_res =
        collide_mod.LoadFromBuffer("collide.xex", built.xex_bytes, &memory);
    CHECK(collide_res.status == XexLoadStatus::kMemoryAllocationFailed);

    mod.Unload(memory);
  }

  // 3. Encrypted raw (kNone) XEX2 with retail key + wrong-key rejection (kInvalidKey).
  {
    SyntheticXexOptions opts{};
    opts.encryption = Xex2EncryptionType::kNormalEncrypted;
    opts.compression = Xex2CompressionType::kNone;
    opts.master_key = {0x99, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22,
                       0x11, 0x00, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF};
    const auto built = BuildSyntheticXex2(opts);

    // Default keyring has retail + devkit (neither matches opts.master_key) -> kInvalidKey.
    XexModule fail_mod;
    const XexLoadResult fail_res =
        fail_mod.LoadFromBuffer("wrong_key.xex", built.xex_bytes, &memory);
    CHECK(fail_res.status == XexLoadStatus::kInvalidKey);
    CHECK(fail_res.headers_parsed);

    // Matching retail key succeeds!
    XexKeyRing ring;
    ring.SetRetailKey(opts.master_key);
    XexModule ok_mod;
    const XexLoadResult ok_res =
        ok_mod.LoadFromBuffer("enc_raw.xex", built.xex_bytes, &memory, ring);
    REQUIRE(ok_res.ok());
    CHECK(ok_res.key_used == XexKeyKind::kRetail);
    CHECK(memory.Read<std::uint32_t>(0x82001000U) == 0x3860002AU);
    ok_mod.Unload(memory);
  }

  // 4. DeltaCompression rejection (kUnsupportedCompression).
  {
    SyntheticXexOptions opts{};
    opts.encryption = Xex2EncryptionType::kNotEncrypted;
    opts.compression = Xex2CompressionType::kDeltaCompression;
    const auto built = BuildSyntheticXex2(opts);
    XexModule mod;
    const XexLoadResult res = mod.LoadFromBuffer("delta.xex", built.xex_bytes, &memory);
    CHECK(res.status == XexLoadStatus::kUnsupportedCompression);
  }

  // 5. DecompressXexLzx parameter guard checks.
  {
    std::vector<std::byte> out;
    std::string err;
    CHECK(DecompressXexLzx({}, 0U, 0x1000U, nullptr, &err) == XexLoadStatus::kDecompressionFailed);
    CHECK(DecompressXexLzx({}, 0U, 0U, &out, &err) == XexLoadStatus::kDecompressionFailed);
    CHECK(DecompressXexLzx({}, 0U, 600U * 1024U * 1024U, &out, &err) ==
          XexLoadStatus::kDecompressionFailed);
    // window_size == 0 defaults to 15 bits; valid LZX stream decompresses cleanly.
    std::vector<std::byte> payload(64U, std::byte{0x5A});
    const auto lzx_stream = EncodeLzxUncompressedStream(payload);
    REQUIRE(DecompressXexLzx(lzx_stream, 0U, 64U, &out, &err) == XexLoadStatus::kSuccess);
    CHECK(out == payload);
  }

  // 6. XexModule::LoadFromHostFile (valid, missing, empty) & LoadFromVfs (missing).
  {
    const fs::path tmp_dir = fs::temp_directory_path() / "xello_xex_hostfile_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    SyntheticXexOptions opts{};
    const auto built = BuildSyntheticXex2(opts);
    const fs::path valid_path = tmp_dir / "valid.xex";
    {
      std::ofstream f(valid_path, std::ios::out | std::ios::binary | std::ios::trunc);
      f.write(reinterpret_cast<const char*>(built.xex_bytes.data()),
              static_cast<std::streamsize>(built.xex_bytes.size()));
    }
    const fs::path empty_path = tmp_dir / "empty.xex";
    {
      std::ofstream f(empty_path, std::ios::out | std::ios::binary | std::ios::trunc);
    }

    XexModule mod;
    const XexLoadResult missing_res = mod.LoadFromHostFile(tmp_dir / "missing.xex", &memory);
    CHECK(missing_res.status == XexLoadStatus::kIoError);

    const XexLoadResult empty_res = mod.LoadFromHostFile(empty_path, &memory);
    CHECK(empty_res.status == XexLoadStatus::kTruncatedHeader);

    const XexLoadResult valid_res = mod.LoadFromHostFile(valid_path, &memory);
    REQUIRE(valid_res.ok());
    mod.Unload(memory);

    xello::vfs::VirtualFileSystem empty_vfs;
    const XexLoadResult vfs_miss = mod.LoadFromVfs(R"(game:\missing.xex)", empty_vfs, &memory);
    CHECK(vfs_miss.status == XexLoadStatus::kIoError);

    fs::remove_all(tmp_dir, ec);
  }

  // 7. Corrupt PE / LZX / Basic payload error paths inside XexModule::LoadFromBuffer.
  {
    // Unencrypted non-resource XEX2 with corrupt DOS magic -> kInvalidPeImage.
    SyntheticXexOptions opts{};
    opts.encryption = Xex2EncryptionType::kNotEncrypted;
    opts.compression = Xex2CompressionType::kNone;
    auto built = BuildSyntheticXex2(opts);
    const std::uint32_t pe_off =
        xello::base::LoadBigEndian<std::uint32_t>(built.xex_bytes.data() + 8U);
    built.xex_bytes[pe_off] = std::byte{0x00};  // break "MZ"
    XexModule mod;
    CHECK(mod.LoadFromBuffer("bad_mz.xex", built.xex_bytes, nullptr).status ==
          XexLoadStatus::kInvalidPeImage);

    // Corrupt PE32 optional header magic (change 0x010B -> 0x020B).
    auto bad_opt = BuildSyntheticXex2(opts);
    StoreLittleEndian<std::uint16_t>(bad_opt.xex_bytes.data() + pe_off + 0x80U + 24U, 0x020BU);
    CHECK(mod.LoadFromBuffer("bad_opt_magic.xex", bad_opt.xex_bytes, nullptr).status ==
          XexLoadStatus::kInvalidPeImage);

    // Oversized declared image_size (> 512 MiB) -> kInvalidPeImage.
    auto huge_img = BuildSyntheticXex2(opts);
    const std::uint32_t sec_off =
        xello::base::LoadBigEndian<std::uint32_t>(huge_img.xex_bytes.data() + 0x10U);
    StoreBigEndian<std::uint32_t>(huge_img.xex_bytes.data() + sec_off + 4U, 600U * 1024U * 1024U);
    CHECK(mod.LoadFromBuffer("huge.xex", huge_img.xex_bytes, nullptr).status ==
          XexLoadStatus::kInvalidPeImage);

    // Encrypted raw payload < 16 bytes -> kInvalidKey / kDecryptionFailed.
    SyntheticXexOptions enc_raw_opts{};
    enc_raw_opts.encryption = Xex2EncryptionType::kNormalEncrypted;
    enc_raw_opts.compression = Xex2CompressionType::kNone;
    enc_raw_opts.master_key = XexKeyRing::kDevkitKey;
    auto tiny_enc = BuildSyntheticXex2(enc_raw_opts);
    const std::uint32_t tiny_pe_off =
        xello::base::LoadBigEndian<std::uint32_t>(tiny_enc.xex_bytes.data() + 8U);
    tiny_enc.xex_bytes.resize(tiny_pe_off + 8U);
    CHECK(mod.LoadFromBuffer("tiny_enc.xex", tiny_enc.xex_bytes, nullptr).status ==
          XexLoadStatus::kInvalidKey);

    // NormalCompression with invalid first_block_size (< 24) and truncated block.
    SyntheticXexOptions lzx_opts{};
    lzx_opts.encryption = Xex2EncryptionType::kNotEncrypted;
    lzx_opts.compression = Xex2CompressionType::kNormalCompression;
    auto bad_lzx = BuildSyntheticXex2(lzx_opts);
    const std::uint32_t fmt_off =
        xello::base::LoadBigEndian<std::uint32_t>(bad_lzx.xex_bytes.data() + 0x1CU);
    StoreBigEndian<std::uint32_t>(bad_lzx.xex_bytes.data() + fmt_off + 12U, 8U);  // < 24
    CHECK(mod.LoadFromBuffer("bad_lzx_hdr.xex", bad_lzx.xex_bytes, nullptr).status ==
          XexLoadStatus::kDecompressionFailed);

    // NormalCompression with image_size == 0 -> kDecompressionFailed.
    auto zero_lzx = BuildSyntheticXex2(lzx_opts);
    const std::uint32_t z_sec_off =
        xello::base::LoadBigEndian<std::uint32_t>(zero_lzx.xex_bytes.data() + 0x10U);
    StoreBigEndian<std::uint32_t>(zero_lzx.xex_bytes.data() + z_sec_off + 4U, 0U);
    CHECK(mod.LoadFromBuffer("zero_lzx.xex", zero_lzx.xex_bytes, nullptr).status ==
          XexLoadStatus::kDecompressionFailed);

    // BasicCompression with truncated payload -> kDecompressionFailed.
    SyntheticXexOptions basic_opts{};
    basic_opts.encryption = Xex2EncryptionType::kNotEncrypted;
    basic_opts.compression = Xex2CompressionType::kBasicCompression;
    auto trunc_basic = BuildSyntheticXex2(basic_opts);
    trunc_basic.xex_bytes.resize(trunc_basic.xex_bytes.size() - 64U);
    CHECK(mod.LoadFromBuffer("trunc_basic.xex", trunc_basic.xex_bytes, nullptr).status ==
          XexLoadStatus::kDecompressionFailed);
  }
}

TEST_CASE("ExportResolver queries, cyclic/missing DLLs, variable patching, and ModuleManager paths",
          "[kernel][exports][dll]") {
  ExportResolver resolver;
  resolver.RegisterDefaultPhase1Metadata();

  // Builtin HLE detection, KnownLibraries, ExportCount(empty/unknown), lookup misses.
  CHECK(ExportResolver::IsBuiltinHleLibrary(R"(\SystemRoot\XBOXKRNL.EXE)"));
  CHECK(ExportResolver::IsBuiltinHleLibrary("XAM.XEX"));
  CHECK(ExportResolver::IsBuiltinHleLibrary("xbdm.xex"));
  CHECK_FALSE(ExportResolver::IsBuiltinHleLibrary("game_helper.xex"));

  const auto libs = resolver.KnownLibraries();
  CHECK(libs.size() == 3U);
  CHECK(resolver.ExportCount() == resolver.ExportCount("xboxkrnl.exe") +
                                      resolver.ExportCount("xam.xex") +
                                      resolver.ExportCount("xbdm.xex"));
  CHECK(resolver.ExportCount("unknown.xex") == 0U);
  CHECK(resolver.FindExport("unknown.xex", 1U) == nullptr);
  CHECK(resolver.FindExport("xboxkrnl.exe", 65500U) == nullptr);
  CHECK(resolver.FindExportByName("unknown.xex", "Foo") == nullptr);
  CHECK(resolver.FindExportByName("xboxkrnl.exe", "DoesNotExist") == nullptr);

  // Register a custom guest DLL variable export to test variable import patching!
  (void)resolver.RegisterExport(ExportEntry{
      .library_name = "var_dll.xex",
      .ordinal = 10U,
      .name = "g_SharedState",
      .type = ExportType::kVariable,
      .origin = ExportOrigin::kGuestDll,
      .guest_address = 0x83003000U,
      .hle_id = 0U,
      .implemented = true,
  });

  // Build two mutually-dependent DLLs (cycle_a.xex <-> cycle_b.xex) + an app importing var_dll,
  // cycle_a, and a missing_dep.xex!
  SyntheticXexOptions cycle_a_opts{};
  cycle_a_opts.base_address = 0x83100000U;
  cycle_a_opts.module_flags = Xex2ModuleFlags::kDllModule;
  cycle_a_opts.original_pe_name = "cycle_a_orig.dll";
  cycle_a_opts.imports = {SyntheticImportSpec{"cycle_b.xex", 1U, false, 0U, 0U}};
  cycle_a_opts.exports = {SyntheticExportSpec{1U, "", 0x1000U}};  // unnamed -> auto "ord_1"
  const auto cycle_a = BuildSyntheticXex2(cycle_a_opts);

  SyntheticXexOptions cycle_b_opts{};
  cycle_b_opts.base_address = 0x83200000U;
  cycle_b_opts.module_flags = Xex2ModuleFlags::kDllModule;
  cycle_b_opts.original_pe_name = "cycle_b_orig.dll";
  cycle_b_opts.imports = {SyntheticImportSpec{"cycle_a.xex", 1U, false, 0U, 0U}};
  cycle_b_opts.exports = {SyntheticExportSpec{1U, "CycleBFunc", 0x1000U}};
  const auto cycle_b = BuildSyntheticXex2(cycle_b_opts);

  SyntheticXexOptions app_opts{};
  app_opts.base_address = 0x82000000U;
  app_opts.imports = {
      SyntheticImportSpec{"var_dll.xex", 10U, true, 0U, 0U},      // resolved variable
      SyntheticImportSpec{"cycle_a.xex", 1U, false, 0U, 0U},      // cyclic DLL pair
      SyntheticImportSpec{"missing_dep.xex", 1U, false, 0U, 0U},  // missing DLL
  };
  const auto app = BuildSyntheticXex2(app_opts);

  const fs::path tmp_dir = fs::temp_directory_path() / "xello_cycle_dll_test";
  std::error_code ec;
  fs::remove_all(tmp_dir, ec);
  fs::create_directories(tmp_dir, ec);
  const auto write_bin = [](const fs::path& p, const std::vector<std::byte>& data) {
    std::ofstream f(p, std::ios::out | std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    REQUIRE(f.good());
  };
  write_bin(tmp_dir / "app.xex", app.xex_bytes);
  write_bin(tmp_dir / "cycle_a.xex", cycle_a.xex_bytes);
  write_bin(tmp_dir / "cycle_b.xex", cycle_b.xex_bytes);

  xello::vfs::VirtualFileSystem vfs;
  REQUIRE(vfs.AutoMountPackage(tmp_dir, xello::vfs::kCdromDevicePath, true).status ==
          xello::vfs::VfsStatus::kSuccess);

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  ModuleManager mgr(&memory, &resolver);
  XexKeyRing keys;
  XexLoadResult res{};

  // Error paths: invalid buffer, missing VFS, missing host file -> nullptr.
  CHECK(mgr.LoadModuleFromBuffer("bad.xex", {}, keys, &res) == nullptr);
  CHECK(mgr.LoadModuleFromVfs(R"(game:\nope.xex)", vfs, keys, &res) == nullptr);
  CHECK(mgr.LoadModuleFromHostFile(tmp_dir / "nope.xex", keys, &res) == nullptr);
  CHECK(mgr.FindModule("nonexistent.xex") == nullptr);

  // Load app via LoadModuleFromHostFile and resolve cyclic + missing + variable imports.
  XexModule* app_mod = mgr.LoadModuleFromHostFile(tmp_dir / "app.xex", keys, &res);
  REQUIRE(app_mod != nullptr);
  REQUIRE(res.ok());

  const ImportResolutionReport rep = mgr.ResolveImports(*app_mod, &vfs, &keys);
  CHECK(rep.loaded_dependent_modules.size() == 2U);
  REQUIRE(rep.missing_libraries.size() == 1U);
  CHECK(rep.missing_libraries[0] == "missing_dep.xex");
  CHECK(rep.resolved_guest_dll >= 3U);
  CHECK(rep.unresolved == 1U);

  // Verify FindModule matches by original_pe_name as well as filename!
  CHECK(mgr.FindModule("cycle_a_orig.dll") != nullptr);
  CHECK(mgr.FindModule("cycle_b_orig.dll") != nullptr);

  // Verify unnamed DLL export was registered as "ord_1".
  const ExportEntry* auto_named = resolver.FindExport("cycle_a.xex", 1U);
  REQUIRE(auto_named != nullptr);
  CHECK(auto_named->name == "ord_1");

  // Verify variable import IAT slot patched with 0x83003000!
  for (const auto& imp : app_mod->imports()) {
    if (imp.library_name == "var_dll.xex" && imp.ordinal == 10U) {
      CHECK(imp.resolved);
      CHECK(memory.Read<std::uint32_t>(imp.table_guest_addr) == 0x83003000U);
    }
  }

  // Also exercise LoadModuleFromBuffer success on ModuleManager.
  SyntheticXexOptions buf_opts{};
  buf_opts.base_address = 0x83400000U;
  buf_opts.exports = {SyntheticExportSpec{3U, "BufExport", 0x1000U}};
  const auto buf_built = BuildSyntheticXex2(buf_opts);
  XexModule* buf_mod = mgr.LoadModuleFromBuffer("buf_mod.xex", buf_built.xex_bytes, keys, &res);
  REQUIRE(buf_mod != nullptr);
  CHECK(resolver.FindExport("buf_mod.xex", 3U) != nullptr);

  mgr.UnloadAll();
  CHECK(mgr.modules().empty());
  fs::remove_all(tmp_dir, ec);
}

TEST_CASE("XEX2 loader PE32 fallbacks, overlapping page permissions, and LZX/Basic edge guards",
          "[kernel][xex][lzx]") {
  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  // 1. PE32 fallback paths:
  //    - XEX2 omits kImageBaseAddress & kEntryPoint -> falls back to PE32 ImageBase & EntryPoint
  //    - DataDirectory[3] zeroed -> falls back to ".pdata" section header
  //    - SecurityInfo.export_table == 0 -> PE32 IMAGE_EXPORT_DIRECTORY populates exports directly
  //    - Two sections sharing a 4 KiB page (0x1000..0x1800 RX + 0x1800..0x2000 RW -> RWX union)
  //    - Section with 0 characteristics -> kReadOnly, RWX section -> kExecuteReadWrite
  //    - Standalone type 0x01 import thunk + OOB import record safely skipped
  {
    SyntheticXexOptions opts{};
    opts.encryption = Xex2EncryptionType::kNotEncrypted;
    opts.compression = Xex2CompressionType::kNone;
    opts.exports = {SyntheticExportSpec{4U, "PeOnlyExport", 0x1000U}};
    opts.imports = {SyntheticImportSpec{"xboxkrnl.exe", 3U, false, 0U, 0U}};
    auto built = BuildSyntheticXex2(opts);

    const std::uint32_t pe_off =
        xello::base::LoadBigEndian<std::uint32_t>(built.xex_bytes.data() + 0x08U);
    const std::uint32_t sec_off =
        xello::base::LoadBigEndian<std::uint32_t>(built.xex_bytes.data() + 0x10U);
    const std::uint32_t opt_count =
        xello::base::LoadBigEndian<std::uint32_t>(built.xex_bytes.data() + 0x14U);

    // Zero XEX2 kEntryPoint, kImageBaseAddress, security_info.load_address, and export_table.
    for (std::uint32_t i = 0U; i < opt_count; ++i) {
      const std::size_t off = sizeof(Xex2RawHeader) + (i * sizeof(Xex2RawOptHeader));
      const std::uint32_t key =
          xello::base::LoadBigEndian<std::uint32_t>(built.xex_bytes.data() + off);
      if (key == static_cast<std::uint32_t>(Xex2OptHeaderKey::kEntryPoint) ||
          key == static_cast<std::uint32_t>(Xex2OptHeaderKey::kImageBaseAddress)) {
        StoreBigEndian<std::uint32_t>(built.xex_bytes.data() + off + 4U, 0U);
      }
    }
    StoreBigEndian<std::uint32_t>(built.xex_bytes.data() + sec_off + 0x110U, 0U);
    StoreBigEndian<std::uint32_t>(built.xex_bytes.data() + sec_off + 0x160U, 0U);

    // Inside PE32 image:
    auto* pe_u8 = reinterpret_cast<std::uint8_t*>(built.xex_bytes.data() + pe_off);
    const std::size_t opt_hdr = 0x80U + 24U;
    // Zero DataDirectory[3] (.pdata) so loader falls back to .pdata section header.
    StoreLittleEndian<std::uint32_t>(pe_u8 + opt_hdr + 96U + (3U * 8U) + 0U, 0U);
    StoreLittleEndian<std::uint32_t>(pe_u8 + opt_hdr + 96U + (3U * 8U) + 4U, 0U);
    // Add an out-of-range .pdata entry (idx 2 -> begin_addr = 0x1000) and zero entry (idx 1 -> 0).
    StoreBigEndian<std::uint32_t>(pe_u8 + 0x4008U, 0U);
    StoreBigEndian<std::uint32_t>(pe_u8 + 0x4010U, 0x1000U);

    // Adjust sections:
    //   sec 0 (.text): VA 0x1000, size 0x800, RX
    //   sec 1 (.rdata): VA 0x1800, size 0x800, RW (shares page 0x1000 with .text -> RWX union!)
    //   sec 2 (.data): VA 0x3000, size 0x1000, RWX (0xE0000040)
    //   sec 3 (.pdata): VA 0x4000, size 0x1000, chars=0 (exercises fallback kReadOnly!)
    std::uint8_t* sec_tbl = pe_u8 + opt_hdr + 0xE0U;
    StoreLittleEndian<std::uint32_t>(sec_tbl + (0U * 40U) + 8U, 0x800U);
    StoreLittleEndian<std::uint32_t>(sec_tbl + (0U * 40U) + 16U, 0x800U);
    StoreLittleEndian<std::uint32_t>(sec_tbl + (1U * 40U) + 8U, 0x800U);
    StoreLittleEndian<std::uint32_t>(sec_tbl + (1U * 40U) + 12U, 0x1800U);
    StoreLittleEndian<std::uint32_t>(sec_tbl + (1U * 40U) + 16U, 0x800U);
    StoreLittleEndian<std::uint32_t>(sec_tbl + (1U * 40U) + 36U, 0xC0000040U);  // R | W
    StoreLittleEndian<std::uint32_t>(sec_tbl + (2U * 40U) + 36U, 0xE0000040U);  // R | W | X
    StoreLittleEndian<std::uint32_t>(sec_tbl + (3U * 40U) + 36U, 0x00000000U);  // 0 -> kReadOnly

    // Replace import record #0 (IAT) with an OOB address (< base_address) so record #1 becomes a
    // standalone type 0x01 thunk record!
    for (std::uint32_t i = 0U; i < opt_count; ++i) {
      const std::size_t off = sizeof(Xex2RawHeader) + (i * sizeof(Xex2RawOptHeader));
      const std::uint32_t key =
          xello::base::LoadBigEndian<std::uint32_t>(built.xex_bytes.data() + off);
      if (key == static_cast<std::uint32_t>(Xex2OptHeaderKey::kImportLibraries)) {
        const std::uint32_t imp_off =
            xello::base::LoadBigEndian<std::uint32_t>(built.xex_bytes.data() + off + 4U);
        const std::uint32_t str_sz =
            xello::base::LoadBigEndian<std::uint32_t>(built.xex_bytes.data() + imp_off + 4U);
        const std::size_t rec0_off = imp_off + 12U + str_sz + 0x28U;
        StoreBigEndian<std::uint32_t>(built.xex_bytes.data() + rec0_off, 0x00001000U);  // < base
      }
    }

    XexModule mod;
    const XexLoadResult res = mod.LoadFromBuffer("pe_fallback.xex", built.xex_bytes, &memory);
    REQUIRE(res.ok());
    CHECK(mod.base_address() == 0x82000000U);
    CHECK(mod.entry_point() == 0x82001000U);
    CHECK(mod.pdata_functions().size() == 1U);  // 1 valid, 1 zero, 1 out-of-range skipped
    REQUIRE(mod.exports().size() == 1U);
    CHECK(mod.exports()[0].ordinal == 4U);
    CHECK(mod.exports()[0].name == "PeOnlyExport");
    REQUIRE(mod.imports().size() == 1U);
    CHECK(mod.imports()[0].table_guest_addr == 0U);
    CHECK(mod.imports()[0].thunk_guest_addr != 0U);
    CHECK(memory.QueryProtect(0x82001000U) == xello::memory::PageAccess::kExecuteReadWrite);
    CHECK(memory.QueryProtect(0x82003000U) == xello::memory::PageAccess::kExecuteReadWrite);
    CHECK(memory.QueryProtect(0x82004000U) == xello::memory::PageAccess::kReadOnly);
    mod.Unload(memory);
  }

  // 2. LZX & Basic & PE32 error guards:
  {
    SyntheticXexOptions lzx_opts{};
    lzx_opts.encryption = Xex2EncryptionType::kNotEncrypted;
    lzx_opts.compression = Xex2CompressionType::kNormalCompression;
    lzx_opts.split_lzx_blocks = false;
    XexModule mod;

    // LZX block exceeds EOF
    {
      auto bad = BuildSyntheticXex2(lzx_opts);
      const std::uint32_t fmt_off =
          xello::base::LoadBigEndian<std::uint32_t>(bad.xex_bytes.data() + 0x1CU);
      StoreBigEndian<std::uint32_t>(bad.xex_bytes.data() + fmt_off + 12U, 0x00FFFFFFU);
      CHECK(mod.LoadFromBuffer("lzx_oob.xex", bad.xex_bytes, nullptr).status ==
            XexLoadStatus::kDecompressionFailed);
    }

    // LZX chunk_size exceeds block bounds
    {
      auto bad = BuildSyntheticXex2(lzx_opts);
      const std::uint32_t pe_off =
          xello::base::LoadBigEndian<std::uint32_t>(bad.xex_bytes.data() + 0x08U);
      StoreBigEndian<std::uint16_t>(bad.xex_bytes.data() + pe_off + 24U, 0xFFFFU);
      CHECK(mod.LoadFromBuffer("lzx_chunk_oob.xex", bad.xex_bytes, nullptr).status ==
            XexLoadStatus::kDecompressionFailed);
    }

    // Empty 24-byte LZX block without chunk terminator
    {
      auto bad = BuildSyntheticXex2(lzx_opts);
      const std::uint32_t fmt_off =
          xello::base::LoadBigEndian<std::uint32_t>(bad.xex_bytes.data() + 0x1CU);
      const std::uint32_t pe_off =
          xello::base::LoadBigEndian<std::uint32_t>(bad.xex_bytes.data() + 0x08U);
      StoreBigEndian<std::uint32_t>(bad.xex_bytes.data() + fmt_off + 12U, 24U);
      StoreBigEndian<std::uint32_t>(bad.xex_bytes.data() + pe_off, 0U);
      CHECK(mod.LoadFromBuffer("lzx_empty_blk.xex", bad.xex_bytes, nullptr).status ==
            XexLoadStatus::kDecompressionFailed);
    }

    // Encrypted LZX with non-16-byte first_block_size
    {
      SyntheticXexOptions enc_lzx = lzx_opts;
      enc_lzx.encryption = Xex2EncryptionType::kNormalEncrypted;
      enc_lzx.master_key = XexKeyRing::kDevkitKey;
      auto bad = BuildSyntheticXex2(enc_lzx);
      const std::uint32_t fmt_off =
          xello::base::LoadBigEndian<std::uint32_t>(bad.xex_bytes.data() + 0x1CU);
      StoreBigEndian<std::uint32_t>(bad.xex_bytes.data() + fmt_off + 12U, 25U);
      CHECK(mod.LoadFromBuffer("lzx_enc_misaligned.xex", bad.xex_bytes, nullptr).status ==
            XexLoadStatus::kInvalidKey);
    }

    // Encrypted BasicCompression with non-16-byte data_size
    {
      SyntheticXexOptions enc_basic{};
      enc_basic.encryption = Xex2EncryptionType::kNormalEncrypted;
      enc_basic.compression = Xex2CompressionType::kBasicCompression;
      enc_basic.master_key = XexKeyRing::kDevkitKey;
      auto bad = BuildSyntheticXex2(enc_basic);
      const std::uint32_t fmt_off =
          xello::base::LoadBigEndian<std::uint32_t>(bad.xex_bytes.data() + 0x1CU);
      StoreBigEndian<std::uint32_t>(bad.xex_bytes.data() + fmt_off + 8U, 17U);
      CHECK(mod.LoadFromBuffer("basic_enc_misaligned.xex", bad.xex_bytes, nullptr).status ==
            XexLoadStatus::kInvalidKey);
    }

    // Truncated PE32 optional header (< 96 bytes) & excessive section count
    {
      SyntheticXexOptions raw_opts{};
      auto bad_opt = BuildSyntheticXex2(raw_opts);
      const std::uint32_t pe_off =
          xello::base::LoadBigEndian<std::uint32_t>(bad_opt.xex_bytes.data() + 0x08U);
      StoreLittleEndian<std::uint16_t>(bad_opt.xex_bytes.data() + pe_off + 0x80U + 20U, 16U);
      CHECK(mod.LoadFromBuffer("pe_trunc_opt.xex", bad_opt.xex_bytes, nullptr).status ==
            XexLoadStatus::kInvalidPeImage);

      auto bad_secs = BuildSyntheticXex2(raw_opts);
      StoreLittleEndian<std::uint16_t>(bad_secs.xex_bytes.data() + pe_off + 0x80U + 6U, 5000U);
      CHECK(mod.LoadFromBuffer("pe_trunc_secs.xex", bad_secs.xex_bytes, nullptr).status ==
            XexLoadStatus::kInvalidPeImage);
    }
  }
}

TEST_CASE("XexLoader parses imagexex directory-relative IMAGE_EXPORT_DIRECTORY names",
          "[kernel][xex][exports]") {
  SyntheticXexOptions opts{};
  opts.base_address = 0x820D0000U;
  opts.module_flags = Xex2ModuleFlags::kDllModule | Xex2ModuleFlags::kUserMode;
  opts.original_pe_name = "HostLoader.dll";
  opts.exports = {
      {.ordinal = 1U, .name = "HostLoader_CreateInstance", .fn_rva = 0x1040U},
      {.ordinal = 2U, .name = "RuntimeHost_Start", .fn_rva = 0x1080U},
  };
  auto built = BuildSyntheticXex2(opts);

  // Rewrite PE32 IMAGE_EXPORT_DIRECTORY at RVA 0x2600 to match Xbox 360 `imagexex` DLL layout:
  // AddressOfFunctions, AddressOfNames, AddressOfNameOrdinals, and Names[i] are offsets relative
  // to the export directory (`pe_exp_rva = 0x2600`), while Functions[i] stay ImageBase-relative.
  const auto pe_off = xello::base::LoadBigEndian<std::uint32_t>(built.xex_bytes.data() + 0x08U);
  auto* pe_u8 = reinterpret_cast<std::uint8_t*>(built.xex_bytes.data() + pe_off);
  constexpr std::uint32_t k_exp_rva = 0x2600U;
  constexpr std::uint32_t k_funcs_rel = 0x28U;  // immediately after 40-byte IMAGE_EXPORT_DIRECTORY
  constexpr std::uint32_t k_names_rel = k_funcs_rel + (2U * 4U);
  constexpr std::uint32_t k_ords_rel = k_names_rel + (2U * 4U);
  std::uint32_t str_rel = k_ords_rel + (2U * 2U);

  std::memset(pe_u8 + k_exp_rva, 0, 0x200U);
  StoreLittleEndian<std::uint32_t>(pe_u8 + k_exp_rva + 16U, 1U);           // OrdinalBase
  StoreLittleEndian<std::uint32_t>(pe_u8 + k_exp_rva + 20U, 2U);           // NumberOfFunctions
  StoreLittleEndian<std::uint32_t>(pe_u8 + k_exp_rva + 24U, 2U);           // NumberOfNames
  StoreLittleEndian<std::uint32_t>(pe_u8 + k_exp_rva + 28U, k_funcs_rel);  // dir-relative
  StoreLittleEndian<std::uint32_t>(pe_u8 + k_exp_rva + 32U, k_names_rel);  // dir-relative
  StoreLittleEndian<std::uint32_t>(pe_u8 + k_exp_rva + 36U, k_ords_rel);   // dir-relative

  for (std::size_t i = 0U; i < opts.exports.size(); ++i) {
    const auto& exp = opts.exports[i];
    StoreLittleEndian<std::uint32_t>(pe_u8 + k_exp_rva + k_funcs_rel + (i * 4U), exp.fn_rva);
    StoreLittleEndian<std::uint32_t>(pe_u8 + k_exp_rva + k_names_rel + (i * 4U), str_rel);
    StoreLittleEndian<std::uint16_t>(pe_u8 + k_exp_rva + k_ords_rel + (i * 2U),
                                     static_cast<std::uint16_t>(i));
    std::memcpy(pe_u8 + k_exp_rva + str_rel, exp.name.c_str(), exp.name.size() + 1U);
    str_rel += static_cast<std::uint32_t>(exp.name.size() + 1U);
  }

  XexModule mod;
  const XexLoadResult res = mod.LoadFromBuffer("HostLoader.dll", built.xex_bytes, nullptr);
  REQUIRE(res.ok());

  const XexExportEntry* e1 = mod.FindExportByName("HostLoader_CreateInstance");
  REQUIRE(e1 != nullptr);
  CHECK(e1->ordinal == 1U);
  CHECK(e1->guest_address == opts.base_address + 0x1040U);

  const XexExportEntry* e2 = mod.FindExportByName("RuntimeHost_Start");
  REQUIRE(e2 != nullptr);
  CHECK(e2->ordinal == 2U);
  CHECK(e2->guest_address == opts.base_address + 0x1080U);

  const XexExportEntry* by_ord = mod.FindExportByOrdinal(1U);
  REQUIRE(by_ord != nullptr);
  CHECK(by_ord->name == "HostLoader_CreateInstance");
  CHECK(by_ord->guest_address == opts.base_address + 0x1040U);
  CHECK(mod.FindExportByName("DoesNotExist") == nullptr);
}

TEST_CASE("Sprint 13 [P1-LDR-01] & ModuleManager: XEX2 default.xexp delta patch & !is_loaded guard",
          "[kernel][xex][delta][sprint13]") {
  struct LzxBitWriter {
    std::vector<std::byte> out;
    std::uint16_t cur_word = 0U;
    int bits_used = 0;

    void WriteBits(std::uint32_t value, int count) {
      for (int i = count - 1; i >= 0; --i) {
        cur_word = static_cast<std::uint16_t>((cur_word << 1U) | ((value >> i) & 1U));
        ++bits_used;
        if (bits_used == 16) {
          out.push_back(static_cast<std::byte>(cur_word & 0xFFU));
          out.push_back(static_cast<std::byte>((cur_word >> 8U) & 0xFFU));
          cur_word = 0U;
          bits_used = 0;
        }
      }
    }

    void FlushWordForUncompressed() {
      if (bits_used == 0) {
        WriteBits(0U, 16);
      } else {
        WriteBits(0U, 16 - bits_used);
      }
    }

    void WriteRawByte(std::byte b) { out.push_back(b); }
    void WriteRawLe32(std::uint32_t v) {
      out.push_back(static_cast<std::byte>(v & 0xFFU));
      out.push_back(static_cast<std::byte>((v >> 8U) & 0xFFU));
      out.push_back(static_cast<std::byte>((v >> 16U) & 0xFFU));
      out.push_back(static_cast<std::byte>((v >> 24U) & 0xFFU));
    }
    void FlushTail() {
      if (bits_used > 0) {
        WriteBits(0U, 16 - bits_used);
      }
      WriteBits(0U, 16);
    }
  };

  const auto encode_lzx_delta_splice = [](std::span<const std::byte> ref_pe,
                                          std::uint32_t patch_offset,
                                          std::uint32_t patched_be_word) -> std::vector<std::byte> {
    REQUIRE(ref_pe.size() <= 32768U);
    REQUIRE(patch_offset >= 2U);
    REQUIRE((patch_offset & 1U) == 0U);
    REQUIRE(patch_offset + 4U <= ref_pe.size());
    REQUIRE(((ref_pe.size() - (patch_offset + 4U)) & 1U) == 0U);

    LzxBitWriter bw;
    bw.WriteBits(0U, 16);
    bw.WriteBits(0U, 1);

    const auto emit_uncompressed = [&](std::span<const std::byte> raw, std::uint32_t r0) {
      bw.WriteBits(3U, 3);
      bw.WriteBits(static_cast<std::uint32_t>(raw.size()), 24);
      bw.FlushWordForUncompressed();
      bw.WriteRawLe32(r0);
      bw.WriteRawLe32(1U);
      bw.WriteRawLe32(1U);
      for (const std::byte b : raw) {
        bw.WriteRawByte(b);
      }
      if ((raw.size() & 1U) != 0U) {
        bw.WriteRawByte(std::byte{0});
      }
    };

    const auto emit_all_zero_tree = [&](int sym_count) {
      for (int s = 0; s < 20; ++s) {
        bw.WriteBits((s == 0 || s == 18) ? 1U : 0U, 4);
      }
      int rem = sym_count;
      while (rem >= 20) {
        const int run = std::min(rem, 51);
        bw.WriteBits(1U, 1);
        bw.WriteBits(static_cast<std::uint32_t>(run - 20), 5);
        rem -= run;
      }
      while (rem > 0) {
        bw.WriteBits(0U, 1);
        --rem;
      }
    };

    const auto emit_r0_copy_block = [&](std::uint32_t copy_len, bool first_verbatim) {
      bw.WriteBits(1U, 3);
      bw.WriteBits(copy_len, 24);
      emit_all_zero_tree(256);
      if (first_verbatim) {
        for (int s = 0; s < 20; ++s) {
          const std::uint32_t len = (s == 0 || s == 16 || s == 17 || s == 18) ? 2U : 0U;
          bw.WriteBits(len, 4);
        }
        bw.WriteBits(1U, 2);  // sym 256: 0 -> 1
        bw.WriteBits(2U, 2);  // sym 17: 5 zeros (257..261)
        bw.WriteBits(1U, 4);
        bw.WriteBits(1U, 2);  // sym 262: 0 -> 1
        int rem = 272 - 7;
        while (rem >= 20) {
          const int run = std::min(rem, 51);
          bw.WriteBits(3U, 2);
          bw.WriteBits(static_cast<std::uint32_t>(run - 20), 5);
          rem -= run;
        }
        while (rem > 0) {
          bw.WriteBits(0U, 2);
          --rem;
        }
      } else {
        // Keep existing MAINTREE[256]=1 and MAINTREE[262]=1 via delta=0 (sym 0) while zeroing rest.
        for (int s = 0; s < 20; ++s) {
          const std::uint32_t len = (s == 0 || s == 16 || s == 17 || s == 18) ? 2U : 0U;
          bw.WriteBits(len, 4);
        }
        bw.WriteBits(0U, 2);  // sym 256: delta 0 -> keeps 1
        bw.WriteBits(2U, 2);  // sym 17: 5 zeros (257..261)
        bw.WriteBits(1U, 4);
        bw.WriteBits(0U, 2);  // sym 262: delta 0 -> keeps 1
        int rem = 272 - 7;
        while (rem >= 20) {
          const int run = std::min(rem, 51);
          bw.WriteBits(3U, 2);
          bw.WriteBits(static_cast<std::uint32_t>(run - 20), 5);
          rem -= run;
        }
        while (rem > 0) {
          bw.WriteBits(0U, 2);
          --rem;
        }
      }
      emit_all_zero_tree(249);

      std::uint32_t rem = copy_len;
      while (rem >= 8U) {
        bw.WriteBits(1U, 1);
        rem -= 8U;
      }
      while (rem >= 2U) {
        bw.WriteBits(0U, 1);
        rem -= 2U;
      }
    };

    emit_uncompressed(ref_pe.subspan(0U, 2U), static_cast<std::uint32_t>(ref_pe.size()));
    emit_r0_copy_block(patch_offset - 2U, /*first_verbatim=*/true);
    std::array<std::byte, 4> patch_bytes{};
    StoreBigEndian<std::uint32_t>(patch_bytes.data(), patched_be_word);
    emit_uncompressed(patch_bytes, static_cast<std::uint32_t>(ref_pe.size()));
    emit_r0_copy_block(static_cast<std::uint32_t>(ref_pe.size()) - (patch_offset + 4U),
                       /*first_verbatim=*/false);
    bw.FlushTail();
    return bw.out;
  };

  SyntheticXexOptions base_opts{};
  base_opts.base_address = 0x82000000U;
  base_opts.image_size = 0x6000U;
  base_opts.encryption = Xex2EncryptionType::kNotEncrypted;
  base_opts.compression = Xex2CompressionType::kNone;
  auto base_built = BuildSyntheticXex2(base_opts);

  constexpr std::uint32_t k_patched_insn = 0x38601337U;
  const std::vector<std::byte> delta_stream =
      encode_lzx_delta_splice(base_built.expected_pe_image, 0x1000U, k_patched_insn);
  REQUIRE(delta_stream.size() < 1024U);
  {
    std::vector<std::byte> out_img;
    std::string err;
    REQUIRE(DecompressXexLzxDelta(delta_stream, base_built.expected_pe_image, 0x20000U, 0x6000U,
                                  &out_img, &err) == XexLoadStatus::kSuccess);
    REQUIRE(out_img.size() == 0x6000U);
    CHECK(xello::base::LoadBigEndian<std::uint32_t>(out_img.data() + 0x1000U) == k_patched_insn);
    CHECK(std::memcmp(out_img.data(), base_built.expected_pe_image.data(), 0x1000U) == 0);
    CHECK(std::memcmp(out_img.data() + 0x1004U, base_built.expected_pe_image.data() + 0x1004U,
                      0x6000U - 0x1004U) == 0);
  }

  const auto base_pe_off =
      xello::base::LoadBigEndian<std::uint32_t>(base_built.xex_bytes.data() + 0x08U);
  Xex2ParsedHeaders base_hdrs{};
  REQUIRE(ParseXex2Headers(base_built.xex_bytes, &base_hdrs) == XexLoadStatus::kSuccess);
  std::uint32_t exec_info_off = 0U;
  for (const auto& opt : base_hdrs.opt_headers) {
    if (opt.key == static_cast<std::uint32_t>(Xex2OptHeaderKey::kExecutionInfo)) {
      exec_info_off = opt.value;
      break;
    }
  }
  REQUIRE(exec_info_off != 0U);
  constexpr std::uint32_t k_patched_version = (2U << 28U) | (500U << 8U) | 1U;

  std::vector<std::byte> hdr_patch_chunks(12U + 4U + 12U, std::byte{0});
  StoreBigEndian<std::uint32_t>(hdr_patch_chunks.data() + 0U, exec_info_off + 4U);
  StoreBigEndian<std::uint32_t>(hdr_patch_chunks.data() + 4U, exec_info_off + 4U);
  StoreBigEndian<std::uint16_t>(hdr_patch_chunks.data() + 8U, 0U);
  StoreBigEndian<std::uint16_t>(hdr_patch_chunks.data() + 10U, 4U);
  StoreBigEndian<std::uint32_t>(hdr_patch_chunks.data() + 12U, k_patched_version);

  constexpr std::uint32_t k_xexp_pe_off = 0x400U;
  constexpr std::uint32_t k_xexp_sec_off = 0x180U;
  constexpr std::uint32_t k_xexp_fmt_off = 0x050U;
  constexpr std::uint32_t k_xexp_delta_off = 0x080U;
  std::vector<std::byte> xexp(k_xexp_pe_off + delta_stream.size(), std::byte{0});
  xexp[0] = std::byte{'X'};
  xexp[1] = std::byte{'E'};
  xexp[2] = std::byte{'X'};
  xexp[3] = std::byte{'2'};
  StoreBigEndian<std::uint32_t>(
      xexp.data() + 0x04U,
      static_cast<std::uint32_t>(Xex2ModuleFlags::kTitle | Xex2ModuleFlags::kDeltaPatch));
  StoreBigEndian<std::uint32_t>(xexp.data() + 0x08U, k_xexp_pe_off);
  StoreBigEndian<std::uint32_t>(xexp.data() + 0x10U, k_xexp_sec_off);
  StoreBigEndian<std::uint32_t>(xexp.data() + 0x14U, 2U);
  StoreBigEndian<std::uint32_t>(xexp.data() + 0x18U,
                                static_cast<std::uint32_t>(Xex2OptHeaderKey::kBaseFileFormat));
  StoreBigEndian<std::uint32_t>(xexp.data() + 0x1CU, k_xexp_fmt_off);
  StoreBigEndian<std::uint32_t>(
      xexp.data() + 0x20U, static_cast<std::uint32_t>(Xex2OptHeaderKey::kDeltaPatchDescriptor));
  StoreBigEndian<std::uint32_t>(xexp.data() + 0x24U, k_xexp_delta_off);
  StoreBigEndian<std::uint32_t>(xexp.data() + k_xexp_fmt_off + 0U,
                                8U + sizeof(Xex2RawNormalCompressionInfo));
  StoreBigEndian<std::uint16_t>(xexp.data() + k_xexp_fmt_off + 4U, 0U);
  StoreBigEndian<std::uint16_t>(xexp.data() + k_xexp_fmt_off + 6U,
                                static_cast<std::uint16_t>(Xex2CompressionType::kDeltaCompression));
  StoreBigEndian<std::uint32_t>(xexp.data() + k_xexp_fmt_off + 8U, 0x20000U);
  StoreBigEndian<std::uint32_t>(xexp.data() + k_xexp_fmt_off + 12U, 0U);
  const auto desc_total_size =
      static_cast<std::uint32_t>(sizeof(Xex2RawDeltaPatchDescriptor) + hdr_patch_chunks.size());
  StoreBigEndian<std::uint32_t>(xexp.data() + k_xexp_delta_off + 0x00U, desc_total_size);
  StoreBigEndian<std::uint32_t>(xexp.data() + k_xexp_delta_off + 0x04U, k_patched_version);
  StoreBigEndian<std::uint32_t>(xexp.data() + k_xexp_delta_off + 0x08U,
                                base_hdrs.execution_info->version.raw);
  StoreBigEndian<std::uint32_t>(xexp.data() + k_xexp_delta_off + 0x30U, base_pe_off);
  StoreBigEndian<std::uint32_t>(xexp.data() + k_xexp_delta_off + 0x34U, 0U);
  StoreBigEndian<std::uint32_t>(xexp.data() + k_xexp_delta_off + 0x38U, base_pe_off);
  StoreBigEndian<std::uint32_t>(xexp.data() + k_xexp_delta_off + 0x3CU, 0U);
  StoreBigEndian<std::uint32_t>(xexp.data() + k_xexp_delta_off + 0x40U, 0U);
  StoreBigEndian<std::uint32_t>(xexp.data() + k_xexp_delta_off + 0x44U, 0x6000U);
  StoreBigEndian<std::uint32_t>(xexp.data() + k_xexp_delta_off + 0x48U, 0U);
  std::memcpy(xexp.data() + k_xexp_delta_off + sizeof(Xex2RawDeltaPatchDescriptor),
              hdr_patch_chunks.data(), hdr_patch_chunks.size());
  StoreBigEndian<std::uint32_t>(xexp.data() + k_xexp_sec_off + 0x00U, 0x184U);
  StoreBigEndian<std::uint32_t>(xexp.data() + k_xexp_sec_off + 0x04U, 0x6000U);
  std::memcpy(xexp.data() + k_xexp_pe_off, delta_stream.data(), delta_stream.size());

  const fs::path tmp_root =
      fs::temp_directory_path() / ("xello_xexp_test_" + std::to_string(std::rand()));
  const fs::path disc_dir = tmp_root / "disc";
  const fs::path tu_dir = tmp_root / "tu";
  fs::create_directories(disc_dir);
  fs::create_directories(tu_dir);
  {
    std::ofstream f_base(disc_dir / "default.xex", std::ios::binary);
    f_base.write(reinterpret_cast<const char*>(base_built.xex_bytes.data()),
                 static_cast<std::streamsize>(base_built.xex_bytes.size()));
    std::ofstream f_tu(tu_dir / "default.xexp", std::ios::binary);
    f_tu.write(reinterpret_cast<const char*>(xexp.data()),
               static_cast<std::streamsize>(xexp.size()));
  }

  auto disc_dev = std::make_shared<xello::vfs::HostPathDevice>("disc:", disc_dir, /*ro=*/true);
  auto tu_dev = std::make_shared<xello::vfs::HostPathDevice>("tu:", tu_dir, /*ro=*/true);
  REQUIRE(disc_dev->Mount() == xello::vfs::VfsStatus::kSuccess);
  REQUIRE(tu_dev->Mount() == xello::vfs::VfsStatus::kSuccess);

  xello::vfs::VirtualFileSystem vfs;
  auto overlay = std::make_unique<xello::vfs::OverlayDevice>(
      R"(\Device\Game)", std::vector<std::shared_ptr<xello::vfs::VfsDevice>>{tu_dev, disc_dev});
  REQUIRE(vfs.MountDevice(R"(\Device\Game)", std::move(overlay)) ==
          xello::vfs::VfsStatus::kSuccess);
  vfs.RegisterSymbolicLink("game:", R"(\Device\Game)");

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  XexModule patched_mod;
  const XexLoadResult patch_res =
      patched_mod.LoadFromVfs(R"(game:\default.xex)", vfs, &mem, XexKeyRing{});
  INFO(patch_res.error_detail);
  REQUIRE(patch_res.ok());
  REQUIRE(patched_mod.is_loaded());
  REQUIRE(patched_mod.headers().execution_info.has_value());
  CHECK(patched_mod.headers().execution_info->version.raw == k_patched_version);
  CHECK(mem.Read<std::uint32_t>(0x82001000U) == k_patched_insn);
  patched_mod.Unload(mem);

  SyntheticXexOptions enc_opts{};
  enc_opts.encryption = Xex2EncryptionType::kNormalEncrypted;
  enc_opts.compression = Xex2CompressionType::kNone;
  enc_opts.master_key = XexKeyRing::kDefaultRetailKey;
  auto enc_built = BuildSyntheticXex2(enc_opts);

  ExportResolver resolver;
  ModuleManager mgr(&mem, &resolver);
  XexLoadResult fail_res{};
  XexModule* rejected = mgr.LoadModuleFromBuffer("locked.xex", enc_built.xex_bytes,
                                                 XexKeyRing::WithoutRetailKey(), &fail_res);
  CHECK(rejected == nullptr);
  CHECK(fail_res.headers_parsed);
  CHECK_FALSE(fail_res.image_loaded);
  CHECK(mgr.FindModule("locked.xex") == nullptr);
  CHECK(mgr.SnapshotModules().empty());

  mem.Shutdown();
  std::error_code ec;
  fs::remove_all(tmp_root, ec);
}

TEST_CASE(
    "Sprint 15 [P1-LDR-02]: Multi-DLL PE32 PowerPC base relocation (HIGH/LOW/HIGHLOW/HIGHADJ), "
    "metadata coherence, and stripped-.reloc collision guard",
    "[kernel][xex][reloc][sprint15]") {
  // Helper to append a PE32 DataDirectory[5] (.reloc) block and optional IMAGE_TLS_DIRECTORY32
  // (DataDirectory[9]) + XEX2 resource entry into a Built SyntheticXexOutput's PE image.
  struct RelocFixup {
    std::uint16_t type = 0U;      // 0=ABS, 1=HIGH, 2=LOW, 3=HIGHLOW, 4=HIGHADJ
    std::uint32_t rva = 0U;       // target RVA within PE image
    std::int16_t highadj_lo = 0;  // signed 16-bit low offset (used iff type == 4)
  };

  const auto write_reloc_dir = [](std::vector<std::byte>& xex_bytes, std::uint32_t reloc_rva,
                                  std::span<const RelocFixup> fixups, bool set_stripped_flag) {
    const auto pe_off = xello::base::LoadBigEndian<std::uint32_t>(xex_bytes.data() + 0x08U);
    auto* pe_u8 = reinterpret_cast<std::uint8_t*>(xex_bytes.data() + pe_off);
    constexpr std::size_t k_coff_off = 0x80U + 4U;
    constexpr std::size_t k_opt_off = 0x80U + 24U;

    if (set_stripped_flag) {
      const auto chars = xello::base::LoadLittleEndian<std::uint16_t>(pe_u8 + k_coff_off + 18U);
      StoreLittleEndian<std::uint16_t>(pe_u8 + k_coff_off + 18U,
                                       static_cast<std::uint16_t>(chars | 0x0001U));
    }

    // Group fixups by 4 KiB page_rva into standard IMAGE_BASE_RELOCATION blocks.
    std::vector<std::uint8_t> table;
    std::size_t idx = 0U;
    while (idx < fixups.size()) {
      const std::uint32_t page_rva = fixups[idx].rva & ~0xFFFU;
      const std::size_t blk_start = table.size();
      table.resize(blk_start + 8U, 0U);
      while (idx < fixups.size() && (fixups[idx].rva & ~0xFFFU) == page_rva) {
        const auto& f = fixups[idx];
        const auto entry_u32 =
            ((static_cast<std::uint32_t>(f.type) & 0xFU) << 12U) | (f.rva & 0xFFFU);
        table.push_back(static_cast<std::uint8_t>(entry_u32 & 0xFFU));
        table.push_back(static_cast<std::uint8_t>((entry_u32 >> 8U) & 0xFFU));
        if (f.type == 4U) {
          const auto lo_u32 = static_cast<std::uint32_t>(static_cast<std::uint16_t>(f.highadj_lo));
          table.push_back(static_cast<std::uint8_t>(lo_u32 & 0xFFU));
          table.push_back(static_cast<std::uint8_t>((lo_u32 >> 8U) & 0xFFU));
        }
        ++idx;
      }
      // Pad block to 32-bit boundary using IMAGE_REL_BASED_ABSOLUTE (0x0000).
      if ((table.size() & 3U) != 0U) {
        table.push_back(0U);
        table.push_back(0U);
      }
      const auto blk_size = static_cast<std::uint32_t>(table.size() - blk_start);
      StoreLittleEndian<std::uint32_t>(table.data() + blk_start + 0U, page_rva);
      StoreLittleEndian<std::uint32_t>(table.data() + blk_start + 4U, blk_size);
    }

    REQUIRE(static_cast<std::size_t>(pe_off) + reloc_rva + table.size() <= xex_bytes.size());
    std::memcpy(pe_u8 + reloc_rva, table.data(), table.size());
    StoreLittleEndian<std::uint32_t>(pe_u8 + k_opt_off + 96U + (5U * 8U) + 0U, reloc_rva);
    StoreLittleEndian<std::uint32_t>(pe_u8 + k_opt_off + 96U + (5U * 8U) + 4U,
                                     static_cast<std::uint32_t>(table.size()));
  };

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());
  ExportResolver resolver;
  resolver.RegisterDefaultPhase1Metadata();
  ModuleManager mgr(&memory, &resolver);
  XexKeyRing keys;

  constexpr std::uint32_t k_shared_base = 0x84000000U;
  constexpr std::uint32_t k_dll_size = 0x6000U;

  // 1. Load DLL A at preferred base 0x84000000 (stays at 0x84000000).
  SyntheticXexOptions opts_a{};
  opts_a.base_address = k_shared_base;
  opts_a.image_size = k_dll_size;
  opts_a.module_flags = Xex2ModuleFlags::kDllModule | Xex2ModuleFlags::kExportsToTitle;
  opts_a.original_pe_name = "dll_a.dll";
  opts_a.exports = {
      SyntheticExportSpec{.ordinal = 1U, .name = "DllAFunc", .fn_rva = 0x1000U},
      SyntheticExportSpec{.ordinal = 2U, .name = "DllAVar", .fn_rva = 0x3000U},
  };
  const auto built_a = BuildSyntheticXex2(opts_a);
  XexLoadResult res_a{};
  XexModule* mod_a = mgr.LoadModuleFromBuffer("dll_a.xex", built_a.xex_bytes, keys, &res_a);
  REQUIRE(mod_a != nullptr);
  REQUIRE(res_a.ok());
  REQUIRE(mod_a->base_address() == k_shared_base);

  // Snapshot DLL A's guest image so we can verify zero corruption across subsequent loads/failures.
  std::vector<std::byte> mod_a_snapshot(k_dll_size);
  memory.CopyFromGuest(mod_a_snapshot.data(), k_shared_base, k_dll_size);

  // 2. Build DLL B sharing the IDENTICAL preferred base 0x84000000, exercising:
  //    - HIGH (lis r5, hi), LOW (ori r5, r5, lo), HIGHADJ (lis r6 + lwz -0x8000 / +0x3040),
  //      HIGHLOW (32-bit pointer in .data, .pdata[0], [fn-8] handler, TLS DataDirectory[9]),
  //      and ABSOLUTE padding.
  //    - Also leaves .pdata[1], .pdata[2], and TLS EndAddressOfRawData/callback[0] NOT in .reloc
  //      so both .reloc-covered AND un-relocated metadata paths are verified with 0 double-relocs!
  SyntheticXexOptions opts_b{};
  opts_b.base_address = k_shared_base;
  opts_b.image_size = k_dll_size;
  opts_b.module_flags = Xex2ModuleFlags::kDllModule | Xex2ModuleFlags::kExportsToTitle;
  opts_b.original_pe_name = "dll_b.dll";
  opts_b.exports = {
      SyntheticExportSpec{.ordinal = 1U, .name = "DllBFunc", .fn_rva = 0x1000U},
      SyntheticExportSpec{.ordinal = 2U, .name = "DllBHelper", .fn_rva = 0x1060U},
  };
  opts_b.imports = {
      SyntheticImportSpec{.library = "dll_a.xex",
                          .ordinal = 1U,
                          .is_variable = false,
                          .out_table_va = 0U,
                          .out_thunk_va = 0U},
      SyntheticImportSpec{.library = "dll_a.xex",
                          .ordinal = 2U,
                          .is_variable = true,
                          .out_table_va = 0U,
                          .out_thunk_va = 0U},
      SyntheticImportSpec{.library = "xboxkrnl.exe",
                          .ordinal = 0x0003U,
                          .is_variable = false,
                          .out_table_va = 0U,
                          .out_thunk_va = 0U},
  };
  auto built_b = BuildSyntheticXex2(opts_b);
  {
    const auto pe_off = xello::base::LoadBigEndian<std::uint32_t>(built_b.xex_bytes.data() + 0x08U);
    auto* pe_u8 = reinterpret_cast<std::uint8_t*>(built_b.xex_bytes.data() + pe_off);
    constexpr std::size_t k_opt_off = 0x80U + 24U;

    // Code instructions in .text (RVA 0x1000+):
    //   0x1000: lis r5, 0x8400       (HIGH at 0x1002)
    //   0x1004: ori r5, r5, 0x3010   (LOW at 0x1006)
    //   0x1008: lis r6, 0x8400       (HIGHADJ at 0x100A, paired lo = +0x3040)
    //   0x100C: lwz r7, 0x3040(r6)   (LOW at 0x100E)
    //   0x1010: lis r8, 0x8401       (HIGHADJ at 0x1012, paired lo = -0x8000 -> 0x84008000)
    //   0x1014: lwz r9, -0x8000(r8)  (LOW at 0x1016)
    StoreBigEndian<std::uint32_t>(pe_u8 + 0x1000U, 0x3CA08400U);
    StoreBigEndian<std::uint32_t>(pe_u8 + 0x1004U, 0x60A53010U);
    StoreBigEndian<std::uint32_t>(pe_u8 + 0x1008U, 0x3CC08400U);
    StoreBigEndian<std::uint32_t>(pe_u8 + 0x100CU, 0x80E63040U);
    StoreBigEndian<std::uint32_t>(pe_u8 + 0x1010U, 0x3D008401U);
    StoreBigEndian<std::uint32_t>(pe_u8 + 0x1014U, 0x81288000U);

    // Inline SEH handler metadata preceding .pdata[1] (fn at RVA 0x1020 -> [0x1018], [0x101C]).
    StoreBigEndian<std::uint32_t>(pe_u8 + 0x1018U, k_shared_base + 0x1060U);  // handler VA
    StoreBigEndian<std::uint32_t>(pe_u8 + 0x101CU, 0xD11B5E42U);              // non-ptr magic tag

    // Global 32-bit pointer in .data at RVA 0x3020 -> 0x84003080.
    StoreBigEndian<std::uint32_t>(pe_u8 + 0x3020U, k_shared_base + 0x3080U);

    // PE32 DataDirectory[9] IMAGE_TLS_DIRECTORY32 at RVA 0x2800 + callback table at RVA 0x2840.
    constexpr std::uint32_t k_tls_dir_rva = 0x2800U;
    constexpr std::uint32_t k_tls_idx_rva = 0x2820U;
    constexpr std::uint32_t k_tls_cbs_rva = 0x2840U;
    StoreLittleEndian<std::uint32_t>(pe_u8 + k_opt_off + 96U + (9U * 8U) + 0U, k_tls_dir_rva);
    StoreLittleEndian<std::uint32_t>(pe_u8 + k_opt_off + 96U + (9U * 8U) + 4U, 24U);
    StoreBigEndian<std::uint32_t>(pe_u8 + k_tls_dir_rva + 0x00U, k_shared_base + 0x3000U);
    StoreBigEndian<std::uint32_t>(pe_u8 + k_tls_dir_rva + 0x04U, k_shared_base + 0x3008U);
    StoreBigEndian<std::uint32_t>(pe_u8 + k_tls_dir_rva + 0x08U, k_shared_base + k_tls_idx_rva);
    StoreBigEndian<std::uint32_t>(pe_u8 + k_tls_dir_rva + 0x0CU, k_shared_base + k_tls_cbs_rva);
    StoreBigEndian<std::uint32_t>(pe_u8 + k_tls_dir_rva + 0x10U, 0x18U);  // SizeOfZeroFill
    StoreBigEndian<std::uint32_t>(pe_u8 + k_tls_cbs_rva + 0x00U, k_shared_base + 0x1060U);
    StoreBigEndian<std::uint32_t>(pe_u8 + k_tls_cbs_rva + 0x04U, 0U);

    const std::array<RelocFixup, 12> fixups = {{
        {.type = 0U, .rva = 0x1000U, .highadj_lo = 0},                              // ABSOLUTE
        {.type = 1U, .rva = 0x1002U, .highadj_lo = 0},                              // HIGH
        {.type = 2U, .rva = 0x1006U, .highadj_lo = 0},                              // LOW
        {.type = 4U, .rva = 0x100AU, .highadj_lo = 0x3040},                         // HIGHADJ (+)
        {.type = 2U, .rva = 0x100EU, .highadj_lo = 0},                              // LOW
        {.type = 4U, .rva = 0x1012U, .highadj_lo = static_cast<int16_t>(-0x8000)},  // HIGHADJ (-)
        {.type = 2U, .rva = 0x1016U, .highadj_lo = 0},                              // LOW
        {.type = 3U, .rva = 0x1018U, .highadj_lo = 0},  // HIGHLOW [fn-8]
        {.type = 3U, .rva = 0x2800U, .highadj_lo = 0},  // HIGHLOW StartRaw
        {.type = 3U, .rva = 0x2808U, .highadj_lo = 0},  // HIGHLOW AddrOfIdx
        {.type = 3U, .rva = 0x3020U, .highadj_lo = 0},  // HIGHLOW .data ptr
        {.type = 3U, .rva = 0x4000U, .highadj_lo = 0},  // HIGHLOW .pdata[0]
    }};
    write_reloc_dir(built_b.xex_bytes, 0x5000U, fixups, /*set_stripped_flag=*/false);
  }

  XexLoadResult res_b{};
  XexModule* mod_b = mgr.LoadModuleFromBuffer("dll_b.xex", built_b.xex_bytes, keys, &res_b);
  INFO(res_b.error_detail);
  REQUIRE(mod_b != nullptr);
  REQUIRE(res_b.ok());
  REQUIRE(mod_b->is_loaded());

  const std::uint32_t base_b = mod_b->base_address();
  CHECK(base_b != k_shared_base);
  CHECK((base_b & 0xFFFFU) == 0U);  // 64 KiB aligned
  CHECK((base_b + mod_b->mapped_size() <= k_shared_base || base_b >= k_shared_base + k_dll_size));
  const std::uint32_t delta = base_b - k_shared_base;
  const auto base_b_hi = static_cast<std::uint16_t>(base_b >> 16U);

  // Verify relocated PPC code immediates & .data pointer in guest RAM.
  CHECK(memory.Read<std::uint32_t>(base_b + 0x1000U) == (0x3CA00000U | base_b_hi));
  CHECK(memory.Read<std::uint32_t>(base_b + 0x1004U) == 0x60A53010U);
  CHECK(memory.Read<std::uint32_t>(base_b + 0x1008U) == (0x3CC00000U | base_b_hi));
  CHECK(memory.Read<std::uint32_t>(base_b + 0x100CU) == 0x80E63040U);
  // HIGHADJ on -0x8000: (base_b + 0x8000) -> hi = base_b_hi + 1, lo = 0x8000 (-32768).
  CHECK(memory.Read<std::uint32_t>(base_b + 0x1010U) ==
        (0x3D000000U | static_cast<std::uint16_t>(base_b_hi + 1U)));
  CHECK(memory.Read<std::uint32_t>(base_b + 0x1014U) == 0x81288000U);
  CHECK(memory.Read<std::uint32_t>(base_b + 0x3020U) == base_b + 0x3080U);

  // Verify coherent metadata relocation (with ZERO double-relocation!).
  CHECK(mod_b->headers().original_base_address == k_shared_base);
  CHECK(mod_b->entry_point() == base_b + 0x1000U);
  REQUIRE(mod_b->pdata_functions().size() == 3U);
  CHECK(mod_b->pdata_functions()[0].begin_address == base_b + 0x1000U);
  CHECK(mod_b->pdata_functions()[0].end_address == base_b + 0x1020U);
  CHECK(mod_b->pdata_functions()[1].begin_address == base_b + 0x1020U);
  CHECK(mod_b->pdata_functions()[2].begin_address == base_b + 0x1060U);
  CHECK(memory.Read<std::uint32_t>(base_b + 0x1018U) == base_b + 0x1060U);  // relocated once!
  CHECK(memory.Read<std::uint32_t>(base_b + 0x101CU) == 0xD11B5E42U);       // magic preserved!

  REQUIRE(mod_b->FindExportByOrdinal(1U) != nullptr);
  CHECK(mod_b->FindExportByOrdinal(1U)->guest_address == base_b + 0x1000U);
  REQUIRE(mod_b->FindExportByName("DllBHelper") != nullptr);
  CHECK(mod_b->FindExportByName("DllBHelper")->guest_address == base_b + 0x1060U);
  REQUIRE(resolver.FindExport("dll_b.xex", 1U) != nullptr);
  CHECK(resolver.FindExport("dll_b.xex", 1U)->guest_address == base_b + 0x1000U);

  // Verify XEX2 tls_info and PE DataDirectory[9] pointers all relocated cleanly without doubling.
  REQUIRE(mod_b->headers().tls_info.has_value());
  CHECK(mod_b->headers().tls_info.value().raw_data_address == base_b + 0x3000U);
  CHECK(mod_b->tls_index_guest_addr() == base_b + 0x2820U);
  REQUIRE(mod_b->tls_callbacks().size() == 1U);
  CHECK(mod_b->tls_callbacks()[0] == base_b + 0x1060U);
  CHECK(memory.Read<std::uint32_t>(base_b + 0x2800U) == base_b + 0x3000U);
  CHECK(memory.Read<std::uint32_t>(base_b + 0x2804U) == base_b + 0x3008U);
  CHECK(memory.Read<std::uint32_t>(base_b + 0x2808U) == base_b + 0x2820U);
  CHECK(memory.Read<std::uint32_t>(base_b + 0x280CU) == base_b + 0x2840U);

  // Verify imports relocated & patched at DLL B's relocated thunks/IAT slots!
  const ImportResolutionReport imp_rep = mgr.ResolveImports(*mod_b, nullptr, &keys);
  CHECK(imp_rep.total_imports == 3U);
  CHECK(imp_rep.resolved_guest_dll == 2U);
  CHECK(imp_rep.resolved_hle == 1U);
  CHECK(imp_rep.unresolved == 0U);
  for (const auto& imp : mod_b->imports()) {
    CHECK(mod_b->ContainsGuestAddress(imp.table_guest_addr));
    if (!imp.is_variable) {
      CHECK(mod_b->ContainsGuestAddress(imp.thunk_guest_addr));
    }
    if (imp.library_name == "dll_a.xex" && imp.ordinal == 1U) {
      CHECK(memory.Read<std::uint32_t>(imp.table_guest_addr) == k_shared_base + 0x1000U);
    } else if (imp.library_name == "dll_a.xex" && imp.ordinal == 2U) {
      CHECK(memory.Read<std::uint32_t>(imp.table_guest_addr) == k_shared_base + 0x3000U);
    }
  }
  (void)delta;

  // 3. Verify HIGHADJ +0x8000 sign-extension carry across non-64-KiB delta (low16 = +0x4000):
  //    Occupy 0x8402C000, then load DLL C with preferred_base = 0x8402C000 -> relocates to a
  //    64 KiB-aligned base (0x84040000, delta = +0x14000).
  REQUIRE(memory.AllocateAt(0x8402C000U, 0x4000U, xello::memory::PageAccess::kReadWrite));
  {
    SyntheticXexOptions opts_c{};
    opts_c.base_address = 0x8402C000U;
    opts_c.image_size = 0xD000U;
    opts_c.module_flags = Xex2ModuleFlags::kDllModule | Xex2ModuleFlags::kExportsToTitle;
    opts_c.original_pe_name = "dll_c.dll";
    auto built_c = BuildSyntheticXex2(opts_c);
    const auto pe_off = xello::base::LoadBigEndian<std::uint32_t>(built_c.xex_bytes.data() + 0x08U);
    auto* pe_u8 = reinterpret_cast<std::uint8_t*>(built_c.xex_bytes.data() + pe_off);

    // Pair 1 (positive -> negative carry): target RVA 0xB000 -> orig VA 0x84037000
    //   orig_hi = 0x8403, lo = +0x7000. With delta low16 = +0x4000 -> new VA = base_c + 0xB000
    //   new_hi MUST round up to (base_c >> 16) + 1, new_lo = 0xB000 (-0x5000)!
    StoreBigEndian<std::uint32_t>(pe_u8 + 0x1000U, 0x3C608403U);  // lis r3, 0x8403
    StoreBigEndian<std::uint32_t>(pe_u8 + 0x1004U, 0x80837000U);  // lwz r4, +0x7000(r3)

    // Pair 2 (negative -> positive): target RVA 0x1000 -> orig VA 0x8402D000
    //   orig_hi = 0x8403, lo = -0x3000 (0xD000). With delta low16 = +0x4000 -> new VA = base_c +
    //   0x1000 new_hi MUST equal (base_c >> 16), new_lo = +0x1000!
    StoreBigEndian<std::uint32_t>(pe_u8 + 0x1008U, 0x3CA08403U);  // lis r5, 0x8403
    StoreBigEndian<std::uint32_t>(pe_u8 + 0x100CU, 0x80C5D000U);  // lwz r6, -0x3000(r5)

    const std::array<RelocFixup, 4> fixups_c = {{
        {.type = 4U, .rva = 0x1002U, .highadj_lo = 0x7000},
        {.type = 2U, .rva = 0x1006U, .highadj_lo = 0},
        {.type = 4U, .rva = 0x100AU, .highadj_lo = static_cast<std::int16_t>(-0x3000)},
        {.type = 2U, .rva = 0x100EU, .highadj_lo = 0},
    }};
    write_reloc_dir(built_c.xex_bytes, 0x5000U, fixups_c, /*set_stripped_flag=*/false);

    XexLoadResult res_c{};
    XexModule* mod_c = mgr.LoadModuleFromBuffer("dll_c.xex", built_c.xex_bytes, keys, &res_c);
    INFO(res_c.error_detail);
    REQUIRE(mod_c != nullptr);
    REQUIRE(res_c.ok());
    const std::uint32_t base_c = mod_c->base_address();
    REQUIRE((base_c & 0xFFFFU) == 0U);
    REQUIRE(((base_c - 0x8402C000U) & 0xFFFFU) == 0x4000U);

    // Verify PPC effective addresses reconstructed from relocated lis + lwz pairs!
    const auto hi1 =
        static_cast<std::uint32_t>(memory.Read<std::uint32_t>(base_c + 0x1000U) & 0xFFFFU);
    const auto lo1 =
        static_cast<std::int16_t>(memory.Read<std::uint32_t>(base_c + 0x1004U) & 0xFFFFU);
    CHECK(hi1 == (base_c >> 16U) + 1U);
    CHECK(lo1 == static_cast<std::int16_t>(-0x5000));
    CHECK(static_cast<std::uint32_t>((hi1 << 16U) + static_cast<std::int32_t>(lo1)) ==
          base_c + 0xB000U);

    const auto hi2 =
        static_cast<std::uint32_t>(memory.Read<std::uint32_t>(base_c + 0x1008U) & 0xFFFFU);
    const auto lo2 =
        static_cast<std::int16_t>(memory.Read<std::uint32_t>(base_c + 0x100CU) & 0xFFFFU);
    CHECK(hi2 == (base_c >> 16U));
    CHECK(lo2 == static_cast<std::int16_t>(0x1000));
    CHECK(static_cast<std::uint32_t>((hi2 << 16U) + static_cast<std::int32_t>(lo2)) ==
          base_c + 0x1000U);
  }
  REQUIRE(memory.Deallocate(0x8402C000U));

  // 4. Stripped-.reloc collision guards:
  //    (a) DataDirectory[5].size == 0 colliding at 0x84000000 -> clean failure, 0 corruption/leak.
  //    (b) IMAGE_FILE_RELOCS_STRIPPED (0x0001) set even with non-zero DataDirectory[5] -> failure.
  //    (c) Malformed .reloc (unsupported reloc type) -> failure + allocated pages rolled back!
  const std::size_t modules_before_failures = mgr.modules().size();
  const std::uint32_t title_pages_before = memory.title_heap().AllocatedPageCount();
  {
    SyntheticXexOptions stripped_opts = opts_a;
    stripped_opts.original_pe_name = "stripped_a.dll";
    stripped_opts.exports = {
        SyntheticExportSpec{.ordinal = 9U, .name = "StrippedExport", .fn_rva = 0x1000U},
    };
    const auto stripped_dir = BuildSyntheticXex2(stripped_opts);
    XexLoadResult fail_res{};
    CHECK(mgr.LoadModuleFromBuffer("stripped_dir.xex", stripped_dir.xex_bytes, keys, &fail_res) ==
          nullptr);
    CHECK(fail_res.status == XexLoadStatus::kMemoryAllocationFailed);
    CHECK_FALSE(fail_res.image_loaded);
    CHECK(mgr.FindModule("stripped_dir.xex") == nullptr);
    CHECK(resolver.FindExport("stripped_dir.xex", 9U) == nullptr);

    auto stripped_flag = BuildSyntheticXex2(stripped_opts);
    const std::array<RelocFixup, 1> dummy_fixup = {{{.type = 3U, .rva = 0x3020U, .highadj_lo = 0}}};
    write_reloc_dir(stripped_flag.xex_bytes, 0x5000U, dummy_fixup, /*set_stripped_flag=*/true);
    fail_res = XexLoadResult{};
    CHECK(mgr.LoadModuleFromBuffer("stripped_flag.xex", stripped_flag.xex_bytes, keys, &fail_res) ==
          nullptr);
    CHECK(fail_res.status == XexLoadStatus::kMemoryAllocationFailed);
    CHECK_FALSE(fail_res.image_loaded);
    CHECK(mgr.FindModule("stripped_flag.xex") == nullptr);

    auto bad_reloc = BuildSyntheticXex2(stripped_opts);
    const std::array<RelocFixup, 1> bad_fixup = {{{.type = 9U, .rva = 0x1000U, .highadj_lo = 0}}};
    write_reloc_dir(bad_reloc.xex_bytes, 0x5000U, bad_fixup, /*set_stripped_flag=*/false);
    fail_res = XexLoadResult{};
    CHECK(mgr.LoadModuleFromBuffer("bad_reloc.xex", bad_reloc.xex_bytes, keys, &fail_res) ==
          nullptr);
    CHECK(fail_res.status == XexLoadStatus::kInvalidPeImage);
    CHECK_FALSE(fail_res.image_loaded);
    CHECK(mgr.FindModule("bad_reloc.xex") == nullptr);
  }
  CHECK(mgr.modules().size() == modules_before_failures);
  CHECK(memory.title_heap().AllocatedPageCount() == title_pages_before);

  // Confirm Module A at 0x84000000 was NOT corrupted by any relocation or failed collision!
  std::vector<std::byte> mod_a_after(k_dll_size);
  memory.CopyFromGuest(mod_a_after.data(), k_shared_base, k_dll_size);
  CHECK(mod_a_after == mod_a_snapshot);

  mgr.UnloadAll();
  CHECK(mgr.modules().empty());
  memory.Shutdown();
}
