// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/xex_headers.h"

#include "xello/base/bit_ops.h"
#include "xello/base/endian.h"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>

namespace xello::kernel {

namespace {

constexpr std::uint32_t max_opt_header_count = 4096U;
constexpr std::uint32_t max_page_descriptor_count = 65536U;

[[nodiscard]] bool CheckRange(std::size_t total_size, std::uint64_t offset,
                              std::uint64_t length) noexcept {
  return offset <= total_size && length <= (total_size - offset);
}

[[nodiscard]] std::string ReadFixedAscii(const char* src, std::size_t max_len) {
  std::size_t len = 0U;
  while (len < max_len && src[len] != '\0') {
    ++len;
  }
  return {src, len};
}

[[nodiscard]] std::string ReadSizePrefixedString(std::span<const std::byte> data,
                                                 std::uint32_t offset) {
  if (!CheckRange(data.size(), offset, 4U)) {
    return {};
  }
  const auto total_size = xello::base::LoadBigEndian<std::uint32_t>(data.data() + offset);
  if (total_size <= 4U || !CheckRange(data.size(), offset, total_size)) {
    return {};
  }
  const auto* chars = reinterpret_cast<const char*>(data.data() + offset + 4U);
  const auto payload_len = static_cast<std::size_t>(total_size - 4U);
  std::size_t actual_len = 0U;
  while (actual_len < payload_len && chars[actual_len] != '\0') {
    ++actual_len;
  }
  return {chars, actual_len};
}

[[nodiscard]] XexLoadStatus ParseFileFormatInfo(std::span<const std::byte> data,
                                                std::uint32_t offset, Xex2FileFormatInfo* out_info,
                                                std::string* out_error) {
  if (!CheckRange(data.size(), offset, 8U)) {
    if (out_error != nullptr) {
      *out_error = "FileFormatInfo optional header out of bounds";
    }
    return XexLoadStatus::kInvalidOptionalHeader;
  }

  const auto* base = data.data() + offset;
  const auto info_size = xello::base::LoadBigEndian<std::uint32_t>(base + 0U);
  if (info_size < 8U || !CheckRange(data.size(), offset, info_size)) {
    if (out_error != nullptr) {
      *out_error = "FileFormatInfo size out of bounds";
    }
    return XexLoadStatus::kInvalidOptionalHeader;
  }

  const auto raw_enc = xello::base::LoadBigEndian<std::uint16_t>(base + 4U);
  const auto raw_comp = xello::base::LoadBigEndian<std::uint16_t>(base + 6U);

  if (raw_enc > static_cast<std::uint16_t>(Xex2EncryptionType::kNormalEncrypted)) {
    if (out_error != nullptr) {
      *out_error = "Unsupported XEX2 encryption type";
    }
    return XexLoadStatus::kUnsupportedEncryption;
  }
  out_info->encryption_type = static_cast<Xex2EncryptionType>(raw_enc);

  if (raw_comp > static_cast<std::uint16_t>(Xex2CompressionType::kDeltaCompression)) {
    if (out_error != nullptr) {
      *out_error = "Unsupported XEX2 compression type";
    }
    return XexLoadStatus::kUnsupportedCompression;
  }
  out_info->compression_type = static_cast<Xex2CompressionType>(raw_comp);

  if (out_info->compression_type == Xex2CompressionType::kBasicCompression) {
    const auto blocks_bytes = static_cast<std::size_t>(info_size - 8U);
    if ((blocks_bytes % sizeof(Xex2RawBasicCompressionBlock)) != 0U) {
      if (out_error != nullptr) {
        *out_error = "Misaligned BasicCompression block table";
      }
      return XexLoadStatus::kInvalidOptionalHeader;
    }
    const std::size_t block_count = blocks_bytes / sizeof(Xex2RawBasicCompressionBlock);
    out_info->basic_blocks.clear();
    out_info->basic_blocks.reserve(block_count);
    for (std::size_t i = 0U; i < block_count; ++i) {
      Xex2RawBasicCompressionBlock raw_block{};
      std::memcpy(&raw_block, base + 8U + (i * sizeof(raw_block)), sizeof(raw_block));
      out_info->basic_blocks.push_back(Xex2BasicCompressionBlock{
          .data_size = raw_block.data_size.Value(),
          .zero_size = raw_block.zero_size.Value(),
      });
    }
  } else if (out_info->compression_type == Xex2CompressionType::kNormalCompression) {
    if (info_size < 8U + sizeof(Xex2RawNormalCompressionInfo)) {
      if (out_error != nullptr) {
        *out_error = "Truncated NormalCompression descriptor";
      }
      return XexLoadStatus::kInvalidOptionalHeader;
    }
    Xex2RawNormalCompressionInfo raw_norm{};
    std::memcpy(&raw_norm, base + 8U, sizeof(raw_norm));
    out_info->normal_info.window_size = raw_norm.window_size.Value();
    out_info->normal_info.first_block_size = raw_norm.first_block_size.Value();
    std::memcpy(out_info->normal_info.first_block_hash.data(), raw_norm.first_block_hash,
                out_info->normal_info.first_block_hash.size());
  } else if (out_info->compression_type == Xex2CompressionType::kDeltaCompression) {
    if (info_size >= 8U + sizeof(Xex2RawNormalCompressionInfo)) {
      Xex2RawNormalCompressionInfo raw_norm{};
      std::memcpy(&raw_norm, base + 8U, sizeof(raw_norm));
      out_info->normal_info.window_size = raw_norm.window_size.Value();
      out_info->normal_info.first_block_size = raw_norm.first_block_size.Value();
      std::memcpy(out_info->normal_info.first_block_hash.data(), raw_norm.first_block_hash,
                  out_info->normal_info.first_block_hash.size());
    } else if (info_size > 8U) {
      if (out_error != nullptr) {
        *out_error = "Truncated DeltaCompression descriptor";
      }
      return XexLoadStatus::kInvalidOptionalHeader;
    }
  }

  return XexLoadStatus::kSuccess;
}

[[nodiscard]] XexLoadStatus ParseImportLibraries(std::span<const std::byte> data,
                                                 std::uint32_t offset,
                                                 Xex2ImportLibraries* out_imports,
                                                 std::string* out_error) {
  if (!CheckRange(data.size(), offset, 12U)) {
    if (out_error != nullptr) {
      *out_error = "ImportLibraries optional header out of bounds";
    }
    return XexLoadStatus::kInvalidOptionalHeader;
  }

  const auto* base = data.data() + offset;
  const auto total_size = xello::base::LoadBigEndian<std::uint32_t>(base + 0U);
  const auto string_table_size = xello::base::LoadBigEndian<std::uint32_t>(base + 4U);
  const auto string_table_count = xello::base::LoadBigEndian<std::uint32_t>(base + 8U);

  if (total_size < 12U || !CheckRange(data.size(), offset, total_size) ||
      static_cast<std::uint64_t>(12U) + string_table_size > total_size) {
    if (out_error != nullptr) {
      *out_error = "ImportLibraries table dimensions out of bounds";
    }
    return XexLoadStatus::kInvalidOptionalHeader;
  }

  out_imports->string_table.clear();
  out_imports->string_table.reserve(string_table_count);

  const auto* str_base = reinterpret_cast<const char*>(base + 12U);
  std::size_t str_pos = 0U;
  for (std::uint32_t i = 0U; i < string_table_count && str_pos < string_table_size; ++i) {
    std::size_t len = 0U;
    while ((str_pos + len) < string_table_size && str_base[str_pos + len] != '\0') {
      ++len;
    }
    out_imports->string_table.emplace_back(str_base + str_pos, len);

    // Advance past the NUL terminator and 4-byte alignment padding.
    const std::size_t next = str_pos + len + 1U;
    str_pos = xello::base::AlignUp<std::size_t>(next, 4U);
    while (str_pos < string_table_size && str_base[str_pos] == '\0') {
      str_pos += 4U;
    }
  }

  out_imports->libraries.clear();
  std::size_t lib_pos = 12U + static_cast<std::size_t>(string_table_size);
  while (lib_pos + 0x28U <= total_size) {
    const auto* lib_ptr = base + lib_pos;
    const auto lib_size = xello::base::LoadBigEndian<std::uint32_t>(lib_ptr + 0x00U);
    if (lib_size < 0x28U || (lib_pos + lib_size) > total_size) {
      if (out_error != nullptr) {
        *out_error = "Import library entry size out of bounds";
      }
      return XexLoadStatus::kInvalidOptionalHeader;
    }

    Xex2ImportLibraryHeader lib{};
    std::memcpy(lib.next_import_digest.data(), lib_ptr + 0x04U, lib.next_import_digest.size());
    lib.id = xello::base::LoadBigEndian<std::uint32_t>(lib_ptr + 0x18U);
    lib.version.raw = xello::base::LoadBigEndian<std::uint32_t>(lib_ptr + 0x1CU);
    lib.version_min.raw = xello::base::LoadBigEndian<std::uint32_t>(lib_ptr + 0x20U);
    lib.name_index = xello::base::LoadBigEndian<std::uint16_t>(lib_ptr + 0x24U);
    const auto record_count = xello::base::LoadBigEndian<std::uint16_t>(lib_ptr + 0x26U);

    if (static_cast<std::size_t>(0x28U) + (static_cast<std::size_t>(record_count) * 4U) >
        lib_size) {
      if (out_error != nullptr) {
        *out_error = "Import library record count exceeds entry size";
      }
      return XexLoadStatus::kInvalidOptionalHeader;
    }

    if (lib.name_index < out_imports->string_table.size()) {
      lib.name = out_imports->string_table[lib.name_index];
    } else {
      lib.name = "unknown_lib_" + std::to_string(lib.name_index);
    }

    lib.records.reserve(record_count);
    for (std::uint16_t r = 0U; r < record_count; ++r) {
      lib.records.push_back(xello::base::LoadBigEndian<std::uint32_t>(
          lib_ptr + 0x28U + (static_cast<std::size_t>(r) * 4U)));
    }

    out_imports->libraries.push_back(std::move(lib));
    lib_pos += lib_size;
  }

  return XexLoadStatus::kSuccess;
}

}  // namespace

std::string Xex2Version::FormatString() const {
  char buf[40];
  std::snprintf(buf, sizeof(buf), "%u.%u.%u.%u", Major(), Minor(), Build(), Qfe());
  return {buf};
}

std::string ComputeSha256Hex(std::span<const std::byte> data) {
  CC_SHA256_CTX ctx{};
  CC_SHA256_Init(&ctx);

  // CC_SHA256_Update takes CC_LONG (uint32_t), so stream in chunks for large buffers.
  std::size_t offset = 0U;
  constexpr std::size_t chunk_max = 0x40000000U;  // 1 GiB
  while (offset < data.size()) {
    const std::size_t step = std::min<std::size_t>(chunk_max, data.size() - offset);
    CC_SHA256_Update(&ctx, data.data() + offset, static_cast<CC_LONG>(step));
    offset += step;
  }

  std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
  CC_SHA256_Final(digest.data(), &ctx);

  static constexpr char hex_digits[] = "0123456789abcdef";
  std::string hex;
  hex.resize(digest.size() * 2U);
  for (std::size_t i = 0U; i < digest.size(); ++i) {
    const auto byte_val = static_cast<unsigned>(digest[i]);
    hex[i * 2U] = hex_digits[(byte_val >> 4U) & 0xFU];
    hex[(i * 2U) + 1U] = hex_digits[byte_val & 0xFU];
  }
  return hex;
}

XexLoadStatus ParseXex2Headers(std::span<const std::byte> data, Xex2ParsedHeaders* out_headers,
                               std::string* out_error) {
  if (out_headers == nullptr) {
    if (out_error != nullptr) {
      *out_error = "Null output headers pointer";
    }
    return XexLoadStatus::kInvalidOptionalHeader;
  }
  *out_headers = Xex2ParsedHeaders{};

  if (data.size() < sizeof(Xex2RawHeader)) {
    if (out_error != nullptr) {
      *out_error = "Buffer smaller than 24-byte XEX2 header";
    }
    return XexLoadStatus::kTruncatedHeader;
  }

  Xex2RawHeader raw_header{};
  std::memcpy(&raw_header, data.data(), sizeof(raw_header));

  const std::uint32_t magic = raw_header.magic.Value();
  if (magic != kXex2Magic) {
    if (out_error != nullptr) {
      *out_error = "Invalid XEX2 magic (expected 'XEX2')";
    }
    return XexLoadStatus::kInvalidMagic;
  }

  out_headers->header.magic = magic;
  out_headers->header.module_flags = static_cast<Xex2ModuleFlags>(raw_header.module_flags.Value());
  out_headers->header.pe_data_offset = raw_header.pe_data_offset.Value();
  out_headers->header.reserved = raw_header.reserved.Value();
  out_headers->header.security_offset = raw_header.security_offset.Value();
  out_headers->header.header_count = raw_header.header_count.Value();

  if (out_headers->header.header_count > max_opt_header_count) {
    if (out_error != nullptr) {
      *out_error = "Excessive XEX2 optional header count";
    }
    return XexLoadStatus::kTruncatedHeader;
  }

  const std::uint64_t opt_table_bytes =
      static_cast<std::uint64_t>(out_headers->header.header_count) * sizeof(Xex2RawOptHeader);
  if (!CheckRange(data.size(), sizeof(Xex2RawHeader), opt_table_bytes)) {
    if (out_error != nullptr) {
      *out_error = "Optional header directory exceeds file size";
    }
    return XexLoadStatus::kTruncatedHeader;
  }

  if (out_headers->header.pe_data_offset < sizeof(Xex2RawHeader) ||
      out_headers->header.pe_data_offset > data.size()) {
    if (out_error != nullptr) {
      *out_error = "PE data offset out of bounds";
    }
    return XexLoadStatus::kTruncatedHeader;
  }

  if (!CheckRange(data.size(), out_headers->header.security_offset, sizeof(Xex2RawSecurityInfo))) {
    if (out_error != nullptr) {
      *out_error = "Security info offset out of bounds";
    }
    return XexLoadStatus::kTruncatedHeader;
  }

  // Parse Xex2SecurityInfo.
  Xex2RawSecurityInfo raw_sec{};
  std::memcpy(&raw_sec, data.data() + out_headers->header.security_offset, sizeof(raw_sec));

  auto& sec = out_headers->security_info;
  sec.header_size = raw_sec.header_size.Value();
  sec.image_size = raw_sec.image_size.Value();
  std::memcpy(sec.rsa_signature.data(), raw_sec.rsa_signature, sec.rsa_signature.size());
  sec.unknown_108 = raw_sec.unknown_108.Value();
  sec.image_flags = raw_sec.image_flags.Value();
  sec.load_address = raw_sec.load_address.Value();
  std::memcpy(sec.section_digest.data(), raw_sec.section_digest, sec.section_digest.size());
  sec.import_table_count = raw_sec.import_table_count.Value();
  std::memcpy(sec.import_table_digest.data(), raw_sec.import_table_digest,
              sec.import_table_digest.size());
  std::memcpy(sec.xgd2_media_id.data(), raw_sec.xgd2_media_id, sec.xgd2_media_id.size());
  std::memcpy(sec.aes_key.data(), raw_sec.aes_key, sec.aes_key.size());
  sec.export_table = raw_sec.export_table.Value();
  std::memcpy(sec.header_digest.data(), raw_sec.header_digest, sec.header_digest.size());
  sec.region = raw_sec.region.Value();
  sec.allowed_media_types = raw_sec.allowed_media_types.Value();

  const std::uint32_t page_desc_count = raw_sec.page_descriptor_count.Value();
  if (page_desc_count > max_page_descriptor_count) {
    if (out_error != nullptr) {
      *out_error = "Excessive security page descriptor count";
    }
    return XexLoadStatus::kTruncatedHeader;
  }
  const std::uint64_t page_desc_offset =
      static_cast<std::uint64_t>(out_headers->header.security_offset) + sizeof(Xex2RawSecurityInfo);
  const std::uint64_t page_desc_bytes =
      static_cast<std::uint64_t>(page_desc_count) * sizeof(Xex2RawPageDescriptor);
  if (!CheckRange(data.size(), page_desc_offset, page_desc_bytes)) {
    if (out_error != nullptr) {
      *out_error = "Security page descriptor table out of bounds";
    }
    return XexLoadStatus::kTruncatedHeader;
  }

  sec.page_descriptors.reserve(page_desc_count);
  for (std::uint32_t i = 0U; i < page_desc_count; ++i) {
    Xex2RawPageDescriptor raw_pd{};
    std::memcpy(&raw_pd,
                data.data() + page_desc_offset + (static_cast<std::size_t>(i) * sizeof(raw_pd)),
                sizeof(raw_pd));
    const std::uint32_t packed = raw_pd.value.Value();
    Xex2PageDescriptor pd{};
    pd.page_count = packed >> 4U;
    pd.info = static_cast<Xex2PageInfo>(packed & 0xFU);
    std::memcpy(pd.data_digest.data(), raw_pd.data_digest, pd.data_digest.size());
    sec.page_descriptors.push_back(pd);
  }

  // Parse Optional Header Directory.
  out_headers->opt_headers.reserve(out_headers->header.header_count);
  for (std::uint32_t i = 0U; i < out_headers->header.header_count; ++i) {
    Xex2RawOptHeader raw_opt{};
    std::memcpy(
        &raw_opt,
        data.data() + sizeof(Xex2RawHeader) + (static_cast<std::size_t>(i) * sizeof(raw_opt)),
        sizeof(raw_opt));
    const Xex2OptHeader opt{
        .key = raw_opt.key.Value(),
        .value = raw_opt.value.Value(),
    };
    out_headers->opt_headers.push_back(opt);

    switch (static_cast<Xex2OptHeaderKey>(opt.key)) {
      case Xex2OptHeaderKey::kBaseFileFormat: {
        const XexLoadStatus status =
            ParseFileFormatInfo(data, opt.value, &out_headers->file_format, out_error);
        if (status != XexLoadStatus::kSuccess) {
          return status;
        }
        break;
      }
      case Xex2OptHeaderKey::kDeltaPatchDescriptor: {
        if (!CheckRange(data.size(), opt.value, sizeof(Xex2RawDeltaPatchDescriptor))) {
          if (out_error != nullptr) {
            *out_error = "DeltaPatchDescriptor optional header out of bounds";
          }
          return XexLoadStatus::kInvalidOptionalHeader;
        }
        Xex2RawDeltaPatchDescriptor raw_delta{};
        std::memcpy(&raw_delta, data.data() + opt.value, sizeof(raw_delta));
        const std::uint32_t desc_size = raw_delta.size.Value();
        if (desc_size < sizeof(Xex2RawDeltaPatchDescriptor) ||
            !CheckRange(data.size(), opt.value, desc_size)) {
          if (out_error != nullptr) {
            *out_error = "DeltaPatchDescriptor size out of bounds";
          }
          return XexLoadStatus::kInvalidOptionalHeader;
        }
        Xex2DeltaPatchDescriptor desc{};
        desc.size = desc_size;
        desc.target_version = Xex2Version{raw_delta.target_version_value.Value()};
        desc.source_version = Xex2Version{raw_delta.source_version_value.Value()};
        std::memcpy(desc.digest_source.data(), raw_delta.digest_source, desc.digest_source.size());
        std::memcpy(desc.image_key_source.data(), raw_delta.image_key_source,
                    desc.image_key_source.size());
        desc.size_of_target_headers = raw_delta.size_of_target_headers.Value();
        desc.delta_headers_source_offset = raw_delta.delta_headers_source_offset.Value();
        desc.delta_headers_source_size = raw_delta.delta_headers_source_size.Value();
        desc.delta_headers_target_offset = raw_delta.delta_headers_target_offset.Value();
        desc.delta_image_source_offset = raw_delta.delta_image_source_offset.Value();
        desc.delta_image_source_size = raw_delta.delta_image_source_size.Value();
        desc.delta_image_target_offset = raw_delta.delta_image_target_offset.Value();
        const std::size_t inline_bytes =
            static_cast<std::size_t>(desc_size) - sizeof(Xex2RawDeltaPatchDescriptor);
        if (inline_bytes > 0U) {
          const auto* patch_begin = data.data() + opt.value + sizeof(Xex2RawDeltaPatchDescriptor);
          desc.header_patch_data.assign(patch_begin, patch_begin + inline_bytes);
        }
        out_headers->delta_patch_descriptor = std::move(desc);
        break;
      }
      case Xex2OptHeaderKey::kEntryPoint:
        out_headers->entry_point = opt.value;
        break;
      case Xex2OptHeaderKey::kImageBaseAddress:
        out_headers->image_base_address = opt.value;
        break;
      case Xex2OptHeaderKey::kOriginalBaseAddress:
        out_headers->original_base_address = opt.value;
        break;
      case Xex2OptHeaderKey::kDefaultStackSize:
        out_headers->default_stack_size = opt.value;
        break;
      case Xex2OptHeaderKey::kDefaultHeapSize:
        out_headers->default_heap_size = opt.value;
        break;
      case Xex2OptHeaderKey::kDefaultFilesystemCacheSize:
        out_headers->default_fs_cache_size = opt.value;
        break;
      case Xex2OptHeaderKey::kSystemFlags:
        out_headers->system_flags = opt.value;
        break;
      case Xex2OptHeaderKey::kChecksumTimestamp: {
        if (!CheckRange(data.size(), opt.value, 8U)) {
          if (out_error != nullptr) {
            *out_error = "ChecksumTimestamp optional header out of bounds";
          }
          return XexLoadStatus::kInvalidOptionalHeader;
        }
        out_headers->checksum = xello::base::LoadBigEndian<std::uint32_t>(data.data() + opt.value);
        out_headers->timestamp =
            xello::base::LoadBigEndian<std::uint32_t>(data.data() + opt.value + 4U);
        break;
      }
      case Xex2OptHeaderKey::kOriginalPeName:
        out_headers->original_pe_name = ReadSizePrefixedString(data, opt.value);
        break;
      case Xex2OptHeaderKey::kBoundingPath:
        out_headers->bounding_path = ReadSizePrefixedString(data, opt.value);
        break;
      case Xex2OptHeaderKey::kExecutionInfo: {
        if (!CheckRange(data.size(), opt.value, sizeof(Xex2RawExecutionInfo))) {
          if (out_error != nullptr) {
            *out_error = "ExecutionInfo optional header out of bounds";
          }
          return XexLoadStatus::kInvalidOptionalHeader;
        }
        Xex2RawExecutionInfo raw_exec{};
        std::memcpy(&raw_exec, data.data() + opt.value, sizeof(raw_exec));
        out_headers->execution_info = Xex2ExecutionInfo{
            .media_id = raw_exec.media_id.Value(),
            .version = Xex2Version{raw_exec.version.Value()},
            .base_version = Xex2Version{raw_exec.base_version.Value()},
            .title_id = raw_exec.title_id.Value(),
            .platform = raw_exec.platform,
            .executable_type = raw_exec.executable_type,
            .disc_number = raw_exec.disc_number,
            .disc_count = raw_exec.disc_count,
            .savegame_id = raw_exec.savegame_id.Value(),
        };
        break;
      }
      case Xex2OptHeaderKey::kTlsInfo: {
        if (!CheckRange(data.size(), opt.value, sizeof(Xex2RawTlsInfo))) {
          if (out_error != nullptr) {
            *out_error = "TlsInfo optional header out of bounds";
          }
          return XexLoadStatus::kInvalidOptionalHeader;
        }
        Xex2RawTlsInfo raw_tls{};
        std::memcpy(&raw_tls, data.data() + opt.value, sizeof(raw_tls));
        out_headers->tls_info = Xex2TlsInfo{
            .slot_count = raw_tls.slot_count.Value(),
            .raw_data_address = raw_tls.raw_data_address.Value(),
            .data_size = raw_tls.data_size.Value(),
            .raw_data_size = raw_tls.raw_data_size.Value(),
        };
        break;
      }
      case Xex2OptHeaderKey::kImportLibraries: {
        const XexLoadStatus status =
            ParseImportLibraries(data, opt.value, &out_headers->import_libraries, out_error);
        if (status != XexLoadStatus::kSuccess) {
          return status;
        }
        break;
      }
      case Xex2OptHeaderKey::kStaticLibraries: {
        if (!CheckRange(data.size(), opt.value, 4U)) {
          if (out_error != nullptr) {
            *out_error = "StaticLibraries header out of bounds";
          }
          return XexLoadStatus::kInvalidOptionalHeader;
        }
        const auto total_size = xello::base::LoadBigEndian<std::uint32_t>(data.data() + opt.value);
        if (total_size < 4U || !CheckRange(data.size(), opt.value, total_size)) {
          if (out_error != nullptr) {
            *out_error = "StaticLibraries size out of bounds";
          }
          return XexLoadStatus::kInvalidOptionalHeader;
        }
        const std::size_t count =
            static_cast<std::size_t>(total_size - 4U) / sizeof(Xex2RawStaticLibrary);
        out_headers->static_libraries.reserve(count);
        for (std::size_t s = 0U; s < count; ++s) {
          Xex2RawStaticLibrary raw_lib{};
          std::memcpy(&raw_lib, data.data() + opt.value + 4U + (s * sizeof(raw_lib)),
                      sizeof(raw_lib));
          const unsigned packed = raw_lib.approval_and_qfe.Value();
          out_headers->static_libraries.push_back(Xex2StaticLibrary{
              .name = ReadFixedAscii(raw_lib.name, sizeof(raw_lib.name)),
              .major = raw_lib.version_major.Value(),
              .minor = raw_lib.version_minor.Value(),
              .build = raw_lib.version_build.Value(),
              .approval_type = static_cast<std::uint8_t>((packed >> 13U) & 0x3U),
              .qfe = static_cast<std::uint16_t>(packed & 0x1FFFU),
          });
        }
        break;
      }
      case Xex2OptHeaderKey::kResourceInfo: {
        if (!CheckRange(data.size(), opt.value, 4U)) {
          if (out_error != nullptr) {
            *out_error = "ResourceInfo header out of bounds";
          }
          return XexLoadStatus::kInvalidOptionalHeader;
        }
        const auto total_size = xello::base::LoadBigEndian<std::uint32_t>(data.data() + opt.value);
        if (total_size < 4U || !CheckRange(data.size(), opt.value, total_size)) {
          if (out_error != nullptr) {
            *out_error = "ResourceInfo size out of bounds";
          }
          return XexLoadStatus::kInvalidOptionalHeader;
        }
        const std::size_t count =
            static_cast<std::size_t>(total_size - 4U) / sizeof(Xex2RawResourceEntry);
        out_headers->resources.reserve(count);
        for (std::size_t r = 0U; r < count; ++r) {
          Xex2RawResourceEntry raw_res{};
          std::memcpy(&raw_res, data.data() + opt.value + 4U + (r * sizeof(raw_res)),
                      sizeof(raw_res));
          out_headers->resources.push_back(Xex2ResourceEntry{
              .name = ReadFixedAscii(raw_res.name, sizeof(raw_res.name)),
              .address = raw_res.address.Value(),
              .size = raw_res.size.Value(),
          });
        }
        break;
      }
      case Xex2OptHeaderKey::kExportsByName: {
        if (!CheckRange(data.size(), opt.value, sizeof(Xex2RawPeExportTable))) {
          if (out_error != nullptr) {
            *out_error = "ExportsByName optional header out of bounds";
          }
          return XexLoadStatus::kInvalidOptionalHeader;
        }
        Xex2RawPeExportTable raw_exp{};
        std::memcpy(&raw_exp, data.data() + opt.value, sizeof(raw_exp));
        out_headers->pe_export_table = Xex2PeExportTable{
            .address = raw_exp.address.Value(),
            .size = raw_exp.size.Value(),
        };
        break;
      }
      default:
        break;
    }
  }

  out_headers->sha256_hex = ComputeSha256Hex(data);
  return XexLoadStatus::kSuccess;
}

}  // namespace xello::kernel
