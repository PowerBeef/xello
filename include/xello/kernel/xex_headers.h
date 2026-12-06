// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/base/endian.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xello::kernel {

inline constexpr std::uint32_t kXex2Magic = 0x58455832U;  // "XEX2"

enum class Xex2ModuleFlags : std::uint32_t {
  kNone = 0x00000000U,
  kTitle = 0x00000001U,
  kExportsToTitle = 0x00000002U,
  kSystemDebugger = 0x00000004U,
  kDllModule = 0x00000008U,
  kModulePatch = 0x00000010U,
  kFullPatch = 0x00000020U,
  kDeltaPatch = 0x00000040U,
  kUserMode = 0x00000080U,
};

[[nodiscard]] constexpr Xex2ModuleFlags operator|(Xex2ModuleFlags lhs,
                                                  Xex2ModuleFlags rhs) noexcept {
  return static_cast<Xex2ModuleFlags>(static_cast<std::uint32_t>(lhs) |
                                      static_cast<std::uint32_t>(rhs));
}

[[nodiscard]] constexpr Xex2ModuleFlags operator&(Xex2ModuleFlags lhs,
                                                  Xex2ModuleFlags rhs) noexcept {
  return static_cast<Xex2ModuleFlags>(static_cast<std::uint32_t>(lhs) &
                                      static_cast<std::uint32_t>(rhs));
}

[[nodiscard]] constexpr bool HasModuleFlag(Xex2ModuleFlags flags, Xex2ModuleFlags flag) noexcept {
  return (static_cast<std::uint32_t>(flags) & static_cast<std::uint32_t>(flag)) != 0U;
}

enum class Xex2ImageFlags : std::uint32_t {
  kNone = 0x00000000U,
  kManufacturingUtility = 0x00000002U,
  kManufacturingSupportTools = 0x00000004U,
  kXgd2MediaOnly = 0x00000008U,
  kCardeaKey = 0x00000100U,
  kXeikaKey = 0x00000200U,
  kTitleUserMode = 0x00000400U,
  kSystemUserMode = 0x00000800U,
  kOrange0 = 0x00001000U,
  kOrange1 = 0x00002000U,
  kOrange2 = 0x00004000U,
  kIptvSignupApplication = 0x00010000U,
  kIptvTitleApplication = 0x00020000U,
  kKeyvaultPrivilegesRequired = 0x04000000U,
  kOnlineActivationRequired = 0x08000000U,
  kPageSize4KB = 0x10000000U,
  kNoGameRegion = 0x20000000U,
  kRevocationCheckOptional = 0x40000000U,
  kRevocationCheckRequired = 0x80000000U,
};

[[nodiscard]] constexpr bool HasImageFlag(std::uint32_t flags, Xex2ImageFlags flag) noexcept {
  return (flags & static_cast<std::uint32_t>(flag)) != 0U;
}

enum class Xex2OptHeaderKey : std::uint32_t {
  kResourceInfo = 0x000002FFU,
  kBaseFileFormat = 0x000003FFU,
  kDeltaPatchDescriptor = 0x000005FFU,
  kBoundingPath = 0x000080FFU,
  kDeviceId = 0x00008105U,
  kOriginalBaseAddress = 0x00010001U,
  kEntryPoint = 0x00010100U,
  kImageBaseAddress = 0x00010201U,
  kImportLibraries = 0x000103FFU,
  kChecksumTimestamp = 0x00018002U,
  kEnabledForCallcap = 0x00018102U,
  kEnabledForFastcap = 0x00018200U,
  kOriginalPeName = 0x000183FFU,
  kStaticLibraries = 0x000200FFU,
  kTlsInfo = 0x00020104U,
  kDefaultStackSize = 0x00020200U,
  kDefaultFilesystemCacheSize = 0x00020301U,
  kDefaultHeapSize = 0x00020401U,
  kPageHeapSizeAndFlags = 0x00028002U,
  kSystemFlags = 0x00030000U,
  kExecutionInfo = 0x00040006U,
  kTitleWorkspaceSize = 0x00040201U,
  kGameRatings = 0x00040310U,
  kLanKey = 0x00040404U,
  kXbox360Logo = 0x000405FFU,
  kMultidiscMediaIds = 0x000406FFU,
  kAlternateTitleIds = 0x000407FFU,
  kAdditionalTitleMemory = 0x00040801U,
  kExportsByName = 0x00E10402U,
};

enum class Xex2EncryptionType : std::uint16_t {
  kNotEncrypted = 0U,
  kNormalEncrypted = 1U,
};

enum class Xex2CompressionType : std::uint16_t {
  kNone = 0U,
  kBasicCompression = 1U,
  kNormalCompression = 2U,
  kDeltaCompression = 3U,
};

enum class Xex2PageInfo : std::uint8_t {
  kUnknown = 0U,
  kData = 1U,
  kReadOnlyData = 2U,
  kCode = 3U,
};

enum class XexLoadStatus : std::uint8_t {
  kSuccess = 0U,
  kInvalidMagic,
  kTruncatedHeader,
  kInvalidOptionalHeader,
  kUnsupportedCompression,
  kUnsupportedEncryption,
  kMissingRetailKey,
  kInvalidKey,
  kDecryptionFailed,
  kDecompressionFailed,
  kInvalidPeImage,
  kMemoryAllocationFailed,
  kIoError,
};

[[nodiscard]] constexpr std::string_view ToString(Xex2EncryptionType type) noexcept {
  switch (type) {
    case Xex2EncryptionType::kNotEncrypted:
      return "none";
    case Xex2EncryptionType::kNormalEncrypted:
      return "aes128_cbc";
  }
  return "unknown";
}

[[nodiscard]] constexpr std::string_view ToString(Xex2CompressionType type) noexcept {
  switch (type) {
    case Xex2CompressionType::kNone:
      return "raw";
    case Xex2CompressionType::kBasicCompression:
      return "basic";
    case Xex2CompressionType::kNormalCompression:
      return "lzx";
    case Xex2CompressionType::kDeltaCompression:
      return "delta";
  }
  return "unknown";
}

[[nodiscard]] constexpr std::string_view ToString(XexLoadStatus status) noexcept {
  switch (status) {
    case XexLoadStatus::kSuccess:
      return "ok";
    case XexLoadStatus::kInvalidMagic:
      return "invalid_magic";
    case XexLoadStatus::kTruncatedHeader:
      return "truncated_header";
    case XexLoadStatus::kInvalidOptionalHeader:
      return "invalid_optional_header";
    case XexLoadStatus::kUnsupportedCompression:
      return "unsupported_compression";
    case XexLoadStatus::kUnsupportedEncryption:
      return "unsupported_encryption";
    case XexLoadStatus::kMissingRetailKey:
      return "missing_retail_key";
    case XexLoadStatus::kInvalidKey:
      return "invalid_key";
    case XexLoadStatus::kDecryptionFailed:
      return "decryption_failed";
    case XexLoadStatus::kDecompressionFailed:
      return "decompression_failed";
    case XexLoadStatus::kInvalidPeImage:
      return "invalid_pe_image";
    case XexLoadStatus::kMemoryAllocationFailed:
      return "memory_allocation_failed";
    case XexLoadStatus::kIoError:
      return "io_error";
  }
  return "unknown";
}

// ============================================================================
// Big-Endian Wire Structures (Matching Xbox 360 XEX2 Specification)
// ============================================================================

struct Xex2RawHeader {
  xello::base::be<std::uint32_t> magic;
  xello::base::be<std::uint32_t> module_flags;
  xello::base::be<std::uint32_t> pe_data_offset;
  xello::base::be<std::uint32_t> reserved;
  xello::base::be<std::uint32_t> security_offset;
  xello::base::be<std::uint32_t> header_count;
};
static_assert(sizeof(Xex2RawHeader) == 24U);

struct Xex2RawOptHeader {
  xello::base::be<std::uint32_t> key;
  xello::base::be<std::uint32_t> value;
};
static_assert(sizeof(Xex2RawOptHeader) == 8U);

struct Xex2RawPageDescriptor {
  xello::base::be<std::uint32_t> value;  // [31:4] = page count, [3:0] = Xex2PageInfo
  std::uint8_t data_digest[20];
};
static_assert(sizeof(Xex2RawPageDescriptor) == 24U);

struct Xex2RawSecurityInfo {
  xello::base::be<std::uint32_t> header_size;
  xello::base::be<std::uint32_t> image_size;
  std::uint8_t rsa_signature[256];
  xello::base::be<std::uint32_t> unknown_108;
  xello::base::be<std::uint32_t> image_flags;
  xello::base::be<std::uint32_t> load_address;
  std::uint8_t section_digest[20];
  xello::base::be<std::uint32_t> import_table_count;
  std::uint8_t import_table_digest[20];
  std::uint8_t xgd2_media_id[16];
  std::uint8_t aes_key[16];
  xello::base::be<std::uint32_t> export_table;
  std::uint8_t header_digest[20];
  xello::base::be<std::uint32_t> region;
  xello::base::be<std::uint32_t> allowed_media_types;
  xello::base::be<std::uint32_t> page_descriptor_count;
};
static_assert(sizeof(Xex2RawSecurityInfo) == 0x184U);
static_assert(offsetof(Xex2RawSecurityInfo, load_address) == 0x110U);
static_assert(offsetof(Xex2RawSecurityInfo, aes_key) == 0x150U);
static_assert(offsetof(Xex2RawSecurityInfo, export_table) == 0x160U);
static_assert(offsetof(Xex2RawSecurityInfo, page_descriptor_count) == 0x180U);

struct Xex2RawBasicCompressionBlock {
  xello::base::be<std::uint32_t> data_size;
  xello::base::be<std::uint32_t> zero_size;
};
static_assert(sizeof(Xex2RawBasicCompressionBlock) == 8U);

struct Xex2RawNormalCompressionInfo {
  xello::base::be<std::uint32_t> window_size;
  xello::base::be<std::uint32_t> first_block_size;
  std::uint8_t first_block_hash[20];
};
static_assert(sizeof(Xex2RawNormalCompressionInfo) == 28U);

struct Xex2RawExecutionInfo {
  xello::base::be<std::uint32_t> media_id;
  xello::base::be<std::uint32_t> version;
  xello::base::be<std::uint32_t> base_version;
  xello::base::be<std::uint32_t> title_id;
  std::uint8_t platform;
  std::uint8_t executable_type;
  std::uint8_t disc_number;
  std::uint8_t disc_count;
  xello::base::be<std::uint32_t> savegame_id;
};
static_assert(sizeof(Xex2RawExecutionInfo) == 24U);

struct Xex2RawTlsInfo {
  xello::base::be<std::uint32_t> slot_count;
  xello::base::be<std::uint32_t> raw_data_address;
  xello::base::be<std::uint32_t> data_size;
  xello::base::be<std::uint32_t> raw_data_size;
};
static_assert(sizeof(Xex2RawTlsInfo) == 16U);

struct Xex2RawStaticLibrary {
  char name[8];
  xello::base::be<std::uint16_t> version_major;
  xello::base::be<std::uint16_t> version_minor;
  xello::base::be<std::uint16_t> version_build;
  xello::base::be<std::uint16_t> approval_and_qfe;
};
static_assert(sizeof(Xex2RawStaticLibrary) == 16U);

struct Xex2RawResourceEntry {
  char name[8];
  xello::base::be<std::uint32_t> address;
  xello::base::be<std::uint32_t> size;
};
static_assert(sizeof(Xex2RawResourceEntry) == 16U);

struct Xex2RawPeExportTable {
  xello::base::be<std::uint32_t> address;
  xello::base::be<std::uint32_t> size;
};
static_assert(sizeof(Xex2RawPeExportTable) == 8U);

struct Xex2RawDeltaPatchDescriptor {
  xello::base::be<std::uint32_t> size;
  xello::base::be<std::uint32_t> target_version_value;
  xello::base::be<std::uint32_t> source_version_value;
  std::uint8_t digest_source[20];
  std::uint8_t image_key_source[16];
  xello::base::be<std::uint32_t> size_of_target_headers;
  xello::base::be<std::uint32_t> delta_headers_source_offset;
  xello::base::be<std::uint32_t> delta_headers_source_size;
  xello::base::be<std::uint32_t> delta_headers_target_offset;
  xello::base::be<std::uint32_t> delta_image_source_offset;
  xello::base::be<std::uint32_t> delta_image_source_size;
  xello::base::be<std::uint32_t> delta_image_target_offset;
};
static_assert(sizeof(Xex2RawDeltaPatchDescriptor) == 0x4CU);

struct Xex2RawDeltaPatchChunk {
  xello::base::be<std::uint32_t> old_addr;
  xello::base::be<std::uint32_t> new_addr;
  xello::base::be<std::uint16_t> uncompressed_len;
  xello::base::be<std::uint16_t> compressed_len;
};
static_assert(sizeof(Xex2RawDeltaPatchChunk) == 12U);

// ============================================================================
// Parsed Host-Endian Structures
// ============================================================================

struct Xex2Version {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr std::uint32_t Major() const noexcept { return (raw >> 28U) & 0xFU; }
  [[nodiscard]] constexpr std::uint32_t Minor() const noexcept { return (raw >> 24U) & 0xFU; }
  [[nodiscard]] constexpr std::uint32_t Build() const noexcept { return (raw >> 8U) & 0xFFFFU; }
  [[nodiscard]] constexpr std::uint32_t Qfe() const noexcept { return raw & 0xFFU; }

  [[nodiscard]] std::string FormatString() const;
};

struct Xex2Header {
  std::uint32_t magic = 0U;
  Xex2ModuleFlags module_flags = Xex2ModuleFlags::kNone;
  std::uint32_t pe_data_offset = 0U;
  std::uint32_t reserved = 0U;
  std::uint32_t security_offset = 0U;
  std::uint32_t header_count = 0U;
};

struct Xex2OptHeader {
  std::uint32_t key = 0U;
  std::uint32_t value = 0U;
};

struct Xex2PageDescriptor {
  std::uint32_t page_count = 0U;
  Xex2PageInfo info = Xex2PageInfo::kUnknown;
  std::array<std::uint8_t, 20> data_digest{};
};

struct Xex2SecurityInfo {
  std::uint32_t header_size = 0U;
  std::uint32_t image_size = 0U;
  std::array<std::uint8_t, 256> rsa_signature{};
  std::uint32_t unknown_108 = 0U;
  std::uint32_t image_flags = 0U;
  std::uint32_t load_address = 0U;
  std::array<std::uint8_t, 20> section_digest{};
  std::uint32_t import_table_count = 0U;
  std::array<std::uint8_t, 20> import_table_digest{};
  std::array<std::uint8_t, 16> xgd2_media_id{};
  std::array<std::uint8_t, 16> aes_key{};
  std::uint32_t export_table = 0U;
  std::array<std::uint8_t, 20> header_digest{};
  std::uint32_t region = 0U;
  std::uint32_t allowed_media_types = 0U;
  std::vector<Xex2PageDescriptor> page_descriptors;
};

struct Xex2BasicCompressionBlock {
  std::uint32_t data_size = 0U;
  std::uint32_t zero_size = 0U;
};

struct Xex2NormalCompressionInfo {
  std::uint32_t window_size = 0U;
  std::uint32_t first_block_size = 0U;
  std::array<std::uint8_t, 20> first_block_hash{};
};

struct Xex2FileFormatInfo {
  Xex2EncryptionType encryption_type = Xex2EncryptionType::kNotEncrypted;
  Xex2CompressionType compression_type = Xex2CompressionType::kNone;
  std::vector<Xex2BasicCompressionBlock> basic_blocks;
  Xex2NormalCompressionInfo normal_info{};
};

struct Xex2ExecutionInfo {
  std::uint32_t media_id = 0U;
  Xex2Version version{};
  Xex2Version base_version{};
  std::uint32_t title_id = 0U;
  std::uint8_t platform = 0U;
  std::uint8_t executable_type = 0U;
  std::uint8_t disc_number = 0U;
  std::uint8_t disc_count = 0U;
  std::uint32_t savegame_id = 0U;
};

struct Xex2TlsInfo {
  std::uint32_t slot_count = 0U;
  std::uint32_t raw_data_address = 0U;
  std::uint32_t data_size = 0U;
  std::uint32_t raw_data_size = 0U;
};

struct Xex2ImportLibraryHeader {
  std::string name;
  std::uint32_t id = 0U;
  Xex2Version version{};
  Xex2Version version_min{};
  std::uint16_t name_index = 0U;
  std::array<std::uint8_t, 20> next_import_digest{};
  std::vector<std::uint32_t> records;
};

struct Xex2ImportLibraries {
  std::vector<std::string> string_table;
  std::vector<Xex2ImportLibraryHeader> libraries;
};

struct Xex2StaticLibrary {
  std::string name;
  std::uint16_t major = 0U;
  std::uint16_t minor = 0U;
  std::uint16_t build = 0U;
  std::uint8_t approval_type = 0U;
  std::uint16_t qfe = 0U;
};

struct Xex2ResourceEntry {
  std::string name;
  std::uint32_t address = 0U;
  std::uint32_t size = 0U;
};

struct Xex2PeExportTable {
  std::uint32_t address = 0U;
  std::uint32_t size = 0U;
};

struct Xex2DeltaPatchDescriptor {
  std::uint32_t size = 0U;
  Xex2Version target_version{};
  Xex2Version source_version{};
  std::array<std::uint8_t, 20> digest_source{};
  std::array<std::uint8_t, 16> image_key_source{};
  std::uint32_t size_of_target_headers = 0U;
  std::uint32_t delta_headers_source_offset = 0U;
  std::uint32_t delta_headers_source_size = 0U;
  std::uint32_t delta_headers_target_offset = 0U;
  std::uint32_t delta_image_source_offset = 0U;
  std::uint32_t delta_image_source_size = 0U;
  std::uint32_t delta_image_target_offset = 0U;
  std::vector<std::byte> header_patch_data;
};

struct Xex2ParsedHeaders {
  Xex2Header header{};
  Xex2SecurityInfo security_info{};
  std::vector<Xex2OptHeader> opt_headers;
  Xex2FileFormatInfo file_format{};
  std::optional<Xex2DeltaPatchDescriptor> delta_patch_descriptor;
  std::optional<Xex2ExecutionInfo> execution_info;
  std::optional<Xex2TlsInfo> tls_info;
  Xex2ImportLibraries import_libraries{};
  std::vector<Xex2StaticLibrary> static_libraries;
  std::vector<Xex2ResourceEntry> resources;
  std::optional<Xex2PeExportTable> pe_export_table;

  std::uint32_t entry_point = 0U;
  std::uint32_t image_base_address = 0U;
  std::uint32_t original_base_address = 0U;
  std::uint32_t default_stack_size = 0U;
  std::uint32_t default_heap_size = 0U;
  std::uint32_t default_fs_cache_size = 0U;
  std::uint32_t system_flags = 0U;
  std::uint32_t checksum = 0U;
  std::uint32_t timestamp = 0U;
  std::string original_pe_name;
  std::string bounding_path;
  std::string sha256_hex;

  [[nodiscard]] std::uint32_t EffectiveBaseAddress() const noexcept {
    if (image_base_address != 0U) {
      return image_base_address;
    }
    if (security_info.load_address != 0U) {
      return security_info.load_address;
    }
    return original_base_address;
  }

  [[nodiscard]] std::uint32_t EffectivePageSize() const noexcept {
    return HasImageFlag(security_info.image_flags, Xex2ImageFlags::kPageSize4KB) ? 0x1000U
                                                                                 : 0x10000U;
  }

  [[nodiscard]] std::size_t TotalImportRecordCount() const noexcept {
    std::size_t total = 0U;
    for (const auto& lib : import_libraries.libraries) {
      total += lib.records.size();
    }
    return total;
  }
};

// Parses all unencrypted XEX2 headers, security info, and optional header structures.
[[nodiscard]] XexLoadStatus ParseXex2Headers(std::span<const std::byte> data,
                                             Xex2ParsedHeaders* out_headers,
                                             std::string* out_error = nullptr);

// Computes lowercase hex SHA-256 digest of a byte span using CommonCrypto hardware acceleration.
[[nodiscard]] std::string ComputeSha256Hex(std::span<const std::byte> data);

}  // namespace xello::kernel
