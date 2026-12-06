// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/kernel/xex_headers.h"
#include "xello/memory/dirty_tracker.h"
#include "xello/memory/memory.h"
#include "xello/vfs/virtual_file_system.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xello::kernel {

using Aes128Key = std::array<std::uint8_t, 16>;

enum class XexKeyKind : std::uint8_t {
  kNone = 0U,
  kDevkit = 1U,
  kRetail = 2U,
  kCustom = 3U,
};

[[nodiscard]] constexpr std::string_view ToString(XexKeyKind kind) noexcept {
  switch (kind) {
    case XexKeyKind::kNone:
      return "none";
    case XexKeyKind::kDevkit:
      return "devkit";
    case XexKeyKind::kRetail:
      return "retail";
    case XexKeyKind::kCustom:
      return "custom";
  }
  return "none";
}

// Key ring for XEX2 AES-128-CBC session key decryption.
// Includes standard public XEX2 devkit (all zeros) and retail keys for turnkey retail disc boot
// (matching Xenia Canary & ReXGlue SDK), while supporting runtime overrides via API, CLI
// (--xex.retail_key), Env (XELLO_XEX_RETAIL_KEY), or local TOML (config/keys.local.toml /
// Application Support/Xello/keys.toml). Never stores console CPU keys, KeyVaults, or BIOS dumps.
class XexKeyRing {
 public:
  static constexpr Aes128Key kDevkitKey = {};
  static constexpr Aes128Key kDefaultRetailKey = {
      0x20U, 0xB1U, 0x85U, 0xA5U, 0x9DU, 0x28U, 0xFDU, 0xC3U,
      0x40U, 0x58U, 0x3FU, 0xBBU, 0x08U, 0x96U, 0xBFU, 0x91U,
  };

  struct CustomKeyEntry {
    std::string label;
    Aes128Key key{};
  };

  XexKeyRing() noexcept : retail_key_(kDefaultRetailKey) {}

  [[nodiscard]] static XexKeyRing WithoutRetailKey() noexcept {
    XexKeyRing ring;
    ring.ClearRetailKey();
    return ring;
  }

  void SetRetailKey(std::span<const std::uint8_t, 16> key) noexcept;
  bool SetRetailKeyFromHex(std::string_view hex);
  void ClearRetailKey() noexcept { retail_key_.reset(); }

  [[nodiscard]] bool HasRetailKey() const noexcept { return retail_key_.has_value(); }
  [[nodiscard]] const std::optional<Aes128Key>& retail_key() const noexcept { return retail_key_; }

  void AddCustomKey(std::string label, std::span<const std::uint8_t, 16> key);
  [[nodiscard]] const std::vector<CustomKeyEntry>& custom_keys() const noexcept {
    return custom_keys_;
  }

  // Loads [xex] retail_key = "<32-hex>" (or top-level retail_key) from a TOML file.
  bool LoadFromTomlFile(const std::filesystem::path& path);

  // Loads retail key using strict precedence:
  //   1. explicit_hex (e.g., CVar xex.retail_key already resolved across CLI > Env > TOML)
  //   2. ./config/keys.local.toml
  //   3. ~/Library/Application Support/Xello/keys.toml
  bool LoadFromDefaultLocations(std::string_view explicit_hex = {});

  // Parses a 32-character hexadecimal AES-128 key string (accepts optional 0x prefix, spaces,
  // colons, or dashes).
  [[nodiscard]] static bool ParseHexKey(std::string_view hex, Aes128Key* out_key);

 private:
  std::optional<Aes128Key> retail_key_;
  std::vector<CustomKeyEntry> custom_keys_;
};

// Hardware-accelerated AES-128-CBC primitives via macOS CommonCrypto (zero padding; exact multiples
// of 16 bytes; chains IV across sequential calls via iv_in_out).
[[nodiscard]] bool Aes128CbcDecrypt(std::span<const std::uint8_t, 16> key,
                                    std::span<std::uint8_t, 16> iv_in_out,
                                    std::span<const std::uint8_t> ciphertext,
                                    std::span<std::uint8_t> plaintext);

[[nodiscard]] bool Aes128CbcEncrypt(std::span<const std::uint8_t, 16> key,
                                    std::span<std::uint8_t, 16> iv_in_out,
                                    std::span<const std::uint8_t> plaintext,
                                    std::span<std::uint8_t> ciphertext);

// Decrypts a 16-byte XEX2 session key using AES-128-CBC with zero IV.
[[nodiscard]] bool DecryptXexSessionKey(std::span<const std::uint8_t, 16> master_key,
                                        std::span<const std::uint8_t, 16> encrypted_key,
                                        Aes128Key* out_session_key);

// Decompresses a contiguous raw Microsoft LZX bitstream via embedded libmspack.dylib.
[[nodiscard]] XexLoadStatus DecompressXexLzx(std::span<const std::byte> lzx_stream,
                                             std::uint32_t window_size,
                                             std::uint32_t uncompressed_size,
                                             std::vector<std::byte>* out_image,
                                             std::string* out_error = nullptr);

// Decompresses a Microsoft LZX DELTA bitstream against a reference base buffer via libmspack.
[[nodiscard]] XexLoadStatus DecompressXexLzxDelta(std::span<const std::byte> lzx_delta_stream,
                                                  std::span<const std::byte> reference_data,
                                                  std::uint32_t window_size,
                                                  std::uint32_t uncompressed_size,
                                                  std::vector<std::byte>* out_image,
                                                  std::string* out_error = nullptr);

struct PeSectionInfo {
  std::string name;
  std::uint32_t virtual_address = 0U;  // RVA
  std::uint32_t virtual_size = 0U;
  std::uint32_t raw_data_offset = 0U;
  std::uint32_t raw_data_size = 0U;
  std::uint32_t characteristics = 0U;
  std::uint32_t guest_address = 0U;  // base_address + virtual_address
  xello::memory::PageAccess page_access = xello::memory::PageAccess::kReadOnly;
};

struct PdataFunction {
  std::uint32_t begin_address = 0U;
  std::uint32_t end_address = 0U;
  std::uint8_t prolog_length_insns = 0U;
  std::uint32_t function_length_insns = 0U;
  bool is_32bit = true;
  bool has_exception_handler = false;
};

struct XexImportEntry {
  std::string library_name;
  std::uint16_t ordinal = 0U;
  std::uint32_t thunk_guest_addr = 0U;
  std::uint32_t table_guest_addr = 0U;
  bool is_variable = false;
  bool resolved = false;
  std::string resolved_name;
  std::uint32_t resolved_target_addr = 0U;
};

struct XexExportEntry {
  std::uint16_t ordinal = 0U;
  std::string name;
  std::uint32_t guest_address = 0U;
  bool is_variable = false;
};

struct XexLoadResult {
  XexLoadStatus status = XexLoadStatus::kInvalidMagic;
  XexKeyKind key_used = XexKeyKind::kNone;
  bool headers_parsed = false;
  bool image_loaded = false;
  double parse_ms = 0.0;
  std::string error_detail;

  [[nodiscard]] bool ok() const noexcept { return status == XexLoadStatus::kSuccess; }
};

class XexModule {
 public:
  XexModule() = default;
  ~XexModule() = default;

  XexModule(const XexModule&) = delete;
  XexModule& operator=(const XexModule&) = delete;
  XexModule(XexModule&&) noexcept = default;
  XexModule& operator=(XexModule&&) noexcept = default;

  // Parses XEX2 headers and, when decryption succeeds (or image is unencrypted), decompresses
  // raw/basic/LZX payload, parses PE32/.pdata/imports/exports, and maps the image into `memory`
  // (when non-null) at base_address. Even if decryption returns kMissingRetailKey, all unencrypted
  // XEX2 headers and import library metadata remain accessible via headers().
  XexLoadResult LoadFromBuffer(std::string_view module_name, std::span<const std::byte> xex_bytes,
                               xello::memory::Memory* memory, const XexKeyRing& key_ring = {});

  // Applies an Xbox 360 XEX2 delta patch (`.xexp`) onto its base executable (`default.xex`) using
  // `kDeltaPatchDescriptor` (0x000005FF) and libmspack LZX DELTA decompression, then maps the
  // patched PE32 image into `memory`.
  XexLoadResult LoadDeltaPatchFromBuffers(std::string_view module_name,
                                          std::span<const std::byte> base_xex_bytes,
                                          std::span<const std::byte> patch_xex_bytes,
                                          xello::memory::Memory* memory,
                                          const XexKeyRing& key_ring = {});

  XexLoadResult LoadFromVfs(std::string_view vfs_path, const xello::vfs::VirtualFileSystem& vfs,
                            xello::memory::Memory* memory, const XexKeyRing& key_ring = {});

  XexLoadResult LoadFromHostFile(const std::filesystem::path& host_path,
                                 xello::memory::Memory* memory, const XexKeyRing& key_ring = {});

  // Deallocates the mapped guest image from memory (if mapped).
  void Unload(xello::memory::Memory& memory);

  [[nodiscard]] const std::string& name() const noexcept { return name_; }
  [[nodiscard]] const Xex2ParsedHeaders& headers() const noexcept { return headers_; }
  [[nodiscard]] const XexLoadResult& load_result() const noexcept { return load_result_; }
  [[nodiscard]] bool is_loaded() const noexcept { return load_result_.image_loaded; }
  [[nodiscard]] bool is_mapped_in_memory() const noexcept { return mapped_in_memory_; }

  [[nodiscard]] std::uint32_t base_address() const noexcept { return base_address_; }
  [[nodiscard]] std::uint32_t image_size() const noexcept { return image_size_; }
  [[nodiscard]] std::uint32_t mapped_size() const noexcept { return mapped_size_; }
  [[nodiscard]] std::uint32_t xex_header_guest_addr() const noexcept {
    return xex_header_guest_addr_;
  }
  [[nodiscard]] std::uint32_t xex_header_guest_size() const noexcept {
    return xex_header_guest_size_;
  }
  [[nodiscard]] std::uint32_t ldr_entry_guest_addr() const noexcept {
    return ldr_entry_guest_addr_;
  }
  void set_ldr_entry_guest_addr(std::uint32_t addr) noexcept { ldr_entry_guest_addr_ = addr; }
  [[nodiscard]] std::uint32_t tls_index_guest_addr() const noexcept {
    return tls_index_guest_addr_;
  }
  [[nodiscard]] const std::vector<std::uint32_t>& tls_callbacks() const noexcept {
    return tls_callbacks_;
  }
  [[nodiscard]] const std::vector<std::byte>& raw_xex_header() const noexcept {
    return raw_xex_header_;
  }
  [[nodiscard]] std::uint32_t entry_point() const noexcept { return headers_.entry_point; }
  [[nodiscard]] std::uint32_t title_id() const noexcept {
    return headers_.execution_info ? headers_.execution_info->title_id : 0U;
  }
  [[nodiscard]] std::uint32_t media_id() const noexcept {
    return headers_.execution_info ? headers_.execution_info->media_id : 0U;
  }
  [[nodiscard]] bool is_dll() const noexcept {
    return HasModuleFlag(headers_.header.module_flags, Xex2ModuleFlags::kDllModule);
  }
  [[nodiscard]] bool is_resource_only() const noexcept { return resource_only_; }

  [[nodiscard]] const std::vector<PeSectionInfo>& sections() const noexcept { return sections_; }
  [[nodiscard]] const std::vector<PdataFunction>& pdata_functions() const noexcept {
    return pdata_functions_;
  }
  [[nodiscard]] const std::vector<XexImportEntry>& imports() const noexcept { return imports_; }
  [[nodiscard]] std::vector<XexImportEntry>& mutable_imports() noexcept { return imports_; }
  [[nodiscard]] const std::vector<XexExportEntry>& exports() const noexcept { return exports_; }

  [[nodiscard]] const XexExportEntry* FindExportByOrdinal(std::uint16_t ordinal) const noexcept;
  [[nodiscard]] const XexExportEntry* FindExportByName(std::string_view name) const noexcept;

  [[nodiscard]] bool ContainsGuestAddress(std::uint32_t guest_addr) const noexcept {
    return mapped_size_ > 0U && guest_addr >= base_address_ &&
           guest_addr < (base_address_ + mapped_size_);
  }

 private:
  void ResetState(std::string_view module_name);
  XexLoadStatus FinalizeLoadedImage(const std::vector<std::byte>& pe_image,
                                    xello::memory::Memory* memory, std::string* out_error);

  std::string name_;
  Xex2ParsedHeaders headers_{};
  XexLoadResult load_result_{};

  std::uint32_t base_address_ = 0U;
  std::uint32_t image_size_ = 0U;
  std::uint32_t mapped_size_ = 0U;
  std::uint32_t xex_header_guest_addr_ = 0U;
  std::uint32_t xex_header_guest_size_ = 0U;
  std::uint32_t ldr_entry_guest_addr_ = 0U;
  std::uint32_t tls_index_guest_addr_ = 0U;
  bool mapped_in_memory_ = false;
  bool resource_only_ = false;

  std::vector<std::byte> raw_xex_header_;
  std::vector<PeSectionInfo> sections_;
  std::vector<PdataFunction> pdata_functions_;
  std::vector<XexImportEntry> imports_;
  std::vector<XexExportEntry> exports_;
  std::vector<std::uint32_t> tls_callbacks_;
};

}  // namespace xello::kernel
