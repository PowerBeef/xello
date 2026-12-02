// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/cpu/a64/a64_cpu_features.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xello::cpu::aot {

// Canonical `.xlaot` magic ("XLAOT1\0\0") and ABI/format revision.
inline constexpr std::array<std::uint8_t, 8> aot_file_magic = {
    'X', 'L', 'A', 'O', 'T', '1', '\0', '\0',
};
inline constexpr std::uint32_t aot_abi_version = 1U;
inline constexpr std::uint32_t aot_flag_has_summary_callees = 1U << 0U;
inline constexpr std::size_t aot_file_header_bytes = 112U;
inline constexpr std::size_t aot_max_uncompressed_bytes = 256ULL * 1024ULL * 1024ULL;
inline constexpr std::size_t aot_max_file_bytes = 256ULL * 1024ULL * 1024ULL;
inline constexpr int aot_default_zstd_level = 3;

// Apple Silicon CPU feature bitmask encoded in .xlaot headers and cache filenames.
namespace cpu_mask_bits {
inline constexpr std::uint64_t lse = 1ULL << 0U;
inline constexpr std::uint64_t lse2 = 1ULL << 1U;
inline constexpr std::uint64_t frintts = 1ULL << 2U;
inline constexpr std::uint64_t fp16 = 1ULL << 3U;
inline constexpr std::uint64_t crc32 = 1ULL << 4U;
inline constexpr std::uint64_t afp = 1ULL << 5U;
inline constexpr std::uint64_t cssc = 1ULL << 6U;
inline constexpr std::uint64_t bti = 1ULL << 7U;
inline constexpr std::uint64_t dczid_prohibited = 1ULL << 8U;
inline constexpr std::uint64_t rpres = 1ULL << 9U;
inline constexpr std::uint32_t dczid_bs_shift = 12U;
inline constexpr std::uint64_t dczid_bs_mask = 0xFULL << dczid_bs_shift;
}  // namespace cpu_mask_bits

// Relocation kinds patched during single-shot warm-boot MAP_JIT load.
enum class AotRelocKind : std::uint8_t {
  kRelocCallExtern = 0U,       // 4-insn MOVZ/MOVK -> guest_to_host_thunk
  kRelocResolveThunk = 1U,     // 4-insn MOVZ/MOVK -> resolve_function_thunk
  kRelocDirectAotTarget = 2U,  // 1-insn BL (or B when reg_index != 0) -> target_guest_addr
  kRelocHelperAddr = 3U,       // 4-insn MOVZ/MOVK -> runtime symbol identified by AotHelperId
};

// Relocatable runtime helper & object pointer identifiers for kRelocHelperAddr.
enum class AotHelperId : std::uint32_t {
  kBackendPtr = 0U,
  kReservationTable = 1U,
  kMmioRead32Fn = 2U,
  kMmioWrite32Fn = 3U,
  kTrapDispatchFn = 4U,
  kReserveLoad32Fn = 5U,
  kReserveLoad64Fn = 6U,
  kReserveStore32Fn = 7U,
  kReserveStore64Fn = 8U,
  kLoadClockFn = 9U,
  kVecLog2Fn = 10U,
  kVecExp2Fn = 11U,
  kVecShift128Fn = 12U,
  kVecPackD3dFn = 13U,
  kVecUnpackD3dFn = 14U,
  kClockFastStatePtr = 15U,
  kClockLastTicksPtr = 16U,
  kCount = 17U,
};

struct AotRelocation {
  std::uint32_t code_word_offset = 0U;  // Offset in 32-bit ARM64 instructions from function start.
  AotRelocKind kind = AotRelocKind::kRelocHelperAddr;
  std::uint8_t reg_index = 16U;  // Target GPR (0..30, != 18) for MOVZ/MOVK, or 1 for tail B / 0 BL.
  std::uint16_t reserved = 0U;
  std::uint64_t target = 0ULL;  // guest_addr for DirectAotTarget, AotHelperId for HelperAddr.
};

struct AotCompiledFunction {
  std::uint32_t guest_addr = 0U;
  std::uint32_t guest_size = 0U;
  std::uint64_t block_hash = 0ULL;
  std::vector<std::uint32_t> code_words;
  std::vector<AotRelocation> relocations;
  std::vector<std::uint32_t> covered_guest_pages;  // Sorted unique 4 KiB page indices (addr >> 12).
  std::vector<std::uint32_t> summary_callees;      // Sorted unique callees whose AotContextSummary
                                                   // was baked into this function's codegen.
};

struct AotFileHeader {
  std::array<std::uint8_t, 8> magic = aot_file_magic;
  std::uint32_t abi_version = aot_abi_version;
  std::uint32_t flags = 0U;
  std::array<std::uint8_t, 32> xex_sha256{};
  std::uint64_t cpu_feature_mask = 0ULL;
  std::uint32_t function_count = 0U;
  std::uint32_t reserved_pad = 0U;
  std::uint64_t uncompressed_size = 0ULL;
  std::uint64_t compressed_size = 0ULL;
  std::array<std::uint8_t, 32> integrity_sha256{};
};

struct AotArchive {
  std::array<std::uint8_t, 32> xex_sha256{};
  std::uint64_t cpu_feature_mask = 0ULL;
  std::uint32_t abi_version = aot_abi_version;
  std::vector<AotCompiledFunction> functions;
};

enum class AotFormatStatus : std::uint8_t {
  kOk = 0U,
  kNotFound,
  kIoError,
  kTruncatedFile,
  kBadMagic,
  kAbiMismatch,
  kIntegrityMismatch,
  kXexHashMismatch,
  kCpuMaskMismatch,
  kCompressError,
  kDecompressError,
  kCorruptPayload,
};

[[nodiscard]] std::string_view AotFormatStatusName(AotFormatStatus status) noexcept;

// Computes the deterministic 64-bit Apple Silicon CPU feature mask (LSE|LSE2|FRINTTS|FP16|CRC32|
// AFP|CSSC|BTI|DCZID_BS).
[[nodiscard]] std::uint64_t ComputeCpuFeatureMask(const a64::A64CpuFeatures& features) noexcept;

// Computes SHA-256 digest using macOS CommonCrypto.
[[nodiscard]] std::array<std::uint8_t, 32> ComputeSha256(std::span<const std::uint8_t> data);

// Formats a 32-byte digest as 64 lowercase hexadecimal characters.
[[nodiscard]] std::string FormatSha256Hex(const std::array<std::uint8_t, 32>& digest);

// Deterministic content-addressed cache filename:
//   <xex_sha256>_v<abi>_<cpu_mask>.xlaot
[[nodiscard]] std::string FormatCacheFileName(const std::array<std::uint8_t, 32>& xex_sha256,
                                              std::uint32_t abi_version,
                                              std::uint64_t cpu_feature_mask);

// Resolves default cache directory: ~/Library/Caches/com.xello.emulator/aot
// (honoring CVar cpu.aot_cache_dir if non-empty).
[[nodiscard]] std::filesystem::path DefaultCacheDirectory();

// Joins cache_dir with FormatCacheFileName(...).
[[nodiscard]] std::filesystem::path BuildCacheFilePath(
    const std::filesystem::path& cache_dir, const std::array<std::uint8_t, 32>& xex_sha256,
    std::uint32_t abi_version, std::uint64_t cpu_feature_mask);

// Serializes + zstd-compresses `archive` into a complete .xlaot binary blob with SHA-256 digest.
[[nodiscard]] AotFormatStatus SerializeArchive(const AotArchive& archive,
                                               std::vector<std::uint8_t>& out_bytes,
                                               int compression_level = aot_default_zstd_level);

// Verifies header, SHA-256 integrity, optional XEX hash & CPU feature mask, zstd-decompresses,
// and deserializes a .xlaot binary blob.
// Pass `verify_xex_sha256 = false` when inspecting an archive without a known XEX digest.
[[nodiscard]] AotFormatStatus DeserializeArchive(
    std::span<const std::uint8_t> bytes, const std::array<std::uint8_t, 32>& expected_xex_sha256,
    std::uint64_t expected_cpu_mask, AotArchive& out_archive, bool verify_xex_sha256 = true,
    bool verify_cpu_mask = true);

// Atomically writes `archive` to `path` via temp file + fsync + rename (never leaves partial
// corrupt cache files on crash/interruption).
[[nodiscard]] AotFormatStatus WriteArchiveToFile(const std::filesystem::path& path,
                                                 const AotArchive& archive,
                                                 int compression_level = aot_default_zstd_level);

// Reads and strictly verifies a .xlaot cache file from disk.
[[nodiscard]] AotFormatStatus ReadArchiveFromFile(
    const std::filesystem::path& path, const std::array<std::uint8_t, 32>& expected_xex_sha256,
    std::uint64_t expected_cpu_mask, AotArchive& out_archive, bool verify_xex_sha256 = true,
    bool verify_cpu_mask = true);

}  // namespace xello::cpu::aot
