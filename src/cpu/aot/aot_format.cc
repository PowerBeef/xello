// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/aot/aot_format.h"

#include "xello/base/cvar.h"

#include <CommonCrypto/CommonDigest.h>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <unistd.h>
#include <utility>
#include <zstd.h>

namespace xello::cpu::aot {

namespace {

std::atomic<std::uint64_t> g_atomic_tmp_counter{0ULL};

void AppendU8(std::vector<std::uint8_t>& out, std::uint8_t v) {
  out.push_back(v);
}

void AppendU16Le(std::vector<std::uint8_t>& out, std::uint16_t v) {
  const std::uint32_t wide = v;
  out.push_back(static_cast<std::uint8_t>(wide & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((wide >> 8U) & 0xFFU));
}

void AppendU32Le(std::vector<std::uint8_t>& out, std::uint32_t v) {
  out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((v >> 16U) & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((v >> 24U) & 0xFFU));
}

void AppendU64Le(std::vector<std::uint8_t>& out, std::uint64_t v) {
  for (std::uint32_t i = 0U; i < 8U; ++i) {
    out.push_back(static_cast<std::uint8_t>((v >> (i * 8U)) & 0xFFU));
  }
}

void AppendBytes(std::vector<std::uint8_t>& out, std::span<const std::uint8_t> data) {
  out.insert(out.end(), data.begin(), data.end());
}

class BinaryReader {
 public:
  explicit BinaryReader(std::span<const std::uint8_t> data) noexcept : data_(data) {}

  [[nodiscard]] std::size_t Remaining() const noexcept { return data_.size() - pos_; }

  [[nodiscard]] bool ReadU8(std::uint8_t& out) noexcept {
    if (Remaining() < 1U) {
      return false;
    }
    out = data_[pos_++];
    return true;
  }

  [[nodiscard]] bool ReadU16Le(std::uint16_t& out) noexcept {
    if (Remaining() < 2U) {
      return false;
    }
    const std::uint32_t lo = data_[pos_];
    const std::uint32_t hi = data_[pos_ + 1U];
    out = static_cast<std::uint16_t>(lo | (hi << 8U));
    pos_ += 2U;
    return true;
  }

  [[nodiscard]] bool ReadU32Le(std::uint32_t& out) noexcept {
    if (Remaining() < 4U) {
      return false;
    }
    out = static_cast<std::uint32_t>(data_[pos_]) |
          (static_cast<std::uint32_t>(data_[pos_ + 1U]) << 8U) |
          (static_cast<std::uint32_t>(data_[pos_ + 2U]) << 16U) |
          (static_cast<std::uint32_t>(data_[pos_ + 3U]) << 24U);
    pos_ += 4U;
    return true;
  }

  [[nodiscard]] bool ReadU64Le(std::uint64_t& out) noexcept {
    if (Remaining() < 8U) {
      return false;
    }
    std::uint64_t v = 0ULL;
    for (std::uint32_t i = 0U; i < 8U; ++i) {
      v |= static_cast<std::uint64_t>(data_[pos_ + i]) << (i * 8U);
    }
    pos_ += 8U;
    out = v;
    return true;
  }

  [[nodiscard]] bool ReadBytes(std::span<std::uint8_t> dst) noexcept {
    if (Remaining() < dst.size()) {
      return false;
    }
    if (!dst.empty()) {
      std::memcpy(dst.data(), data_.data() + pos_, dst.size());
      pos_ += dst.size();
    }
    return true;
  }

 private:
  std::span<const std::uint8_t> data_;
  std::size_t pos_ = 0U;
};

[[nodiscard]] std::array<std::uint8_t, 32> ComputeArchiveIntegrityDigest(
    std::span<const std::uint8_t> header_prefix_80,
    std::span<const std::uint8_t> compressed_payload) {
  CC_SHA256_CTX ctx{};
  CC_SHA256_Init(&ctx);
  if (!header_prefix_80.empty()) {
    CC_SHA256_Update(&ctx, header_prefix_80.data(), static_cast<CC_LONG>(header_prefix_80.size()));
  }
  if (!compressed_payload.empty()) {
    CC_SHA256_Update(&ctx, compressed_payload.data(),
                     static_cast<CC_LONG>(compressed_payload.size()));
  }
  std::array<std::uint8_t, 32> digest{};
  CC_SHA256_Final(digest.data(), &ctx);
  return digest;
}

}  // namespace

std::string_view AotFormatStatusName(AotFormatStatus status) noexcept {
  switch (status) {
    case AotFormatStatus::kOk:
      return "ok";
    case AotFormatStatus::kNotFound:
      return "not_found";
    case AotFormatStatus::kIoError:
      return "io_error";
    case AotFormatStatus::kTruncatedFile:
      return "truncated_file";
    case AotFormatStatus::kBadMagic:
      return "bad_magic";
    case AotFormatStatus::kAbiMismatch:
      return "abi_mismatch";
    case AotFormatStatus::kIntegrityMismatch:
      return "integrity_mismatch";
    case AotFormatStatus::kXexHashMismatch:
      return "xex_hash_mismatch";
    case AotFormatStatus::kCpuMaskMismatch:
      return "cpu_mask_mismatch";
    case AotFormatStatus::kCompressError:
      return "compress_error";
    case AotFormatStatus::kDecompressError:
      return "decompress_error";
    case AotFormatStatus::kCorruptPayload:
      return "corrupt_payload";
  }
  return "unknown";
}

std::uint64_t ComputeCpuFeatureMask(const a64::A64CpuFeatures& features) noexcept {
  std::uint64_t mask = 0ULL;
  if (features.feat_lse) {
    mask |= cpu_mask_bits::lse;
  }
  if (features.feat_lse2) {
    mask |= cpu_mask_bits::lse2;
  }
  if (features.feat_frintts) {
    mask |= cpu_mask_bits::frintts;
  }
  if (features.feat_fp16) {
    mask |= cpu_mask_bits::fp16;
  }
  if (features.feat_crc32) {
    mask |= cpu_mask_bits::crc32;
  }
  if (features.feat_afp) {
    mask |= cpu_mask_bits::afp;
  }
  if (features.feat_cssc) {
    mask |= cpu_mask_bits::cssc;
  }
  if (features.feat_bti) {
    mask |= cpu_mask_bits::bti;
  }
  if (features.dczid_prohibited) {
    mask |= cpu_mask_bits::dczid_prohibited;
  }
  if (features.feat_rpres) {
    mask |= cpu_mask_bits::rpres;
  }
  std::uint64_t dczid_bs = 0ULL;
  if (features.dczid_block_bytes >= 4U && std::has_single_bit(features.dczid_block_bytes)) {
    dczid_bs = static_cast<std::uint64_t>(std::countr_zero(features.dczid_block_bytes >> 2U));
  }
  mask |= (dczid_bs & 0xFULL) << cpu_mask_bits::dczid_bs_shift;
  return mask;
}

std::array<std::uint8_t, 32> ComputeSha256(std::span<const std::uint8_t> data) {
  std::array<std::uint8_t, 32> digest{};
  CC_SHA256(data.data(), static_cast<CC_LONG>(data.size()), digest.data());
  return digest;
}

std::string FormatSha256Hex(const std::array<std::uint8_t, 32>& digest) {
  static constexpr char k_hex[] = "0123456789abcdef";
  std::string out;
  out.resize(64U);
  for (std::size_t i = 0U; i < 32U; ++i) {
    const std::uint32_t byte = digest[i];
    out[i * 2U] = k_hex[(byte >> 4U) & 0x0FU];
    out[i * 2U + 1U] = k_hex[byte & 0x0FU];
  }
  return out;
}

std::string FormatCacheFileName(const std::array<std::uint8_t, 32>& xex_sha256,
                                std::uint32_t abi_version, std::uint64_t cpu_feature_mask) {
  char suffix[48];
  (void)std::snprintf(suffix, sizeof(suffix), "_v%u_%016llx.xlaot", abi_version,
                      static_cast<unsigned long long>(cpu_feature_mask));
  return FormatSha256Hex(xex_sha256) + suffix;
}

std::filesystem::path DefaultCacheDirectory() {
  if (const auto cvar_dir = base::CVarRegistry::Instance().Get<std::string>("cpu.aot_cache_dir");
      cvar_dir.has_value() && !cvar_dir->empty()) {
    return {*cvar_dir};
  }
  const char* home = std::getenv("HOME");
  if (home != nullptr && home[0] != '\0') {
    return std::filesystem::path(home) / "Library" / "Caches" / "com.xello.emulator" / "aot";
  }
  return std::filesystem::temp_directory_path() / "com.xello.emulator" / "aot";
}

std::filesystem::path BuildCacheFilePath(const std::filesystem::path& cache_dir,
                                         const std::array<std::uint8_t, 32>& xex_sha256,
                                         std::uint32_t abi_version,
                                         std::uint64_t cpu_feature_mask) {
  const std::filesystem::path base_dir = cache_dir.empty() ? DefaultCacheDirectory() : cache_dir;
  return base_dir / FormatCacheFileName(xex_sha256, abi_version, cpu_feature_mask);
}

AotFormatStatus SerializeArchive(const AotArchive& archive, std::vector<std::uint8_t>& out_bytes,
                                 int compression_level) {
  out_bytes.clear();

  // 1. Serialize uncompressed function table payload.
  bool any_summary_callees = false;
  for (const auto& fn : archive.functions) {
    if (!fn.summary_callees.empty()) {
      any_summary_callees = true;
      break;
    }
  }
  const std::uint32_t header_flags = any_summary_callees ? aot_flag_has_summary_callees : 0U;

  std::vector<std::uint8_t> payload;
  payload.reserve(archive.functions.size() * 256U + 64U);

  for (const auto& fn : archive.functions) {
    AppendU32Le(payload, fn.guest_addr);
    AppendU32Le(payload, fn.guest_size);
    AppendU64Le(payload, fn.block_hash);
    AppendU32Le(payload, static_cast<std::uint32_t>(fn.code_words.size()));
    AppendU32Le(payload, static_cast<std::uint32_t>(fn.relocations.size()));
    AppendU32Le(payload, static_cast<std::uint32_t>(fn.covered_guest_pages.size()));

    for (const std::uint32_t word : fn.code_words) {
      AppendU32Le(payload, word);
    }
    for (const auto& reloc : fn.relocations) {
      AppendU32Le(payload, reloc.code_word_offset);
      AppendU8(payload, static_cast<std::uint8_t>(reloc.kind));
      AppendU8(payload, reloc.reg_index);
      AppendU16Le(payload, reloc.reserved);
      AppendU64Le(payload, reloc.target);
    }
    for (const std::uint32_t page : fn.covered_guest_pages) {
      AppendU32Le(payload, page);
    }
    if (any_summary_callees) {
      AppendU32Le(payload, static_cast<std::uint32_t>(fn.summary_callees.size()));
      for (const std::uint32_t callee : fn.summary_callees) {
        AppendU32Le(payload, callee);
      }
    }
  }

  if (payload.size() > aot_max_uncompressed_bytes) {
    return AotFormatStatus::kCompressError;
  }

  // 2. Compress payload using zstd.
  const std::size_t bound = ZSTD_compressBound(payload.size());
  std::vector<std::uint8_t> compressed(bound);
  const std::size_t comp_size = ZSTD_compress(compressed.data(), compressed.size(), payload.data(),
                                              payload.size(), compression_level);
  if (ZSTD_isError(comp_size) != 0U) {
    return AotFormatStatus::kCompressError;
  }
  compressed.resize(comp_size);

  // 3. Emit 80-byte header prefix, compute SHA-256 over [header_prefix + compressed], append
  //    32-byte digest (= 112-byte header) + compressed payload.
  out_bytes.reserve(aot_file_header_bytes + compressed.size());
  AppendBytes(out_bytes, aot_file_magic);                                        // [0..8)
  AppendU32Le(out_bytes, archive.abi_version);                                   // [8..12)
  AppendU32Le(out_bytes, header_flags);                                          // [12..16)
  AppendBytes(out_bytes, archive.xex_sha256);                                    // [16..48)
  AppendU64Le(out_bytes, archive.cpu_feature_mask);                              // [48..56)
  AppendU32Le(out_bytes, static_cast<std::uint32_t>(archive.functions.size()));  // [56..60)
  AppendU32Le(out_bytes, 0U);                                                    // [60..64)
  AppendU64Le(out_bytes, static_cast<std::uint64_t>(payload.size()));            // [64..72)
  AppendU64Le(out_bytes, static_cast<std::uint64_t>(compressed.size()));         // [72..80)

  const std::array<std::uint8_t, 32> digest = ComputeArchiveIntegrityDigest(
      std::span<const std::uint8_t>(out_bytes.data(), 80U), compressed);
  AppendBytes(out_bytes, digest);      // [80..112)
  AppendBytes(out_bytes, compressed);  // [112..)

  return AotFormatStatus::kOk;
}

AotFormatStatus DeserializeArchive(std::span<const std::uint8_t> bytes,
                                   const std::array<std::uint8_t, 32>& expected_xex_sha256,
                                   std::uint64_t expected_cpu_mask, AotArchive& out_archive,
                                   bool verify_xex_sha256, bool verify_cpu_mask) {
  out_archive = AotArchive{};

  if (bytes.size() < aot_file_header_bytes) {
    return AotFormatStatus::kTruncatedFile;
  }

  BinaryReader hdr_reader(bytes.subspan(0U, aot_file_header_bytes));
  AotFileHeader hdr{};
  if (!hdr_reader.ReadBytes(hdr.magic) || !hdr_reader.ReadU32Le(hdr.abi_version) ||
      !hdr_reader.ReadU32Le(hdr.flags) || !hdr_reader.ReadBytes(hdr.xex_sha256) ||
      !hdr_reader.ReadU64Le(hdr.cpu_feature_mask) || !hdr_reader.ReadU32Le(hdr.function_count) ||
      !hdr_reader.ReadU32Le(hdr.reserved_pad) || !hdr_reader.ReadU64Le(hdr.uncompressed_size) ||
      !hdr_reader.ReadU64Le(hdr.compressed_size) || !hdr_reader.ReadBytes(hdr.integrity_sha256)) {
    return AotFormatStatus::kTruncatedFile;
  }

  if (hdr.magic != aot_file_magic) {
    return AotFormatStatus::kBadMagic;
  }
  if (hdr.abi_version != aot_abi_version) {
    return AotFormatStatus::kAbiMismatch;
  }

  const std::span<const std::uint8_t> compressed = bytes.subspan(aot_file_header_bytes);
  if (hdr.compressed_size != compressed.size()) {
    return AotFormatStatus::kTruncatedFile;
  }

  // Verify SHA-256 integrity BEFORE checking metadata or passing untrusted bytes to zstd.
  const std::array<std::uint8_t, 32> computed_digest =
      ComputeArchiveIntegrityDigest(bytes.subspan(0U, 80U), compressed);
  if (computed_digest != hdr.integrity_sha256) {
    return AotFormatStatus::kIntegrityMismatch;
  }

  if (verify_xex_sha256 && hdr.xex_sha256 != expected_xex_sha256) {
    return AotFormatStatus::kXexHashMismatch;
  }
  if (verify_cpu_mask && hdr.cpu_feature_mask != expected_cpu_mask) {
    return AotFormatStatus::kCpuMaskMismatch;
  }
  if (hdr.uncompressed_size > aot_max_uncompressed_bytes) {
    return AotFormatStatus::kCorruptPayload;
  }

  // Decompress payload via zstd.
  std::vector<std::uint8_t> payload(static_cast<std::size_t>(hdr.uncompressed_size));
  if (hdr.uncompressed_size > 0ULL) {
    const std::size_t decomp =
        ZSTD_decompress(payload.data(), payload.size(), compressed.data(), compressed.size());
    if (ZSTD_isError(decomp) != 0U || decomp != payload.size()) {
      return AotFormatStatus::kDecompressError;
    }
  } else {
    const std::size_t decomp = ZSTD_decompress(nullptr, 0U, compressed.data(), compressed.size());
    if (ZSTD_isError(decomp) != 0U || decomp != 0U) {
      return AotFormatStatus::kDecompressError;
    }
  }

  // Parse function records with strict bounds validation.
  BinaryReader reader(payload);
  out_archive.xex_sha256 = hdr.xex_sha256;
  out_archive.cpu_feature_mask = hdr.cpu_feature_mask;
  out_archive.abi_version = hdr.abi_version;

  // Each serialized function header occupies 28 bytes (addr4 + size4 + hash8 + 3*count4).
  // Bound function_count before reserve() so crafted headers cannot trigger OOM allocations.
  constexpr std::size_t k_min_function_record_bytes = 28U;
  if (static_cast<std::size_t>(hdr.function_count) >
      reader.Remaining() / k_min_function_record_bytes) {
    out_archive = AotArchive{};
    return AotFormatStatus::kCorruptPayload;
  }
  out_archive.functions.reserve(hdr.function_count);

  for (std::uint32_t fi = 0U; fi < hdr.function_count; ++fi) {
    AotCompiledFunction fn{};
    std::uint32_t word_count = 0U;
    std::uint32_t reloc_count = 0U;
    std::uint32_t page_count = 0U;

    if (!reader.ReadU32Le(fn.guest_addr) || !reader.ReadU32Le(fn.guest_size) ||
        !reader.ReadU64Le(fn.block_hash) || !reader.ReadU32Le(word_count) ||
        !reader.ReadU32Le(reloc_count) || !reader.ReadU32Le(page_count)) {
      out_archive = AotArchive{};
      return AotFormatStatus::kCorruptPayload;
    }

    const std::size_t rem = reader.Remaining();
    if (static_cast<std::size_t>(word_count) > rem / 4U ||
        static_cast<std::size_t>(reloc_count) > rem / 16U ||
        static_cast<std::size_t>(page_count) > rem / 4U) {
      out_archive = AotArchive{};
      return AotFormatStatus::kCorruptPayload;
    }
    const std::size_t needed_bytes = (static_cast<std::size_t>(word_count) * 4U) +
                                     (static_cast<std::size_t>(reloc_count) * 16U) +
                                     (static_cast<std::size_t>(page_count) * 4U);
    if (needed_bytes > rem) {
      out_archive = AotArchive{};
      return AotFormatStatus::kCorruptPayload;
    }

    fn.code_words.resize(word_count);
    for (std::uint32_t wi = 0U; wi < word_count; ++wi) {
      if (!reader.ReadU32Le(fn.code_words[wi])) {
        out_archive = AotArchive{};
        return AotFormatStatus::kCorruptPayload;
      }
    }

    fn.relocations.resize(reloc_count);
    for (std::uint32_t ri = 0U; ri < reloc_count; ++ri) {
      auto& reloc = fn.relocations[ri];
      std::uint8_t kind_raw = 0U;
      if (!reader.ReadU32Le(reloc.code_word_offset) || !reader.ReadU8(kind_raw) ||
          !reader.ReadU8(reloc.reg_index) || !reader.ReadU16Le(reloc.reserved) ||
          !reader.ReadU64Le(reloc.target)) {
        out_archive = AotArchive{};
        return AotFormatStatus::kCorruptPayload;
      }
      if (kind_raw > static_cast<std::uint8_t>(AotRelocKind::kRelocHelperAddr)) {
        out_archive = AotArchive{};
        return AotFormatStatus::kCorruptPayload;
      }
      reloc.kind = static_cast<AotRelocKind>(kind_raw);
    }

    fn.covered_guest_pages.resize(page_count);
    for (std::uint32_t pi = 0U; pi < page_count; ++pi) {
      if (!reader.ReadU32Le(fn.covered_guest_pages[pi])) {
        out_archive = AotArchive{};
        return AotFormatStatus::kCorruptPayload;
      }
    }

    if ((hdr.flags & aot_flag_has_summary_callees) != 0U) {
      std::uint32_t summary_callee_count = 0U;
      if (!reader.ReadU32Le(summary_callee_count) ||
          static_cast<std::size_t>(summary_callee_count) > reader.Remaining() / 4U) {
        out_archive = AotArchive{};
        return AotFormatStatus::kCorruptPayload;
      }
      fn.summary_callees.resize(summary_callee_count);
      for (std::uint32_t si = 0U; si < summary_callee_count; ++si) {
        if (!reader.ReadU32Le(fn.summary_callees[si])) {
          out_archive = AotArchive{};
          return AotFormatStatus::kCorruptPayload;
        }
      }
    }

    out_archive.functions.push_back(std::move(fn));
  }

  if (reader.Remaining() != 0U) {
    out_archive = AotArchive{};
    return AotFormatStatus::kCorruptPayload;
  }

  return AotFormatStatus::kOk;
}

AotFormatStatus WriteArchiveToFile(const std::filesystem::path& path, const AotArchive& archive,
                                   int compression_level) {
  std::vector<std::uint8_t> encoded;
  const AotFormatStatus ser_status = SerializeArchive(archive, encoded, compression_level);
  if (ser_status != AotFormatStatus::kOk) {
    return ser_status;
  }

  std::error_code ec;
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
      return AotFormatStatus::kIoError;
    }
  }

  const std::uint64_t seq = g_atomic_tmp_counter.fetch_add(1ULL, std::memory_order_relaxed);
  const std::filesystem::path tmp_path = path.string() + ".tmp." +
                                         std::to_string(static_cast<long>(::getpid())) + "." +
                                         std::to_string(seq);

  const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {
    return AotFormatStatus::kIoError;
  }

  std::size_t written = 0U;
  while (written < encoded.size()) {
    const ssize_t n = ::write(fd, encoded.data() + written, encoded.size() - written);
    if (n <= 0) {
      ::close(fd);
      (void)::unlink(tmp_path.c_str());
      return AotFormatStatus::kIoError;
    }
    written += static_cast<std::size_t>(n);
  }

  if (::fsync(fd) != 0) {
    ::close(fd);
    (void)::unlink(tmp_path.c_str());
    return AotFormatStatus::kIoError;
  }
  if (::close(fd) != 0) {
    (void)::unlink(tmp_path.c_str());
    return AotFormatStatus::kIoError;
  }

  if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
    (void)::unlink(tmp_path.c_str());
    return AotFormatStatus::kIoError;
  }

  return AotFormatStatus::kOk;
}

AotFormatStatus ReadArchiveFromFile(const std::filesystem::path& path,
                                    const std::array<std::uint8_t, 32>& expected_xex_sha256,
                                    std::uint64_t expected_cpu_mask, AotArchive& out_archive,
                                    bool verify_xex_sha256, bool verify_cpu_mask) {
  std::error_code ec;
  if (!std::filesystem::exists(path, ec) || ec) {
    return AotFormatStatus::kNotFound;
  }

  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    return AotFormatStatus::kIoError;
  }

  const std::streamoff size = ifs.tellg();
  if (size < 0) {
    return AotFormatStatus::kIoError;
  }
  if (std::cmp_greater(size, aot_max_file_bytes)) {
    return AotFormatStatus::kCorruptPayload;
  }
  ifs.seekg(0, std::ios::beg);

  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
  if (size > 0 && !ifs.read(reinterpret_cast<char*>(bytes.data()), size)) {
    return AotFormatStatus::kIoError;
  }

  return DeserializeArchive(bytes, expected_xex_sha256, expected_cpu_mask, out_archive,
                            verify_xex_sha256, verify_cpu_mask);
}

}  // namespace xello::cpu::aot
