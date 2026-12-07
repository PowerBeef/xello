// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/bit_ops.h"
#include "xello/base/endian.h"
#include "xello/base/logging.h"
#include "xello/kernel/xex_module.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <chrono>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <mspack/lzx.h>
#include <mspack/mspack.h>
#include <unordered_map>
#include <unordered_set>

namespace xello::kernel {

namespace {

constexpr std::uint16_t pe_dos_magic = 0x5A4DU;         // "MZ"
constexpr std::uint32_t pe_nt_signature = 0x00004550U;  // "PE\0\0"
constexpr std::uint16_t pe_opt_magic32 = 0x010BU;

constexpr std::uint16_t image_file_relocs_stripped = 0x0001U;
constexpr std::uint16_t image_rel_based_absolute = 0U;
constexpr std::uint16_t image_rel_based_high = 1U;
constexpr std::uint16_t image_rel_based_low = 2U;
constexpr std::uint16_t image_rel_based_highlow = 3U;
constexpr std::uint16_t image_rel_based_highadj = 4U;
constexpr std::uint16_t image_rel_based_dir64 = 10U;

constexpr std::uint32_t image_scn_mem_execute = 0x20000000U;
constexpr std::uint32_t image_scn_mem_read = 0x40000000U;
constexpr std::uint32_t image_scn_mem_write = 0x80000000U;

constexpr std::uint32_t max_image_size_bytes = 512U * 1024U * 1024U;

// ============================================================================
// libmspack Custom Memory-Stream Callbacks
// ============================================================================

struct MspackMemoryFile {
  std::uint8_t* data = nullptr;
  std::size_t size = 0U;
  std::size_t pos = 0U;
  bool writable = false;
};

int MspackMemoryRead(struct mspack_file* file, void* buffer, int bytes) {
  auto* mf = reinterpret_cast<MspackMemoryFile*>(file);
  if (mf == nullptr || buffer == nullptr || bytes < 0) {
    return -1;
  }
  if (bytes == 0 || mf->pos >= mf->size) {
    return 0;
  }
  const std::size_t avail = mf->size - mf->pos;
  const std::size_t count = std::min<std::size_t>(avail, static_cast<std::size_t>(bytes));
  std::memcpy(buffer, mf->data + mf->pos, count);
  mf->pos += count;
  return static_cast<int>(count);
}

int MspackMemoryWrite(struct mspack_file* file, void* buffer, int bytes) {
  auto* mf = reinterpret_cast<MspackMemoryFile*>(file);
  if (mf == nullptr || !mf->writable || buffer == nullptr || bytes < 0) {
    return -1;
  }
  if (bytes == 0) {
    return 0;
  }
  const auto count = static_cast<std::size_t>(bytes);
  if (mf->pos > mf->size || count > (mf->size - mf->pos)) {
    return -1;
  }
  std::memcpy(mf->data + mf->pos, buffer, count);
  mf->pos += count;
  return bytes;
}

void* MspackAlloc(struct mspack_system* self, std::size_t bytes) {
  (void)self;
  return std::calloc(1U, bytes == 0U ? 1U : bytes);
}

void MspackFree(void* ptr) {
  std::free(ptr);
}

// Note: libmspack's copy signature puts src BEFORE dest (see mspack.h).
void MspackCopy(void* src, void* dest, std::size_t bytes) {
  if (bytes > 0U) {
    std::memcpy(dest, src, bytes);
  }
}

// NOLINTNEXTLINE(modernize-avoid-variadic-functions)
void MspackMessage(struct mspack_file* file, const char* format, ...) {
  (void)file;
  (void)format;
}

[[nodiscard]] bool EqualsIgnoreCaseAscii(std::string_view lhs, std::string_view rhs) noexcept {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (std::size_t i = 0U; i < lhs.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(lhs[i])) !=
        std::tolower(static_cast<unsigned char>(rhs[i]))) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool EndsWithIgnoreCaseAscii(std::string_view text,
                                           std::string_view suffix) noexcept {
  if (text.size() < suffix.size()) {
    return false;
  }
  return EqualsIgnoreCaseAscii(
      std::string_view(text.data() + (text.size() - suffix.size()), suffix.size()), suffix);
}

[[nodiscard]] bool IsDeltaPatchHeaders(const Xex2ParsedHeaders& hdrs) noexcept {
  return HasModuleFlag(hdrs.header.module_flags, Xex2ModuleFlags::kDeltaPatch) ||
         HasModuleFlag(hdrs.header.module_flags, Xex2ModuleFlags::kModulePatch) ||
         hdrs.delta_patch_descriptor.has_value() ||
         hdrs.file_format.compression_type == Xex2CompressionType::kDeltaCompression;
}

// Applies big-endian Xex2RawDeltaPatchChunk records against `source_data` into `target_data`.
[[nodiscard]] XexLoadStatus ApplyDeltaPatchChunks(std::span<const std::byte> source_data,
                                                  std::span<const std::byte> patch_stream,
                                                  std::uint32_t window_size,
                                                  std::vector<std::byte>* target_data,
                                                  std::string* out_error) {
  if (target_data == nullptr) {
    return XexLoadStatus::kDecompressionFailed;
  }
  std::size_t pos = 0U;
  while (pos + sizeof(Xex2RawDeltaPatchChunk) <= patch_stream.size()) {
    Xex2RawDeltaPatchChunk raw_chunk{};
    std::memcpy(&raw_chunk, patch_stream.data() + pos, sizeof(raw_chunk));
    pos += sizeof(raw_chunk);

    const std::uint32_t old_addr = raw_chunk.old_addr.Value();
    const std::uint32_t new_addr = raw_chunk.new_addr.Value();
    const std::uint16_t uncompressed_len = raw_chunk.uncompressed_len.Value();
    const std::uint16_t compressed_len = raw_chunk.compressed_len.Value();

    if (uncompressed_len == 0U && compressed_len == 0U) {
      break;
    }
    if (static_cast<std::uint64_t>(pos) + compressed_len > patch_stream.size()) {
      if (out_error != nullptr) {
        *out_error = "XEX2 delta patch chunk compressed payload exceeds stream bounds";
      }
      return XexLoadStatus::kDecompressionFailed;
    }

    if (uncompressed_len == 0U && compressed_len > 0U) {
      if (static_cast<std::uint64_t>(new_addr) + compressed_len > target_data->size()) {
        if (out_error != nullptr) {
          *out_error = "XEX2 delta literal patch chunk exceeds target bounds";
        }
        return XexLoadStatus::kDecompressionFailed;
      }
      std::memcpy(target_data->data() + new_addr, patch_stream.data() + pos, compressed_len);
    } else if (uncompressed_len > 0U && compressed_len == 0U) {
      if (static_cast<std::uint64_t>(new_addr) + uncompressed_len > target_data->size()) {
        if (out_error != nullptr) {
          *out_error = "XEX2 delta zero-fill patch chunk exceeds target bounds";
        }
        return XexLoadStatus::kDecompressionFailed;
      }
      std::memset(target_data->data() + new_addr, 0, uncompressed_len);
    } else {
      if (static_cast<std::uint64_t>(new_addr) + uncompressed_len > target_data->size()) {
        if (out_error != nullptr) {
          *out_error = "XEX2 delta LZX patch chunk exceeds target bounds";
        }
        return XexLoadStatus::kDecompressionFailed;
      }
      std::span<const std::byte> ref_span;
      if (old_addr < source_data.size()) {
        const std::size_t max_ref = std::min<std::size_t>(source_data.size() - old_addr, 1U << 25U);
        const auto desired_ref = std::max<std::size_t>({static_cast<std::size_t>(uncompressed_len),
                                                        static_cast<std::size_t>(window_size),
                                                        static_cast<std::size_t>(0x20000U)});
        ref_span = source_data.subspan(old_addr, std::min(max_ref, desired_ref));
      }
      std::vector<std::byte> chunk_out;
      const XexLoadStatus st =
          DecompressXexLzxDelta(patch_stream.subspan(pos, compressed_len), ref_span, window_size,
                                uncompressed_len, &chunk_out, out_error);
      if (st != XexLoadStatus::kSuccess) {
        return st;
      }
      std::memcpy(target_data->data() + new_addr, chunk_out.data(), uncompressed_len);
    }
    pos += compressed_len;
  }
  return XexLoadStatus::kSuccess;
}

[[nodiscard]] XexLoadStatus ExtractDeltaLzxBitstream(std::span<const std::byte> xex_bytes,
                                                     const Xex2ParsedHeaders& headers,
                                                     bool encrypted,
                                                     std::span<const std::uint8_t, 16> session_key,
                                                     std::vector<std::byte>* out_stream,
                                                     std::string* out_error);

[[nodiscard]] bool HasValidPeMagic(std::span<const std::byte> image) noexcept {
  if (image.size() < 0x40U) {
    return false;
  }
  if (xello::base::LoadLittleEndian<std::uint16_t>(image.data()) != pe_dos_magic) {
    return false;
  }
  const auto pe_offset = xello::base::LoadLittleEndian<std::uint32_t>(image.data() + 0x3CU);
  if (pe_offset < 0x40U || static_cast<std::uint64_t>(pe_offset) + 24ULL > image.size()) {
    return false;
  }
  return xello::base::LoadLittleEndian<std::uint32_t>(image.data() + pe_offset) == pe_nt_signature;
}

[[nodiscard]] xello::memory::PageAccess SectionCharacteristicsToAccess(
    std::uint32_t characteristics) noexcept {
  const bool r = (characteristics & image_scn_mem_read) != 0U;
  const bool w = (characteristics & image_scn_mem_write) != 0U;
  const bool x = (characteristics & image_scn_mem_execute) != 0U;
  if (x && w) {
    return xello::memory::PageAccess::kExecuteReadWrite;
  }
  if (x) {
    return xello::memory::PageAccess::kExecuteRead;
  }
  if (w) {
    return xello::memory::PageAccess::kReadWrite;
  }
  if (r) {
    return xello::memory::PageAccess::kReadOnly;
  }
  return xello::memory::PageAccess::kReadOnly;
}

// Decrypts (if encrypted) and unframes the XEX2 normal-compression block chain into a contiguous
// raw LZX bitstream. Performs strict structural validation on next_block_size and chunk framing
// so a wrong AES session key is rejected immediately before invoking libmspack.
[[nodiscard]] XexLoadStatus UnframeNormalCompressionBlocks(
    std::span<const std::byte> xex_bytes, const Xex2ParsedHeaders& headers, bool encrypted,
    std::span<const std::uint8_t, 16> session_key, std::vector<std::byte>* out_lzx_stream,
    std::string* out_error) {
  out_lzx_stream->clear();

  const std::uint32_t first_block_size = headers.file_format.normal_info.first_block_size;
  if (first_block_size < 24U) {
    if (out_error != nullptr) {
      *out_error = "Invalid NormalCompression first_block_size (< 24)";
    }
    return XexLoadStatus::kDecompressionFailed;
  }

  std::size_t src_offset = headers.header.pe_data_offset;
  if (src_offset >= xex_bytes.size()) {
    if (out_error != nullptr) {
      *out_error = "PE data offset at or past EOF";
    }
    return XexLoadStatus::kTruncatedHeader;
  }

  out_lzx_stream->reserve(xex_bytes.size() - src_offset);

  Aes128Key iv{};
  std::vector<std::uint8_t> decrypted_buf;
  std::uint32_t block_size = first_block_size;
  std::size_t block_index = 0U;

  while (block_size > 0U) {
    if (block_size < 24U ||
        static_cast<std::uint64_t>(src_offset) + block_size > xex_bytes.size()) {
      if (out_error != nullptr) {
        *out_error = "Compressed LZX block exceeds XEX2 file bounds";
      }
      return XexLoadStatus::kDecompressionFailed;
    }

    const std::uint8_t* block_ptr = nullptr;
    if (encrypted) {
      if ((block_size % 16U) != 0U) {
        if (out_error != nullptr) {
          *out_error = "Encrypted LZX block size is not a 16-byte AES multiple";
        }
        return XexLoadStatus::kDecryptionFailed;
      }
      decrypted_buf.resize(block_size);
      const auto cipher_span = std::span<const std::uint8_t>(
          reinterpret_cast<const std::uint8_t*>(xex_bytes.data() + src_offset), block_size);
      if (!Aes128CbcDecrypt(session_key, iv, cipher_span, decrypted_buf)) {
        if (out_error != nullptr) {
          *out_error = "AES-128-CBC decryption failed on LZX block";
        }
        return XexLoadStatus::kDecryptionFailed;
      }
      block_ptr = decrypted_buf.data();
    } else {
      block_ptr = reinterpret_cast<const std::uint8_t*>(xex_bytes.data() + src_offset);
    }

    const auto next_block_size = xello::base::LoadBigEndian<std::uint32_t>(block_ptr);
    const std::size_t next_offset = src_offset + block_size;
    if (next_block_size != 0U) {
      if (next_block_size < 24U ||
          static_cast<std::uint64_t>(next_offset) + next_block_size > xex_bytes.size()) {
        if (out_error != nullptr) {
          *out_error = "Next LZX block size out of bounds (likely wrong key or corrupt stream)";
        }
        return XexLoadStatus::kDecompressionFailed;
      }
      if (encrypted && (next_block_size % 16U) != 0U) {
        if (out_error != nullptr) {
          *out_error = "Next encrypted LZX block size misaligned (likely wrong key)";
        }
        return XexLoadStatus::kDecompressionFailed;
      }
    }

    // Parse [be16 chunk_size][chunk_bytes] sequence starting at byte 24 (after next_size + SHA-1).
    std::size_t pos = 24U;
    bool saw_zero_terminator = false;
    std::size_t chunks_in_block = 0U;
    while (pos + 2U <= block_size) {
      const auto chunk_size = xello::base::LoadBigEndian<std::uint16_t>(block_ptr + pos);
      pos += 2U;
      if (chunk_size == 0U) {
        saw_zero_terminator = true;
        break;
      }
      if (pos + chunk_size > block_size) {
        if (out_error != nullptr) {
          *out_error = "LZX chunk size exceeds compressed block bounds";
        }
        return XexLoadStatus::kDecompressionFailed;
      }
      const auto* bytes = reinterpret_cast<const std::byte*>(block_ptr + pos);
      out_lzx_stream->insert(out_lzx_stream->end(), bytes, bytes + chunk_size);
      pos += chunk_size;
      ++chunks_in_block;
    }

    if (chunks_in_block == 0U && !saw_zero_terminator) {
      if (out_error != nullptr) {
        *out_error = "Empty LZX block without chunk terminator";
      }
      return XexLoadStatus::kDecompressionFailed;
    }

    src_offset = next_offset;
    block_size = next_block_size;
    ++block_index;
    if (block_index > 1'000'000U) {
      if (out_error != nullptr) {
        *out_error = "LZX block chain exceeded safety bound";
      }
      return XexLoadStatus::kDecompressionFailed;
    }
  }

  return XexLoadStatus::kSuccess;
}

[[nodiscard]] XexLoadStatus DecodePayloadWithKey(std::span<const std::byte> xex_bytes,
                                                 const Xex2ParsedHeaders& headers, bool encrypted,
                                                 std::span<const std::uint8_t, 16> session_key,
                                                 std::vector<std::byte>* out_pe_image,
                                                 std::string* out_error) {
  out_pe_image->clear();

  const std::size_t pe_offset = headers.header.pe_data_offset;
  if (pe_offset > xex_bytes.size()) {
    if (out_error != nullptr) {
      *out_error = "PE data offset exceeds XEX2 size";
    }
    return XexLoadStatus::kTruncatedHeader;
  }

  const std::uint32_t declared_image_size = headers.security_info.image_size;
  if (declared_image_size > max_image_size_bytes) {
    if (out_error != nullptr) {
      *out_error = "Declared XEX2 image_size exceeds 512 MiB Xbox 360 RAM limit";
    }
    return XexLoadStatus::kInvalidPeImage;
  }

  switch (headers.file_format.compression_type) {
    case Xex2CompressionType::kNone: {
      const std::size_t payload_avail = xex_bytes.size() - pe_offset;
      const std::size_t target_size = (declared_image_size != 0U)
                                          ? static_cast<std::size_t>(declared_image_size)
                                          : payload_avail;
      if (target_size == 0U || target_size > max_image_size_bytes) {
        if (out_error != nullptr) {
          *out_error = "Empty or oversized uncompressed XEX2 payload";
        }
        return XexLoadStatus::kInvalidPeImage;
      }

      out_pe_image->assign(target_size, std::byte{0});
      const std::size_t copy_len = std::min(payload_avail, target_size);
      if (encrypted) {
        const std::size_t aligned_len = std::min(payload_avail & ~static_cast<std::size_t>(15U),
                                                 xello::base::AlignUp<std::size_t>(copy_len, 16U));
        if (aligned_len == 0U) {
          if (out_error != nullptr) {
            *out_error = "Encrypted raw XEX2 payload smaller than 16 bytes";
          }
          return XexLoadStatus::kDecryptionFailed;
        }
        std::vector<std::uint8_t> decrypted(aligned_len);
        Aes128Key iv{};
        const auto cipher_span = std::span<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t*>(xex_bytes.data() + pe_offset), aligned_len);
        if (!Aes128CbcDecrypt(session_key, iv, cipher_span, decrypted)) {
          if (out_error != nullptr) {
            *out_error = "AES-128-CBC decryption failed on raw payload";
          }
          return XexLoadStatus::kDecryptionFailed;
        }
        std::memcpy(out_pe_image->data(), decrypted.data(), std::min(copy_len, aligned_len));
      } else if (copy_len > 0U) {
        std::memcpy(out_pe_image->data(), xex_bytes.data() + pe_offset, copy_len);
      }
      return XexLoadStatus::kSuccess;
    }

    case Xex2CompressionType::kBasicCompression: {
      std::uint64_t total_out = 0ULL;
      std::uint64_t total_in = 0ULL;
      for (const auto& blk : headers.file_format.basic_blocks) {
        total_out += static_cast<std::uint64_t>(blk.data_size) + blk.zero_size;
        total_in += blk.data_size;
      }
      const std::uint64_t target_size = std::max<std::uint64_t>(declared_image_size, total_out);
      if (target_size == 0ULL || target_size > max_image_size_bytes) {
        if (out_error != nullptr) {
          *out_error = "BasicCompression output size invalid or exceeds 512 MiB";
        }
        return XexLoadStatus::kDecompressionFailed;
      }
      if (static_cast<std::uint64_t>(pe_offset) + total_in > xex_bytes.size()) {
        if (out_error != nullptr) {
          *out_error = "BasicCompression input blocks exceed XEX2 file bounds";
        }
        return XexLoadStatus::kDecompressionFailed;
      }

      out_pe_image->assign(static_cast<std::size_t>(target_size), std::byte{0});

      Aes128Key iv{};
      std::size_t src_pos = pe_offset;
      std::size_t dst_pos = 0U;
      for (const auto& blk : headers.file_format.basic_blocks) {
        if (blk.data_size > 0U) {
          if (encrypted) {
            if ((blk.data_size % 16U) != 0U) {
              if (out_error != nullptr) {
                *out_error = "Encrypted BasicCompression data_size is not a 16-byte multiple";
              }
              return XexLoadStatus::kDecryptionFailed;
            }
            const auto cipher_span = std::span<const std::uint8_t>(
                reinterpret_cast<const std::uint8_t*>(xex_bytes.data() + src_pos), blk.data_size);
            const auto plain_span = std::span<std::uint8_t>(
                reinterpret_cast<std::uint8_t*>(out_pe_image->data() + dst_pos), blk.data_size);
            if (!Aes128CbcDecrypt(session_key, iv, cipher_span, plain_span)) {
              if (out_error != nullptr) {
                *out_error = "AES-128-CBC decryption failed on BasicCompression block";
              }
              return XexLoadStatus::kDecryptionFailed;
            }
          } else {
            std::memcpy(out_pe_image->data() + dst_pos, xex_bytes.data() + src_pos, blk.data_size);
          }
          src_pos += blk.data_size;
          dst_pos += blk.data_size;
        }
        dst_pos += blk.zero_size;
      }
      return XexLoadStatus::kSuccess;
    }

    case Xex2CompressionType::kNormalCompression: {
      if (declared_image_size == 0U) {
        if (out_error != nullptr) {
          *out_error = "NormalCompression requires non-zero security_info.image_size";
        }
        return XexLoadStatus::kDecompressionFailed;
      }
      std::vector<std::byte> lzx_stream;
      const XexLoadStatus unframe_status = UnframeNormalCompressionBlocks(
          xex_bytes, headers, encrypted, session_key, &lzx_stream, out_error);
      if (unframe_status != XexLoadStatus::kSuccess) {
        return unframe_status;
      }
      return DecompressXexLzx(lzx_stream, headers.file_format.normal_info.window_size,
                              declared_image_size, out_pe_image, out_error);
    }

    case Xex2CompressionType::kDeltaCompression:
      if (out_error != nullptr) {
        *out_error = "Delta-compressed patch XEX2 requires base image";
      }
      return XexLoadStatus::kUnsupportedCompression;
  }

  return XexLoadStatus::kUnsupportedCompression;
}

XexLoadStatus ExtractDeltaLzxBitstream(std::span<const std::byte> xex_bytes,
                                       const Xex2ParsedHeaders& headers, bool encrypted,
                                       std::span<const std::uint8_t, 16> session_key,
                                       std::vector<std::byte>* out_stream, std::string* out_error) {
  out_stream->clear();
  if (headers.file_format.normal_info.first_block_size >= 24U) {
    return UnframeNormalCompressionBlocks(xex_bytes, headers, encrypted, session_key, out_stream,
                                          out_error);
  }
  const std::size_t pe_offset = headers.header.pe_data_offset;
  if (pe_offset >= xex_bytes.size()) {
    if (out_error != nullptr) {
      *out_error = "Delta XEX2 payload offset at or past EOF";
    }
    return XexLoadStatus::kTruncatedHeader;
  }
  const std::size_t payload_avail = xex_bytes.size() - pe_offset;
  if (!encrypted) {
    out_stream->assign(xex_bytes.begin() + static_cast<std::ptrdiff_t>(pe_offset), xex_bytes.end());
    return XexLoadStatus::kSuccess;
  }
  const std::size_t aligned_len = payload_avail & ~static_cast<std::size_t>(15U);
  if (aligned_len == 0U) {
    if (out_error != nullptr) {
      *out_error = "Encrypted delta XEX2 payload smaller than 16 bytes";
    }
    return XexLoadStatus::kDecryptionFailed;
  }
  out_stream->resize(aligned_len);
  Aes128Key iv{};
  const auto cipher_span = std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(xex_bytes.data() + pe_offset), aligned_len);
  const auto plain_span =
      std::span<std::uint8_t>(reinterpret_cast<std::uint8_t*>(out_stream->data()), aligned_len);
  if (!Aes128CbcDecrypt(session_key, iv, cipher_span, plain_span)) {
    if (out_error != nullptr) {
      *out_error = "AES-128-CBC decryption failed on delta payload";
    }
    return XexLoadStatus::kDecryptionFailed;
  }
  return XexLoadStatus::kSuccess;
}

[[nodiscard]] XexLoadStatus DecodeXexImageWithKeyRing(
    std::span<const std::byte> xex_bytes, const Xex2ParsedHeaders& headers,
    const XexKeyRing& key_ring, std::vector<std::byte>* out_pe_image, XexKeyKind* out_key_used,
    bool* out_resource_only, std::string* out_error) {
  out_pe_image->clear();
  if (out_resource_only != nullptr) {
    *out_resource_only = false;
  }
  const bool encrypted =
      headers.file_format.encryption_type == Xex2EncryptionType::kNormalEncrypted;
  const bool is_data_only_xex = !encrypted && headers.entry_point == 0U &&
                                headers.import_libraries.libraries.empty() &&
                                !headers.resources.empty();

  if (!encrypted) {
    if (out_key_used != nullptr) {
      *out_key_used = XexKeyKind::kNone;
    }
    const Aes128Key dummy_key{};
    const XexLoadStatus status =
        DecodePayloadWithKey(xex_bytes, headers, false, dummy_key, out_pe_image, out_error);
    if (status != XexLoadStatus::kSuccess) {
      return status;
    }
    if (!HasValidPeMagic(*out_pe_image)) {
      if (is_data_only_xex && headers.EffectiveBaseAddress() != 0U && !out_pe_image->empty()) {
        if (out_resource_only != nullptr) {
          *out_resource_only = true;
        }
      } else {
        if (out_error != nullptr) {
          *out_error = "Unencrypted XEX2 payload lacks valid PE32 MZ/PE header";
        }
        return XexLoadStatus::kInvalidPeImage;
      }
    }
    return XexLoadStatus::kSuccess;
  }

  struct CandidateKey {
    XexKeyKind kind;
    Aes128Key key;
  };
  std::vector<CandidateKey> candidates;
  if (const auto& retail = key_ring.retail_key(); retail.has_value()) {
    candidates.push_back(CandidateKey{.kind = XexKeyKind::kRetail, .key = *retail});
  }
  for (const auto& custom : key_ring.custom_keys()) {
    candidates.push_back(CandidateKey{.kind = XexKeyKind::kCustom, .key = custom.key});
  }
  candidates.push_back(CandidateKey{.kind = XexKeyKind::kDevkit, .key = XexKeyRing::kDevkitKey});

  XexLoadStatus last_status = XexLoadStatus::kInvalidKey;
  std::string last_err;
  for (const auto& cand : candidates) {
    Aes128Key session_key{};
    if (!DecryptXexSessionKey(cand.key, headers.security_info.aes_key, &session_key)) {
      last_status = XexLoadStatus::kDecryptionFailed;
      last_err = "Failed to decrypt AES-128-CBC session key";
      continue;
    }
    std::vector<std::byte> candidate_image;
    std::string decode_err;
    const XexLoadStatus status =
        DecodePayloadWithKey(xex_bytes, headers, true, session_key, &candidate_image, &decode_err);
    if (status == XexLoadStatus::kSuccess && HasValidPeMagic(candidate_image)) {
      *out_pe_image = std::move(candidate_image);
      if (out_key_used != nullptr) {
        *out_key_used = cand.kind;
      }
      return XexLoadStatus::kSuccess;
    }
    last_status = status;
    last_err = std::move(decode_err);
  }

  if (!key_ring.HasRetailKey()) {
    if (out_error != nullptr) {
      *out_error =
          "Retail-encrypted XEX2: no retail key configured (devkit key did not match). "
          "Provide via --xex.retail_key, XELLO_XEX_RETAIL_KEY, or config/keys.local.toml.";
    }
    return XexLoadStatus::kMissingRetailKey;
  }
  if (out_error != nullptr) {
    *out_error = last_err.empty() ? "Configured keys failed PE32 decryption verification"
                                  : std::move(last_err);
  }
  return (last_status == XexLoadStatus::kUnsupportedCompression)
             ? XexLoadStatus::kUnsupportedCompression
             : XexLoadStatus::kInvalidKey;
}

struct PeHeaderSummary {
  std::size_t opt_offset = 0U;
  std::uint16_t coff_characteristics = 0U;
  std::uint32_t entry_rva = 0U;
  std::uint32_t image_base = 0U;
  std::uint32_t reloc_rva = 0U;
  std::uint32_t reloc_size = 0U;
  std::uint32_t pdata_rva = 0U;
  std::uint32_t pdata_size = 0U;
  std::uint32_t tls_rva = 0U;
  std::uint32_t tls_size = 0U;
};

struct PeTlsDirectoryData {
  std::uint32_t start_raw_data_va = 0U;
  std::uint32_t end_raw_data_va = 0U;
  std::uint32_t address_of_index_va = 0U;
  std::uint32_t size_of_zero_fill = 0U;
  std::vector<std::uint32_t> callbacks;
};

[[nodiscard]] bool InspectPeHeader(std::span<const std::byte> pe_image, PeHeaderSummary* out,
                                   std::string* out_error) {
  *out = PeHeaderSummary{};
  if (!HasValidPeMagic(pe_image)) {
    if (out_error != nullptr) {
      *out_error = "Decompressed image lacks valid PE32 MZ/PE signature";
    }
    return false;
  }

  const auto pe_offset = xello::base::LoadLittleEndian<std::uint32_t>(pe_image.data() + 0x3CU);
  const std::size_t coff_offset = static_cast<std::size_t>(pe_offset) + 4U;
  if (coff_offset + 20U > pe_image.size()) {
    if (out_error != nullptr) {
      *out_error = "Truncated COFF file header";
    }
    return false;
  }

  const auto num_sections =
      xello::base::LoadLittleEndian<std::uint16_t>(pe_image.data() + coff_offset + 2U);
  const auto opt_header_size =
      xello::base::LoadLittleEndian<std::uint16_t>(pe_image.data() + coff_offset + 16U);
  out->coff_characteristics =
      xello::base::LoadLittleEndian<std::uint16_t>(pe_image.data() + coff_offset + 18U);

  const std::size_t opt_offset = coff_offset + 20U;
  if (opt_header_size < 96U || opt_offset + opt_header_size > pe_image.size()) {
    if (out_error != nullptr) {
      *out_error = "Truncated PE32 optional header";
    }
    return false;
  }

  const auto opt_magic = xello::base::LoadLittleEndian<std::uint16_t>(pe_image.data() + opt_offset);
  if (opt_magic != pe_opt_magic32) {
    if (out_error != nullptr) {
      *out_error = "Unsupported PE optional header magic (expected PE32 0x010B)";
    }
    return false;
  }

  const std::size_t sec_table_offset = opt_offset + opt_header_size;
  if (sec_table_offset + (static_cast<std::size_t>(num_sections) * 40U) > pe_image.size()) {
    if (out_error != nullptr) {
      *out_error = "PE section header table exceeds image size";
    }
    return false;
  }

  out->opt_offset = opt_offset;
  out->entry_rva = xello::base::LoadLittleEndian<std::uint32_t>(pe_image.data() + opt_offset + 16U);
  out->image_base =
      xello::base::LoadLittleEndian<std::uint32_t>(pe_image.data() + opt_offset + 28U);
  const auto num_data_dirs =
      xello::base::LoadLittleEndian<std::uint32_t>(pe_image.data() + opt_offset + 92U);

  const auto read_dir = [&](std::uint32_t idx, std::uint32_t* out_rva,
                            std::uint32_t* out_size) noexcept -> bool {
    const std::size_t off = opt_offset + 96U + (static_cast<std::size_t>(idx) * 8U);
    if (idx >= num_data_dirs || off + 8U > opt_offset + opt_header_size) {
      *out_rva = 0U;
      *out_size = 0U;
      return false;
    }
    *out_rva = xello::base::LoadLittleEndian<std::uint32_t>(pe_image.data() + off);
    *out_size = xello::base::LoadLittleEndian<std::uint32_t>(pe_image.data() + off + 4U);
    return *out_rva != 0U && *out_size != 0U;
  };

  (void)read_dir(3U, &out->pdata_rva, &out->pdata_size);
  (void)read_dir(5U, &out->reloc_rva, &out->reloc_size);
  (void)read_dir(9U, &out->tls_rva, &out->tls_size);

  if (out->pdata_rva == 0U || out->pdata_size == 0U) {
    for (std::uint16_t i = 0U; i < num_sections; ++i) {
      const std::byte* sec_ptr =
          pe_image.data() + sec_table_offset + (static_cast<std::size_t>(i) * 40U);
      const auto* name_chars = reinterpret_cast<const char*>(sec_ptr);
      std::size_t name_len = 0U;
      while (name_len < 8U && name_chars[name_len] != '\0') {
        ++name_len;
      }
      if (EqualsIgnoreCaseAscii(std::string_view(name_chars, name_len), ".pdata")) {
        const auto vsize = xello::base::LoadLittleEndian<std::uint32_t>(sec_ptr + 8U);
        const auto vaddr = xello::base::LoadLittleEndian<std::uint32_t>(sec_ptr + 12U);
        const auto rsize = xello::base::LoadLittleEndian<std::uint32_t>(sec_ptr + 16U);
        out->pdata_rva = vaddr;
        out->pdata_size = (vsize != 0U) ? vsize : rsize;
        break;
      }
    }
  }
  return true;
}

// Allocates a conflict-free 64 KiB-aligned guest VA range inside TitleHeap ([0x80000000,
// 0xA0000000)) so relocated DLLs remain inside A64CodeCache's fast indirection table and
// k_abi_vlow_max (0x9FFEFFFF) while never colliding with kernel heap or already-mapped modules.
[[nodiscard]] std::uint32_t AllocateRelocatedModuleRange(xello::memory::Memory& memory,
                                                         std::uint32_t preferred_base,
                                                         std::uint32_t mapped_size) {
  if (mapped_size == 0U) {
    return 0U;
  }
  constexpr std::uint32_t k_align_64k = xello::memory::guest_page_size_64k;
  constexpr std::uint32_t k_pref_min = 0x82000000U;
  constexpr std::uint32_t k_pref_max = 0x9FFF0000U;
  constexpr std::uint32_t k_default_dll_band = 0x84000000U;

  const auto try_scan = [&](std::uint32_t start_va, std::uint32_t end_va) -> std::uint32_t {
    if (start_va >= end_va || static_cast<std::uint64_t>(mapped_size) > (end_va - start_va)) {
      return 0U;
    }
    auto cand = xello::base::AlignUp<std::uint64_t>(start_va, k_align_64k);
    while (cand + static_cast<std::uint64_t>(mapped_size) <= static_cast<std::uint64_t>(end_va)) {
      const auto cand32 = static_cast<std::uint32_t>(cand);
      if (!memory.shadow_page_table().LoadAddress(cand32).IsAllocated() &&
          memory.AllocateAt(cand32, mapped_size, xello::memory::PageAccess::kReadWrite)) {
        return cand32;
      }
      cand += k_align_64k;
    }
    return 0U;
  };

  if (preferred_base >= k_pref_min && preferred_base < k_pref_max) {
    const auto aligned_pref = xello::base::AlignUp<std::uint64_t>(preferred_base, k_align_64k);
    if (aligned_pref + k_align_64k < k_pref_max) {
      if (const std::uint32_t hi =
              try_scan(static_cast<std::uint32_t>(aligned_pref + k_align_64k), k_pref_max);
          hi != 0U) {
        return hi;
      }
    }
    if (aligned_pref > k_pref_min) {
      if (const std::uint32_t lo = try_scan(k_pref_min, static_cast<std::uint32_t>(aligned_pref));
          lo != 0U) {
        return lo;
      }
    }
  } else {
    if (const std::uint32_t dll_band = try_scan(k_default_dll_band, k_pref_max); dll_band != 0U) {
      return dll_band;
    }
    if (const std::uint32_t low_band = try_scan(k_pref_min, k_default_dll_band); low_band != 0U) {
      return low_band;
    }
  }

  return memory.title_heap().Allocate(mapped_size, k_align_64k,
                                      xello::memory::PageAccess::kReadWrite);
}

// Applies PE32 PowerPC base relocations from IMAGE_DIRECTORY_ENTRY_BASERELOC (DataDirectory[5])
// onto big-endian 16/32/64-bit target words in `pe_image`. Records every RVA modified by HIGHLOW
// so subsequent metadata relocation never double-relocates fields already covered by `.reloc`.
[[nodiscard]] bool ApplyPeBaseRelocations(std::span<std::byte> pe_image, std::uint32_t reloc_rva,
                                          std::uint32_t reloc_size, std::uint32_t delta,
                                          std::unordered_set<std::uint32_t>* out_highlow_rvas,
                                          std::size_t* out_fixup_count, std::string* out_error) {
  if (out_highlow_rvas != nullptr) {
    out_highlow_rvas->clear();
  }
  if (out_fixup_count != nullptr) {
    *out_fixup_count = 0U;
  }
  if (reloc_rva == 0U || reloc_size < 8U ||
      static_cast<std::uint64_t>(reloc_rva) + reloc_size > pe_image.size()) {
    if (out_error != nullptr) {
      *out_error = "PE32 base relocation directory (DataDirectory[5]) is missing or out of bounds";
    }
    return false;
  }

  std::size_t fixups = 0U;
  std::size_t block_off = 0U;
  while (block_off + 8U <= reloc_size) {
    const std::byte* block_ptr = pe_image.data() + reloc_rva + block_off;
    const auto page_rva = xello::base::LoadLittleEndian<std::uint32_t>(block_ptr + 0U);
    const auto block_size = xello::base::LoadLittleEndian<std::uint32_t>(block_ptr + 4U);
    if (block_size == 0U) {
      break;
    }
    if (block_size < 8U || (block_size & 1U) != 0U ||
        static_cast<std::uint64_t>(block_off) + block_size > reloc_size) {
      if (out_error != nullptr) {
        *out_error = "Malformed IMAGE_BASE_RELOCATION block size in PE32 DataDirectory[5]";
      }
      return false;
    }

    std::size_t entry_off = 8U;
    while (entry_off < block_size) {
      const auto raw_entry = xello::base::LoadLittleEndian<std::uint16_t>(block_ptr + entry_off);
      entry_off += 2U;
      const auto raw_u32 = static_cast<std::uint32_t>(raw_entry);
      const auto reloc_type = static_cast<std::uint16_t>((raw_u32 >> 12U) & 0xFU);
      const auto page_off = raw_u32 & 0x0FFFU;
      const std::uint64_t target_rva = static_cast<std::uint64_t>(page_rva) + page_off;

      switch (reloc_type) {
        case image_rel_based_absolute:
          break;

        case image_rel_based_high: {
          if (target_rva + 2ULL > pe_image.size()) {
            if (out_error != nullptr) {
              *out_error = "IMAGE_REL_BASED_HIGH target RVA exceeds PE32 image bounds";
            }
            return false;
          }
          const auto orig_hi =
              xello::base::LoadBigEndian<std::uint16_t>(pe_image.data() + target_rva);
          const std::uint32_t full = (static_cast<std::uint32_t>(orig_hi) << 16U) + delta;
          xello::base::StoreBigEndian<std::uint16_t>(pe_image.data() + target_rva,
                                                     static_cast<std::uint16_t>(full >> 16U));
          ++fixups;
          break;
        }

        case image_rel_based_low: {
          if (target_rva + 2ULL > pe_image.size()) {
            if (out_error != nullptr) {
              *out_error = "IMAGE_REL_BASED_LOW target RVA exceeds PE32 image bounds";
            }
            return false;
          }
          const auto orig_lo =
              xello::base::LoadBigEndian<std::uint16_t>(pe_image.data() + target_rva);
          const auto patched_lo =
              static_cast<std::uint16_t>((static_cast<std::uint32_t>(orig_lo) + delta) & 0xFFFFU);
          xello::base::StoreBigEndian<std::uint16_t>(pe_image.data() + target_rva, patched_lo);
          ++fixups;
          break;
        }

        case image_rel_based_highlow: {
          if (target_rva + 4ULL > pe_image.size()) {
            if (out_error != nullptr) {
              *out_error = "IMAGE_REL_BASED_HIGHLOW target RVA exceeds PE32 image bounds";
            }
            return false;
          }
          const auto orig_val =
              xello::base::LoadBigEndian<std::uint32_t>(pe_image.data() + target_rva);
          xello::base::StoreBigEndian<std::uint32_t>(pe_image.data() + target_rva,
                                                     orig_val + delta);
          if (out_highlow_rvas != nullptr) {
            out_highlow_rvas->insert(static_cast<std::uint32_t>(target_rva));
          }
          ++fixups;
          break;
        }

        case image_rel_based_highadj: {
          if (entry_off + 2U > block_size) {
            if (out_error != nullptr) {
              *out_error = "Truncated IMAGE_REL_BASED_HIGHADJ paired low-offset slot";
            }
            return false;
          }
          const auto low_signed = static_cast<std::int16_t>(
              xello::base::LoadLittleEndian<std::uint16_t>(block_ptr + entry_off));
          entry_off += 2U;
          if (target_rva + 2ULL > pe_image.size()) {
            if (out_error != nullptr) {
              *out_error = "IMAGE_REL_BASED_HIGHADJ target RVA exceeds PE32 image bounds";
            }
            return false;
          }
          const auto orig_hi =
              xello::base::LoadBigEndian<std::uint16_t>(pe_image.data() + target_rva);
          // Reconstruct original 32-bit EA `(orig_hi << 16) + sign_extend(low_signed)`, add
          // `delta`, and add `0x8000` so the upper 16 bits compensate for PowerPC sign-extended
          // low immediates (`addi`/`lwz`/`stw`).
          const std::uint32_t adjusted =
              (static_cast<std::uint32_t>(orig_hi) << 16U) +
              static_cast<std::uint32_t>(static_cast<std::int32_t>(low_signed)) + delta + 0x8000U;
          xello::base::StoreBigEndian<std::uint16_t>(pe_image.data() + target_rva,
                                                     static_cast<std::uint16_t>(adjusted >> 16U));
          ++fixups;
          break;
        }

        case image_rel_based_dir64: {
          if (target_rva + 8ULL > pe_image.size()) {
            if (out_error != nullptr) {
              *out_error = "IMAGE_REL_BASED_DIR64 target RVA exceeds PE32 image bounds";
            }
            return false;
          }
          const auto orig_val =
              xello::base::LoadBigEndian<std::uint64_t>(pe_image.data() + target_rva);
          const auto signed_delta64 = static_cast<std::uint64_t>(
              static_cast<std::int64_t>(static_cast<std::int32_t>(delta)));
          xello::base::StoreBigEndian<std::uint64_t>(pe_image.data() + target_rva,
                                                     orig_val + signed_delta64);
          ++fixups;
          break;
        }

        default:
          if (out_error != nullptr) {
            *out_error = std::format("Unsupported PE32 base relocation type {} at RVA 0x{:X}",
                                     reloc_type, target_rva);
          }
          return false;
      }
    }

    block_off += block_size;
  }

  if (out_fixup_count != nullptr) {
    *out_fixup_count = fixups;
  }
  return true;
}

void RelocateRawXexHeaderBytes(std::vector<std::byte>& raw_header, std::uint32_t preferred_base,
                               std::uint32_t actual_base, std::uint32_t image_size,
                               std::uint32_t delta) {
  if (raw_header.size() < sizeof(Xex2RawHeader)) {
    return;
  }
  const auto in_pref = [&](std::uint32_t va) noexcept {
    return va >= preferred_base &&
           static_cast<std::uint64_t>(va - preferred_base) < static_cast<std::uint64_t>(image_size);
  };

  const auto sec_off = xello::base::LoadBigEndian<std::uint32_t>(raw_header.data() + 0x10U);
  const auto opt_count = xello::base::LoadBigEndian<std::uint32_t>(raw_header.data() + 0x14U);

  if (static_cast<std::uint64_t>(sec_off) + sizeof(Xex2RawSecurityInfo) <= raw_header.size()) {
    xello::base::StoreBigEndian<std::uint32_t>(raw_header.data() + sec_off + 0x110U, actual_base);
    const auto exp_va =
        xello::base::LoadBigEndian<std::uint32_t>(raw_header.data() + sec_off + 0x160U);
    if (in_pref(exp_va)) {
      xello::base::StoreBigEndian<std::uint32_t>(raw_header.data() + sec_off + 0x160U,
                                                 exp_va + delta);
    }
  }

  const std::uint64_t table_bytes = static_cast<std::uint64_t>(opt_count) * 8ULL;
  if (sizeof(Xex2RawHeader) + table_bytes > raw_header.size()) {
    return;
  }

  for (std::uint32_t i = 0U; i < opt_count; ++i) {
    const std::size_t off = sizeof(Xex2RawHeader) + (static_cast<std::size_t>(i) * 8U);
    const auto key = xello::base::LoadBigEndian<std::uint32_t>(raw_header.data() + off);
    const auto val = xello::base::LoadBigEndian<std::uint32_t>(raw_header.data() + off + 4U);
    switch (static_cast<Xex2OptHeaderKey>(key)) {
      case Xex2OptHeaderKey::kImageBaseAddress:
        xello::base::StoreBigEndian<std::uint32_t>(raw_header.data() + off + 4U, actual_base);
        break;
      case Xex2OptHeaderKey::kEntryPoint:
        if (in_pref(val)) {
          xello::base::StoreBigEndian<std::uint32_t>(raw_header.data() + off + 4U, val + delta);
        }
        break;
      case Xex2OptHeaderKey::kTlsInfo:
        if (static_cast<std::uint64_t>(val) + sizeof(Xex2RawTlsInfo) <= raw_header.size()) {
          const auto raw_addr =
              xello::base::LoadBigEndian<std::uint32_t>(raw_header.data() + val + 4U);
          if (in_pref(raw_addr)) {
            xello::base::StoreBigEndian<std::uint32_t>(raw_header.data() + val + 4U,
                                                       raw_addr + delta);
          }
        }
        break;
      case Xex2OptHeaderKey::kResourceInfo:
        if (static_cast<std::uint64_t>(val) + 4ULL <= raw_header.size()) {
          const auto total_sz = xello::base::LoadBigEndian<std::uint32_t>(raw_header.data() + val);
          if (total_sz >= 4U && static_cast<std::uint64_t>(val) + total_sz <= raw_header.size()) {
            const std::size_t count =
                static_cast<std::size_t>(total_sz - 4U) / sizeof(Xex2RawResourceEntry);
            for (std::size_t r = 0U; r < count; ++r) {
              const std::size_t addr_off =
                  static_cast<std::size_t>(val) + 4U + (r * sizeof(Xex2RawResourceEntry)) + 8U;
              const auto res_va =
                  xello::base::LoadBigEndian<std::uint32_t>(raw_header.data() + addr_off);
              if (in_pref(res_va)) {
                xello::base::StoreBigEndian<std::uint32_t>(raw_header.data() + addr_off,
                                                           res_va + delta);
              }
            }
          }
        }
        break;
      case Xex2OptHeaderKey::kExportsByName:
        if (static_cast<std::uint64_t>(val) + sizeof(Xex2RawPeExportTable) <= raw_header.size()) {
          const auto exp_va = xello::base::LoadBigEndian<std::uint32_t>(raw_header.data() + val);
          if (in_pref(exp_va)) {
            xello::base::StoreBigEndian<std::uint32_t>(raw_header.data() + val, exp_va + delta);
          }
        }
        break;
      default:
        break;
    }
  }
}

void RelocateUnpatchedImageMetadata(std::span<std::byte> relocated_pe,
                                    const PeHeaderSummary& pe_hdr, std::uint32_t preferred_base,
                                    std::uint32_t actual_base, std::uint32_t delta,
                                    const std::unordered_set<std::uint32_t>& highlow_rvas,
                                    Xex2ParsedHeaders* headers, std::uint32_t* io_entry_point) {
  const auto in_pref = [&](std::uint32_t va) noexcept {
    return va >= preferred_base && static_cast<std::uint64_t>(va - preferred_base) <
                                       static_cast<std::uint64_t>(relocated_pe.size());
  };
  const auto in_pref_inclusive = [&](std::uint32_t va) noexcept {
    return va >= preferred_base && static_cast<std::uint64_t>(va - preferred_base) <=
                                       static_cast<std::uint64_t>(relocated_pe.size());
  };
  const auto in_actual = [&](std::uint32_t va) noexcept {
    return va >= actual_base && static_cast<std::uint64_t>(va - actual_base) <
                                    static_cast<std::uint64_t>(relocated_pe.size());
  };

  // 1. Update PE32 OptionalHeader.ImageBase to the relocated base address.
  xello::base::StoreLittleEndian<std::uint32_t>(relocated_pe.data() + pe_hdr.opt_offset + 28U,
                                                actual_base);

  // 2. Relocate .pdata begin_address + inline [fn_begin - 8] / [fn_begin - 4] SEH metadata
  //    whenever those slots were not already covered by IMAGE_REL_BASED_HIGHLOW.
  if (pe_hdr.pdata_rva != 0U && pe_hdr.pdata_size >= 8U && pe_hdr.pdata_rva < relocated_pe.size()) {
    const std::size_t clamped =
        std::min<std::size_t>(pe_hdr.pdata_size, relocated_pe.size() - pe_hdr.pdata_rva);
    const std::size_t count = clamped / 8U;
    for (std::size_t i = 0U; i < count; ++i) {
      const auto entry_rva = static_cast<std::uint32_t>(pe_hdr.pdata_rva + (i * 8U));
      auto begin_va = xello::base::LoadBigEndian<std::uint32_t>(relocated_pe.data() + entry_rva);
      if (!highlow_rvas.contains(entry_rva) && in_pref(begin_va)) {
        begin_va += delta;
        xello::base::StoreBigEndian<std::uint32_t>(relocated_pe.data() + entry_rva, begin_va);
      }
      const auto info =
          xello::base::LoadBigEndian<std::uint32_t>(relocated_pe.data() + entry_rva + 4U);
      const bool has_eh = ((info >> 31U) & 1U) != 0U;
      if (has_eh && in_actual(begin_va) && (begin_va - actual_base) >= 8U) {
        const std::uint32_t fn_rva = begin_va - actual_base;
        const std::uint32_t eh_ptr_rva = fn_rva - 8U;
        if (!highlow_rvas.contains(eh_ptr_rva)) {
          const auto eh_va =
              xello::base::LoadBigEndian<std::uint32_t>(relocated_pe.data() + eh_ptr_rva);
          if (in_pref(eh_va)) {
            xello::base::StoreBigEndian<std::uint32_t>(relocated_pe.data() + eh_ptr_rva,
                                                       eh_va + delta);
          }
        }
        const std::uint32_t eh_data_rva = fn_rva - 4U;
        if (!highlow_rvas.contains(eh_data_rva)) {
          const auto eh_data =
              xello::base::LoadBigEndian<std::uint32_t>(relocated_pe.data() + eh_data_rva);
          if (in_pref(eh_data)) {
            xello::base::StoreBigEndian<std::uint32_t>(relocated_pe.data() + eh_data_rva,
                                                       eh_data + delta);
          }
        }
      }
    }
  }

  // 3. Relocate PE32 DataDirectory[9] (IMAGE_TLS_DIRECTORY32) pointers + callback table entries
  //    whenever those slots were not already covered by IMAGE_REL_BASED_HIGHLOW.
  if (pe_hdr.tls_rva != 0U && pe_hdr.tls_size >= 12U &&
      static_cast<std::uint64_t>(pe_hdr.tls_rva) + 12ULL <= relocated_pe.size()) {
    const auto relocate_tls_ptr = [&](std::uint32_t field_rva, bool inclusive_end) {
      if (highlow_rvas.contains(field_rva) ||
          static_cast<std::uint64_t>(field_rva) + 4ULL > relocated_pe.size()) {
        return;
      }
      const auto match = [&](std::uint32_t va) noexcept {
        return inclusive_end ? in_pref_inclusive(va) : in_pref(va);
      };
      const auto be_va = xello::base::LoadBigEndian<std::uint32_t>(relocated_pe.data() + field_rva);
      if (match(be_va)) {
        xello::base::StoreBigEndian<std::uint32_t>(relocated_pe.data() + field_rva, be_va + delta);
        return;
      }
      const auto le_va =
          xello::base::LoadLittleEndian<std::uint32_t>(relocated_pe.data() + field_rva);
      if (match(le_va)) {
        xello::base::StoreLittleEndian<std::uint32_t>(relocated_pe.data() + field_rva,
                                                      le_va + delta);
      }
    };

    relocate_tls_ptr(pe_hdr.tls_rva + 0x00U, false);  // StartAddressOfRawData
    relocate_tls_ptr(pe_hdr.tls_rva + 0x04U, true);   // EndAddressOfRawData
    relocate_tls_ptr(pe_hdr.tls_rva + 0x08U, false);  // AddressOfIndex
    if (pe_hdr.tls_size >= 16U &&
        static_cast<std::uint64_t>(pe_hdr.tls_rva) + 16ULL <= relocated_pe.size()) {
      relocate_tls_ptr(pe_hdr.tls_rva + 0x0CU, false);  // AddressOfCallBacks
      const auto be_cb =
          xello::base::LoadBigEndian<std::uint32_t>(relocated_pe.data() + pe_hdr.tls_rva + 0x0CU);
      const auto le_cb = xello::base::LoadLittleEndian<std::uint32_t>(relocated_pe.data() +
                                                                      pe_hdr.tls_rva + 0x0CU);
      std::uint32_t cb_table_va = 0U;
      if (in_actual(be_cb)) {
        cb_table_va = be_cb;
      } else if (in_actual(le_cb)) {
        cb_table_va = le_cb;
      }
      if (cb_table_va != 0U) {
        constexpr std::size_t k_max_tls_callbacks = 64U;
        std::uint32_t rva = cb_table_va - actual_base;
        for (std::size_t i = 0U; i < k_max_tls_callbacks &&
                                 static_cast<std::uint64_t>(rva) + 4ULL <= relocated_pe.size();
             ++i, rva += 4U) {
          const auto raw = xello::base::LoadBigEndian<std::uint32_t>(relocated_pe.data() + rva);
          if (raw == 0U) {
            break;
          }
          relocate_tls_ptr(rva, false);
        }
      }
    }
  }

  // 4. Relocate XEX2 SecurityInfo.export_table VA and its in-image base-address field (+0x20).
  if (in_pref(headers->security_info.export_table)) {
    const std::uint32_t exp_rva = headers->security_info.export_table - preferred_base;
    headers->security_info.export_table += delta;
    if (static_cast<std::uint64_t>(exp_rva) + 0x2CULL <= relocated_pe.size()) {
      const auto raw_img_base =
          xello::base::LoadBigEndian<std::uint32_t>(relocated_pe.data() + exp_rva + 0x20U);
      if (raw_img_base == (preferred_base >> 16U) && (actual_base & 0xFFFFU) == 0U) {
        xello::base::StoreBigEndian<std::uint32_t>(relocated_pe.data() + exp_rva + 0x20U,
                                                   actual_base >> 16U);
      } else if (raw_img_base == preferred_base) {
        xello::base::StoreBigEndian<std::uint32_t>(relocated_pe.data() + exp_rva + 0x20U,
                                                   actual_base);
      }
    }
  }

  // 5. Relocate parsed XEX2 header metadata coherently with actual_base.
  if (headers->original_base_address == 0U) {
    headers->original_base_address = preferred_base;
  }
  headers->image_base_address = actual_base;
  headers->security_info.load_address = actual_base;
  if (io_entry_point != nullptr && in_pref(*io_entry_point)) {
    *io_entry_point += delta;
  }
  if (headers->pe_export_table.has_value() && in_pref(headers->pe_export_table->address)) {
    headers->pe_export_table->address += delta;
  }
  if (headers->tls_info.has_value() && in_pref(headers->tls_info->raw_data_address)) {
    headers->tls_info->raw_data_address += delta;
  }
  for (Xex2ResourceEntry& res : headers->resources) {
    if (in_pref(res.address)) {
      res.address += delta;
    }
  }
  for (Xex2ImportLibraryHeader& lib : headers->import_libraries.libraries) {
    for (std::uint32_t& rec_va : lib.records) {
      if (in_pref(rec_va)) {
        rec_va += delta;
      }
    }
  }
}

[[nodiscard]] bool ParsePeImageMetadata(std::span<const std::byte> pe_image,
                                        std::uint32_t* io_base_address,
                                        std::uint32_t* io_entry_point,
                                        const Xex2ParsedHeaders& headers,
                                        std::vector<PeSectionInfo>* out_sections,
                                        std::vector<PdataFunction>* out_pdata,
                                        std::vector<XexExportEntry>* out_exports,
                                        PeTlsDirectoryData* out_tls_dir, std::string* out_error) {
  out_sections->clear();
  out_pdata->clear();
  out_exports->clear();
  if (out_tls_dir != nullptr) {
    *out_tls_dir = PeTlsDirectoryData{};
  }

  if (!HasValidPeMagic(pe_image)) {
    if (out_error != nullptr) {
      *out_error = "Decompressed image lacks valid PE32 MZ/PE signature";
    }
    return false;
  }

  const auto pe_offset = xello::base::LoadLittleEndian<std::uint32_t>(pe_image.data() + 0x3CU);
  const std::size_t coff_offset = static_cast<std::size_t>(pe_offset) + 4U;
  if (coff_offset + 20U > pe_image.size()) {
    if (out_error != nullptr) {
      *out_error = "Truncated COFF file header";
    }
    return false;
  }

  const auto num_sections =
      xello::base::LoadLittleEndian<std::uint16_t>(pe_image.data() + coff_offset + 2U);
  const auto opt_header_size =
      xello::base::LoadLittleEndian<std::uint16_t>(pe_image.data() + coff_offset + 16U);

  const std::size_t opt_offset = coff_offset + 20U;
  if (opt_header_size < 96U || opt_offset + opt_header_size > pe_image.size()) {
    if (out_error != nullptr) {
      *out_error = "Truncated PE32 optional header";
    }
    return false;
  }

  const auto opt_magic = xello::base::LoadLittleEndian<std::uint16_t>(pe_image.data() + opt_offset);
  if (opt_magic != pe_opt_magic32) {
    if (out_error != nullptr) {
      *out_error = "Unsupported PE optional header magic (expected PE32 0x010B)";
    }
    return false;
  }

  const auto pe_entry_rva =
      xello::base::LoadLittleEndian<std::uint32_t>(pe_image.data() + opt_offset + 16U);
  const auto pe_image_base =
      xello::base::LoadLittleEndian<std::uint32_t>(pe_image.data() + opt_offset + 28U);
  const auto num_data_dirs =
      xello::base::LoadLittleEndian<std::uint32_t>(pe_image.data() + opt_offset + 92U);

  if (*io_base_address == 0U) {
    *io_base_address = pe_image_base;
  }
  if (*io_entry_point == 0U && pe_entry_rva != 0U) {
    *io_entry_point = *io_base_address + pe_entry_rva;
  }
  const std::uint32_t base_addr = *io_base_address;

  const auto read_data_dir = [&](std::uint32_t index, std::uint32_t* out_rva,
                                 std::uint32_t* out_size) -> bool {
    const std::size_t dir_off = opt_offset + 96U + (static_cast<std::size_t>(index) * 8U);
    if (index >= num_data_dirs || dir_off + 8U > opt_offset + opt_header_size) {
      *out_rva = 0U;
      *out_size = 0U;
      return false;
    }
    *out_rva = xello::base::LoadLittleEndian<std::uint32_t>(pe_image.data() + dir_off);
    *out_size = xello::base::LoadLittleEndian<std::uint32_t>(pe_image.data() + dir_off + 4U);
    return *out_rva != 0U && *out_size != 0U;
  };

  // Parse PE section headers.
  const std::size_t sec_table_offset = opt_offset + opt_header_size;
  if (sec_table_offset + (static_cast<std::size_t>(num_sections) * 40U) > pe_image.size()) {
    if (out_error != nullptr) {
      *out_error = "PE section header table exceeds image size";
    }
    return false;
  }

  std::uint32_t pdata_section_rva = 0U;
  std::uint32_t pdata_section_size = 0U;

  out_sections->reserve(num_sections);
  for (std::uint16_t i = 0U; i < num_sections; ++i) {
    const std::byte* sec_ptr =
        pe_image.data() + sec_table_offset + (static_cast<std::size_t>(i) * 40U);
    const auto* name_chars = reinterpret_cast<const char*>(sec_ptr);
    std::size_t name_len = 0U;
    while (name_len < 8U && name_chars[name_len] != '\0') {
      ++name_len;
    }
    PeSectionInfo sec{};
    sec.name = std::string(name_chars, name_len);
    sec.virtual_size = xello::base::LoadLittleEndian<std::uint32_t>(sec_ptr + 8U);
    sec.virtual_address = xello::base::LoadLittleEndian<std::uint32_t>(sec_ptr + 12U);
    sec.raw_data_size = xello::base::LoadLittleEndian<std::uint32_t>(sec_ptr + 16U);
    sec.raw_data_offset = xello::base::LoadLittleEndian<std::uint32_t>(sec_ptr + 20U);
    sec.characteristics = xello::base::LoadLittleEndian<std::uint32_t>(sec_ptr + 36U);
    sec.guest_address = base_addr + sec.virtual_address;
    sec.page_access = SectionCharacteristicsToAccess(sec.characteristics);

    if (EqualsIgnoreCaseAscii(sec.name, ".pdata")) {
      pdata_section_rva = sec.virtual_address;
      pdata_section_size = sec.virtual_size != 0U ? sec.virtual_size : sec.raw_data_size;
    }

    out_sections->push_back(std::move(sec));
  }

  // Parse Xbox 360 .pdata (Exception Directory, DataDirectory[3], big-endian 8-byte entries).
  std::uint32_t pdata_rva = 0U;
  std::uint32_t pdata_size = 0U;
  if (!read_data_dir(3U, &pdata_rva, &pdata_size)) {
    pdata_rva = pdata_section_rva;
    pdata_size = pdata_section_size;
  }

  if (pdata_rva != 0U && pdata_size >= 8U && pdata_rva < pe_image.size()) {
    const std::size_t clamped_size = std::min<std::size_t>(pdata_size, pe_image.size() - pdata_rva);
    const std::size_t entry_count = clamped_size / 8U;
    out_pdata->reserve(entry_count);
    for (std::size_t i = 0U; i < entry_count; ++i) {
      const std::byte* e = pe_image.data() + pdata_rva + (i * 8U);
      const auto begin_addr = xello::base::LoadBigEndian<std::uint32_t>(e);
      const auto info = xello::base::LoadBigEndian<std::uint32_t>(e + 4U);
      if (begin_addr == 0U) {
        continue;
      }
      if (begin_addr < base_addr ||
          static_cast<std::uint64_t>(begin_addr - base_addr) >= pe_image.size()) {
        continue;
      }
      const auto prolog_insns = static_cast<std::uint8_t>(info & 0xFFU);
      const std::uint32_t func_insns = (info >> 8U) & 0x3FFFFFU;
      out_pdata->push_back(PdataFunction{
          .begin_address = begin_addr,
          .end_address = begin_addr + (func_insns * 4U),
          .prolog_length_insns = prolog_insns,
          .function_length_insns = func_insns,
          .is_32bit = ((info >> 30U) & 1U) != 0U,
          .has_exception_handler = ((info >> 31U) & 1U) != 0U,
      });
    }
  }

  // Parse exports: 1) XEX2 SecurityInfo.export_table (big-endian ordinal table)
  std::unordered_map<std::uint16_t, std::size_t> export_by_ordinal;
  const std::uint32_t xex_exp_va = headers.security_info.export_table;
  if (xex_exp_va >= base_addr) {
    const auto exp_rva = static_cast<std::size_t>(xex_exp_va - base_addr);
    if (exp_rva + 0x2CU <= pe_image.size()) {
      const std::byte* tbl = pe_image.data() + exp_rva;
      const auto raw_img_base = xello::base::LoadBigEndian<std::uint32_t>(tbl + 0x20U);
      const auto exp_count = xello::base::LoadBigEndian<std::uint32_t>(tbl + 0x24U);
      const auto exp_base = xello::base::LoadBigEndian<std::uint32_t>(tbl + 0x28U);
      const std::uint32_t addr_base =
          (raw_img_base == 0U) ? base_addr
                               : ((raw_img_base <= 0xFFFFU) ? (raw_img_base << 16U) : raw_img_base);

      if (exp_count <= 65535U &&
          exp_rva + 0x2CU + (static_cast<std::size_t>(exp_count) * 4U) <= pe_image.size()) {
        out_exports->reserve(exp_count);
        for (std::uint32_t i = 0U; i < exp_count; ++i) {
          const auto ord_offset = xello::base::LoadBigEndian<std::uint32_t>(
              tbl + 0x2CU + (static_cast<std::size_t>(i) * 4U));
          if (ord_offset == 0U) {
            continue;
          }
          const auto ordinal = static_cast<std::uint16_t>(exp_base + i);
          export_by_ordinal[ordinal] = out_exports->size();
          out_exports->push_back(XexExportEntry{
              .ordinal = ordinal,
              .name = {},
              .guest_address = addr_base + ord_offset,
              .is_variable = false,
          });
        }
      }
    }
  }

  // Parse exports: 2) PE32 IMAGE_EXPORT_DIRECTORY (DataDirectory[0] or kExportsByName)
  std::uint32_t pe_exp_rva = 0U;
  std::uint32_t pe_exp_size = 0U;
  if (!read_data_dir(0U, &pe_exp_rva, &pe_exp_size) && headers.pe_export_table.has_value()) {
    const std::uint32_t opt_addr = headers.pe_export_table->address;
    if (opt_addr >= base_addr) {
      pe_exp_rva = opt_addr - base_addr;
    } else {
      pe_exp_rva = opt_addr;
    }
    pe_exp_size = headers.pe_export_table->size;
  }

  if (pe_exp_rva != 0U && static_cast<std::size_t>(pe_exp_rva) + 40U <= pe_image.size()) {
    const std::byte* dir = pe_image.data() + pe_exp_rva;
    const auto ord_base = xello::base::LoadLittleEndian<std::uint32_t>(dir + 16U);
    const auto num_funcs = xello::base::LoadLittleEndian<std::uint32_t>(dir + 20U);
    const auto num_names = xello::base::LoadLittleEndian<std::uint32_t>(dir + 24U);
    const auto raw_funcs_rva = xello::base::LoadLittleEndian<std::uint32_t>(dir + 28U);
    const auto raw_names_rva = xello::base::LoadLittleEndian<std::uint32_t>(dir + 32U);
    const auto raw_name_ords_rva = xello::base::LoadLittleEndian<std::uint32_t>(dir + 36U);

    // Xbox 360 `imagexex` DLLs (e.g. XNA `HostLoader.dll`) emit `IMAGE_EXPORT_DIRECTORY`
    // sub-table offsets (`AddressOfFunctions`, `AddressOfNames`, `AddressOfNameOrdinals`, and
    // `Names[i]`) relative to `pe_exp_rva` (starting at `0x28` = 40 bytes) rather than
    // ImageBase-relative RVAs, whereas `Functions[i]` remains an ImageBase-relative RVA.
    const bool dir_relative =
        pe_exp_size > 40U &&
        ((raw_funcs_rva >= 40U && raw_funcs_rva < pe_exp_rva && raw_funcs_rva < pe_exp_size) ||
         (raw_names_rva >= 40U && raw_names_rva < pe_exp_rva && raw_names_rva < pe_exp_size));
    const auto resolve_dir_rva = [&](std::uint32_t raw_rva) noexcept -> std::uint32_t {
      if (raw_rva == 0U) {
        return 0U;
      }
      if (dir_relative && raw_rva < pe_exp_size) {
        return pe_exp_rva + raw_rva;
      }
      return raw_rva;
    };
    const std::uint32_t funcs_rva = resolve_dir_rva(raw_funcs_rva);
    const std::uint32_t names_rva = resolve_dir_rva(raw_names_rva);
    const std::uint32_t name_ords_rva = resolve_dir_rva(raw_name_ords_rva);

    if (num_funcs <= 65535U && funcs_rva != 0U &&
        static_cast<std::uint64_t>(funcs_rva) + (static_cast<std::uint64_t>(num_funcs) * 4ULL) <=
            pe_image.size()) {
      for (std::uint32_t i = 0U; i < num_funcs; ++i) {
        const auto fn_rva = xello::base::LoadLittleEndian<std::uint32_t>(
            pe_image.data() + funcs_rva + (static_cast<std::size_t>(i) * 4U));
        if (fn_rva == 0U) {
          continue;
        }
        const auto ordinal = static_cast<std::uint16_t>(ord_base + i);
        if (!export_by_ordinal.contains(ordinal)) {
          export_by_ordinal[ordinal] = out_exports->size();
          out_exports->push_back(XexExportEntry{
              .ordinal = ordinal,
              .name = {},
              .guest_address = base_addr + fn_rva,
              .is_variable = false,
          });
        }
      }
    }

    if (num_names <= 65535U && names_rva != 0U && name_ords_rva != 0U &&
        static_cast<std::uint64_t>(names_rva) + (static_cast<std::uint64_t>(num_names) * 4ULL) <=
            pe_image.size() &&
        static_cast<std::uint64_t>(name_ords_rva) +
                (static_cast<std::uint64_t>(num_names) * 2ULL) <=
            pe_image.size()) {
      for (std::uint32_t i = 0U; i < num_names; ++i) {
        const auto raw_name_rva = xello::base::LoadLittleEndian<std::uint32_t>(
            pe_image.data() + names_rva + (static_cast<std::size_t>(i) * 4U));
        const std::uint32_t name_rva = resolve_dir_rva(raw_name_rva);
        const auto ord_idx = xello::base::LoadLittleEndian<std::uint16_t>(
            pe_image.data() + name_ords_rva + (static_cast<std::size_t>(i) * 2U));
        const auto ordinal = static_cast<std::uint16_t>(ord_base + ord_idx);
        if (name_rva < pe_image.size()) {
          const auto* chars = reinterpret_cast<const char*>(pe_image.data() + name_rva);
          const std::size_t max_len = std::min<std::size_t>(256U, pe_image.size() - name_rva);
          std::size_t len = 0U;
          while (len < max_len && chars[len] != '\0') {
            ++len;
          }
          if (const auto it = export_by_ordinal.find(ordinal); it != export_by_ordinal.end()) {
            (*out_exports)[it->second].name.assign(chars, len);
          }
        }
      }
    }
  }

  // Parse PE32 IMAGE_TLS_DIRECTORY32 (DataDirectory[9]) raw data bounds (+0x00/+0x04),
  // AddressOfIndex (+0x08), AddressOfCallBacks (+0x0C), and SizeOfZeroFill (+0x10) (`[S7-KRN-04]`,
  // `[P1-LDR-02]`).
  if (out_tls_dir != nullptr) {
    std::uint32_t tls_dir_rva = 0U;
    std::uint32_t tls_dir_size = 0U;
    if (read_data_dir(9U, &tls_dir_rva, &tls_dir_size) && tls_dir_size >= 12U &&
        static_cast<std::uint64_t>(tls_dir_rva) + 12ULL <= pe_image.size()) {
      const std::byte* tls_dir = pe_image.data() + tls_dir_rva;
      const auto in_image = [&](std::uint32_t va) noexcept {
        return va >= base_addr &&
               static_cast<std::uint64_t>(va - base_addr) + 4ULL <= pe_image.size();
      };
      const auto in_image_inclusive = [&](std::uint32_t va) noexcept {
        return va >= base_addr && static_cast<std::uint64_t>(va - base_addr) <= pe_image.size();
      };

      bool dir_is_be = true;
      const auto be_start = xello::base::LoadBigEndian<std::uint32_t>(tls_dir + 0U);
      const auto le_start = xello::base::LoadLittleEndian<std::uint32_t>(tls_dir + 0U);
      const auto be_end = xello::base::LoadBigEndian<std::uint32_t>(tls_dir + 4U);
      const auto le_end = xello::base::LoadLittleEndian<std::uint32_t>(tls_dir + 4U);
      if (in_image(be_start) && in_image_inclusive(be_end) && be_end >= be_start) {
        out_tls_dir->start_raw_data_va = be_start;
        out_tls_dir->end_raw_data_va = be_end;
        dir_is_be = true;
      } else if (in_image(le_start) && in_image_inclusive(le_end) && le_end >= le_start) {
        out_tls_dir->start_raw_data_va = le_start;
        out_tls_dir->end_raw_data_va = le_end;
        dir_is_be = false;
      }

      const auto be_idx_va = xello::base::LoadBigEndian<std::uint32_t>(tls_dir + 8U);
      const auto le_idx_va = xello::base::LoadLittleEndian<std::uint32_t>(tls_dir + 8U);
      if (in_image(be_idx_va)) {
        out_tls_dir->address_of_index_va = be_idx_va;
      } else if (in_image(le_idx_va)) {
        out_tls_dir->address_of_index_va = le_idx_va;
      }

      if (tls_dir_size >= 16U &&
          static_cast<std::uint64_t>(tls_dir_rva) + 16ULL <= pe_image.size()) {
        const auto be_cb_va = xello::base::LoadBigEndian<std::uint32_t>(tls_dir + 12U);
        const auto le_cb_va = xello::base::LoadLittleEndian<std::uint32_t>(tls_dir + 12U);
        std::uint32_t cb_table_va = 0U;
        if (in_image(be_cb_va)) {
          cb_table_va = be_cb_va;
        } else if (in_image(le_cb_va)) {
          cb_table_va = le_cb_va;
        }
        if (cb_table_va != 0U) {
          constexpr std::size_t k_max_tls_callbacks = 64U;
          auto rva = static_cast<std::size_t>(cb_table_va - base_addr);
          for (std::size_t i = 0U; i < k_max_tls_callbacks && (rva + 4U) <= pe_image.size();
               ++i, rva += 4U) {
            const auto be_fn = xello::base::LoadBigEndian<std::uint32_t>(pe_image.data() + rva);
            const auto le_fn = xello::base::LoadLittleEndian<std::uint32_t>(pe_image.data() + rva);
            if (be_fn == 0U) {
              break;
            }
            if (in_image(be_fn)) {
              out_tls_dir->callbacks.push_back(be_fn);
            } else if (in_image(le_fn)) {
              out_tls_dir->callbacks.push_back(le_fn);
            } else {
              break;
            }
          }
        }
      }

      if (tls_dir_size >= 20U &&
          static_cast<std::uint64_t>(tls_dir_rva) + 20ULL <= pe_image.size()) {
        const auto zf = dir_is_be ? xello::base::LoadBigEndian<std::uint32_t>(tls_dir + 16U)
                                  : xello::base::LoadLittleEndian<std::uint32_t>(tls_dir + 16U);
        constexpr std::uint32_t k_max_tls_zero_fill = 16U * 1024U * 1024U;
        if (zf <= k_max_tls_zero_fill) {
          out_tls_dir->size_of_zero_fill = zf;
        }
      }
    }
  }

  return true;
}

void ExtractXexImports(std::span<const std::byte> pe_image, std::uint32_t base_address,
                       const Xex2ImportLibraries& import_libs,
                       std::vector<XexImportEntry>* out_imports) {
  out_imports->clear();

  const auto read_image_be32 = [&](std::uint32_t guest_va, std::uint32_t* out_val) -> bool {
    if (guest_va < base_address) {
      return false;
    }
    const auto rva = static_cast<std::size_t>(guest_va - base_address);
    if (rva + 4U > pe_image.size()) {
      return false;
    }
    *out_val = xello::base::LoadBigEndian<std::uint32_t>(pe_image.data() + rva);
    return true;
  };

  for (const auto& lib : import_libs.libraries) {
    const auto& recs = lib.records;
    for (std::size_t i = 0U; i < recs.size(); ++i) {
      const std::uint32_t va = recs[i];
      std::uint32_t val = 0U;
      if (!read_image_be32(va, &val)) {
        continue;
      }

      const auto type = static_cast<std::uint8_t>((val >> 24U) & 0xFFU);
      const auto ordinal = static_cast<std::uint16_t>(val & 0xFFFFU);

      if (type == 0x00U) {
        // Check if immediately paired with a type 0x01 PPC thunk record for the same ordinal.
        std::uint32_t thunk_va = 0U;
        if ((i + 1U) < recs.size()) {
          std::uint32_t next_val = 0U;
          if (read_image_be32(recs[i + 1U], &next_val)) {
            const auto next_type = static_cast<std::uint8_t>((next_val >> 24U) & 0xFFU);
            const auto next_ord = static_cast<std::uint16_t>(next_val & 0xFFFFU);
            if (next_type == 0x01U && next_ord == ordinal) {
              thunk_va = recs[i + 1U];
              ++i;
            }
          }
        }
        out_imports->push_back(XexImportEntry{
            .library_name = lib.name,
            .ordinal = ordinal,
            .thunk_guest_addr = thunk_va,
            .table_guest_addr = va,
            .is_variable = (thunk_va == 0U),
            .resolved = false,
            .resolved_name = {},
            .resolved_target_addr = 0U,
        });
      } else if (type == 0x01U) {
        out_imports->push_back(XexImportEntry{
            .library_name = lib.name,
            .ordinal = ordinal,
            .thunk_guest_addr = va,
            .table_guest_addr = 0U,
            .is_variable = false,
            .resolved = false,
            .resolved_name = {},
            .resolved_target_addr = 0U,
        });
      }
    }
  }
}

void ApplySectionProtections(xello::memory::Memory& memory, std::uint32_t base_address,
                             std::uint32_t mapped_size, const std::vector<PeSectionInfo>& sections,
                             const std::vector<Xex2PageDescriptor>& page_descriptors,
                             std::uint32_t xex_page_size,
                             const std::vector<Xex2ResourceEntry>& resources) {
  const std::uint32_t page_count = mapped_size / xello::memory::guest_page_size_4k;
  if (page_count == 0U) {
    return;
  }

  // Default header pages to ReadOnly; union per-4 KiB page permissions across all sections so
  // sections sharing a 4 KiB boundary never lose write or execute permissions.
  std::vector<xello::memory::PageAccess> page_access(page_count,
                                                     xello::memory::PageAccess::kReadOnly);
  std::vector<bool> page_touched(page_count, false);

  const auto apply_range = [&](std::uint32_t range_va, std::uint64_t range_size,
                               xello::memory::PageAccess access) {
    if (range_size == 0ULL || range_va < base_address) {
      return;
    }
    const auto rel_start = static_cast<std::uint64_t>(range_va - base_address);
    if (rel_start >= mapped_size) {
      return;
    }
    const std::uint64_t rel_end =
        std::min<std::uint64_t>(rel_start + range_size, static_cast<std::uint64_t>(mapped_size));
    const auto first_page =
        static_cast<std::uint32_t>(rel_start / xello::memory::guest_page_size_4k);
    const auto last_page =
        static_cast<std::uint32_t>((rel_end - 1ULL) / xello::memory::guest_page_size_4k);

    for (std::uint32_t p = first_page; p <= last_page && p < page_count; ++p) {
      if (!page_touched[p]) {
        page_access[p] = access;
        page_touched[p] = true;
      } else {
        page_access[p] = xello::memory::CombinePageAccess(page_access[p], access);
      }
    }
  };

  constexpr std::uint32_t k_image_scn_mem_discardable = 0x02000000U;
  const auto overlaps_resource = [&](std::uint32_t va, std::uint32_t sz) -> bool {
    const std::uint64_t end = static_cast<std::uint64_t>(va) + static_cast<std::uint64_t>(sz);
    for (const auto& res : resources) {
      const std::uint64_t res_end =
          static_cast<std::uint64_t>(res.address) + static_cast<std::uint64_t>(res.size);
      if (res.size > 0U && static_cast<std::uint64_t>(va) < res_end &&
          static_cast<std::uint64_t>(res.address) < end) {
        return true;
      }
    }
    return false;
  };

  for (const auto& sec : sections) {
    const std::uint32_t sec_size = std::max(sec.virtual_size, sec.raw_data_size);
    if (sec_size == 0U || sec.guest_address < base_address) {
      continue;
    }
    // imagexex strips/overwrites IMAGE_SCN_MEM_DISCARDABLE sections (.XBLD, .reloc) with XEX2
    // resource/data sections (e.g., Halo 4's writable "01" resource at 0x84E20000..0x84E40000).
    // Never let stale discardable PE headers clamp overlapping XEX2 pages to ReadOnly.
    if ((sec.characteristics & k_image_scn_mem_discardable) != 0U &&
        (!page_descriptors.empty() || overlaps_resource(sec.guest_address, sec_size))) {
      continue;
    }
    apply_range(sec.guest_address, sec_size, sec.page_access);
  }

  // Apply authentic Xbox 360 XEX2 security page descriptors (low 2 bits of info:
  // 1 = Code, 2 = ReadWrite Data/Resource, 3 = ReadOnly Data; bit 3 = section/resource flag).
  if (!page_descriptors.empty() && xex_page_size > 0U) {
    auto cursor_va = static_cast<std::uint64_t>(base_address);
    for (const auto& pd : page_descriptors) {
      const std::uint64_t desc_bytes =
          static_cast<std::uint64_t>(pd.page_count) * static_cast<std::uint64_t>(xex_page_size);
      if (desc_bytes > 0ULL && cursor_va < 0x100000000ULL) {
        const auto raw_info = static_cast<std::uint8_t>(pd.info) & 0x3U;
        if (raw_info == 2U) {
          apply_range(static_cast<std::uint32_t>(cursor_va), desc_bytes,
                      xello::memory::PageAccess::kReadWrite);
        } else if (raw_info == 1U) {
          apply_range(static_cast<std::uint32_t>(cursor_va), desc_bytes,
                      xello::memory::PageAccess::kExecuteRead);
        } else if (raw_info == 3U) {
          apply_range(static_cast<std::uint32_t>(cursor_va), desc_bytes,
                      xello::memory::PageAccess::kReadOnly);
        }
      }
      cursor_va += desc_bytes;
    }
  }

  // Apply contiguous permission runs cleanly via Memory::Protect.
  std::uint32_t run_start = 0U;
  while (run_start < page_count) {
    const xello::memory::PageAccess access = page_access[run_start];
    std::uint32_t run_end = run_start + 1U;
    while (run_end < page_count && page_access[run_end] == access) {
      ++run_end;
    }
    const std::uint32_t addr = base_address + (run_start * xello::memory::guest_page_size_4k);
    const std::uint32_t size = (run_end - run_start) * xello::memory::guest_page_size_4k;
    (void)memory.Protect(addr, size, access);
    run_start = run_end;
  }
}

}  // namespace

XexLoadStatus DecompressXexLzx(std::span<const std::byte> lzx_stream, std::uint32_t window_size,
                               std::uint32_t uncompressed_size, std::vector<std::byte>* out_image,
                               std::string* out_error) {
  if (out_image == nullptr || uncompressed_size == 0U || uncompressed_size > max_image_size_bytes) {
    if (out_error != nullptr) {
      *out_error = "Invalid LZX decompression parameters";
    }
    return XexLoadStatus::kDecompressionFailed;
  }

  int window_bits = 15;
  if (window_size != 0U) {
    if (!std::has_single_bit(window_size) || window_size < (1U << 15U) ||
        window_size > (1U << 21U)) {
      if (out_error != nullptr) {
        *out_error = "Invalid LZX window_size (must be power of two in [32 KiB, 2 MiB])";
      }
      return XexLoadStatus::kDecompressionFailed;
    }
    window_bits = static_cast<int>(std::countr_zero(window_size));
  }

  out_image->assign(uncompressed_size, std::byte{0});

  struct mspack_system sys{};
  sys.open = nullptr;
  sys.close = nullptr;
  sys.read = &MspackMemoryRead;
  sys.write = &MspackMemoryWrite;
  sys.seek = nullptr;
  sys.tell = nullptr;
  sys.message = &MspackMessage;
  sys.alloc = &MspackAlloc;
  sys.free = &MspackFree;
  sys.copy = &MspackCopy;
  sys.null_ptr = nullptr;

  MspackMemoryFile in_file{
      .data = const_cast<std::uint8_t*>(reinterpret_cast<const std::uint8_t*>(lzx_stream.data())),
      .size = lzx_stream.size(),
      .pos = 0U,
      .writable = false,
  };
  MspackMemoryFile out_file{
      .data = reinterpret_cast<std::uint8_t*>(out_image->data()),
      .size = out_image->size(),
      .pos = 0U,
      .writable = true,
  };

  struct lzxd_stream* lzx = lzxd_init(
      &sys, reinterpret_cast<struct mspack_file*>(&in_file),
      reinterpret_cast<struct mspack_file*>(&out_file), window_bits, /*reset_interval=*/0,
      /*input_buffer_size=*/0x8000, static_cast<off_t>(uncompressed_size), /*is_delta=*/0);
  if (lzx == nullptr) {
    if (out_error != nullptr) {
      *out_error = "libmspack lzxd_init failed";
    }
    return XexLoadStatus::kDecompressionFailed;
  }

  const int err = lzxd_decompress(lzx, static_cast<off_t>(uncompressed_size));
  lzxd_free(lzx);

  if (err != MSPACK_ERR_OK || out_file.pos != uncompressed_size) {
    if (out_error != nullptr) {
      *out_error = (err != MSPACK_ERR_OK)
                       ? ("libmspack lzxd_decompress failed with code " + std::to_string(err))
                       : "libmspack lzxd_decompress produced truncated output";
    }
    return XexLoadStatus::kDecompressionFailed;
  }
  return XexLoadStatus::kSuccess;
}

XexLoadStatus DecompressXexLzxDelta(std::span<const std::byte> lzx_delta_stream,
                                    std::span<const std::byte> reference_data,
                                    std::uint32_t window_size, std::uint32_t uncompressed_size,
                                    std::vector<std::byte>* out_image, std::string* out_error) {
  if (out_image == nullptr || uncompressed_size == 0U || uncompressed_size > max_image_size_bytes) {
    if (out_error != nullptr) {
      *out_error = "Invalid LZX DELTA decompression parameters";
    }
    return XexLoadStatus::kDecompressionFailed;
  }

  constexpr std::uint64_t k_min_delta_window = 1ULL << 17U;  // 128 KiB
  constexpr std::uint64_t k_max_delta_window = 1ULL << 25U;  // 32 MiB
  if (window_size != 0U &&
      (!std::has_single_bit(window_size) || window_size > k_max_delta_window)) {
    if (out_error != nullptr) {
      *out_error = "Invalid LZX DELTA window_size (must be power of two <= 32 MiB)";
    }
    return XexLoadStatus::kDecompressionFailed;
  }
  if (reference_data.size() > k_max_delta_window) {
    if (out_error != nullptr) {
      *out_error = "LZX DELTA reference data exceeds 32 MiB maximum window";
    }
    return XexLoadStatus::kDecompressionFailed;
  }

  const auto required_window =
      std::max<std::uint64_t>({k_min_delta_window, static_cast<std::uint64_t>(window_size),
                               static_cast<std::uint64_t>(reference_data.size())});
  const std::uint64_t effective_window = std::bit_ceil(required_window);
  if (effective_window > k_max_delta_window) {
    if (out_error != nullptr) {
      *out_error = "Effective LZX DELTA window exceeds 32 MiB limit";
    }
    return XexLoadStatus::kDecompressionFailed;
  }
  const int window_bits = static_cast<int>(std::countr_zero(effective_window));

  out_image->assign(uncompressed_size, std::byte{0});

  struct mspack_system sys{};
  sys.open = nullptr;
  sys.close = nullptr;
  sys.read = &MspackMemoryRead;
  sys.write = &MspackMemoryWrite;
  sys.seek = nullptr;
  sys.tell = nullptr;
  sys.message = &MspackMessage;
  sys.alloc = &MspackAlloc;
  sys.free = &MspackFree;
  sys.copy = &MspackCopy;
  sys.null_ptr = nullptr;

  MspackMemoryFile in_file{
      .data =
          const_cast<std::uint8_t*>(reinterpret_cast<const std::uint8_t*>(lzx_delta_stream.data())),
      .size = lzx_delta_stream.size(),
      .pos = 0U,
      .writable = false,
  };
  MspackMemoryFile out_file{
      .data = reinterpret_cast<std::uint8_t*>(out_image->data()),
      .size = out_image->size(),
      .pos = 0U,
      .writable = true,
  };

  struct lzxd_stream* lzx = lzxd_init(
      &sys, reinterpret_cast<struct mspack_file*>(&in_file),
      reinterpret_cast<struct mspack_file*>(&out_file), window_bits, /*reset_interval=*/0,
      /*input_buffer_size=*/0x8000, static_cast<off_t>(uncompressed_size), /*is_delta=*/1);
  if (lzx == nullptr) {
    if (out_error != nullptr) {
      *out_error = "libmspack lzxd_init (delta) failed";
    }
    return XexLoadStatus::kDecompressionFailed;
  }

  if (!reference_data.empty()) {
    MspackMemoryFile ref_file{
        .data =
            const_cast<std::uint8_t*>(reinterpret_cast<const std::uint8_t*>(reference_data.data())),
        .size = reference_data.size(),
        .pos = 0U,
        .writable = false,
    };
    const int ref_err =
        lzxd_set_reference_data(lzx, &sys, reinterpret_cast<struct mspack_file*>(&ref_file),
                                static_cast<unsigned int>(reference_data.size()));
    if (ref_err != MSPACK_ERR_OK) {
      lzxd_free(lzx);
      if (out_error != nullptr) {
        *out_error =
            "libmspack lzxd_set_reference_data failed with code " + std::to_string(ref_err);
      }
      return XexLoadStatus::kDecompressionFailed;
    }
  }

  const int err = lzxd_decompress(lzx, static_cast<off_t>(uncompressed_size));
  lzxd_free(lzx);

  if (err != MSPACK_ERR_OK || out_file.pos != uncompressed_size) {
    if (out_error != nullptr) {
      *out_error =
          (err != MSPACK_ERR_OK)
              ? ("libmspack lzxd_decompress (delta) failed with code " + std::to_string(err))
              : "libmspack lzxd_decompress (delta) produced truncated output";
    }
    return XexLoadStatus::kDecompressionFailed;
  }
  return XexLoadStatus::kSuccess;
}

void XexModule::ResetState(std::string_view module_name) {
  name_ = std::string(module_name);
  headers_ = Xex2ParsedHeaders{};
  load_result_ = XexLoadResult{};
  base_address_ = 0U;
  image_size_ = 0U;
  mapped_size_ = 0U;
  xex_header_guest_addr_ = 0U;
  xex_header_guest_size_ = 0U;
  ldr_entry_guest_addr_ = 0U;
  tls_index_guest_addr_ = 0U;
  mapped_in_memory_ = false;
  resource_only_ = false;
  raw_xex_header_.clear();
  sections_.clear();
  pdata_functions_.clear();
  imports_.clear();
  exports_.clear();
  tls_callbacks_.clear();
}

XexLoadStatus XexModule::FinalizeLoadedImage(const std::vector<std::byte>& pe_image,
                                             xello::memory::Memory* memory,
                                             std::string* out_error) {
  std::uint32_t preferred_base = headers_.EffectiveBaseAddress();
  std::uint32_t resolved_entry = headers_.entry_point;
  PeHeaderSummary pe_hdr{};
  if (!resource_only_) {
    std::string hdr_err;
    if (!InspectPeHeader(pe_image, &pe_hdr, &hdr_err)) {
      if (out_error != nullptr) {
        *out_error = std::move(hdr_err);
      }
      return XexLoadStatus::kInvalidPeImage;
    }
    if (preferred_base == 0U) {
      preferred_base = pe_hdr.image_base;
    }
    if (resolved_entry == 0U && pe_hdr.entry_rva != 0U) {
      resolved_entry = preferred_base + pe_hdr.entry_rva;
    }
  }

  image_size_ = static_cast<std::uint32_t>(pe_image.size());
  std::uint32_t actual_base = preferred_base;

  struct ScopedGuestAllocRollback {
    xello::memory::Memory* mem = nullptr;
    std::uint32_t base = 0U;
    void Dismiss() noexcept { base = 0U; }
    ~ScopedGuestAllocRollback() {
      if (mem != nullptr && base != 0U && mem->IsInitialized()) {
        (void)mem->Deallocate(base);
      }
    }
  };
  ScopedGuestAllocRollback rollback{};

  if (memory != nullptr && memory->IsInitialized()) {
    mapped_size_ =
        xello::base::AlignUp<std::uint32_t>(image_size_, xello::memory::guest_page_size_4k);
    if (preferred_base != 0U &&
        memory->AllocateAt(preferred_base, mapped_size_, xello::memory::PageAccess::kReadWrite)) {
      rollback.mem = memory;
      rollback.base = preferred_base;
    } else {
      // Preferred base overlaps already-mapped pages (or failed fixed reservation): dynamically
      // relocate onto a conflict-free 64 KiB-aligned guest VA range iff PE32 base relocations
      // (DataDirectory[5]) are present and not stripped (`[P1-LDR-02]`).
      const bool relocs_stripped =
          resource_only_ || preferred_base == 0U ||
          (pe_hdr.coff_characteristics & image_file_relocs_stripped) != 0U ||
          pe_hdr.reloc_rva == 0U || pe_hdr.reloc_size == 0U;
      if (relocs_stripped) {
        mapped_size_ = 0U;
        if (out_error != nullptr) {
          *out_error = std::format(
              "Preferred base 0x{:08X} overlaps mapped guest memory and PE32 base relocations are "
              "stripped",
              preferred_base);
        }
        return XexLoadStatus::kMemoryAllocationFailed;
      }
      if (pe_hdr.reloc_size < 8U ||
          static_cast<std::uint64_t>(pe_hdr.reloc_rva) + pe_hdr.reloc_size > pe_image.size()) {
        mapped_size_ = 0U;
        if (out_error != nullptr) {
          *out_error = "PE32 base relocation directory (DataDirectory[5]) exceeds image bounds";
        }
        return XexLoadStatus::kInvalidPeImage;
      }

      actual_base = AllocateRelocatedModuleRange(*memory, preferred_base, mapped_size_);
      if (actual_base == 0U) {
        mapped_size_ = 0U;
        if (out_error != nullptr) {
          *out_error = std::format(
              "Failed to allocate conflict-free 64 KiB-aligned guest range for relocated module "
              "'{}' (preferred=0x{:08X}, size=0x{:X})",
              name_, preferred_base, mapped_size_);
        }
        return XexLoadStatus::kMemoryAllocationFailed;
      }
      rollback.mem = memory;
      rollback.base = actual_base;
    }
  }

  std::vector<std::byte> relocated_pe;
  std::span<const std::byte> effective_pe = pe_image;
  if (!resource_only_ && actual_base != preferred_base) {
    const std::uint32_t delta = actual_base - preferred_base;
    relocated_pe = pe_image;
    std::unordered_set<std::uint32_t> highlow_rvas;
    std::size_t fixup_count = 0U;
    std::string reloc_err;
    if (!ApplyPeBaseRelocations(relocated_pe, pe_hdr.reloc_rva, pe_hdr.reloc_size, delta,
                                &highlow_rvas, &fixup_count, &reloc_err)) {
      mapped_size_ = 0U;
      if (out_error != nullptr) {
        *out_error = std::move(reloc_err);
      }
      return XexLoadStatus::kInvalidPeImage;
    }

    RelocateUnpatchedImageMetadata(relocated_pe, pe_hdr, preferred_base, actual_base, delta,
                                   highlow_rvas, &headers_, &resolved_entry);
    RelocateRawXexHeaderBytes(raw_xex_header_, preferred_base, actual_base, image_size_, delta);
    effective_pe = relocated_pe;

    XELLO_LOG_INFO(base::LogCategory::kKernel,
                   "Relocated XEX2 module '{}' from 0x{:08X} -> 0x{:08X} (delta=0x{:08X}, "
                   "fixups={})",
                   name_, preferred_base, actual_base, delta, fixup_count);
  }

  PeTlsDirectoryData pe_tls_dir{};
  if (!resource_only_) {
    std::string pe_err;
    if (!ParsePeImageMetadata(effective_pe, &actual_base, &resolved_entry, headers_, &sections_,
                              &pdata_functions_, &exports_, &pe_tls_dir, &pe_err)) {
      mapped_size_ = 0U;
      if (out_error != nullptr) {
        *out_error = std::move(pe_err);
      }
      return XexLoadStatus::kInvalidPeImage;
    }
    tls_index_guest_addr_ = pe_tls_dir.address_of_index_va;
    tls_callbacks_ = std::move(pe_tls_dir.callbacks);
    if (pe_tls_dir.start_raw_data_va != 0U &&
        pe_tls_dir.end_raw_data_va >= pe_tls_dir.start_raw_data_va) {
      const std::uint32_t raw_len = pe_tls_dir.end_raw_data_va - pe_tls_dir.start_raw_data_va;
      const std::uint32_t total_len = raw_len + pe_tls_dir.size_of_zero_fill;
      if (!headers_.tls_info.has_value()) {
        headers_.tls_info = Xex2TlsInfo{
            .slot_count = 0U,
            .raw_data_address = pe_tls_dir.start_raw_data_va,
            .data_size = total_len,
            .raw_data_size = raw_len,
        };
      } else if (headers_.tls_info->raw_data_address == 0U) {
        headers_.tls_info->raw_data_address = pe_tls_dir.start_raw_data_va;
        if (headers_.tls_info->raw_data_size == 0U) {
          headers_.tls_info->raw_data_size = raw_len;
        }
        if (headers_.tls_info->data_size < total_len) {
          headers_.tls_info->data_size = total_len;
        }
      }
    }
  }

  base_address_ = actual_base;
  headers_.entry_point = resolved_entry;

  if (!resource_only_) {
    ExtractXexImports(effective_pe, base_address_, headers_.import_libraries, &imports_);
  }

  if (memory != nullptr && memory->IsInitialized()) {
    memory->ZeroGuest(base_address_, mapped_size_);
    memory->CopyToGuest(base_address_, effective_pe.data(), effective_pe.size());
    ApplySectionProtections(*memory, base_address_, mapped_size_, sections_,
                            headers_.security_info.page_descriptors, headers_.EffectivePageSize(),
                            headers_.resources);
    mapped_in_memory_ = true;
    rollback.Dismiss();

    if (headers_.tls_info.has_value() && headers_.tls_info->raw_data_address == 0U &&
        headers_.tls_info->data_size > 0U) {
      for (const PeSectionInfo& sec : sections_) {
        if (sec.name == ".tls" && sec.virtual_size > 0U) {
          headers_.tls_info->raw_data_address = base_address_ + sec.virtual_address;
          if (headers_.tls_info->raw_data_size == 0U) {
            headers_.tls_info->raw_data_size =
                std::min(sec.virtual_size, headers_.tls_info->data_size);
          }
          break;
        }
      }
    }

    if (!raw_xex_header_.empty()) {
      const auto hdr_alloc_size = xello::base::AlignUp<std::uint32_t>(
          static_cast<std::uint32_t>(raw_xex_header_.size()), xello::memory::host_page_size_16k);
      const std::uint32_t hdr_guest_va = memory->AllocateVirtual(
          hdr_alloc_size, xello::memory::host_page_size_16k, xello::memory::PageAccess::kReadWrite);
      if (hdr_guest_va != 0U) {
        memory->ZeroGuest(hdr_guest_va, hdr_alloc_size);
        memory->CopyToGuest(hdr_guest_va, raw_xex_header_.data(), raw_xex_header_.size());
        xex_header_guest_addr_ = hdr_guest_va;
        xex_header_guest_size_ = static_cast<std::uint32_t>(raw_xex_header_.size());
      }
    }
  }

  load_result_.image_loaded = true;
  return XexLoadStatus::kSuccess;
}

XexLoadResult XexModule::LoadFromBuffer(std::string_view module_name,
                                        std::span<const std::byte> xex_bytes,
                                        xello::memory::Memory* memory, const XexKeyRing& key_ring) {
  const auto t_start = std::chrono::steady_clock::now();
  ResetState(module_name);

  const auto finish = [&](XexLoadStatus status, std::string detail = {}) -> XexLoadResult {
    const auto t_end = std::chrono::steady_clock::now();
    load_result_.status = status;
    load_result_.parse_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    load_result_.error_detail = std::move(detail);
    return load_result_;
  };

  std::string parse_err;
  const XexLoadStatus header_status = ParseXex2Headers(xex_bytes, &headers_, &parse_err);
  if (header_status != XexLoadStatus::kSuccess) {
    return finish(header_status, std::move(parse_err));
  }
  load_result_.headers_parsed = true;
  base_address_ = headers_.EffectiveBaseAddress();
  image_size_ = headers_.security_info.image_size;

  constexpr std::size_t max_retained_xex_header_bytes = 16U * 1024U * 1024U;
  const auto header_copy_bytes =
      std::min<std::size_t>({static_cast<std::size_t>(headers_.header.pe_data_offset),
                             xex_bytes.size(), max_retained_xex_header_bytes});
  if (header_copy_bytes >= sizeof(Xex2RawHeader)) {
    raw_xex_header_.assign(xex_bytes.begin(),
                           xex_bytes.begin() + static_cast<std::ptrdiff_t>(header_copy_bytes));
  }

  std::vector<std::byte> pe_image;
  std::string decode_err;
  const XexLoadStatus decode_status =
      DecodeXexImageWithKeyRing(xex_bytes, headers_, key_ring, &pe_image, &load_result_.key_used,
                                &resource_only_, &decode_err);
  if (decode_status != XexLoadStatus::kSuccess) {
    return finish(decode_status, std::move(decode_err));
  }

  std::string finalize_err;
  const XexLoadStatus fin_status = FinalizeLoadedImage(pe_image, memory, &finalize_err);
  return finish(fin_status, std::move(finalize_err));
}

XexLoadResult XexModule::LoadDeltaPatchFromBuffers(std::string_view module_name,
                                                   std::span<const std::byte> base_xex_bytes,
                                                   std::span<const std::byte> patch_xex_bytes,
                                                   xello::memory::Memory* memory,
                                                   const XexKeyRing& key_ring) {
  const auto t_start = std::chrono::steady_clock::now();
  ResetState(module_name);

  const auto finish = [&](XexLoadStatus status, std::string detail = {}) -> XexLoadResult {
    const auto t_end = std::chrono::steady_clock::now();
    load_result_.status = status;
    load_result_.parse_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    load_result_.error_detail = std::move(detail);
    return load_result_;
  };

  // Step 1: Parse and decode reference base XEX2 image.
  Xex2ParsedHeaders base_headers{};
  std::string base_err;
  const XexLoadStatus base_hdr_st = ParseXex2Headers(base_xex_bytes, &base_headers, &base_err);
  if (base_hdr_st != XexLoadStatus::kSuccess) {
    return finish(base_hdr_st, "Base XEX2 header parse failed: " + base_err);
  }
  std::vector<std::byte> base_pe_image;
  XexKeyKind base_key_used = XexKeyKind::kNone;
  bool base_resource_only = false;
  const XexLoadStatus base_dec_st =
      DecodeXexImageWithKeyRing(base_xex_bytes, base_headers, key_ring, &base_pe_image,
                                &base_key_used, &base_resource_only, &base_err);
  if (base_dec_st != XexLoadStatus::kSuccess) {
    return finish(base_dec_st, "Base XEX2 image decode failed: " + base_err);
  }

  // Step 2: Parse delta patch XEX2 (.xexp) headers.
  Xex2ParsedHeaders patch_headers{};
  std::string patch_err;
  const XexLoadStatus patch_hdr_st = ParseXex2Headers(patch_xex_bytes, &patch_headers, &patch_err);
  if (patch_hdr_st != XexLoadStatus::kSuccess) {
    return finish(patch_hdr_st, "Delta patch header parse failed: " + patch_err);
  }

  const auto& desc = patch_headers.delta_patch_descriptor;
  constexpr std::size_t k_max_header_bytes = 16U * 1024U * 1024U;

  // Step 3: Reconstruct patched XEX2 headers if kDeltaPatchDescriptor specifies target headers.
  if (desc.has_value() && desc->size_of_target_headers >= sizeof(Xex2RawHeader)) {
    if (desc->size_of_target_headers > k_max_header_bytes) {
      return finish(XexLoadStatus::kInvalidOptionalHeader,
                    "Delta patch size_of_target_headers exceeds 16 MiB cap");
    }
    std::vector<std::byte> target_header_blob(desc->size_of_target_headers, std::byte{0});
    if (desc->delta_headers_source_size > 0U) {
      if (static_cast<std::uint64_t>(desc->delta_headers_source_offset) +
                  desc->delta_headers_source_size >
              base_xex_bytes.size() ||
          static_cast<std::uint64_t>(desc->delta_headers_target_offset) +
                  desc->delta_headers_source_size >
              target_header_blob.size()) {
        return finish(XexLoadStatus::kInvalidOptionalHeader,
                      "Delta header copy range out of bounds");
      }
      std::memcpy(target_header_blob.data() + desc->delta_headers_target_offset,
                  base_xex_bytes.data() + desc->delta_headers_source_offset,
                  desc->delta_headers_source_size);
    }
    if (!desc->header_patch_data.empty()) {
      std::string hdr_patch_err;
      const XexLoadStatus hp_st = ApplyDeltaPatchChunks(
          base_xex_bytes, desc->header_patch_data,
          patch_headers.file_format.normal_info.window_size, &target_header_blob, &hdr_patch_err);
      if (hp_st != XexLoadStatus::kSuccess) {
        return finish(hp_st, "Failed applying delta header patch: " + hdr_patch_err);
      }
    }
    std::string target_hdr_err;
    const XexLoadStatus th_st = ParseXex2Headers(target_header_blob, &headers_, &target_hdr_err);
    if (th_st != XexLoadStatus::kSuccess) {
      return finish(th_st, "Patched XEX2 header parse failed: " + target_hdr_err);
    }
    raw_xex_header_ = std::move(target_header_blob);
  } else {
    headers_ = patch_headers;
    const auto header_copy_bytes =
        std::min<std::size_t>({static_cast<std::size_t>(patch_headers.header.pe_data_offset),
                               patch_xex_bytes.size(), k_max_header_bytes});
    if (header_copy_bytes >= sizeof(Xex2RawHeader)) {
      raw_xex_header_.assign(
          patch_xex_bytes.begin(),
          patch_xex_bytes.begin() + static_cast<std::ptrdiff_t>(header_copy_bytes));
    }
  }

  load_result_.headers_parsed = true;
  base_address_ = headers_.EffectiveBaseAddress();
  const std::uint32_t target_image_size =
      (headers_.security_info.image_size != 0U)
          ? headers_.security_info.image_size
          : ((patch_headers.security_info.image_size != 0U)
                 ? patch_headers.security_info.image_size
                 : static_cast<std::uint32_t>(base_pe_image.size()));
  if (target_image_size == 0U || target_image_size > max_image_size_bytes) {
    return finish(XexLoadStatus::kInvalidPeImage, "Invalid delta target image size");
  }
  image_size_ = target_image_size;

  // Step 4: Seed target PE image from base_pe_image slice (when specified).
  std::vector<std::byte> seeded_pe_image(target_image_size, std::byte{0});
  std::span<const std::byte> ref_image_span = base_pe_image;
  if (desc.has_value() && desc->delta_image_source_size > 0U) {
    if (static_cast<std::uint64_t>(desc->delta_image_source_offset) +
                desc->delta_image_source_size >
            base_pe_image.size() ||
        static_cast<std::uint64_t>(desc->delta_image_target_offset) +
                desc->delta_image_source_size >
            seeded_pe_image.size()) {
      return finish(XexLoadStatus::kDecompressionFailed, "Delta image copy range out of bounds");
    }
    std::memcpy(seeded_pe_image.data() + desc->delta_image_target_offset,
                base_pe_image.data() + desc->delta_image_source_offset,
                desc->delta_image_source_size);
    ref_image_span = std::span<const std::byte>(
        base_pe_image.data() + desc->delta_image_source_offset, desc->delta_image_source_size);
  }

  // Step 5: Decode delta patch stream with candidate key ring and reconstruct target PE32 image.
  const auto decode_delta_with_key =
      [&](bool encrypted, std::span<const std::uint8_t, 16> session_key,
          std::vector<std::byte>* out_target, std::string* out_err) -> XexLoadStatus {
    if (patch_headers.file_format.compression_type == Xex2CompressionType::kDeltaCompression) {
      std::vector<std::byte> lzx_delta_stream;
      const XexLoadStatus st = ExtractDeltaLzxBitstream(patch_xex_bytes, patch_headers, encrypted,
                                                        session_key, &lzx_delta_stream, out_err);
      if (st != XexLoadStatus::kSuccess) {
        return st;
      }
      return DecompressXexLzxDelta(lzx_delta_stream, ref_image_span,
                                   patch_headers.file_format.normal_info.window_size,
                                   target_image_size, out_target, out_err);
    }

    std::vector<std::byte> patch_payload;
    const XexLoadStatus st = DecodePayloadWithKey(patch_xex_bytes, patch_headers, encrypted,
                                                  session_key, &patch_payload, out_err);
    if (st != XexLoadStatus::kSuccess) {
      return st;
    }
    if (HasValidPeMagic(patch_payload)) {
      *out_target = std::move(patch_payload);
      return XexLoadStatus::kSuccess;
    }
    *out_target = seeded_pe_image;
    return ApplyDeltaPatchChunks(ref_image_span, patch_payload,
                                 patch_headers.file_format.normal_info.window_size, out_target,
                                 out_err);
  };

  std::vector<std::byte> target_pe_image;
  const bool patch_encrypted =
      patch_headers.file_format.encryption_type == Xex2EncryptionType::kNormalEncrypted;
  if (!patch_encrypted) {
    load_result_.key_used = XexKeyKind::kNone;
    const Aes128Key dummy_key{};
    std::string err;
    const XexLoadStatus st = decode_delta_with_key(false, dummy_key, &target_pe_image, &err);
    if (st != XexLoadStatus::kSuccess) {
      return finish(st, std::move(err));
    }
    if (!HasValidPeMagic(target_pe_image)) {
      return finish(XexLoadStatus::kInvalidPeImage,
                    "Delta-patched XEX2 payload lacks valid PE32 MZ/PE header");
    }
  } else {
    struct CandidateKey {
      XexKeyKind kind;
      Aes128Key key;
    };
    std::vector<CandidateKey> candidates;
    if (const auto& retail = key_ring.retail_key(); retail.has_value()) {
      candidates.push_back(CandidateKey{.kind = XexKeyKind::kRetail, .key = *retail});
    }
    for (const auto& custom : key_ring.custom_keys()) {
      candidates.push_back(CandidateKey{.kind = XexKeyKind::kCustom, .key = custom.key});
    }
    candidates.push_back(CandidateKey{.kind = XexKeyKind::kDevkit, .key = XexKeyRing::kDevkitKey});

    bool ok = false;
    XexLoadStatus last_st = XexLoadStatus::kInvalidKey;
    std::string last_err;
    for (const auto& cand : candidates) {
      Aes128Key session_key{};
      if (!DecryptXexSessionKey(cand.key, patch_headers.security_info.aes_key, &session_key)) {
        last_st = XexLoadStatus::kDecryptionFailed;
        last_err = "Failed to decrypt delta patch AES-128-CBC session key";
        continue;
      }
      std::vector<std::byte> candidate_img;
      std::string err;
      const XexLoadStatus st = decode_delta_with_key(true, session_key, &candidate_img, &err);
      if (st == XexLoadStatus::kSuccess && HasValidPeMagic(candidate_img)) {
        target_pe_image = std::move(candidate_img);
        load_result_.key_used = cand.kind;
        ok = true;
        break;
      }
      last_st = st;
      last_err = std::move(err);
    }
    if (!ok) {
      if (!key_ring.HasRetailKey()) {
        return finish(XexLoadStatus::kMissingRetailKey,
                      "Retail-encrypted delta patch XEX2: no retail key configured");
      }
      return finish((last_st == XexLoadStatus::kDecompressionFailed)
                        ? XexLoadStatus::kDecompressionFailed
                        : XexLoadStatus::kInvalidKey,
                    last_err.empty() ? "Configured keys failed delta patch verification"
                                     : std::move(last_err));
    }
  }

  // Step 6: Parse PE32/.pdata/imports/exports and map patched image into guest RAM.
  std::string finalize_err;
  const XexLoadStatus fin_status = FinalizeLoadedImage(target_pe_image, memory, &finalize_err);
  return finish(fin_status, std::move(finalize_err));
}

XexLoadResult XexModule::LoadFromVfs(std::string_view vfs_path,
                                     const xello::vfs::VirtualFileSystem& vfs,
                                     xello::memory::Memory* memory, const XexKeyRing& key_ring) {
  std::vector<std::byte> raw_bytes;
  const xello::vfs::VfsStatus status = vfs.ReadFileAll(vfs_path, &raw_bytes);
  if (status != xello::vfs::VfsStatus::kSuccess) {
    load_result_ = XexLoadResult{};
    load_result_.status = XexLoadStatus::kIoError;
    load_result_.error_detail = "Failed to read '" + std::string(vfs_path) + "' from VFS (" +
                                std::string(xello::vfs::ToString(status)) + ")";
    return load_result_;
  }

  // Direct `.xexp` load: locate sibling base `.xex` when the patch is a delta patch.
  if (EndsWithIgnoreCaseAscii(vfs_path, ".xexp")) {
    Xex2ParsedHeaders probe_hdrs{};
    if (ParseXex2Headers(raw_bytes, &probe_hdrs) == XexLoadStatus::kSuccess &&
        IsDeltaPatchHeaders(probe_hdrs)) {
      const std::string base_path(vfs_path.substr(0U, vfs_path.size() - 1U));
      std::vector<std::byte> base_bytes;
      const xello::vfs::VfsStatus base_st = vfs.ReadFileAll(base_path, &base_bytes);
      if (base_st != xello::vfs::VfsStatus::kSuccess) {
        load_result_ = XexLoadResult{};
        load_result_.status = XexLoadStatus::kIoError;
        load_result_.error_detail =
            "Delta patch '" + std::string(vfs_path) + "' missing base image '" + base_path + "'";
        return load_result_;
      }
      return LoadDeltaPatchFromBuffers(vfs_path, base_bytes, raw_bytes, memory, key_ring);
    }
    return LoadFromBuffer(vfs_path, raw_bytes, memory, key_ring);
  }

  // Title Update overlay check: when loading `<name>.xex`, automatically detect and apply a
  // sibling `<name>.xexp` patch provided by a mounted Title Update overlay.
  if (EndsWithIgnoreCaseAscii(vfs_path, ".xex")) {
    const std::string xexp_path = std::string(vfs_path) + "p";
    if (const xello::vfs::VfsEntry* xexp_entry = vfs.ResolvePath(xexp_path);
        xexp_entry != nullptr && !xexp_entry->is_directory()) {
      std::vector<std::byte> xexp_bytes;
      if (vfs.ReadFileAll(xexp_path, &xexp_bytes) == xello::vfs::VfsStatus::kSuccess) {
        Xex2ParsedHeaders patch_hdrs{};
        if (ParseXex2Headers(xexp_bytes, &patch_hdrs) == XexLoadStatus::kSuccess) {
          const bool is_full_patch =
              HasModuleFlag(patch_hdrs.header.module_flags, Xex2ModuleFlags::kFullPatch) &&
              !IsDeltaPatchHeaders(patch_hdrs);
          if (is_full_patch) {
            const XexLoadResult full_res = LoadFromBuffer(vfs_path, xexp_bytes, memory, key_ring);
            if (full_res.ok()) {
              XELLO_LOG_INFO(base::LogCategory::kKernel,
                             "Applied full XEX2 Title Update patch '{}' for '{}'", xexp_path,
                             vfs_path);
              return full_res;
            }
            XELLO_LOG_WARN(base::LogCategory::kKernel,
                           "Full XEX2 patch '{}' failed ({}); falling back to base '{}'", xexp_path,
                           full_res.error_detail, vfs_path);
          } else if (IsDeltaPatchHeaders(patch_hdrs)) {
            const XexLoadResult delta_res =
                LoadDeltaPatchFromBuffers(vfs_path, raw_bytes, xexp_bytes, memory, key_ring);
            if (delta_res.ok()) {
              XELLO_LOG_INFO(base::LogCategory::kKernel,
                             "Applied XEX2 Title Update delta patch '{}' onto '{}'", xexp_path,
                             vfs_path);
              return delta_res;
            }
            XELLO_LOG_WARN(base::LogCategory::kKernel,
                           "XEX2 delta patch '{}' failed ({}); falling back to base '{}'",
                           xexp_path, delta_res.error_detail, vfs_path);
          }
        }
      }
    }
  }

  return LoadFromBuffer(vfs_path, raw_bytes, memory, key_ring);
}

XexLoadResult XexModule::LoadFromHostFile(const std::filesystem::path& host_path,
                                          xello::memory::Memory* memory,
                                          const XexKeyRing& key_ring) {
  std::ifstream file(host_path, std::ios::in | std::ios::binary | std::ios::ate);
  if (!file.is_open()) {
    load_result_ = XexLoadResult{};
    load_result_.status = XexLoadStatus::kIoError;
    load_result_.error_detail = "Failed to open host XEX2 file: " + host_path.string();
    return load_result_;
  }
  const std::streampos end_pos = file.tellg();
  constexpr std::streamoff max_host_xex_bytes = 256LL * 1024LL * 1024LL;
  if (end_pos <= 0 || static_cast<std::streamoff>(end_pos) > max_host_xex_bytes) {
    load_result_ = XexLoadResult{};
    load_result_.status =
        (end_pos <= 0) ? XexLoadStatus::kTruncatedHeader : XexLoadStatus::kIoError;
    load_result_.error_detail = (end_pos <= 0)
                                    ? ("Host XEX2 file is empty: " + host_path.string())
                                    : ("Host XEX2 file exceeds 256 MiB cap: " + host_path.string());
    return load_result_;
  }
  file.seekg(0, std::ios::beg);
  std::vector<std::byte> raw_bytes(static_cast<std::size_t>(end_pos));
  if (!file.read(reinterpret_cast<char*>(raw_bytes.data()),
                 static_cast<std::streamsize>(raw_bytes.size()))) {
    load_result_ = XexLoadResult{};
    load_result_.status = XexLoadStatus::kIoError;
    load_result_.error_detail = "Failed reading host XEX2 file: " + host_path.string();
    return load_result_;
  }
  return LoadFromBuffer(host_path.filename().string(), raw_bytes, memory, key_ring);
}

void XexModule::Unload(xello::memory::Memory& memory) {
  if (memory.IsInitialized()) {
    if (mapped_in_memory_ && base_address_ != 0U) {
      (void)memory.Deallocate(base_address_);
    }
    if (xex_header_guest_addr_ != 0U) {
      (void)memory.Deallocate(xex_header_guest_addr_);
    }
  }
  mapped_in_memory_ = false;
  mapped_size_ = 0U;
  xex_header_guest_addr_ = 0U;
  xex_header_guest_size_ = 0U;
  ldr_entry_guest_addr_ = 0U;
  tls_index_guest_addr_ = 0U;
  tls_callbacks_.clear();
}

const XexExportEntry* XexModule::FindExportByOrdinal(std::uint16_t ordinal) const noexcept {
  for (const auto& exp : exports_) {
    if (exp.ordinal == ordinal) {
      return &exp;
    }
  }
  return nullptr;
}

const XexExportEntry* XexModule::FindExportByName(std::string_view name) const noexcept {
  for (const auto& exp : exports_) {
    if (!exp.name.empty() && EqualsIgnoreCaseAscii(exp.name, name)) {
      return &exp;
    }
  }
  return nullptr;
}

}  // namespace xello::kernel
