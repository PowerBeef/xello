// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/runtime/playtest_harness.h"

#include "xello/apu/xma_context.h"
#include "xello/apu/xma_decoder.h"
#include "xello/base/bit_ops.h"
#include "xello/base/clock.h"
#include "xello/base/cvar.h"
#include "xello/base/endian.h"
#include "xello/base/logging.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/a64_reservation.h"
#include "xello/cpu/aot/aot_compiler.h"
#include "xello/cpu/aot/aot_format.h"
#include "xello/cpu/aot/aot_loader.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/hir/hir_pass.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/cpu/ppc/ppc_frontend.h"
#include "xello/gpu/common/command_processor.h"
#include "xello/gpu/common/edram_math.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/gpu/common/pm4.h"
#include "xello/gpu/common/primitive_processor.h"
#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/texture_tiling.h"
#include "xello/gpu/common/xenos.h"
#include "xello/gpu/metal4/edram_manager.h"
#include "xello/gpu/metal4/edram_rov.h"
#include "xello/gpu/metal4/mesh_pipeline.h"
#include "xello/gpu/metal4/metal4_barrier_tracker.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/gpu/metal4/texture_cache.h"
#include "xello/gpu/ucode/msl4_emitter.h"
#include "xello/gpu/ucode/ucode.h"
#include "xello/gpu/ucode/ucode_analyzer.h"
#include "xello/gpu/ucode/ucode_decoder.h"
#include "xello/hid/gamepad_mapping.h"
#include "xello/hid/input_system.h"
#include "xello/hid/mac_input_system.h"
#include "xello/kernel/export_resolver.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xex_headers.h"
#include "xello/kernel/xex_module.h"
#include "xello/kernel/xthread.h"
#include "xello/memory/memory.h"
#include "xello/runtime/title_profile.h"
#include "xello/vfs/disc_image_device.h"
#include "xello/vfs/host_path_device.h"
#include "xello/vfs/stfs_container_device.h"
#include "xello/vfs/virtual_file_system.h"
#include "xello/vfs/xcontent_device.h"
#include "xello/vfs/zarchive_device.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <iomanip>
#include <limits>
#include <mach/mach.h>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <toml++/toml.hpp>
#include <utility>

namespace xello::runtime {

namespace {

namespace fs = std::filesystem;

constexpr std::array<std::uint8_t, 8U> k_png_signature = {
    0x89U, 0x50U, 0x4EU, 0x47U, 0x0DU, 0x0AU, 0x1AU, 0x0AU,
};

constexpr std::uint32_t k_adler32_mod = 65521U;

[[nodiscard]] const std::array<std::uint32_t, 256U>& Crc32Table() noexcept {
  static const std::array<std::uint32_t, 256U> table = []() {
    std::array<std::uint32_t, 256U> t{};
    for (std::uint32_t n = 0U; n < 256U; ++n) {
      std::uint32_t c = n;
      for (int k = 0; k < 8; ++k) {
        c = ((c & 1U) != 0U) ? (0xEDB88320U ^ (c >> 1U)) : (c >> 1U);
      }
      t[n] = c;
    }
    return t;
  }();
  return table;
}

[[nodiscard]] std::uint32_t UpdateCrc32(std::uint32_t crc,
                                        std::span<const std::uint8_t> data) noexcept {
  const auto& table = Crc32Table();
  std::uint32_t c = crc;
  for (const std::uint8_t b : data) {
    c = table[(c ^ b) & 0xFFU] ^ (c >> 8U);
  }
  return c;
}

[[nodiscard]] std::uint32_t ComputeCrc32(std::span<const std::uint8_t> data) noexcept {
  return UpdateCrc32(0xFFFFFFFFU, data) ^ 0xFFFFFFFFU;
}

[[nodiscard]] std::uint32_t ComputeAdler32(std::span<const std::uint8_t> data) noexcept {
  std::uint32_t s1 = 1U;
  std::uint32_t s2 = 0U;
  for (const std::uint8_t b : data) {
    s1 = (s1 + b) % k_adler32_mod;
    s2 = (s2 + s1) % k_adler32_mod;
  }
  return (s2 << 16U) | s1;
}

void AppendBe32(std::vector<std::uint8_t>* out, std::uint32_t v) {
  out->push_back(static_cast<std::uint8_t>((v >> 24U) & 0xFFU));
  out->push_back(static_cast<std::uint8_t>((v >> 16U) & 0xFFU));
  out->push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
  out->push_back(static_cast<std::uint8_t>(v & 0xFFU));
}

[[nodiscard]] std::uint32_t ReadBe32(std::span<const std::uint8_t> buf, std::size_t off) noexcept {
  return (static_cast<std::uint32_t>(buf[off]) << 24U) |
         (static_cast<std::uint32_t>(buf[off + 1U]) << 16U) |
         (static_cast<std::uint32_t>(buf[off + 2U]) << 8U) |
         static_cast<std::uint32_t>(buf[off + 3U]);
}

void AppendPngChunk(std::vector<std::uint8_t>* out, const char type[4],
                    std::span<const std::uint8_t> payload) {
  AppendBe32(out, static_cast<std::uint32_t>(payload.size()));
  const std::size_t type_start = out->size();
  for (int i = 0; i < 4; ++i) {
    out->push_back(static_cast<std::uint8_t>(type[i]));
  }
  out->insert(out->end(), payload.begin(), payload.end());
  const std::uint32_t crc = ComputeCrc32(
      std::span<const std::uint8_t>(out->data() + type_start, out->size() - type_start));
  AppendBe32(out, crc);
}

// ============================================================================
// Clean-Room RFC 1951 DEFLATE Inflater (Stored, Fixed & Dynamic Huffman)
// ============================================================================

struct BitReader {
  std::span<const std::uint8_t> data;
  std::size_t byte_pos = 0U;
  std::uint32_t bit_buf = 0U;
  std::uint32_t bit_count = 0U;

  [[nodiscard]] bool EnsureBits(std::uint32_t n) noexcept {
    while (bit_count < n) {
      if (byte_pos >= data.size()) {
        return false;
      }
      bit_buf |= static_cast<std::uint32_t>(data[byte_pos++]) << bit_count;
      bit_count += 8U;
    }
    return true;
  }

  [[nodiscard]] bool ReadBits(std::uint32_t n, std::uint32_t* out) noexcept {
    if (n == 0U) {
      *out = 0U;
      return true;
    }
    if (!EnsureBits(n)) {
      return false;
    }
    *out = bit_buf & ((1U << n) - 1U);
    bit_buf >>= n;
    bit_count -= n;
    return true;
  }

  void AlignToByte() noexcept {
    const std::uint32_t drop = bit_count & 7U;
    bit_buf >>= drop;
    bit_count -= drop;
  }

  [[nodiscard]] bool ReadAlignedByte(std::uint8_t* out) noexcept {
    if (bit_count >= 8U) {
      *out = static_cast<std::uint8_t>(bit_buf & 0xFFU);
      bit_buf >>= 8U;
      bit_count -= 8U;
      return true;
    }
    if (byte_pos >= data.size()) {
      return false;
    }
    *out = data[byte_pos++];
    return true;
  }
};

struct HuffmanTree {
  static constexpr std::uint32_t k_max_bits = 15U;
  std::array<std::uint16_t, k_max_bits + 1U> count{};
  std::vector<std::uint16_t> symbols;

  [[nodiscard]] bool Build(std::span<const std::uint8_t> lengths) {
    count.fill(0U);
    for (const std::uint8_t len : lengths) {
      if (len > k_max_bits) {
        return false;
      }
      ++count[len];
    }
    if (count[0] == lengths.size()) {
      symbols.clear();
      return true;
    }

    std::int32_t left = 1;
    for (std::uint32_t bits = 1U; bits <= k_max_bits; ++bits) {
      left *= 2;
      left -= static_cast<std::int32_t>(count[bits]);
      if (left < 0) {
        return false;
      }
    }

    std::array<std::uint16_t, k_max_bits + 1U> offsets{};
    for (std::uint32_t bits = 1U; bits < k_max_bits; ++bits) {
      offsets[bits + 1U] = static_cast<std::uint16_t>(offsets[bits] + count[bits]);
    }

    symbols.assign(lengths.size(), 0U);
    for (std::size_t sym = 0U; sym < lengths.size(); ++sym) {
      if (lengths[sym] != 0U) {
        symbols[offsets[lengths[sym]]++] = static_cast<std::uint16_t>(sym);
      }
    }
    return true;
  }

  [[nodiscard]] bool Decode(BitReader* reader, std::uint16_t* out_sym) const noexcept {
    std::uint32_t code = 0U;
    std::uint32_t first = 0U;
    std::uint32_t index = 0U;
    for (std::uint32_t len = 1U; len <= k_max_bits; ++len) {
      std::uint32_t bit = 0U;
      if (!reader->ReadBits(1U, &bit)) {
        return false;
      }
      code |= bit;
      const auto c = static_cast<std::uint32_t>(count[len]);
      if (code >= first && (code - first) < c) {
        const std::size_t pos =
            static_cast<std::size_t>(index) + static_cast<std::size_t>(code - first);
        if (pos >= symbols.size()) {
          return false;
        }
        *out_sym = symbols[pos];
        return true;
      }
      index += c;
      first += c;
      first <<= 1U;
      code <<= 1U;
    }
    return false;
  }
};

[[nodiscard]] bool InflateHuffmanBlock(BitReader* reader, const HuffmanTree& litlen_tree,
                                       const HuffmanTree& dist_tree, std::vector<std::uint8_t>* out,
                                       std::size_t max_output_bytes) {
  static constexpr std::array<std::uint16_t, 29U> k_len_base = {
      3U,  4U,  5U,  6U,  7U,  8U,  9U,  10U, 11U,  13U,  15U,  17U,  19U,  23U, 27U,
      31U, 35U, 43U, 51U, 59U, 67U, 83U, 99U, 115U, 131U, 163U, 195U, 227U, 258U};
  static constexpr std::array<std::uint8_t, 29U> k_len_extra = {
      0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 1U, 1U, 1U, 1U, 2U, 2U, 2U,
      2U, 3U, 3U, 3U, 3U, 4U, 4U, 4U, 4U, 5U, 5U, 5U, 5U, 0U};
  static constexpr std::array<std::uint16_t, 30U> k_dist_base = {
      1U,    2U,    3U,    4U,    5U,    7U,    9U,    13U,    17U,    25U,
      33U,   49U,   65U,   97U,   129U,  193U,  257U,  385U,   513U,   769U,
      1025U, 1537U, 2049U, 3073U, 4097U, 6145U, 8193U, 12289U, 16385U, 24577U};
  static constexpr std::array<std::uint8_t, 30U> k_dist_extra = {
      0U, 0U, 0U, 0U, 1U, 1U, 2U, 2U,  3U,  3U,  4U,  4U,  5U,  5U,  6U,
      6U, 7U, 7U, 8U, 8U, 9U, 9U, 10U, 10U, 11U, 11U, 12U, 12U, 13U, 13U};

  while (true) {
    std::uint16_t sym = 0U;
    if (!litlen_tree.Decode(reader, &sym)) {
      return false;
    }
    if (sym < 256U) {
      if (out->size() >= max_output_bytes) {
        return false;
      }
      out->push_back(static_cast<std::uint8_t>(sym));
    } else if (sym == 256U) {
      return true;
    } else {
      const auto len_idx = static_cast<std::size_t>(sym - 257U);
      if (len_idx >= k_len_base.size()) {
        return false;
      }
      std::uint32_t extra = 0U;
      if (!reader->ReadBits(k_len_extra[len_idx], &extra)) {
        return false;
      }
      const std::size_t match_len = static_cast<std::size_t>(k_len_base[len_idx]) + extra;

      std::uint16_t dist_sym = 0U;
      if (!dist_tree.Decode(reader, &dist_sym) || dist_sym >= k_dist_base.size()) {
        return false;
      }
      std::uint32_t dist_extra = 0U;
      if (!reader->ReadBits(k_dist_extra[dist_sym], &dist_extra)) {
        return false;
      }
      const std::size_t dist = static_cast<std::size_t>(k_dist_base[dist_sym]) + dist_extra;
      if (dist == 0U || dist > out->size() || out->size() + match_len > max_output_bytes) {
        return false;
      }
      for (std::size_t i = 0U; i < match_len; ++i) {
        out->push_back((*out)[out->size() - dist]);
      }
    }
  }
}

[[nodiscard]] bool InflateZlibStream(std::span<const std::uint8_t> zlib_bytes,
                                     std::vector<std::uint8_t>* out, std::size_t expected_bytes,
                                     std::string* error_out) {
  if (zlib_bytes.size() < 6U) {
    *error_out = "Zlib stream too short";
    return false;
  }
  const std::uint8_t cmf = zlib_bytes[0];
  const std::uint8_t flg = zlib_bytes[1];
  if ((cmf & 0x0FU) != 8U) {
    *error_out = "Unsupported zlib compression method";
    return false;
  }
  if (((static_cast<std::uint32_t>(cmf) * 256U + flg) % 31U) != 0U) {
    *error_out = "Invalid zlib header checksum";
    return false;
  }
  if ((flg & 0x20U) != 0U) {
    *error_out = "Preset zlib dictionaries are unsupported";
    return false;
  }

  BitReader reader{};
  reader.data = zlib_bytes.subspan(2U, zlib_bytes.size() - 6U);
  out->clear();
  out->reserve(expected_bytes);

  const std::size_t max_bytes = std::max<std::size_t>(expected_bytes, 1U) + 64U;

  bool final_block = false;
  while (!final_block) {
    std::uint32_t bfinal = 0U;
    std::uint32_t btype = 0U;
    if (!reader.ReadBits(1U, &bfinal) || !reader.ReadBits(2U, &btype)) {
      *error_out = "Truncated DEFLATE block header";
      return false;
    }
    final_block = (bfinal != 0U);

    if (btype == 0U) {
      reader.AlignToByte();
      std::array<std::uint8_t, 4U> hdr{};
      for (std::uint8_t& b : hdr) {
        if (!reader.ReadAlignedByte(&b)) {
          *error_out = "Truncated stored DEFLATE length";
          return false;
        }
      }
      const auto len = static_cast<std::uint16_t>(static_cast<std::uint32_t>(hdr[0]) |
                                                  (static_cast<std::uint32_t>(hdr[1]) << 8U));
      const auto nlen = static_cast<std::uint16_t>(static_cast<std::uint32_t>(hdr[2]) |
                                                   (static_cast<std::uint32_t>(hdr[3]) << 8U));
      if (static_cast<std::uint16_t>(~static_cast<std::uint32_t>(len)) != nlen) {
        *error_out = "Corrupt stored DEFLATE NLEN complement";
        return false;
      }
      if (out->size() + len > max_bytes) {
        *error_out = "Stored DEFLATE block exceeds expected image size";
        return false;
      }
      for (std::uint16_t i = 0U; i < len; ++i) {
        std::uint8_t byte_val = 0U;
        if (!reader.ReadAlignedByte(&byte_val)) {
          *error_out = "Truncated stored DEFLATE payload";
          return false;
        }
        out->push_back(byte_val);
      }
    } else if (btype == 1U) {
      std::array<std::uint8_t, 288U> litlen_lens{};
      for (std::size_t i = 0U; i <= 143U; ++i) {
        litlen_lens[i] = 8U;
      }
      for (std::size_t i = 144U; i <= 255U; ++i) {
        litlen_lens[i] = 9U;
      }
      for (std::size_t i = 256U; i <= 279U; ++i) {
        litlen_lens[i] = 7U;
      }
      for (std::size_t i = 280U; i <= 287U; ++i) {
        litlen_lens[i] = 8U;
      }
      std::array<std::uint8_t, 32U> dist_lens{};
      dist_lens.fill(5U);

      HuffmanTree litlen_tree;
      HuffmanTree dist_tree;
      if (!litlen_tree.Build(litlen_lens) || !dist_tree.Build(dist_lens) ||
          !InflateHuffmanBlock(&reader, litlen_tree, dist_tree, out, max_bytes)) {
        *error_out = "Failed to inflate fixed Huffman DEFLATE block";
        return false;
      }
    } else if (btype == 2U) {
      std::uint32_t hlit = 0U;
      std::uint32_t hdist = 0U;
      std::uint32_t hclen = 0U;
      if (!reader.ReadBits(5U, &hlit) || !reader.ReadBits(5U, &hdist) ||
          !reader.ReadBits(4U, &hclen)) {
        *error_out = "Truncated dynamic Huffman table header";
        return false;
      }
      hlit += 257U;
      hdist += 1U;
      hclen += 4U;
      if (hlit > 286U || hdist > 30U) {
        *error_out = "Invalid dynamic Huffman code counts";
        return false;
      }

      static constexpr std::array<std::uint8_t, 19U> k_cl_order = {
          16U, 17U, 18U, 0U, 8U, 7U, 9U, 6U, 10U, 5U, 11U, 4U, 12U, 3U, 13U, 2U, 14U, 1U, 15U};
      std::array<std::uint8_t, 19U> cl_lens{};
      for (std::uint32_t i = 0U; i < hclen; ++i) {
        std::uint32_t v = 0U;
        if (!reader.ReadBits(3U, &v)) {
          *error_out = "Truncated code-length Huffman table";
          return false;
        }
        cl_lens[k_cl_order[i]] = static_cast<std::uint8_t>(v);
      }
      HuffmanTree cl_tree;
      if (!cl_tree.Build(cl_lens)) {
        *error_out = "Invalid code-length Huffman tree";
        return false;
      }

      const std::size_t total_codes =
          static_cast<std::size_t>(hlit) + static_cast<std::size_t>(hdist);
      std::vector<std::uint8_t> all_lens;
      all_lens.reserve(total_codes);
      while (all_lens.size() < total_codes) {
        std::uint16_t sym = 0U;
        if (!cl_tree.Decode(&reader, &sym)) {
          *error_out = "Failed decoding dynamic code lengths";
          return false;
        }
        if (sym < 16U) {
          all_lens.push_back(static_cast<std::uint8_t>(sym));
        } else if (sym == 16U) {
          if (all_lens.empty()) {
            *error_out = "Invalid repeat-previous code length at index 0";
            return false;
          }
          std::uint32_t rep = 0U;
          if (!reader.ReadBits(2U, &rep)) {
            *error_out = "Truncated repeat-previous count";
            return false;
          }
          const std::uint8_t prev = all_lens.back();
          for (std::uint32_t r = 0U; r < rep + 3U; ++r) {
            if (all_lens.size() >= total_codes) {
              *error_out = "Dynamic code length overflow";
              return false;
            }
            all_lens.push_back(prev);
          }
        } else if (sym == 17U || sym == 18U) {
          std::uint32_t rep = 0U;
          const std::uint32_t extra_bits = (sym == 17U) ? 3U : 7U;
          const std::uint32_t base_rep = (sym == 17U) ? 3U : 11U;
          if (!reader.ReadBits(extra_bits, &rep)) {
            *error_out = "Truncated zero-run code length";
            return false;
          }
          for (std::uint32_t r = 0U; r < rep + base_rep; ++r) {
            if (all_lens.size() >= total_codes) {
              *error_out = "Dynamic code length zero-run overflow";
              return false;
            }
            all_lens.push_back(0U);
          }
        } else {
          *error_out = "Unknown dynamic code length symbol";
          return false;
        }
      }

      HuffmanTree litlen_tree;
      HuffmanTree dist_tree;
      if (!litlen_tree.Build(std::span<const std::uint8_t>(all_lens.data(), hlit)) ||
          !dist_tree.Build(std::span<const std::uint8_t>(all_lens.data() + hlit, hdist)) ||
          !InflateHuffmanBlock(&reader, litlen_tree, dist_tree, out, max_bytes)) {
        *error_out = "Failed to inflate dynamic Huffman DEFLATE block";
        return false;
      }
    } else {
      *error_out = "Reserved DEFLATE block type 3";
      return false;
    }
  }

  const std::uint32_t stored_adler = ReadBe32(zlib_bytes, zlib_bytes.size() - 4U);
  const std::uint32_t computed_adler = ComputeAdler32(*out);
  if (stored_adler != computed_adler) {
    *error_out = "Zlib Adler-32 checksum mismatch";
    return false;
  }
  return true;
}

[[nodiscard]] std::uint8_t PaethPredictor(std::uint8_t a, std::uint8_t b, std::uint8_t c) noexcept {
  const int p = static_cast<int>(a) + static_cast<int>(b) - static_cast<int>(c);
  const int pa = std::abs(p - static_cast<int>(a));
  const int pb = std::abs(p - static_cast<int>(b));
  const int pc = std::abs(p - static_cast<int>(c));
  if (pa <= pb && pa <= pc) {
    return a;
  }
  if (pb <= pc) {
    return b;
  }
  return c;
}

// ============================================================================
// String, JSON, Memory & Process Helpers
// ============================================================================

[[nodiscard]] std::string_view TrimAscii(std::string_view text) noexcept {
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())) != 0) {
    text.remove_prefix(1U);
  }
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())) != 0) {
    text.remove_suffix(1U);
  }
  return text;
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

[[nodiscard]] PlaytestIssue MakeIssue(IssueSeverity severity, IssueCategory category,
                                      std::size_t step_index, std::uint64_t frame_index,
                                      std::string diagnosis, std::string suggested_subsystem,
                                      std::string screenshot_path = {}, std::string diff_path = {},
                                      double metric_value = 0.0, double threshold = 0.0) {
  PlaytestIssue iss{};
  iss.severity = severity;
  iss.category = category;
  iss.step_index = step_index;
  iss.frame_index = frame_index;
  iss.screenshot_path = std::move(screenshot_path);
  iss.diff_path = std::move(diff_path);
  iss.metric_value = metric_value;
  iss.threshold = threshold;
  iss.diagnosis = std::move(diagnosis);
  iss.suggested_subsystem = std::move(suggested_subsystem);
  return iss;
}

[[nodiscard]] std::string SanitizeFilenameToken(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (const unsigned char ch : text) {
    if (std::isalnum(ch) != 0 || ch == '_' || ch == '-') {
      out.push_back(static_cast<char>(ch));
    } else if (ch == ' ' || ch == '.' || ch == '/') {
      out.push_back('_');
    }
  }
  if (out.empty()) {
    out = "frame";
  }
  if (out.size() > 48U) {
    out.resize(48U);
  }
  return out;
}

[[nodiscard]] std::string JsonEscape(std::string_view text) {
  std::string out;
  out.reserve(text.size() + 8U);
  for (const unsigned char ch : text) {
    switch (ch) {
      case '\"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (ch < 0x20U) {
          char esc[8];
          std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned>(ch));
          out += esc;
        } else {
          out.push_back(static_cast<char>(ch));
        }
        break;
    }
  }
  return out;
}

[[nodiscard]] std::string FormatHex32(std::uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%08X", v);
  return {buf};
}

constexpr double k_stall_min_duration_ms = 3000.0;

[[nodiscard]] bool DetectSwapTimelineStall(const std::vector<PlaytestSwapTimelinePoint>& timeline,
                                           std::string_view stop_reason,
                                           std::uint64_t* out_stall_swap = nullptr,
                                           double* out_stall_since_ms = nullptr) noexcept {
  if (out_stall_swap != nullptr) {
    *out_stall_swap = 0U;
  }
  if (out_stall_since_ms != nullptr) {
    *out_stall_since_ms = 0.0;
  }
  if (timeline.empty() || stop_reason == "title_terminated") {
    return false;
  }

  std::uint64_t max_swaps = 0U;
  std::uint64_t max_draws = 0U;
  for (const auto& pt : timeline) {
    max_swaps = std::max(max_swaps, pt.swaps);
    max_draws = std::max(max_draws, pt.draws);
  }

  double last_progress_ms = 0.0;
  if (max_swaps > 0U || max_draws > 0U) {
    for (const auto& pt : timeline) {
      if (pt.swaps == max_swaps && pt.draws == max_draws) {
        last_progress_ms = pt.elapsed_ms;
        break;
      }
    }
  }

  const double final_ms = timeline.back().elapsed_ms;
  if (final_ms >= last_progress_ms && (final_ms - last_progress_ms) >= k_stall_min_duration_ms) {
    if (out_stall_swap != nullptr) {
      *out_stall_swap = max_swaps;
    }
    if (out_stall_since_ms != nullptr) {
      *out_stall_since_ms = last_progress_ms;
    }
    return true;
  }
  return false;
}

[[nodiscard]] double QueryResidentMemoryMiB() noexcept {
  task_vm_info_data_t vm_info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (::task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm_info),
                  &count) == KERN_SUCCESS) {
    return static_cast<double>(vm_info.phys_footprint) / (1024.0 * 1024.0);
  }
  return 0.0;
}

[[nodiscard]] double PixelLuma01(std::uint8_t r, std::uint8_t g, std::uint8_t b) noexcept {
  return (0.2126 * static_cast<double>(r) + 0.7152 * static_cast<double>(g) +
          0.0722 * static_cast<double>(b)) /
         255.0;
}

[[nodiscard]] double PixelLuma255(std::uint8_t r, std::uint8_t g, std::uint8_t b) noexcept {
  return 0.2126 * static_cast<double>(r) + 0.7152 * static_cast<double>(g) +
         0.0722 * static_cast<double>(b);
}

constexpr double k_black_luma_threshold = 4.0 / 255.0;

[[nodiscard]] double ComputeNonBlackRatio(const RgbaImage& image) noexcept {
  if (image.empty()) {
    return 0.0;
  }
  const std::size_t pixels = image.pixel_count();
  std::uint64_t non_black = 0U;
  for (std::size_t i = 0U; i < pixels; ++i) {
    const std::size_t off = i * 4U;
    if (PixelLuma01(image.rgba[off + 0U], image.rgba[off + 1U], image.rgba[off + 2U]) >
        k_black_luma_threshold) {
      ++non_black;
    }
  }
  return static_cast<double>(non_black) / static_cast<double>(pixels);
}

[[nodiscard]] int MaxRgbAbsDiff(const RgbaImage& img, std::size_t idx_a,
                                std::size_t idx_b) noexcept {
  const std::size_t oa = idx_a * 4U;
  const std::size_t ob = idx_b * 4U;
  const int dr =
      std::abs(static_cast<int>(img.rgba[oa + 0U]) - static_cast<int>(img.rgba[ob + 0U]));
  const int dg =
      std::abs(static_cast<int>(img.rgba[oa + 1U]) - static_cast<int>(img.rgba[ob + 1U]));
  const int db =
      std::abs(static_cast<int>(img.rgba[oa + 2U]) - static_cast<int>(img.rgba[ob + 2U]));
  return std::max({dr, dg, db});
}

// Measures the fraction of non-canvas (neither pure-black nor pure-white) interior scanline and
// diagonal spans in the central active viewport ([0.15..0.85, 0.15..0.85], excluding
// letterbox/pillarbox bars and uniform black/white studio backdrops) covered by long (>= 64px
// scaled to width) smooth/flat linear ramps (|second_derivative| <= 1 per RGB channel), gated on
// elevated non-canvas mid-tone coverage (>= 0.35), non-uniform global palette
// (dominant_color_ratio < 0.90), and straight oblique (non-axis-aligned, non-circular) polygon
// wedge boundaries so clean gradients, cartoon scenes on pure-white canvases, curved shading, text
// screens, and letterboxed logos have zero false positives.
[[nodiscard]] double ComputeGeometryExplosionFlatSpanRatio(const RgbaImage& image,
                                                           std::span<const double> luma,
                                                           double non_black_ratio,
                                                           double dominant_color_ratio) {
  if (image.empty() || non_black_ratio < 0.35 || dominant_color_ratio >= 0.90) {
    return 0.0;
  }
  const std::uint32_t w = image.width;
  const std::uint32_t h = image.height;
  if (w < 32U || h < 32U || luma.size() != image.pixel_count()) {
    return 0.0;
  }

  const auto is_active_midtone_pixel = [&](std::size_t idx) noexcept -> bool {
    const std::size_t off = idx * 4U;
    const std::uint8_t r = image.rgba[off + 0U];
    const std::uint8_t g = image.rgba[off + 1U];
    const std::uint8_t b = image.rgba[off + 2U];
    if (luma[idx] <= k_black_luma_threshold || (r <= 4U && g <= 4U && b <= 4U)) {
      return false;  // Uniform pure-black canvas / letterbox background.
    }
    if (r >= 252U && g >= 252U && b >= 252U) {
      return false;  // Uniform pure-white canvas / cartoon / studio backdrop.
    }
    return true;
  };

  // Require >= 35% active non-canvas (non-black, non-white) pixels globally, matching the black
  // canvas gate symmetrically so clean stylized scenes on pure-white #FFFFFF backdrops never
  // false-trigger as screen-filling 3D vertex explosions.
  const std::size_t total_pixels = image.pixel_count();
  std::uint64_t active_midtone_pixels = 0U;
  for (std::size_t idx = 0U; idx < total_pixels; ++idx) {
    if (is_active_midtone_pixel(idx)) {
      ++active_midtone_pixels;
    }
  }
  if (static_cast<double>(active_midtone_pixels) / static_cast<double>(total_pixels) < 0.35) {
    return 0.0;
  }

  const auto x0 = static_cast<std::uint32_t>(std::floor(0.15 * static_cast<double>(w)));
  const auto y0 = static_cast<std::uint32_t>(std::floor(0.15 * static_cast<double>(h)));
  const auto x1 = std::min<std::uint32_t>(
      w, static_cast<std::uint32_t>(std::ceil(0.85 * static_cast<double>(w))));
  const auto y1 = std::min<std::uint32_t>(
      h, static_cast<std::uint32_t>(std::ceil(0.85 * static_cast<double>(h))));
  if (x1 <= x0 + 20U || y1 <= y0 + 20U) {
    return 0.0;
  }
  const std::uint32_t cw = x1 - x0;
  const std::uint32_t ch = y1 - y0;
  const int cw_i = static_cast<int>(cw);
  const int ch_i = static_cast<int>(ch);

  // 1. Detect local-peak contrast edges in the central region and verify continuous, collinear
  //    oblique (non-horizontal, non-vertical, non-curved) polygon wedge boundaries.
  constexpr int k_edge_step_min = 20;
  std::vector<std::uint8_t> h_edge(static_cast<std::size_t>(cw) * ch, 0U);
  std::vector<std::uint8_t> v_edge(static_cast<std::size_t>(cw) * ch, 0U);

  const auto h_grad = [&](std::uint32_t gx, std::uint32_t gy) noexcept -> int {
    if (gx < 1U || gx + 1U >= w) {
      return 0;
    }
    const std::size_t row = static_cast<std::size_t>(gy) * w;
    return MaxRgbAbsDiff(image, row + gx - 1U, row + gx + 1U);
  };
  const auto v_grad = [&](std::uint32_t gx, std::uint32_t gy) noexcept -> int {
    if (gy < 1U || gy + 1U >= h) {
      return 0;
    }
    return MaxRgbAbsDiff(image, static_cast<std::size_t>(gy - 1U) * w + gx,
                         static_cast<std::size_t>(gy + 1U) * w + gx);
  };

  for (std::uint32_t ry = 0U; ry < ch; ++ry) {
    const std::uint32_t gy = y0 + ry;
    const std::size_t crow = static_cast<std::size_t>(ry) * cw;
    for (std::uint32_t rx = 0U; rx < cw; ++rx) {
      const std::uint32_t gx = x0 + rx;
      const int hg = h_grad(gx, gy);
      if (hg >= k_edge_step_min && hg > h_grad(gx > 0U ? gx - 1U : gx, gy) &&
          hg >= h_grad(gx + 1U < w ? gx + 1U : gx, gy)) {
        h_edge[crow + rx] = 1U;
      }
      const int vg = v_grad(gx, gy);
      if (vg >= k_edge_step_min && vg > v_grad(gx, gy > 0U ? gy - 1U : gy) &&
          vg >= v_grad(gx, gy + 1U < h ? gy + 1U : gy)) {
        v_edge[crow + rx] = 1U;
      }
    }
  }

  const int raw_ky2 = std::clamp<int>(
      static_cast<int>(std::lround(48.0 * static_cast<double>(h) / 720.0)), 8, ch_i / 3);
  const int ky2 = std::max(8, (raw_ky2 / 4) * 4);
  const int ky_q = ky2 / 4;

  const int raw_kx2 = std::clamp<int>(
      static_cast<int>(std::lround(48.0 * static_cast<double>(w) / 1280.0)), 8, cw_i / 3);
  const int kx2 = std::max(8, (raw_kx2 / 4) * 4);
  const int kx_q = kx2 / 4;

  const auto has_h_edge_near = [&](int ry, int rx_lo, int rx_hi) noexcept -> bool {
    if (ry < 0 || ry >= ch_i) {
      return false;
    }
    const int lo = std::max(0, rx_lo);
    const int hi = std::min(cw_i - 1, rx_hi);
    const std::size_t row = static_cast<std::size_t>(ry) * cw;
    for (int x = lo; x <= hi; ++x) {
      if (h_edge[row + static_cast<std::size_t>(x)] != 0U) {
        return true;
      }
    }
    return false;
  };

  const auto has_v_edge_near = [&](int rx, int ry_lo, int ry_hi) noexcept -> bool {
    if (rx < 0 || rx >= cw_i) {
      return false;
    }
    const int lo = std::max(0, ry_lo);
    const int hi = std::min(ch_i - 1, ry_hi);
    for (int y = lo; y <= hi; ++y) {
      if (v_edge[static_cast<std::size_t>(y) * cw + static_cast<std::size_t>(rx)] != 0U) {
        return true;
      }
    }
    return false;
  };

  std::uint32_t oblique_collinear_edges = 0U;
  for (int ry = ky2; ry + ky2 < ch_i; ++ry) {
    const std::size_t crow = static_cast<std::size_t>(ry) * cw;
    const std::size_t up_row = static_cast<std::size_t>(ry - ky2) * cw;
    for (int rx = 0; rx < cw_i; ++rx) {
      if (h_edge[crow + static_cast<std::size_t>(rx)] == 0U) {
        continue;
      }
      const int up_lo = std::max(0, rx - 2 * ky2);
      const int up_hi = std::min(cw_i - 1, rx + 2 * ky2);
      bool matched = false;
      for (int rx_up = up_lo; rx_up <= up_hi; ++rx_up) {
        if (h_edge[up_row + static_cast<std::size_t>(rx_up)] == 0U) {
          continue;
        }
        const int dx = rx - rx_up;
        if (std::abs(dx) < 2) {
          continue;  // Strictly vertical edge — not an oblique 3D triangle wedge.
        }
        const int rx_dn = rx + dx;
        if (!has_h_edge_near(ry + ky2, rx_dn - 1, rx_dn + 1)) {
          continue;
        }
        // Verify continuous collinear edge across intermediate steps so disconnected rows of text
        // separated by blank inter-line spacing never match as a continuous triangle edge.
        bool all_steps_ok = true;
        for (const int dy_step : {-3 * ky_q, -2 * ky_q, -ky_q, -2, 2, ky_q, 2 * ky_q, 3 * ky_q}) {
          const int pred_x = rx + static_cast<int>(std::lround(
                                      (static_cast<double>(dy_step) * static_cast<double>(dx)) /
                                      static_cast<double>(ky2)));
          if (!has_h_edge_near(ry + dy_step, pred_x - 2, pred_x + 2)) {
            all_steps_ok = false;
            break;
          }
        }
        if (all_steps_ok) {
          matched = true;
          break;
        }
      }
      if (matched) {
        ++oblique_collinear_edges;
      }
    }
  }

  for (int rx = kx2; rx + kx2 < cw_i; ++rx) {
    for (int ry = 0; ry < ch_i; ++ry) {
      if (v_edge[static_cast<std::size_t>(ry) * cw + static_cast<std::size_t>(rx)] == 0U) {
        continue;
      }
      const int left_lo = std::max(0, ry - 2 * kx2);
      const int left_hi = std::min(ch_i - 1, ry + 2 * kx2);
      bool matched = false;
      for (int ry_l = left_lo; ry_l <= left_hi; ++ry_l) {
        if (v_edge[static_cast<std::size_t>(ry_l) * cw + static_cast<std::size_t>(rx - kx2)] ==
            0U) {
          continue;
        }
        const int dy = ry - ry_l;
        if (std::abs(dy) < 2) {
          continue;  // Strictly horizontal edge — not an oblique 3D triangle wedge.
        }
        const int ry_r = ry + dy;
        if (!has_v_edge_near(rx + kx2, ry_r - 1, ry_r + 1)) {
          continue;
        }
        bool all_steps_ok = true;
        for (const int dx_step : {-3 * kx_q, -2 * kx_q, -kx_q, -2, 2, kx_q, 2 * kx_q, 3 * kx_q}) {
          const int pred_y = ry + static_cast<int>(std::lround(
                                      (static_cast<double>(dx_step) * static_cast<double>(dy)) /
                                      static_cast<double>(kx2)));
          if (!has_v_edge_near(rx + dx_step, pred_y - 2, pred_y + 2)) {
            all_steps_ok = false;
            break;
          }
        }
        if (all_steps_ok) {
          matched = true;
          break;
        }
      }
      if (matched) {
        ++oblique_collinear_edges;
      }
    }
  }

  const std::uint32_t min_oblique_edges =
      std::max<std::uint32_t>(8U, (std::min(cw, ch) * 12U) / 100U);
  if (oblique_collinear_edges < min_oblique_edges) {
    return 0.0;
  }

  // 2. Measure the fraction of non-black central scanline + diagonal visits covered by long
  //    (>= 64px scaled to width) smooth/flat linear ramps (|second_derivative| <= 1 per channel).
  const std::uint32_t min_h_span = std::max<std::uint32_t>(8U, (64U * w + 640U) / 1280U);
  const std::uint32_t min_d_span = std::max<std::uint32_t>(6U, (45U * w + 640U) / 1280U);

  std::uint64_t total_non_black_visits = 0U;
  std::uint64_t long_ramp_visits = 0U;

  const auto accumulate_line = [&](std::uint32_t sx, std::uint32_t sy, int dx, int dy,
                                   std::uint32_t len, std::uint32_t min_span) noexcept {
    if (len < min_span) {
      return;
    }
    for (std::uint32_t k = 0U; k < len; ++k) {
      const auto gx = static_cast<std::uint32_t>(static_cast<int>(sx) + static_cast<int>(k) * dx);
      const auto gy = static_cast<std::uint32_t>(static_cast<int>(sy) + static_cast<int>(k) * dy);
      if (is_active_midtone_pixel(static_cast<std::size_t>(gy) * w + gx)) {
        ++total_non_black_visits;
      }
    }

    std::uint32_t last_counted_plus_one = 0U;
    std::uint32_t run_start = 0U;
    bool in_run = false;
    const auto flush_run = [&](std::uint32_t run_end_exclusive) noexcept {
      const std::uint32_t seg_first = run_start - 1U;
      const std::uint32_t seg_last = run_end_exclusive;
      const std::uint32_t seg_len = seg_last - seg_first + 1U;
      if (seg_len >= min_span) {
        const std::uint32_t count_from = std::max(seg_first, last_counted_plus_one);
        if (seg_last >= count_from) {
          long_ramp_visits += (seg_last - count_from + 1U);
          last_counted_plus_one = seg_last + 1U;
        }
      }
    };

    for (std::uint32_t k = 1U; k + 1U < len; ++k) {
      const auto gx0 =
          static_cast<std::uint32_t>(static_cast<int>(sx) + static_cast<int>(k - 1U) * dx);
      const auto gy0 =
          static_cast<std::uint32_t>(static_cast<int>(sy) + static_cast<int>(k - 1U) * dy);
      const auto gx1 = static_cast<std::uint32_t>(static_cast<int>(sx) + static_cast<int>(k) * dx);
      const auto gy1 = static_cast<std::uint32_t>(static_cast<int>(sy) + static_cast<int>(k) * dy);
      const auto gx2 =
          static_cast<std::uint32_t>(static_cast<int>(sx) + static_cast<int>(k + 1U) * dx);
      const auto gy2 =
          static_cast<std::uint32_t>(static_cast<int>(sy) + static_cast<int>(k + 1U) * dy);

      const std::size_t i0 = static_cast<std::size_t>(gy0) * w + gx0;
      const std::size_t i1 = static_cast<std::size_t>(gy1) * w + gx1;
      const std::size_t i2 = static_cast<std::size_t>(gy2) * w + gx2;

      bool smooth = false;
      if (is_active_midtone_pixel(i0) && is_active_midtone_pixel(i1) &&
          is_active_midtone_pixel(i2) && MaxRgbAbsDiff(image, i0, i1) <= 16 &&
          MaxRgbAbsDiff(image, i1, i2) <= 16) {
        const int r0 = image.rgba[i0 * 4U + 0U];
        const int g0 = image.rgba[i0 * 4U + 1U];
        const int b0 = image.rgba[i0 * 4U + 2U];
        const int r1 = image.rgba[i1 * 4U + 0U];
        const int g1 = image.rgba[i1 * 4U + 1U];
        const int b1 = image.rgba[i1 * 4U + 2U];
        const int r2 = image.rgba[i2 * 4U + 0U];
        const int g2 = image.rgba[i2 * 4U + 1U];
        const int b2 = image.rgba[i2 * 4U + 2U];
        smooth = (std::abs(r2 - 2 * r1 + r0) <= 1) && (std::abs(g2 - 2 * g1 + g0) <= 1) &&
                 (std::abs(b2 - 2 * b1 + b0) <= 1);
      }

      if (smooth) {
        if (!in_run) {
          run_start = k;
          in_run = true;
        }
      } else if (in_run) {
        flush_run(k);
        in_run = false;
      }
    }
    if (in_run) {
      flush_run(len - 1U);
    }
  };

  for (std::uint32_t ry = 0U; ry < ch; ++ry) {
    accumulate_line(x0, y0 + ry, 1, 0, cw, min_h_span);
  }
  for (std::uint32_t rx = 0U; rx < cw; ++rx) {
    accumulate_line(x0 + rx, y0, 1, 1, std::min(cw - rx, ch), min_d_span);
    accumulate_line(x0 + rx, y0, -1, 1, std::min(rx + 1U, ch), min_d_span);
  }
  for (std::uint32_t ry = 1U; ry < ch; ++ry) {
    accumulate_line(x0, y0 + ry, 1, 1, std::min(cw, ch - ry), min_d_span);
    accumulate_line(x0 + cw - 1U, y0 + ry, -1, 1, std::min(cw, ch - ry), min_d_span);
  }

  if (total_non_black_visits == 0U) {
    return 0.0;
  }
  return std::clamp(
      static_cast<double>(long_ramp_visits) / static_cast<double>(total_non_black_visits), 0.0,
      1.0);
}

struct FlatOcclusionBandResult {
  double flat_occlusion_band_ratio = 0.0;
  double max_abrupt_edge_run_ratio = 0.0;
  std::string orientation = "none";
  std::array<double, 4U> bounds_norm = {0.0, 0.0, 0.0, 0.0};
};

// Mirrors scripts/inspect_png.py::detect_flat_occlusion_band 1-for-1.
// Detects abrupt straight horizontal/vertical step edges bordering flat/low-detail occlusion bands
// while excluding symmetric pure-black cinematic letterbox/pillarbox bars and sparse/monochrome
// logo canvases (`unique_colors_5bit < 48` or pure-white >= 0.96 backdrop).
[[nodiscard]] FlatOcclusionBandResult DetectFlatOcclusionBand(std::uint32_t rw_u32,
                                                              std::uint32_t rh_u32,
                                                              std::span<const double> luma,
                                                              std::uint32_t unique_colors_5bit,
                                                              double non_black_ratio) {
  FlatOcclusionBandResult out{};
  if (rw_u32 < 32U || rh_u32 < 32U || unique_colors_5bit < 48U || non_black_ratio < 0.35) {
    return out;
  }
  const int rw = static_cast<int>(rw_u32);
  const int rh = static_cast<int>(rh_u32);
  if (luma.size() != static_cast<std::size_t>(rw_u32) * static_cast<std::size_t>(rh_u32)) {
    return out;
  }

  const auto luma_at = [&](int rx, int ry) noexcept -> double {
    return luma[static_cast<std::size_t>(ry) * static_cast<std::size_t>(rw_u32) +
                static_cast<std::size_t>(rx)];
  };

  const auto is_pure_black_strip = [&](int sx0, int sy0, int sx1, int sy1) noexcept -> bool {
    if (sx1 <= sx0 || sy1 <= sy0) {
      return false;
    }
    const int step_y = std::max(1, (sy1 - sy0) / 16);
    const int step_x = std::max(1, (sx1 - sx0) / 32);
    double sum = 0.0;
    double sq_sum = 0.0;
    std::uint64_t sample_n = 0U;
    for (int yy = sy0; yy < sy1; yy += step_y) {
      for (int xx = sx0; xx < sx1; xx += step_x) {
        const double v = luma_at(xx, yy);
        sum += v;
        sq_sum += v * v;
        ++sample_n;
      }
    }
    const double n = static_cast<double>(std::max<std::uint64_t>(1U, sample_n));
    const double mean = sum / n;
    const double var = std::max(0.0, (sq_sum / n) - (mean * mean));
    return mean < 0.015 && std::sqrt(var) < 0.015;
  };

  double best_ratio = 0.0;
  double best_run_ratio = 0.0;
  std::string best_orient = "none";
  std::array<double, 4U> best_bounds = {0.0, 0.0, 0.0, 0.0};

  const int min_h_run = std::max(16, static_cast<int>(0.35 * static_cast<double>(rw)));
  const int min_h_band = std::max(12, static_cast<int>(0.12 * static_cast<double>(rh)));
  constexpr double k_step_thresh = 0.075;
  const double total_area = static_cast<double>(rw) * static_cast<double>(rh);

  // Horizontal edge scan (catches bottom/top hard-cut occlusion bands & scissor height cuts).
  // Require both near (±2px) and wide (±4px) steps to share sign so 1-2px UI hairline frames
  // (e.g., Safe Area white outlines) do not trigger false positives.
  for (int ry = 4; ry < rh - 4; ++ry) {
    const int y_hi = std::min(rh - 1, ry + 2);
    const int y_lo = std::max(0, ry - 2);
    const int y_wide_hi = std::min(rh - 1, ry + 4);
    const int y_wide_lo = std::max(0, ry - 4);
    for (const int sign : {-1, 1}) {
      int best_len = 0;
      int best_sx = 0;
      int cur_len = 0;
      int cur_sx = 0;
      int gap = 0;
      for (int rx = 0; rx < rw; ++rx) {
        const double d_near = luma_at(rx, y_hi) - luma_at(rx, y_lo);
        const double d_wide = luma_at(rx, y_wide_hi) - luma_at(rx, y_wide_lo);
        const bool ok = (sign < 0) ? (d_near <= -k_step_thresh && d_wide <= -k_step_thresh)
                                   : (d_near >= k_step_thresh && d_wide >= k_step_thresh);
        if (ok) {
          if (cur_len == 0) {
            cur_sx = rx;
          }
          cur_len += 1 + gap;
          gap = 0;
          if (cur_len > best_len) {
            best_len = cur_len;
            best_sx = cur_sx;
          }
        } else if (cur_len > 0 && gap < 4) {
          ++gap;
        } else {
          cur_len = 0;
          gap = 0;
        }
      }
      if (best_len < min_h_run) {
        continue;
      }
      const int bx0 = best_sx;
      const int bx1 = std::min(rw, best_sx + best_len);
      const int by0 = (sign < 0) ? std::min(rh - 1, ry + 3) : 0;
      const int by1 = (sign < 0) ? rh : std::max(1, ry - 2);
      const int bh = by1 - by0;
      if (bh < min_h_band) {
        continue;
      }
      // Exclude symmetric pure-black cinematic letterbox bars.
      if ((bx1 - bx0) >= static_cast<int>(0.85 * static_cast<double>(rw))) {
        if (sign < 0 && is_pure_black_strip(0, 0, rw, std::min(rh, bh)) &&
            is_pure_black_strip(bx0, by0, bx1, by1)) {
          continue;
        }
        if (sign > 0 && is_pure_black_strip(0, std::max(0, rh - bh), rw, rh) &&
            is_pure_black_strip(bx0, by0, bx1, by1)) {
          continue;
        }
      }
      // Measure band flatness (low local gradient & low luma variance inside band).
      const int step_x = std::max(1, (bx1 - bx0) / 64);
      const int step_y = std::max(1, bh / 32);
      double lsum = 0.0;
      double lsq = 0.0;
      std::uint64_t smooth_cnt = 0U;
      std::uint64_t sample_cnt = 0U;
      for (int yy = by0; yy < by1 - 1; yy += step_y) {
        for (int xx = bx0; xx < bx1 - 1; xx += step_x) {
          const double v = luma_at(xx, yy);
          lsum += v;
          lsq += v * v;
          const double g = std::fabs(luma_at(xx + 1, yy) - v) + std::fabs(luma_at(xx, yy + 1) - v);
          if (g < 0.025) {
            ++smooth_cnt;
          }
          ++sample_cnt;
        }
      }
      if (sample_cnt == 0U) {
        continue;
      }
      const double inv_cnt = 1.0 / static_cast<double>(sample_cnt);
      const double b_mean = lsum * inv_cnt;
      const double b_std = std::sqrt(std::max(0.0, (lsq * inv_cnt) - (b_mean * b_mean)));
      const double smooth_ratio = static_cast<double>(smooth_cnt) * inv_cnt;
      if (smooth_ratio >= 0.80 && b_std <= 0.085 && b_mean < 0.96) {
        const double area_ratio =
            (static_cast<double>(bx1 - bx0) * static_cast<double>(bh)) / total_area;
        const double run_ratio = static_cast<double>(bx1 - bx0) / static_cast<double>(rw);
        if (area_ratio <= 0.75 && area_ratio > best_ratio) {
          best_ratio = area_ratio;
          best_run_ratio = run_ratio;
          best_orient = "horizontal";
          best_bounds = {
              static_cast<double>(bx0) / static_cast<double>(rw),
              static_cast<double>(by0) / static_cast<double>(rh),
              static_cast<double>(bx1) / static_cast<double>(rw),
              static_cast<double>(by1) / static_cast<double>(rh),
          };
        }
      }
    }
  }

  // Vertical edge scan (catches left/right hard-cut occlusion bands & scissor width cuts).
  const int min_v_run = std::max(16, static_cast<int>(0.35 * static_cast<double>(rh)));
  const int min_v_band = std::max(12, static_cast<int>(0.12 * static_cast<double>(rw)));
  for (int rx = 4; rx < rw - 4; ++rx) {
    const int x_hi = std::min(rw - 1, rx + 2);
    const int x_lo = std::max(0, rx - 2);
    const int x_wide_hi = std::min(rw - 1, rx + 4);
    const int x_wide_lo = std::max(0, rx - 4);
    for (const int sign : {-1, 1}) {
      int best_len = 0;
      int best_sy = 0;
      int cur_len = 0;
      int cur_sy = 0;
      int gap = 0;
      for (int ry = 0; ry < rh; ++ry) {
        const double d_near = luma_at(x_hi, ry) - luma_at(x_lo, ry);
        const double d_wide = luma_at(x_wide_hi, ry) - luma_at(x_wide_lo, ry);
        const bool ok = (sign < 0) ? (d_near <= -k_step_thresh && d_wide <= -k_step_thresh)
                                   : (d_near >= k_step_thresh && d_wide >= k_step_thresh);
        if (ok) {
          if (cur_len == 0) {
            cur_sy = ry;
          }
          cur_len += 1 + gap;
          gap = 0;
          if (cur_len > best_len) {
            best_len = cur_len;
            best_sy = cur_sy;
          }
        } else if (cur_len > 0 && gap < 4) {
          ++gap;
        } else {
          cur_len = 0;
          gap = 0;
        }
      }
      if (best_len < min_v_run) {
        continue;
      }
      const int by0 = best_sy;
      const int by1 = std::min(rh, best_sy + best_len);
      const int bx0 = (sign < 0) ? std::min(rw - 1, rx + 3) : 0;
      const int bx1 = (sign < 0) ? rw : std::max(1, rx - 2);
      const int bw = bx1 - bx0;
      if (bw < min_v_band) {
        continue;
      }
      // Exclude symmetric pure-black 4:3 pillarbox bars.
      if ((by1 - by0) >= static_cast<int>(0.85 * static_cast<double>(rh))) {
        if (sign < 0 && is_pure_black_strip(0, 0, std::min(rw, bw), rh) &&
            is_pure_black_strip(bx0, by0, bx1, by1)) {
          continue;
        }
        if (sign > 0 && is_pure_black_strip(std::max(0, rw - bw), 0, rw, rh) &&
            is_pure_black_strip(bx0, by0, bx1, by1)) {
          continue;
        }
      }
      const int step_x = std::max(1, bw / 32);
      const int step_y = std::max(1, (by1 - by0) / 64);
      double lsum = 0.0;
      double lsq = 0.0;
      std::uint64_t smooth_cnt = 0U;
      std::uint64_t sample_cnt = 0U;
      for (int yy = by0; yy < by1 - 1; yy += step_y) {
        for (int xx = bx0; xx < bx1 - 1; xx += step_x) {
          const double v = luma_at(xx, yy);
          lsum += v;
          lsq += v * v;
          const double g = std::fabs(luma_at(xx + 1, yy) - v) + std::fabs(luma_at(xx, yy + 1) - v);
          if (g < 0.025) {
            ++smooth_cnt;
          }
          ++sample_cnt;
        }
      }
      if (sample_cnt == 0U) {
        continue;
      }
      const double inv_cnt = 1.0 / static_cast<double>(sample_cnt);
      const double b_mean = lsum * inv_cnt;
      const double b_std = std::sqrt(std::max(0.0, (lsq * inv_cnt) - (b_mean * b_mean)));
      const double smooth_ratio = static_cast<double>(smooth_cnt) * inv_cnt;
      if (smooth_ratio >= 0.80 && b_std <= 0.085 && b_mean < 0.96) {
        const double area_ratio =
            (static_cast<double>(bw) * static_cast<double>(by1 - by0)) / total_area;
        const double run_ratio = static_cast<double>(by1 - by0) / static_cast<double>(rh);
        if (area_ratio <= 0.75 && area_ratio > best_ratio) {
          best_ratio = area_ratio;
          best_run_ratio = run_ratio;
          best_orient = "vertical";
          best_bounds = {
              static_cast<double>(bx0) / static_cast<double>(rw),
              static_cast<double>(by0) / static_cast<double>(rh),
              static_cast<double>(bx1) / static_cast<double>(rw),
              static_cast<double>(by1) / static_cast<double>(rh),
          };
        }
      }
    }
  }

  out.flat_occlusion_band_ratio = best_ratio;
  out.max_abrupt_edge_run_ratio = best_run_ratio;
  out.orientation = std::move(best_orient);
  out.bounds_norm = best_bounds;
  return out;
}

[[nodiscard]] const ReferenceCheckpoint* FindMatchingReferenceCheckpoint(
    const ReferenceSpec& spec, std::string_view label) noexcept {
  if (label.empty()) {
    return nullptr;
  }
  if (const ReferenceCheckpoint* exact = spec.FindCheckpoint(label); exact != nullptr) {
    return exact;
  }
  const ReferenceCheckpoint* best_prefix = nullptr;
  for (const auto& cp : spec.checkpoints) {
    if (!cp.id.empty() && label.starts_with(cp.id)) {
      if (best_prefix == nullptr || cp.id.size() > best_prefix->id.size()) {
        best_prefix = &cp;
      }
    }
  }
  return best_prefix;
}

[[nodiscard]] double ComputeMeanSsim(const RgbaImage& a, const RgbaImage& b) noexcept {
  if (a.empty() || b.empty() || a.width != b.width || a.height != b.height) {
    return 0.0;
  }
  const std::uint32_t w = a.width;
  const std::uint32_t h = a.height;

  constexpr double k_c1 = 6.5025;   // (0.01 * 255)^2
  constexpr double k_c2 = 58.5225;  // (0.03 * 255)^2

  const auto window_ssim = [&](std::uint32_t x0, std::uint32_t y0, std::uint32_t bw,
                               std::uint32_t bh) noexcept -> double {
    const double n = static_cast<double>(bw) * static_cast<double>(bh);
    double sum_x = 0.0;
    double sum_y = 0.0;
    double sum_xx = 0.0;
    double sum_yy = 0.0;
    double sum_xy = 0.0;
    for (std::uint32_t y = y0; y < y0 + bh; ++y) {
      const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
      for (std::uint32_t x = x0; x < x0 + bw; ++x) {
        const std::size_t idx = (row + x) * 4U;
        const double lx = PixelLuma255(a.rgba[idx], a.rgba[idx + 1U], a.rgba[idx + 2U]);
        const double ly = PixelLuma255(b.rgba[idx], b.rgba[idx + 1U], b.rgba[idx + 2U]);
        sum_x += lx;
        sum_y += ly;
        sum_xx += lx * lx;
        sum_yy += ly * ly;
        sum_xy += lx * ly;
      }
    }
    const double mu_x = sum_x / n;
    const double mu_y = sum_y / n;
    const double var_x = std::max(0.0, (sum_xx / n) - (mu_x * mu_x));
    const double var_y = std::max(0.0, (sum_yy / n) - (mu_y * mu_y));
    const double cov_xy = (sum_xy / n) - (mu_x * mu_y);
    const double num = (2.0 * mu_x * mu_y + k_c1) * (2.0 * cov_xy + k_c2);
    const double den = (mu_x * mu_x + mu_y * mu_y + k_c1) * (var_x + var_y + k_c2);
    if (den <= 0.0) {
      return 1.0;
    }
    return std::clamp(num / den, 0.0, 1.0);
  };

  if (w < 8U || h < 8U) {
    return window_ssim(0U, 0U, w, h);
  }

  double ssim_sum = 0.0;
  std::uint64_t blocks = 0U;
  for (std::uint32_t y = 0U; y + 8U <= h; y += 8U) {
    for (std::uint32_t x = 0U; x + 8U <= w; x += 8U) {
      ssim_sum += window_ssim(x, y, 8U, 8U);
      ++blocks;
    }
  }
  return (blocks > 0U) ? (ssim_sum / static_cast<double>(blocks)) : 0.0;
}

[[nodiscard]] double ComputeFrameDiffMad(const RgbaImage& a, const RgbaImage& b) noexcept {
  if (a.empty() || b.empty() || a.width != b.width || a.height != b.height) {
    return 1.0;
  }
  const std::size_t pixels = a.pixel_count();
  double abs_sum = 0.0;
  for (std::size_t i = 0U; i < pixels; ++i) {
    const std::size_t off = i * 4U;
    abs_sum += std::abs(static_cast<int>(a.rgba[off + 0U]) - static_cast<int>(b.rgba[off + 0U]));
    abs_sum += std::abs(static_cast<int>(a.rgba[off + 1U]) - static_cast<int>(b.rgba[off + 1U]));
    abs_sum += std::abs(static_cast<int>(a.rgba[off + 2U]) - static_cast<int>(b.rgba[off + 2U]));
  }
  return abs_sum / (static_cast<double>(pixels) * 3.0 * 255.0);
}

[[nodiscard]] RgbaImage ResizeRgbaBilinear(const RgbaImage& src, std::uint32_t dst_w,
                                           std::uint32_t dst_h) {
  RgbaImage dst{};
  if (src.empty() || dst_w == 0U || dst_h == 0U) {
    return dst;
  }
  if (src.width == dst_w && src.height == dst_h) {
    return src;
  }
  dst.width = dst_w;
  dst.height = dst_h;
  dst.rgba.resize(static_cast<std::size_t>(dst_w) * static_cast<std::size_t>(dst_h) * 4U);

  const double scale_x = static_cast<double>(src.width) / static_cast<double>(dst_w);
  const double scale_y = static_cast<double>(src.height) / static_cast<double>(dst_h);

  for (std::uint32_t y = 0U; y < dst_h; ++y) {
    const double sy = std::clamp((static_cast<double>(y) + 0.5) * scale_y - 0.5, 0.0,
                                 static_cast<double>(src.height - 1U));
    const auto y0 = static_cast<std::uint32_t>(std::floor(sy));
    const std::uint32_t y1 = std::min(y0 + 1U, src.height - 1U);
    const double fy = sy - static_cast<double>(y0);

    for (std::uint32_t x = 0U; x < dst_w; ++x) {
      const double sx = std::clamp((static_cast<double>(x) + 0.5) * scale_x - 0.5, 0.0,
                                   static_cast<double>(src.width - 1U));
      const auto x0 = static_cast<std::uint32_t>(std::floor(sx));
      const std::uint32_t x1 = std::min(x0 + 1U, src.width - 1U);
      const double fx = sx - static_cast<double>(x0);

      const std::size_t i00 = (static_cast<std::size_t>(y0) * src.width + x0) * 4U;
      const std::size_t i10 = (static_cast<std::size_t>(y0) * src.width + x1) * 4U;
      const std::size_t i01 = (static_cast<std::size_t>(y1) * src.width + x0) * 4U;
      const std::size_t i11 = (static_cast<std::size_t>(y1) * src.width + x1) * 4U;
      const std::size_t out_off = (static_cast<std::size_t>(y) * dst_w + x) * 4U;

      for (std::size_t c = 0U; c < 4U; ++c) {
        const double top = static_cast<double>(src.rgba[i00 + c]) * (1.0 - fx) +
                           static_cast<double>(src.rgba[i10 + c]) * fx;
        const double bot = static_cast<double>(src.rgba[i01 + c]) * (1.0 - fx) +
                           static_cast<double>(src.rgba[i11 + c]) * fx;
        const double val = top * (1.0 - fy) + bot * fy;
        dst.rgba[out_off + c] = static_cast<std::uint8_t>(std::clamp(std::lround(val), 0L, 255L));
      }
    }
  }
  return dst;
}

[[nodiscard]] RgbaImage BoxDownsampleRgba(const RgbaImage& src, std::uint32_t target_w,
                                          std::uint32_t target_h) {
  if (src.empty() || target_w == 0U || target_h == 0U) {
    return {};
  }
  if (src.width <= target_w || src.height <= target_h) {
    return ResizeRgbaBilinear(src, target_w, target_h);
  }
  RgbaImage dst{};
  dst.width = target_w;
  dst.height = target_h;
  dst.rgba.resize(static_cast<std::size_t>(target_w) * static_cast<std::size_t>(target_h) * 4U);

  for (std::uint32_t dy = 0U; dy < target_h; ++dy) {
    const std::uint32_t y0 = (dy * src.height) / target_h;
    const std::uint32_t y1 = std::max(y0 + 1U, ((dy + 1U) * src.height) / target_h);
    for (std::uint32_t dx = 0U; dx < target_w; ++dx) {
      const std::uint32_t x0 = (dx * src.width) / target_w;
      const std::uint32_t x1 = std::max(x0 + 1U, ((dx + 1U) * src.width) / target_w);
      std::uint64_t r_sum = 0U;
      std::uint64_t g_sum = 0U;
      std::uint64_t b_sum = 0U;
      std::uint64_t a_sum = 0U;
      std::uint64_t count = 0U;
      for (std::uint32_t y = y0; y < y1 && y < src.height; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * src.width;
        for (std::uint32_t x = x0; x < x1 && x < src.width; ++x) {
          const std::size_t off = (row + x) * 4U;
          r_sum += src.rgba[off + 0U];
          g_sum += src.rgba[off + 1U];
          b_sum += src.rgba[off + 2U];
          a_sum += src.rgba[off + 3U];
          ++count;
        }
      }
      const std::size_t out_off = (static_cast<std::size_t>(dy) * target_w + dx) * 4U;
      if (count > 0U) {
        dst.rgba[out_off + 0U] = static_cast<std::uint8_t>(r_sum / count);
        dst.rgba[out_off + 1U] = static_cast<std::uint8_t>(g_sum / count);
        dst.rgba[out_off + 2U] = static_cast<std::uint8_t>(b_sum / count);
        dst.rgba[out_off + 3U] = static_cast<std::uint8_t>(a_sum / count);
      }
    }
  }
  return dst;
}

[[nodiscard]] bool ReadTomlDouble(const toml::node* node, double* out) noexcept {
  if (node == nullptr) {
    return false;
  }
  if (const auto* fval = node->as_floating_point()) {
    *out = fval->get();
    return true;
  }
  if (const auto* ival = node->as_integer()) {
    *out = static_cast<double>(ival->get());
    return true;
  }
  return false;
}

[[nodiscard]] bool ReadTomlUint32(const toml::node* node, std::uint32_t* out) noexcept {
  if (node == nullptr) {
    return false;
  }
  const auto* ival = node->as_integer();
  if (ival == nullptr) {
    return false;
  }
  const std::int64_t raw = ival->get();
  if (raw < 0 || std::cmp_greater(raw, std::numeric_limits<std::uint32_t>::max())) {
    return false;
  }
  *out = static_cast<std::uint32_t>(raw);
  return true;
}

[[nodiscard]] bool ReadTomlUint64(const toml::node* node, std::uint64_t* out) noexcept {
  if (node == nullptr) {
    return false;
  }
  const auto* ival = node->as_integer();
  if (ival == nullptr || ival->get() < 0) {
    return false;
  }
  *out = static_cast<std::uint64_t>(ival->get());
  return true;
}

[[nodiscard]] bool ParseRoiAssertionTable(const toml::table& r_tbl, std::size_t r_idx,
                                          std::string_view context_prefix,
                                          PlaytestRoiAssertion* out_roi, std::string* out_error) {
  PlaytestRoiAssertion roi{};
  if (const auto* rn = r_tbl.get("name")) {
    const auto* s = rn->as_string();
    if (s == nullptr) {
      *out_error = std::string(context_prefix) + " roi #" + std::to_string(r_idx) +
                   " 'name' must be a string";
      return false;
    }
    roi.name = s->get();
  }
  if (roi.name.empty()) {
    roi.name = "roi_" + std::to_string(r_idx);
  }
  const std::string roi_prefix = std::string(context_prefix) + " roi '" + roi.name + "'";

  const auto parse_roi_coord = [&](const char* key, double* dst) -> bool {
    if (const auto* node = r_tbl.get(key)) {
      double v = 0.0;
      if (!ReadTomlDouble(node, &v) || !std::isfinite(v)) {
        *out_error = roi_prefix + " '" + std::string(key) + "' must be a finite number";
        return false;
      }
      *dst = v;
    }
    return true;
  };
  if (!parse_roi_coord("x0", &roi.x0) || !parse_roi_coord("y0", &roi.y0) ||
      !parse_roi_coord("x1", &roi.x1) || !parse_roi_coord("y1", &roi.y1)) {
    return false;
  }
  if (roi.x0 < 0.0 || roi.x0 >= roi.x1 || roi.x1 > 1.0 || roi.y0 < 0.0 || roi.y0 >= roi.y1 ||
      roi.y1 > 1.0) {
    *out_error = roi_prefix + " requires 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0";
    return false;
  }

  const auto parse_roi_range = [&](const char* key, double lo, double hi,
                                   std::optional<double>* dst) -> bool {
    if (const auto* node = r_tbl.get(key)) {
      double v = 0.0;
      if (!ReadTomlDouble(node, &v) || !std::isfinite(v) || v < lo || v > hi) {
        std::ostringstream oss;
        oss << roi_prefix << " '" << key << "' must be in [" << lo << ", " << hi << "]";
        *out_error = oss.str();
        return false;
      }
      *dst = v;
    }
    return true;
  };
  const auto parse_roi_nonneg = [&](const char* key, std::optional<double>* dst) -> bool {
    if (const auto* node = r_tbl.get(key)) {
      double v = 0.0;
      if (!ReadTomlDouble(node, &v) || !std::isfinite(v) || v < 0.0) {
        *out_error = roi_prefix + " '" + std::string(key) + "' must be a non-negative number";
        return false;
      }
      *dst = v;
    }
    return true;
  };

  if (!parse_roi_range("min_non_black_ratio", 0.0, 1.0, &roi.min_non_black_ratio) ||
      !parse_roi_range("max_non_black_ratio", 0.0, 1.0, &roi.max_non_black_ratio) ||
      !parse_roi_nonneg("min_edge_energy", &roi.min_edge_energy) ||
      !parse_roi_nonneg("max_edge_energy", &roi.max_edge_energy) ||
      !parse_roi_range("max_dominant_color_ratio", 0.0, 1.0, &roi.max_dominant_color_ratio) ||
      !parse_roi_range("min_mean_luma", 0.0, 1.0, &roi.min_mean_luma) ||
      !parse_roi_range("max_mean_luma", 0.0, 1.0, &roi.max_mean_luma) ||
      !parse_roi_range("min_r_mean", 0.0, 255.0, &roi.min_r_mean) ||
      !parse_roi_range("max_r_mean", 0.0, 255.0, &roi.max_r_mean) ||
      !parse_roi_range("min_g_mean", 0.0, 255.0, &roi.min_g_mean) ||
      !parse_roi_range("max_g_mean", 0.0, 255.0, &roi.max_g_mean) ||
      !parse_roi_range("min_b_mean", 0.0, 255.0, &roi.min_b_mean) ||
      !parse_roi_range("max_b_mean", 0.0, 255.0, &roi.max_b_mean) ||
      !parse_roi_range("min_saturation", 0.0, 1.0, &roi.min_saturation) ||
      !parse_roi_range("max_saturation", 0.0, 1.0, &roi.max_saturation) ||
      !parse_roi_nonneg("min_channel_dominance_ratio", &roi.min_channel_dominance_ratio) ||
      !parse_roi_range("max_flat_occlusion_band_ratio", 0.0, 1.0,
                       &roi.max_flat_occlusion_band_ratio) ||
      !parse_roi_range("min_centroid_x", 0.0, 1.0, &roi.min_centroid_x) ||
      !parse_roi_range("max_centroid_x", 0.0, 1.0, &roi.max_centroid_x) ||
      !parse_roi_range("min_centroid_y", 0.0, 1.0, &roi.min_centroid_y) ||
      !parse_roi_range("max_centroid_y", 0.0, 1.0, &roi.max_centroid_y) ||
      !parse_roi_range("max_border_clip_ratio", 0.0, 1.0, &roi.max_border_clip_ratio) ||
      !parse_roi_range("max_horizontal_asymmetry", 0.0, 1.0, &roi.max_horizontal_asymmetry)) {
    return false;
  }

  if (const auto* dc = r_tbl.get("dominant_channel")) {
    const auto* s = dc->as_string();
    if (s == nullptr) {
      *out_error = roi_prefix + " 'dominant_channel' must be a string";
      return false;
    }
    const std::string_view raw = TrimAscii(s->get());
    if (EqualsIgnoreCaseAscii(raw, "red")) {
      roi.dominant_channel = "red";
    } else if (EqualsIgnoreCaseAscii(raw, "green")) {
      roi.dominant_channel = "green";
    } else if (EqualsIgnoreCaseAscii(raw, "blue")) {
      roi.dominant_channel = "blue";
    } else if (EqualsIgnoreCaseAscii(raw, "neutral")) {
      roi.dominant_channel = "neutral";
    } else {
      *out_error = roi_prefix + " 'dominant_channel' must be one of red|green|blue|neutral";
      return false;
    }
  }

  if (const auto* uc = r_tbl.get("min_unique_colors_5bit")) {
    std::uint32_t v = 0U;
    if (!ReadTomlUint32(uc, &v)) {
      *out_error = roi_prefix + " 'min_unique_colors_5bit' must be a non-negative integer";
      return false;
    }
    roi.min_unique_colors_5bit = v;
  }

  const auto check_min_le_max = [&](const std::optional<double>& lo,
                                    const std::optional<double>& hi, const char* lo_name,
                                    const char* hi_name) -> bool {
    if (lo.has_value() && hi.has_value() && *lo > *hi) {
      *out_error = roi_prefix + " " + lo_name + " exceeds " + hi_name;
      return false;
    }
    return true;
  };
  if (!check_min_le_max(roi.min_non_black_ratio, roi.max_non_black_ratio, "min_non_black_ratio",
                        "max_non_black_ratio") ||
      !check_min_le_max(roi.min_edge_energy, roi.max_edge_energy, "min_edge_energy",
                        "max_edge_energy") ||
      !check_min_le_max(roi.min_mean_luma, roi.max_mean_luma, "min_mean_luma", "max_mean_luma") ||
      !check_min_le_max(roi.min_r_mean, roi.max_r_mean, "min_r_mean", "max_r_mean") ||
      !check_min_le_max(roi.min_g_mean, roi.max_g_mean, "min_g_mean", "max_g_mean") ||
      !check_min_le_max(roi.min_b_mean, roi.max_b_mean, "min_b_mean", "max_b_mean") ||
      !check_min_le_max(roi.min_saturation, roi.max_saturation, "min_saturation",
                        "max_saturation") ||
      !check_min_le_max(roi.min_centroid_x, roi.max_centroid_x, "min_centroid_x",
                        "max_centroid_x") ||
      !check_min_le_max(roi.min_centroid_y, roi.max_centroid_y, "min_centroid_y",
                        "max_centroid_y")) {
    return false;
  }

  *out_roi = std::move(roi);
  return true;
}

[[nodiscard]] bool IsGuestVirtualRangeReadable(const xello::memory::Memory& memory,
                                               std::uint32_t guest_addr,
                                               std::size_t byte_size) noexcept {
  if (guest_addr == 0U || byte_size == 0U) {
    return false;
  }
  const std::uint64_t end_addr = static_cast<std::uint64_t>(guest_addr) + byte_size;
  if (end_addr > 0x100000000ULL) {
    return false;
  }
  if (memory.IsPhysicalMirrorAddress(guest_addr)) {
    const std::uint32_t phys = memory.PhysicalMirrorToPhysical(guest_addr);
    return (static_cast<std::uint64_t>(phys) + byte_size) <= xello::memory::physical_ram_size;
  }
  constexpr std::uint64_t k_page = 0x1000ULL;
  for (std::uint64_t addr = guest_addr & ~0xFFFULL; addr < end_addr; addr += k_page) {
    if (memory.QueryProtect(static_cast<std::uint32_t>(addr)) ==
        xello::memory::PageAccess::kNoAccess) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool HasAnyNonZeroRgb(std::span<const std::uint8_t> rgba) noexcept {
  for (std::size_t i = 0U; i + 3U < rgba.size(); i += 4U) {
    if (rgba[i] != 0U || rgba[i + 1U] != 0U || rgba[i + 2U] != 0U) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool TryReadGuestFrontbufferRgba8(const Emulator& emulator, RgbaImage* out_image) {
  const Emulator::ScopedSharedLifecycleLock lifecycle_lock(emulator);
  const Emulator::SubsystemSnapshot snap = emulator.AcquireSubsystemSnapshot();
  const auto* gfx = snap.graphics_system.get();
  const auto* mem = snap.memory.get();
  if (gfx == nullptr || mem == nullptr || !mem->IsInitialized()) {
    return false;
  }

  const gpu::SwapEventInfo swap = gfx->LastSwapInfo();
  if (swap.frontbuffer_ptr == 0U) {
    return false;
  }

  const gpu::DisplayMode mode = gfx->GetCurrentDisplayMode();
  const std::uint32_t width = (swap.frontbuffer_width > 0U) ? swap.frontbuffer_width : mode.width;
  const std::uint32_t height =
      (swap.frontbuffer_height > 0U) ? swap.frontbuffer_height : mode.height;
  if (width == 0U || height == 0U || width > 4096U || height > 4096U) {
    return false;
  }

  const std::size_t byte_size =
      static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4U;
  if (byte_size > 64ULL * 1024ULL * 1024ULL) {
    return false;
  }

  const std::uint8_t* src = nullptr;
  if (IsGuestVirtualRangeReadable(*mem, swap.frontbuffer_ptr, byte_size)) {
    src = mem->TranslateVirtual(swap.frontbuffer_ptr);
  } else if (static_cast<std::uint64_t>(swap.frontbuffer_ptr) + byte_size <=
             xello::memory::physical_ram_size) {
    src = mem->TranslatePhysical(swap.frontbuffer_ptr);
  }
  if (src == nullptr) {
    return false;
  }

  out_image->width = width;
  out_image->height = height;
  out_image->rgba.resize(byte_size);
  std::memcpy(out_image->rgba.data(), src, byte_size);

  // If the guest frontbuffer stores RGBX (all alpha bytes == 0) with visible RGB data,
  // normalize alpha to 255 so saved PNGs render visibly in standard image viewers.
  bool any_nonzero_alpha = false;
  for (std::size_t i = 3U; i < byte_size; i += 4U) {
    if (out_image->rgba[i] != 0U) {
      any_nonzero_alpha = true;
      break;
    }
  }
  if (!any_nonzero_alpha && HasAnyNonZeroRgb(out_image->rgba)) {
    for (std::size_t i = 3U; i < byte_size; i += 4U) {
      out_image->rgba[i] = 255U;
    }
  }
  return true;
}

[[nodiscard]] bool CaptureFrameFromEmulator(const Emulator& emulator, RgbaImage* out_image,
                                            std::string* out_source) {
  if (out_image == nullptr || out_source == nullptr) {
    return false;
  }
  out_image->width = 0U;
  out_image->height = 0U;
  out_image->rgba.clear();
  *out_source = "unavailable";

  const Emulator::ScopedSharedLifecycleLock lifecycle_lock(emulator);
  const auto gfx_holder = emulator.graphics_system_shared();
  if (const auto* m4 = dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(gfx_holder.get())) {
    RgbaImage m4_img{};
    if (m4->ReadbackLastFrameRGBA8(&m4_img.rgba, &m4_img.width, &m4_img.height) &&
        !m4_img.empty()) {
      const gpu::metal4::Metal4GraphicsStats m4_stats = m4->Stats();
      if (m4_stats.draws_executed > 0U || HasAnyNonZeroRgb(m4_img.rgba)) {
        *out_image = std::move(m4_img);
        *out_source = "metal4_readback";
        return true;
      }
      // No Metal 4.1 draws yet and readback is blank: check if guest wrote directly to a
      // guest RAM frontbuffer (e.g. homebrew/synthetic software-rendered frontbuffer).
      RgbaImage fb_img{};
      if (TryReadGuestFrontbufferRgba8(emulator, &fb_img) && HasAnyNonZeroRgb(fb_img.rgba)) {
        *out_image = std::move(fb_img);
        *out_source = "guest_frontbuffer";
        return true;
      }
      *out_image = std::move(m4_img);
      *out_source = "metal4_readback";
      return true;
    }
  }

  if (TryReadGuestFrontbufferRgba8(emulator, out_image)) {
    *out_source = "guest_frontbuffer";
    return true;
  }
  return false;
}

void PushNullInputKeystrokeTransitions(hid::NullInputSystem& null_in, std::uint32_t user_index,
                                       std::uint16_t prev_buttons, std::uint16_t next_buttons) {
  const auto changed = static_cast<std::uint16_t>(prev_buttons ^ next_buttons);
  if (changed == 0U) {
    return;
  }
  for (std::uint32_t bit = 0U; bit < 16U; ++bit) {
    const auto mask = static_cast<std::uint16_t>(1U << bit);
    if ((changed & mask) == 0U) {
      continue;
    }
    const std::uint16_t vk = hid::XInputButtonBitToVirtualKey(mask);
    if (vk == 0U) {
      continue;
    }
    hid::XInputKeystroke ks{};
    ks.virtual_key = vk;
    ks.flags =
        ((next_buttons & mask) != 0U) ? hid::xinput_keystroke_keydown : hid::xinput_keystroke_keyup;
    ks.user_index = static_cast<std::uint8_t>(user_index);
    null_in.PushVirtualKeystroke(ks);
  }
}

void ApplyVirtualControllerState(Emulator& emulator, std::uint32_t user_index,
                                 const hid::XInputGamepad& gamepad) {
  const Emulator::ScopedSharedLifecycleLock lifecycle_lock(emulator);
  const auto input_holder = emulator.input_system_shared();
  hid::IInputSystem* input = input_holder.get();
  if (input == nullptr || user_index >= hid::max_input_users) {
    return;
  }
  if (auto* null_in = dynamic_cast<hid::NullInputSystem*>(input)) {
    hid::XInputState prev_state{};
    std::uint16_t prev_buttons = 0U;
    if (null_in->GetState(user_index, &prev_state) == hid::InputResult::kSuccess) {
      prev_buttons = prev_state.gamepad.buttons;
    }
    null_in->SetUserConnected(user_index, true);
    null_in->SetVirtualState(user_index, gamepad);
    PushNullInputKeystrokeTransitions(*null_in, user_index, prev_buttons, gamepad.buttons);
    return;
  }
  input->SetVirtualState(user_index, gamepad);
}

void ReleaseAllVirtualControllers(Emulator& emulator) {
  const Emulator::ScopedSharedLifecycleLock lifecycle_lock(emulator);
  const auto input_holder = emulator.input_system_shared();
  hid::IInputSystem* input = input_holder.get();
  if (input == nullptr) {
    return;
  }
  const hid::XInputGamepad neutral{};
  if (auto* null_in = dynamic_cast<hid::NullInputSystem*>(input)) {
    for (std::uint32_t u = 0U; u < hid::max_input_users; ++u) {
      hid::XInputState prev_state{};
      std::uint16_t prev_buttons = 0U;
      if (null_in->GetState(u, &prev_state) == hid::InputResult::kSuccess) {
        prev_buttons = prev_state.gamepad.buttons;
      }
      null_in->SetVirtualState(u, neutral);
      PushNullInputKeystrokeTransitions(*null_in, u, prev_buttons, 0U);
    }
    return;
  }
  for (std::uint32_t u = 0U; u < hid::max_input_users; ++u) {
    input->SetVirtualState(u, neutral);
  }
  if (auto* mac_in = dynamic_cast<hid::MacInputSystem*>(input)) {
    for (std::uint32_t u = 0U; u < hid::max_input_users; ++u) {
      mac_in->ClearVirtualState(u);
    }
  }
}

[[nodiscard]] double PercentileSorted(const std::vector<double>& sorted, double pct) noexcept {
  if (sorted.empty()) {
    return 0.0;
  }
  if (sorted.size() == 1U) {
    return sorted.front();
  }
  const double pos = std::clamp(pct, 0.0, 1.0) * static_cast<double>(sorted.size() - 1U);
  const auto lo = static_cast<std::size_t>(std::floor(pos));
  const auto hi = static_cast<std::size_t>(std::ceil(pos));
  const double frac = pos - static_cast<double>(lo);
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

struct SwapTelemetryTracker {
  std::mutex mutex;
  std::uint64_t session_start_ns = xello::base::QueryHostUptimeNs();
  double configured_warmup_ms = 0.0;
  bool warmup_explicit = false;
  std::uint64_t last_swap_count = 0U;
  std::uint64_t last_swap_ns = 0U;
  std::vector<double> frame_times_ms;
  std::vector<double> frame_elapsed_ms;
  std::vector<RssSample> rss_samples;
  double peak_rss_mib = 0.0;

  [[nodiscard]] double ElapsedMsFromNs(std::uint64_t timestamp_ns) const noexcept {
    if (timestamp_ns <= session_start_ns) {
      return 0.0;
    }
    return static_cast<double>(timestamp_ns - session_start_ns) / 1'000'000.0;
  }

  void RecordRssSampleLocked(double elapsed_ms, double rss_mib, bool force = false) {
    peak_rss_mib = std::max(peak_rss_mib, rss_mib);
    const double clamped_ms = std::max(0.0, elapsed_ms);
    if (!force && !rss_samples.empty()) {
      const double min_interval_ms = (clamped_ms < 5000.0) ? 25.0 : 250.0;
      if ((clamped_ms - rss_samples.back().elapsed_ms) < min_interval_ms) {
        return;
      }
    }
    const double mono_ms =
        rss_samples.empty() ? clamped_ms : std::max(clamped_ms, rss_samples.back().elapsed_ms);
    rss_samples.push_back(RssSample{.elapsed_ms = mono_ms, .rss_mib = rss_mib});
  }

  void SampleRss(bool force = false) {
    const double rss = QueryResidentMemoryMiB();
    const double elapsed_ms = ElapsedMsFromNs(xello::base::QueryHostUptimeNs());
    std::scoped_lock lock(mutex);
    RecordRssSampleLocked(elapsed_ms, rss, force);
  }

  void RecordSwapEvent(std::uint64_t swap_count, std::uint64_t timestamp_ns) {
    std::scoped_lock lock(mutex);
    if (swap_count == 0U || swap_count == last_swap_count) {
      return;
    }
    if (swap_count < last_swap_count) {
      // Title relaunch (@0x0257) reset the active graphics backend's swap counter.
      last_swap_count = swap_count;
      last_swap_ns = timestamp_ns;
      return;
    }
    if (last_swap_count > 0U && timestamp_ns > last_swap_ns) {
      const std::uint64_t delta_swaps = swap_count - last_swap_count;
      const double total_ms = static_cast<double>(timestamp_ns - last_swap_ns) / 1'000'000.0;
      const double per_swap_ms = total_ms / static_cast<double>(delta_swaps);
      const double prev_elapsed_ms = ElapsedMsFromNs(last_swap_ns);
      const std::uint64_t capped = std::min<std::uint64_t>(delta_swaps, 64U);
      for (std::uint64_t i = 0U; i < capped; ++i) {
        frame_times_ms.push_back(per_swap_ms);
        frame_elapsed_ms.push_back(prev_elapsed_ms + (per_swap_ms * static_cast<double>(i + 1U)));
      }
    }
    last_swap_count = swap_count;
    last_swap_ns = timestamp_ns;
  }

  void SampleFromEmulator(const Emulator& emulator) {
    SampleRss(/*force=*/false);
    const Emulator::ScopedSharedLifecycleLock lifecycle_lock(emulator);
    if (const auto gfx = emulator.graphics_system_shared(); gfx != nullptr) {
      const gpu::SwapEventInfo info = gfx->LastSwapInfo();
      const std::uint64_t sc = std::max(info.swap_count, gfx->swap_count());
      if (sc > 0U) {
        const std::uint64_t ts =
            (info.timestamp_ns != 0U) ? info.timestamp_ns : xello::base::QueryHostUptimeNs();
        RecordSwapEvent(sc, ts);
      }
    }
  }

  [[nodiscard]] PlaytestPerfSummary SnapshotPerf(double current_elapsed_ms = -1.0) {
    const double final_rss = QueryResidentMemoryMiB();
    const double now_ms = (current_elapsed_ms >= 0.0)
                              ? current_elapsed_ms
                              : ElapsedMsFromNs(xello::base::QueryHostUptimeNs());
    std::scoped_lock lock(mutex);
    RecordRssSampleLocked(now_ms, final_rss, /*force=*/true);
    std::optional<double> hitch_warmup_ms;
    if (warmup_explicit && configured_warmup_ms > 0.0) {
      hitch_warmup_ms = configured_warmup_ms;
    } else if (configured_warmup_ms > 0.0) {
      const double observed_span =
          std::max(now_ms, frame_elapsed_ms.empty() ? 0.0 : frame_elapsed_ms.back());
      if (observed_span >= configured_warmup_ms) {
        hitch_warmup_ms = configured_warmup_ms;
      }
    }
    return ComputePerfSummaryWithSoakTelemetry(frame_times_ms, frame_elapsed_ms, rss_samples,
                                               now_ms, 0.20, hitch_warmup_ms, peak_rss_mib,
                                               final_rss);
  }
};

struct PlaytestLaunchTarget {
  bool is_buffer = false;
  fs::path title_path;
  std::string module_name;
  std::span<const std::byte> xex_bytes;
};

[[nodiscard]] fs::path SiblingBaseDirectory(const fs::path& path) {
  if (path.empty()) {
    return {};
  }
  if (path.filename().empty()) {
    return path.parent_path().parent_path();
  }
  return path.parent_path();
}

[[nodiscard]] std::unique_ptr<vfs::VfsDevice> CreateReadOnlyDiscDevice(
    const fs::path& resolved_path, vfs::PackageFormat* out_format, std::string* out_error) {
  if (out_format != nullptr) {
    *out_format = vfs::PackageFormat::kUnknown;
  }
  std::error_code ec;
  if (!fs::exists(resolved_path, ec)) {
    if (out_error != nullptr) {
      *out_error = "target disc path not found: '" + resolved_path.string() + "'";
    }
    return nullptr;
  }

  const vfs::PackageFormat fmt = vfs::DetectPackageFormat(resolved_path);
  if (out_format != nullptr) {
    *out_format = fmt;
  }
  switch (fmt) {
    case vfs::PackageFormat::kDiscImage:
      return std::make_unique<vfs::DiscImageDevice>(vfs::kCdromDevicePath, resolved_path);
    case vfs::PackageFormat::kZArchive:
      return std::make_unique<vfs::DiscZArchiveDevice>(vfs::kCdromDevicePath, resolved_path);
    case vfs::PackageFormat::kStfs:
      return std::make_unique<vfs::StfsContainerDevice>(vfs::kCdromDevicePath, resolved_path);
    case vfs::PackageFormat::kSvod:
      return std::make_unique<vfs::XContentContainerDevice>(vfs::kCdromDevicePath, resolved_path);
    case vfs::PackageFormat::kHostDirectory:
      return std::make_unique<vfs::HostPathDevice>(vfs::kCdromDevicePath, resolved_path,
                                                   /*read_only=*/true);
    case vfs::PackageFormat::kUnknown:
      if (out_error != nullptr) {
        *out_error =
            "unsupported or unrecognized disc package format at '" + resolved_path.string() + "'";
      }
      return nullptr;
  }
  return nullptr;
}

[[nodiscard]] PlaytestReport ExecutePlaytestSession(const PlaytestLaunchTarget& target,
                                                    const EmulatorConfig& emu_config,
                                                    const PlaytestScript& script,
                                                    const PlaytestRunConfig& run_config) {
  const auto session_t0 = std::chrono::steady_clock::now();
  const auto elapsed_since_start_ms = [&]() -> double {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - session_t0)
        .count();
  };

  PlaytestReport report{};
  report.script_name = script.name;
  report.title_path = target.is_buffer ? target.module_name : target.title_path.string();
  report.output_dir = run_config.output_dir.string();
  report.steps_total = script.steps.size();

  const std::uint32_t max_ms = (run_config.max_ms > 0U)
                                   ? run_config.max_ms
                                   : ((script.default_max_ms > 0U) ? script.default_max_ms : 8000U);
  const std::uint32_t sample_ms = std::clamp(script.sample_interval_ms, 1U, 50U);
  const bool warmup_explicit = (run_config.cold_boot_warmup_ms > 0U) || (script.warmup_ms > 0U);
  const double configured_warmup_ms =
      (run_config.cold_boot_warmup_ms > 0U)
          ? static_cast<double>(run_config.cold_boot_warmup_ms)
          : ((script.warmup_ms > 0U) ? static_cast<double>(script.warmup_ms)
                                     : std::min(static_cast<double>(max_ms) * 0.20, 30000.0));
  // When a long bring-up budget (> 8 s) is explicitly requested on the built-in default_menu_probe
  // (or via extend_until_draw_or_deadline), keep executing until draws/swaps happen or `max_ms`
  // expires instead of stopping after ~1.8 s of short probe sleeps.
  const bool extended_bringup = run_config.extend_until_draw_or_deadline ||
                                (script.name == "default_menu_probe" &&
                                 script.source_path.empty() && run_config.max_ms > 8000U);

  VisualAnalyzerThresholds effective_thresholds = run_config.thresholds;
  if (run_config.reference_spec.has_value()) {
    const ReferenceSpec& spec = *run_config.reference_spec;
    effective_thresholds.max_tile_seam_score = spec.max_tile_seam_score;
    effective_thresholds.min_ref_structural_ssim = spec.min_structural_ssim;
    effective_thresholds.max_ref_color_hist_distance = spec.max_color_hist_distance;
    if (spec.native_fps > 0.0) {
      effective_thresholds.low_fps_threshold =
          spec.native_fps * std::clamp(1.0 - (spec.max_fps_drop_pct / 100.0), 0.1, 1.0);
    }
  }

  std::error_code ec;
  if (!run_config.output_dir.empty()) {
    fs::create_directories(run_config.output_dir / "frames", ec);
  }

  // Allocate SwapTelemetryTracker BEFORE Emulator and share ownership with the frame-present
  // callback so stack unwinding on any early return or exception can never cause a tracker UAF.
  auto tracker = std::make_shared<SwapTelemetryTracker>();
  tracker->session_start_ns = xello::base::QueryHostUptimeNs();
  tracker->configured_warmup_ms = configured_warmup_ms;
  tracker->warmup_explicit = warmup_explicit;

  if (run_config.require_live_metal4 && !emu_config.graphics_factory) {
    const auto caps = gpu::metal4::ProbeMetal4Capabilities();
    if (!caps.MeetsMinimumFloor()) {
      report.boot.ok = false;
      report.boot.stop_reason = "metal4_gpu_unavailable";
      report.issues.push_back(MakeIssue(
          IssueSeverity::kError, IssueCategory::kAssertionFailed, 0U, 0U,
          "Explicit Metal 4.1 backend requested, but live Apple9 + Metal 4.1 GPU device is "
          "unavailable (" +
              (caps.has_device
                   ? ("device '" + caps.device_name + "' lacks Apple9/Metal4 support")
                   : std::string("MTLCreateSystemDefaultDevice() returned nil / sandbox-blocked")) +
              ")",
          "xello-gpu-metal4 (device probe)"));
      report.error_count = 1U;
      report.ok = false;
      report.passed = false;
      report.elapsed_ms = elapsed_since_start_ms();
      report.summary = "FAIL: live Metal 4.1 GPU unavailable";
      if (run_config.write_report_json && !run_config.output_dir.empty()) {
        const fs::path json_path = run_config.output_dir / "playtest_report.json";
        if (PlaytestHarness::WriteReportJson(report, json_path)) {
          report.report_json_path = json_path.string();
        }
      }
      return report;
    }
  }

  EmulatorConfig effective_emu_config = emu_config;
  if (effective_emu_config.content_root.empty() && !run_config.output_dir.empty()) {
    effective_emu_config.content_root = run_config.output_dir / "content";
    fs::create_directories(effective_emu_config.content_root, ec);
  }

  Emulator emulator;
  if (!emulator.Initialize(effective_emu_config)) {
    report.boot.ok = false;
    report.boot.stop_reason = "emulator_init_failed";
    report.issues.push_back(
        MakeIssue(IssueSeverity::kError, IssueCategory::kAssertionFailed, 0U, 0U,
                  "Failed to initialize Xello Emulator for playtest session", "xello-runtime"));
    report.error_count = 1U;
    report.ok = false;
    report.passed = false;
    report.elapsed_ms = elapsed_since_start_ms();
    report.summary = "FAIL: emulator initialization failed";
    if (run_config.write_report_json && !run_config.output_dir.empty()) {
      const fs::path json_path = run_config.output_dir / "playtest_report.json";
      if (PlaytestHarness::WriteReportJson(report, json_path)) {
        report.report_json_path = json_path.string();
      }
    }
    return report;
  }

  {
    const Emulator::ScopedSharedLifecycleLock init_gfx_lock(emulator);
    const auto init_gfx = emulator.graphics_system_shared();
    const auto* init_m4 = dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(init_gfx.get());
    if (run_config.require_live_metal4 && (init_m4 == nullptr || !init_m4->IsInitialized())) {
      report.boot.ok = false;
      report.boot.stop_reason = "metal4_gpu_unavailable";
    }
  }
  if (report.boot.stop_reason == "metal4_gpu_unavailable") {
    emulator.Shutdown();
    report.issues.push_back(MakeIssue(
        IssueSeverity::kError, IssueCategory::kAssertionFailed, 0U, 0U,
        "Explicit Metal 4.1 backend requested, but Metal4GraphicsSystem failed to initialize",
        "xello-gpu-metal4 (context initialization)"));
    report.error_count = 1U;
    report.ok = false;
    report.passed = false;
    report.elapsed_ms = elapsed_since_start_ms();
    report.summary = "FAIL: Metal4GraphicsSystem initialization failed";
    if (run_config.write_report_json && !run_config.output_dir.empty()) {
      const fs::path json_path = run_config.output_dir / "playtest_report.json";
      if (PlaytestHarness::WriteReportJson(report, json_path)) {
        report.report_json_path = json_path.string();
      }
    }
    return report;
  }

  class FramePresentCallbackGuard {
   public:
    FramePresentCallbackGuard(Emulator* emu, std::shared_ptr<SwapTelemetryTracker> tracker) noexcept
        : emu_(emu), tracker_(std::move(tracker)) {
      RebindIfNeeded();
    }
    ~FramePresentCallbackGuard() { Reset(); }
    FramePresentCallbackGuard(const FramePresentCallbackGuard&) = delete;
    FramePresentCallbackGuard& operator=(const FramePresentCallbackGuard&) = delete;
    FramePresentCallbackGuard(FramePresentCallbackGuard&&) = delete;
    FramePresentCallbackGuard& operator=(FramePresentCallbackGuard&&) = delete;

    void RebindIfNeeded() noexcept {
      if (emu_ == nullptr || tracker_ == nullptr) {
        return;
      }
      try {
        const Emulator::ScopedSharedLifecycleLock lock(*emu_);
        auto cur = emu_->graphics_system_shared();
        if (cur == bound_gfx_) {
          return;
        }
        if (auto* old_m4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(bound_gfx_.get());
            old_m4 != nullptr) {
          old_m4->SetFramePresentCallback(nullptr);
        }
        bound_gfx_ = std::move(cur);
        if (auto* new_m4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(bound_gfx_.get());
            new_m4 != nullptr) {
          auto tr = tracker_;
          new_m4->SetFramePresentCallback(
              [tr](std::uint32_t /*w*/, std::uint32_t /*h*/, std::uint64_t swap_count) {
                tr->RecordSwapEvent(swap_count, xello::base::QueryHostUptimeNs());
              });
        }
      } catch (...) {
        std::fputs(
            "PlaytestHarness::FramePresentCallbackGuard caught exception during RebindIfNeeded()\n",
            stderr);
      }
    }

    void Reset() noexcept {
      try {
        if (emu_ != nullptr) {
          const Emulator::ScopedSharedLifecycleLock lock(*emu_);
          if (auto* old_m4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(bound_gfx_.get());
              old_m4 != nullptr) {
            old_m4->SetFramePresentCallback(nullptr);
          }
          if (const auto cur = emu_->graphics_system_shared();
              cur != nullptr && cur != bound_gfx_) {
            if (auto* cur_m4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(cur.get());
                cur_m4 != nullptr) {
              cur_m4->SetFramePresentCallback(nullptr);
            }
          }
        }
      } catch (...) {
        std::fputs("PlaytestHarness::FramePresentCallbackGuard caught exception during Reset()\n",
                   stderr);
      }
      bound_gfx_.reset();
      emu_ = nullptr;
    }

   private:
    Emulator* emu_ = nullptr;
    std::shared_ptr<SwapTelemetryTracker> tracker_;
    std::shared_ptr<gpu::IGraphicsSystem> bound_gfx_;
  };

  FramePresentCallbackGuard frame_callback_guard(&emulator, tracker);
  // Capture baseline RSS immediately after Emulator initialization so rss_start_mib is always
  // populated even on rapid-exit or short-budget runs.
  tracker->SampleRss(/*force=*/true);

  // Launch the title on an RAII-guarded worker thread so the playtest harness can synchronously
  // inject virtual controller states, read back rendered frames, and assert live telemetry without
  // risking std::terminate() on exception or early return.
  class LaunchThreadGuard {
   public:
    LaunchThreadGuard(Emulator* emu, std::atomic<bool>* finished, std::thread&& worker) noexcept
        : emu_(emu), finished_(finished), thread_(std::move(worker)) {}
    ~LaunchThreadGuard() { StopAndJoin(); }
    LaunchThreadGuard(const LaunchThreadGuard&) = delete;
    LaunchThreadGuard& operator=(const LaunchThreadGuard&) = delete;
    LaunchThreadGuard(LaunchThreadGuard&&) = delete;
    LaunchThreadGuard& operator=(LaunchThreadGuard&&) = delete;

    void StopAndJoin() noexcept {
      try {
        while (finished_ != nullptr && !finished_->load(std::memory_order_acquire)) {
          if (emu_ != nullptr) {
            const Emulator::ScopedSharedLifecycleLock lock(*emu_);
            if (const auto ks = emu_->kernel_state_shared(); ks != nullptr) {
              ks->RequestTitleTermination(0U);
            }
          }
          if (finished_->load(std::memory_order_acquire)) {
            break;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (thread_.joinable()) {
          thread_.join();
        }
      } catch (...) {
        std::fputs("PlaytestHarness::LaunchThreadGuard caught exception during StopAndJoin()\n",
                   stderr);
      }
    }

   private:
    Emulator* emu_ = nullptr;
    std::atomic<bool>* finished_ = nullptr;
    std::thread thread_;
  };

  std::atomic<bool> launch_finished{false};
  BootReport boot_report{};
  const std::uint32_t emulator_timeout_ms = max_ms + 1500U;
  LaunchThreadGuard launch_guard(&emulator, &launch_finished, std::thread([&]() {
    if (target.is_buffer) {
      boot_report =
          emulator.LaunchXexBuffer(target.module_name, target.xex_bytes, emulator_timeout_ms);
    } else {
      boot_report = emulator.LaunchTitle(target.title_path, emulator_timeout_ms);
    }
    launch_finished.store(true, std::memory_order_release);
  }));

  const auto session_deadline = session_t0 + std::chrono::milliseconds(max_ms);

  // Wait briefly until guest execution actually starts (or the title finishes/fails fast).
  {
    const auto boot_wait_deadline =
        std::min(session_deadline, session_t0 + std::chrono::milliseconds(2000));
    while (!launch_finished.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < boot_wait_deadline) {
      frame_callback_guard.RebindIfNeeded();
      tracker->SampleFromEmulator(emulator);
      {
        const Emulator::ScopedSharedLifecycleLock lock(emulator);
        if (const auto ks = emulator.kernel_state_shared();
            ks != nullptr && (ks->ActiveThreadCount() > 0U || ks->total_threads_created() > 0U)) {
          break;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  }

  std::array<hid::XInputGamepad, hid::max_input_users> virtual_states{};
  std::optional<RgbaImage> prev_captured_image;
  std::optional<FrameVisualMetrics> prev_captured_metrics;
  bool gputrace_scheduled = false;
  std::uint64_t next_capture_index = 1U;
  bool all_steps_passed = true;

  const auto schedule_gputrace_if_requested = [&]() {
    if (!run_config.capture_gputrace_on_error || gputrace_scheduled ||
        run_config.output_dir.empty()) {
      return;
    }
    const Emulator::ScopedSharedLifecycleLock lock(emulator);
    const auto gfx = emulator.graphics_system_shared();
    auto* m4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(gfx.get());
    if (m4 == nullptr) {
      return;
    }
    const std::uint64_t target_frame = gfx->swap_count() + 1U;
    const fs::path trace_path = run_config.output_dir / "error_capture.gputrace";
    m4->ConfigureFrameCapture(target_frame, trace_path);
    report.gputrace_path = trace_path.string();
    gputrace_scheduled = true;
  };

  const auto observed_swap_count = [&]() -> std::uint64_t {
    const Emulator::ScopedSharedLifecycleLock lock(emulator);
    const auto gfx = emulator.graphics_system_shared();
    std::uint64_t swaps = (gfx != nullptr) ? gfx->swap_count() : 0U;
    if (const auto* m4 = dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(gfx.get());
        m4 != nullptr) {
      swaps = std::max(swaps, m4->Stats().swaps_committed);
    }
    return swaps;
  };

  const auto has_render_activity = [&]() -> bool {
    const Emulator::ScopedSharedLifecycleLock lock(emulator);
    const auto gfx = emulator.graphics_system_shared();
    if (const auto* m4 = dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(gfx.get());
        m4 != nullptr) {
      const auto st = m4->Stats();
      return st.draws_executed > 0U && std::max(m4->swap_count(), st.swaps_committed) > 0U;
    }
    return (gfx != nullptr) && (gfx->swap_count() > 0U);
  };

  const auto record_timeline_point = [&](std::size_t step_idx,
                                         std::string_view label) -> std::uint64_t {
    PlaytestSwapTimelinePoint pt{};
    pt.step_index = step_idx;
    pt.step_label = std::string(label);
    pt.elapsed_ms = elapsed_since_start_ms();
    {
      const Emulator::ScopedSharedLifecycleLock lock(emulator);
      if (const auto gfx = emulator.graphics_system_shared(); gfx != nullptr) {
        pt.swaps = gfx->swap_count();
        if (const auto* m4 = dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(gfx.get());
            m4 != nullptr) {
          const gpu::metal4::Metal4GraphicsStats st = m4->Stats();
          pt.swaps = std::max(pt.swaps, st.swaps_committed);
          pt.draws = st.draws_executed;
          pt.resolves = st.resolves_executed;
          pt.tier_a = st.tier_a_passes;
          pt.tier_b = st.tier_b_passes;
        }
      }
    }
    const std::uint64_t swaps_out = pt.swaps;
    report.diagnostics.swap_timeline.push_back(std::move(pt));
    return swaps_out;
  };

  const auto wait_loop = [&](std::uint32_t wait_ms, std::uint32_t wait_swaps,
                             std::uint64_t start_swaps, bool require_render_activity = false) {
    const auto step_t0 = std::chrono::steady_clock::now();
    const auto step_deadline =
        (wait_ms > 0U) ? std::min(session_deadline, step_t0 + std::chrono::milliseconds(wait_ms))
                       : session_deadline;
    while (!launch_finished.load(std::memory_order_acquire)) {
      frame_callback_guard.RebindIfNeeded();
      tracker->SampleFromEmulator(emulator);
      const std::uint64_t cur_swaps = observed_swap_count();
      const bool swaps_satisfied = (wait_swaps == 0U) || (cur_swaps >= start_swaps + wait_swaps);
      const bool render_satisfied = !require_render_activity || has_render_activity();
      const bool time_satisfied =
          (wait_ms == 0U) || (std::chrono::steady_clock::now() >= step_deadline);
      if (wait_swaps > 0U && wait_ms > 0U) {
        if ((swaps_satisfied && render_satisfied) ||
            std::chrono::steady_clock::now() >= step_deadline) {
          break;
        }
      } else if (wait_swaps > 0U) {
        if ((swaps_satisfied && render_satisfied) ||
            std::chrono::steady_clock::now() >= session_deadline) {
          break;
        }
      } else if (require_render_activity) {
        if (render_satisfied || time_satisfied) {
          break;
        }
      } else {
        if (time_satisfied) {
          break;
        }
      }
      if (std::chrono::steady_clock::now() >= session_deadline) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(sample_ms));
    }
  };

  const auto perform_capture =
      [&](std::size_t step_idx, std::string_view raw_label, const std::string& golden_file,
          bool check_frozen_anomaly, std::uint32_t settle_non_black_swaps = 0U,
          std::optional<double> settle_min_non_black_ratio = std::nullopt,
          std::uint64_t* out_settled_swaps = nullptr, bool* out_settle_cut_short_by_cap = nullptr,
          std::size_t* out_ref_ui_roi_failures = nullptr) -> PlaytestCapturedFrame {
    if (out_settled_swaps != nullptr) {
      *out_settled_swaps = 0U;
    }
    if (out_settle_cut_short_by_cap != nullptr) {
      *out_settle_cut_short_by_cap = false;
    }
    if (out_ref_ui_roi_failures != nullptr) {
      *out_ref_ui_roi_failures = 0U;
    }
    PlaytestCapturedFrame cf{};
    cf.capture_index = next_capture_index++;
    cf.step_index = step_idx;
    cf.label = raw_label.empty() ? ("step_" + std::to_string(step_idx)) : std::string(raw_label);
    cf.swap_count = observed_swap_count();
    cf.timestamp_ms = elapsed_since_start_ms();

    RgbaImage captured{};
    bool got_frame = CaptureFrameFromEmulator(emulator, &captured, &cf.source);
    cf.swap_count = std::max(cf.swap_count, observed_swap_count());
    bool settle_cut_short_by_cap = false;

    if (settle_non_black_swaps > 0U) {
      const double min_ratio =
          settle_min_non_black_ratio.value_or(run_config.thresholds.black_screen_non_black_ratio);
      std::uint64_t settled_swaps = 0U;
      std::uint64_t cur_swap = cf.swap_count;
      double cur_ratio = (got_frame && !captured.empty()) ? ComputeNonBlackRatio(captured) : 0.0;

      while (cur_ratio < min_ratio && settled_swaps < settle_non_black_swaps &&
             !launch_finished.load(std::memory_order_acquire) &&
             std::chrono::steady_clock::now() < session_deadline) {
        std::uint64_t next_swap = cur_swap;
        while (!launch_finished.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() < session_deadline) {
          frame_callback_guard.RebindIfNeeded();
          tracker->SampleFromEmulator(emulator);
          next_swap = observed_swap_count();
          if (next_swap != cur_swap) {
            break;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (next_swap == cur_swap) {
          break;
        }

        RgbaImage retry_img{};
        std::string retry_source;
        const bool retry_ok = CaptureFrameFromEmulator(emulator, &retry_img, &retry_source);
        next_swap = std::max(next_swap, observed_swap_count());
        const std::uint64_t advance = (next_swap > cur_swap) ? (next_swap - cur_swap) : 1U;
        settled_swaps = std::min<std::uint64_t>(static_cast<std::uint64_t>(settle_non_black_swaps),
                                                settled_swaps + advance);
        cur_swap = next_swap;
        cf.swap_count = cur_swap;
        cf.timestamp_ms = elapsed_since_start_ms();

        if (retry_ok && !retry_img.empty()) {
          captured = std::move(retry_img);
          cf.source = std::move(retry_source);
          got_frame = true;
          cur_ratio = ComputeNonBlackRatio(captured);
        }
      }
      if (cur_ratio < min_ratio && settled_swaps < settle_non_black_swaps &&
          !launch_finished.load(std::memory_order_acquire) &&
          std::chrono::steady_clock::now() >= session_deadline) {
        settle_cut_short_by_cap = true;
      }
      if (out_settled_swaps != nullptr) {
        *out_settled_swaps = settled_swaps;
      }
      if (out_settle_cut_short_by_cap != nullptr) {
        *out_settle_cut_short_by_cap = settle_cut_short_by_cap;
      }
    }

    if (!got_frame || captured.empty()) {
      report.frames.push_back(cf);
      return cf;
    }

    if (!run_config.output_dir.empty()) {
      char prefix[32];
      std::snprintf(prefix, sizeof(prefix), "frame_%06llu_",
                    static_cast<unsigned long long>(cf.capture_index));
      const std::string fname = std::string(prefix) + SanitizeFilenameToken(cf.label) + ".png";
      const fs::path png_path = run_config.output_dir / "frames" / fname;
      if (WritePngFile(png_path, captured)) {
        cf.screenshot_path = png_path.string();
      }
    }

    const RgbaImage* prev_img_ptr = prev_captured_image ? &(*prev_captured_image) : nullptr;
    const FrameVisualMetrics* prev_met_ptr =
        prev_captured_metrics ? &(*prev_captured_metrics) : nullptr;
    cf.metrics = FrameQualityAnalyzer::Analyze(captured, prev_img_ptr, prev_met_ptr);

    std::string effective_golden_file = golden_file;
    bool using_ref_spec_checkpoint = false;
    if (effective_golden_file.empty()) {
      std::uint32_t live_title_id =
          run_config.reference_spec.has_value() ? run_config.reference_spec->title_id : 0U;
      if (live_title_id == 0U) {
        live_title_id = emulator.CaptureTelemetry().title_id;
      }
      if (live_title_id == 0U) {
        const Emulator::ScopedSharedLifecycleLock lock(emulator);
        if (const auto gfx = emulator.graphics_system_shared(); gfx != nullptr) {
          live_title_id = gfx->ActiveTitleId();
        }
      }
      const fs::path ref_png = PlaytestHarness::ResolveReferenceCheckpointPngPath(
          cf.label, live_title_id, run_config.reference_spec, run_config.golden_dir);
      if (!ref_png.empty()) {
        effective_golden_file = ref_png.string();
        using_ref_spec_checkpoint = true;
      }
    }

    if (!effective_golden_file.empty()) {
      const fs::path golden_path = (using_ref_spec_checkpoint || run_config.golden_dir.empty())
                                       ? fs::path(effective_golden_file)
                                       : (run_config.golden_dir / effective_golden_file);
      const PngDecodeResult golden_dec = ReadPngFile(golden_path);
      if (golden_dec.ok) {
        const GoldenCompareResult cmp = FrameQualityAnalyzer::CompareAgainstGolden(
            captured, golden_dec.image, effective_thresholds.golden_pixel_tolerance,
            /*allow_resize=*/using_ref_spec_checkpoint);
        if (cmp.ok) {
          cf.metrics.has_golden_comparison = true;
          cf.metrics.golden_file = effective_golden_file;
          cf.metrics.golden_ssim = cmp.ssim;
          cf.metrics.golden_psnr_db = cmp.psnr_db;
          cf.metrics.ref_color_hist_distance = cmp.color_hist_distance;
          cf.metrics.ref_structural_ssim = cmp.structural_ssim;
          cf.metrics.max_abs_channel_error = cmp.max_abs_channel_error;
          cf.metrics.mismatched_pixel_ratio = cmp.mismatched_pixel_ratio;
          if (!run_config.output_dir.empty() && !cmp.diff_heatmap.empty()) {
            char prefix[32];
            std::snprintf(prefix, sizeof(prefix), "frame_%06llu_",
                          static_cast<unsigned long long>(cf.capture_index));
            const fs::path diff_path =
                run_config.output_dir / "frames" /
                (std::string(prefix) + SanitizeFilenameToken(cf.label) + "_diff.png");
            if (WritePngFile(diff_path, cmp.diff_heatmap)) {
              cf.diff_path = diff_path.string();
            }
          }
        } else {
          report.issues.push_back(
              MakeIssue(IssueSeverity::kError, IssueCategory::kGoldenSsimRegression, step_idx,
                        cf.capture_index, "Golden comparison failed: " + cmp.error_message,
                        "xello-gpu-metal4 (render target dimensions)", cf.screenshot_path));
        }
      } else {
        report.issues.push_back(MakeIssue(
            IssueSeverity::kError, IssueCategory::kAssertionFailed, step_idx, cf.capture_index,
            "Unable to load golden reference PNG '" + golden_path.string() +
                "': " + golden_dec.error_message,
            "tests/playtest (golden assets)", cf.screenshot_path));
      }
    }

    if (run_config.emit_auto_issues && !settle_cut_short_by_cap) {
      VisualAnalyzerThresholds cap_thr = effective_thresholds;
      if (using_ref_spec_checkpoint) {
        // Real-console compressed capture keyframes use perceptual structural SSIM + color
        // histogram distance rather than pixel-exact raw SSIM.
        cap_thr.default_min_golden_ssim = 0.0;
      }
      if (!report.frames.empty() && cf.swap_count > report.frames.back().swap_count &&
          (cf.swap_count - report.frames.back().swap_count) > 8ULL) {
        // Checkpoints separated by >8 VdSwaps span distinct logo/menu scenes (e.g. dark boot logo
        // -> white Microsoft Studios splash); suppress consecutive-frame strobing false positives.
        cap_thr.flicker_min_luma_delta = 2.0;
      }
      auto anomalies = FrameQualityAnalyzer::DetectVisualAnomalies(
          cf.metrics, step_idx, cf.capture_index, cf.screenshot_path, cf.diff_path, cap_thr,
          check_frozen_anomaly);
      for (auto& issue : anomalies) {
        if (issue.severity == IssueSeverity::kError) {
          schedule_gputrace_if_requested();
        }
        report.issues.push_back(std::move(issue));
      }
      if (run_config.reference_spec.has_value() &&
          (cf.metrics.width != run_config.reference_spec->native_width ||
           cf.metrics.height != run_config.reference_spec->native_height)) {
        report.issues.push_back(MakeIssue(
            IssueSeverity::kInfo, IssueCategory::kAssertionFailed, step_idx, cf.capture_index,
            "Captured resolution " + std::to_string(cf.metrics.width) + "x" +
                std::to_string(cf.metrics.height) + " differs from reference native " +
                std::to_string(run_config.reference_spec->native_width) + "x" +
                std::to_string(run_config.reference_spec->native_height),
            "xello-gpu-metal4 (display mode / render target)", cf.screenshot_path, {},
            static_cast<double>(cf.metrics.width),
            static_cast<double>(run_config.reference_spec->native_width)));
      }
    }

    if (!settle_cut_short_by_cap && run_config.reference_spec.has_value()) {
      if (const ReferenceCheckpoint* ref_cp =
              FindMatchingReferenceCheckpoint(*run_config.reference_spec, cf.label);
          ref_cp != nullptr && !ref_cp->ui_rois.empty()) {
        auto ref_roi_issues = FrameQualityAnalyzer::EvaluateRoiAssertions(
            captured, ref_cp->ui_rois, step_idx, cf.capture_index, cf.screenshot_path,
            cf.diff_path);
        if (!ref_roi_issues.empty()) {
          schedule_gputrace_if_requested();
          if (out_ref_ui_roi_failures != nullptr) {
            *out_ref_ui_roi_failures = ref_roi_issues.size();
          }
          for (auto& iss : ref_roi_issues) {
            report.issues.push_back(std::move(iss));
          }
        }
      }
    }

    prev_captured_image = std::move(captured);
    prev_captured_metrics = cf.metrics;
    report.frames.push_back(cf);
    return cf;
  };

  // Execute declarative script steps sequentially.
  for (std::size_t step_idx = 0U; step_idx < script.steps.size(); ++step_idx) {
    if (std::chrono::steady_clock::now() >= session_deadline) {
      report.terminated_by_max_ms_cap = true;
      report.steps_skipped_by_cap = script.steps.size() - step_idx;
      break;
    }

    const PlaytestStep& step = script.steps[step_idx];
    PlaytestStepRecord rec{};
    rec.step_index = step_idx;
    rec.action = step.action;
    rec.label = step.label;
    rec.started_ms = elapsed_since_start_ms();
    rec.swaps_at_start = observed_swap_count();

    const std::uint32_t user = std::min(step.user_index, hid::max_input_users - 1U);

    switch (step.action) {
      case PlaytestAction::kPress: {
        // Guarantee a clean rising edge (0 -> 1 in XInputGetState + VK_PAD_* KEYDOWN) even if
        // the button was already held by an earlier `hold` step (hold gap >= 20 ms > 1 60Hz frame).
        if ((virtual_states[user].buttons & step.button_mask) != 0U) {
          virtual_states[user].buttons =
              static_cast<std::uint16_t>(static_cast<std::uint32_t>(virtual_states[user].buttons) &
                                         ~static_cast<std::uint32_t>(step.button_mask));
          ApplyVirtualControllerState(emulator, user, virtual_states[user]);
          wait_loop(std::max<std::uint32_t>(sample_ms, 20U), 0U, observed_swap_count());
        }

        const std::uint64_t press_start_swaps = observed_swap_count();
        virtual_states[user].buttons =
            static_cast<std::uint16_t>(virtual_states[user].buttons | step.button_mask);
        ApplyVirtualControllerState(emulator, user, virtual_states[user]);

        const std::uint32_t hold_ms =
            (step.duration_ms > 0U) ? step.duration_ms : ((step.duration_frames > 0U) ? 0U : 120U);
        wait_loop(hold_ms, step.duration_frames, press_start_swaps);

        // If the title is actively swapping but a slow frame / PSO compile hitch prevented any
        // VdSwap during `hold_ms`, extend the hold briefly until 1 swap commits so polling titles
        // (`XamInputGetState`) do not drop the button-press edge before release.
        if (step.duration_frames == 0U && press_start_swaps > 0U &&
            observed_swap_count() == press_start_swaps &&
            !launch_finished.load(std::memory_order_acquire) &&
            std::chrono::steady_clock::now() < session_deadline) {
          const std::uint32_t grace_ms =
              std::min<std::uint32_t>(std::max<std::uint32_t>(hold_ms * 2U, 300U), 600U);
          wait_loop(grace_ms, 1U, press_start_swaps);
        }

        virtual_states[user].buttons =
            static_cast<std::uint16_t>(static_cast<std::uint32_t>(virtual_states[user].buttons) &
                                       ~static_cast<std::uint32_t>(step.button_mask));
        ApplyVirtualControllerState(emulator, user, virtual_states[user]);

        if (step.release_after_ms > 0U) {
          const std::uint64_t post_swaps = observed_swap_count();
          wait_loop(step.release_after_ms, 0U, post_swaps);
        }
        rec.detail = "pressed " + FormatXboxButtonMask(step.button_mask) + " on user " +
                     std::to_string(user);
        break;
      }

      case PlaytestAction::kHold: {
        virtual_states[user].buttons =
            static_cast<std::uint16_t>(virtual_states[user].buttons | step.button_mask);
        ApplyVirtualControllerState(emulator, user, virtual_states[user]);
        if (step.duration_ms > 0U || step.duration_frames > 0U) {
          wait_loop(step.duration_ms, step.duration_frames, rec.swaps_at_start);
        }
        rec.detail = "holding " + FormatXboxButtonMask(step.button_mask) + " on user " +
                     std::to_string(user);
        break;
      }

      case PlaytestAction::kRelease: {
        if (step.button_mask == 0U) {
          virtual_states[user] = hid::XInputGamepad{};
          rec.detail = "released all inputs on user " + std::to_string(user);
        } else {
          virtual_states[user].buttons =
              static_cast<std::uint16_t>(static_cast<std::uint32_t>(virtual_states[user].buttons) &
                                         ~static_cast<std::uint32_t>(step.button_mask));
          rec.detail = "released " + FormatXboxButtonMask(step.button_mask) + " on user " +
                       std::to_string(user);
        }
        ApplyVirtualControllerState(emulator, user, virtual_states[user]);
        if (step.duration_ms > 0U || step.duration_frames > 0U) {
          wait_loop(step.duration_ms, step.duration_frames, rec.swaps_at_start);
        }
        break;
      }

      case PlaytestAction::kAnalog: {
        const hid::XInputGamepad start_state = virtual_states[user];
        hid::XInputGamepad target_state = start_state;
        if (step.lx.has_value()) {
          target_state.thumb_lx = NormalizedStickToInt16(*step.lx);
        }
        if (step.ly.has_value()) {
          target_state.thumb_ly = NormalizedStickToInt16(*step.ly);
        }
        if (step.rx.has_value()) {
          target_state.thumb_rx = NormalizedStickToInt16(*step.rx);
        }
        if (step.ry.has_value()) {
          target_state.thumb_ry = NormalizedStickToInt16(*step.ry);
        }
        if (step.lt.has_value()) {
          target_state.left_trigger = NormalizedTriggerToUint8(*step.lt);
        }
        if (step.rt.has_value()) {
          target_state.right_trigger = NormalizedTriggerToUint8(*step.rt);
        }

        if (step.ramp_ms > 0U) {
          const auto ramp_t0 = std::chrono::steady_clock::now();
          const auto ramp_end =
              std::min(session_deadline, ramp_t0 + std::chrono::milliseconds(step.ramp_ms));
          while (!launch_finished.load(std::memory_order_acquire)) {
            const auto now = std::chrono::steady_clock::now();
            const double elapsed = std::chrono::duration<double, std::milli>(now - ramp_t0).count();
            const double t = std::clamp(elapsed / static_cast<double>(step.ramp_ms), 0.0, 1.0);
            const auto lerp_i16 = [t](std::int16_t a, std::int16_t b) -> std::int16_t {
              return static_cast<std::int16_t>(
                  std::lround(static_cast<double>(a) + t * (static_cast<double>(b) - a)));
            };
            const auto lerp_u8 = [t](std::uint8_t a, std::uint8_t b) -> std::uint8_t {
              return static_cast<std::uint8_t>(
                  std::lround(static_cast<double>(a) + t * (static_cast<double>(b) - a)));
            };
            virtual_states[user].thumb_lx = lerp_i16(start_state.thumb_lx, target_state.thumb_lx);
            virtual_states[user].thumb_ly = lerp_i16(start_state.thumb_ly, target_state.thumb_ly);
            virtual_states[user].thumb_rx = lerp_i16(start_state.thumb_rx, target_state.thumb_rx);
            virtual_states[user].thumb_ry = lerp_i16(start_state.thumb_ry, target_state.thumb_ry);
            virtual_states[user].left_trigger =
                lerp_u8(start_state.left_trigger, target_state.left_trigger);
            virtual_states[user].right_trigger =
                lerp_u8(start_state.right_trigger, target_state.right_trigger);
            ApplyVirtualControllerState(emulator, user, virtual_states[user]);
            tracker->SampleFromEmulator(emulator);
            if (now >= ramp_end) {
              break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(sample_ms));
          }
        }

        virtual_states[user] = target_state;
        ApplyVirtualControllerState(emulator, user, virtual_states[user]);

        const std::uint32_t hold_ms =
            (step.duration_ms > 0U) ? step.duration_ms
                                    : ((step.release_after_ms > 0U) ? step.release_after_ms : 0U);
        if (hold_ms > 0U || step.duration_frames > 0U) {
          wait_loop(hold_ms, step.duration_frames, rec.swaps_at_start);
        }

        if (!step.hold_analog && (hold_ms > 0U || step.duration_frames > 0U)) {
          if (step.lx.has_value()) {
            virtual_states[user].thumb_lx = 0;
          }
          if (step.ly.has_value()) {
            virtual_states[user].thumb_ly = 0;
          }
          if (step.rx.has_value()) {
            virtual_states[user].thumb_rx = 0;
          }
          if (step.ry.has_value()) {
            virtual_states[user].thumb_ry = 0;
          }
          if (step.lt.has_value()) {
            virtual_states[user].left_trigger = 0U;
          }
          if (step.rt.has_value()) {
            virtual_states[user].right_trigger = 0U;
          }
          ApplyVirtualControllerState(emulator, user, virtual_states[user]);
        }
        rec.detail = "analog axes updated on user " + std::to_string(user);
        break;
      }

      case PlaytestAction::kWait: {
        std::uint32_t wait_ms =
            (step.duration_ms > 0U || step.wait_swaps > 0U) ? step.duration_ms : 100U;
        const bool expand_boot_wait =
            extended_bringup && step.label == "boot_settle" && step.wait_swaps > 0U;
        if (expand_boot_wait) {
          const std::uint32_t reserve_ms = (max_ms > 2000U) ? 1500U : 0U;
          wait_ms = std::max(wait_ms, max_ms - reserve_ms);
        }
        wait_loop(wait_ms, step.wait_swaps, rec.swaps_at_start, expand_boot_wait);
        rec.detail = "waited " + std::to_string(wait_ms) + " ms / " +
                     std::to_string(step.wait_swaps) + " swaps";
        break;
      }

      case PlaytestAction::kCapture: {
        std::uint64_t settled_swaps = 0U;
        bool settle_cut_short = false;
        std::size_t ref_ui_roi_failures = 0U;
        const PlaytestCapturedFrame cf =
            perform_capture(step_idx, step.label, step.golden_file, /*check_frozen_anomaly=*/true,
                            step.settle_non_black_swaps, step.settle_min_non_black_ratio,
                            &settled_swaps, &settle_cut_short, &ref_ui_roi_failures);
        rec.detail = "captured via " + cf.source +
                     (cf.screenshot_path.empty() ? "" : (" -> " + cf.screenshot_path));
        if (step.settle_non_black_swaps > 0U) {
          rec.detail += " (settled_swaps=" + std::to_string(settled_swaps) +
                        (settle_cut_short ? ", truncated_by_max_ms_cap" : "") + ")";
        }
        if (settle_cut_short) {
          report.terminated_by_max_ms_cap = true;
        }
        if (ref_ui_roi_failures > 0U) {
          rec.passed = false;
          rec.detail += " [ref_ui_roi failed: " + std::to_string(ref_ui_roi_failures) + "]";
        }
        if (step.forbid_geometry_explosion.value_or(false)) {
          const double max_geo = step.max_geometry_explosion_span_ratio.value_or(
              effective_thresholds.max_geometry_explosion_span_ratio);
          if (cf.source == "unavailable") {
            rec.passed = false;
            schedule_gputrace_if_requested();
            report.issues.push_back(MakeIssue(
                IssueSeverity::kError, IssueCategory::kAssertionFailed, step_idx, cf.capture_index,
                "capture forbid_geometry_explosion failed: no rendered frame available",
                "xello-gpu-metal4 (VdSwap / readback)"));
          } else if (cf.metrics.geometry_explosion_flat_span_ratio > max_geo) {
            rec.passed = false;
            schedule_gputrace_if_requested();
            report.issues.push_back(PlaytestIssue{
                .severity = IssueSeverity::kError,
                .category = IssueCategory::kGeometryExplosionSuspect,
                .step_index = step_idx,
                .frame_index = cf.capture_index,
                .screenshot_path = cf.screenshot_path,
                .diff_path = cf.diff_path,
                .metric_value = cf.metrics.geometry_explosion_flat_span_ratio,
                .threshold = max_geo,
                .diagnosis = "capture forbid_geometry_explosion failed: central viewport "
                             "flat/Gouraud wedge span ratio exceeded threshold",
                .suggested_subsystem = "cpu-a64 (vupkd3d128) / gpu-ucode (vfetch)",
            });
          }
        }
        if (step.forbid_flat_occlusion_band.value_or(false) ||
            step.max_flat_occlusion_band_ratio.has_value()) {
          const double max_band = step.max_flat_occlusion_band_ratio.value_or(
              effective_thresholds.max_flat_occlusion_band_ratio);
          if (cf.source == "unavailable") {
            rec.passed = false;
            schedule_gputrace_if_requested();
            report.issues.push_back(MakeIssue(
                IssueSeverity::kError, IssueCategory::kAssertionFailed, step_idx, cf.capture_index,
                "capture flat_occlusion_band check failed: no rendered frame available",
                "xello-gpu-metal4 (VdSwap / readback)"));
          } else if (cf.metrics.flat_occlusion_band_ratio > max_band) {
            rec.passed = false;
            schedule_gputrace_if_requested();
            report.issues.push_back(PlaytestIssue{
                .severity = IssueSeverity::kError,
                .category = IssueCategory::kFlatOcclusionBand,
                .step_index = step_idx,
                .frame_index = cf.capture_index,
                .screenshot_path = cf.screenshot_path,
                .diff_path = cf.diff_path,
                .metric_value = cf.metrics.flat_occlusion_band_ratio,
                .threshold = max_band,
                .diagnosis = "capture flat_occlusion_band check failed: abrupt hard-cut " +
                             cf.metrics.flat_occlusion_band_orientation +
                             " flat occlusion band ratio exceeded threshold",
                .suggested_subsystem =
                    "xello-gpu-metal4 / xello-gpu-ucode (scissor / eDRAM resolve height / "
                    "overlay draw)",
            });
          }
        }
        if (!step.rois.empty()) {
          if (!prev_captured_image.has_value() || prev_captured_image->empty() ||
              cf.source == "unavailable") {
            rec.passed = false;
            schedule_gputrace_if_requested();
            report.issues.push_back(MakeIssue(
                IssueSeverity::kError, IssueCategory::kAssertionFailed, step_idx, cf.capture_index,
                "capture roi assertions failed: no rendered frame available",
                "xello-gpu-metal4 (VdSwap / readback)"));
          } else {
            auto roi_issues = FrameQualityAnalyzer::EvaluateRoiAssertions(
                *prev_captured_image, step.rois, step_idx, cf.capture_index, cf.screenshot_path,
                cf.diff_path);
            if (!roi_issues.empty()) {
              rec.passed = false;
              schedule_gputrace_if_requested();
              rec.detail += " [roi failed: " + std::to_string(roi_issues.size()) + "]";
              for (auto& iss : roi_issues) {
                report.issues.push_back(std::move(iss));
              }
            }
          }
        }
        break;
      }

      case PlaytestAction::kAssertVisual: {
        const bool need_fresh_capture =
            report.frames.empty() || (!step.golden_file.empty() &&
                                      report.frames.back().metrics.golden_file != step.golden_file);
        if (need_fresh_capture) {
          (void)perform_capture(step_idx, step.label.empty() ? "assert_visual" : step.label,
                                step.golden_file, /*check_frozen_anomaly=*/false);
        }

        if (report.frames.empty() || report.frames.back().source == "unavailable") {
          rec.passed = false;
          rec.detail = "no rendered frame available for visual assertion";
          report.issues.push_back(
              MakeIssue(IssueSeverity::kError, IssueCategory::kAssertionFailed, step_idx, 0U,
                        "assert_visual failed: no rendered frame available from Metal 4.1 or "
                        "guest frontbuffer",
                        "xello-gpu-metal4 (VdSwap / readback)"));
          break;
        }

        const PlaytestCapturedFrame& cf = report.frames.back();
        const FrameVisualMetrics& m = cf.metrics;
        const auto fail_assert = [&](IssueCategory cat, double val, double thr, std::string msg,
                                     std::string subsys) {
          rec.passed = false;
          schedule_gputrace_if_requested();
          report.issues.push_back(PlaytestIssue{
              .severity = IssueSeverity::kError,
              .category = cat,
              .step_index = step_idx,
              .frame_index = cf.capture_index,
              .screenshot_path = cf.screenshot_path,
              .diff_path = cf.diff_path,
              .metric_value = val,
              .threshold = thr,
              .diagnosis = std::move(msg),
              .suggested_subsystem = std::move(subsys),
          });
        };

        if (step.expect_not_black.has_value() && *step.expect_not_black &&
            m.non_black_ratio < run_config.thresholds.black_screen_non_black_ratio) {
          fail_assert(IssueCategory::kAssertionFailed, m.non_black_ratio,
                      run_config.thresholds.black_screen_non_black_ratio,
                      "assert_visual expect_not_black failed: frame is effectively black",
                      "xello-gpu-metal4 (eDRAM resolve / VdSwap)");
        }
        if (step.min_non_black_ratio.has_value() && m.non_black_ratio < *step.min_non_black_ratio) {
          fail_assert(IssueCategory::kAssertionFailed, m.non_black_ratio, *step.min_non_black_ratio,
                      "assert_visual min_non_black_ratio failed",
                      "xello-gpu-metal4 (render pass / resolve)");
        }
        if (step.expect_changed_from_prev.has_value() && *step.expect_changed_from_prev) {
          if (!m.has_prev_comparison ||
              m.frame_diff_mad <= run_config.thresholds.frozen_frame_max_mad) {
            fail_assert(IssueCategory::kAssertionFailed, m.frame_diff_mad,
                        run_config.thresholds.frozen_frame_max_mad,
                        "assert_visual expect_changed_from_prev failed: frame did not change "
                        "after input/wait",
                        "xello-hid / xello-kernel (input handling or guest freeze)");
          }
        }
        if (step.max_tile_seam_score.has_value() && m.tile_seam_score > *step.max_tile_seam_score) {
          fail_assert(IssueCategory::kAssertionFailed, m.tile_seam_score, *step.max_tile_seam_score,
                      "assert_visual max_tile_seam_score failed: tile boundary seam detected",
                      "xello-gpu-metal4 (TextureCache untiling / eDRAM pitch)");
        }
        if (step.max_magenta_ratio.has_value() &&
            m.magenta_missing_shader_ratio > *step.max_magenta_ratio) {
          fail_assert(IssueCategory::kAssertionFailed, m.magenta_missing_shader_ratio,
                      *step.max_magenta_ratio,
                      "assert_visual max_magenta_ratio failed: missing-shader magenta pixels "
                      "exceeded limit",
                      "xello-gpu-ucode (MSL4 shader translation)");
        }
        if (step.min_golden_ssim.has_value()) {
          if (!m.has_golden_comparison) {
            fail_assert(IssueCategory::kAssertionFailed, 0.0, *step.min_golden_ssim,
                        "assert_visual min_golden_ssim failed: no golden comparison performed",
                        "tests/playtest (golden_file configuration)");
          } else if (m.golden_ssim < *step.min_golden_ssim) {
            fail_assert(IssueCategory::kGoldenSsimRegression, m.golden_ssim, *step.min_golden_ssim,
                        "assert_visual min_golden_ssim failed: SSIM below golden threshold",
                        "xello-gpu-metal4 (visual regression)");
          }
        }
        if (step.forbid_geometry_explosion.value_or(false)) {
          const double max_geo = step.max_geometry_explosion_span_ratio.value_or(
              effective_thresholds.max_geometry_explosion_span_ratio);
          if (m.geometry_explosion_flat_span_ratio > max_geo) {
            fail_assert(IssueCategory::kGeometryExplosionSuspect,
                        m.geometry_explosion_flat_span_ratio, max_geo,
                        "assert_visual forbid_geometry_explosion failed: central viewport "
                        "flat/Gouraud wedge span ratio exceeded threshold",
                        "cpu-a64 (vupkd3d128) / gpu-ucode (vfetch)");
          }
        }
        if (step.forbid_flat_occlusion_band.value_or(false) ||
            step.max_flat_occlusion_band_ratio.has_value()) {
          const double max_band = step.max_flat_occlusion_band_ratio.value_or(
              effective_thresholds.max_flat_occlusion_band_ratio);
          if (m.flat_occlusion_band_ratio > max_band) {
            fail_assert(
                IssueCategory::kFlatOcclusionBand, m.flat_occlusion_band_ratio, max_band,
                "assert_visual flat_occlusion_band check failed: abrupt hard-cut " +
                    m.flat_occlusion_band_orientation +
                    " flat occlusion band ratio exceeded threshold",
                "xello-gpu-metal4 / xello-gpu-ucode (scissor / eDRAM resolve height / overlay "
                "draw)");
          }
        }
        if (!step.rois.empty()) {
          if (!prev_captured_image.has_value() || prev_captured_image->empty()) {
            fail_assert(IssueCategory::kAssertionFailed, 0.0, 1.0,
                        "assert_visual roi assertions failed: no captured RGBA image available",
                        "xello-gpu-metal4 (VdSwap / readback)");
          } else {
            auto roi_issues = FrameQualityAnalyzer::EvaluateRoiAssertions(
                *prev_captured_image, step.rois, step_idx, cf.capture_index, cf.screenshot_path,
                cf.diff_path);
            if (!roi_issues.empty()) {
              rec.passed = false;
              schedule_gputrace_if_requested();
              for (auto& iss : roi_issues) {
                report.issues.push_back(std::move(iss));
              }
            }
          }
        }
        rec.detail = rec.passed ? "visual assertions passed" : "visual assertion(s) failed";
        break;
      }

      case PlaytestAction::kAssertPerf: {
        tracker->SampleFromEmulator(emulator);
        const PlaytestPerfSummary perf_now = tracker->SnapshotPerf(elapsed_since_start_ms());
        const TelemetrySnapshot tele_now = emulator.CaptureTelemetry();

        const auto fail_perf = [&](double val, double thr, std::string msg, std::string subsys) {
          rec.passed = false;
          report.issues.push_back(
              MakeIssue(IssueSeverity::kError, IssueCategory::kAssertionFailed, step_idx,
                        report.frames.empty() ? 0U : report.frames.back().capture_index,
                        std::move(msg), std::move(subsys), {}, {}, val, thr));
        };

        if (step.min_fps.has_value() && perf_now.sample_count > 0U &&
            perf_now.avg_fps < *step.min_fps) {
          fail_perf(perf_now.avg_fps, *step.min_fps, "assert_perf min_fps failed",
                    "xello-cpu-a64 / xello-gpu-metal4 (frame pacing)");
        }
        if (step.max_p99_frame_ms.has_value() && perf_now.sample_count > 0U &&
            perf_now.p99_ms > *step.max_p99_frame_ms) {
          fail_perf(perf_now.p99_ms, *step.max_p99_frame_ms, "assert_perf max_p99_frame_ms failed",
                    "xello-gpu-metal4 (pipeline compilation / frame stutters)");
        }
        if (step.max_hitches_100ms.has_value() &&
            perf_now.steady_state_hitches_gt_100ms > *step.max_hitches_100ms) {
          fail_perf(static_cast<double>(perf_now.steady_state_hitches_gt_100ms),
                    static_cast<double>(*step.max_hitches_100ms),
                    "assert_perf max_hitches_100ms failed (steady_state=" +
                        std::to_string(perf_now.steady_state_hitches_gt_100ms) +
                        ", cold_boot=" + std::to_string(perf_now.cold_boot_hitches_gt_100ms) + ")",
                    "xello-cpu-a64 / xello-gpu-metal4 (steady-state hitch elimination)");
        }
        if (step.max_total_hitches_100ms.has_value() &&
            perf_now.hitches_gt_100ms > *step.max_total_hitches_100ms) {
          fail_perf(static_cast<double>(perf_now.hitches_gt_100ms),
                    static_cast<double>(*step.max_total_hitches_100ms),
                    "assert_perf max_total_hitches_100ms failed (total=" +
                        std::to_string(perf_now.hitches_gt_100ms) + ")",
                    "xello-cpu-a64 / xello-gpu-metal4 (hitch elimination)");
        }
        if (step.max_audio_underruns.has_value() &&
            tele_now.audio_underruns > *step.max_audio_underruns) {
          fail_perf(static_cast<double>(tele_now.audio_underruns),
                    static_cast<double>(*step.max_audio_underruns),
                    "assert_perf max_audio_underruns failed",
                    "xello-apu (AUHAL / XMA2 ring buffer)");
        }
        if (step.max_rss_mib.has_value() && perf_now.peak_rss_mib > *step.max_rss_mib) {
          fail_perf(perf_now.peak_rss_mib, *step.max_rss_mib, "assert_perf max_rss_mib failed",
                    "xello-memory / xello-gpu-metal4 (memory residency)");
        }
        if (step.max_rss_slope_mib_per_min.has_value() && perf_now.rss_steady_sample_count >= 2U &&
            perf_now.rss_slope_mib_per_min > *step.max_rss_slope_mib_per_min) {
          fail_perf(perf_now.rss_slope_mib_per_min, *step.max_rss_slope_mib_per_min,
                    "assert_perf max_rss_slope_mib_per_min failed (sustained post-warmup RSS "
                    "growth)",
                    "xello-memory / xello-gpu-metal4 (UMA residency leak)");
        }
        rec.detail =
            rec.passed ? "performance assertions passed" : "performance assertion(s) failed";
        break;
      }

      case PlaytestAction::kSwapDisc: {
        const fs::path ref_title_path =
            target.is_buffer ? fs::path(target.module_name) : target.title_path;
        const fs::path resolved_disc_path = PlaytestHarness::ResolveDiscSwapPath(
            step.disc_path, ref_title_path, run_config.disc2_path);
        const auto fail_swap = [&](std::string msg) {
          rec.passed = false;
          rec.detail = msg;
          schedule_gputrace_if_requested();
          report.issues.push_back(
              MakeIssue(IssueSeverity::kError, IssueCategory::kAssertionFailed, step_idx,
                        report.frames.empty() ? 0U : report.frames.back().capture_index,
                        std::move(msg), "xello-vfs (swap_disc)"));
        };

        if (resolved_disc_path.empty()) {
          fail_swap("swap_disc failed: target disc_path is empty" +
                    (EqualsIgnoreCaseAscii(TrimAscii(step.disc_path), "{DISC2}")
                         ? std::string(" ({DISC2} placeholder requires --playtest-disc2)")
                         : std::string()));
          break;
        }

        vfs::PackageFormat detected_fmt = vfs::PackageFormat::kUnknown;
        std::string dev_err;
        std::unique_ptr<vfs::VfsDevice> new_dev =
            CreateReadOnlyDiscDevice(resolved_disc_path, &detected_fmt, &dev_err);
        if (!new_dev) {
          fail_swap("swap_disc failed: " + dev_err);
          break;
        }

        vfs::VfsStatus swap_status = vfs::VfsStatus::kNotFound;
        std::uint64_t new_gen = 0U;
        {
          const Emulator::ScopedSharedLifecycleLock lock(emulator);
          if (vfs::VirtualFileSystem* vfs_ptr = emulator.vfs(); vfs_ptr != nullptr) {
            swap_status = vfs_ptr->SwapDisc(std::move(new_dev));
            new_gen = vfs_ptr->disc_swap_generation();
          }
        }

        if (swap_status != vfs::VfsStatus::kSuccess) {
          fail_swap("swap_disc failed: VirtualFileSystem::SwapDisc returned " +
                    std::string(vfs::ToString(swap_status)) + " for '" +
                    resolved_disc_path.string() + "'");
          break;
        }

        if (step.duration_ms > 0U || step.wait_swaps > 0U || step.duration_frames > 0U) {
          const std::uint32_t target_swaps =
              (step.wait_swaps > 0U) ? step.wait_swaps : step.duration_frames;
          wait_loop(step.duration_ms, target_swaps, rec.swaps_at_start);
        }

        const std::string display_name = resolved_disc_path.filename().empty()
                                             ? resolved_disc_path.parent_path().filename().string()
                                             : resolved_disc_path.filename().string();
        rec.detail = "swapped disc to '" + display_name + "' [" +
                     std::string(vfs::ToString(detected_fmt)) +
                     "] (disc_swap_gen=" + std::to_string(new_gen) + ")";
        break;
      }
    }

    const std::string tl_label = rec.label.empty() ? std::string(ToString(rec.action)) : rec.label;
    rec.swaps_at_end = record_timeline_point(step_idx, tl_label);
    rec.duration_ms = elapsed_since_start_ms() - rec.started_ms;
    if (!rec.passed) {
      all_steps_passed = false;
    }
    report.steps.push_back(std::move(rec));
  }

  // Extended bring-up tail: when a caller requests a long budget and the title is still booting
  // without observed draw/swap activity after the probe steps finish, continue executing until
  // draws+swaps land or `session_deadline` is reached, then take one final capture.
  if (extended_bringup && !launch_finished.load(std::memory_order_acquire) &&
      std::chrono::steady_clock::now() < session_deadline && !has_render_activity()) {
    PlaytestStepRecord tail_rec{};
    tail_rec.step_index = script.steps.size();
    tail_rec.action = PlaytestAction::kWait;
    tail_rec.label = "bringup_extend";
    tail_rec.started_ms = elapsed_since_start_ms();
    tail_rec.swaps_at_start = observed_swap_count();
    wait_loop(0U, 0U, tail_rec.swaps_at_start, /*require_render_activity=*/true);
    if (has_render_activity() && !launch_finished.load(std::memory_order_acquire) &&
        std::chrono::steady_clock::now() < session_deadline) {
      wait_loop(250U, 1U, observed_swap_count(), /*require_render_activity=*/false);
    }
    tail_rec.swaps_at_end = record_timeline_point(script.steps.size(), "bringup_extend");
    tail_rec.duration_ms = elapsed_since_start_ms() - tail_rec.started_ms;
    tail_rec.detail = has_render_activity() ? "extended bring-up reached render activity"
                                            : "extended bring-up reached max_ms budget";
    report.steps.push_back(std::move(tail_rec));
    (void)perform_capture(script.steps.size() + 1U, "bringup_final", {},
                          /*check_frozen_anomaly=*/false);
  }

  // Snapshot live/stalled guest threads and unimplemented HLE hit count immediately before
  // requesting title termination (zero runtime overhead; PPCContext::lr is read only after
  // StopAndJoin() completes so host threads have strictly joined).
  struct PinnedThreadCapture {
    kernel::ObjectRef<kernel::XThread> thread;
    PlaytestActiveThreadInfo info{};
  };
  std::shared_ptr<kernel::KernelState> pinned_ks;
  std::vector<PinnedThreadCapture> pinned_threads;
  std::uint64_t live_unimpl_hits = 0U;
  {
    const Emulator::ScopedSharedLifecycleLock lock(emulator);
    pinned_ks = emulator.kernel_state_shared();
    if (pinned_ks != nullptr) {
      live_unimpl_hits = pinned_ks->hle_dispatcher().TotalUnimplementedHits();
      const auto threads = pinned_ks->GetAllThreads();
      pinned_threads.reserve(threads.size());
      for (const auto& th : threads) {
        if (!th) {
          continue;
        }
        PlaytestActiveThreadInfo info{};
        info.thread_id = th->thread_id();
        info.name = th->name();
        if (info.name.empty()) {
          info.name = "xthread-" + std::to_string(info.thread_id);
        }
        if (th->is_terminated()) {
          info.state = "terminated";
        } else if (th->is_running()) {
          info.state = "running";
        } else {
          info.state = "suspended";
        }
        info.start_address = th->start_address();
        info.last_pc = info.start_address;
        pinned_threads.push_back(PinnedThreadCapture{.thread = th, .info = std::move(info)});
      }
    }
  }

  // Cleanly release all virtual inputs and terminate the title so guest threads join promptly.
  const bool guest_finished_before_stop = launch_finished.load(std::memory_order_acquire);
  if (!report.terminated_by_max_ms_cap && !guest_finished_before_stop &&
      std::chrono::steady_clock::now() >= session_deadline) {
    report.terminated_by_max_ms_cap = true;
  }
  ReleaseAllVirtualControllers(emulator);
  frame_callback_guard.Reset();
  launch_guard.StopAndJoin();

  // All guest XThreads are now joined: safely extract final guest LR as last_pc and release refs
  // strictly before Emulator::Shutdown().
  report.diagnostics.active_threads.reserve(pinned_threads.size());
  for (auto& entry : pinned_threads) {
    if (entry.thread && entry.thread->context() != nullptr) {
      const auto lr = static_cast<std::uint32_t>(entry.thread->context()->lr);
      if (lr != 0U) {
        entry.info.last_pc = lr;
      }
    }
    report.diagnostics.active_threads.push_back(std::move(entry.info));
  }
  std::ranges::sort(report.diagnostics.active_threads,
                    [](const PlaytestActiveThreadInfo& a, const PlaytestActiveThreadInfo& b) {
                      return a.thread_id < b.thread_id;
                    });
  report.diagnostics.active_thread_count =
      static_cast<std::uint32_t>(report.diagnostics.active_threads.size());
  pinned_threads.clear();
  pinned_ks.reset();

  // Snapshot correlated final telemetry before Emulator::Shutdown().
  report.boot = std::move(boot_report);
  if (report.terminated_by_max_ms_cap && !guest_finished_before_stop && !report.boot.crashed &&
      (report.boot.stop_reason == "title_terminated" || report.boot.stop_reason == "timeout")) {
    report.boot.stop_reason = "max_ms_cap";
  }
  report.title_id = report.boot.title_id;
  report.media_id = report.boot.media_id;
  report.telemetry = emulator.CaptureTelemetry();
  report.perf = tracker->SnapshotPerf(elapsed_since_start_ms());

  {
    const Emulator::ScopedSharedLifecycleLock lock(emulator);
    if (const vfs::VirtualFileSystem* vfs_ptr = emulator.vfs(); vfs_ptr != nullptr) {
      report.diagnostics.disc_swap_generation = vfs_ptr->disc_swap_generation();
    }
    if (const auto gfx = emulator.graphics_system_shared(); gfx != nullptr) {
      report.gpu.backend_name = std::string(gfx->BackendName());
      report.gpu.swaps_committed = gfx->swap_count();
      if (const auto* m4 = dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(gfx.get())) {
        const gpu::metal4::Metal4GraphicsStats st = m4->Stats();
        report.gpu.draws_executed = st.draws_executed;
        report.gpu.resolves_executed = st.resolves_executed;
        report.gpu.swaps_committed = std::max(report.gpu.swaps_committed, st.swaps_committed);
        report.gpu.tier_a_passes = st.tier_a_passes;
        report.gpu.tier_b_passes = st.tier_b_passes;
        report.gpu.tier_escalations = st.tier_escalations;
        report.gpu.memexport_draws = st.memexport_draws;
        report.gpu.pipeline_compiles = st.pipelines.compiled_unspecialized_psos +
                                       st.pipelines.specialized_psos +
                                       st.pipelines.compiled_rov_psos;
        report.gpu.shader_compiles = st.pipelines.compiled_shaders;
        report.gpu.texture_cache_resident_bytes = st.textures.resident_bytes;
        report.gpu.texture_cache_entries = st.textures.cached_texture_count;
        report.gpu.texture_cache_hits = st.textures.cache_hits;
        report.gpu.texture_cache_misses = st.textures.cache_misses;
        report.gpu.texture_cache_lru_evictions = st.textures.lru_evictions;
        report.gpu.texture_staging_bytes = st.textures.staging_buffer_bytes;
        report.gpu.texture_staging_trims = st.textures.staging_trims;
        report.gpu.edram_private_resident_bytes = st.edram.private_resident_bytes;
        report.gpu.edram_surface_evictions = st.edram.surface_evictions;
        report.gpu.edram_staging_bytes = st.edram.staging_buffer_bytes;
        report.gpu.edram_staging_trims = st.edram.staging_trims;
        report.gpu.shader_archive_loaded = st.pipelines.archive_loaded;
        report.gpu.shader_archive_binary_hits = st.pipelines.archive_binary_hits;
        report.gpu.pipeline_hitches_gt_100ms = st.pipelines.hitches_gt_100ms;
        report.gpu.pipeline_max_get_or_create_ms = st.pipelines.max_get_or_create_ms;
        report.gpu.async_specializations_completed = st.pipelines.async_specializations_completed;
      }
    }
  }

  if (report.diagnostics.swap_timeline.empty()) {
    PlaytestSwapTimelinePoint final_pt{};
    final_pt.step_index = report.steps.size();
    final_pt.step_label = "session_end";
    final_pt.elapsed_ms = elapsed_since_start_ms();
    final_pt.swaps = std::max(report.boot.swaps, report.gpu.swaps_committed);
    final_pt.draws = report.gpu.draws_executed;
    final_pt.resolves = report.gpu.resolves_executed;
    final_pt.tier_a = report.gpu.tier_a_passes;
    final_pt.tier_b = report.gpu.tier_b_passes;
    report.diagnostics.swap_timeline.push_back(std::move(final_pt));
  }

  report.diagnostics.hle_calls_total = report.boot.hle_calls_total;
  std::uint64_t unimpl_hits_sum = 0U;
  for (const auto& hit : report.boot.unimplemented_ordinals) {
    unimpl_hits_sum += hit.hit_count;
  }
  report.diagnostics.unimplemented_ordinals_hit = std::max(unimpl_hits_sum, live_unimpl_hits);
  report.diagnostics.stalled =
      DetectSwapTimelineStall(report.diagnostics.swap_timeline, report.boot.stop_reason,
                              &report.diagnostics.stall_swap, &report.diagnostics.stall_since_ms);

  if (run_config.emit_auto_issues) {
    if (report.perf.sample_count >= 5U &&
        report.perf.avg_fps < effective_thresholds.low_fps_threshold) {
      report.issues.push_back(
          MakeIssue(IssueSeverity::kWarning, IssueCategory::kLowFps, report.steps.size(),
                    report.frames.empty() ? 0U : report.frames.back().capture_index,
                    "Average FPS dropped below target threshold during playtest",
                    "xello-cpu-a64 / xello-gpu-metal4 (frame throughput)", {}, {},
                    report.perf.avg_fps, effective_thresholds.low_fps_threshold));
    }
    if (report.perf.sample_count >= 5U &&
        (report.perf.p99_ms > effective_thresholds.stutter_p99_ms_threshold ||
         report.perf.steady_state_hitches_gt_100ms > 0U)) {
      report.issues.push_back(MakeIssue(
          IssueSeverity::kWarning, IssueCategory::kFrameStutter, report.steps.size(),
          report.frames.empty() ? 0U : report.frames.back().capture_index,
          "Elevated p99 frametime or steady-state >100 ms hitch observed during playtest "
          "(steady_state_hitches=" +
              std::to_string(report.perf.steady_state_hitches_gt_100ms) +
              ", cold_boot_hitches=" + std::to_string(report.perf.cold_boot_hitches_gt_100ms) + ")",
          "xello-gpu-metal4 (async PSO specialization / shader cache)", {}, {}, report.perf.p99_ms,
          effective_thresholds.stutter_p99_ms_threshold));
    } else if (report.perf.sample_count >= 5U && report.perf.cold_boot_hitches_gt_100ms > 0U) {
      report.issues.push_back(
          MakeIssue(IssueSeverity::kInfo, IssueCategory::kFrameStutter, report.steps.size(),
                    report.frames.empty() ? 0U : report.frames.back().capture_index,
                    "Cold-boot >100 ms hitch(es) observed during warmup window (" +
                        std::to_string(report.perf.cold_boot_hitches_gt_100ms) +
                        " cold-boot, 0 steady-state)",
                    "xello-cpu-a64 / xello-gpu-metal4 (cold boot JIT / shader archive warmup)", {},
                    {}, static_cast<double>(report.perf.cold_boot_hitches_gt_100ms), 0.0));
    }
    if (report.telemetry.audio_underruns > 0U) {
      report.issues.push_back(
          MakeIssue(IssueSeverity::kWarning, IssueCategory::kAudioUnderrun, report.steps.size(), 0U,
                    "AUHAL audio ring underruns detected during playtest",
                    "xello-apu (AUHAL / XMA2 decode timing)", {}, {},
                    static_cast<double>(report.telemetry.audio_underruns), 0.0));
    }
    if (report.perf.peak_rss_mib > run_config.thresholds.high_rss_mib_threshold) {
      report.issues.push_back(
          MakeIssue(IssueSeverity::kWarning, IssueCategory::kHighRss, report.steps.size(), 0U,
                    "Peak physical memory footprint exceeded high-RSS threshold",
                    "xello-memory / xello-gpu-metal4 (texture & heap residency)", {}, {},
                    report.perf.peak_rss_mib, run_config.thresholds.high_rss_mib_threshold));
    }
    if (!report.boot.unimplemented_ordinals.empty()) {
      std::string hits_desc;
      const std::size_t max_listed =
          std::min<std::size_t>(report.boot.unimplemented_ordinals.size(), 5U);
      for (std::size_t i = 0U; i < max_listed; ++i) {
        const auto& hit = report.boot.unimplemented_ordinals[i];
        if (i > 0U) {
          hits_desc += ", ";
        }
        hits_desc += hit.library + "!@" + std::to_string(hit.ordinal) + " (" + hit.name + ") x" +
                     std::to_string(hit.hit_count);
      }
      report.issues.push_back(MakeIssue(
          IssueSeverity::kInfo, IssueCategory::kUnimplementedKernelOrdinal, report.steps.size(), 0U,
          "Guest invoked " + std::to_string(report.boot.unimplemented_ordinals.size()) +
              " unique unimplemented kernel ordinal(s); top hit: " + hits_desc,
          "xello-kernel (xboxkrnl / xam HLE)", {}, {},
          static_cast<double>(report.boot.unimplemented_ordinals.size()), 0.0));
    }
  }

  emulator.Shutdown();

  for (const PlaytestIssue& issue : report.issues) {
    switch (issue.severity) {
      case IssueSeverity::kError:
        ++report.error_count;
        break;
      case IssueSeverity::kWarning:
        ++report.warning_count;
        break;
      case IssueSeverity::kInfo:
        ++report.info_count;
        break;
    }
  }

  report.elapsed_ms = elapsed_since_start_ms();
  report.passed =
      report.boot.ok && !report.boot.crashed && all_steps_passed && (report.error_count == 0U);
  report.ok = report.passed;
  report.diagnostics.compatibility_tier = PlaytestHarness::ClassifyCompatibilityTier(report);
  report.playable_rubric =
      run_config.reference_spec.has_value()
          ? PlaytestHarness::EvaluatePlayableRubric(report, *run_config.reference_spec)
          : PlaytestHarness::EvaluatePlayableRubric(report);

  {
    std::ostringstream sum;
    sum << (report.passed ? "PASS" : "FAIL") << " | script=" << report.script_name
        << " | tier=" << ToString(report.diagnostics.compatibility_tier)
        << " | swaps=" << report.boot.swaps << " | frames=" << report.frames.size()
        << " | errors=" << report.error_count << " | warnings=" << report.warning_count
        << " | stop=" << report.boot.stop_reason;
    report.summary = sum.str();
  }

  if (run_config.write_report_json && !run_config.output_dir.empty()) {
    const fs::path json_path = run_config.output_dir / "playtest_report.json";
    if (PlaytestHarness::WriteReportJson(report, json_path)) {
      report.report_json_path = json_path.string();
    }
  }

  return report;
}

}  // namespace

// ============================================================================
// Clean-Room PNG Codec Implementation
// ============================================================================

bool EncodePngRgba8(const RgbaImage& image, std::vector<std::uint8_t>* out_png,
                    std::string* error_out) {
  if (out_png == nullptr) {
    if (error_out != nullptr) {
      *error_out = "Null output vector passed to EncodePngRgba8";
    }
    return false;
  }
  if (image.empty()) {
    if (error_out != nullptr) {
      *error_out = "Cannot encode empty or malformed RgbaImage";
    }
    return false;
  }

  const std::size_t row_bytes = static_cast<std::size_t>(image.width) * 4U;
  const std::size_t raw_size = static_cast<std::size_t>(image.height) * (row_bytes + 1U);
  std::vector<std::uint8_t> raw_scanlines;
  raw_scanlines.reserve(raw_size);
  for (std::uint32_t y = 0U; y < image.height; ++y) {
    raw_scanlines.push_back(0x00U);  // PNG filter type 0 (None)
    const std::size_t row_off = static_cast<std::size_t>(y) * row_bytes;
    raw_scanlines.insert(raw_scanlines.end(),
                         image.rgba.begin() + static_cast<std::ptrdiff_t>(row_off),
                         image.rgba.begin() + static_cast<std::ptrdiff_t>(row_off + row_bytes));
  }

  // Zlib stream: CMF=0x78 (DEFLATE, 32 KiB window), FLG=0x01 (check bits so 0x7801 % 31 == 0).
  std::vector<std::uint8_t> zlib_stream;
  const std::size_t num_blocks = (raw_scanlines.size() + 65534U) / 65535U;
  zlib_stream.reserve(2U + raw_scanlines.size() + (num_blocks * 5U) + 4U);
  zlib_stream.push_back(0x78U);
  zlib_stream.push_back(0x01U);

  std::size_t offset = 0U;
  while (offset < raw_scanlines.size()) {
    const std::size_t chunk = std::min<std::size_t>(65535U, raw_scanlines.size() - offset);
    const bool is_final = (offset + chunk >= raw_scanlines.size());
    const auto len16 = static_cast<std::uint32_t>(chunk) & 0xFFFFU;
    const std::uint32_t nlen16 = (~len16) & 0xFFFFU;

    zlib_stream.push_back(is_final ? 0x01U : 0x00U);
    zlib_stream.push_back(static_cast<std::uint8_t>(len16 & 0xFFU));
    zlib_stream.push_back(static_cast<std::uint8_t>((len16 >> 8U) & 0xFFU));
    zlib_stream.push_back(static_cast<std::uint8_t>(nlen16 & 0xFFU));
    zlib_stream.push_back(static_cast<std::uint8_t>((nlen16 >> 8U) & 0xFFU));
    zlib_stream.insert(zlib_stream.end(),
                       raw_scanlines.begin() + static_cast<std::ptrdiff_t>(offset),
                       raw_scanlines.begin() + static_cast<std::ptrdiff_t>(offset + chunk));
    offset += chunk;
  }

  const std::uint32_t adler = ComputeAdler32(raw_scanlines);
  AppendBe32(&zlib_stream, adler);

  out_png->clear();
  out_png->reserve(k_png_signature.size() + 25U + zlib_stream.size() + 24U);
  out_png->insert(out_png->end(), k_png_signature.begin(), k_png_signature.end());

  std::vector<std::uint8_t> ihdr;
  ihdr.reserve(13U);
  AppendBe32(&ihdr, image.width);
  AppendBe32(&ihdr, image.height);
  ihdr.push_back(8U);  // bit depth
  ihdr.push_back(6U);  // color type RGBA
  ihdr.push_back(0U);  // compression method
  ihdr.push_back(0U);  // filter method
  ihdr.push_back(0U);  // interlace none
  AppendPngChunk(out_png, "IHDR", ihdr);
  AppendPngChunk(out_png, "IDAT", zlib_stream);
  AppendPngChunk(out_png, "IEND", {});
  return true;
}

PngDecodeResult DecodePngRgba8(std::span<const std::uint8_t> png_bytes) {
  PngDecodeResult res{};
  if (png_bytes.size() < k_png_signature.size() + 25U) {
    res.error_message = "PNG buffer too small";
    return res;
  }
  if (!std::equal(k_png_signature.begin(), k_png_signature.end(), png_bytes.begin())) {
    res.error_message = "Invalid PNG file signature";
    return res;
  }

  bool saw_ihdr = false;
  bool saw_iend = false;
  std::uint32_t width = 0U;
  std::uint32_t height = 0U;
  std::uint8_t bit_depth = 0U;
  std::uint8_t color_type = 0U;
  std::vector<std::uint8_t> idat_bytes;
  std::vector<std::uint8_t> plte_bytes;
  std::vector<std::uint8_t> trns_bytes;

  std::size_t pos = k_png_signature.size();
  while (pos + 12U <= png_bytes.size()) {
    const std::uint32_t chunk_len = ReadBe32(png_bytes, pos);
    const std::span<const std::uint8_t> type = png_bytes.subspan(pos + 4U, 4U);
    if (pos + 12U + static_cast<std::size_t>(chunk_len) > png_bytes.size()) {
      res.error_message = "Truncated PNG chunk";
      return res;
    }
    const std::span<const std::uint8_t> data = png_bytes.subspan(pos + 8U, chunk_len);
    const std::uint32_t expected_crc = ReadBe32(png_bytes, pos + 8U + chunk_len);
    const std::uint32_t actual_crc =
        ComputeCrc32(png_bytes.subspan(pos + 4U, 4U + static_cast<std::size_t>(chunk_len)));
    if (actual_crc != expected_crc) {
      res.error_message = "PNG chunk CRC-32 mismatch";
      return res;
    }

    const std::string_view tag(reinterpret_cast<const char*>(type.data()), 4U);
    if (tag == "IHDR") {
      if (chunk_len != 13U) {
        res.error_message = "Invalid IHDR chunk length";
        return res;
      }
      width = ReadBe32(data, 0U);
      height = ReadBe32(data, 4U);
      bit_depth = data[8];
      color_type = data[9];
      const std::uint8_t compression = data[10];
      const std::uint8_t filter = data[11];
      const std::uint8_t interlace = data[12];
      if (width == 0U || height == 0U || width > 16384U || height > 16384U) {
        res.error_message = "Unsupported PNG dimensions";
        return res;
      }
      if (bit_depth != 8U || compression != 0U || filter != 0U || interlace != 0U) {
        res.error_message = "Unsupported PNG format (requires 8-bit non-interlaced)";
        return res;
      }
      if (color_type != 0U && color_type != 2U && color_type != 3U && color_type != 4U &&
          color_type != 6U) {
        res.error_message = "Unsupported PNG color type (requires Gray/RGB/Indexed/GrayAlpha/RGBA)";
        return res;
      }
      saw_ihdr = true;
    } else if (tag == "PLTE") {
      plte_bytes.assign(data.begin(), data.end());
    } else if (tag == "tRNS") {
      trns_bytes.assign(data.begin(), data.end());
    } else if (tag == "IDAT") {
      idat_bytes.insert(idat_bytes.end(), data.begin(), data.end());
    } else if (tag == "IEND") {
      saw_iend = true;
      break;
    }

    pos += 12U + static_cast<std::size_t>(chunk_len);
  }

  if (!saw_ihdr || !saw_iend || idat_bytes.empty()) {
    res.error_message = "Missing required PNG chunks (IHDR/IDAT/IEND)";
    return res;
  }

  std::size_t bpp = 4U;
  if (color_type == 0U || color_type == 3U) {
    bpp = 1U;
  } else if (color_type == 2U) {
    bpp = 3U;
  } else if (color_type == 4U) {
    bpp = 2U;
  } else {
    bpp = 4U;
  }
  if (color_type == 3U && (plte_bytes.empty() || (plte_bytes.size() % 3U) != 0U)) {
    res.error_message = "Indexed PNG missing valid PLTE chunk";
    return res;
  }

  const std::size_t stride = static_cast<std::size_t>(width) * bpp;
  const std::size_t expected_raw = static_cast<std::size_t>(height) * (stride + 1U);
  std::vector<std::uint8_t> inflated;
  if (!InflateZlibStream(idat_bytes, &inflated, expected_raw, &res.error_message)) {
    return res;
  }
  if (inflated.size() != expected_raw) {
    res.error_message = "Inflated PNG scanline size mismatch";
    return res;
  }

  std::vector<std::uint8_t> recon(static_cast<std::size_t>(height) * stride, 0U);
  for (std::uint32_t y = 0U; y < height; ++y) {
    const std::size_t in_row = static_cast<std::size_t>(y) * (stride + 1U);
    const std::uint8_t filter_type = inflated[in_row];
    const std::size_t out_row = static_cast<std::size_t>(y) * stride;

    for (std::size_t i = 0U; i < stride; ++i) {
      const std::uint8_t x = inflated[in_row + 1U + i];
      const std::uint8_t a = (i >= bpp) ? recon[out_row + i - bpp] : 0U;
      const std::uint8_t b = (y > 0U) ? recon[out_row - stride + i] : 0U;
      const std::uint8_t c = (y > 0U && i >= bpp) ? recon[out_row - stride + i - bpp] : 0U;
      std::uint8_t val = 0U;
      switch (filter_type) {
        case 0U:
          val = x;
          break;
        case 1U:
          val = static_cast<std::uint8_t>(x + a);
          break;
        case 2U:
          val = static_cast<std::uint8_t>(x + b);
          break;
        case 3U:
          val = static_cast<std::uint8_t>(
              x + ((static_cast<std::uint32_t>(a) + static_cast<std::uint32_t>(b)) >> 1U));
          break;
        case 4U:
          val = static_cast<std::uint8_t>(x + PaethPredictor(a, b, c));
          break;
        default:
          res.error_message = "Unsupported PNG scanline filter type";
          return res;
      }
      recon[out_row + i] = val;
    }
  }

  res.image.width = width;
  res.image.height = height;
  res.image.rgba.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4U);

  const std::size_t pixel_count = res.image.pixel_count();
  for (std::size_t p = 0U; p < pixel_count; ++p) {
    const std::size_t dst = p * 4U;
    if (color_type == 6U) {
      res.image.rgba[dst + 0U] = recon[dst + 0U];
      res.image.rgba[dst + 1U] = recon[dst + 1U];
      res.image.rgba[dst + 2U] = recon[dst + 2U];
      res.image.rgba[dst + 3U] = recon[dst + 3U];
    } else if (color_type == 2U) {
      const std::size_t src = p * 3U;
      res.image.rgba[dst + 0U] = recon[src + 0U];
      res.image.rgba[dst + 1U] = recon[src + 1U];
      res.image.rgba[dst + 2U] = recon[src + 2U];
      res.image.rgba[dst + 3U] = 255U;
    } else if (color_type == 3U) {
      const std::size_t pal_idx = recon[p];
      const std::size_t pal_off = pal_idx * 3U;
      if (pal_off + 2U >= plte_bytes.size()) {
        res.error_message = "Indexed PNG palette index out of range";
        return res;
      }
      res.image.rgba[dst + 0U] = plte_bytes[pal_off + 0U];
      res.image.rgba[dst + 1U] = plte_bytes[pal_off + 1U];
      res.image.rgba[dst + 2U] = plte_bytes[pal_off + 2U];
      res.image.rgba[dst + 3U] = (pal_idx < trns_bytes.size()) ? trns_bytes[pal_idx] : 255U;
    } else if (color_type == 4U) {
      const std::size_t src = p * 2U;
      res.image.rgba[dst + 0U] = recon[src];
      res.image.rgba[dst + 1U] = recon[src];
      res.image.rgba[dst + 2U] = recon[src];
      res.image.rgba[dst + 3U] = recon[src + 1U];
    } else {
      const std::uint8_t g = recon[p];
      res.image.rgba[dst + 0U] = g;
      res.image.rgba[dst + 1U] = g;
      res.image.rgba[dst + 2U] = g;
      res.image.rgba[dst + 3U] = 255U;
    }
  }

  res.ok = true;
  return res;
}

bool WritePngFile(const std::filesystem::path& path, const RgbaImage& image,
                  std::string* error_out) {
  std::vector<std::uint8_t> png_bytes;
  if (!EncodePngRgba8(image, &png_bytes, error_out)) {
    return false;
  }
  std::error_code ec;
  if (path.has_parent_path()) {
    fs::create_directories(path.parent_path(), ec);
    if (ec) {
      if (error_out != nullptr) {
        *error_out = "Failed to create PNG output directory: " + path.parent_path().string();
      }
      return false;
    }
  }
  std::ofstream out(path, std::ios::out | std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    if (error_out != nullptr) {
      *error_out = "Failed to open PNG file for writing: " + path.string();
    }
    return false;
  }
  out.write(reinterpret_cast<const char*>(png_bytes.data()),
            static_cast<std::streamsize>(png_bytes.size()));
  if (!out.good()) {
    if (error_out != nullptr) {
      *error_out = "Failed writing PNG bytes: " + path.string();
    }
    return false;
  }
  return true;
}

PngDecodeResult ReadPngFile(const std::filesystem::path& path) {
  PngDecodeResult res{};
  std::ifstream in(path, std::ios::in | std::ios::binary);
  if (!in.is_open()) {
    res.error_message = "Failed to open PNG file: " + path.string();
    return res;
  }
  in.seekg(0, std::ios::end);
  const std::streamoff sz = in.tellg();
  if (sz <= 0) {
    res.error_message = "PNG file is empty: " + path.string();
    return res;
  }
  in.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(sz));
  in.read(reinterpret_cast<char*>(bytes.data()), sz);
  if (!in.good()) {
    res.error_message = "Failed reading PNG file: " + path.string();
    return res;
  }
  return DecodePngRgba8(bytes);
}

// ============================================================================
// Playtest Script Parsing & Button / Axis Mapping
// ============================================================================

std::string_view ToString(PlaytestAction action) noexcept {
  switch (action) {
    case PlaytestAction::kPress:
      return "press";
    case PlaytestAction::kHold:
      return "hold";
    case PlaytestAction::kRelease:
      return "release";
    case PlaytestAction::kAnalog:
      return "analog";
    case PlaytestAction::kWait:
      return "wait";
    case PlaytestAction::kCapture:
      return "capture";
    case PlaytestAction::kAssertVisual:
      return "assert_visual";
    case PlaytestAction::kAssertPerf:
      return "assert_perf";
    case PlaytestAction::kSwapDisc:
      return "swap_disc";
  }
  return "unknown";
}

std::optional<PlaytestAction> ParsePlaytestAction(std::string_view name) noexcept {
  if (EqualsIgnoreCaseAscii(name, "press")) {
    return PlaytestAction::kPress;
  }
  if (EqualsIgnoreCaseAscii(name, "hold")) {
    return PlaytestAction::kHold;
  }
  if (EqualsIgnoreCaseAscii(name, "release")) {
    return PlaytestAction::kRelease;
  }
  if (EqualsIgnoreCaseAscii(name, "analog")) {
    return PlaytestAction::kAnalog;
  }
  if (EqualsIgnoreCaseAscii(name, "wait")) {
    return PlaytestAction::kWait;
  }
  if (EqualsIgnoreCaseAscii(name, "capture")) {
    return PlaytestAction::kCapture;
  }
  if (EqualsIgnoreCaseAscii(name, "assert_visual")) {
    return PlaytestAction::kAssertVisual;
  }
  if (EqualsIgnoreCaseAscii(name, "assert_perf")) {
    return PlaytestAction::kAssertPerf;
  }
  if (EqualsIgnoreCaseAscii(name, "swap_disc")) {
    return PlaytestAction::kSwapDisc;
  }
  return std::nullopt;
}

std::optional<std::uint16_t> ParseXboxButtonName(std::string_view name) noexcept {
  if (EqualsIgnoreCaseAscii(name, "A")) {
    return hid::xinput_button_a;
  }
  if (EqualsIgnoreCaseAscii(name, "B")) {
    return hid::xinput_button_b;
  }
  if (EqualsIgnoreCaseAscii(name, "X")) {
    return hid::xinput_button_x;
  }
  if (EqualsIgnoreCaseAscii(name, "Y")) {
    return hid::xinput_button_y;
  }
  if (EqualsIgnoreCaseAscii(name, "START")) {
    return hid::xinput_button_start;
  }
  if (EqualsIgnoreCaseAscii(name, "BACK") || EqualsIgnoreCaseAscii(name, "SELECT")) {
    return hid::xinput_button_back;
  }
  if (EqualsIgnoreCaseAscii(name, "GUIDE") || EqualsIgnoreCaseAscii(name, "HOME")) {
    return hid::xinput_button_guide;
  }
  if (EqualsIgnoreCaseAscii(name, "DPAD_UP") || EqualsIgnoreCaseAscii(name, "UP")) {
    return hid::xinput_button_dpad_up;
  }
  if (EqualsIgnoreCaseAscii(name, "DPAD_DOWN") || EqualsIgnoreCaseAscii(name, "DOWN")) {
    return hid::xinput_button_dpad_down;
  }
  if (EqualsIgnoreCaseAscii(name, "DPAD_LEFT") || EqualsIgnoreCaseAscii(name, "LEFT")) {
    return hid::xinput_button_dpad_left;
  }
  if (EqualsIgnoreCaseAscii(name, "DPAD_RIGHT") || EqualsIgnoreCaseAscii(name, "RIGHT")) {
    return hid::xinput_button_dpad_right;
  }
  if (EqualsIgnoreCaseAscii(name, "LB") || EqualsIgnoreCaseAscii(name, "L_BUMPER") ||
      EqualsIgnoreCaseAscii(name, "LEFT_SHOULDER")) {
    return hid::xinput_button_left_shoulder;
  }
  if (EqualsIgnoreCaseAscii(name, "RB") || EqualsIgnoreCaseAscii(name, "R_BUMPER") ||
      EqualsIgnoreCaseAscii(name, "RIGHT_SHOULDER")) {
    return hid::xinput_button_right_shoulder;
  }
  if (EqualsIgnoreCaseAscii(name, "LS") || EqualsIgnoreCaseAscii(name, "L3") ||
      EqualsIgnoreCaseAscii(name, "LEFT_THUMB")) {
    return hid::xinput_button_left_thumb;
  }
  if (EqualsIgnoreCaseAscii(name, "RS") || EqualsIgnoreCaseAscii(name, "R3") ||
      EqualsIgnoreCaseAscii(name, "RIGHT_THUMB")) {
    return hid::xinput_button_right_thumb;
  }
  return std::nullopt;
}

std::string FormatXboxButtonMask(std::uint16_t mask) {
  static constexpr std::array<std::pair<std::uint16_t, std::string_view>, 15U> k_buttons = {{
      {hid::xinput_button_a, "A"},
      {hid::xinput_button_b, "B"},
      {hid::xinput_button_x, "X"},
      {hid::xinput_button_y, "Y"},
      {hid::xinput_button_start, "START"},
      {hid::xinput_button_back, "BACK"},
      {hid::xinput_button_guide, "GUIDE"},
      {hid::xinput_button_dpad_up, "DPAD_UP"},
      {hid::xinput_button_dpad_down, "DPAD_DOWN"},
      {hid::xinput_button_dpad_left, "DPAD_LEFT"},
      {hid::xinput_button_dpad_right, "DPAD_RIGHT"},
      {hid::xinput_button_left_shoulder, "LB"},
      {hid::xinput_button_right_shoulder, "RB"},
      {hid::xinput_button_left_thumb, "LS"},
      {hid::xinput_button_right_thumb, "RS"},
  }};
  std::string out;
  for (const auto& [bit, name] : k_buttons) {
    if ((mask & bit) != 0U) {
      if (!out.empty()) {
        out.push_back('+');
      }
      out.append(name);
    }
  }
  return out.empty() ? "NONE" : out;
}

std::int16_t NormalizedStickToInt16(double value) noexcept {
  const double clamped = std::clamp(value, -1.0, 1.0);
  if (clamped >= 1.0) {
    return std::numeric_limits<std::int16_t>::max();
  }
  if (clamped <= -1.0) {
    return -32767;
  }
  return static_cast<std::int16_t>(std::lround(clamped * 32767.0));
}

std::uint8_t NormalizedTriggerToUint8(double value) noexcept {
  const double clamped = std::clamp(value, 0.0, 1.0);
  return static_cast<std::uint8_t>(std::lround(clamped * 255.0));
}

PlaytestScriptLoadResult PlaytestScript::LoadFromString(std::string_view toml_text) {
  PlaytestScriptLoadResult result{};
  toml::table root;
  try {
    root = toml::parse(toml_text);
  } catch (const toml::parse_error& err) {
    result.error_message = "TOML parse error: " + std::string(err.description());
    return result;
  }

  auto script = std::make_unique<PlaytestScript>();
  if (const auto* n = root.get("name")) {
    const auto* s = n->as_string();
    if (s == nullptr) {
      result.error_message = "Field 'name' must be a string";
      return result;
    }
    script->name = s->get();
  }
  if (const auto* d = root.get("description")) {
    const auto* s = d->as_string();
    if (s == nullptr) {
      result.error_message = "Field 'description' must be a string";
      return result;
    }
    script->description = s->get();
  }
  if (const auto* m =
          root.get("default_max_ms") ? root.get("default_max_ms") : root.get("max_ms")) {
    if (!ReadTomlUint32(m, &script->default_max_ms) || script->default_max_ms == 0U) {
      result.error_message = "Field 'default_max_ms' / 'max_ms' must be a positive integer";
      return result;
    }
  }
  if (const auto* si = root.get("sample_interval_ms")) {
    if (!ReadTomlUint32(si, &script->sample_interval_ms) || script->sample_interval_ms == 0U) {
      result.error_message = "Field 'sample_interval_ms' must be a positive integer";
      return result;
    }
  }
  if (const auto* wm = root.get("warmup_ms")) {
    if (!ReadTomlUint32(wm, &script->warmup_ms)) {
      result.error_message = "Field 'warmup_ms' must be a non-negative integer";
      return result;
    }
  }

  const auto* steps_node = root.get("steps");
  const auto* steps_arr = (steps_node != nullptr) ? steps_node->as_array() : nullptr;
  if (steps_arr == nullptr || steps_arr->empty()) {
    result.error_message = "Playtest script must define a non-empty [[steps]] array";
    return result;
  }

  script->steps.reserve(steps_arr->size());
  for (std::size_t idx = 0U; idx < steps_arr->size(); ++idx) {
    const auto* tbl = (*steps_arr)[idx].as_table();
    if (tbl == nullptr) {
      result.error_message = "Step #" + std::to_string(idx) + " must be a TOML table";
      return result;
    }

    const auto* act_node = tbl->get("action");
    const auto* act_str = (act_node != nullptr) ? act_node->as_string() : nullptr;
    if (act_str == nullptr) {
      result.error_message = "Step #" + std::to_string(idx) + " missing string 'action'";
      return result;
    }
    const auto parsed_action = ParsePlaytestAction(act_str->get());
    if (!parsed_action.has_value()) {
      result.error_message =
          "Step #" + std::to_string(idx) + " has unknown action '" + act_str->get() + "'";
      return result;
    }

    PlaytestStep step{};
    step.action = *parsed_action;

    if (const auto* lbl = tbl->get("label")) {
      const auto* s = lbl->as_string();
      if (s == nullptr) {
        result.error_message = "Step #" + std::to_string(idx) + " 'label' must be a string";
        return result;
      }
      step.label = s->get();
    }

    if (const auto* u = tbl->get("user_index")) {
      if (!ReadTomlUint32(u, &step.user_index) || step.user_index >= hid::max_input_users) {
        result.error_message =
            "Step #" + std::to_string(idx) + " 'user_index' must be in range 0..3";
        return result;
      }
    }

    if (const auto* btn = tbl->get("button")) {
      const auto* s = btn->as_string();
      if (s == nullptr) {
        result.error_message = "Step #" + std::to_string(idx) + " 'button' must be a string";
        return result;
      }
      const auto mask = ParseXboxButtonName(s->get());
      if (!mask.has_value()) {
        result.error_message =
            "Step #" + std::to_string(idx) + " unknown Xbox 360 button '" + s->get() + "'";
        return result;
      }
      step.button_mask |= *mask;
    }

    if (const auto* btns = tbl->get("buttons")) {
      const auto* arr = btns->as_array();
      if (arr == nullptr) {
        result.error_message = "Step #" + std::to_string(idx) + " 'buttons' must be an array";
        return result;
      }
      for (const auto& elem : *arr) {
        const auto* s = elem.as_string();
        if (s == nullptr) {
          result.error_message =
              "Step #" + std::to_string(idx) + " 'buttons' elements must be strings";
          return result;
        }
        const auto mask = ParseXboxButtonName(s->get());
        if (!mask.has_value()) {
          result.error_message =
              "Step #" + std::to_string(idx) + " unknown Xbox 360 button '" + s->get() + "'";
          return result;
        }
        step.button_mask |= *mask;
      }
    }

    if ((step.action == PlaytestAction::kPress || step.action == PlaytestAction::kHold) &&
        step.button_mask == 0U) {
      result.error_message = "Step #" + std::to_string(idx) + " action '" +
                             std::string(ToString(step.action)) +
                             "' requires 'button' or 'buttons'";
      return result;
    }

    const auto parse_stick = [&](const char* key, std::optional<double>* dst) -> bool {
      if (const auto* node = tbl->get(key)) {
        double v = 0.0;
        if (!ReadTomlDouble(node, &v) || v < -1.0 || v > 1.0) {
          result.error_message = "Step #" + std::to_string(idx) + " '" + std::string(key) +
                                 "' must be a number in [-1.0, 1.0]";
          return false;
        }
        *dst = v;
      }
      return true;
    };
    const auto parse_trigger = [&](const char* key, std::optional<double>* dst) -> bool {
      if (const auto* node = tbl->get(key)) {
        double v = 0.0;
        if (!ReadTomlDouble(node, &v) || v < 0.0 || v > 1.0) {
          result.error_message = "Step #" + std::to_string(idx) + " '" + std::string(key) +
                                 "' must be a number in [0.0, 1.0]";
          return false;
        }
        *dst = v;
      }
      return true;
    };

    if (!parse_stick("lx", &step.lx) || !parse_stick("ly", &step.ly) ||
        !parse_stick("rx", &step.rx) || !parse_stick("ry", &step.ry) ||
        !parse_trigger("lt", &step.lt) || !parse_trigger("rt", &step.rt)) {
      return result;
    }

    if (const auto* ha = tbl->get("hold_analog") ? tbl->get("hold_analog") : tbl->get("hold")) {
      const auto* b = ha->as_boolean();
      if (b == nullptr) {
        result.error_message = "Step #" + std::to_string(idx) + " 'hold' must be a boolean";
        return result;
      }
      step.hold_analog = b->get();
    }

    if (const auto* dm = tbl->get("duration_ms")) {
      if (!ReadTomlUint32(dm, &step.duration_ms)) {
        result.error_message =
            "Step #" + std::to_string(idx) + " 'duration_ms' must be a non-negative integer";
        return result;
      }
    }
    if (const auto* df = tbl->get("duration_frames")) {
      if (!ReadTomlUint32(df, &step.duration_frames)) {
        result.error_message =
            "Step #" + std::to_string(idx) + " 'duration_frames' must be a non-negative integer";
        return result;
      }
    }
    if (const auto* ra = tbl->get("release_after_ms")) {
      if (!ReadTomlUint32(ra, &step.release_after_ms)) {
        result.error_message =
            "Step #" + std::to_string(idx) + " 'release_after_ms' must be a non-negative integer";
        return result;
      }
    }
    if (const auto* rm = tbl->get("ramp_ms")) {
      if (!ReadTomlUint32(rm, &step.ramp_ms)) {
        result.error_message =
            "Step #" + std::to_string(idx) + " 'ramp_ms' must be a non-negative integer";
        return result;
      }
    }
    if (const auto* ws = tbl->get("wait_swaps")) {
      if (!ReadTomlUint32(ws, &step.wait_swaps)) {
        result.error_message =
            "Step #" + std::to_string(idx) + " 'wait_swaps' must be a non-negative integer";
        return result;
      }
    }
    if (const auto* sns = tbl->get("settle_non_black_swaps")) {
      if (!ReadTomlUint32(sns, &step.settle_non_black_swaps)) {
        result.error_message = "Step #" + std::to_string(idx) +
                               " 'settle_non_black_swaps' must be a non-negative integer";
        return result;
      }
    }
    if (const auto* smr = tbl->get("settle_min_non_black_ratio")) {
      double v = 0.0;
      if (!ReadTomlDouble(smr, &v) || !std::isfinite(v) || v < 0.0 || v > 1.0) {
        result.error_message = "Step #" + std::to_string(idx) +
                               " 'settle_min_non_black_ratio' must be a number in [0.0, 1.0]";
        return result;
      }
      step.settle_min_non_black_ratio = v;
    }

    if (const auto* dp = tbl->get("disc_path")) {
      const auto* s = dp->as_string();
      if (s == nullptr) {
        result.error_message = "Step #" + std::to_string(idx) + " 'disc_path' must be a string";
        return result;
      }
      step.disc_path = std::string(TrimAscii(s->get()));
    }
    if (step.action == PlaytestAction::kSwapDisc && step.disc_path.empty()) {
      result.error_message =
          "Step #" + std::to_string(idx) + " action 'swap_disc' requires non-empty 'disc_path'";
      return result;
    }

    if (const auto* gf = tbl->get("golden_file")) {
      const auto* s = gf->as_string();
      if (s == nullptr) {
        result.error_message = "Step #" + std::to_string(idx) + " 'golden_file' must be a string";
        return result;
      }
      step.golden_file = s->get();
    }

    const auto parse_opt_bool = [&](const char* key, std::optional<bool>* dst) -> bool {
      if (const auto* node = tbl->get(key)) {
        const auto* b = node->as_boolean();
        if (b == nullptr) {
          result.error_message =
              "Step #" + std::to_string(idx) + " '" + std::string(key) + "' must be a boolean";
          return false;
        }
        *dst = b->get();
      }
      return true;
    };
    const auto parse_opt_nonneg_double = [&](const char* key, std::optional<double>* dst) -> bool {
      if (const auto* node = tbl->get(key)) {
        double v = 0.0;
        if (!ReadTomlDouble(node, &v) || v < 0.0) {
          result.error_message = "Step #" + std::to_string(idx) + " '" + std::string(key) +
                                 "' must be a non-negative number";
          return false;
        }
        *dst = v;
      }
      return true;
    };
    const auto parse_opt_u64 = [&](const char* key, std::optional<std::uint64_t>* dst) -> bool {
      if (const auto* node = tbl->get(key)) {
        std::uint64_t v = 0U;
        if (!ReadTomlUint64(node, &v)) {
          result.error_message = "Step #" + std::to_string(idx) + " '" + std::string(key) +
                                 "' must be a non-negative integer";
          return false;
        }
        *dst = v;
      }
      return true;
    };

    if (!parse_opt_bool("expect_not_black", &step.expect_not_black) ||
        !parse_opt_bool("expect_changed_from_prev", &step.expect_changed_from_prev) ||
        !parse_opt_bool("detect_geometry_explosion", &step.forbid_geometry_explosion) ||
        !parse_opt_bool("forbid_geometry_explosion", &step.forbid_geometry_explosion) ||
        !parse_opt_bool("forbid_flat_occlusion_band", &step.forbid_flat_occlusion_band) ||
        !parse_opt_nonneg_double("min_non_black_ratio", &step.min_non_black_ratio) ||
        !parse_opt_nonneg_double("max_tile_seam_score", &step.max_tile_seam_score) ||
        !parse_opt_nonneg_double("max_magenta_ratio", &step.max_magenta_ratio) ||
        !parse_opt_nonneg_double("min_golden_ssim", &step.min_golden_ssim) ||
        !parse_opt_nonneg_double("max_geometry_explosion_span_ratio",
                                 &step.max_geometry_explosion_span_ratio) ||
        !parse_opt_nonneg_double("max_flat_occlusion_band_ratio",
                                 &step.max_flat_occlusion_band_ratio) ||
        !parse_opt_nonneg_double("min_fps", &step.min_fps) ||
        !parse_opt_nonneg_double("max_p99_frame_ms", &step.max_p99_frame_ms) ||
        !parse_opt_u64("max_hitches_100ms", &step.max_hitches_100ms) ||
        !parse_opt_u64("max_total_hitches_100ms", &step.max_total_hitches_100ms) ||
        !parse_opt_u64("max_audio_underruns", &step.max_audio_underruns) ||
        !parse_opt_nonneg_double("max_rss_mib", &step.max_rss_mib) ||
        !parse_opt_nonneg_double("max_rss_slope_mib_per_min", &step.max_rss_slope_mib_per_min)) {
      return result;
    }
    if (step.max_rss_slope_mib_per_min.has_value() &&
        !std::isfinite(*step.max_rss_slope_mib_per_min)) {
      result.error_message =
          "Step #" + std::to_string(idx) + " 'max_rss_slope_mib_per_min' must be a finite number";
      return result;
    }
    if (step.max_geometry_explosion_span_ratio.has_value() &&
        (*step.max_geometry_explosion_span_ratio > 1.0 ||
         !std::isfinite(*step.max_geometry_explosion_span_ratio))) {
      result.error_message = "Step #" + std::to_string(idx) +
                             " 'max_geometry_explosion_span_ratio' must be in [0.0, 1.0]";
      return result;
    }
    if (step.max_flat_occlusion_band_ratio.has_value() &&
        (*step.max_flat_occlusion_band_ratio > 1.0 ||
         !std::isfinite(*step.max_flat_occlusion_band_ratio))) {
      result.error_message =
          "Step #" + std::to_string(idx) + " 'max_flat_occlusion_band_ratio' must be in [0.0, 1.0]";
      return result;
    }

    if (const auto* roi_node = tbl->get("roi")) {
      if (step.action != PlaytestAction::kCapture && step.action != PlaytestAction::kAssertVisual) {
        result.error_message = "Step #" + std::to_string(idx) +
                               " '[[steps.roi]]' is only supported on 'capture' and "
                               "'assert_visual' steps";
        return result;
      }
      const auto* roi_arr = roi_node->as_array();
      if (roi_arr == nullptr) {
        result.error_message =
            "Step #" + std::to_string(idx) + " 'roi' must be an array of tables ([[steps.roi]])";
        return result;
      }
      step.rois.reserve(roi_arr->size());
      const std::string step_ctx = "Step #" + std::to_string(idx);
      for (std::size_t r_idx = 0U; r_idx < roi_arr->size(); ++r_idx) {
        const auto* r_tbl = (*roi_arr)[r_idx].as_table();
        if (r_tbl == nullptr) {
          result.error_message =
              step_ctx + " roi #" + std::to_string(r_idx) + " must be a TOML table";
          return result;
        }
        PlaytestRoiAssertion roi{};
        if (!ParseRoiAssertionTable(*r_tbl, r_idx, step_ctx, &roi, &result.error_message)) {
          return result;
        }
        step.rois.push_back(std::move(roi));
      }
    }

    script->steps.push_back(std::move(step));
  }

  result.ok = true;
  result.script = std::move(script);
  return result;
}

PlaytestScriptLoadResult PlaytestScript::LoadFromFile(const std::filesystem::path& path) {
  PlaytestScriptLoadResult result{};
  std::ifstream in(path, std::ios::in | std::ios::binary);
  if (!in.is_open()) {
    result.error_message = "Failed to open playtest script: " + path.string();
    return result;
  }
  std::ostringstream buf;
  buf << in.rdbuf();
  result = LoadFromString(buf.str());
  if (result.ok && result.script) {
    result.script->source_path = path;
  }
  return result;
}

PlaytestScript PlaytestScript::CreateDefaultMenuProbe() {
  PlaytestScript script{};
  script.name = "default_menu_probe";
  script.description =
      "Built-in deterministic boot & menu-navigation probe (boot -> START -> DPAD_DOWN -> A).";
  script.default_max_ms = 6000U;
  script.sample_interval_ms = 4U;

  {
    PlaytestStep s{};
    s.action = PlaytestAction::kWait;
    s.label = "boot_settle";
    s.duration_ms = 800U;
    s.wait_swaps = 2U;
    script.steps.push_back(std::move(s));
  }
  {
    PlaytestStep s{};
    s.action = PlaytestAction::kCapture;
    s.label = "title_boot";
    script.steps.push_back(std::move(s));
  }
  {
    PlaytestStep s{};
    s.action = PlaytestAction::kPress;
    s.label = "press_start";
    s.button_mask = hid::xinput_button_start;
    s.duration_ms = 120U;
    s.release_after_ms = 250U;
    script.steps.push_back(std::move(s));
  }
  {
    PlaytestStep s{};
    s.action = PlaytestAction::kCapture;
    s.label = "after_start";
    script.steps.push_back(std::move(s));
  }
  {
    PlaytestStep s{};
    s.action = PlaytestAction::kPress;
    s.label = "menu_down";
    s.button_mask = hid::xinput_button_dpad_down;
    s.duration_ms = 100U;
    s.release_after_ms = 150U;
    script.steps.push_back(std::move(s));
  }
  {
    PlaytestStep s{};
    s.action = PlaytestAction::kPress;
    s.label = "menu_select";
    s.button_mask = hid::xinput_button_a;
    s.duration_ms = 120U;
    s.release_after_ms = 250U;
    script.steps.push_back(std::move(s));
  }
  {
    PlaytestStep s{};
    s.action = PlaytestAction::kCapture;
    s.label = "after_select";
    script.steps.push_back(std::move(s));
  }
  return script;
}

PlaytestScript PlaytestScript::CreateSwapCheckpointProbe(
    std::span<const std::uint32_t> cumulative_swap_checkpoints) {
  if (cumulative_swap_checkpoints.empty()) {
    return CreateDefaultMenuProbe();
  }

  std::vector<std::uint32_t> sorted(cumulative_swap_checkpoints.begin(),
                                    cumulative_swap_checkpoints.end());
  std::ranges::sort(sorted);
  const auto uniq = std::ranges::unique(sorted);
  sorted.erase(uniq.begin(), uniq.end());
  std::erase(sorted, 0U);
  if (sorted.empty()) {
    return CreateDefaultMenuProbe();
  }

  PlaytestScript script{};
  script.name = "swap_checkpoint_progression";
  script.description =
      "Dynamic swap-checkpoint menu progression probe with START/A pulses and visual assertions.";
  script.sample_interval_ms = 4U;

  std::uint32_t prev_swap = 0U;
  std::uint64_t total_wait_ms = 2000ULL;
  for (std::size_t i = 0U; i < sorted.size(); ++i) {
    const std::uint32_t target_swap = sorted[i];
    const std::uint32_t delta_swaps = target_swap - prev_swap;
    prev_swap = target_swap;

    const std::uint32_t stage_wait_ms = (i == 0U)
                                            ? std::max<std::uint32_t>(10000U, delta_swaps * 180U)
                                            : std::max<std::uint32_t>(6000U, delta_swaps * 120U);
    total_wait_ms += stage_wait_ms + 500ULL;

    {
      PlaytestStep wait_step{};
      wait_step.action = PlaytestAction::kWait;
      wait_step.label = "wait_to_swap_" + std::to_string(target_swap);
      wait_step.duration_ms = stage_wait_ms;
      wait_step.wait_swaps = delta_swaps;
      script.steps.push_back(std::move(wait_step));
    }
    {
      PlaytestStep cap_step{};
      cap_step.action = PlaytestAction::kCapture;
      cap_step.label = "swap_" + std::to_string(target_swap);
      script.steps.push_back(std::move(cap_step));
    }
    {
      PlaytestStep vis_step{};
      vis_step.action = PlaytestAction::kAssertVisual;
      vis_step.label = "verify_swap_" + std::to_string(target_swap) + "_clean";
      vis_step.max_tile_seam_score = 1.25;
      vis_step.max_magenta_ratio = 0.02;
      script.steps.push_back(std::move(vis_step));
    }
    if (i + 1U < sorted.size()) {
      PlaytestStep press_step{};
      press_step.action = PlaytestAction::kPress;
      const bool use_start = (i % 2U) == 0U;
      press_step.label = (use_start ? "press_start_after_swap_" : "press_a_after_swap_") +
                         std::to_string(target_swap);
      press_step.button_mask = use_start ? hid::xinput_button_start : hid::xinput_button_a;
      press_step.user_index = 0U;
      press_step.duration_ms = 140U;
      press_step.release_after_ms = 300U;
      script.steps.push_back(std::move(press_step));
    }
  }

  {
    PlaytestStep perf_step{};
    perf_step.action = PlaytestAction::kAssertPerf;
    perf_step.label = "verify_checkpoint_perf";
    perf_step.max_audio_underruns = 0U;
    perf_step.max_rss_mib = 4096.0;
    script.steps.push_back(std::move(perf_step));
  }

  script.default_max_ms =
      static_cast<std::uint32_t>(std::min<std::uint64_t>(total_wait_ms, 120000ULL));
  return script;
}

// ============================================================================
// Visual Quality Analyzer & Issue Diagnosis Engine
// ============================================================================

std::string_view ToString(IssueSeverity severity) noexcept {
  switch (severity) {
    case IssueSeverity::kInfo:
      return "info";
    case IssueSeverity::kWarning:
      return "warning";
    case IssueSeverity::kError:
      return "error";
  }
  return "info";
}

std::string_view ToString(IssueCategory category) noexcept {
  switch (category) {
    case IssueCategory::kBlackScreen:
      return "black_screen";
    case IssueCategory::kFlatSolidFrame:
      return "flat_solid_frame";
    case IssueCategory::kFrozenFrame:
      return "frozen_frame";
    case IssueCategory::kFlickerSpike:
      return "flicker_spike";
    case IssueCategory::kTileSeamCorruption:
      return "tile_seam_corruption";
    case IssueCategory::kMagentaErrorFill:
      return "magenta_error_fill";
    case IssueCategory::kGoldenSsimRegression:
      return "golden_ssim_regression";
    case IssueCategory::kFrameStutter:
      return "frame_stutter";
    case IssueCategory::kLowFps:
      return "low_fps";
    case IssueCategory::kAudioUnderrun:
      return "audio_underrun";
    case IssueCategory::kHighRss:
      return "high_rss";
    case IssueCategory::kUnimplementedKernelOrdinal:
      return "unimplemented_kernel_ordinal";
    case IssueCategory::kAssertionFailed:
      return "assertion_failed";
    case IssueCategory::kDeadColorChannel:
      return "dead_color_channel";
    case IssueCategory::kGeometryExplosionSuspect:
      return "geometry_explosion_suspect";
    case IssueCategory::kFlatOcclusionBand:
      return "flat_occlusion_band";
  }
  return "assertion_failed";
}

FrameVisualMetrics FrameQualityAnalyzer::Analyze(const RgbaImage& image,
                                                 const RgbaImage* prev_image,
                                                 const FrameVisualMetrics* prev_metrics) {
  FrameVisualMetrics m{};
  if (image.empty()) {
    return m;
  }

  const std::uint32_t w = image.width;
  const std::uint32_t h = image.height;
  const std::size_t pixels = image.pixel_count();
  m.width = w;
  m.height = h;

  std::vector<double> luma(pixels, 0.0);
  std::array<std::uint32_t, 4096U> hist{};
  std::bitset<32768U> seen_5bit{};
  std::uint64_t non_black_count = 0U;
  std::uint64_t magenta_count = 0U;
  std::uint64_t r_sum = 0U;
  std::uint64_t g_sum = 0U;
  std::uint64_t b_sum = 0U;
  std::uint64_t a_sum = 0U;
  std::uint8_t r_max = 0U;
  std::uint8_t g_max = 0U;
  std::uint8_t b_max = 0U;
  std::uint8_t a_max = 0U;
  double luma_sum = 0.0;
  double luma_sq_sum = 0.0;
  double sat_sum = 0.0;
  double luma_wx = 0.0;
  double luma_wy = 0.0;
  double luma_wsum = 0.0;
  bool has_active_bbox = false;
  std::uint32_t bbox_x0 = w;
  std::uint32_t bbox_y0 = h;
  std::uint32_t bbox_x1 = 0U;
  std::uint32_t bbox_y1 = 0U;
  std::uint32_t border_top = 0U;
  std::uint32_t border_bot = 0U;
  std::uint32_t border_left = 0U;
  std::uint32_t border_right = 0U;
  const double inv_w = 1.0 / static_cast<double>(w);
  const double inv_h = 1.0 / static_cast<double>(h);

  for (std::uint32_t ry = 0U; ry < h; ++ry) {
    const double ny = (static_cast<double>(ry) + 0.5) * inv_h;
    const std::size_t row_px = static_cast<std::size_t>(ry) * w;
    for (std::uint32_t rx = 0U; rx < w; ++rx) {
      const std::size_t i = row_px + rx;
      const std::size_t off = i * 4U;
      const std::uint8_t r = image.rgba[off + 0U];
      const std::uint8_t g = image.rgba[off + 1U];
      const std::uint8_t b = image.rgba[off + 2U];
      const std::uint8_t a = image.rgba[off + 3U];

      r_sum += r;
      g_sum += g;
      b_sum += b;
      a_sum += a;
      r_max = std::max(r_max, r);
      g_max = std::max(g_max, g);
      b_max = std::max(b_max, b);
      a_max = std::max(a_max, a);

      const std::uint8_t mx = std::max({r, g, b});
      if (mx > 0U) {
        const std::uint8_t mn = std::min({r, g, b});
        sat_sum += static_cast<double>(mx - mn) / static_cast<double>(mx);
      }

      const double y = PixelLuma01(r, g, b);
      luma[i] = y;
      luma_sum += y;
      luma_sq_sum += y * y;

      const double nx = (static_cast<double>(rx) + 0.5) * inv_w;
      luma_wx += nx * y;
      luma_wy += ny * y;
      luma_wsum += y;

      if (y > 0.04) {
        if (!has_active_bbox) {
          has_active_bbox = true;
          bbox_x0 = rx;
          bbox_y0 = ry;
          bbox_x1 = rx;
          bbox_y1 = ry;
        } else {
          bbox_x0 = std::min(bbox_x0, rx);
          bbox_y0 = std::min(bbox_y0, ry);
          bbox_x1 = std::max(bbox_x1, rx);
          bbox_y1 = std::max(bbox_y1, ry);
        }
        if (ry == 0U) {
          ++border_top;
        }
        if (ry + 1U == h) {
          ++border_bot;
        }
        if (rx == 0U) {
          ++border_left;
        }
        if (rx + 1U == w) {
          ++border_right;
        }
      }

      if (y > k_black_luma_threshold) {
        ++non_black_count;
      }
      if (r >= 200U && b >= 200U && g <= 55U) {
        ++magenta_count;
      }

      const std::size_t bin = (static_cast<std::size_t>(r >> 4U) << 8U) |
                              (static_cast<std::size_t>(g >> 4U) << 4U) |
                              static_cast<std::size_t>(b >> 4U);
      ++hist[bin];
      const std::size_t bin5 = (static_cast<std::size_t>(r >> 3U) << 10U) |
                               (static_cast<std::size_t>(g >> 3U) << 5U) |
                               static_cast<std::size_t>(b >> 3U);
      seen_5bit.set(bin5);
    }
  }

  const double inv_pixels = 1.0 / static_cast<double>(pixels);
  m.non_black_ratio = static_cast<double>(non_black_count) * inv_pixels;
  m.mean_luma = luma_sum * inv_pixels;
  const double variance = std::max(0.0, (luma_sq_sum * inv_pixels) - (m.mean_luma * m.mean_luma));
  m.luma_stddev = std::sqrt(variance);
  m.magenta_missing_shader_ratio = static_cast<double>(magenta_count) * inv_pixels;
  m.r_mean = static_cast<double>(r_sum) * inv_pixels;
  m.g_mean = static_cast<double>(g_sum) * inv_pixels;
  m.b_mean = static_cast<double>(b_sum) * inv_pixels;
  m.a_mean = static_cast<double>(a_sum) * inv_pixels;
  m.r_max = r_max;
  m.g_max = g_max;
  m.b_max = b_max;
  m.a_max = a_max;
  m.unique_colors_5bit = static_cast<std::uint32_t>(seen_5bit.count());
  m.mean_saturation = sat_sum * inv_pixels;

  {
    std::array<std::pair<const char*, double>, 3U> ch_means = {{
        {"red", m.r_mean},
        {"green", m.g_mean},
        {"blue", m.b_mean},
    }};
    std::ranges::stable_sort(
        ch_means, [](const auto& a, const auto& b) noexcept { return a.second > b.second; });
    m.dominant_channel = (ch_means[0].second > std::max(4.0, ch_means[1].second * 1.15))
                             ? std::string(ch_means[0].first)
                             : std::string("neutral");
    m.channel_dominance_ratio = ch_means[0].second / std::max(1.0, ch_means[1].second);
  }

  m.luma_centroid_norm = (luma_wsum > 1e-6)
                             ? std::array<double, 2U>{luma_wx / luma_wsum, luma_wy / luma_wsum}
                             : std::array<double, 2U>{0.5, 0.5};
  if (has_active_bbox) {
    m.active_bbox_norm = {
        static_cast<double>(bbox_x0) * inv_w,
        static_cast<double>(bbox_y0) * inv_h,
        static_cast<double>(bbox_x1 + 1U) * inv_w,
        static_cast<double>(bbox_y1 + 1U) * inv_h,
    };
  }
  m.border_clip_ratios = {
      static_cast<double>(border_top) * inv_w,
      static_cast<double>(border_bot) * inv_w,
      static_cast<double>(border_left) * inv_h,
      static_cast<double>(border_right) * inv_h,
  };

  // Forward-difference edge centroid & horizontal asymmetry (1-for-1 with scripts/inspect_png.py).
  {
    double edge_wx = 0.0;
    double edge_wy = 0.0;
    double edge_wsum = 0.0;
    for (std::uint32_t ry = 0U; ry < h; ++ry) {
      const double ny = (static_cast<double>(ry) + 0.5) * inv_h;
      const std::size_t row = static_cast<std::size_t>(ry) * w;
      for (std::uint32_t rx = 0U; rx < w; ++rx) {
        const double cur = luma[row + rx];
        double local_grad = 0.0;
        if (rx + 1U < w) {
          local_grad += std::fabs(cur - luma[row + rx + 1U]);
        }
        if (ry + 1U < h) {
          local_grad += std::fabs(cur - luma[row + w + rx]);
        }
        if (local_grad > 0.0) {
          const double nx = (static_cast<double>(rx) + 0.5) * inv_w;
          edge_wx += nx * local_grad;
          edge_wy += ny * local_grad;
          edge_wsum += local_grad;
        }
      }
    }
    m.edge_centroid_norm = (edge_wsum > 1e-6)
                               ? std::array<double, 2U>{edge_wx / edge_wsum, edge_wy / edge_wsum}
                               : std::array<double, 2U>{0.5, 0.5};

    const std::uint32_t half_w = w / 2U;
    if (half_w > 0U) {
      double asym_sum = 0.0;
      for (std::uint32_t ry = 0U; ry < h; ++ry) {
        const std::size_t row = static_cast<std::size_t>(ry) * w;
        for (std::uint32_t rx = 0U; rx < half_w; ++rx) {
          asym_sum += std::fabs(luma[row + rx] - luma[row + (w - 1U - rx)]);
        }
      }
      m.horizontal_asymmetry = asym_sum / (static_cast<double>(half_w) * static_cast<double>(h));
    }
  }

  std::uint32_t max_bin = 0U;
  std::uint32_t unique_bins = 0U;
  for (const std::uint32_t c : hist) {
    if (c > 0U) {
      ++unique_bins;
      max_bin = std::max(max_bin, c);
    }
  }
  m.dominant_color_ratio = static_cast<double>(max_bin) * inv_pixels;
  m.unique_quantized_colors = unique_bins;

  // Sobel edge energy on interior pixels.
  if (w >= 3U && h >= 3U) {
    double grad_sum = 0.0;
    const std::uint64_t interior_pixels =
        static_cast<std::uint64_t>(w - 2U) * static_cast<std::uint64_t>(h - 2U);
    for (std::uint32_t y = 1U; y + 1U < h; ++y) {
      const std::size_t r0 = static_cast<std::size_t>(y - 1U) * w;
      const std::size_t r1 = static_cast<std::size_t>(y) * w;
      const std::size_t r2 = static_cast<std::size_t>(y + 1U) * w;
      for (std::uint32_t x = 1U; x + 1U < w; ++x) {
        const double tl = luma[r0 + x - 1U];
        const double tc = luma[r0 + x];
        const double tr = luma[r0 + x + 1U];
        const double ml = luma[r1 + x - 1U];
        const double mr = luma[r1 + x + 1U];
        const double bl = luma[r2 + x - 1U];
        const double bc = luma[r2 + x];
        const double br = luma[r2 + x + 1U];
        const double gx = (-tl + tr) + 2.0 * (-ml + mr) + (-bl + br);
        const double gy = (-tl - 2.0 * tc - tr) + (bl + 2.0 * bc + br);
        grad_sum += std::sqrt(gx * gx + gy * gy) * 0.25;
      }
    }
    m.edge_energy = grad_sum / static_cast<double>(interior_pixels);
  }

  // Xenos 80x16 eDRAM & 32x32 texture tile-boundary seam detector.
  double bx80_sum = 0.0;
  std::uint64_t bx80_cnt = 0U;
  double bx32_sum = 0.0;
  std::uint64_t bx32_cnt = 0U;
  double ix_sum = 0.0;
  std::uint64_t ix_cnt = 0U;

  for (std::uint32_t y = 0U; y < h; ++y) {
    const std::size_t row = static_cast<std::size_t>(y) * w;
    for (std::uint32_t x = 1U; x < w; ++x) {
      const std::size_t i0 = (row + x - 1U) * 4U;
      const std::size_t i1 = (row + x) * 4U;
      const double diff =
          (std::abs(static_cast<int>(image.rgba[i1 + 0U]) - static_cast<int>(image.rgba[i0 + 0U])) +
           std::abs(static_cast<int>(image.rgba[i1 + 1U]) - static_cast<int>(image.rgba[i0 + 1U])) +
           std::abs(static_cast<int>(image.rgba[i1 + 2U]) -
                    static_cast<int>(image.rgba[i0 + 2U]))) /
          (3.0 * 255.0);
      const bool on_80 = ((x % 80U) == 0U);
      const bool on_32 = ((x % 32U) == 0U);
      if (on_80) {
        bx80_sum += diff;
        ++bx80_cnt;
      }
      if (on_32) {
        bx32_sum += diff;
        ++bx32_cnt;
      }
      if (!on_80 && !on_32) {
        ix_sum += diff;
        ++ix_cnt;
      }
    }
  }

  double by16_sum = 0.0;
  std::uint64_t by16_cnt = 0U;
  double by32_sum = 0.0;
  std::uint64_t by32_cnt = 0U;
  double iy_sum = 0.0;
  std::uint64_t iy_cnt = 0U;

  for (std::uint32_t y = 1U; y < h; ++y) {
    const std::size_t row0 = static_cast<std::size_t>(y - 1U) * w;
    const std::size_t row1 = static_cast<std::size_t>(y) * w;
    const bool on_16 = ((y % 16U) == 0U);
    const bool on_32 = ((y % 32U) == 0U);
    for (std::uint32_t x = 0U; x < w; ++x) {
      const std::size_t i0 = (row0 + x) * 4U;
      const std::size_t i1 = (row1 + x) * 4U;
      const double diff =
          (std::abs(static_cast<int>(image.rgba[i1 + 0U]) - static_cast<int>(image.rgba[i0 + 0U])) +
           std::abs(static_cast<int>(image.rgba[i1 + 1U]) - static_cast<int>(image.rgba[i0 + 1U])) +
           std::abs(static_cast<int>(image.rgba[i1 + 2U]) -
                    static_cast<int>(image.rgba[i0 + 2U]))) /
          (3.0 * 255.0);
      if (on_16) {
        by16_sum += diff;
        ++by16_cnt;
      }
      if (on_32) {
        by32_sum += diff;
        ++by32_cnt;
      }
      if (!on_16 && !on_32) {
        iy_sum += diff;
        ++iy_cnt;
      }
    }
  }

  const auto seam_excess = [](double b_sum, std::uint64_t b_cnt, double i_sum,
                              std::uint64_t i_cnt) noexcept -> double {
    if (b_cnt == 0U || i_cnt == 0U) {
      return 0.0;
    }
    const double b_mean = b_sum / static_cast<double>(b_cnt);
    const double i_mean = i_sum / static_cast<double>(i_cnt);
    if (b_mean <= i_mean) {
      return 0.0;
    }
    const double delta = b_mean - i_mean;
    const double weight = std::min(1.0, delta / 0.03);
    return weight * (delta / std::max(i_mean, 0.025));
  };

  m.tile_seam_score = std::max({seam_excess(bx80_sum, bx80_cnt, ix_sum, ix_cnt),
                                seam_excess(bx32_sum, bx32_cnt, ix_sum, ix_cnt),
                                seam_excess(by16_sum, by16_cnt, iy_sum, iy_cnt),
                                seam_excess(by32_sum, by32_cnt, iy_sum, iy_cnt)});
  m.geometry_explosion_flat_span_ratio =
      ComputeGeometryExplosionFlatSpanRatio(image, luma, m.non_black_ratio, m.dominant_color_ratio);

  {
    FlatOcclusionBandResult band =
        DetectFlatOcclusionBand(w, h, luma, m.unique_colors_5bit, m.non_black_ratio);
    m.flat_occlusion_band_ratio = band.flat_occlusion_band_ratio;
    m.max_abrupt_edge_run_ratio = band.max_abrupt_edge_run_ratio;
    m.flat_occlusion_band_orientation = std::move(band.orientation);
    m.flat_occlusion_band_bounds_norm = band.bounds_norm;
  }

  if (prev_image != nullptr && !prev_image->empty() && prev_image->width == w &&
      prev_image->height == h) {
    m.has_prev_comparison = true;
    m.frame_diff_mad = ComputeFrameDiffMad(image, *prev_image);
    m.consecutive_ssim = ComputeMeanSsim(image, *prev_image);
    if (prev_metrics != nullptr) {
      m.luma_delta_from_prev = std::fabs(m.mean_luma - prev_metrics->mean_luma);
    } else {
      double prev_luma_sum = 0.0;
      for (std::size_t i = 0U; i < pixels; ++i) {
        const std::size_t off = i * 4U;
        prev_luma_sum += PixelLuma01(prev_image->rgba[off], prev_image->rgba[off + 1U],
                                     prev_image->rgba[off + 2U]);
      }
      m.luma_delta_from_prev = std::fabs(m.mean_luma - (prev_luma_sum * inv_pixels));
    }
  }

  return m;
}

double FrameQualityAnalyzer::ComputeColorHistogramDistance(const RgbaImage& a,
                                                           const RgbaImage& b) noexcept {
  if (a.empty() || b.empty()) {
    return 1.0;
  }

  constexpr std::size_t k_h_bins = 12U;
  constexpr std::size_t k_s_bins = 4U;
  constexpr std::size_t k_v_bins = 4U;
  constexpr std::size_t k_hsv_bins = k_h_bins * k_s_bins * k_v_bins;  // 192
  constexpr std::size_t k_rgb_bins = 16U;

  struct ColorHist {
    std::array<double, k_hsv_bins> hsv{};
    std::array<double, k_rgb_bins * 3U> rgb{};
  };

  const auto add_linear_1d = [](double* bins, std::size_t num_bins, double norm_val,
                                double weight) noexcept {
    const double pos = std::clamp(norm_val, 0.0, 1.0) * static_cast<double>(num_bins - 1U);
    const auto lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = std::min(lo + 1U, num_bins - 1U);
    const double frac = pos - static_cast<double>(lo);
    bins[lo] += weight * (1.0 - frac);
    bins[hi] += weight * frac;
  };

  const auto build_hist = [&](const RgbaImage& img) noexcept -> ColorHist {
    ColorHist h{};
    const std::size_t pixels = img.pixel_count();
    if (pixels == 0U) {
      return h;
    }
    const double inv_n = 1.0 / static_cast<double>(pixels);
    const double inv_3n = inv_n / 3.0;
    for (std::size_t i = 0U; i < pixels; ++i) {
      const std::size_t off = i * 4U;
      const double r = static_cast<double>(img.rgba[off + 0U]) / 255.0;
      const double g = static_cast<double>(img.rgba[off + 1U]) / 255.0;
      const double b = static_cast<double>(img.rgba[off + 2U]) / 255.0;

      // Soft linear bin voting eliminates hard bin-edge cliffs under +/-1..3 LSB video/YCbCr
      // quantization noise on flat backgrounds while preserving full sensitivity to true shifts.
      add_linear_1d(&h.rgb[0U], k_rgb_bins, r, inv_3n);
      add_linear_1d(&h.rgb[k_rgb_bins], k_rgb_bins, g, inv_3n);
      add_linear_1d(&h.rgb[2U * k_rgb_bins], k_rgb_bins, b, inv_3n);

      const double cmax = std::max({r, g, b});
      const double cmin = std::min({r, g, b});
      const double delta = cmax - cmin;

      const double sat = (cmax > 1e-6) ? (delta / cmax) : 0.0;
      const double val = cmax;

      std::size_t h0 = 0U;
      std::size_t h1 = 0U;
      double hf = 0.0;
      if (sat >= 0.04 && delta > 1e-6) {
        double hue = 0.0;
        if (cmax == r) {
          hue = std::fmod((g - b) / delta, 6.0);
        } else if (cmax == g) {
          hue = ((b - r) / delta) + 2.0;
        } else {
          hue = ((r - g) / delta) + 4.0;
        }
        hue /= 6.0;
        if (hue < 0.0) {
          hue += 1.0;
        }
        const double h_pos = std::clamp(hue, 0.0, 1.0 - 1e-12) * static_cast<double>(k_h_bins);
        const double h_floor = std::floor(h_pos);
        h0 = static_cast<std::size_t>(h_floor) % k_h_bins;
        h1 = (h0 + 1U) % k_h_bins;
        hf = h_pos - h_floor;
      }

      const double s_pos = std::clamp(sat, 0.0, 1.0) * static_cast<double>(k_s_bins - 1U);
      const auto s0 = static_cast<std::size_t>(std::floor(s_pos));
      const std::size_t s1 = std::min(s0 + 1U, k_s_bins - 1U);
      const double sf = s_pos - static_cast<double>(s0);

      const double v_pos = std::clamp(val, 0.0, 1.0) * static_cast<double>(k_v_bins - 1U);
      const auto v0 = static_cast<std::size_t>(std::floor(v_pos));
      const std::size_t v1 = std::min(v0 + 1U, k_v_bins - 1U);
      const double vf = v_pos - static_cast<double>(v0);

      const double wh0 = (1.0 - hf) * inv_n;
      const double wh1 = hf * inv_n;
      const double ws0 = 1.0 - sf;
      const double ws1 = sf;
      const double wv0 = 1.0 - vf;
      const double wv1 = vf;

      const auto add_sv = [&](std::size_t hb, double wh) noexcept {
        const std::size_t base0 = (hb * k_s_bins + s0) * k_v_bins;
        const std::size_t base1 = (hb * k_s_bins + s1) * k_v_bins;
        h.hsv[base0 + v0] += wh * ws0 * wv0;
        h.hsv[base0 + v1] += wh * ws0 * wv1;
        h.hsv[base1 + v0] += wh * ws1 * wv0;
        h.hsv[base1 + v1] += wh * ws1 * wv1;
      };
      add_sv(h0, wh0);
      add_sv(h1, wh1);
    }
    return h;
  };

  const ColorHist ha = build_hist(a);
  const ColorHist hb = build_hist(b);

  double bc_hsv = 0.0;
  for (std::size_t i = 0U; i < k_hsv_bins; ++i) {
    bc_hsv += std::sqrt(ha.hsv[i] * hb.hsv[i]);
  }
  double bc_rgb = 0.0;
  for (std::size_t i = 0U; i < k_rgb_bins * 3U; ++i) {
    bc_rgb += std::sqrt(ha.rgb[i] * hb.rgb[i]);
  }

  const double d_hsv = std::sqrt(std::clamp(1.0 - bc_hsv, 0.0, 1.0));
  const double d_rgb = std::sqrt(std::clamp(1.0 - bc_rgb, 0.0, 1.0));
  return std::clamp(std::max(d_hsv, d_rgb), 0.0, 1.0);
}

double FrameQualityAnalyzer::ComputeStructuralLumaSsim(const RgbaImage& a, const RgbaImage& b,
                                                       std::uint32_t downsample_factor) {
  if (a.empty() || b.empty()) {
    return 0.0;
  }
  const std::uint32_t factor = std::max<std::uint32_t>(1U, downsample_factor);
  const std::uint32_t min_w = std::min(a.width, b.width);
  const std::uint32_t min_h = std::min(a.height, b.height);
  const std::uint32_t hi_w = std::min<std::uint32_t>(320U, min_w);
  const std::uint32_t hi_h = std::min<std::uint32_t>(180U, min_h);
  const std::uint32_t lo_w = std::min<std::uint32_t>(8U, hi_w);
  const std::uint32_t lo_h = std::min<std::uint32_t>(8U, hi_h);
  const std::uint32_t dst_w = std::clamp(min_w / factor, lo_w, hi_w);
  const std::uint32_t dst_h = std::clamp(min_h / factor, lo_h, hi_h);

  const RgbaImage da = BoxDownsampleRgba(a, dst_w, dst_h);
  const RgbaImage db = BoxDownsampleRgba(b, dst_w, dst_h);
  return ComputeMeanSsim(da, db);
}

GoldenCompareResult FrameQualityAnalyzer::CompareAgainstGolden(const RgbaImage& actual,
                                                               const RgbaImage& golden,
                                                               std::uint8_t pixel_tolerance,
                                                               bool allow_resize) {
  GoldenCompareResult res{};
  if (actual.empty() || golden.empty()) {
    res.error_message = "Empty image passed to CompareAgainstGolden";
    return res;
  }

  RgbaImage resized_golden;
  const RgbaImage* target_golden = &golden;
  if (actual.width != golden.width || actual.height != golden.height) {
    if (!allow_resize) {
      res.error_message = "Image dimension mismatch: actual=" + std::to_string(actual.width) + "x" +
                          std::to_string(actual.height) +
                          " golden=" + std::to_string(golden.width) + "x" +
                          std::to_string(golden.height);
      return res;
    }
    resized_golden = ResizeRgbaBilinear(golden, actual.width, actual.height);
    target_golden = &resized_golden;
  }

  const std::size_t pixels = actual.pixel_count();
  res.diff_heatmap.width = actual.width;
  res.diff_heatmap.height = actual.height;
  res.diff_heatmap.rgba.resize(pixels * 4U);

  double sq_err_sum = 0.0;
  std::uint8_t max_err = 0U;
  std::uint64_t mismatched_pixels = 0U;

  for (std::size_t i = 0U; i < pixels; ++i) {
    const std::size_t off = i * 4U;
    const int dr = std::abs(static_cast<int>(actual.rgba[off + 0U]) -
                            static_cast<int>(target_golden->rgba[off + 0U]));
    const int dg = std::abs(static_cast<int>(actual.rgba[off + 1U]) -
                            static_cast<int>(target_golden->rgba[off + 1U]));
    const int db = std::abs(static_cast<int>(actual.rgba[off + 2U]) -
                            static_cast<int>(target_golden->rgba[off + 2U]));
    sq_err_sum += static_cast<double>(dr * dr + dg * dg + db * db);

    const auto px_max = static_cast<std::uint8_t>(std::max({dr, dg, db}));
    max_err = std::max(max_err, px_max);

    if (px_max > pixel_tolerance) {
      ++mismatched_pixels;
      const int amp = std::min(255, static_cast<int>(px_max) * 4);
      res.diff_heatmap.rgba[off + 0U] = 255U;
      res.diff_heatmap.rgba[off + 1U] = static_cast<std::uint8_t>(255 - amp);
      res.diff_heatmap.rgba[off + 2U] = 0U;
      res.diff_heatmap.rgba[off + 3U] = 255U;
    } else {
      const auto bg = static_cast<std::uint8_t>(
          PixelLuma255(actual.rgba[off + 0U], actual.rgba[off + 1U], actual.rgba[off + 2U]) * 0.25);
      res.diff_heatmap.rgba[off + 0U] = bg;
      res.diff_heatmap.rgba[off + 1U] = bg;
      res.diff_heatmap.rgba[off + 2U] = bg;
      res.diff_heatmap.rgba[off + 3U] = 255U;
    }
  }

  const double mse = sq_err_sum / (static_cast<double>(pixels) * 3.0);
  res.psnr_db = (mse <= 1e-12) ? 99.99 : std::min(99.99, 10.0 * std::log10((255.0 * 255.0) / mse));
  res.ssim = ComputeMeanSsim(actual, *target_golden);
  res.color_hist_distance = ComputeColorHistogramDistance(actual, golden);
  res.structural_ssim = ComputeStructuralLumaSsim(actual, golden, 4U);
  res.max_abs_channel_error = max_err;
  res.mismatched_pixel_ratio = static_cast<double>(mismatched_pixels) / static_cast<double>(pixels);
  res.ok = true;
  return res;
}

TierDifferentialResult FrameQualityAnalyzer::CompareTierFrames(
    std::span<const std::uint8_t> tier_a_rgba, std::span<const std::uint8_t> tier_b_rgba,
    std::uint32_t width, std::uint32_t height, double min_ssim, double max_color_hist_distance,
    std::uint8_t pixel_tolerance) {
  TierDifferentialResult out{};
  const std::size_t expected_bytes =
      static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4U;
  if (width == 0U || height == 0U || tier_a_rgba.size() != expected_bytes ||
      tier_b_rgba.size() != expected_bytes) {
    out.error_message = "Invalid Tier-A / Tier-B RGBA8 buffer dimensions";
    return out;
  }

  RgbaImage img_a{
      .width = width,
      .height = height,
      .rgba = std::vector<std::uint8_t>(tier_a_rgba.begin(), tier_a_rgba.end()),
  };
  RgbaImage img_b{
      .width = width,
      .height = height,
      .rgba = std::vector<std::uint8_t>(tier_b_rgba.begin(), tier_b_rgba.end()),
  };

  const GoldenCompareResult cmp =
      CompareAgainstGolden(img_a, img_b, pixel_tolerance, /*allow_resize=*/false);
  if (!cmp.ok) {
    out.error_message = cmp.error_message;
    return out;
  }

  out.ok = true;
  out.ssim = cmp.ssim;
  out.structural_ssim = cmp.structural_ssim;
  out.psnr_db = cmp.psnr_db;
  out.color_hist_distance = cmp.color_hist_distance;
  out.max_abs_channel_error = cmp.max_abs_channel_error;
  out.mismatched_pixel_ratio = cmp.mismatched_pixel_ratio;
  out.diff_heatmap = cmp.diff_heatmap;
  out.matches = (out.ssim >= min_ssim) && (out.color_hist_distance <= max_color_hist_distance);

  if (out.matches) {
    out.diagnosis = "Tier-A Native TBDR matches Tier-B Bit-Exact ROV within tolerance";
  } else {
    out.diagnosis =
        "Tier-A TBDR diverged from Tier-B Bit-Exact ROV (inspect 7e3 FP10, 20e4 "
        "depth, PWL gamma, or eDRAM tile aliasing and escalate pass to Tier-B ROV)";
  }
  return out;
}

const ReferenceCheckpoint* ReferenceSpec::FindCheckpoint(std::string_view id) const noexcept {
  for (const auto& cp : checkpoints) {
    if (cp.id == id) {
      return &cp;
    }
  }
  return nullptr;
}

ReferenceSpecLoadResult LoadReferenceSpecFromString(std::string_view toml_text) {
  ReferenceSpecLoadResult res{};
  toml::table root;
  try {
    root = toml::parse(toml_text);
  } catch (const toml::parse_error& err) {
    res.error_message = "Reference spec TOML parse error: " + std::string(err.description());
    return res;
  }

  ReferenceSpec spec{};
  if (const auto* title_tbl = root["title"].as_table()) {
    if (const auto* id_node = title_tbl->get("title_id")) {
      if (const auto* s = id_node->as_string()) {
        if (const auto parsed = TitleProfile::ParseTitleId(s->get()); parsed.has_value()) {
          spec.title_id = *parsed;
        } else {
          res.error_message = "Invalid hex [title].title_id: " + s->get();
          return res;
        }
      } else if (std::uint32_t iv = 0U; ReadTomlUint32(id_node, &iv)) {
        spec.title_id = iv;
      }
    }
    if (const auto* s = title_tbl->get_as<std::string>("name")) {
      spec.title_name = s->get();
    }
    if (const auto* s = title_tbl->get_as<std::string>("engine")) {
      spec.engine = s->get();
    }
    if (const auto* s = title_tbl->get_as<std::string>("publisher")) {
      spec.publisher = s->get();
    }
    (void)ReadTomlUint32(title_tbl->get("release_year"), &spec.release_year);
  }

  if (const auto* hw_tbl = root["hardware_spec"].as_table()) {
    (void)ReadTomlUint32(hw_tbl->get("native_width"), &spec.native_width);
    (void)ReadTomlUint32(hw_tbl->get("native_height"), &spec.native_height);
    if (const auto* s = hw_tbl->get_as<std::string>("aa_mode")) {
      spec.aa_mode = s->get();
    }
    if (const auto* fps_node =
            hw_tbl->get("target_fps") ? hw_tbl->get("target_fps") : hw_tbl->get("native_fps")) {
      (void)ReadTomlDouble(fps_node, &spec.native_fps);
    }
    if (const auto* s = hw_tbl->get_as<std::string>("vsync_behavior")) {
      spec.vsync_behavior = s->get();
    }
    if (const auto* s = hw_tbl->get_as<std::string>("hdr_edram_notes")) {
      spec.hdr_edram_notes = s->get();
    }
  }

  if (const auto* thr_tbl = root["perceptual_thresholds"].as_table()) {
    (void)ReadTomlDouble(thr_tbl->get("min_structural_ssim"), &spec.min_structural_ssim);
    (void)ReadTomlDouble(thr_tbl->get("max_color_hist_distance"), &spec.max_color_hist_distance);
    (void)ReadTomlDouble(thr_tbl->get("max_tile_seam_score"), &spec.max_tile_seam_score);
    (void)ReadTomlDouble(thr_tbl->get("max_fps_drop_pct"), &spec.max_fps_drop_pct);
    if (const auto* b = thr_tbl->get_as<bool>("allow_dynamic_sky_particles")) {
      spec.allow_dynamic_sky_particles = b->get();
    }
  }

  if (const auto* cps = root["checkpoints"].as_array()) {
    for (std::size_t cp_idx = 0U; cp_idx < cps->size(); ++cp_idx) {
      const auto* tbl = (*cps)[cp_idx].as_table();
      if (tbl == nullptr) {
        continue;
      }
      ReferenceCheckpoint cp{};
      if (const auto* s = tbl->get_as<std::string>("id")) {
        cp.id = s->get();
      }
      if (const auto* s = tbl->get_as<std::string>("expected_menu_inputs")) {
        cp.expected_menu_inputs = s->get();
      }
      if (const auto* s = tbl->get_as<std::string>("local_reference_png")) {
        cp.local_reference_png = s->get();
      }
      if (const auto* s = tbl->get_as<std::string>("visual_expectations")) {
        cp.visual_expectations = s->get();
      }
      if (const auto* s = tbl->get_as<std::string>("known_emulation_glitches_to_watch")) {
        cp.known_emulation_glitches_to_watch = s->get();
      }
      if (const auto* ui_rois_node = tbl->get("ui_rois")) {
        const auto* ui_rois_arr = ui_rois_node->as_array();
        if (ui_rois_arr == nullptr) {
          res.error_message = "Checkpoint '" + (cp.id.empty() ? std::to_string(cp_idx) : cp.id) +
                              "' 'ui_rois' must be an array of tables ([[checkpoints.ui_rois]])";
          return res;
        }
        cp.ui_rois.reserve(ui_rois_arr->size());
        const std::string cp_ctx =
            "Checkpoint '" + (cp.id.empty() ? std::to_string(cp_idx) : cp.id) + "'";
        for (std::size_t r_idx = 0U; r_idx < ui_rois_arr->size(); ++r_idx) {
          const auto* r_tbl = (*ui_rois_arr)[r_idx].as_table();
          if (r_tbl == nullptr) {
            res.error_message =
                cp_ctx + " ui_roi #" + std::to_string(r_idx) + " must be a TOML table";
            return res;
          }
          PlaytestRoiAssertion roi{};
          if (!ParseRoiAssertionTable(*r_tbl, r_idx, cp_ctx, &roi, &res.error_message)) {
            return res;
          }
          cp.ui_rois.push_back(std::move(roi));
        }
      }
      if (!cp.id.empty()) {
        spec.checkpoints.push_back(std::move(cp));
      }
    }
  }

  if (spec.title_name.empty() && spec.title_id == 0U && spec.checkpoints.empty()) {
    res.error_message = "Reference spec missing [title] and [[checkpoints]] metadata";
    return res;
  }

  res.ok = true;
  res.spec = std::move(spec);
  return res;
}

ReferenceSpecLoadResult LoadReferenceSpecFromFile(const std::filesystem::path& path) {
  ReferenceSpecLoadResult res{};
  std::ifstream in(path, std::ios::in | std::ios::binary);
  if (!in.is_open()) {
    res.error_message = "Failed to open reference spec: " + path.string();
    return res;
  }
  std::ostringstream buf;
  buf << in.rdbuf();
  res = LoadReferenceSpecFromString(buf.str());
  if (res.ok) {
    res.spec.source_path = path;
  }
  return res;
}

RgbaImage FrameQualityAnalyzer::CropNormalizedRoi(const RgbaImage& image, double x0, double y0,
                                                  double x1, double y1) {
  if (image.empty() || !std::isfinite(x0) || !std::isfinite(y0) || !std::isfinite(x1) ||
      !std::isfinite(y1)) {
    return {};
  }
  const double cx0 = std::clamp(x0, 0.0, 1.0);
  const double cy0 = std::clamp(y0, 0.0, 1.0);
  const double cx1 = std::clamp(x1, 0.0, 1.0);
  const double cy1 = std::clamp(y1, 0.0, 1.0);
  if (cx0 >= cx1 || cy0 >= cy1) {
    return {};
  }

  const auto px0 = std::min<std::uint32_t>(
      image.width - 1U,
      static_cast<std::uint32_t>(std::floor(cx0 * static_cast<double>(image.width))));
  const auto py0 = std::min<std::uint32_t>(
      image.height - 1U,
      static_cast<std::uint32_t>(std::floor(cy0 * static_cast<double>(image.height))));
  const auto px1 = std::clamp<std::uint32_t>(
      static_cast<std::uint32_t>(std::ceil(cx1 * static_cast<double>(image.width))), px0 + 1U,
      image.width);
  const auto py1 = std::clamp<std::uint32_t>(
      static_cast<std::uint32_t>(std::ceil(cy1 * static_cast<double>(image.height))), py0 + 1U,
      image.height);

  const std::uint32_t crop_w = px1 - px0;
  const std::uint32_t crop_h = py1 - py0;
  RgbaImage out{};
  out.width = crop_w;
  out.height = crop_h;
  out.rgba.resize(static_cast<std::size_t>(crop_w) * static_cast<std::size_t>(crop_h) * 4U);

  const std::size_t row_bytes = static_cast<std::size_t>(crop_w) * 4U;
  for (std::uint32_t ry = 0U; ry < crop_h; ++ry) {
    const std::size_t src_off = (static_cast<std::size_t>(py0 + ry) * image.width + px0) * 4U;
    const std::size_t dst_off = static_cast<std::size_t>(ry) * row_bytes;
    std::memcpy(out.rgba.data() + dst_off, image.rgba.data() + src_off, row_bytes);
  }
  return out;
}

std::vector<PlaytestIssue> FrameQualityAnalyzer::EvaluateRoiAssertions(
    const RgbaImage& image, std::span<const PlaytestRoiAssertion> rois, std::size_t step_index,
    std::uint64_t frame_index, std::string_view screenshot_path, std::string_view diff_path) {
  std::vector<PlaytestIssue> issues;
  if (rois.empty()) {
    return issues;
  }

  const auto fmt_num = [](double v) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4) << v;
    return oss.str();
  };

  for (std::size_t i = 0U; i < rois.size(); ++i) {
    const PlaytestRoiAssertion& roi = rois[i];
    const std::string roi_name = roi.name.empty() ? ("roi_" + std::to_string(i)) : roi.name;
    const RgbaImage cropped = CropNormalizedRoi(image, roi.x0, roi.y0, roi.x1, roi.y1);
    if (cropped.empty()) {
      issues.push_back(PlaytestIssue{
          .severity = IssueSeverity::kError,
          .category = IssueCategory::kAssertionFailed,
          .step_index = step_index,
          .frame_index = frame_index,
          .screenshot_path = std::string(screenshot_path),
          .diff_path = std::string(diff_path),
          .metric_value = 0.0,
          .threshold = 1.0,
          .diagnosis = "roi '" + roi_name + "' failed: empty source image or invalid ROI bounds",
          .suggested_subsystem = "tests/playtest (roi configuration)",
      });
      continue;
    }

    const FrameVisualMetrics rm = Analyze(cropped);
    const auto fail_roi = [&](double actual, double expected, const char* cmp_op,
                              std::string_view metric_name, std::string subsys) {
      issues.push_back(PlaytestIssue{
          .severity = IssueSeverity::kError,
          .category = IssueCategory::kAssertionFailed,
          .step_index = step_index,
          .frame_index = frame_index,
          .screenshot_path = std::string(screenshot_path),
          .diff_path = std::string(diff_path),
          .metric_value = actual,
          .threshold = expected,
          .diagnosis = "roi '" + roi_name + "' " + std::string(metric_name) + " failed: actual=" +
                       fmt_num(actual) + " " + cmp_op + " expected=" + fmt_num(expected),
          .suggested_subsystem = std::move(subsys),
      });
    };

    if (roi.min_non_black_ratio.has_value() && rm.non_black_ratio < *roi.min_non_black_ratio) {
      fail_roi(rm.non_black_ratio, *roi.min_non_black_ratio, "<", "min_non_black_ratio",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI missing draw or text/HUD visibility)");
    }
    if (roi.max_non_black_ratio.has_value() && rm.non_black_ratio > *roi.max_non_black_ratio) {
      fail_roi(rm.non_black_ratio, *roi.max_non_black_ratio, ">", "max_non_black_ratio",
               "xello-gpu-metal4 (ROI unexpected non-black bleed / margin artifact)");
    }
    if (roi.min_edge_energy.has_value() && rm.edge_energy < *roi.min_edge_energy) {
      fail_roi(rm.edge_energy, *roi.min_edge_energy, "<", "min_edge_energy",
               "xello-cpu-a64 / xello-gpu-ucode (ROI missing glyph/HUD detail)");
    }
    if (roi.max_edge_energy.has_value() && rm.edge_energy > *roi.max_edge_energy) {
      fail_roi(rm.edge_energy, *roi.max_edge_energy, ">", "max_edge_energy",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI high-frequency noise / glyph scramble)");
    }
    if (roi.max_dominant_color_ratio.has_value() &&
        rm.dominant_color_ratio > *roi.max_dominant_color_ratio) {
      fail_roi(rm.dominant_color_ratio, *roi.max_dominant_color_ratio, ">",
               "max_dominant_color_ratio",
               "xello-gpu-metal4 (ROI flat fill / missing texture detail)");
    }
    if (roi.min_unique_colors_5bit.has_value() &&
        rm.unique_colors_5bit < *roi.min_unique_colors_5bit) {
      issues.push_back(PlaytestIssue{
          .severity = IssueSeverity::kError,
          .category = IssueCategory::kAssertionFailed,
          .step_index = step_index,
          .frame_index = frame_index,
          .screenshot_path = std::string(screenshot_path),
          .diff_path = std::string(diff_path),
          .metric_value = static_cast<double>(rm.unique_colors_5bit),
          .threshold = static_cast<double>(*roi.min_unique_colors_5bit),
          .diagnosis = "roi '" + roi_name + "' min_unique_colors_5bit failed: actual=" +
                       std::to_string(rm.unique_colors_5bit) +
                       " < expected=" + std::to_string(*roi.min_unique_colors_5bit),
          .suggested_subsystem = "xello-gpu-metal4 (ROI palette collapse / missing shading)",
      });
    }
    if (roi.min_mean_luma.has_value() && rm.mean_luma < *roi.min_mean_luma) {
      fail_roi(rm.mean_luma, *roi.min_mean_luma, "<", "min_mean_luma",
               "xello-gpu-metal4 (ROI crushed luminance / gamma)");
    }
    if (roi.max_mean_luma.has_value() && rm.mean_luma > *roi.max_mean_luma) {
      fail_roi(rm.mean_luma, *roi.max_mean_luma, ">", "max_mean_luma",
               "xello-gpu-metal4 (ROI blown-out luminance / double-gamma)");
    }
    if (roi.min_r_mean.has_value() && rm.r_mean < *roi.min_r_mean) {
      fail_roi(rm.r_mean, *roi.min_r_mean, "<", "min_r_mean",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI missing red fill / color swizzle / blend)");
    }
    if (roi.max_r_mean.has_value() && rm.r_mean > *roi.max_r_mean) {
      fail_roi(rm.r_mean, *roi.max_r_mean, ">", "max_r_mean",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI unexpected red bleed / channel swap)");
    }
    if (roi.min_g_mean.has_value() && rm.g_mean < *roi.min_g_mean) {
      fail_roi(
          rm.g_mean, *roi.min_g_mean, "<", "min_g_mean",
          "xello-gpu-metal4 / xello-gpu-ucode (ROI missing green fill / color swizzle / blend)");
    }
    if (roi.max_g_mean.has_value() && rm.g_mean > *roi.max_g_mean) {
      fail_roi(rm.g_mean, *roi.max_g_mean, ">", "max_g_mean",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI unexpected green bleed / channel swap)");
    }
    if (roi.min_b_mean.has_value() && rm.b_mean < *roi.min_b_mean) {
      fail_roi(
          rm.b_mean, *roi.min_b_mean, "<", "min_b_mean",
          "xello-gpu-metal4 / xello-gpu-ucode (ROI missing blue fill / color swizzle / blend)");
    }
    if (roi.max_b_mean.has_value() && rm.b_mean > *roi.max_b_mean) {
      fail_roi(rm.b_mean, *roi.max_b_mean, ">", "max_b_mean",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI unexpected blue bleed / channel swap)");
    }
    if (roi.min_saturation.has_value() && rm.mean_saturation < *roi.min_saturation) {
      fail_roi(rm.mean_saturation, *roi.min_saturation, "<", "min_saturation",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI desaturated / empty UI fill)");
    }
    if (roi.max_saturation.has_value() && rm.mean_saturation > *roi.max_saturation) {
      fail_roi(rm.mean_saturation, *roi.max_saturation, ">", "max_saturation",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI unexpected chroma / oversaturated UI)");
    }
    if (roi.dominant_channel.has_value() && rm.dominant_channel != *roi.dominant_channel) {
      issues.push_back(PlaytestIssue{
          .severity = IssueSeverity::kError,
          .category = IssueCategory::kAssertionFailed,
          .step_index = step_index,
          .frame_index = frame_index,
          .screenshot_path = std::string(screenshot_path),
          .diff_path = std::string(diff_path),
          .metric_value = rm.channel_dominance_ratio,
          .threshold = roi.min_channel_dominance_ratio.value_or(1.15),
          .diagnosis = "roi '" + roi_name + "' dominant_channel failed: actual='" +
                       rm.dominant_channel + "' (ratio=" + fmt_num(rm.channel_dominance_ratio) +
                       ") != expected='" + *roi.dominant_channel + "'",
          .suggested_subsystem =
              "xello-gpu-metal4 / xello-gpu-ucode (ROI UI fill color / blend / SQ_TEX swizzle)",
      });
    }
    if (roi.min_channel_dominance_ratio.has_value() &&
        rm.channel_dominance_ratio < *roi.min_channel_dominance_ratio) {
      fail_roi(rm.channel_dominance_ratio, *roi.min_channel_dominance_ratio, "<",
               "min_channel_dominance_ratio",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI weak dominant channel / missing UI fill)");
    }
    if (roi.max_flat_occlusion_band_ratio.has_value() &&
        rm.flat_occlusion_band_ratio > *roi.max_flat_occlusion_band_ratio) {
      fail_roi(rm.flat_occlusion_band_ratio, *roi.max_flat_occlusion_band_ratio, ">",
               "max_flat_occlusion_band_ratio",
               "xello-gpu-metal4 / xello-gpu-ucode (scissor / eDRAM resolve height / overlay "
               "draw)");
    }

    const std::array<double, 2U> centroid =
        (rm.edge_energy > 0.002) ? rm.edge_centroid_norm : rm.luma_centroid_norm;
    if (roi.min_centroid_x.has_value() && centroid[0] < *roi.min_centroid_x) {
      fail_roi(centroid[0], *roi.min_centroid_x, "<", "min_centroid_x",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI UI horizontal shift / viewport alignment)");
    }
    if (roi.max_centroid_x.has_value() && centroid[0] > *roi.max_centroid_x) {
      fail_roi(centroid[0], *roi.max_centroid_x, ">", "max_centroid_x",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI UI horizontal shift / viewport alignment)");
    }
    if (roi.min_centroid_y.has_value() && centroid[1] < *roi.min_centroid_y) {
      fail_roi(centroid[1], *roi.min_centroid_y, "<", "min_centroid_y",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI UI vertical shift / viewport alignment)");
    }
    if (roi.max_centroid_y.has_value() && centroid[1] > *roi.max_centroid_y) {
      fail_roi(centroid[1], *roi.max_centroid_y, ">", "max_centroid_y",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI UI vertical shift / viewport alignment)");
    }
    if (roi.max_border_clip_ratio.has_value()) {
      const double max_clip = std::max({rm.border_clip_ratios[0], rm.border_clip_ratios[1],
                                        rm.border_clip_ratios[2], rm.border_clip_ratios[3]});
      if (max_clip > *roi.max_border_clip_ratio) {
        fail_roi(max_clip, *roi.max_border_clip_ratio, ">", "max_border_clip_ratio",
                 "xello-gpu-metal4 / xello-gpu-ucode (ROI UI text/widget clipped against border)");
      }
    }
    if (roi.max_horizontal_asymmetry.has_value() &&
        rm.horizontal_asymmetry > *roi.max_horizontal_asymmetry) {
      fail_roi(rm.horizontal_asymmetry, *roi.max_horizontal_asymmetry, ">",
               "max_horizontal_asymmetry",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI UI widget off-center / asymmetric layout)");
    }
  }
  return issues;
}

std::vector<PlaytestIssue> FrameQualityAnalyzer::DetectVisualAnomalies(
    const FrameVisualMetrics& metrics, std::size_t step_index, std::uint64_t frame_index,
    std::string_view screenshot_path, std::string_view diff_path,
    const VisualAnalyzerThresholds& thresholds, bool check_frozen) {
  std::vector<PlaytestIssue> issues;

  if (metrics.width == 0U || metrics.height == 0U) {
    return issues;
  }

  if (metrics.non_black_ratio < thresholds.black_screen_non_black_ratio) {
    issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kError,
        .category = IssueCategory::kBlackScreen,
        .step_index = step_index,
        .frame_index = frame_index,
        .screenshot_path = std::string(screenshot_path),
        .diff_path = std::string(diff_path),
        .metric_value = metrics.non_black_ratio,
        .threshold = thresholds.black_screen_non_black_ratio,
        .diagnosis = "Captured frame is effectively black (<0.5% non-black pixels)",
        .suggested_subsystem = "xello-gpu-metal4 (eDRAM resolve / VdSwap / shader output)",
    });
  } else if (metrics.dominant_color_ratio >= thresholds.flat_solid_dominant_ratio &&
             metrics.edge_energy <= thresholds.flat_solid_max_edge_energy) {
    issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kWarning,
        .category = IssueCategory::kFlatSolidFrame,
        .step_index = step_index,
        .frame_index = frame_index,
        .screenshot_path = std::string(screenshot_path),
        .diff_path = std::string(diff_path),
        .metric_value = metrics.dominant_color_ratio,
        .threshold = thresholds.flat_solid_dominant_ratio,
        .diagnosis = "Captured frame is a flat solid color with near-zero edge energy "
                     "(clear-only pass or missing geometry)",
        .suggested_subsystem = "xello-gpu-metal4 (PM4 draws / vertex fetch / culling)",
    });
  }

  if (metrics.magenta_missing_shader_ratio >= thresholds.max_magenta_ratio) {
    issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kError,
        .category = IssueCategory::kMagentaErrorFill,
        .step_index = step_index,
        .frame_index = frame_index,
        .screenshot_path = std::string(screenshot_path),
        .diff_path = std::string(diff_path),
        .metric_value = metrics.magenta_missing_shader_ratio,
        .threshold = thresholds.max_magenta_ratio,
        .diagnosis = "Significant hot-pink/magenta fill detected (uninitialized texture or "
                     "fallback error shader)",
        .suggested_subsystem = "xello-gpu-ucode / xello-gpu-metal4 (MSL4 shader or texture bind)",
    });
  }

  {
    const std::uint8_t peak_rgb = std::max({metrics.r_max, metrics.g_max, metrics.b_max});
    const std::uint32_t dead_rgb_channels = (metrics.r_max == 0U ? 1U : 0U) +
                                            (metrics.g_max == 0U ? 1U : 0U) +
                                            (metrics.b_max == 0U ? 1U : 0U);
    const std::uint32_t active_rgb_channels = 3U - dead_rgb_channels;
    if (metrics.non_black_ratio >= thresholds.black_screen_non_black_ratio &&
        peak_rgb >= thresholds.dead_channel_min_active_max &&
        metrics.unique_colors_5bit >= thresholds.dead_channel_min_unique_colors_5bit &&
        dead_rgb_channels >= 1U && dead_rgb_channels <= 2U &&
        (active_rgb_channels >= 2U ||
         metrics.edge_energy > thresholds.flat_solid_max_edge_energy)) {
      std::string dead_names;
      if (metrics.r_max == 0U) {
        dead_names.push_back('R');
      }
      if (metrics.g_max == 0U) {
        if (!dead_names.empty()) {
          dead_names.push_back(',');
        }
        dead_names.push_back('G');
      }
      if (metrics.b_max == 0U) {
        if (!dead_names.empty()) {
          dead_names.push_back(',');
        }
        dead_names.push_back('B');
      }
      issues.push_back(PlaytestIssue{
          .severity = IssueSeverity::kWarning,
          .category = IssueCategory::kDeadColorChannel,
          .step_index = step_index,
          .frame_index = frame_index,
          .screenshot_path = std::string(screenshot_path),
          .diff_path = std::string(diff_path),
          .metric_value = static_cast<double>(dead_rgb_channels),
          .threshold = 0.0,
          .diagnosis = "Non-black textured frame has dead RGB channel(s) [" + dead_names +
                       "] (r_max=" + std::to_string(metrics.r_max) + ", g_max=" +
                       std::to_string(metrics.g_max) + ", b_max=" + std::to_string(metrics.b_max) +
                       ", unique_colors_5bit=" + std::to_string(metrics.unique_colors_5bit) + ")",
          .suggested_subsystem = "xello-gpu-metal4 (SQ_TEX swizzle / channel mask)",
      });
    }
  }

  if (metrics.tile_seam_score > thresholds.max_tile_seam_score) {
    issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kError,
        .category = IssueCategory::kTileSeamCorruption,
        .step_index = step_index,
        .frame_index = frame_index,
        .screenshot_path = std::string(screenshot_path),
        .diff_path = std::string(diff_path),
        .metric_value = metrics.tile_seam_score,
        .threshold = thresholds.max_tile_seam_score,
        .diagnosis = "Periodic discontinuity detected on Xenos 80x16 eDRAM or 32x32 texture tile "
                     "boundaries",
        .suggested_subsystem = "xello-gpu-metal4 (TextureCache untiling / eDRAM resolve stride)",
    });
  }

  if (metrics.geometry_explosion_flat_span_ratio > thresholds.max_geometry_explosion_span_ratio) {
    issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kWarning,
        .category = IssueCategory::kGeometryExplosionSuspect,
        .step_index = step_index,
        .frame_index = frame_index,
        .screenshot_path = std::string(screenshot_path),
        .diff_path = std::string(diff_path),
        .metric_value = metrics.geometry_explosion_flat_span_ratio,
        .threshold = thresholds.max_geometry_explosion_span_ratio,
        .diagnosis = "Suspected 3D geometry vertex explosion: central active viewport dominated by "
                     "long flat/Gouraud polygon wedge spans",
        .suggested_subsystem = "cpu-a64 (vupkd3d128) / gpu-ucode (vfetch)",
    });
  }

  if (metrics.flat_occlusion_band_ratio > thresholds.max_flat_occlusion_band_ratio) {
    issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kWarning,
        .category = IssueCategory::kFlatOcclusionBand,
        .step_index = step_index,
        .frame_index = frame_index,
        .screenshot_path = std::string(screenshot_path),
        .diff_path = std::string(diff_path),
        .metric_value = metrics.flat_occlusion_band_ratio,
        .threshold = thresholds.max_flat_occlusion_band_ratio,
        .diagnosis = "Abrupt hard-cut " + metrics.flat_occlusion_band_orientation +
                     " flat occlusion band detected (possible scissor/viewport cut, eDRAM resolve "
                     "height mismatch, or fullscreen overlay artifact)",
        .suggested_subsystem =
            "xello-gpu-metal4 / xello-gpu-ucode (scissor / eDRAM resolve height / overlay draw)",
    });
  }

  if (metrics.has_prev_comparison) {
    if (check_frozen && metrics.frame_diff_mad <= thresholds.frozen_frame_max_mad &&
        metrics.consecutive_ssim >= thresholds.frozen_frame_min_ssim) {
      issues.push_back(PlaytestIssue{
          .severity = IssueSeverity::kWarning,
          .category = IssueCategory::kFrozenFrame,
          .step_index = step_index,
          .frame_index = frame_index,
          .screenshot_path = std::string(screenshot_path),
          .diff_path = std::string(diff_path),
          .metric_value = metrics.frame_diff_mad,
          .threshold = thresholds.frozen_frame_max_mad,
          .diagnosis = "Consecutive captured frames are pixel-identical (possible frozen frame, "
                       "stuck loading screen, or unresponsive menu)",
          .suggested_subsystem = "xello-kernel / xello-hid (VBlank, sync, or input delivery)",
      });
    }
    if (metrics.luma_delta_from_prev >= thresholds.flicker_min_luma_delta &&
        metrics.consecutive_ssim <= thresholds.flicker_max_ssim) {
      issues.push_back(PlaytestIssue{
          .severity = IssueSeverity::kError,
          .category = IssueCategory::kFlickerSpike,
          .step_index = step_index,
          .frame_index = frame_index,
          .screenshot_path = std::string(screenshot_path),
          .diff_path = std::string(diff_path),
          .metric_value = metrics.luma_delta_from_prev,
          .threshold = thresholds.flicker_min_luma_delta,
          .diagnosis = "Severe frame-to-frame luminance spike detected (strobing, missing "
                       "barrier, or double-buffer race)",
          .suggested_subsystem = "xello-gpu-metal4 (MTL4VisibilityOptions barriers / eDRAM)",
      });
    }
  }

  if (metrics.has_golden_comparison && thresholds.default_min_golden_ssim > 0.0 &&
      metrics.golden_ssim < thresholds.default_min_golden_ssim) {
    issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kError,
        .category = IssueCategory::kGoldenSsimRegression,
        .step_index = step_index,
        .frame_index = frame_index,
        .screenshot_path = std::string(screenshot_path),
        .diff_path = std::string(diff_path),
        .metric_value = metrics.golden_ssim,
        .threshold = thresholds.default_min_golden_ssim,
        .diagnosis = "Frame SSIM regressed below golden reference threshold",
        .suggested_subsystem = "xello-gpu-metal4 (inspect diff heatmap)",
    });
  }

  if (metrics.has_golden_comparison && thresholds.min_ref_structural_ssim > 0.0 &&
      metrics.ref_structural_ssim < thresholds.min_ref_structural_ssim) {
    issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kError,
        .category = IssueCategory::kGoldenSsimRegression,
        .step_index = step_index,
        .frame_index = frame_index,
        .screenshot_path = std::string(screenshot_path),
        .diff_path = std::string(diff_path),
        .metric_value = metrics.ref_structural_ssim,
        .threshold = thresholds.min_ref_structural_ssim,
        .diagnosis = "Downsampled structural luma SSIM regressed below real-hardware reference "
                     "threshold (geometry, lighting, or layout mismatch)",
        .suggested_subsystem = "xello-gpu-metal4 (geometry / lighting / layout)",
    });
  }

  if (metrics.has_golden_comparison && thresholds.max_ref_color_hist_distance < 1.0 &&
      metrics.ref_color_hist_distance > thresholds.max_ref_color_hist_distance) {
    issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kError,
        .category = IssueCategory::kGoldenSsimRegression,
        .step_index = step_index,
        .frame_index = frame_index,
        .screenshot_path = std::string(screenshot_path),
        .diff_path = std::string(diff_path),
        .metric_value = metrics.ref_color_hist_distance,
        .threshold = thresholds.max_ref_color_hist_distance,
        .diagnosis = "Perceptual HSV/RGB color-histogram distance exceeded real-hardware "
                     "reference threshold (gamma/PWL, 7e3 HDR, or channel-swap bug)",
        .suggested_subsystem = "xello-gpu-metal4 (PWL gamma / 7e3 / channel swizzle)",
    });
  }

  return issues;
}

// ============================================================================
// Performance Statistics & Harness Entrypoints
// ============================================================================

double ComputeSteadyStateRssSlopeMiBPerMin(std::span<const RssSample> rss_samples,
                                           double warmup_fraction,
                                           std::uint64_t* out_steady_sample_count,
                                           double* out_warmup_cutoff_ms) noexcept {
  if (out_steady_sample_count != nullptr) {
    *out_steady_sample_count = 0U;
  }
  if (out_warmup_cutoff_ms != nullptr) {
    *out_warmup_cutoff_ms = 0.0;
  }
  if (rss_samples.size() < 2U) {
    return 0.0;
  }

  double t_min = std::numeric_limits<double>::infinity();
  double t_max = -std::numeric_limits<double>::infinity();
  std::uint64_t finite_count = 0U;
  for (const RssSample& s : rss_samples) {
    if (!std::isfinite(s.elapsed_ms) || !std::isfinite(s.rss_mib)) {
      continue;
    }
    t_min = std::min(t_min, s.elapsed_ms);
    t_max = std::max(t_max, s.elapsed_ms);
    ++finite_count;
  }
  if (finite_count < 2U || !(t_max > t_min)) {
    return 0.0;
  }

  const double wf = std::clamp(std::isfinite(warmup_fraction) ? warmup_fraction : 0.20, 0.0, 0.95);
  const double cutoff_ms = t_min + (wf * (t_max - t_min));
  if (out_warmup_cutoff_ms != nullptr) {
    *out_warmup_cutoff_ms = cutoff_ms;
  }

  double sum_t_min = 0.0;
  double sum_y = 0.0;
  double steady_t_first = std::numeric_limits<double>::infinity();
  double steady_t_last = -std::numeric_limits<double>::infinity();
  std::uint64_t steady_count = 0U;

  for (const RssSample& s : rss_samples) {
    if (!std::isfinite(s.elapsed_ms) || !std::isfinite(s.rss_mib)) {
      continue;
    }
    if (s.elapsed_ms + 1e-9 < cutoff_ms) {
      continue;
    }
    sum_t_min += s.elapsed_ms / 60000.0;
    sum_y += s.rss_mib;
    steady_t_first = std::min(steady_t_first, s.elapsed_ms);
    steady_t_last = std::max(steady_t_last, s.elapsed_ms);
    ++steady_count;
  }

  if (out_steady_sample_count != nullptr) {
    *out_steady_sample_count = steady_count;
  }
  if (steady_count < 2U || (steady_t_last - steady_t_first) < 1.0) {
    return 0.0;
  }

  const double inv_n = 1.0 / static_cast<double>(steady_count);
  const double mean_t = sum_t_min * inv_n;
  const double mean_y = sum_y * inv_n;
  double cov_ty = 0.0;
  double var_t = 0.0;

  for (const RssSample& s : rss_samples) {
    if (!std::isfinite(s.elapsed_ms) || !std::isfinite(s.rss_mib) ||
        (s.elapsed_ms + 1e-9 < cutoff_ms)) {
      continue;
    }
    const double dt = (s.elapsed_ms / 60000.0) - mean_t;
    const double dy = s.rss_mib - mean_y;
    cov_ty += dt * dy;
    var_t += dt * dt;
  }
  if (var_t <= 1e-12) {
    return 0.0;
  }
  return cov_ty / var_t;
}

PlaytestPerfSummary ComputePerfSummaryWithSoakTelemetry(
    std::span<const double> frame_times_ms, std::span<const double> frame_elapsed_ms,
    std::span<const RssSample> rss_samples, double total_elapsed_ms, double warmup_fraction,
    std::optional<double> explicit_hitch_warmup_ms, double fallback_peak_rss_mib,
    double fallback_final_rss_mib) {
  PlaytestPerfSummary summary{};
  const double wf = std::clamp(std::isfinite(warmup_fraction) ? warmup_fraction : 0.20, 0.0, 0.95);

  if (!rss_samples.empty()) {
    summary.rss_sample_count = rss_samples.size();
    summary.rss_start_mib = rss_samples.front().rss_mib;
    summary.rss_end_mib = rss_samples.back().rss_mib;
    summary.final_rss_mib = summary.rss_end_mib;
    double peak = fallback_peak_rss_mib;
    for (const RssSample& s : rss_samples) {
      if (std::isfinite(s.rss_mib)) {
        peak = std::max(peak, s.rss_mib);
      }
    }
    summary.peak_rss_mib = peak;
    summary.rss_slope_mib_per_min = ComputeSteadyStateRssSlopeMiBPerMin(
        rss_samples, wf, &summary.rss_steady_sample_count, &summary.rss_warmup_cutoff_ms);
  } else {
    summary.peak_rss_mib = fallback_peak_rss_mib;
    summary.final_rss_mib = fallback_final_rss_mib;
    summary.rss_end_mib = fallback_final_rss_mib;
  }

  if (frame_times_ms.empty()) {
    if (explicit_hitch_warmup_ms.has_value() && std::isfinite(*explicit_hitch_warmup_ms)) {
      summary.warmup_cutoff_ms = std::max(0.0, *explicit_hitch_warmup_ms);
    } else if (total_elapsed_ms > 0.0) {
      summary.warmup_cutoff_ms = wf * total_elapsed_ms;
    }
    return summary;
  }

  const bool has_timestamps = (frame_elapsed_ms.size() == frame_times_ms.size());
  double hitch_cutoff_ms = 0.0;
  if (explicit_hitch_warmup_ms.has_value() && std::isfinite(*explicit_hitch_warmup_ms)) {
    hitch_cutoff_ms = std::max(0.0, *explicit_hitch_warmup_ms);
  } else if (has_timestamps) {
    const double t_first = frame_elapsed_ms.front();
    const double t_last = std::max(total_elapsed_ms, frame_elapsed_ms.back());
    if (total_elapsed_ms > 0.0) {
      hitch_cutoff_ms = wf * t_last;
    } else {
      hitch_cutoff_ms = t_first + (wf * std::max(0.0, t_last - t_first));
    }
  }
  summary.warmup_cutoff_ms = has_timestamps ? hitch_cutoff_ms : 0.0;

  const auto warmup_index_cutoff =
      static_cast<std::size_t>(std::floor(static_cast<double>(frame_times_ms.size()) * wf));

  std::vector<double> sorted;
  sorted.reserve(frame_times_ms.size());
  std::vector<double> steady_sorted;
  steady_sorted.reserve(frame_times_ms.size());
  double sum_ms = 0.0;

  for (std::size_t i = 0U; i < frame_times_ms.size(); ++i) {
    const double clamped = std::max(0.0, frame_times_ms[i]);
    sorted.push_back(clamped);
    sum_ms += clamped;
    if (clamped > 16.7) {
      ++summary.stutters_gt_16_7ms;
    }
    if (clamped > 33.3) {
      ++summary.stutters_gt_33_3ms;
    }
    const bool is_hitch = (clamped > 100.0);
    if (is_hitch) {
      ++summary.hitches_gt_100ms;
    }
    const bool in_warmup =
        has_timestamps ? (frame_elapsed_ms[i] + 1e-9 < hitch_cutoff_ms) : (i < warmup_index_cutoff);
    if (in_warmup) {
      ++summary.warmup_sample_count;
      if (is_hitch) {
        ++summary.cold_boot_hitches_gt_100ms;
      }
    } else {
      ++summary.steady_state_sample_count;
      steady_sorted.push_back(clamped);
      if (is_hitch) {
        ++summary.steady_state_hitches_gt_100ms;
      }
    }
  }
  std::ranges::sort(sorted);

  summary.sample_count = sorted.size();
  summary.avg_ms = sum_ms / static_cast<double>(sorted.size());
  summary.p50_ms = PercentileSorted(sorted, 0.50);
  summary.p95_ms = PercentileSorted(sorted, 0.95);
  summary.p99_ms = PercentileSorted(sorted, 0.99);
  summary.max_ms = sorted.back();
  summary.avg_fps = (summary.avg_ms > 1e-6) ? (1000.0 / summary.avg_ms) : 0.0;

  if (!steady_sorted.empty()) {
    std::ranges::sort(steady_sorted);
    summary.steady_state_p99_ms = PercentileSorted(steady_sorted, 0.99);
    summary.steady_state_max_ms = steady_sorted.back();
  }
  return summary;
}

PlaytestPerfSummary ComputePerfSummary(std::span<const double> frame_times_ms, double peak_rss_mib,
                                       double final_rss_mib) {
  return ComputePerfSummaryWithSoakTelemetry(frame_times_ms, {}, {}, 0.0, 0.20, std::nullopt,
                                             peak_rss_mib, final_rss_mib);
}

PlaytestReport PlaytestHarness::RunTitle(const std::filesystem::path& title_path,
                                         const EmulatorConfig& emu_config,
                                         const PlaytestScript& script,
                                         const PlaytestRunConfig& run_config) {
  PlaytestLaunchTarget target{};
  target.is_buffer = false;
  target.title_path = title_path;
  return ExecutePlaytestSession(target, emu_config, script, run_config);
}

PlaytestReport PlaytestHarness::RunXexBuffer(std::string_view module_name,
                                             std::span<const std::byte> xex_bytes,
                                             const EmulatorConfig& emu_config,
                                             const PlaytestScript& script,
                                             const PlaytestRunConfig& run_config) {
  PlaytestLaunchTarget target{};
  target.is_buffer = true;
  target.module_name = std::string(module_name);
  target.xex_bytes = xex_bytes;
  return ExecutePlaytestSession(target, emu_config, script, run_config);
}

AbTierComparisonSummary PlaytestHarness::CompareAbTierReports(
    const PlaytestReport& auto_report, const PlaytestReport& tier_a_report,
    const std::filesystem::path& diff_output_dir, std::uint8_t pixel_tolerance) {
  AbTierComparisonSummary out{};
  out.enabled = true;
  out.auto_output_dir = auto_report.output_dir;
  out.tier_a_output_dir = tier_a_report.output_dir;
  out.auto_report_json_path = auto_report.report_json_path;
  out.tier_a_report_json_path = tier_a_report.report_json_path;
  out.auto_swaps = auto_report.boot.swaps;
  out.tier_a_swaps = tier_a_report.boot.swaps;
  out.auto_tier_a_passes = auto_report.gpu.tier_a_passes;
  out.auto_tier_b_passes = auto_report.gpu.tier_b_passes;
  out.tier_a_mode_tier_a_passes = tier_a_report.gpu.tier_a_passes;
  out.tier_a_mode_tier_b_passes = tier_a_report.gpu.tier_b_passes;

  const std::size_t pair_count =
      std::min<std::size_t>(auto_report.frames.size(), tier_a_report.frames.size());
  out.frames.reserve(pair_count);

  double ssim_sum = 0.0;
  double mad_sum = 0.0;
  double min_ssim = 1.0;
  std::uint8_t max_diff = 0U;
  std::size_t compared = 0U;
  std::size_t divergent = 0U;
  bool any_wb_div = false;
  bool tier_a_visibly_better = false;
  bool auto_visibly_better = false;

  for (std::size_t i = 0U; i < pair_count; ++i) {
    const PlaytestCapturedFrame& af = auto_report.frames[i];
    const PlaytestCapturedFrame& tf = tier_a_report.frames[i];

    AbTierFrameComparison fc{};
    fc.frame_index = i;
    fc.label = !af.label.empty() ? af.label : tf.label;
    fc.auto_screenshot_path = af.screenshot_path;
    fc.tier_a_screenshot_path = tf.screenshot_path;
    fc.auto_non_black_ratio = af.metrics.non_black_ratio;
    fc.tier_a_non_black_ratio = tf.metrics.non_black_ratio;
    fc.auto_mean_luma = af.metrics.mean_luma;
    fc.tier_a_mean_luma = tf.metrics.mean_luma;

    if (af.screenshot_path.empty() || tf.screenshot_path.empty()) {
      fc.diagnosis = "Missing screenshot artifact for Auto or Tier-A capture";
      out.frames.push_back(std::move(fc));
      continue;
    }

    const PngDecodeResult auto_png = ReadPngFile(af.screenshot_path);
    const PngDecodeResult tier_a_png = ReadPngFile(tf.screenshot_path);
    if (!auto_png.ok || !tier_a_png.ok) {
      fc.diagnosis = "Failed to decode Auto or Tier-A screenshot PNG";
      out.frames.push_back(std::move(fc));
      continue;
    }

    RgbaImage tier_a_aligned = tier_a_png.image;
    if (tier_a_aligned.width != auto_png.image.width ||
        tier_a_aligned.height != auto_png.image.height) {
      tier_a_aligned =
          ResizeRgbaBilinear(tier_a_png.image, auto_png.image.width, auto_png.image.height);
    }

    const TierDifferentialResult diff = FrameQualityAnalyzer::CompareTierFrames(
        tier_a_aligned.rgba, auto_png.image.rgba, auto_png.image.width, auto_png.image.height, 0.98,
        0.05, pixel_tolerance);
    if (!diff.ok) {
      fc.diagnosis = diff.error_message;
      out.frames.push_back(std::move(fc));
      continue;
    }

    fc.ok = true;
    fc.ssim = diff.ssim;
    fc.structural_ssim = diff.structural_ssim;
    fc.psnr_db = diff.psnr_db;
    fc.color_hist_distance = diff.color_hist_distance;
    fc.mean_abs_diff = ComputeFrameDiffMad(tier_a_aligned, auto_png.image) * 255.0;
    fc.max_abs_diff = diff.max_abs_channel_error;
    fc.mismatched_pixel_ratio = diff.mismatched_pixel_ratio;

    const FrameVisualMetrics am = FrameQualityAnalyzer::Analyze(auto_png.image);
    const FrameVisualMetrics tm = FrameQualityAnalyzer::Analyze(tier_a_aligned);
    fc.auto_non_black_ratio = am.non_black_ratio;
    fc.tier_a_non_black_ratio = tm.non_black_ratio;
    fc.auto_mean_luma = am.mean_luma;
    fc.tier_a_mean_luma = tm.mean_luma;

    const bool auto_black = am.non_black_ratio < 0.005;
    const bool tier_a_black = tm.non_black_ratio < 0.005;
    const bool auto_white = (am.mean_luma > 0.97 && am.dominant_color_ratio >= 0.98);
    const bool tier_a_white = (tm.mean_luma > 0.97 && tm.dominant_color_ratio >= 0.98);
    fc.white_or_black_divergence = (auto_black != tier_a_black) || (auto_white != tier_a_white) ||
                                   (std::fabs(am.mean_luma - tm.mean_luma) >= 0.35);
    fc.matches = diff.matches && !fc.white_or_black_divergence;
    fc.diagnosis = diff.diagnosis;

    if (!diff_output_dir.empty() && !diff.diff_heatmap.empty()) {
      char prefix[32];
      std::snprintf(prefix, sizeof(prefix), "frame_%06zu_", i + 1U);
      const fs::path heatmap_path =
          diff_output_dir /
          (std::string(prefix) + SanitizeFilenameToken(fc.label) + "_ab_diff.png");
      if (WritePngFile(heatmap_path, diff.diff_heatmap)) {
        fc.diff_heatmap_path = heatmap_path.string();
      }
    }

    ++compared;
    ssim_sum += fc.ssim;
    mad_sum += fc.mean_abs_diff;
    min_ssim = std::min(min_ssim, fc.ssim);
    max_diff = std::max(max_diff, fc.max_abs_diff);
    if (fc.white_or_black_divergence) {
      any_wb_div = true;
    }
    if (!fc.matches) {
      ++divergent;
      const bool auto_blank_or_flat =
          auto_black || auto_white || (am.unique_colors_5bit < 4U && am.edge_energy <= 0.003);
      const bool tier_a_blank_or_flat =
          tier_a_black || tier_a_white || (tm.unique_colors_5bit < 4U && tm.edge_energy <= 0.003);
      if (auto_blank_or_flat && !tier_a_blank_or_flat) {
        tier_a_visibly_better = true;
      } else if (tier_a_blank_or_flat && !auto_blank_or_flat) {
        auto_visibly_better = true;
      }
    }

    out.frames.push_back(std::move(fc));
  }

  out.compared_frames = compared;
  out.divergent_frames = divergent;
  out.ok = (compared > 0U);
  out.all_frames_match = (compared > 0U) && (divergent == 0U);
  out.min_ssim = (compared > 0U) ? min_ssim : 0.0;
  out.mean_ssim = (compared > 0U) ? (ssim_sum / static_cast<double>(compared)) : 0.0;
  out.mean_abs_diff = (compared > 0U) ? (mad_sum / static_cast<double>(compared)) : 0.0;
  out.max_abs_diff = max_diff;
  out.white_or_black_divergence = any_wb_div;

  const auto has_upstream_visual_bug = [](const PlaytestReport& r) noexcept -> bool {
    for (const auto& iss : r.issues) {
      if (iss.category == IssueCategory::kBlackScreen ||
          iss.category == IssueCategory::kFlatSolidFrame ||
          iss.category == IssueCategory::kMagentaErrorFill ||
          iss.category == IssueCategory::kDeadColorChannel ||
          iss.category == IssueCategory::kGeometryExplosionSuspect) {
        return true;
      }
    }
    return false;
  };

  std::string explanation;
  if (compared == 0U) {
    out.suspected_locus = "shared_upstream_cpu_ucode";
    explanation =
        "No comparable frames captured in Auto or Tier-A; inspect shared upstream CPU/JIT, Kernel "
        "VBlank/VdSwap, or PM4 submission";
  } else if (divergent > 0U) {
    if (tier_a_visibly_better && !auto_visibly_better) {
      out.suspected_locus = "tier_b_rov_or_clear";
      explanation =
          "Divergence isolated to Tier-B ROV / eDRAM clear/resolve (Tier-A TBDR renders visible "
          "content while Auto is blank/flat; upstream CPU/UCODE OK)";
    } else if (auto_visibly_better && !tier_a_visibly_better) {
      out.suspected_locus = "tier_a_tbdr";
      explanation =
          "Divergence isolated to Tier-A TBDR attachment/blend/resolve (Auto Tier-B ROV renders "
          "visible content while Tier-A is blank/flat; upstream CPU/UCODE OK)";
    } else {
      out.suspected_locus = "tier_b_rov_or_clear";
      explanation =
          "Divergence isolated to eDRAM Tier-B ROV/clear vs Tier-A TBDR Output-Merger (inspect "
          "7e3/20e4/PWL/tile aliasing; shared upstream CPU/UCODE OK)";
    }
  } else if (has_upstream_visual_bug(auto_report) && has_upstream_visual_bug(tier_a_report)) {
    out.suspected_locus = "shared_upstream_cpu_ucode";
    explanation =
        "Auto and Tier-A produced identical anomalous frames; Tier-B ROV/clear ruled out — inspect "
        "shared upstream CPU/JIT, Kernel sync, PM4, or UCODE";
  } else {
    out.suspected_locus = "consistent";
    explanation = "Tier-A TBDR matches Auto (Two-Tier ROV) within tolerance";
  }

  std::ostringstream line;
  line << std::fixed << "[A/B Tier-A vs Auto] frames=" << out.compared_frames
       << " divergent=" << out.divergent_frames << " min_ssim=" << std::setprecision(3)
       << out.min_ssim << " mean_abs_diff=" << std::setprecision(2) << out.mean_abs_diff
       << " max_diff=" << static_cast<std::uint32_t>(out.max_abs_diff)
       << " wb_div=" << (out.white_or_black_divergence ? 1 : 0) << " locus=" << out.suspected_locus
       << " | " << explanation;
  out.summary_line = line.str();
  return out;
}

namespace {

class ScopedEdramModeOverride {
 public:
  ScopedEdramModeOverride() {
    gpu::metal4::RegisterEdramModeCVar();
    cvar_ = base::CVarRegistry::Instance().Register<std::string>("gpu", "edram_mode",
                                                                 std::string("auto"));
    saved_value_ = cvar_.Get();
    saved_source_ = cvar_.Source();
  }

  ~ScopedEdramModeOverride() noexcept {
    try {
      if (cvar_.IsValid()) {
        cvar_.ResetToDefault();
        if (saved_source_ != base::CVarSource::kDefault) {
          (void)cvar_.Set(std::move(saved_value_), saved_source_);
        }
      }
    } catch (...) {
      std::fputs("ScopedEdramModeOverride::~ScopedEdramModeOverride caught exception\n", stderr);
    }
  }

  ScopedEdramModeOverride(const ScopedEdramModeOverride&) = delete;
  ScopedEdramModeOverride& operator=(const ScopedEdramModeOverride&) = delete;

  void ForceMode(std::string_view mode) {
    if (cvar_.IsValid()) {
      (void)cvar_.Set(std::string(mode), base::CVarSource::kRuntimeOverride);
    }
  }

 private:
  base::CVar<std::string> cvar_;
  std::string saved_value_;
  base::CVarSource saved_source_ = base::CVarSource::kDefault;
};

[[nodiscard]] PlaytestReport ExecuteAbTierASession(const PlaytestLaunchTarget& target,
                                                   const EmulatorConfig& emu_config,
                                                   const PlaytestScript& script,
                                                   const PlaytestRunConfig& run_config) {
  ScopedEdramModeOverride edram_guard;
  const fs::path base_out = run_config.output_dir;

  PlaytestRunConfig auto_cfg = run_config;
  if (!base_out.empty()) {
    auto_cfg.output_dir = base_out / "auto";
  }
  edram_guard.ForceMode("auto");
  PlaytestReport auto_rep = ExecutePlaytestSession(target, emu_config, script, auto_cfg);
  if (auto_rep.boot.stop_reason == "metal4_gpu_unavailable") {
    return auto_rep;
  }

  PlaytestRunConfig tier_a_cfg = run_config;
  if (!base_out.empty()) {
    tier_a_cfg.output_dir = base_out / "tier_a";
  }
  edram_guard.ForceMode("tier_a");
  const PlaytestReport tier_a_rep = ExecutePlaytestSession(target, emu_config, script, tier_a_cfg);

  const fs::path diff_dir = base_out.empty() ? fs::path{} : (base_out / "ab_diff");
  auto_rep.ab_tier_comparison = PlaytestHarness::CompareAbTierReports(
      auto_rep, tier_a_rep, diff_dir, run_config.thresholds.golden_pixel_tolerance);
  if (!base_out.empty()) {
    auto_rep.output_dir = base_out.string();
    if (run_config.write_report_json) {
      const fs::path top_json = base_out / "playtest_report.json";
      if (PlaytestHarness::WriteReportJson(auto_rep, top_json)) {
        auto_rep.report_json_path = top_json.string();
      }
    }
  }
  return auto_rep;
}

}  // namespace

PlaytestReport PlaytestHarness::RunTitleAbTierA(const std::filesystem::path& title_path,
                                                const EmulatorConfig& emu_config,
                                                const PlaytestScript& script,
                                                const PlaytestRunConfig& run_config) {
  PlaytestLaunchTarget target{};
  target.is_buffer = false;
  target.title_path = title_path;
  return ExecuteAbTierASession(target, emu_config, script, run_config);
}

PlaytestReport PlaytestHarness::RunXexBufferAbTierA(std::string_view module_name,
                                                    std::span<const std::byte> xex_bytes,
                                                    const EmulatorConfig& emu_config,
                                                    const PlaytestScript& script,
                                                    const PlaytestRunConfig& run_config) {
  PlaytestLaunchTarget target{};
  target.is_buffer = true;
  target.module_name = std::string(module_name);
  target.xex_bytes = xex_bytes;
  return ExecuteAbTierASession(target, emu_config, script, run_config);
}

std::string_view ToString(CompatibilityTier tier) noexcept {
  switch (tier) {
    case CompatibilityTier::kNone:
      return "none";
    case CompatibilityTier::kBooting:
      return "booting";
    case CompatibilityTier::kMenus:
      return "menus";
    case CompatibilityTier::kInGame:
      return "in_game";
  }
  return "none";
}

CompatibilityTier PlaytestHarness::ClassifyCompatibilityTier(
    const PlaytestReport& report) noexcept {
  if (!report.boot.ok || report.boot.crashed) {
    return CompatibilityTier::kNone;
  }
  if (!report.boot.unimplemented_ordinals.empty() ||
      report.diagnostics.unimplemented_ordinals_hit > 0U) {
    return CompatibilityTier::kNone;
  }

  const std::uint64_t total_swaps = std::max(report.boot.swaps, report.gpu.swaps_committed);
  if (total_swaps == 0U) {
    return CompatibilityTier::kNone;
  }

  std::size_t non_black_frames = 0U;
  for (const auto& f : report.frames) {
    if (f.source != "unavailable" && f.metrics.width > 0U && f.metrics.height > 0U &&
        f.metrics.non_black_ratio >= 0.005) {
      ++non_black_frames;
    }
  }
  if (!report.frames.empty() && non_black_frames == 0U) {
    return CompatibilityTier::kNone;
  }

  bool has_errors = report.error_count > 0U;
  if (!has_errors) {
    for (const auto& iss : report.issues) {
      if (iss.severity == IssueSeverity::kError) {
        has_errors = true;
        break;
      }
    }
  }
  const bool stalled =
      report.diagnostics.stalled ||
      DetectSwapTimelineStall(report.diagnostics.swap_timeline, report.boot.stop_reason);
  if (has_errors || stalled) {
    return CompatibilityTier::kBooting;
  }

  const auto is_input_action = [](PlaytestAction action) noexcept {
    return action == PlaytestAction::kPress || action == PlaytestAction::kHold ||
           action == PlaytestAction::kAnalog;
  };

  std::size_t input_steps_executed = 0U;
  std::size_t inputs_with_swap_progress = 0U;
  std::size_t analog_steps_with_progress = 0U;
  std::optional<std::size_t> first_input_step_index;

  for (std::size_t i = 0U; i < report.steps.size(); ++i) {
    const auto& step = report.steps[i];
    if (!is_input_action(step.action) || !step.passed) {
      continue;
    }
    ++input_steps_executed;
    if (!first_input_step_index.has_value()) {
      first_input_step_index = step.step_index;
    }
    bool progressed = (step.swaps_at_end > step.swaps_at_start);
    if (!progressed) {
      for (std::size_t j = i + 1U; j < report.steps.size(); ++j) {
        if (report.steps[j].swaps_at_end > step.swaps_at_start) {
          progressed = true;
          break;
        }
        if (is_input_action(report.steps[j].action)) {
          break;
        }
      }
    }
    if (progressed) {
      ++inputs_with_swap_progress;
      if (step.action == PlaytestAction::kAnalog) {
        ++analog_steps_with_progress;
      }
    }
  }

  if (input_steps_executed == 0U || !first_input_step_index.has_value()) {
    return CompatibilityTier::kBooting;
  }

  const std::size_t required_progress_inputs = std::min<std::size_t>(input_steps_executed, 2U);
  if (inputs_with_swap_progress < required_progress_inputs) {
    return CompatibilityTier::kBooting;
  }

  std::size_t post_input_non_black = 0U;
  std::size_t post_input_changed = 0U;
  std::size_t rich_post_input_frames = 0U;
  for (const auto& f : report.frames) {
    if (f.step_index <= *first_input_step_index || f.source == "unavailable" ||
        f.metrics.width == 0U || f.metrics.height == 0U) {
      continue;
    }
    if (f.metrics.non_black_ratio >= 0.005) {
      ++post_input_non_black;
      if (f.metrics.has_prev_comparison && f.metrics.frame_diff_mad > 0.005) {
        ++post_input_changed;
      }
      if (f.metrics.non_black_ratio >= 0.15 && f.metrics.unique_colors_5bit >= 32U &&
          f.metrics.edge_energy >= 0.01) {
        ++rich_post_input_frames;
      }
    }
  }

  if (post_input_non_black == 0U || post_input_changed == 0U) {
    return CompatibilityTier::kBooting;
  }

  const bool has_3d_gpu_complexity =
      report.gpu.draws_executed >= 500U && report.gpu.resolves_executed >= 20U &&
      (report.gpu.shader_compiles >= 16U || report.gpu.pipeline_compiles >= 16U) &&
      (report.gpu.tier_a_passes + report.gpu.tier_b_passes) >= 20U;
  const bool has_gameplay_depth = inputs_with_swap_progress >= 3U &&
                                  (analog_steps_with_progress >= 1U || total_swaps >= 400U) &&
                                  rich_post_input_frames >= 1U;

  if (has_3d_gpu_complexity && has_gameplay_depth) {
    return CompatibilityTier::kInGame;
  }
  return CompatibilityTier::kMenus;
}

PlayableRubricConfig PlayableRubricConfig::FromReferenceSpec(const ReferenceSpec& spec,
                                                             double min_soak_duration_ms) {
  PlayableRubricConfig cfg{};
  if (spec.native_fps > 0.0) {
    cfg.target_fps = spec.native_fps;
  }
  if (spec.max_fps_drop_pct >= 0.0 && spec.max_fps_drop_pct < 100.0) {
    cfg.max_fps_drop_pct = spec.max_fps_drop_pct;
  }
  if (spec.min_structural_ssim > 0.0) {
    cfg.min_ref_structural_ssim = spec.min_structural_ssim;
  }
  if (spec.max_color_hist_distance > 0.0) {
    cfg.max_ref_color_hist_distance = spec.max_color_hist_distance;
  }
  if (spec.max_tile_seam_score > 0.0) {
    cfg.max_tile_seam_score = spec.max_tile_seam_score;
  }
  cfg.min_soak_duration_ms = std::max(0.0, min_soak_duration_ms);
  return cfg;
}

PlayableRubricEvaluation PlaytestHarness::EvaluatePlayableRubric(
    const PlaytestReport& report, const PlayableRubricConfig& config) {
  PlayableRubricEvaluation eval{};
  eval.criteria_total = 5U;
  eval.effective_target_fps = (config.target_fps > 0.0) ? config.target_fps : 30.0;
  const double drop_pct = std::clamp(config.max_fps_drop_pct, 0.0, 99.0);
  eval.effective_min_fps = eval.effective_target_fps * (1.0 - (drop_pct / 100.0));
  eval.effective_max_p50_ms = (config.max_p50_frame_ms > 0.0)
                                  ? config.max_p50_frame_ms
                                  : ((1000.0 / eval.effective_target_fps) * 1.15);

  const auto fmt_double = [](double v, int prec = 2) -> std::string {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
  };

  // Criterion 1: Sustained target FPS pacing (avg_fps, p50_ms, steady-state >100 ms hitches).
  {
    const bool has_samples = report.perf.sample_count > 0U;
    const bool avg_fps_ok = has_samples && (report.perf.avg_fps >= eval.effective_min_fps);
    const bool p50_ok = has_samples && (report.perf.p50_ms > 0.0) &&
                        (report.perf.p50_ms <= eval.effective_max_p50_ms);
    const bool hitches_ok =
        report.perf.steady_state_hitches_gt_100ms <= config.max_steady_hitches_100ms;
    eval.target_fps_pacing_passed = avg_fps_ok && p50_ok && hitches_ok;

    std::string detail =
        "avg_fps=" + fmt_double(report.perf.avg_fps, 1) + " (min " +
        fmt_double(eval.effective_min_fps, 1) + "), p50=" + fmt_double(report.perf.p50_ms, 2) +
        "ms (max " + fmt_double(eval.effective_max_p50_ms, 2) +
        "ms), steady_hitches=" + std::to_string(report.perf.steady_state_hitches_gt_100ms) +
        " (max " + std::to_string(config.max_steady_hitches_100ms) + ")";
    if (!has_samples) {
      detail = "no frametime samples collected (" + detail + ")";
    }
    eval.criteria.push_back(PlayableRubricCriterion{
        .name = "target_fps_pacing",
        .passed = eval.target_fps_pacing_passed,
        .measured_value = report.perf.avg_fps,
        .threshold_value = eval.effective_min_fps,
        .detail = detail,
    });
    if (!eval.target_fps_pacing_passed) {
      eval.failure_reasons.push_back("target_fps_pacing: " + detail);
    }
  }

  // Criterion 2: 0 guest crashes, 0 unimplemented ordinals, 0 softlocks/stalls (+ in_game tier).
  {
    const std::uint64_t unimpl_hits = std::max<std::uint64_t>(
        report.diagnostics.unimplemented_ordinals_hit,
        static_cast<std::uint64_t>(report.boot.unimplemented_ordinals.size()));
    const bool stalled =
        report.diagnostics.stalled ||
        DetectSwapTimelineStall(report.diagnostics.swap_timeline, report.boot.stop_reason);
    const CompatibilityTier effective_tier =
        (report.diagnostics.compatibility_tier != CompatibilityTier::kNone)
            ? report.diagnostics.compatibility_tier
            : ClassifyCompatibilityTier(report);
    const bool boot_clean = report.boot.ok && !report.boot.crashed;
    const bool ordinals_clean = unimpl_hits == 0U;
    const bool stall_clean = !config.forbid_stalls || !stalled;
    const bool tier_ok =
        !config.require_in_game_tier || (effective_tier == CompatibilityTier::kInGame);
    eval.zero_crashes_and_ordinals_passed = boot_clean && ordinals_clean && stall_clean && tier_ok;

    std::string detail = "boot_ok=" + std::string(report.boot.ok ? "true" : "false") +
                         ", crashed=" + std::string(report.boot.crashed ? "true" : "false") +
                         ", unimpl_hits=" + std::to_string(unimpl_hits) +
                         ", stalled=" + std::string(stalled ? "true" : "false") +
                         ", tier=" + std::string(ToString(effective_tier));
    eval.criteria.push_back(PlayableRubricCriterion{
        .name = "zero_crashes_and_ordinals",
        .passed = eval.zero_crashes_and_ordinals_passed,
        .measured_value = static_cast<double>(unimpl_hits + (report.boot.crashed ? 1U : 0U) +
                                              (stalled ? 1U : 0U)),
        .threshold_value = 0.0,
        .detail = detail,
    });
    if (!eval.zero_crashes_and_ordinals_passed) {
      eval.failure_reasons.push_back("zero_crashes_and_ordinals: " + detail);
    }
  }

  // Criterion 3: 0 visual / UI / flat-occlusion / seam / magenta errors (+ ref SSIM >= 0.72).
  {
    std::uint64_t visual_defects = 0U;
    std::vector<std::string> defects;

    std::uint32_t error_issues = report.error_count;
    for (const PlaytestIssue& iss : report.issues) {
      if (iss.severity == IssueSeverity::kError) {
        error_issues = std::max(error_issues, 1U);
      }
      const bool severe_visual = (iss.category == IssueCategory::kBlackScreen) ||
                                 (iss.category == IssueCategory::kFlatSolidFrame) ||
                                 (iss.category == IssueCategory::kFrozenFrame) ||
                                 (iss.category == IssueCategory::kTileSeamCorruption) ||
                                 (iss.category == IssueCategory::kMagentaErrorFill) ||
                                 (iss.category == IssueCategory::kDeadColorChannel) ||
                                 (iss.category == IssueCategory::kGeometryExplosionSuspect) ||
                                 (iss.category == IssueCategory::kFlatOcclusionBand) ||
                                 (iss.category == IssueCategory::kGoldenSsimRegression);
      if (severe_visual && iss.severity != IssueSeverity::kInfo) {
        ++visual_defects;
        if (defects.size() < 4U) {
          defects.emplace_back(ToString(iss.category));
        }
      }
    }
    if (error_issues > 0U) {
      visual_defects += error_issues;
      defects.push_back("errors=" + std::to_string(error_issues));
    }

    std::size_t non_black_frames = 0U;
    double worst_flat_band = 0.0;
    double worst_seam = 0.0;
    double worst_ref_ssim = 1.0;
    bool saw_ref_comparison = false;
    for (const PlaytestCapturedFrame& cf : report.frames) {
      if (cf.source == "unavailable" || cf.metrics.width == 0U || cf.metrics.height == 0U) {
        continue;
      }
      if (cf.metrics.non_black_ratio >= 0.005) {
        ++non_black_frames;
      }
      worst_flat_band = std::max(worst_flat_band, cf.metrics.flat_occlusion_band_ratio);
      worst_seam = std::max(worst_seam, cf.metrics.tile_seam_score);
      if (cf.metrics.flat_occlusion_band_ratio > config.max_flat_occlusion_band_ratio) {
        ++visual_defects;
        defects.push_back("flat_band=" + fmt_double(cf.metrics.flat_occlusion_band_ratio, 4));
      }
      if (cf.metrics.tile_seam_score > config.max_tile_seam_score) {
        ++visual_defects;
        defects.push_back("tile_seam=" + fmt_double(cf.metrics.tile_seam_score, 3));
      }
      if (cf.metrics.has_golden_comparison) {
        saw_ref_comparison = true;
        const double eff_ssim = (cf.metrics.ref_structural_ssim > 0.0)
                                    ? cf.metrics.ref_structural_ssim
                                    : cf.metrics.golden_ssim;
        worst_ref_ssim = std::min(worst_ref_ssim, eff_ssim);
        if (eff_ssim < config.min_ref_structural_ssim) {
          ++visual_defects;
          defects.push_back("ref_ssim=" + fmt_double(eff_ssim, 3));
        }
        if (cf.metrics.ref_color_hist_distance > config.max_ref_color_hist_distance) {
          ++visual_defects;
          defects.push_back("color_hist=" + fmt_double(cf.metrics.ref_color_hist_distance, 3));
        }
      }
    }
    if (non_black_frames == 0U) {
      ++visual_defects;
      defects.emplace_back("no_non_black_frames");
    }

    eval.visual_and_ui_integrity_passed = (visual_defects == 0U);
    std::string detail = "non_black_frames=" + std::to_string(non_black_frames) +
                         ", defects=" + std::to_string(visual_defects) +
                         ", max_flat_band=" + fmt_double(worst_flat_band, 4) +
                         ", max_seam=" + fmt_double(worst_seam, 3);
    if (saw_ref_comparison) {
      detail += ", min_ref_ssim=" + fmt_double(worst_ref_ssim, 3);
    }
    if (!defects.empty()) {
      detail += " [";
      for (std::size_t i = 0U; i < defects.size(); ++i) {
        if (i > 0U) {
          detail += ", ";
        }
        detail += defects[i];
      }
      detail += ']';
    }
    eval.criteria.push_back(PlayableRubricCriterion{
        .name = "visual_and_ui_integrity",
        .passed = eval.visual_and_ui_integrity_passed,
        .measured_value = static_cast<double>(visual_defects),
        .threshold_value = 0.0,
        .detail = detail,
    });
    if (!eval.visual_and_ui_integrity_passed) {
      eval.failure_reasons.push_back("visual_and_ui_integrity: " + detail);
    }
  }

  // Criterion 4: Clean multi-voice XMA/XMA2 audio (0 AUHAL dropouts / underruns).
  {
    const std::uint64_t underruns = report.telemetry.audio_underruns;
    eval.audio_zero_dropouts_passed = underruns <= config.max_audio_underruns;
    const std::string detail = "audio_underruns=" + std::to_string(underruns) + " (max " +
                               std::to_string(config.max_audio_underruns) + "), frames_rendered=" +
                               std::to_string(report.telemetry.audio_frames_rendered);
    eval.criteria.push_back(PlayableRubricCriterion{
        .name = "audio_zero_dropouts",
        .passed = eval.audio_zero_dropouts_passed,
        .measured_value = static_cast<double>(underruns),
        .threshold_value = static_cast<double>(config.max_audio_underruns),
        .detail = detail,
    });
    if (!eval.audio_zero_dropouts_passed) {
      eval.failure_reasons.push_back("audio_zero_dropouts: " + detail);
    }
  }

  // Criterion 5: <= 3.5 GiB peak RSS (3584.0 MiB) + optional steady-state RSS slope bound.
  {
    const bool peak_ok = report.perf.peak_rss_mib <= config.max_peak_rss_mib;
    bool slope_ok = true;
    if (config.max_rss_slope_mib_per_min.has_value() && report.perf.rss_steady_sample_count >= 2U) {
      slope_ok = report.perf.rss_slope_mib_per_min <= *config.max_rss_slope_mib_per_min;
    }
    eval.memory_rss_budget_passed = peak_ok && slope_ok;

    std::string detail = "peak_rss=" + fmt_double(report.perf.peak_rss_mib, 1) + " MiB (max " +
                         fmt_double(config.max_peak_rss_mib, 1) +
                         " MiB), slope=" + fmt_double(report.perf.rss_slope_mib_per_min, 2) +
                         " MiB/min";
    if (config.max_rss_slope_mib_per_min.has_value()) {
      detail += " (max " + fmt_double(*config.max_rss_slope_mib_per_min, 2) + " MiB/min)";
    }
    eval.criteria.push_back(PlayableRubricCriterion{
        .name = "memory_rss_budget",
        .passed = eval.memory_rss_budget_passed,
        .measured_value = report.perf.peak_rss_mib,
        .threshold_value = config.max_peak_rss_mib,
        .detail = detail,
    });
    if (!eval.memory_rss_budget_passed) {
      eval.failure_reasons.push_back("memory_rss_budget: " + detail);
    }
  }

  // Optional 15-minute certification soak floor (when min_soak_duration_ms > 0.0).
  eval.soak_duration_passed =
      (config.min_soak_duration_ms <= 0.0) || (report.elapsed_ms >= config.min_soak_duration_ms);
  if (!eval.soak_duration_passed) {
    eval.failure_reasons.push_back("soak_duration: elapsed=" + fmt_double(report.elapsed_ms, 1) +
                                   "ms < required=" + fmt_double(config.min_soak_duration_ms, 1) +
                                   "ms");
  }

  eval.criteria_passed =
      static_cast<std::uint32_t>(eval.target_fps_pacing_passed ? 1U : 0U) +
      static_cast<std::uint32_t>(eval.zero_crashes_and_ordinals_passed ? 1U : 0U) +
      static_cast<std::uint32_t>(eval.visual_and_ui_integrity_passed ? 1U : 0U) +
      static_cast<std::uint32_t>(eval.audio_zero_dropouts_passed ? 1U : 0U) +
      static_cast<std::uint32_t>(eval.memory_rss_budget_passed ? 1U : 0U);
  eval.playable = (eval.criteria_passed == eval.criteria_total) && eval.soak_duration_passed;

  std::ostringstream sum;
  sum << (eval.playable ? "PLAYABLE" : "NOT_PLAYABLE") << " (" << eval.criteria_passed << "/"
      << eval.criteria_total << " criteria"
      << (eval.soak_duration_passed ? "" : ", soak_duration=FAIL") << ")";
  if (!eval.failure_reasons.empty()) {
    sum << " | failed: " << eval.failure_reasons.front();
  }
  eval.summary = sum.str();
  return eval;
}

PlayableRubricEvaluation PlaytestHarness::EvaluatePlayableRubric(
    const PlaytestReport& report, const ReferenceSpec& reference_spec,
    double min_soak_duration_ms) {
  return EvaluatePlayableRubric(
      report, PlayableRubricConfig::FromReferenceSpec(reference_spec, min_soak_duration_ms));
}

std::filesystem::path PlaytestHarness::ResolveDiscSwapPath(
    std::string_view step_disc_path, const std::filesystem::path& title_path,
    const std::filesystem::path& disc2_path) {
  const std::string_view trimmed = TrimAscii(step_disc_path);
  if (trimmed.empty()) {
    return {};
  }
  constexpr std::string_view k_placeholder = "{DISC2}";
  if (EqualsIgnoreCaseAscii(trimmed, k_placeholder)) {
    return disc2_path;
  }
  for (std::size_t pos = 0U; pos + k_placeholder.size() <= trimmed.size(); ++pos) {
    if (EqualsIgnoreCaseAscii(trimmed.substr(pos, k_placeholder.size()), k_placeholder)) {
      if (disc2_path.empty()) {
        return {};
      }
      std::string expanded;
      expanded.reserve(trimmed.size() - k_placeholder.size() + disc2_path.string().size());
      expanded.append(trimmed.substr(0U, pos));
      expanded.append(disc2_path.string());
      expanded.append(trimmed.substr(pos + k_placeholder.size()));
      return {expanded};
    }
  }

  fs::path candidate(trimmed);
  if (candidate.is_absolute()) {
    return candidate;
  }

  const fs::path parent = SiblingBaseDirectory(title_path);
  if (!parent.empty()) {
    fs::path sibling = parent / candidate;
    std::error_code ec;
    if (fs::exists(sibling, ec) || !fs::exists(candidate, ec)) {
      return sibling;
    }
  }
  return candidate;
}

std::filesystem::path PlaytestHarness::ResolveReferenceCheckpointPngPath(
    std::string_view checkpoint_label, std::uint32_t active_title_id,
    const std::optional<ReferenceSpec>& reference_spec, const std::filesystem::path& golden_dir) {
  if (checkpoint_label.empty()) {
    return {};
  }
  const auto try_file = [](const fs::path& cand) -> fs::path {
    if (cand.empty()) {
      return {};
    }
    std::error_code ec;
    if (fs::is_regular_file(cand, ec)) {
      return cand;
    }
    return {};
  };

  const ReferenceCheckpoint* cp =
      reference_spec.has_value() ? reference_spec->FindCheckpoint(checkpoint_label) : nullptr;
  if (cp != nullptr && !cp->local_reference_png.empty()) {
    const fs::path rel(cp->local_reference_png);
    if (!golden_dir.empty()) {
      if (fs::path hit = try_file(golden_dir / rel); !hit.empty()) {
        return hit;
      }
      if (!rel.filename().empty()) {
        if (fs::path hit = try_file(golden_dir / rel.filename()); !hit.empty()) {
          return hit;
        }
      }
    }
    if (fs::path hit = try_file(rel); !hit.empty()) {
      return hit;
    }
    if (reference_spec.has_value() && !reference_spec->source_path.empty() && !rel.is_absolute()) {
      fs::path probe = reference_spec->source_path.parent_path();
      for (int depth = 0; depth < 6 && !probe.empty(); ++depth) {
        if (fs::path hit = try_file(probe / rel); !hit.empty()) {
          return hit;
        }
        const fs::path parent = probe.parent_path();
        if (parent == probe) {
          break;
        }
        probe = parent;
      }
    }
  }

  const std::string png_name = SanitizeFilenameToken(checkpoint_label) + ".png";
  if (cp != nullptr && !golden_dir.empty()) {
    if (fs::path hit = try_file(golden_dir / png_name); !hit.empty()) {
      return hit;
    }
  }

  const std::uint32_t eff_tid = (reference_spec.has_value() && reference_spec->title_id != 0U)
                                    ? reference_spec->title_id
                                    : active_title_id;
  if (eff_tid != 0U) {
    const fs::path canonical_rel = fs::path(".local-baselines") / "playtest" /
                                   TitleProfile::FormatTitleId(eff_tid) / "reference" / png_name;
    if (fs::path hit = try_file(canonical_rel); !hit.empty()) {
      return hit;
    }
    if (reference_spec.has_value() && !reference_spec->source_path.empty()) {
      fs::path probe = reference_spec->source_path.parent_path();
      for (int depth = 0; depth < 6 && !probe.empty(); ++depth) {
        if (fs::path hit = try_file(probe / canonical_rel); !hit.empty()) {
          return hit;
        }
        const fs::path parent = probe.parent_path();
        if (parent == probe) {
          break;
        }
        probe = parent;
      }
    }
  }

  return {};
}

std::string PlaytestHarness::SerializeReportJson(const PlaytestReport& report) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(4);
  os << "{\n"
     << R"(  "ok": )" << (report.ok ? "true" : "false") << ",\n"
     << R"(  "passed": )" << (report.passed ? "true" : "false") << ",\n"
     << R"(  "script_name": ")" << JsonEscape(report.script_name) << "\",\n"
     << R"(  "title_path": ")" << JsonEscape(report.title_path) << "\",\n"
     << R"(  "title_id": ")" << TitleProfile::FormatTitleId(report.title_id) << "\",\n"
     << R"(  "media_id": ")" << TitleProfile::FormatTitleId(report.media_id) << "\",\n"
     << R"(  "output_dir": ")" << JsonEscape(report.output_dir) << "\",\n"
     << R"(  "gputrace_path": ")" << JsonEscape(report.gputrace_path) << "\",\n"
     << R"(  "elapsed_ms": )" << std::setprecision(2) << report.elapsed_ms << ",\n"
     << R"(  "terminated_by_max_ms_cap": )" << (report.terminated_by_max_ms_cap ? "true" : "false")
     << ",\n"
     << R"(  "steps_total": )" << report.steps_total << ",\n"
     << R"(  "steps_skipped_by_cap": )" << report.steps_skipped_by_cap << ",\n"
     << R"(  "error_count": )" << report.error_count << ",\n"
     << R"(  "warning_count": )" << report.warning_count << ",\n"
     << R"(  "info_count": )" << report.info_count << ",\n"
     << R"(  "summary": ")" << JsonEscape(report.summary) << "\",\n"
     << "  \"boot\": {\n"
     << R"(    "ok": )" << (report.boot.ok ? "true" : "false") << ",\n"
     << R"(    "crashed": )" << (report.boot.crashed ? "true" : "false") << ",\n"
     << R"(    "package_format": ")" << JsonEscape(report.boot.package_format) << "\",\n"
     << R"(    "threads_created": )" << report.boot.threads_created << ",\n"
     << R"(    "max_concurrent_threads": )" << report.boot.max_concurrent_threads << ",\n"
     << R"(    "compiled_functions": )" << report.boot.compiled_functions << ",\n"
     << R"(    "hle_calls_total": )" << report.boot.hle_calls_total << ",\n"
     << R"(    "swaps": )" << report.boot.swaps << ",\n"
     << R"(    "vblanks": )" << report.boot.vblanks << ",\n"
     << R"(    "audio_frames": )" << report.boot.audio_frames << ",\n"
     << R"(    "stop_reason": ")" << JsonEscape(report.boot.stop_reason) << "\",\n"
     << R"(    "unimplemented_ordinals_unique": )" << report.boot.unimplemented_ordinals.size()
     << "\n"
     << "  },\n"
     << "  \"gpu\": {\n"
     << R"(    "backend": ")" << JsonEscape(report.gpu.backend_name) << "\",\n"
     << R"(    "draws_executed": )" << report.gpu.draws_executed << ",\n"
     << R"(    "resolves_executed": )" << report.gpu.resolves_executed << ",\n"
     << R"(    "swaps_committed": )" << report.gpu.swaps_committed << ",\n"
     << R"(    "tier_a_passes": )" << report.gpu.tier_a_passes << ",\n"
     << R"(    "tier_b_passes": )" << report.gpu.tier_b_passes << ",\n"
     << R"(    "tier_escalations": )" << report.gpu.tier_escalations << ",\n"
     << R"(    "memexport_draws": )" << report.gpu.memexport_draws << ",\n"
     << R"(    "pipeline_compiles": )" << report.gpu.pipeline_compiles << ",\n"
     << R"(    "shader_compiles": )" << report.gpu.shader_compiles << ",\n"
     << R"(    "texture_cache_resident_bytes": )" << report.gpu.texture_cache_resident_bytes
     << ",\n"
     << R"(    "texture_cache_resident_mib": )" << std::setprecision(2)
     << (static_cast<double>(report.gpu.texture_cache_resident_bytes) / (1024.0 * 1024.0)) << ",\n"
     << R"(    "texture_cache_entries": )" << report.gpu.texture_cache_entries << ",\n"
     << R"(    "texture_cache_hits": )" << report.gpu.texture_cache_hits << ",\n"
     << R"(    "texture_cache_misses": )" << report.gpu.texture_cache_misses << ",\n"
     << R"(    "texture_cache_lru_evictions": )" << report.gpu.texture_cache_lru_evictions << ",\n"
     << R"(    "texture_staging_bytes": )" << report.gpu.texture_staging_bytes << ",\n"
     << R"(    "texture_staging_trims": )" << report.gpu.texture_staging_trims << ",\n"
     << R"(    "edram_private_resident_bytes": )" << report.gpu.edram_private_resident_bytes
     << ",\n"
     << R"(    "edram_private_resident_mib": )"
     << (static_cast<double>(report.gpu.edram_private_resident_bytes) / (1024.0 * 1024.0)) << ",\n"
     << R"(    "edram_surface_evictions": )" << report.gpu.edram_surface_evictions << ",\n"
     << R"(    "edram_staging_bytes": )" << report.gpu.edram_staging_bytes << ",\n"
     << R"(    "edram_staging_trims": )" << report.gpu.edram_staging_trims << ",\n"
     << R"(    "shader_archive_loaded": )" << (report.gpu.shader_archive_loaded ? "true" : "false")
     << ",\n"
     << R"(    "shader_archive_binary_hits": )" << report.gpu.shader_archive_binary_hits << ",\n"
     << R"(    "pipeline_hitches_gt_100ms": )" << report.gpu.pipeline_hitches_gt_100ms << ",\n"
     << R"(    "pipeline_max_get_or_create_ms": )" << std::setprecision(3)
     << report.gpu.pipeline_max_get_or_create_ms << ",\n"
     << R"(    "async_specializations_completed": )" << report.gpu.async_specializations_completed
     << "\n"
     << "  },\n"
     << "  \"audio\": {\n"
     << R"(    "latency_ms": )" << std::setprecision(3) << report.telemetry.audio_latency_ms
     << ",\n"
     << R"(    "underruns": )" << report.telemetry.audio_underruns << ",\n"
     << R"(    "overruns": )" << report.telemetry.audio_overruns << ",\n"
     << R"(    "frames_rendered": )" << report.telemetry.audio_frames_rendered << ",\n"
     << R"(    "xma_contexts_active": )" << report.telemetry.xma_contexts_active << "\n"
     << "  },\n"
     << "  \"perf\": {\n"
     << R"(    "sample_count": )" << report.perf.sample_count << ",\n"
     << R"(    "avg_ms": )" << std::setprecision(3) << report.perf.avg_ms << ",\n"
     << R"(    "p50_ms": )" << report.perf.p50_ms << ",\n"
     << R"(    "p95_ms": )" << report.perf.p95_ms << ",\n"
     << R"(    "p99_ms": )" << report.perf.p99_ms << ",\n"
     << R"(    "max_ms": )" << report.perf.max_ms << ",\n"
     << R"(    "avg_fps": )" << std::setprecision(2) << report.perf.avg_fps << ",\n"
     << R"(    "stutters_gt_16_7ms": )" << report.perf.stutters_gt_16_7ms << ",\n"
     << R"(    "stutters_gt_33_3ms": )" << report.perf.stutters_gt_33_3ms << ",\n"
     << R"(    "hitches_gt_100ms": )" << report.perf.hitches_gt_100ms << ",\n"
     << R"(    "cold_boot_hitches_gt_100ms": )" << report.perf.cold_boot_hitches_gt_100ms << ",\n"
     << R"(    "steady_state_hitches_gt_100ms": )" << report.perf.steady_state_hitches_gt_100ms
     << ",\n"
     << R"(    "warmup_sample_count": )" << report.perf.warmup_sample_count << ",\n"
     << R"(    "steady_state_sample_count": )" << report.perf.steady_state_sample_count << ",\n"
     << R"(    "warmup_cutoff_ms": )" << std::setprecision(2) << report.perf.warmup_cutoff_ms
     << ",\n"
     << R"(    "steady_state_p99_ms": )" << std::setprecision(3) << report.perf.steady_state_p99_ms
     << ",\n"
     << R"(    "steady_state_max_ms": )" << report.perf.steady_state_max_ms << ",\n"
     << R"(    "rss_start_mib": )" << std::setprecision(2) << report.perf.rss_start_mib << ",\n"
     << R"(    "rss_end_mib": )" << report.perf.rss_end_mib << ",\n"
     << R"(    "peak_rss_mib": )" << report.perf.peak_rss_mib << ",\n"
     << R"(    "final_rss_mib": )" << report.perf.final_rss_mib << ",\n"
     << R"(    "rss_slope_mib_per_min": )" << std::setprecision(4)
     << report.perf.rss_slope_mib_per_min << ",\n"
     << R"(    "rss_warmup_cutoff_ms": )" << std::setprecision(2)
     << report.perf.rss_warmup_cutoff_ms << ",\n"
     << R"(    "rss_sample_count": )" << report.perf.rss_sample_count << ",\n"
     << R"(    "rss_steady_sample_count": )" << report.perf.rss_steady_sample_count << "\n"
     << "  },\n"
     << "  \"steps\": [\n";

  for (std::size_t i = 0U; i < report.steps.size(); ++i) {
    const auto& s = report.steps[i];
    os << "    {\n"
       << R"(      "step_index": )" << s.step_index << ",\n"
       << R"(      "action": ")" << ToString(s.action) << "\",\n"
       << R"(      "label": ")" << JsonEscape(s.label) << "\",\n"
       << R"(      "passed": )" << (s.passed ? "true" : "false") << ",\n"
       << R"(      "started_ms": )" << std::setprecision(2) << s.started_ms << ",\n"
       << R"(      "duration_ms": )" << s.duration_ms << ",\n"
       << R"(      "swaps_at_start": )" << s.swaps_at_start << ",\n"
       << R"(      "swaps_at_end": )" << s.swaps_at_end << ",\n"
       << R"(      "detail": ")" << JsonEscape(s.detail) << "\"\n"
       << "    }" << ((i + 1U < report.steps.size()) ? "," : "") << "\n";
  }

  os << "  ],\n"
     << "  \"frames\": [\n";
  for (std::size_t i = 0U; i < report.frames.size(); ++i) {
    const auto& f = report.frames[i];
    const auto& m = f.metrics;
    os << "    {\n"
       << R"(      "capture_index": )" << f.capture_index << ",\n"
       << R"(      "swap_count": )" << f.swap_count << ",\n"
       << R"(      "step_index": )" << f.step_index << ",\n"
       << R"(      "label": ")" << JsonEscape(f.label) << "\",\n"
       << R"(      "source": ")" << JsonEscape(f.source) << "\",\n"
       << R"(      "screenshot_path": ")" << JsonEscape(f.screenshot_path) << "\",\n"
       << R"(      "diff_path": ")" << JsonEscape(f.diff_path) << "\",\n"
       << R"(      "timestamp_ms": )" << std::setprecision(2) << f.timestamp_ms << ",\n"
       << "      \"metrics\": {\n"
       << R"(        "width": )" << m.width << ",\n"
       << R"(        "height": )" << m.height << ",\n"
       << R"(        "non_black_ratio": )" << std::setprecision(5) << m.non_black_ratio << ",\n"
       << R"(        "mean_luma": )" << m.mean_luma << ",\n"
       << R"(        "luma_stddev": )" << m.luma_stddev << ",\n"
       << R"(        "dominant_color_ratio": )" << m.dominant_color_ratio << ",\n"
       << R"(        "unique_quantized_colors": )" << m.unique_quantized_colors << ",\n"
       << R"(        "unique_colors_5bit": )" << m.unique_colors_5bit << ",\n"
       << R"(        "r_mean": )" << std::setprecision(3) << m.r_mean << ",\n"
       << R"(        "g_mean": )" << m.g_mean << ",\n"
       << R"(        "b_mean": )" << m.b_mean << ",\n"
       << R"(        "a_mean": )" << m.a_mean << ",\n"
       << R"(        "r_max": )" << static_cast<std::uint32_t>(m.r_max) << ",\n"
       << R"(        "g_max": )" << static_cast<std::uint32_t>(m.g_max) << ",\n"
       << R"(        "b_max": )" << static_cast<std::uint32_t>(m.b_max) << ",\n"
       << R"(        "a_max": )" << static_cast<std::uint32_t>(m.a_max) << ",\n"
       << R"(        "edge_energy": )" << std::setprecision(5) << m.edge_energy << ",\n"
       << R"(        "magenta_missing_shader_ratio": )" << m.magenta_missing_shader_ratio << ",\n"
       << R"(        "tile_seam_score": )" << m.tile_seam_score << ",\n"
       << R"(        "geometry_explosion_flat_span_ratio": )"
       << m.geometry_explosion_flat_span_ratio << ",\n"
       << R"(        "mean_saturation": )" << std::setprecision(5) << m.mean_saturation << ",\n"
       << R"(        "dominant_channel": ")" << JsonEscape(m.dominant_channel) << "\",\n"
       << R"(        "channel_dominance_ratio": )" << std::setprecision(4)
       << m.channel_dominance_ratio << ",\n"
       << R"(        "luma_centroid_norm": [)" << m.luma_centroid_norm[0] << ", "
       << m.luma_centroid_norm[1] << "],\n"
       << R"(        "edge_centroid_norm": [)" << m.edge_centroid_norm[0] << ", "
       << m.edge_centroid_norm[1] << "],\n"
       << R"(        "active_bbox_norm": [)" << m.active_bbox_norm[0] << ", "
       << m.active_bbox_norm[1] << ", " << m.active_bbox_norm[2] << ", " << m.active_bbox_norm[3]
       << "],\n"
       << R"(        "border_clip_ratios": [)" << m.border_clip_ratios[0] << ", "
       << m.border_clip_ratios[1] << ", " << m.border_clip_ratios[2] << ", "
       << m.border_clip_ratios[3] << "],\n"
       << R"(        "horizontal_asymmetry": )" << std::setprecision(5) << m.horizontal_asymmetry
       << ",\n"
       << R"(        "flat_occlusion_band_ratio": )" << m.flat_occlusion_band_ratio << ",\n"
       << R"(        "max_abrupt_edge_run_ratio": )" << m.max_abrupt_edge_run_ratio << ",\n"
       << R"(        "flat_occlusion_band_orientation": ")"
       << JsonEscape(m.flat_occlusion_band_orientation) << "\",\n"
       << R"(        "flat_occlusion_band_bounds_norm": [)" << std::setprecision(4)
       << m.flat_occlusion_band_bounds_norm[0] << ", " << m.flat_occlusion_band_bounds_norm[1]
       << ", " << m.flat_occlusion_band_bounds_norm[2] << ", "
       << m.flat_occlusion_band_bounds_norm[3] << "],\n"
       << std::setprecision(5) << R"(        "has_prev_comparison": )"
       << (m.has_prev_comparison ? "true" : "false") << ",\n"
       << R"(        "frame_diff_mad": )" << m.frame_diff_mad << ",\n"
       << R"(        "consecutive_ssim": )" << m.consecutive_ssim << ",\n"
       << R"(        "luma_delta_from_prev": )" << m.luma_delta_from_prev << ",\n"
       << R"(        "has_golden_comparison": )" << (m.has_golden_comparison ? "true" : "false")
       << ",\n"
       << R"(        "golden_file": ")" << JsonEscape(m.golden_file) << "\",\n"
       << R"(        "golden_ssim": )" << m.golden_ssim << ",\n"
       << R"(        "golden_psnr_db": )" << std::setprecision(2) << m.golden_psnr_db << ",\n"
       << R"(        "ref_color_hist_distance": )" << std::setprecision(5)
       << m.ref_color_hist_distance << ",\n"
       << R"(        "ref_structural_ssim": )" << m.ref_structural_ssim << ",\n"
       << R"(        "max_abs_channel_error": )"
       << static_cast<std::uint32_t>(m.max_abs_channel_error) << ",\n"
       << R"(        "mismatched_pixel_ratio": )" << std::setprecision(5)
       << m.mismatched_pixel_ratio << "\n"
       << "      }\n"
       << "    }" << ((i + 1U < report.frames.size()) ? "," : "") << "\n";
  }

  os << "  ],\n"
     << "  \"issues\": [\n";
  for (std::size_t i = 0U; i < report.issues.size(); ++i) {
    const auto& iss = report.issues[i];
    os << "    {\n"
       << R"(      "severity": ")" << ToString(iss.severity) << "\",\n"
       << R"(      "category": ")" << ToString(iss.category) << "\",\n"
       << R"(      "code": ")" << ToString(iss.category) << "\",\n"
       << R"(      "step_index": )" << iss.step_index << ",\n"
       << R"(      "frame_index": )" << iss.frame_index << ",\n"
       << R"(      "screenshot_path": ")" << JsonEscape(iss.screenshot_path) << "\",\n"
       << R"(      "diff_path": ")" << JsonEscape(iss.diff_path) << "\",\n"
       << R"(      "metric_value": )" << std::setprecision(5) << iss.metric_value << ",\n"
       << R"(      "threshold": )" << iss.threshold << ",\n"
       << R"(      "diagnosis": ")" << JsonEscape(iss.diagnosis) << "\",\n"
       << R"(      "suggested_subsystem": ")" << JsonEscape(iss.suggested_subsystem) << "\"\n"
       << "    }" << ((i + 1U < report.issues.size()) ? "," : "") << "\n";
  }
  os << "  ],\n"
     << "  \"diagnostics\": {\n"
     << R"(    "compatibility_tier": ")" << ToString(report.diagnostics.compatibility_tier)
     << "\",\n"
     << R"(    "hle_calls_total": )" << report.diagnostics.hle_calls_total << ",\n"
     << R"(    "unimplemented_ordinals_hit": )" << report.diagnostics.unimplemented_ordinals_hit
     << ",\n"
     << R"(    "disc_swap_generation": )" << report.diagnostics.disc_swap_generation << ",\n"
     << R"(    "active_thread_count": )" << report.diagnostics.active_thread_count << ",\n"
     << R"(    "stalled": )" << (report.diagnostics.stalled ? "true" : "false") << ",\n"
     << R"(    "stall_swap": )" << report.diagnostics.stall_swap << ",\n"
     << R"(    "stall_since_ms": )" << std::setprecision(2) << report.diagnostics.stall_since_ms
     << ",\n"
     << "    \"unimplemented_ordinals\": [\n";

  {
    std::vector<UnimplementedOrdinalStat> sorted_unimpl = report.boot.unimplemented_ordinals;
    std::ranges::sort(sorted_unimpl,
                      [](const UnimplementedOrdinalStat& a, const UnimplementedOrdinalStat& b) {
                        if (a.hit_count != b.hit_count) {
                          return a.hit_count > b.hit_count;
                        }
                        if (a.library != b.library) {
                          return a.library < b.library;
                        }
                        return a.ordinal < b.ordinal;
                      });
    const std::size_t shown = std::min<std::size_t>(sorted_unimpl.size(), 10U);
    for (std::size_t i = 0U; i < shown; ++i) {
      const auto& u = sorted_unimpl[i];
      os << "      {\n"
         << R"(        "library": ")" << JsonEscape(u.library) << "\",\n"
         << R"(        "ordinal": )" << u.ordinal << ",\n"
         << R"(        "name": ")" << JsonEscape(u.name) << "\",\n"
         << R"(        "calls": )" << u.hit_count << "\n"
         << "      }" << ((i + 1U < shown) ? "," : "") << "\n";
    }
  }

  os << "    ],\n"
     << "    \"active_threads\": [\n";
  for (std::size_t i = 0U; i < report.diagnostics.active_threads.size(); ++i) {
    const auto& th = report.diagnostics.active_threads[i];
    os << "      {\n"
       << R"(        "thread_id": )" << th.thread_id << ",\n"
       << R"(        "name": ")" << JsonEscape(th.name) << "\",\n"
       << R"(        "state": ")" << JsonEscape(th.state) << "\",\n"
       << R"(        "start_address": ")" << FormatHex32(th.start_address) << "\",\n"
       << R"(        "last_pc": ")" << FormatHex32(th.last_pc) << "\"\n"
       << "      }" << ((i + 1U < report.diagnostics.active_threads.size()) ? "," : "") << "\n";
  }

  os << "    ],\n"
     << "    \"swap_timeline\": [\n";
  for (std::size_t i = 0U; i < report.diagnostics.swap_timeline.size(); ++i) {
    const auto& pt = report.diagnostics.swap_timeline[i];
    os << "      {\n"
       << R"(        "step_index": )" << pt.step_index << ",\n"
       << R"(        "step_label": ")" << JsonEscape(pt.step_label) << "\",\n"
       << R"(        "elapsed_ms": )" << std::setprecision(2) << pt.elapsed_ms << ",\n"
       << R"(        "swaps": )" << pt.swaps << ",\n"
       << R"(        "draws": )" << pt.draws << ",\n"
       << R"(        "resolves": )" << pt.resolves << ",\n"
       << R"(        "tier_a": )" << pt.tier_a << ",\n"
       << R"(        "tier_b": )" << pt.tier_b << "\n"
       << "      }" << ((i + 1U < report.diagnostics.swap_timeline.size()) ? "," : "") << "\n";
  }
  os << "    ]\n"
     << "  }";

  if (report.playable_rubric.has_value()) {
    const PlayableRubricEvaluation& pr = *report.playable_rubric;
    os << ",\n"
       << "  \"playable_rubric\": {\n"
       << R"(    "playable": )" << (pr.playable ? "true" : "false") << ",\n"
       << R"(    "criteria_passed": )" << pr.criteria_passed << ",\n"
       << R"(    "criteria_total": )" << pr.criteria_total << ",\n"
       << R"(    "target_fps_pacing_passed": )" << (pr.target_fps_pacing_passed ? "true" : "false")
       << ",\n"
       << R"(    "zero_crashes_and_ordinals_passed": )"
       << (pr.zero_crashes_and_ordinals_passed ? "true" : "false") << ",\n"
       << R"(    "visual_and_ui_integrity_passed": )"
       << (pr.visual_and_ui_integrity_passed ? "true" : "false") << ",\n"
       << R"(    "audio_zero_dropouts_passed": )"
       << (pr.audio_zero_dropouts_passed ? "true" : "false") << ",\n"
       << R"(    "memory_rss_budget_passed": )" << (pr.memory_rss_budget_passed ? "true" : "false")
       << ",\n"
       << R"(    "soak_duration_passed": )" << (pr.soak_duration_passed ? "true" : "false") << ",\n"
       << R"(    "effective_target_fps": )" << std::setprecision(2) << pr.effective_target_fps
       << ",\n"
       << R"(    "effective_min_fps": )" << pr.effective_min_fps << ",\n"
       << R"(    "effective_max_p50_ms": )" << pr.effective_max_p50_ms << ",\n"
       << R"(    "summary": ")" << JsonEscape(pr.summary) << "\",\n"
       << "    \"criteria\": [\n";
    for (std::size_t i = 0U; i < pr.criteria.size(); ++i) {
      const auto& c = pr.criteria[i];
      os << "      {\n"
         << R"(        "name": ")" << JsonEscape(c.name) << "\",\n"
         << R"(        "passed": )" << (c.passed ? "true" : "false") << ",\n"
         << R"(        "measured_value": )" << std::setprecision(4) << c.measured_value << ",\n"
         << R"(        "threshold_value": )" << c.threshold_value << ",\n"
         << R"(        "detail": ")" << JsonEscape(c.detail) << "\"\n"
         << "      }" << ((i + 1U < pr.criteria.size()) ? "," : "") << "\n";
    }
    os << "    ],\n"
       << "    \"failure_reasons\": [";
    for (std::size_t i = 0U; i < pr.failure_reasons.size(); ++i) {
      if (i > 0U) {
        os << ", ";
      }
      os << "\"" << JsonEscape(pr.failure_reasons[i]) << "\"";
    }
    os << "]\n"
       << "  }";
  }

  if (report.ab_tier_comparison.has_value() && report.ab_tier_comparison->enabled) {
    const AbTierComparisonSummary& ab = *report.ab_tier_comparison;
    os << ",\n"
       << "  \"ab_tier_comparison\": {\n"
       << R"(    "enabled": true,)" << "\n"
       << R"(    "ok": )" << (ab.ok ? "true" : "false") << ",\n"
       << R"(    "all_frames_match": )" << (ab.all_frames_match ? "true" : "false") << ",\n"
       << R"(    "auto_output_dir": ")" << JsonEscape(ab.auto_output_dir) << "\",\n"
       << R"(    "tier_a_output_dir": ")" << JsonEscape(ab.tier_a_output_dir) << "\",\n"
       << R"(    "auto_report_json": ")" << JsonEscape(ab.auto_report_json_path) << "\",\n"
       << R"(    "tier_a_report_json": ")" << JsonEscape(ab.tier_a_report_json_path) << "\",\n"
       << R"(    "auto_swaps": )" << ab.auto_swaps << ",\n"
       << R"(    "tier_a_swaps": )" << ab.tier_a_swaps << ",\n"
       << R"(    "auto_tier_a_passes": )" << ab.auto_tier_a_passes << ",\n"
       << R"(    "auto_tier_b_passes": )" << ab.auto_tier_b_passes << ",\n"
       << R"(    "tier_a_mode_tier_a_passes": )" << ab.tier_a_mode_tier_a_passes << ",\n"
       << R"(    "tier_a_mode_tier_b_passes": )" << ab.tier_a_mode_tier_b_passes << ",\n"
       << R"(    "compared_frames": )" << ab.compared_frames << ",\n"
       << R"(    "divergent_frames": )" << ab.divergent_frames << ",\n"
       << R"(    "min_ssim": )" << std::setprecision(5) << ab.min_ssim << ",\n"
       << R"(    "mean_ssim": )" << ab.mean_ssim << ",\n"
       << R"(    "mean_abs_diff": )" << std::setprecision(3) << ab.mean_abs_diff << ",\n"
       << R"(    "max_abs_diff": )" << static_cast<std::uint32_t>(ab.max_abs_diff) << ",\n"
       << R"(    "white_or_black_divergence": )"
       << (ab.white_or_black_divergence ? "true" : "false") << ",\n"
       << R"(    "suspected_locus": ")" << JsonEscape(ab.suspected_locus) << "\",\n"
       << R"(    "summary_line": ")" << JsonEscape(ab.summary_line) << "\",\n"
       << "    \"frames\": [\n";
    for (std::size_t i = 0U; i < ab.frames.size(); ++i) {
      const auto& fc = ab.frames[i];
      os << "      {\n"
         << R"(        "frame_index": )" << fc.frame_index << ",\n"
         << R"(        "label": ")" << JsonEscape(fc.label) << "\",\n"
         << R"(        "ok": )" << (fc.ok ? "true" : "false") << ",\n"
         << R"(        "matches": )" << (fc.matches ? "true" : "false") << ",\n"
         << R"(        "ssim": )" << std::setprecision(5) << fc.ssim << ",\n"
         << R"(        "structural_ssim": )" << fc.structural_ssim << ",\n"
         << R"(        "psnr_db": )" << std::setprecision(2) << fc.psnr_db << ",\n"
         << R"(        "color_hist_distance": )" << std::setprecision(5) << fc.color_hist_distance
         << ",\n"
         << R"(        "mean_abs_diff": )" << std::setprecision(3) << fc.mean_abs_diff << ",\n"
         << R"(        "max_abs_diff": )" << static_cast<std::uint32_t>(fc.max_abs_diff) << ",\n"
         << R"(        "mismatched_pixel_ratio": )" << std::setprecision(5)
         << fc.mismatched_pixel_ratio << ",\n"
         << R"(        "auto_non_black_ratio": )" << fc.auto_non_black_ratio << ",\n"
         << R"(        "tier_a_non_black_ratio": )" << fc.tier_a_non_black_ratio << ",\n"
         << R"(        "auto_mean_luma": )" << fc.auto_mean_luma << ",\n"
         << R"(        "tier_a_mean_luma": )" << fc.tier_a_mean_luma << ",\n"
         << R"(        "white_or_black_divergence": )"
         << (fc.white_or_black_divergence ? "true" : "false") << ",\n"
         << R"(        "auto_screenshot_path": ")" << JsonEscape(fc.auto_screenshot_path) << "\",\n"
         << R"(        "tier_a_screenshot_path": ")" << JsonEscape(fc.tier_a_screenshot_path)
         << "\",\n"
         << R"(        "diff_heatmap_path": ")" << JsonEscape(fc.diff_heatmap_path) << "\",\n"
         << R"(        "diagnosis": ")" << JsonEscape(fc.diagnosis) << "\"\n"
         << "      }" << ((i + 1U < ab.frames.size()) ? "," : "") << "\n";
    }
    os << "    ]\n"
       << "  }";
  }

  os << "\n}\n";
  return os.str();
}

bool PlaytestHarness::WriteReportJson(const PlaytestReport& report,
                                      const std::filesystem::path& path) {
  std::error_code ec;
  if (path.has_parent_path()) {
    fs::create_directories(path.parent_path(), ec);
    if (ec) {
      return false;
    }
  }
  std::ofstream out(path, std::ios::out | std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    return false;
  }
  const std::string json = SerializeReportJson(report);
  out.write(json.data(), static_cast<std::streamsize>(json.size()));
  return out.good();
}

// ============================================================================
// P2-1 / Sprint #10: 10-Suite Clean-Room Hardware Micro-Test ROM & Golden Verifier
// ============================================================================

namespace {

constexpr std::array<std::string_view, 10U> k_canonical_hw_golden_suites = {
    "hw_vmx128_d3d_pack",     "hw_ppc_llsc_mem",        "hw_xenos_edram_alias",
    "hw_xenos_msaa_centroid", "hw_xenos_alu_cube_kill", "hw_xenos_memexport_tess",
    "hw_xma2_loop_straddle",  "hw_xenos_tess_patches",  "hw_xenos_cube_array_resolve",
    "hw_krnl_dll_tls_seh",
};

[[nodiscard]] std::uint32_t ComputeBigEndianWordsCrc32(
    std::span<const std::uint32_t> words) noexcept {
  std::uint32_t crc = 0xFFFFFFFFU;
  for (const std::uint32_t w : words) {
    const std::array<std::uint8_t, 4U> be = {
        static_cast<std::uint8_t>((w >> 24U) & 0xFFU),
        static_cast<std::uint8_t>((w >> 16U) & 0xFFU),
        static_cast<std::uint8_t>((w >> 8U) & 0xFFU),
        static_cast<std::uint8_t>(w & 0xFFU),
    };
    crc = UpdateCrc32(crc, be);
  }
  return crc ^ 0xFFFFFFFFU;
}

[[nodiscard]] bool ParseU32Node(const toml::node& node, std::uint32_t* out_val) noexcept {
  if (const auto* iv = node.as_integer()) {
    const std::int64_t raw = iv->get();
    constexpr std::int64_t k_max_u32 = 0xFFFFFFFFLL;
    if (raw < 0 || raw > k_max_u32) {
      return false;
    }
    *out_val = static_cast<std::uint32_t>(raw);
    return true;
  }
  if (const auto* sv = node.as_string()) {
    const std::string& s = sv->get();
    if (s.empty()) {
      return false;
    }
    char* end_ptr = nullptr;
    const unsigned long parsed = std::strtoul(s.c_str(), &end_ptr, 0);
    if (end_ptr == s.c_str() || *end_ptr != '\0' || parsed > 0xFFFFFFFFUL) {
      return false;
    }
    *out_val = static_cast<std::uint32_t>(parsed);
    return true;
  }
  return false;
}

[[nodiscard]] bool ParseRequiredU32(const toml::table& tbl, std::string_view key,
                                    std::uint32_t* out_val, std::string* err) {
  const toml::node* n = tbl.get(key);
  if (n == nullptr || !ParseU32Node(*n, out_val)) {
    *err = "Missing or invalid uint32 key '" + std::string(key) + "'";
    return false;
  }
  return true;
}

[[nodiscard]] bool ParseRequiredU32Array(const toml::table& tbl, std::string_view key,
                                         std::vector<std::uint32_t>* out_words, std::string* err) {
  const auto* arr = tbl[key].as_array();
  if (arr == nullptr || arr->empty()) {
    *err = "Missing or empty uint32 array '" + std::string(key) + "'";
    return false;
  }
  out_words->clear();
  out_words->reserve(arr->size());
  for (std::size_t i = 0U; i < arr->size(); ++i) {
    std::uint32_t v = 0U;
    if (!ParseU32Node((*arr)[i], &v)) {
      *err = "Invalid uint32 element at " + std::string(key) + "[" + std::to_string(i) + "]";
      return false;
    }
    out_words->push_back(v);
  }
  return true;
}

// ----------------------------------------------------------------------------
// Suite 1: hw_vmx128_d3d_pack (Tier-1 JIT + Tier-2 .xlaot AOT Parity)
// ----------------------------------------------------------------------------
[[nodiscard]] bool RunSuiteVmx128D3dPack(const toml::table& manifest,
                                         HwGoldenSuiteResult* suite_res,
                                         std::vector<std::uint32_t>* out_words, std::string* err) {
  std::uint32_t code_base_va = 0U;
  std::uint32_t input_base_va = 0U;
  std::uint32_t output_base_va = 0U;
  std::vector<std::uint32_t> rom_words;
  std::vector<std::uint32_t> input_words;
  if (!ParseRequiredU32(manifest, "code_base_va", &code_base_va, err) ||
      !ParseRequiredU32(manifest, "input_base_va", &input_base_va, err) ||
      !ParseRequiredU32(manifest, "output_base_va", &output_base_va, err) ||
      !ParseRequiredU32Array(manifest, "ppc_rom_words", &rom_words, err) ||
      !ParseRequiredU32Array(manifest, "input_words", &input_words, err)) {
    return false;
  }

  memory::Memory mem;
  if (!mem.Initialize(memory::MemoryConfig{.protect_zero = true})) {
    *err = "Failed to initialize 512 MiB UMA Memory";
    return false;
  }
  if (!mem.AllocateAt(0x82000000U, 0x00200000U, memory::PageAccess::kExecuteReadWrite)) {
    *err = "Failed to allocate guest code/data region [0x82000000, +2 MiB)";
    return false;
  }

  for (std::size_t i = 0U; i < rom_words.size(); ++i) {
    mem.Write<std::uint32_t>(code_base_va + static_cast<std::uint32_t>(i * 4U), rom_words[i]);
  }
  for (std::size_t i = 0U; i < input_words.size(); ++i) {
    mem.Write<std::uint32_t>(input_base_va + static_cast<std::uint32_t>(i * 4U), input_words[i]);
  }

  constexpr std::uint32_t k_ushort2_pc = 0x82010000U;
  const auto build_ushort2_hir = [](cpu::hir::HIRBuilder& ub) {
    auto* v_in = ub.LoadContext(static_cast<std::uint32_t>(cpu::ppc::OffsetOfVr(1U)),
                                cpu::hir::TypeName::kVec128);
    auto* v_pack_in = ub.LoadContext(static_cast<std::uint32_t>(cpu::ppc::OffsetOfVr(4U)),
                                     cpu::hir::TypeName::kVec128);
    auto* v_unpacked = ub.VecUnpack(v_in, cpu::hir::PackType::kUShort2);
    ub.StoreContext(static_cast<std::uint32_t>(cpu::ppc::OffsetOfVr(2U)), v_unpacked);
    auto* packed_rt = ub.VecPack(v_pack_in, ub.LoadZero(cpu::hir::TypeName::kVec128),
                                 cpu::hir::PackType::kUShort2);
    ub.StoreContext(static_cast<std::uint32_t>(cpu::ppc::OffsetOfVr(3U)), packed_rt);
    ub.Return();
    ub.Finalize();
  };

  const auto run_vmx_workload = [&](cpu::a64::A64Backend& exec_backend, std::string_view tier_name,
                                    std::vector<std::uint32_t>* dst_words) -> bool {
    mem.ZeroGuest(output_base_va, 64U * sizeof(std::uint32_t));
    cpu::ppc::PPCContext ctx{};
    ctx.r[3] = input_base_va;
    ctx.r[4] = output_base_va;
    ctx.r[5] = 0x0000000100000000ULL;
    ctx.r[6] = 1ULL;
    ctx.r[7] = 0x7FFFFFFFULL;
    ctx.r[8] = 1ULL;
    if (!exec_backend.Execute(&ctx, code_base_va)) {
      *err = std::string(tier_name) + " Execute failed on hw_vmx128_d3d_pack ROM";
      return false;
    }

    cpu::ppc::PPCContext uctx{};
    uctx.v[1].u32[3] = 0xABCD1234U;
    uctx.v[4].u32[0] = 0x4040ABCDU;
    uctx.v[4].u32[1] = 0x40401234U;
    if (!exec_backend.Execute(&uctx, k_ushort2_pc)) {
      *err = std::string(tier_name) + " Execute failed on PackType::kUShort2 probe";
      return false;
    }
    if (uctx.v[2].u32[2] != 0x00000000U || uctx.v[2].u32[3] != 0x3F800000U ||
        uctx.v[3].u32[3] != 0xABCD1234U) {
      *err = std::string(tier_name) + " PackType::kUShort2 Z/W or round-trip mismatch";
      return false;
    }
    mem.Write<std::uint32_t>(output_base_va + 62U * 4U, uctx.v[2].u32[0]);
    mem.Write<std::uint32_t>(output_base_va + 63U * 4U, uctx.v[2].u32[1]);

    dst_words->resize(64U);
    for (std::uint32_t i = 0U; i < 64U; ++i) {
      (*dst_words)[i] = mem.Read<std::uint32_t>(output_base_va + i * 4U);
    }

    std::array<std::uint8_t, 64U * sizeof(std::uint32_t)> raw_guest{};
    mem.CopyFromGuest(raw_guest.data(), output_base_va, raw_guest.size());
    if (ComputeCrc32(raw_guest) != ComputeBigEndianWordsCrc32(*dst_words)) {
      *err = std::string(tier_name) + " guest RAM big-endian layout mismatch at 0x82100000";
      return false;
    }
    return true;
  };

  // --- Tier-1 Baseline JIT Execution ---
  {
    cpu::a64::A64Backend backend;
    cpu::a64::A64BackendConfig cfg{};
    cfg.code_cache_size = 8ULL * 1024ULL * 1024ULL;
    if (!backend.Initialize(&mem, cfg)) {
      *err = "Failed to initialize Tier-1 A64Backend MAP_JIT";
      return false;
    }

    cpu::hir::HIRBuilder builder;
    cpu::ppc::PpcFrontendOptions fe_opts{};
    fe_opts.optimize = true;
    fe_opts.validate_hir = true;
    const auto tr = cpu::ppc::PpcFrontend::TranslateFunction(
        mem, code_base_va, code_base_va + static_cast<std::uint32_t>(rom_words.size() * 4U),
        builder, fe_opts);
    if (!tr.ok) {
      *err = "PpcFrontend::TranslateFunction failed: " + tr.error;
      return false;
    }
    const auto comp = backend.CompileHIR(builder.Module(), code_base_va, "hw_vmx128_d3d_pack.rom");
    if (!comp.ok) {
      *err = "A64Backend::CompileHIR failed: " + comp.error;
      return false;
    }

    cpu::hir::HIRBuilder ub;
    build_ushort2_hir(ub);
    if (!backend.CompileHIR(ub.Module(), k_ushort2_pc, "ushort2_probe").ok) {
      *err = "Failed to compile PackType::kUShort2 Tier-1 A64 probe";
      return false;
    }

    if (!run_vmx_workload(backend, "Tier-1 JIT", out_words)) {
      return false;
    }
    if (!backend.code_cache().AuditAllCommittedCode().IsClean()) {
      *err = "Tier-1 A64CodeCache::AuditAllCommittedCode detected forbidden ARM64 instructions";
      return false;
    }
  }

  // --- Tier-2 Optimizing .xlaot AOT Parity Execution ---
  if (suite_res != nullptr) {
    suite_res->tier2_aot_parity_checked = true;
    suite_res->tier2_aot_parity_passed = false;
  }
  {
    cpu::a64::A64Backend aot_backend;
    cpu::a64::A64BackendConfig aot_cfg{};
    aot_cfg.code_cache_size = 8ULL * 1024ULL * 1024ULL;
    aot_cfg.install_exception_handler = false;
    if (!aot_backend.Initialize(&mem, aot_cfg)) {
      *err = "Failed to initialize Tier-2 AOT A64Backend";
      return false;
    }

    cpu::aot::AotCompileOptions aot_opts{};
    aot_opts.validate_hir = true;
    aot_opts.guest_code_base = aot_backend.code_cache().guest_code_base();
    aot_opts.guest_code_size = aot_backend.code_cache().guest_code_size();
    cpu::aot::AotCompiler compiler(aot_backend.features(), aot_opts);

    const auto aot_rom = compiler.CompileGuestFunction(
        mem, code_base_va, code_base_va + static_cast<std::uint32_t>(rom_words.size() * 4U));
    if (!aot_rom.ok || !aot_rom.audit_report.IsClean()) {
      *err = "Tier-2 AotCompiler::CompileGuestFunction failed for hw_vmx128_d3d_pack: " +
             aot_rom.error;
      return false;
    }

    cpu::hir::HIRBuilder ub_aot;
    build_ushort2_hir(ub_aot);
    const auto aot_ushort2 = compiler.CompileHIR(ub_aot.Module(), k_ushort2_pc, 4U);
    if (!aot_ushort2.ok || !aot_ushort2.audit_report.IsClean()) {
      *err = "Tier-2 AotCompiler::CompileHIR failed for ushort2_probe: " + aot_ushort2.error;
      return false;
    }

    cpu::aot::AotArchive archive{};
    const std::span<const std::uint8_t> rom_bytes(
        reinterpret_cast<const std::uint8_t*>(rom_words.data()),
        rom_words.size() * sizeof(std::uint32_t));
    archive.xex_sha256 = cpu::aot::ComputeSha256(rom_bytes);
    archive.cpu_feature_mask = cpu::aot::ComputeCpuFeatureMask(aot_backend.features());
    archive.functions.push_back(aot_rom.function);
    archive.functions.push_back(aot_ushort2.function);

    std::vector<std::uint8_t> xlaot_bytes;
    if (cpu::aot::SerializeArchive(archive, xlaot_bytes) != cpu::aot::AotFormatStatus::kOk) {
      *err = "Tier-2 .xlaot SerializeArchive failed for hw_vmx128_d3d_pack";
      return false;
    }
    cpu::aot::AotArchive decoded_archive{};
    if (cpu::aot::DeserializeArchive(xlaot_bytes, archive.xex_sha256, archive.cpu_feature_mask,
                                     decoded_archive) != cpu::aot::AotFormatStatus::kOk) {
      *err = "Tier-2 .xlaot DeserializeArchive failed for hw_vmx128_d3d_pack";
      return false;
    }

    cpu::aot::AotLoader loader;
    const auto load_res = loader.LoadArchive(
        decoded_archive, cpu::aot::AotRuntimeSymbols::FromBackend(aot_backend),
        aot_backend.code_cache(), &mem.shadow_page_table(), &aot_backend.symbol_table());
    if (!load_res.ok || !load_res.audit_report.IsClean() || load_res.loaded_function_count != 2U) {
      *err = "Tier-2 AotLoader::LoadArchive failed for hw_vmx128_d3d_pack: " + load_res.error;
      loader.Unload();
      return false;
    }
    void* const aot_rom_entry = loader.LookupAotEntry(code_base_va);
    void* const aot_u2_entry = loader.LookupAotEntry(k_ushort2_pc);
    if (aot_rom_entry == nullptr || aot_u2_entry == nullptr ||
        aot_backend.code_cache().LookupCompiledEntry(code_base_va) != aot_rom_entry ||
        aot_backend.code_cache().LookupCompiledEntry(k_ushort2_pc) != aot_u2_entry) {
      *err = "Tier-2 .xlaot entries did not bind into A64CodeCache indirection table";
      loader.Unload();
      return false;
    }

    std::vector<std::uint32_t> tier2_words;
    const bool t2_ok = run_vmx_workload(aot_backend, "Tier-2 .xlaot AOT", &tier2_words);
    const std::uint64_t gameplay_wx = loader.gameplay_wx_toggles();
    loader.Unload();
    if (!t2_ok) {
      return false;
    }
    if (gameplay_wx != 0U) {
      *err = "Tier-2 .xlaot execution triggered non-zero gameplay MAP_JIT W^X toggles";
      return false;
    }
    const std::uint32_t tier1_crc = ComputeBigEndianWordsCrc32(*out_words);
    const std::uint32_t tier2_crc = ComputeBigEndianWordsCrc32(tier2_words);
    if (tier2_words != *out_words || tier2_crc != tier1_crc) {
      *err = "Tier-1 JIT vs Tier-2 .xlaot AOT CRC32 parity mismatch (Tier-1=" +
             FormatHex32(tier1_crc) + ", Tier-2=" + FormatHex32(tier2_crc) + ")";
      return false;
    }
  }

  if (suite_res != nullptr) {
    suite_res->tier2_aot_parity_passed = true;
  }
  return true;
}

// ----------------------------------------------------------------------------
// Suite 2: hw_ppc_llsc_mem (Tier-1 JIT + Tier-2 .xlaot AOT Parity)
// ----------------------------------------------------------------------------
[[nodiscard]] bool RunSuitePpcLlscMem(const toml::table& manifest, HwGoldenSuiteResult* suite_res,
                                      std::vector<std::uint32_t>* out_words, std::string* err) {
  std::uint32_t output_base_va = 0U;
  std::vector<std::uint32_t> llsc_inc32_rom;
  std::vector<std::uint32_t> llsc_inc64_rom;
  std::vector<std::uint32_t> mirror_dcbz_rom;
  if (!ParseRequiredU32(manifest, "output_base_va", &output_base_va, err) ||
      !ParseRequiredU32Array(manifest, "llsc_inc32_rom_words", &llsc_inc32_rom, err) ||
      !ParseRequiredU32Array(manifest, "llsc_inc64_rom_words", &llsc_inc64_rom, err) ||
      !ParseRequiredU32Array(manifest, "mirror_dcbz_rom_words", &mirror_dcbz_rom, err)) {
    return false;
  }

  memory::Memory mem;
  if (!mem.Initialize(memory::MemoryConfig{.protect_zero = true})) {
    *err = "Failed to initialize 512 MiB UMA Memory";
    return false;
  }
  if (!mem.AllocateAt(0x82000000U, 0x00200000U, memory::PageAccess::kExecuteReadWrite)) {
    *err = "Failed to allocate guest code/output region";
    return false;
  }
  const std::uint32_t phys_mirror_64k = mem.AllocatePhysical(
      0x10000U, 0x10000U, memory::PageAccess::kReadWrite, memory::PhysicalMirror::kMirror64K);
  if (phys_mirror_64k == 0U) {
    *err = "Failed to allocate 64 KiB physical RAM block";
    return false;
  }

  constexpr std::uint32_t pc_inc32 = 0x82000000U;
  constexpr std::uint32_t pc_inc64 = 0x82000100U;
  constexpr std::uint32_t pc_mirror_dcbz = 0x82000200U;
  constexpr std::uint32_t pc_lse_add = 0x82000300U;

  const auto write_rom = [&](std::uint32_t pc, std::span<const std::uint32_t> words) {
    for (std::size_t i = 0U; i < words.size(); ++i) {
      mem.Write<std::uint32_t>(pc + static_cast<std::uint32_t>(i * 4U), words[i]);
    }
  };
  write_rom(pc_inc32, llsc_inc32_rom);
  write_rom(pc_inc64, llsc_inc64_rom);
  write_rom(pc_mirror_dcbz, mirror_dcbz_rom);

  const auto build_lse_add_hir = [](cpu::hir::HIRBuilder& lb) {
    auto* ea = lb.LoadContext(static_cast<std::uint32_t>(cpu::ppc::OffsetOfGpr(3U)),
                              cpu::hir::TypeName::kInt32);
    (void)lb.AtomicAdd(ea, lb.LoadConstantUint32(1U), cpu::hir::MemFlags::kBigEndian);
    lb.Return();
    lb.Finalize();
  };

  const auto run_llsc_workload = [&](cpu::a64::A64Backend& exec_backend, std::string_view tier_name,
                                     std::array<std::uint32_t, 20U>* out_results) -> bool {
    mem.ZeroGuest(phys_mirror_64k, 0x10000U);
    mem.ZeroGuest(output_base_va, 20U * sizeof(std::uint32_t));

    const auto init_ctx_ptrs = [&](cpu::ppc::PPCContext* ctx) noexcept {
      ctx->virtual_membase = mem.virtual_membase();
      ctx->physical_membase = mem.physical_ram_backing_rw();
      ctx->dirty_table_base = mem.dirty_table_base();
    };

    // 1. Uncontended 32-bit lwarx/stwcx. + 4-thread lwarx/stwcx. + 4-thread 64-bit ldarx/stdcx.
    const std::uint32_t cnt32_single_addr = phys_mirror_64k + 0x000U;
    const std::uint32_t cnt32_mt_addr = phys_mirror_64k + 0x080U;
    const std::uint32_t cnt64_mt_addr = phys_mirror_64k + 0x100U;
    {
      cpu::ppc::PPCContext ctx{};
      ctx.r[3] = cnt32_single_addr;
      ctx.r[4] = 1ULL;
      if (!exec_backend.Execute(&ctx, pc_inc32)) {
        *err = std::string(tier_name) + " single-thread llsc_inc32 failed";
        return false;
      }
    }
    {
      constexpr std::uint32_t k_threads = 4U;
      constexpr std::uint64_t k_iters32 = 2500ULL;
      std::vector<std::thread> threads;
      threads.reserve(k_threads);
      for (std::uint32_t t = 0U; t < k_threads; ++t) {
        threads.emplace_back([&, t]() {
          cpu::ppc::PPCContext ctx{};
          ctx.thread_id = t;
          ctx.r[3] = cnt32_mt_addr;
          ctx.r[4] = k_iters32;
          (void)exec_backend.Execute(&ctx, pc_inc32);
        });
      }
      for (auto& th : threads) {
        th.join();
      }
    }
    {
      constexpr std::uint32_t k_threads = 4U;
      constexpr std::uint64_t k_iters64 = 500ULL;
      std::vector<std::thread> threads;
      threads.reserve(k_threads);
      for (std::uint32_t t = 0U; t < k_threads; ++t) {
        threads.emplace_back([&, t]() {
          cpu::ppc::PPCContext ctx{};
          ctx.thread_id = t;
          ctx.r[3] = cnt64_mt_addr;
          ctx.r[4] = k_iters64;
          ctx.r[6] = 0x0000000100000003ULL;
          (void)exec_backend.Execute(&ctx, pc_inc64);
        });
      }
      for (auto& th : threads) {
        th.join();
      }
    }

    const auto cnt32_single = mem.Read<std::uint32_t>(cnt32_single_addr);
    const auto cnt32_mt = mem.Read<std::uint32_t>(cnt32_mt_addr);
    const auto cnt64_mt = mem.Read<std::uint64_t>(cnt64_mt_addr);

    // 2. Cross-offset 128 B granule LL/SC vs FEAT_LSE & raw atomic RMW (P2-3)
    const std::uint32_t granule_base = phys_mirror_64k + 0x200U;
    mem.Write<std::uint32_t>(granule_base + 0U, 0xAAAA0001U);
    mem.Write<std::uint32_t>(granule_base + 4U, 0xBBBB0002U);
    cpu::ppc::PPCContext c_uncontended{};
    init_ctx_ptrs(&c_uncontended);
    (void)exec_backend.reservation_table().LoadAcquireReserve32(&c_uncontended, granule_base + 0U,
                                                                true);
    const std::uint32_t cross_uncontended_ok =
        exec_backend.reservation_table().StoreReleaseConditional32(
            &c_uncontended, granule_base + 4U, 0xCAFE0001U, true);
    const auto cross_uncontended_val = mem.Read<std::uint32_t>(granule_base + 4U);

    mem.Write<std::uint32_t>(granule_base + 0U, 0x00000010U);
    mem.Write<std::uint32_t>(granule_base + 4U, 0x11112222U);
    cpu::ppc::PPCContext c_lse_victim{};
    init_ctx_ptrs(&c_lse_victim);
    (void)exec_backend.reservation_table().LoadAcquireReserve32(&c_lse_victim, granule_base + 0U,
                                                                true);
    {
      cpu::ppc::PPCContext c_lse_writer{};
      c_lse_writer.r[3] = granule_base + 0U;
      if (!exec_backend.Execute(&c_lse_writer, pc_lse_add)) {
        *err = std::string(tier_name) + " FEAT_LSE AtomicAdd execution failed";
        return false;
      }
    }
    const std::uint32_t cross_lse_committed =
        exec_backend.reservation_table().StoreReleaseConditional32(&c_lse_victim, granule_base + 4U,
                                                                   0xBAD00001U, true);
    const auto cross_lse_preserved = mem.Read<std::uint32_t>(granule_base + 4U);

    mem.Write<std::uint32_t>(granule_base + 16U, 0x55556666U);
    mem.Write<std::uint32_t>(granule_base + 20U, 0x33334444U);
    cpu::ppc::PPCContext c_p23_32{};
    init_ctx_ptrs(&c_p23_32);
    (void)exec_backend.reservation_table().LoadAcquireReserve32(&c_p23_32, granule_base + 16U,
                                                                true);
    {
      auto* raw_x = reinterpret_cast<std::uint32_t*>(mem.TranslateVirtual(granule_base + 16U));
      (void)__atomic_fetch_xor(raw_x, std::byteswap(0x00000001U), __ATOMIC_ACQ_REL);
    }
    const std::uint32_t p23_cross32_committed =
        exec_backend.reservation_table().StoreReleaseConditional32(&c_p23_32, granule_base + 20U,
                                                                   0xBAD00002U, true);

    mem.Write<std::uint64_t>(granule_base + 32U, 0x0102030405060708ULL);
    mem.Write<std::uint64_t>(granule_base + 40U, 0x1122334455667788ULL);
    cpu::ppc::PPCContext c_p23_64{};
    init_ctx_ptrs(&c_p23_64);
    (void)exec_backend.reservation_table().LoadAcquireReserve64(&c_p23_64, granule_base + 32U,
                                                                true);
    {
      auto* raw_x64 = reinterpret_cast<std::uint64_t*>(mem.TranslateVirtual(granule_base + 32U));
      (void)__atomic_fetch_xor(raw_x64, std::byteswap(0x1ULL), __ATOMIC_ACQ_REL);
    }
    const std::uint32_t p23_cross64_committed =
        exec_backend.reservation_table().StoreReleaseConditional64(&c_p23_64, granule_base + 40U,
                                                                   0xBAD0BAD0BAD0BAD0ULL, true);

    cpu::ppc::PPCContext c_diff_granule{};
    init_ctx_ptrs(&c_diff_granule);
    (void)exec_backend.reservation_table().LoadAcquireReserve32(&c_diff_granule, granule_base,
                                                                true);
    const std::uint32_t cross_granule_committed =
        exec_backend.reservation_table().StoreReleaseConditional32(
            &c_diff_granule, granule_base + 128U, 0xBAD00003U, true);

    // 3 & 4 & 5. Physical mirrors (0xA, 0xC, +0x1000 0xE) + dcbz/dcbz128 + 4 KiB DirtyTracker
    const std::uint32_t phys_off = memory::Memory::PhysicalMirrorToPhysical(phys_mirror_64k);
    const std::uint32_t page0_phys = phys_off + 0x2000U;
    const std::uint32_t page1_phys = phys_off + 0x3000U;
    const std::uint32_t mirror_a = memory::physical_mirror_64k_base | page0_phys;
    const std::uint32_t mirror_c = memory::physical_mirror_16m_base | page0_phys;
    const std::uint32_t mirror_e =
        memory::physical_mirror_4k_base | (page0_phys - memory::physical_mirror_4k_offset);

    const std::uint32_t dcbz_region = memory::physical_mirror_64k_base | page1_phys;
    mem.FillGuest(dcbz_region, 0xAAU, 384U);

    mem.dirty_tracker().ResetAllClean();
    const std::uint32_t clean_before =
        mem.dirty_tracker().HasDirtyPagesInRange(page0_phys, 0x2000U) ? 1U : 0U;

    const std::uint32_t mirror_probe_out = output_base_va + 11U * 4U;
    {
      cpu::ppc::PPCContext mctx{};
      mctx.r[3] = mirror_a;
      mctx.r[4] = mirror_c;
      mctx.r[5] = mirror_e;
      mctx.r[6] = 0xA55A1337U;
      mctx.r[7] = dcbz_region + 128U + 37U;
      mctx.r[8] = dcbz_region + 256U + 99U;
      mctx.r[9] = mirror_probe_out;
      if (!exec_backend.Execute(&mctx, pc_mirror_dcbz)) {
        *err = std::string(tier_name) + " mirror_dcbz PPC ROM execution failed";
        return false;
      }
    }

    const auto read_c = mem.Read<std::uint32_t>(mirror_probe_out + 0U);
    const auto read_e = mem.Read<std::uint32_t>(mirror_probe_out + 4U);
    const auto e_shift_delta = static_cast<std::uint32_t>(
        memory::Memory::TranslateVirtualOffset(0xE0000000U) - 0xE0000000ULL);

    const auto count_nonzero_128 = [&](std::uint32_t base_va) -> std::uint32_t {
      std::array<std::uint8_t, 128U> buf{};
      mem.CopyFromGuest(buf.data(), base_va, buf.size());
      std::uint32_t nz = 0U;
      for (const std::uint8_t b : buf) {
        if (b != 0U) {
          ++nz;
        }
      }
      return nz;
    };
    const std::uint32_t l0_nz = count_nonzero_128(dcbz_region + 0U);
    const std::uint32_t l1_nz = count_nonzero_128(dcbz_region + 128U);
    const std::uint32_t l2_nz = count_nonzero_128(dcbz_region + 256U);

    const std::uint32_t page0_idx = page0_phys >> memory::guest_page_shift_4k;
    const std::uint32_t page1_idx = page1_phys >> memory::guest_page_shift_4k;
    const bool dirty_both_consumers =
        mem.dirty_tracker().IsPageDirty(page0_idx, memory::DirtyConsumer::kTextureCache) &&
        mem.dirty_tracker().IsPageDirty(page0_idx, memory::DirtyConsumer::kVertexBufferCache) &&
        mem.dirty_tracker().IsPageDirty(page1_idx, memory::DirtyConsumer::kTextureCache) &&
        mem.dirty_tracker().IsPageDirty(page1_idx, memory::DirtyConsumer::kVertexBufferCache);
    const std::uint32_t consumed_pages = mem.dirty_tracker().ConsumeDirtyPagesInRange(
        page0_phys, 0x2000U, [](std::uint32_t) noexcept {}, memory::DirtyConsumer::kTextureCache);

    *out_results = {
        cnt32_single,
        cnt32_mt,
        static_cast<std::uint32_t>(cnt64_mt >> 32U),
        static_cast<std::uint32_t>(cnt64_mt & 0xFFFFFFFFULL),
        cross_uncontended_ok,
        cross_uncontended_val,
        cross_lse_committed,
        cross_lse_preserved,
        p23_cross32_committed,
        p23_cross64_committed,
        cross_granule_committed,
        read_c,
        read_e,
        e_shift_delta,
        l0_nz,
        l1_nz,
        l2_nz,
        clean_before,
        dirty_both_consumers ? 1U : 0U,
        consumed_pages,
    };
    return true;
  };

  std::array<std::uint32_t, 20U> tier1_results{};

  // --- Tier-1 Baseline JIT Execution ---
  {
    cpu::a64::A64Backend backend;
    cpu::a64::A64BackendConfig cfg{};
    cfg.code_cache_size = 8ULL * 1024ULL * 1024ULL;
    if (!backend.Initialize(&mem, cfg)) {
      *err = "Failed to initialize Tier-1 A64Backend";
      return false;
    }

    const auto compile_ppc_slice = [&](std::uint32_t pc, std::span<const std::uint32_t> words,
                                       bool disable_lse_fusion, std::string_view label) -> bool {
      cpu::hir::HIRBuilder b;
      cpu::ppc::PpcFrontendOptions fe_opts{};
      fe_opts.optimize = !disable_lse_fusion;
      fe_opts.validate_hir = true;
      const auto tr = cpu::ppc::PpcFrontend::TranslateFunction(
          mem, pc, pc + static_cast<std::uint32_t>(words.size() * 4U), b, fe_opts);
      if (!tr.ok) {
        *err = "TranslateFunction(" + std::string(label) + ") failed: " + tr.error;
        return false;
      }
      if (disable_lse_fusion) {
        cpu::hir::CompilerOptions copts = cpu::ppc::PpcFrontend::MakeCompilerOptions(fe_opts);
        copts.enable_memory_sequence_combination = false;
        if (!cpu::hir::PassManager::RunDefaultPipeline(b.Module(), copts).ok) {
          *err = "PassManager failed on " + std::string(label);
          return false;
        }
      }
      const auto comp = backend.CompileHIR(b.Module(), pc, label);
      if (!comp.ok) {
        *err = "CompileHIR(" + std::string(label) + ") failed: " + comp.error;
        return false;
      }
      return true;
    };

    if (!compile_ppc_slice(pc_inc32, llsc_inc32_rom, /*disable_lse_fusion=*/true, "llsc_inc32") ||
        !compile_ppc_slice(pc_inc64, llsc_inc64_rom, /*disable_lse_fusion=*/true, "llsc_inc64") ||
        !compile_ppc_slice(pc_mirror_dcbz, mirror_dcbz_rom, /*disable_lse_fusion=*/false,
                           "mirror_dcbz")) {
      return false;
    }

    cpu::hir::HIRBuilder lb;
    build_lse_add_hir(lb);
    if (!backend.CompileHIR(lb.Module(), pc_lse_add, "lse_atomic_add").ok) {
      *err = "Failed to compile Tier-1 FEAT_LSE AtomicAdd function";
      return false;
    }

    if (!run_llsc_workload(backend, "Tier-1 JIT", &tier1_results)) {
      return false;
    }
    if (!backend.code_cache().AuditAllCommittedCode().IsClean()) {
      *err = "Tier-1 A64CodeCache audit failed on hw_ppc_llsc_mem";
      return false;
    }
  }

  // --- Tier-2 Optimizing .xlaot AOT Parity Execution ---
  if (suite_res != nullptr) {
    suite_res->tier2_aot_parity_checked = true;
    suite_res->tier2_aot_parity_passed = false;
  }
  {
    cpu::a64::A64Backend aot_backend;
    cpu::a64::A64BackendConfig aot_cfg{};
    aot_cfg.code_cache_size = 8ULL * 1024ULL * 1024ULL;
    aot_cfg.install_exception_handler = false;
    if (!aot_backend.Initialize(&mem, aot_cfg)) {
      *err = "Failed to initialize Tier-2 AOT A64Backend for hw_ppc_llsc_mem";
      return false;
    }

    cpu::aot::AotCompileOptions aot_opts{};
    aot_opts.validate_hir = true;
    aot_opts.guest_code_base = aot_backend.code_cache().guest_code_base();
    aot_opts.guest_code_size = aot_backend.code_cache().guest_code_size();
    cpu::aot::AotCompiler compiler(aot_backend.features(), aot_opts);

    const auto aot_inc32 = compiler.CompileGuestFunction(
        mem, pc_inc32, pc_inc32 + static_cast<std::uint32_t>(llsc_inc32_rom.size() * 4U));
    const auto aot_inc64 = compiler.CompileGuestFunction(
        mem, pc_inc64, pc_inc64 + static_cast<std::uint32_t>(llsc_inc64_rom.size() * 4U));
    const auto aot_mirror = compiler.CompileGuestFunction(
        mem, pc_mirror_dcbz,
        pc_mirror_dcbz + static_cast<std::uint32_t>(mirror_dcbz_rom.size() * 4U));
    cpu::hir::HIRBuilder lb_aot;
    build_lse_add_hir(lb_aot);
    const auto aot_lse = compiler.CompileHIR(lb_aot.Module(), pc_lse_add, 4U);

    if (!aot_inc32.ok || !aot_inc32.audit_report.IsClean() || !aot_inc64.ok ||
        !aot_inc64.audit_report.IsClean() || !aot_mirror.ok || !aot_mirror.audit_report.IsClean() ||
        !aot_lse.ok || !aot_lse.audit_report.IsClean()) {
      *err = "Tier-2 AotCompiler failed compiling hw_ppc_llsc_mem functions";
      return false;
    }

    cpu::aot::AotArchive archive{};
    const std::span<const std::uint8_t> hash_seed(
        reinterpret_cast<const std::uint8_t*>(llsc_inc32_rom.data()),
        llsc_inc32_rom.size() * sizeof(std::uint32_t));
    archive.xex_sha256 = cpu::aot::ComputeSha256(hash_seed);
    archive.cpu_feature_mask = cpu::aot::ComputeCpuFeatureMask(aot_backend.features());
    archive.functions = {aot_inc32.function, aot_inc64.function, aot_mirror.function,
                         aot_lse.function};

    std::vector<std::uint8_t> xlaot_bytes;
    if (cpu::aot::SerializeArchive(archive, xlaot_bytes) != cpu::aot::AotFormatStatus::kOk) {
      *err = "Tier-2 .xlaot SerializeArchive failed for hw_ppc_llsc_mem";
      return false;
    }
    cpu::aot::AotArchive decoded_archive{};
    if (cpu::aot::DeserializeArchive(xlaot_bytes, archive.xex_sha256, archive.cpu_feature_mask,
                                     decoded_archive) != cpu::aot::AotFormatStatus::kOk) {
      *err = "Tier-2 .xlaot DeserializeArchive failed for hw_ppc_llsc_mem";
      return false;
    }

    cpu::aot::AotLoader loader;
    const auto load_res = loader.LoadArchive(
        decoded_archive, cpu::aot::AotRuntimeSymbols::FromBackend(aot_backend),
        aot_backend.code_cache(), &mem.shadow_page_table(), &aot_backend.symbol_table());
    if (!load_res.ok || !load_res.audit_report.IsClean() || load_res.loaded_function_count != 4U) {
      *err = "Tier-2 AotLoader::LoadArchive failed for hw_ppc_llsc_mem: " + load_res.error;
      loader.Unload();
      return false;
    }

    const std::array<std::uint32_t, 4U> aot_pcs = {pc_inc32, pc_inc64, pc_mirror_dcbz, pc_lse_add};
    for (const std::uint32_t pc : aot_pcs) {
      void* const entry = loader.LookupAotEntry(pc);
      if (entry == nullptr || aot_backend.code_cache().LookupCompiledEntry(pc) != entry) {
        *err = "Tier-2 .xlaot entry did not bind for PC " + FormatHex32(pc);
        loader.Unload();
        return false;
      }
    }

    std::array<std::uint32_t, 20U> tier2_results{};
    const bool t2_ok = run_llsc_workload(aot_backend, "Tier-2 .xlaot AOT", &tier2_results);
    const std::uint64_t gameplay_wx = loader.gameplay_wx_toggles();
    loader.Unload();
    if (!t2_ok) {
      return false;
    }
    if (gameplay_wx != 0U) {
      *err = "Tier-2 .xlaot execution triggered non-zero gameplay MAP_JIT W^X toggles";
      return false;
    }
    const std::uint32_t tier1_crc = ComputeBigEndianWordsCrc32(tier1_results);
    const std::uint32_t tier2_crc = ComputeBigEndianWordsCrc32(tier2_results);
    if (tier2_results != tier1_results || tier2_crc != tier1_crc) {
      *err = "Tier-1 JIT vs Tier-2 .xlaot AOT CRC32 parity mismatch on hw_ppc_llsc_mem (Tier-1=" +
             FormatHex32(tier1_crc) + ", Tier-2=" + FormatHex32(tier2_crc) + ")";
      return false;
    }
  }

  if (suite_res != nullptr) {
    suite_res->tier2_aot_parity_passed = true;
  }

  out_words->assign(tier1_results.begin(), tier1_results.end());
  for (std::uint32_t i = 0U; i < tier1_results.size(); ++i) {
    mem.Write<std::uint32_t>(output_base_va + i * 4U, tier1_results[i]);
  }
  return true;
}

// ----------------------------------------------------------------------------
// Shared Clean-Room PM4 & UCODE Helpers for Live Metal 4.1 Golden Verification
// ----------------------------------------------------------------------------
enum class LiveMetal4ProbeStatus : std::uint8_t {
  kSkipOffline = 0U,
  kUnavailableRequiredFail = 1U,
  kReady = 2U,
};

[[nodiscard]] LiveMetal4ProbeStatus ProbeLiveMetal4ForGolden(bool try_live_metal4,
                                                             bool require_live_metal4,
                                                             HwGoldenSuiteResult* suite_res,
                                                             std::string* err) {
  if (!try_live_metal4) {
    return LiveMetal4ProbeStatus::kSkipOffline;
  }
  const auto caps = gpu::metal4::ProbeMetal4Capabilities();
  if (!caps.MeetsMinimumFloor()) {
    if (require_live_metal4) {
      if (suite_res != nullptr) {
        suite_res->live_gpu_parity_checked = true;
        suite_res->live_gpu_parity_passed = false;
      }
      *err = "Live Apple9 + Metal 4.1 GPU unavailable in current environment";
      return LiveMetal4ProbeStatus::kUnavailableRequiredFail;
    }
    return LiveMetal4ProbeStatus::kSkipOffline;
  }
  if (suite_res != nullptr) {
    suite_res->live_gpu_parity_checked = true;
    suite_res->live_gpu_parity_passed = false;
  }
  return LiveMetal4ProbeStatus::kReady;
}

class GoldenUcodeBuilder {
 public:
  std::uint32_t AddCf(const gpu::ucode::ControlFlowInstruction& cf) {
    const auto idx = static_cast<std::uint32_t>(cfs_.size());
    cfs_.push_back(cf);
    return idx;
  }

  std::uint32_t AddAlu(const gpu::ucode::AluInstruction& alu) {
    const auto idx = static_cast<std::uint32_t>(body_.size());
    body_.push_back(gpu::ucode::EncodeAlu(alu));
    return idx;
  }

  std::uint32_t AddVFetch(const gpu::ucode::VertexFetchInstruction& vf) {
    const auto idx = static_cast<std::uint32_t>(body_.size());
    body_.push_back(gpu::ucode::EncodeVertexFetch(vf));
    return idx;
  }

  std::uint32_t AddTFetch(const gpu::ucode::TextureFetchInstruction& tf) {
    const auto idx = static_cast<std::uint32_t>(body_.size());
    body_.push_back(gpu::ucode::EncodeTextureFetch(tf));
    return idx;
  }

  [[nodiscard]] std::vector<std::uint32_t> Build() const {
    std::vector<gpu::ucode::ControlFlowInstruction> padded = cfs_;
    if ((padded.size() % 2U) != 0U) {
      padded.push_back(
          gpu::ucode::ControlFlowInstruction{.opcode = gpu::ucode::ControlFlowOpcode::kNop});
    }
    const auto cf_slots = static_cast<std::uint32_t>(padded.size() / 2U);
    for (auto& cf : padded) {
      if (gpu::ucode::IsControlFlowExec(cf.opcode)) {
        cf.address += cf_slots;
      }
    }

    std::vector<std::uint32_t> out;
    out.reserve((cf_slots + body_.size()) * 3U);
    for (std::size_t i = 0U; i < padded.size(); i += 2U) {
      const gpu::ucode::RawInstructionSlot pair = gpu::ucode::PackControlFlowPair(
          gpu::ucode::EncodeControlFlow(padded[i]), gpu::ucode::EncodeControlFlow(padded[i + 1U]));
      out.push_back(pair.dword_0);
      out.push_back(pair.dword_1);
      out.push_back(pair.dword_2);
    }
    for (const auto& slot : body_) {
      out.push_back(slot.dword_0);
      out.push_back(slot.dword_1);
      out.push_back(slot.dword_2);
    }
    return out;
  }

 private:
  std::vector<gpu::ucode::ControlFlowInstruction> cfs_;
  std::vector<gpu::ucode::RawInstructionSlot> body_;
};

[[nodiscard]] std::vector<std::uint32_t> BuildGoldenPosColorVsUcode(std::uint8_t fetch_slot = 0U) {
  GoldenUcodeBuilder b;
  const auto c_idx = static_cast<std::uint8_t>(fetch_slot / 3U);
  const auto c_sel = static_cast<std::uint8_t>(fetch_slot % 3U);
  const std::uint32_t f0 = b.AddVFetch(gpu::ucode::VertexFetchInstruction{
      .opcode = gpu::ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 1U,
      .dst_swiz = 0x688U,
      .const_index = c_idx,
      .const_index_sel = c_sel,
      .format = gpu::ucode::VertexFormat::k32_32_32_32Float,
      .is_mini_fetch = false,
      .stride = 8U,
      .offset = 0,
  });
  (void)b.AddVFetch(gpu::ucode::VertexFetchInstruction{
      .opcode = gpu::ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 2U,
      .dst_swiz = 0x688U,
      .const_index = c_idx,
      .const_index_sel = c_sel,
      .format = gpu::ucode::VertexFormat::k32_32_32_32Float,
      .is_mini_fetch = true,
      .stride = 8U,
      .offset = 4,
  });
  const std::uint32_t pos_alu = b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kMax,
      .vector_dest = static_cast<std::uint8_t>(gpu::ucode::export_position),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
  });
  const std::uint32_t col_alu = b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {2U, 2U, 0U},
  });
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kExec,
                 .address = f0,
                 .count = 2U,
                 .serialize = 0x5U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = gpu::ucode::AllocType::kPosition,
                 .alloc_size = 0U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kExec, .address = pos_alu, .count = 1U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = gpu::ucode::AllocType::kInterpolators,
                 .alloc_size = 0U});
  (void)b.AddCf(
      {.opcode = gpu::ucode::ControlFlowOpcode::kExecEnd, .address = col_alu, .count = 1U});
  return b.Build();
}

[[nodiscard]] std::vector<std::uint32_t> BuildGoldenPos3InterpVsUcode(
    std::uint8_t fetch_slot = 0U) {
  GoldenUcodeBuilder b;
  const auto c_idx = static_cast<std::uint8_t>(fetch_slot / 3U);
  const auto c_sel = static_cast<std::uint8_t>(fetch_slot % 3U);
  const std::uint32_t f0 = b.AddVFetch(gpu::ucode::VertexFetchInstruction{
      .opcode = gpu::ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 1U,
      .dst_swiz = 0x688U,
      .const_index = c_idx,
      .const_index_sel = c_sel,
      .format = gpu::ucode::VertexFormat::k32_32_32_32Float,
      .is_mini_fetch = false,
      .stride = 16U,
      .offset = 0,
  });
  for (std::uint8_t k = 0U; k < 3U; ++k) {
    (void)b.AddVFetch(gpu::ucode::VertexFetchInstruction{
        .opcode = gpu::ucode::FetchOpcode::kVertexFetch,
        .src_reg = 0U,
        .dst_reg = static_cast<std::uint8_t>(2U + k),
        .dst_swiz = 0x688U,
        .const_index = c_idx,
        .const_index_sel = c_sel,
        .format = gpu::ucode::VertexFormat::k32_32_32_32Float,
        .is_mini_fetch = true,
        .stride = 16U,
        .offset = static_cast<std::int32_t>((k + 1U) * 4U),
    });
  }
  const std::uint32_t pos_alu = b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kMax,
      .vector_dest = static_cast<std::uint8_t>(gpu::ucode::export_position),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
  });
  const std::uint32_t interp_alu = b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {2U, 2U, 0U},
  });
  (void)b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kMax,
      .vector_dest = 1U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {3U, 3U, 0U},
  });
  (void)b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kMax,
      .vector_dest = 2U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {4U, 4U, 0U},
  });
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kExec,
                 .address = f0,
                 .count = 4U,
                 .serialize = 0x55U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = gpu::ucode::AllocType::kPosition,
                 .alloc_size = 0U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kExec, .address = pos_alu, .count = 1U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = gpu::ucode::AllocType::kInterpolators,
                 .alloc_size = 2U});
  (void)b.AddCf(
      {.opcode = gpu::ucode::ControlFlowOpcode::kExecEnd, .address = interp_alu, .count = 3U});
  return b.Build();
}

[[nodiscard]] std::vector<std::uint32_t> BuildGoldenPassThroughPsUcode() {
  GoldenUcodeBuilder b;
  const std::uint32_t alu = b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 0U, 0U},
  });
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = gpu::ucode::AllocType::kInterpolators,
                 .alloc_size = 0U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kExecEnd, .address = alu, .count = 1U});
  return b.Build();
}

[[nodiscard]] std::vector<std::uint32_t> BuildGoldenTex2DSamplePsUcode(std::uint8_t tex_slot = 1U) {
  GoldenUcodeBuilder b;
  const std::uint32_t tf0 = b.AddTFetch(gpu::ucode::TextureFetchInstruction{
      .opcode = gpu::ucode::FetchOpcode::kTextureFetch,
      .src_reg = 0U,
      .src_swiz = 0x24U,
      .dst_reg = 1U,
      .dst_swiz = 0x688U,
      .const_index = tex_slot,
      .dimension = gpu::ucode::TextureDimension::k2D,
      .use_computed_lod = true,
  });
  const std::uint32_t alu = b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
  });
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kExec,
                 .address = tf0,
                 .count = 1U,
                 .serialize = 0x1U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = gpu::ucode::AllocType::kInterpolators,
                 .alloc_size = 0U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kExecEnd, .address = alu, .count = 1U});
  return b.Build();
}

[[nodiscard]] std::vector<std::uint32_t> BuildGoldenCubeSamplePsUcode(std::uint8_t tex_slot = 1U) {
  using gpu::ucode::SwizzleChannel;
  GoldenUcodeBuilder b;
  const std::uint8_t swiz_zzxy = gpu::ucode::EncodeAluSwizzle(
      {SwizzleChannel::kZ, SwizzleChannel::kZ, SwizzleChannel::kX, SwizzleChannel::kY});
  const std::uint8_t swiz_yxzz = gpu::ucode::EncodeAluSwizzle(
      {SwizzleChannel::kY, SwizzleChannel::kX, SwizzleChannel::kZ, SwizzleChannel::kZ});
  const std::uint8_t swiz_xxxx = gpu::ucode::EncodeAluSwizzle(
      {SwizzleChannel::kX, SwizzleChannel::kX, SwizzleChannel::kX, SwizzleChannel::kX});
  const std::uint8_t swiz_zzzz = gpu::ucode::EncodeAluSwizzle(
      {SwizzleChannel::kZ, SwizzleChannel::kZ, SwizzleChannel::kZ, SwizzleChannel::kZ});

  // 1. cube r1, r0.zzxy, r0.yxzz -> (tc, sc, 2*ma, face_id)
  const std::uint32_t s_cube = b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kCube,
      .vector_dest = 1U,
      .vector_write_mask = 0xFU,
      .src_reg = {0U, 0U, 0U},
      .src_swiz = {swiz_zzxy, swiz_yxzz, 0U},
  });
  // 2. rcp r2.x, |r1.z|
  (void)b.AddAlu(gpu::ucode::AluInstruction{
      .scalar_opc = gpu::ucode::AluScalarOpcode::kRecipIeee,
      .scalar_dest = 2U,
      .scalar_write_mask = 0x1U,
      .src_reg = {0U, 0U, 1U},
      .src_abs = {false, false, true},
      .src_swiz = {0U, 0U, swiz_zzzz},
  });
  // 3. mad r1.xy, r1.xy, r2.xx, c[0].xx  (c[0] = (1.5, 1.5, 1.5, 1.5); preserves r1.w = face_id)
  (void)b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kMulAdd,
      .vector_dest = 1U,
      .vector_write_mask = 0x3U,
      .src_reg = {1U, 2U, 0U},
      .src_is_const = {false, false, true},
      .src_swiz = {0x00U, swiz_xxxx, swiz_xxxx},
  });
  // 4. tfetchCube r3, r1.yxw, tf<tex_slot>
  gpu::ucode::TextureFetchInstruction tf_cube{};
  tf_cube.opcode = gpu::ucode::FetchOpcode::kTextureFetch;
  tf_cube.src_reg = 1U;
  tf_cube.src_swiz = gpu::ucode::EncodeTextureSrcSwizzle(
      {SwizzleChannel::kY, SwizzleChannel::kX, SwizzleChannel::kW});
  tf_cube.dst_reg = 3U;
  tf_cube.dst_swiz = 0x688U;
  tf_cube.const_index = tex_slot;
  tf_cube.dimension = gpu::ucode::TextureDimension::kCube;
  tf_cube.use_computed_lod = true;
  const std::uint32_t s_tf = b.AddTFetch(tf_cube);
  // 5. oC0 = r3
  const std::uint32_t s_out = b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {3U, 3U, 0U},
  });

  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kExec, .address = s_cube, .count = 3U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kExec,
                 .address = s_tf,
                 .count = 1U,
                 .serialize = 0x1U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = gpu::ucode::AllocType::kInterpolators,
                 .alloc_size = 0U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kExecEnd, .address = s_out, .count = 1U});
  return b.Build();
}

[[nodiscard]] bool VerifyGoldenHelperShadersCompile(std::string* err) {
  const auto vs1 = BuildGoldenPosColorVsUcode(0U);
  const auto vs3 = BuildGoldenPos3InterpVsUcode(3U);
  const auto ps = BuildGoldenPassThroughPsUcode();
  const auto ps_tex2d = BuildGoldenTex2DSamplePsUcode(1U);
  const auto ps_cube = BuildGoldenCubeSamplePsUcode(1U);
  const auto c_vs1 = gpu::ucode::CompileUcodeToMsl4(vs1, gpu::ucode::ShaderType::kVertex);
  const auto c_vs3 = gpu::ucode::CompileUcodeToMsl4(vs3, gpu::ucode::ShaderType::kVertex);
  const auto c_ps = gpu::ucode::CompileUcodeToMsl4(ps, gpu::ucode::ShaderType::kPixel);
  const auto c_tex2d = gpu::ucode::CompileUcodeToMsl4(ps_tex2d, gpu::ucode::ShaderType::kPixel);
  const auto c_cube = gpu::ucode::CompileUcodeToMsl4(ps_cube, gpu::ucode::ShaderType::kPixel);
  if (!c_vs1.ok || !c_vs3.ok || !c_ps.ok || !c_tex2d.ok || !c_cube.ok ||
      c_cube.msl_source.find("xenos_cube(") == std::string::npos ||
      c_cube.msl_source.find("xenos_cube_face_uv_to_dir(") == std::string::npos ||
      c_cube.msl_source.find("float_consts[0]") == std::string::npos) {
    *err = "CPU-side CompileUcodeToMsl4 check failed on golden helper shaders";
    return false;
  }
  return true;
}

void WriteBeWordsToPhysical(memory::Memory& mem, std::uint32_t phys_addr,
                            std::span<const std::uint32_t> words) noexcept {
  auto* dst = mem.TranslatePhysical(phys_addr);
  for (std::size_t i = 0U; i < words.size(); ++i) {
    base::StoreBigEndian<std::uint32_t>(dst + (i * 4U), words[i]);
  }
  mem.dirty_tracker().MarkRangeDirty(
      phys_addr, static_cast<std::uint32_t>(words.size() * sizeof(std::uint32_t)));
}

void WriteBeFloatsToPhysical(memory::Memory& mem, std::uint32_t phys_addr,
                             std::span<const float> vals) noexcept {
  auto* dst = mem.TranslatePhysical(phys_addr);
  for (std::size_t i = 0U; i < vals.size(); ++i) {
    base::StoreBigEndian<std::uint32_t>(dst + (i * 4U), std::bit_cast<std::uint32_t>(vals[i]));
  }
  mem.dirty_tracker().MarkRangeDirty(phys_addr,
                                     static_cast<std::uint32_t>(vals.size() * sizeof(float)));
}

class GoldenPm4StreamBuilder {
 public:
  void Clear() { words_.clear(); }

  void PushType3(gpu::Pm4Opcode op, std::span<const std::uint32_t> payload) {
    words_.push_back(gpu::Pm4MakeType3Header(op, static_cast<std::uint32_t>(payload.size())));
    words_.insert(words_.end(), payload.begin(), payload.end());
  }

  void WriteReg(gpu::Register reg, std::uint32_t value) {
    const std::uint32_t off = gpu::RegIndex(reg) - 0x2000U;
    const std::uint32_t hdr =
        (static_cast<std::uint32_t>(gpu::Pm4SetConstantType::kRegister) << 16U) | (off & 0x7FFU);
    const std::array<std::uint32_t, 2U> payload = {hdr, value};
    PushType3(gpu::Pm4Opcode::kSetConstant, payload);
  }

  void WriteAluConstRaw(std::uint32_t base_reg, std::uint32_t slot,
                        const std::array<std::uint32_t, 4U>& vals) {
    const std::uint32_t off = (base_reg - gpu::alu_const_base) + (slot * 4U);
    const std::uint32_t hdr =
        (static_cast<std::uint32_t>(gpu::Pm4SetConstantType::kAlu) << 16U) | (off & 0x7FFU);
    const std::array<std::uint32_t, 5U> payload = {hdr, vals[0], vals[1], vals[2], vals[3]};
    PushType3(gpu::Pm4Opcode::kSetConstant, payload);
  }

  void WriteAluConstFloat(std::uint32_t base_reg, std::uint32_t slot,
                          const std::array<float, 4U>& vals) {
    WriteAluConstRaw(
        base_reg, slot,
        {std::bit_cast<std::uint32_t>(vals[0]), std::bit_cast<std::uint32_t>(vals[1]),
         std::bit_cast<std::uint32_t>(vals[2]), std::bit_cast<std::uint32_t>(vals[3])});
  }

  void WriteVertexFetchConst(std::uint32_t slot, std::uint32_t phys_addr, std::uint32_t size_dwords,
                             gpu::Endian endian) {
    const std::uint32_t hdr = (static_cast<std::uint32_t>(gpu::Pm4SetConstantType::kFetch) << 16U) |
                              ((slot * 2U) & 0xFFU);
    const std::uint32_t w0 = (phys_addr & ~0x3U) | 3U;
    const std::uint32_t w1 =
        (static_cast<std::uint32_t>(endian) & 0x3U) | ((size_dwords & 0x00FFFFFFU) << 2U);
    const std::array<std::uint32_t, 3U> payload = {hdr, w0, w1};
    PushType3(gpu::Pm4Opcode::kSetConstant, payload);
  }

  void WriteTextureFetchConst(std::uint32_t tex_slot, const gpu::TextureFetchConstant& tfc) {
    const std::uint32_t hdr = (static_cast<std::uint32_t>(gpu::Pm4SetConstantType::kFetch) << 16U) |
                              ((tex_slot * 6U) & 0xFFU);
    const std::array<std::uint32_t, 7U> payload = {
        hdr, tfc.words[0], tfc.words[1], tfc.words[2], tfc.words[3], tfc.words[4], tfc.words[5]};
    PushType3(gpu::Pm4Opcode::kSetConstant, payload);
  }

  void ImLoad(gpu::ShaderType type, std::uint32_t phys_addr, std::uint32_t dword_count) {
    const std::array<std::uint32_t, 2U> payload = {
        (phys_addr & ~0x3U) | static_cast<std::uint32_t>(type),
        dword_count & 0xFFFFU,
    };
    PushType3(gpu::Pm4Opcode::kImLoad, payload);
  }

  void DrawAuto(gpu::PrimitiveType prim, std::uint32_t count) {
    gpu::VgtDrawInitiator init{};
    init.set_prim_type(prim);
    init.set_source_select(gpu::IndexSource::kAutoIndex);
    init.set_num_indices(count);
    const std::array<std::uint32_t, 1U> payload = {init.raw};
    PushType3(gpu::Pm4Opcode::kDrawIndx2, payload);
  }

  void DrawImmediateU32(gpu::PrimitiveType prim, std::span<const std::uint32_t> indices) {
    gpu::VgtDrawInitiator init{};
    init.set_prim_type(prim);
    init.set_source_select(gpu::IndexSource::kImmediate);
    init.set_index_size(gpu::IndexFormat::kInt32);
    init.set_num_indices(static_cast<std::uint32_t>(indices.size()));
    std::vector<std::uint32_t> payload;
    payload.reserve(1U + indices.size());
    payload.push_back(init.raw);
    payload.insert(payload.end(), indices.begin(), indices.end());
    PushType3(gpu::Pm4Opcode::kDrawIndx2, payload);
  }

  void WriteStandardPassState(std::uint32_t w, std::uint32_t h,
                              gpu::ColorRenderTargetFormat color_fmt, gpu::MsaaSamples msaa,
                              std::uint32_t color_base, std::uint32_t depth_base,
                              gpu::DepthRenderTargetFormat depth_fmt) {
    gpu::RbSurfaceInfo si{};
    si.set_surface_pitch(w);
    si.set_msaa_samples(msaa);
    WriteReg(gpu::Register::kRbSurfaceInfo, si.raw);

    gpu::RbColorInfo ci{};
    ci.set_color_base(color_base);
    ci.set_color_format(color_fmt);
    WriteReg(gpu::Register::kRbColorInfo, ci.raw);

    gpu::RbDepthInfo di{};
    di.set_depth_base(depth_base);
    di.set_depth_format(depth_fmt);
    WriteReg(gpu::Register::kRbDepthInfo, di.raw);

    gpu::RbModeControl mc{};
    mc.set_edram_mode(gpu::EdramMode::kColorDepth);
    WriteReg(gpu::Register::kRbModeControl, mc.raw);

    gpu::RbColorMask cm{};
    cm.set_write_mask(0U, 0xFU);
    WriteReg(gpu::Register::kRbColorMask, cm.raw);
    WriteReg(gpu::Register::kRbBlendControl0, 0x00010001U);
    WriteReg(gpu::Register::kRbClearColor, 0x00000000U);

    gpu::PaClVteCntl vte{};
    vte.set_vport_x_scale_ena(true);
    vte.set_vport_x_offset_ena(true);
    vte.set_vport_y_scale_ena(true);
    vte.set_vport_y_offset_ena(true);
    vte.set_vport_z_scale_ena(true);
    vte.set_vport_z_offset_ena(true);
    vte.set_vtx_w0_fmt(true);
    WriteReg(gpu::Register::kPaClVteCntl, vte.raw);

    gpu::PaClClipCntl clip{};
    clip.set_dx_clip_space_def(true);
    WriteReg(gpu::Register::kPaClClipCntl, clip.raw);

    WriteReg(gpu::Register::kPaScWindowScissorTl, 0U);
    WriteReg(gpu::Register::kPaScWindowScissorBr, ((h & 0x7FFFU) << 16U) | (w & 0x7FFFU));

    WriteReg(gpu::Register::kPaClVportXScale,
             std::bit_cast<std::uint32_t>(static_cast<float>(w) * 0.5F));
    WriteReg(gpu::Register::kPaClVportXOffset,
             std::bit_cast<std::uint32_t>(static_cast<float>(w) * 0.5F));
    WriteReg(gpu::Register::kPaClVportYScale,
             std::bit_cast<std::uint32_t>(-static_cast<float>(h) * 0.5F));
    WriteReg(gpu::Register::kPaClVportYOffset,
             std::bit_cast<std::uint32_t>(static_cast<float>(h) * 0.5F));
    WriteReg(gpu::Register::kPaClVportZScale, std::bit_cast<std::uint32_t>(1.0F));
    WriteReg(gpu::Register::kPaClVportZOffset, std::bit_cast<std::uint32_t>(0.0F));
  }

  void EmitResolveToGuest(std::uint32_t dest_phys, std::uint32_t w, std::uint32_t h,
                          gpu::ColorFormat dest_fmt, gpu::CopySampleSelect sample_sel,
                          std::int32_t exp_bias, bool clear_color, std::uint32_t clear_color_val,
                          bool copy_dest_array = false, std::uint32_t copy_dest_slice = 0U,
                          bool copy_dest_swap = true) {
    gpu::RbCopyControl cc{};
    cc.set_copy_command(gpu::CopyCommand::kRaw);
    cc.set_copy_src_select(0U);
    cc.set_copy_sample_select(sample_sel);
    cc.set_color_clear_enable(clear_color);
    cc.set_clear_mask(0xFU);
    WriteReg(gpu::Register::kRbCopyControl, cc.raw);

    WriteReg(gpu::Register::kRbCopyDestBase, dest_phys);

    gpu::RbCopyDestPitch dp{};
    dp.set_copy_dest_pitch(w);
    dp.set_copy_dest_height(h);
    WriteReg(gpu::Register::kRbCopyDestPitch, dp.raw);

    gpu::RbCopyDestInfo di{};
    di.set_copy_dest_endian(gpu::Endian::kNone);
    di.set_copy_dest_array(copy_dest_array);
    di.set_copy_dest_slice(copy_dest_slice);
    di.set_copy_dest_format(dest_fmt);
    di.set_copy_dest_exp_bias(exp_bias);
    di.set_copy_dest_swap(copy_dest_swap);
    WriteReg(gpu::Register::kRbCopyDestInfo, di.raw);

    WriteReg(gpu::Register::kRbClearColor, clear_color_val);

    gpu::RbModeControl mc{};
    mc.set_edram_mode(gpu::EdramMode::kCopy);
    WriteReg(gpu::Register::kRbModeControl, mc.raw);

    DrawAuto(gpu::PrimitiveType::kRectangleList, 3U);
  }

  void EmitXeSwapTiledRgba8(std::uint32_t fb_phys, std::uint32_t w, std::uint32_t h) {
    const std::array<std::uint32_t, gpu::pm4_xe_swap_fetch_words> fetch_words = {
        2U | ((w / 32U) << 22U) | (1U << 31U),
        static_cast<std::uint32_t>(gpu::TextureFormat::k_8_8_8_8) | (fb_phys & 0xFFFFF000U),
        ((w - 1U) & 0x1FFFU) | (((h - 1U) & 0x1FFFU) << 13U),
        gpu::PackTextureFetchSwizzle(0xA0AU),
        0U,
        static_cast<std::uint32_t>(gpu::TextureDimension::k2D) << 9U,
    };
    const auto pkt = gpu::Pm4MakeXeSwapPacket(fb_phys, w, h, fetch_words);
    words_.insert(words_.end(), pkt.begin(), pkt.end());
  }

  [[nodiscard]] bool Submit(memory::Memory& mem, gpu::CommandProcessor& cp,
                            std::uint32_t ib_phys) const {
    if (words_.empty()) {
      return false;
    }
    WriteBeWordsToPhysical(mem, ib_phys, words_);
    return cp.ExecuteIndirectBuffer(ib_phys, static_cast<std::uint32_t>(words_.size()));
  }

 private:
  std::vector<std::uint32_t> words_;
};

[[nodiscard]] std::array<std::uint8_t, 4U> SampleRgba8Golden(const std::vector<std::uint8_t>& rgba,
                                                             std::uint32_t w, std::uint32_t x,
                                                             std::uint32_t y) noexcept {
  const std::size_t off = (static_cast<std::size_t>(y) * w + x) * 4U;
  return {rgba[off + 0U], rgba[off + 1U], rgba[off + 2U], rgba[off + 3U]};
}

[[nodiscard]] bool PixelNearRgba(std::array<std::uint8_t, 4U> got, std::uint8_t er, std::uint8_t eg,
                                 std::uint8_t eb, std::uint8_t ea, int tol = 8) noexcept {
  return std::abs(static_cast<int>(got[0]) - static_cast<int>(er)) <= tol &&
         std::abs(static_cast<int>(got[1]) - static_cast<int>(eg)) <= tol &&
         std::abs(static_cast<int>(got[2]) - static_cast<int>(eb)) <= tol &&
         std::abs(static_cast<int>(got[3]) - static_cast<int>(ea)) <= tol;
}

[[nodiscard]] gpu::metal4::Metal4GraphicsConfig MakeLiveGoldenMetal4Config(std::uint32_t w,
                                                                           std::uint32_t h) {
  gpu::metal4::Metal4GraphicsConfig cfg{};
  cfg.default_width = w;
  cfg.default_height = h;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_mmio_hooks = false;
  cfg.enable_async_specialization = false;
  cfg.enable_readback_capture = true;
  cfg.enable_tier_b_rov = true;
  cfg.enable_mesh_pipelines = true;
  cfg.readback_mode = gpu::metal4::ReadbackMode::kFull;
  cfg.edram_rov_config.enable_cpu_readback = true;
  return cfg;
}

// ----------------------------------------------------------------------------
// Suite 3: hw_xenos_edram_alias
// ----------------------------------------------------------------------------
class GoldenMockCommandBackend final : public gpu::ICommandBackend {
 public:
  std::vector<gpu::DrawCallInfo> draws;
  std::vector<gpu::ResolveInfo> resolves;

  void OnShaderLoad(gpu::ShaderType, std::uint32_t, std::span<const std::uint32_t>) override {}
  void OnDraw(const gpu::DrawCallInfo& info) override { draws.push_back(info); }
  void OnResolve(const gpu::ResolveInfo& info) override { resolves.push_back(info); }
  void OnMemoryWrite(std::uint32_t, std::uint64_t, bool, gpu::Endian) override {}
  void OnEventWrite(std::uint32_t) override {}
  void OnSwap(std::uint32_t, std::uint32_t, std::uint32_t) override {}
};

[[nodiscard]] bool RunSuiteXenosEdramAlias(const toml::table& manifest, bool try_live_metal4,
                                           bool require_live_metal4, HwGoldenSuiteResult* suite_res,
                                           std::vector<std::uint32_t>* out_words,
                                           std::string* err) {
  std::vector<std::uint32_t> pm4_words;
  if (!ParseRequiredU32Array(manifest, "pm4_words", &pm4_words, err)) {
    return false;
  }
  if (!VerifyGoldenHelperShadersCompile(err)) {
    return false;
  }

  // 1. 10 MiB 80x16 eDRAM tile addressing
  const std::uint32_t total_edram_bytes = gpu::edram_tile_count * gpu::edram_tile_bytes;
  const std::uint32_t wrapped_tile = gpu::EdramTileIndex(2040U, 16U, 10U, 0U);
  const std::uint32_t color_off_79_15 = gpu::EdramColorTileOffset(79U, 15U);
  const std::uint32_t sample_off_85_19 = gpu::metal4::EdramSampleOffsetBytes(
      0U, 16U, 85U, 19U, 0U, gpu::MsaaSamples::k1X, false, false);

  // 2. 7e3 exhaustive 1,024-value round-trip + HDR pack/unpack
  std::uint32_t rt_7e3_pass = 0U;
  for (std::uint16_t bits = 0U; bits <= gpu::float_7e3_max_bits; ++bits) {
    if (gpu::Float32To7e3(gpu::Float7e3To32(bits)) == bits) {
      ++rt_7e3_pass;
    }
  }
  const auto subnormal_7e3_bits = std::bit_cast<std::uint32_t>(gpu::Float7e3To32(0x001U));
  const auto max_7e3_bits = std::bit_cast<std::uint32_t>(gpu::Float7e3To32(0x3FFU));
  const std::uint32_t packed_7e3_hdr =
      gpu::Pack7e3Rgb10A2(gpu::Float4{.x = 31.875F, .y = 1.0F, .z = 0.25F, .w = 1.0F});

  // 3. 20e4 (D24FS8) subnormal/normal round-trip + depth column 0..39 <-> 40..79 swap
  const std::uint32_t packed_d24fs8_norm = gpu::PackD24FS8(0.75F, 0xA5U);
  const float subnorm_20e4 = gpu::Float20e4To32(0x000001U);
  const std::uint32_t subnorm_20e4_rt = gpu::Float32To20e4(subnorm_20e4);
  const auto subnorm_20e4_f32_bits = std::bit_cast<std::uint32_t>(subnorm_20e4);
  const std::uint32_t depth_swap_col0_40 =
      (gpu::EdramDepthTileOffset(0U, 0U) << 16U) | gpu::EdramDepthTileOffset(40U, 0U);
  const std::uint32_t depth_swap_col39_79 =
      (gpu::EdramDepthTileOffset(39U, 15U) << 16U) | gpu::EdramDepthTileOffset(79U, 15U);

  // 4. 32-bpp AS_16_16_16_16 (10/12) vs 64-bpp (5/7/15) stride rules (Field Note #14)
  std::uint32_t bpp64_mask = 0U;
  for (std::uint32_t fmt = 0U; fmt < 16U; ++fmt) {
    if (gpu::IsColorRenderTargetFormat64Bpp(static_cast<gpu::ColorRenderTargetFormat>(fmt))) {
      bpp64_mask |= (1U << fmt);
    }
  }
  const std::uint32_t pitch_tiles_fmt10 =
      gpu::EdramSurfacePitchTiles(1280U, gpu::MsaaSamples::k1X,
                                  gpu::IsColorRenderTargetFormat64Bpp(
                                      gpu::ColorRenderTargetFormat::k_2_10_10_10_AS_16_16_16_16));
  const std::uint32_t pitch_tiles_fmt12 = gpu::EdramSurfacePitchTiles(
      1280U, gpu::MsaaSamples::k1X,
      gpu::IsColorRenderTargetFormat64Bpp(
          gpu::ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16));
  const std::uint32_t pitch_tiles_fmt7 = gpu::EdramSurfacePitchTiles(
      1280U, gpu::MsaaSamples::k1X,
      gpu::IsColorRenderTargetFormat64Bpp(gpu::ColorRenderTargetFormat::k_16_16_16_16_FLOAT));
  const std::uint32_t pitch_tiles_12_and_7 = (pitch_tiles_fmt12 << 16U) | pitch_tiles_fmt7;

  // 5. 10-bit 4-segment PWL gamma curve
  const auto pwl_knot_1_16 = std::bit_cast<std::uint32_t>(gpu::LinearToPwlGamma(0.0625F));
  const auto pwl_knot_1_8 = std::bit_cast<std::uint32_t>(gpu::LinearToPwlGamma(0.125F));
  const auto pwl_knot_1_2 = std::bit_cast<std::uint32_t>(gpu::LinearToPwlGamma(0.5F));
  std::array<std::uint32_t, 1024U> pwl_lut_q10{};
  for (std::uint32_t i = 0U; i < 1024U; ++i) {
    const float x = static_cast<float>(i) / 1023.0F;
    const float g = gpu::LinearToPwlGamma(x);
    const float lin_rt = gpu::PwlGammaToLinear(g);
    const auto q_g = static_cast<std::uint32_t>(std::lround(g * 1023.0F));
    const auto q_rt = static_cast<std::uint32_t>(std::lround(lin_rt * 1023.0F));
    pwl_lut_q10[i] = (q_g << 16U) | q_rt;
  }
  const std::uint32_t pwl_table_crc = ComputeBigEndianWordsCrc32(pwl_lut_q10);

  // 6. PM4 RB_MODECONTROL / RB_SURFACE_INFO / RB_COLOR_INFO / RB_COPY_CONTROL + Two-Tier tracker
  memory::Memory mem;
  if (!mem.Initialize(memory::MemoryConfig{.protect_zero = true})) {
    *err = "Failed to initialize Memory for CommandProcessor";
    return false;
  }
  const std::uint32_t ib_guest =
      mem.AllocatePhysical(0x10000U, 4096U, memory::PageAccess::kReadWrite);
  if (ib_guest == 0U) {
    *err = "Failed to allocate guest PM4 indirect buffer";
    return false;
  }
  for (std::size_t i = 0U; i < pm4_words.size(); ++i) {
    mem.Write<std::uint32_t>(ib_guest + static_cast<std::uint32_t>(i * 4U), pm4_words[i]);
  }

  GoldenMockCommandBackend mock_backend;
  gpu::CommandProcessor cp(&mem, &mock_backend);
  const std::uint32_t ib_phys = memory::Memory::PhysicalMirrorToPhysical(ib_guest);
  if (!cp.ExecuteIndirectBuffer(ib_phys, static_cast<std::uint32_t>(pm4_words.size()))) {
    *err = "CommandProcessor::ExecuteIndirectBuffer failed on eDRAM PM4 stream";
    return false;
  }
  if (mock_backend.draws.size() != 1U || mock_backend.resolves.size() != 1U) {
    *err = "Expected 1 draw and 1 resolve from PM4 stream";
    return false;
  }

  gpu::EdramTileTracker tracker;
  gpu::EdramPassDesc pass_a{};
  pass_a.color_targets[0] = gpu::EdramSurfaceDesc{
      .active = true,
      .edram_base = 0U,
      .pitch_pixels = 1280U,
      .height_pixels = 720U,
      .msaa_samples = gpu::MsaaSamples::k1X,
      .color_format = gpu::ColorRenderTargetFormat::k_2_10_10_10_FLOAT,
  };
  pass_a.depth_target = gpu::EdramSurfaceDesc{
      .active = true,
      .is_depth = true,
      .edram_base = 720U,
      .pitch_pixels = 1280U,
      .height_pixels = 720U,
      .msaa_samples = gpu::MsaaSamples::k1X,
      .depth_format = gpu::DepthRenderTargetFormat::kD24FS8,
  };
  const gpu::EdramTier tier1 = tracker.BeginRenderPass(pass_a);

  // Overlapping depth->color alias at base 720 escalates to Tier-B ROV!
  gpu::EdramPassDesc pass_alias{};
  pass_alias.color_targets[0] = pass_a.color_targets[0];
  pass_alias.color_targets[0].edram_base = 720U;
  gpu::EdramEscalationReason esc_reason = gpu::EdramEscalationReason::kNone;
  const gpu::EdramTier tier2 = tracker.BeginRenderPass(pass_alias, &esc_reason);
  tracker.ClearSurface(pass_alias.color_targets[0]);
  const gpu::EdramTier tier3 = tracker.BeginRenderPass(pass_a);

  const auto& res_info = mock_backend.resolves[0];
  const std::uint32_t cp_counts = (static_cast<std::uint32_t>(mock_backend.draws.size()) << 16U) |
                                  static_cast<std::uint32_t>(mock_backend.resolves.size());
  const std::uint32_t cp_formats =
      (static_cast<std::uint32_t>(res_info.source_color_info.color_format()) << 16U) |
      static_cast<std::uint32_t>(res_info.copy_dest_info.copy_dest_format());
  const std::uint32_t tier_transitions =
      (static_cast<std::uint32_t>(tier1) << 24U) | (static_cast<std::uint32_t>(tier2) << 16U) |
      (static_cast<std::uint32_t>(tier3) << 8U) | (static_cast<std::uint32_t>(esc_reason) & 0xFFU);

  // 7. Real PM4 -> Metal4GraphicsSystem live GPU verification (--gpu=metal4)
  const LiveMetal4ProbeStatus probe =
      ProbeLiveMetal4ForGolden(try_live_metal4, require_live_metal4, suite_res, err);
  if (probe == LiveMetal4ProbeStatus::kUnavailableRequiredFail) {
    return false;
  }
  if (probe == LiveMetal4ProbeStatus::kReady) {
    constexpr std::uint32_t k_w = 64U;
    constexpr std::uint32_t k_h = 64U;
    gpu::metal4::Metal4GraphicsSystem gpu(MakeLiveGoldenMetal4Config(k_w, k_h));
    if (!gpu.Initialize(&mem)) {
      *err = "Suite 3: Metal4GraphicsSystem::Initialize failed";
      return false;
    }

    const std::uint32_t scratch_va =
        mem.AllocatePhysical(0x80000U, 4096U, memory::PageAccess::kReadWrite);
    if (scratch_va == 0U) {
      gpu.Shutdown();
      *err = "Suite 3: failed to allocate live Metal 4 guest buffers";
      return false;
    }
    const std::uint32_t base_phys = memory::Memory::PhysicalMirrorToPhysical(scratch_va);
    const std::uint32_t vs_phys = base_phys + 0x00000U;
    const std::uint32_t ps_phys = base_phys + 0x01000U;
    const std::uint32_t vb_phys = base_phys + 0x02000U;
    const std::uint32_t ib1_phys = base_phys + 0x04000U;
    const std::uint32_t ib2_phys = base_phys + 0x06000U;
    const std::uint32_t fb_a_phys = base_phys + 0x10000U;
    const std::uint32_t fb_b_phys = base_phys + 0x20000U;

    const auto vs = BuildGoldenPosColorVsUcode(0U);
    const auto ps = BuildGoldenPassThroughPsUcode();
    WriteBeWordsToPhysical(mem, vs_phys, vs);
    WriteBeWordsToPhysical(mem, ps_phys, ps);

    const std::array<float, 24U> verts = {
        -1.0F, 1.0F,  0.5F,  1.0F, 0.75F, 0.50F, 0.25F, 1.0F, 3.0F,  1.0F,  0.5F,  1.0F,
        0.75F, 0.50F, 0.25F, 1.0F, -1.0F, -3.0F, 0.5F,  1.0F, 0.75F, 0.50F, 0.25F, 1.0F,
    };
    WriteBeFloatsToPhysical(mem, vb_phys, verts);
    std::memset(mem.TranslatePhysical(fb_a_phys), 0, k_w * k_h * 4U);
    std::memset(mem.TranslatePhysical(fb_b_phys), 0, k_w * k_h * 4U);

    // PM4 Stream 1: Tier-A k_2_10_10_10_FLOAT (7e3) draw + RB_COPY_CONTROL resolve + PM4_XE_SWAP.
    GoldenPm4StreamBuilder pm4;
    pm4.ImLoad(gpu::ShaderType::kVertex, vs_phys, static_cast<std::uint32_t>(vs.size()));
    pm4.ImLoad(gpu::ShaderType::kPixel, ps_phys, static_cast<std::uint32_t>(ps.size()));
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_2_10_10_10_FLOAT,
                               gpu::MsaaSamples::k1X, /*color_base=*/0U, /*depth_base=*/512U,
                               gpu::DepthRenderTargetFormat::kD24FS8);
    pm4.WriteVertexFetchConst(0U, vb_phys, static_cast<std::uint32_t>(verts.size()),
                              gpu::Endian::k8in32);
    pm4.DrawAuto(gpu::PrimitiveType::kTriangleList, 3U);
    pm4.EmitResolveToGuest(fb_a_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                           gpu::CopySampleSelect::kSample0, 0, false, 0U);
    pm4.EmitXeSwapTiledRgba8(fb_a_phys, k_w, k_h);

    std::vector<std::uint8_t> rgba_a;
    if (!pm4.Submit(mem, *gpu.command_processor(), ib1_phys) ||
        !gpu.ReadbackLastFrameRGBA8(&rgba_a)) {
      gpu.Shutdown();
      *err = "Suite 3: live Metal 4 PM4 Tier-A 7e3 draw/resolve failed";
      return false;
    }
    const auto px_a = SampleRgba8Golden(rgba_a, k_w, 32U, 32U);
    if (!PixelNearRgba(px_a, 191U, 128U, 64U, 255U, 10)) {
      gpu.Shutdown();
      *err = "Suite 3: live Metal 4 PM4 Tier-A 7e3 resolved pixel mismatch";
      return false;
    }

    // PM4 Stream 2: Overlapping color_base=0 & depth_base=0 escalates to Tier-B ROV!
    pm4.Clear();
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                               gpu::MsaaSamples::k1X, /*color_base=*/0U, /*depth_base=*/0U,
                               gpu::DepthRenderTargetFormat::kD24FS8);
    gpu::RbDepthControl dc{};
    dc.set_z_enable(true);
    dc.set_z_write_enable(true);
    dc.set_z_func(gpu::CompareFunction::kAlways);
    pm4.WriteReg(gpu::Register::kRbDepthControl, dc.raw);
    pm4.DrawAuto(gpu::PrimitiveType::kTriangleList, 3U);
    pm4.EmitResolveToGuest(fb_b_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                           gpu::CopySampleSelect::kSample0, 0, false, 0U);
    pm4.EmitXeSwapTiledRgba8(fb_b_phys, k_w, k_h);

    std::vector<std::uint8_t> rgba_b;
    if (!pm4.Submit(mem, *gpu.command_processor(), ib2_phys) ||
        !gpu.ReadbackLastFrameRGBA8(&rgba_b)) {
      gpu.Shutdown();
      *err = "Suite 3: live Metal 4 PM4 Tier-B ROV alias draw/resolve failed";
      return false;
    }
    const auto px_b = SampleRgba8Golden(rgba_b, k_w, 32U, 32U);
    const auto stats = gpu.Stats();
    if (!PixelNearRgba(px_b, 191U, 128U, 64U, 255U, 10) || stats.draws_executed < 2U ||
        stats.resolves_executed < 2U || stats.tier_b_passes < 1U) {
      gpu.Shutdown();
      *err = "Suite 3: live Metal 4 PM4 Tier-B ROV escalation/pixel parity mismatch";
      return false;
    }

    // Verify bit-exact 7e3 HDR + 20e4 depth column-swap directly in Metal4GraphicsSystem's ROV!
    auto* mctx = gpu.context();
    auto* rov = gpu.edram_rov_engine();
    if (mctx == nullptr || rov == nullptr || !mctx->BeginFrame()) {
      gpu.Shutdown();
      *err = "Suite 3: failed to begin Metal 4 ROV bit-exact check frame";
      return false;
    }
    gpu.barrier_tracker()->BeginCommandBuffer();
    gpu::metal4::EdramRovClearRequest clr{};
    clr.rect_x = 0U;
    clr.rect_y = 0U;
    clr.rect_width = 80U;
    clr.rect_height = 16U;
    clr.msaa_samples = gpu::MsaaSamples::k1X;
    clr.clear_color = true;
    clr.color_edram_base = 0U;
    clr.color_pitch_tiles = 1U;
    clr.color_format = gpu::ColorRenderTargetFormat::k_2_10_10_10_FLOAT;
    clr.clear_color_value = {31.875F, 1.0F, 0.25F, 1.0F};
    clr.clear_depth = true;
    clr.clear_stencil = true;
    clr.depth_edram_base = 1U;
    clr.depth_pitch_tiles = 1U;
    clr.depth_format = gpu::DepthRenderTargetFormat::kD24FS8;
    clr.clear_depth_value = 0.75F;
    clr.clear_stencil_value = 0xA5U;
    const bool enc_ok = rov->EncodeRovClear(clr);
    gpu.barrier_tracker()->EndCommandBuffer();
    const std::uint64_t fence = mctx->EndAndCommitFrame();
    const bool wait_ok = (fence != 0U) && mctx->WaitForFence(fence, 5000U);
    const std::uint32_t gpu_c0 = rov->ReadRawEdramWord(0U);
    const std::uint32_t gpu_d_col0 =
        rov->ReadRawEdramWord(gpu::edram_tile_bytes + gpu::EdramDepthTileOffset(0U, 0U));
    gpu.Shutdown();

    if (!enc_ok || !wait_ok || gpu_c0 != packed_7e3_hdr || gpu_d_col0 != packed_d24fs8_norm) {
      *err = "Suite 3: live Metal 4.1 ROV eDRAM 7e3 / 20e4 column-swap parity mismatch";
      return false;
    }

    std::uint32_t gpu_crc = 0xFFFFFFFFU;
    gpu_crc = UpdateCrc32(
        gpu_crc, std::span<const std::uint8_t>(mem.TranslatePhysical(fb_a_phys), k_w * k_h * 4U));
    gpu_crc = UpdateCrc32(
        gpu_crc, std::span<const std::uint8_t>(mem.TranslatePhysical(fb_b_phys), k_w * k_h * 4U));
    suite_res->live_gpu_crc32 = ~gpu_crc;
    suite_res->live_gpu_parity_passed = true;
  }

  const std::array<std::uint32_t, 24U> results = {
      total_edram_bytes,
      wrapped_tile,
      color_off_79_15,
      sample_off_85_19,
      rt_7e3_pass,
      subnormal_7e3_bits,
      max_7e3_bits,
      packed_7e3_hdr,
      packed_d24fs8_norm,
      (subnorm_20e4_rt << 16U) | 0x005AU,
      subnorm_20e4_f32_bits,
      depth_swap_col0_40,
      depth_swap_col39_79,
      bpp64_mask,
      pitch_tiles_fmt10,
      pitch_tiles_12_and_7,
      pwl_knot_1_16,
      pwl_knot_1_8,
      pwl_knot_1_2,
      pwl_table_crc,
      cp_counts,
      res_info.copy_dest_base_phys,
      cp_formats,
      tier_transitions,
  };
  out_words->assign(results.begin(), results.end());
  return true;
}

// ----------------------------------------------------------------------------
// Suite 4: hw_xenos_msaa_centroid
// ----------------------------------------------------------------------------
[[nodiscard]] bool RunSuiteXenosMsaaCentroid(const toml::table& manifest, bool try_live_metal4,
                                             bool require_live_metal4,
                                             HwGoldenSuiteResult* suite_res,
                                             std::vector<std::uint32_t>* out_words,
                                             std::string* err) {
  std::vector<std::uint32_t> ps_ucode_words;
  if (!ParseRequiredU32Array(manifest, "ps_ucode_words", &ps_ucode_words, err)) {
    return false;
  }

  const auto pos1x = gpu::GetXenosMsaaSamplePositions(gpu::MsaaSamples::k1X);
  const auto pos2x = gpu::GetXenosMsaaSamplePositions(gpu::MsaaSamples::k2X);
  const auto pos4x = gpu::GetXenosMsaaSamplePositions(gpu::MsaaSamples::k4X);
  if (pos1x.size() != 1U || pos2x.size() != 2U || pos4x.size() != 4U) {
    *err = "Unexpected MSAA sample position table count";
    return false;
  }

  const auto q16 = [](float v) noexcept -> std::uint32_t {
    return static_cast<std::uint32_t>(std::lround(v * 16.0F)) & 0xFFU;
  };
  const std::uint32_t s1x_q16 = (q16(pos1x[0].x) << 8U) | q16(pos1x[0].y);
  const std::uint32_t s2x_q16 = (q16(pos2x[0].x) << 24U) | (q16(pos2x[0].y) << 16U) |
                                (q16(pos2x[1].x) << 8U) | q16(pos2x[1].y);
  const std::uint32_t s4x_01_q16 = (q16(pos4x[0].x) << 24U) | (q16(pos4x[0].y) << 16U) |
                                   (q16(pos4x[1].x) << 8U) | q16(pos4x[1].y);
  const std::uint32_t s4x_23_q16 = (q16(pos4x[2].x) << 24U) | (q16(pos4x[2].y) << 16U) |
                                   (q16(pos4x[3].x) << 8U) | q16(pos4x[3].y);

  const auto pack_dim = [](gpu::EdramTileSize d) noexcept -> std::uint32_t {
    return (d.width_px << 16U) | d.height_px;
  };
  const std::uint32_t dim_1x_32 = pack_dim(gpu::EdramTileDimensions(gpu::MsaaSamples::k1X, false));
  const std::uint32_t dim_1x_64 = pack_dim(gpu::EdramTileDimensions(gpu::MsaaSamples::k1X, true));
  const std::uint32_t dim_2x_32 = pack_dim(gpu::EdramTileDimensions(gpu::MsaaSamples::k2X, false));
  const std::uint32_t dim_4x_32 = pack_dim(gpu::EdramTileDimensions(gpu::MsaaSamples::k4X, false));
  const std::uint32_t dim_4x_64 = pack_dim(gpu::EdramTileDimensions(gpu::MsaaSamples::k4X, true));

  const std::uint32_t off_2x_s01 =
      (gpu::metal4::EdramSampleOffsetBytes(0U, 16U, 0U, 0U, 0U, gpu::MsaaSamples::k2X, false, false)
       << 16U) |
      gpu::metal4::EdramSampleOffsetBytes(0U, 16U, 0U, 0U, 1U, gpu::MsaaSamples::k2X, false, false);
  const std::uint32_t off_4x_s23 =
      (gpu::metal4::EdramSampleOffsetBytes(0U, 32U, 0U, 0U, 2U, gpu::MsaaSamples::k4X, false, false)
       << 16U) |
      gpu::metal4::EdramSampleOffsetBytes(0U, 32U, 0U, 0U, 3U, gpu::MsaaSamples::k4X, false, false);

  // SQ_INTERPOLATOR_CNTL + SQ_CONTEXT_MISC + RB_SURFACE_INFO qualifier derivation & MSL 4.1
  // ([31:16] = sampling_pattern, [15:0] = param_shade).
  gpu::RegisterFile regs;
  regs.Write(gpu::Register::kSqInterpolatorCntl, (0xFFFCU << 16U) | 0xFFFEU);
  const auto m_1x = gpu::ucode::ComputeInterpolatorQualifierMasks(regs);

  regs.Write(gpu::Register::kRbSurfaceInfo, static_cast<std::uint32_t>(gpu::MsaaSamples::k4X)
                                                << 16U);
  gpu::SqContextMisc misc{};
  misc.set_sc_sample_cntl(2U);  // kCentroidsAndCenters
  regs.Write(gpu::Register::kSqContextMisc, misc.raw);
  regs.Write(gpu::Register::kSqInterpolatorCntl, (0xFFFAU << 16U) | 0xFFFCU);
  const auto m_4x_mixed = gpu::ucode::ComputeInterpolatorQualifierMasks(regs);

  regs.Write(gpu::Register::kSqContextMisc, 0U);  // kCentroidsOnly
  const auto m_4x_all = gpu::ucode::ComputeInterpolatorQualifierMasks(regs);

  gpu::ucode::EmitOptions emit_opts{};
  emit_opts.interpolator_flat_mask = 0x0001U;
  emit_opts.interpolator_centroid_mask = 0x0002U;
  const auto compiled =
      gpu::ucode::CompileUcodeToMsl4(ps_ucode_words, gpu::ucode::ShaderType::kPixel, emit_opts);
  if (!compiled.ok) {
    *err = "CompileUcodeToMsl4 failed on Suite 4 PS: " + compiled.error;
    return false;
  }
  const bool has_flat_0 =
      compiled.msl_source.find("float4 interp0 [[user(interp0), flat]];") != std::string::npos;
  const bool has_centroid_1 =
      compiled.msl_source.find("float4 interp1 [[user(interp1), centroid_perspective]];") !=
      std::string::npos;
  const bool has_smooth_2 =
      compiled.msl_source.find("float4 interp2 [[user(interp2)]];") != std::string::npos;
  const std::uint32_t msl_qual_flags =
      (has_flat_0 ? 1U : 0U) | (has_centroid_1 ? 2U : 0U) | (has_smooth_2 ? 4U : 0U);

  // MSAA 7e3 resolve sample filter + exp_bias evaluation
  const std::array<std::uint32_t, 4U> raw_samples = {
      gpu::Pack7e3Rgb10A2(gpu::Float4{.x = 0.5F, .y = 1.0F, .z = 2.0F, .w = 1.0F}),
      gpu::Pack7e3Rgb10A2(gpu::Float4{.x = 1.5F, .y = 3.0F, .z = 4.0F, .w = 1.0F}),
      gpu::Pack7e3Rgb10A2(gpu::Float4{.x = 2.5F, .y = 5.0F, .z = 6.0F, .w = 1.0F}),
      gpu::Pack7e3Rgb10A2(gpu::Float4{.x = 3.5F, .y = 7.0F, .z = 8.0F, .w = 1.0F}),
  };
  const auto eval_resolve_red = [&](gpu::CopySampleSelect sel, std::int32_t exp_bias) -> float {
    const auto s0 = gpu::Unpack7e3Rgb10A2(raw_samples[0]).x;
    const auto s1 = gpu::Unpack7e3Rgb10A2(raw_samples[1]).x;
    const auto s2 = gpu::Unpack7e3Rgb10A2(raw_samples[2]).x;
    const auto s3 = gpu::Unpack7e3Rgb10A2(raw_samples[3]).x;
    float v = s0;
    switch (sel) {
      case gpu::CopySampleSelect::kSample0:
        v = s0;
        break;
      case gpu::CopySampleSelect::kSample1:
        v = s1;
        break;
      case gpu::CopySampleSelect::kSample2:
        v = s2;
        break;
      case gpu::CopySampleSelect::kSample3:
        v = s3;
        break;
      case gpu::CopySampleSelect::kAverage2Samples01:
        v = 0.5F * (s0 + s1);
        break;
      case gpu::CopySampleSelect::kAverage2Samples23:
        v = 0.5F * (s2 + s3);
        break;
      case gpu::CopySampleSelect::kAverage4Samples:
        v = 0.25F * (s0 + s1 + s2 + s3);
        break;
    }
    return std::ldexp(v, exp_bias);
  };

  // Real PM4 -> Metal4GraphicsSystem live 4x MSAA + flat/centroid PS verification (--gpu=metal4)
  const LiveMetal4ProbeStatus probe =
      ProbeLiveMetal4ForGolden(try_live_metal4, require_live_metal4, suite_res, err);
  if (probe == LiveMetal4ProbeStatus::kUnavailableRequiredFail) {
    return false;
  }
  if (probe == LiveMetal4ProbeStatus::kReady) {
    constexpr std::uint32_t k_w = 64U;
    constexpr std::uint32_t k_h = 64U;
    memory::Memory mem;
    if (!mem.Initialize(memory::MemoryConfig{.protect_zero = true})) {
      *err = "Suite 4: failed to initialize Memory for live Metal 4";
      return false;
    }
    gpu::metal4::Metal4GraphicsSystem gpu(MakeLiveGoldenMetal4Config(k_w, k_h));
    if (!gpu.Initialize(&mem)) {
      *err = "Suite 4: Metal4GraphicsSystem::Initialize failed";
      return false;
    }
    const std::uint32_t scratch_va =
        mem.AllocatePhysical(0x40000U, 4096U, memory::PageAccess::kReadWrite);
    if (scratch_va == 0U) {
      gpu.Shutdown();
      *err = "Suite 4: failed to allocate live Metal 4 guest buffers";
      return false;
    }
    const std::uint32_t base_phys = memory::Memory::PhysicalMirrorToPhysical(scratch_va);
    const std::uint32_t vs_phys = base_phys + 0x00000U;
    const std::uint32_t ps_phys = base_phys + 0x01000U;
    const std::uint32_t vb_phys = base_phys + 0x02000U;
    const std::uint32_t ib_phys = base_phys + 0x04000U;
    const std::uint32_t fb_phys = base_phys + 0x10000U;

    const auto vs = BuildGoldenPos3InterpVsUcode(0U);
    WriteBeWordsToPhysical(mem, vs_phys, vs);
    WriteBeWordsToPhysical(mem, ps_phys, ps_ucode_words);

    // 3 vertices x 16 floats: pos + interp0(flat R=0.25) + interp1(centroid G=0.50) +
    // interp2(smooth B=0.75); manifest ps_ucode_words outputs oC0 = interp0 + interp1 + interp2.
    const std::array<float, 48U> verts = {
        -1.0F, 1.0F,  0.5F,  1.0F, 0.25F, 0.0F,  0.0F,  1.0F, 0.0F,  0.50F, 0.0F,  0.0F,
        0.0F,  0.0F,  0.75F, 0.0F, 3.0F,  1.0F,  0.5F,  1.0F, 0.25F, 0.0F,  0.0F,  1.0F,
        0.0F,  0.50F, 0.0F,  0.0F, 0.0F,  0.0F,  0.75F, 0.0F, -1.0F, -3.0F, 0.5F,  1.0F,
        0.25F, 0.0F,  0.0F,  1.0F, 0.0F,  0.50F, 0.0F,  0.0F, 0.0F,  0.0F,  0.75F, 0.0F,
    };
    WriteBeFloatsToPhysical(mem, vb_phys, verts);
    std::memset(mem.TranslatePhysical(fb_phys), 0, k_w * k_h * 4U);

    GoldenPm4StreamBuilder pm4;
    pm4.ImLoad(gpu::ShaderType::kVertex, vs_phys, static_cast<std::uint32_t>(vs.size()));
    pm4.ImLoad(gpu::ShaderType::kPixel, ps_phys, static_cast<std::uint32_t>(ps_ucode_words.size()));
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                               gpu::MsaaSamples::k4X, /*color_base=*/0U, /*depth_base=*/512U,
                               gpu::DepthRenderTargetFormat::kD24S8);
    gpu::SqContextMisc live_misc{};
    live_misc.set_sc_sample_cntl(2U);  // kCentroidsAndCenters
    pm4.WriteReg(gpu::Register::kSqContextMisc, live_misc.raw);
    pm4.WriteReg(gpu::Register::kSqInterpolatorCntl, (0xFFFCU << 16U) | 0xFFFEU);
    pm4.WriteVertexFetchConst(0U, vb_phys, static_cast<std::uint32_t>(verts.size()),
                              gpu::Endian::k8in32);
    pm4.DrawAuto(gpu::PrimitiveType::kTriangleList, 3U);
    pm4.EmitResolveToGuest(fb_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                           gpu::CopySampleSelect::kAverage4Samples, 0, false, 0U);
    pm4.EmitXeSwapTiledRgba8(fb_phys, k_w, k_h);

    std::vector<std::uint8_t> rgba;
    const bool submit_ok = pm4.Submit(mem, *gpu.command_processor(), ib_phys);
    const bool read_ok = submit_ok && gpu.ReadbackLastFrameRGBA8(&rgba);
    const auto stats = gpu.Stats();
    gpu.Shutdown();

    if (!submit_ok || !read_ok || stats.draws_executed < 1U || stats.resolves_executed < 1U) {
      *err = "Suite 4: live Metal 4 PM4 4x MSAA draw/resolve failed";
      return false;
    }
    const auto px = SampleRgba8Golden(rgba, k_w, 32U, 32U);
    if (!PixelNearRgba(px, 64U, 128U, 191U, 255U, 10)) {
      *err = "Suite 4: live Metal 4 PM4 4x MSAA flat/centroid resolved pixel mismatch";
      return false;
    }
    suite_res->live_gpu_crc32 =
        ComputeCrc32(std::span<const std::uint8_t>(mem.TranslatePhysical(fb_phys), k_w * k_h * 4U));
    suite_res->live_gpu_parity_passed = true;
  }

  const std::array<std::uint32_t, 20U> results = {
      s1x_q16,
      s2x_q16,
      s4x_01_q16,
      s4x_23_q16,
      dim_1x_32,
      dim_1x_64,
      dim_2x_32,
      dim_4x_32,
      dim_4x_64,
      off_2x_s01,
      off_4x_s23,
      (static_cast<std::uint32_t>(m_1x.flat_mask) << 16U) | m_1x.centroid_mask,
      (static_cast<std::uint32_t>(m_4x_mixed.flat_mask) << 16U) | m_4x_mixed.centroid_mask,
      (static_cast<std::uint32_t>(m_4x_all.flat_mask) << 16U) | m_4x_all.centroid_mask,
      msl_qual_flags,
      std::bit_cast<std::uint32_t>(eval_resolve_red(gpu::CopySampleSelect::kSample1, 0)),
      std::bit_cast<std::uint32_t>(eval_resolve_red(gpu::CopySampleSelect::kAverage2Samples01, 0)),
      std::bit_cast<std::uint32_t>(eval_resolve_red(gpu::CopySampleSelect::kAverage2Samples23, 0)),
      std::bit_cast<std::uint32_t>(eval_resolve_red(gpu::CopySampleSelect::kAverage4Samples, 0)),
      std::bit_cast<std::uint32_t>(eval_resolve_red(gpu::CopySampleSelect::kAverage4Samples, 1)),
  };
  out_words->assign(results.begin(), results.end());
  return true;
}

// ----------------------------------------------------------------------------
// Suite 5: hw_xenos_alu_cube_kill
// ----------------------------------------------------------------------------
[[nodiscard]] std::array<float, 4U> EvalXenosCubeRef(std::array<float, 4U> a,
                                                     std::array<float, 4U> b) noexcept {
  const float ax = std::fabs(a[2]);
  const float ay = std::fabs(a[3]);
  const float az = std::fabs(a[0]);
  if (az >= ax && az >= ay) {
    const float face = (a[0] < 0.0F) ? 5.0F : 4.0F;
    const float sc = (a[0] < 0.0F) ? -b[1] : b[1];
    return {-b[0], sc, 2.0F * a[0], face};
  }
  if (ay >= ax) {
    const float face = (a[3] < 0.0F) ? 3.0F : 2.0F;
    const float tc = (a[3] < 0.0F) ? -b[2] : b[2];
    return {tc, b[1], 2.0F * a[3], face};
  }
  const float face = (a[2] < 0.0F) ? 1.0F : 0.0F;
  const float sc = (a[2] < 0.0F) ? b[2] : -b[2];
  return {-b[0], sc, 2.0F * a[2], face};
}

[[nodiscard]] std::array<float, 3U> EvalXenosCubeFaceUvToDirRef(float s_biased, float t_biased,
                                                                float face_id) noexcept {
  const float u = (s_biased - 1.5F) * 2.0F;
  const float v = (t_biased - 1.5F) * 2.0F;
  const float safe_face = std::isfinite(face_id) ? face_id : 0.0F;
  const auto face =
      static_cast<std::uint32_t>(std::clamp(std::floor(safe_face + 0.5F), 0.0F, 5.0F));
  switch (face) {
    case 0U:
      return {1.0F, -v, -u};
    case 1U:
      return {-1.0F, -v, u};
    case 2U:
      return {u, 1.0F, v};
    case 3U:
      return {u, -1.0F, -v};
    case 4U:
      return {u, -v, 1.0F};
    default:
      return {-u, -v, -1.0F};
  }
}

[[nodiscard]] bool RunSuiteXenosAluCubeKill(const toml::table& manifest, bool try_live_metal4,
                                            bool require_live_metal4,
                                            HwGoldenSuiteResult* suite_res,
                                            std::vector<std::uint32_t>* out_words,
                                            std::string* err) {
  std::vector<std::uint32_t> cf_addr_vs_words;
  std::vector<std::uint32_t> alu_cube_kill_ps_words;
  if (!ParseRequiredU32Array(manifest, "cf_addr_vs_words", &cf_addr_vs_words, err) ||
      !ParseRequiredU32Array(manifest, "alu_cube_kill_ps_words", &alu_cube_kill_ps_words, err)) {
    return false;
  }

  // 1. Additive EncodeAluSwizzle invariants (Field Note #5)
  using gpu::ucode::SwizzleChannel;
  const std::uint8_t swiz_xyzw = gpu::ucode::EncodeAluSwizzle(
      {SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ, SwizzleChannel::kW});
  const std::uint8_t swiz_xxxx = gpu::ucode::EncodeAluSwizzle(
      {SwizzleChannel::kX, SwizzleChannel::kX, SwizzleChannel::kX, SwizzleChannel::kX});
  const std::uint8_t swiz_zyxw = gpu::ucode::EncodeAluSwizzle(
      {SwizzleChannel::kZ, SwizzleChannel::kY, SwizzleChannel::kX, SwizzleChannel::kW});
  const std::uint8_t swiz_wwww = gpu::ucode::EncodeAluSwizzle(
      {SwizzleChannel::kW, SwizzleChannel::kW, SwizzleChannel::kW, SwizzleChannel::kW});
  const std::uint32_t swiz_packed = (static_cast<std::uint32_t>(swiz_xyzw) << 24U) |
                                    (static_cast<std::uint32_t>(swiz_xxxx) << 16U) |
                                    (static_cast<std::uint32_t>(swiz_zyxw) << 8U) |
                                    static_cast<std::uint32_t>(swiz_wwww);

  // 2. CF word 1 bit 11 AddressingMode (0 = kAbsolute, 1 = kRelative, Field Note #19)
  const auto cf_pair = gpu::ucode::UnpackControlFlowPair(gpu::ucode::RawInstructionSlot{
      .dword_0 = cf_addr_vs_words[3],
      .dword_1 = cf_addr_vs_words[4],
      .dword_2 = cf_addr_vs_words[5],
  });
  const auto cf_abs = gpu::ucode::DecodeControlFlow(cf_pair[0]);
  const auto cf_rel = gpu::ucode::DecodeControlFlow(gpu::ucode::RawControlFlowWord{
      .dword_0 = 0x00004007U,
      .dword_1 = static_cast<std::uint16_t>(0xB800U),
  });
  const auto vs_compiled =
      gpu::ucode::CompileUcodeToMsl4(cf_addr_vs_words, gpu::ucode::ShaderType::kVertex);
  if (!vs_compiled.ok) {
    *err = "CompileUcodeToMsl4 failed on raw XDK CF addressing VS: " + vs_compiled.error;
    return false;
  }
  const bool vs_structured_clean = (vs_compiled.msl_source.find("cf_pc") == std::string::npos) &&
                                   (vs_compiled.msl_source.find("else {") != std::string::npos);
  const std::uint32_t cf_addr_flags = (static_cast<std::uint32_t>(cf_abs.addressing_mode) << 16U) |
                                      (static_cast<std::uint32_t>(cf_rel.addressing_mode) << 8U) |
                                      (vs_structured_clean ? 1U : 0U);

  // 3. Decode -> Analyze -> EmitMsl4 on raw hex PS (cube + tfetchCube + addsc0/subsc0/mulsc1 +
  //    eM0..eM3 + zero-write-mask kill_gt) in both Tier-A and Tier-B ROV modes!
  const auto dec_res =
      gpu::ucode::DecodeShader(alu_cube_kill_ps_words, gpu::ucode::ShaderType::kPixel);
  if (!dec_res.ok) {
    *err = "UcodeDecoder::DecodeShader failed on Suite 5 PS: " + dec_res.error;
    return false;
  }
  const auto lift_no_opt = gpu::ucode::AnalyzeAndLiftShader(
      dec_res.shader, gpu::ucode::AnalyzeOptions{.run_optimizations = false});
  const auto lift_opt = gpu::ucode::AnalyzeAndLiftShader(
      dec_res.shader, gpu::ucode::AnalyzeOptions{.run_optimizations = true});
  if (!lift_no_opt.ok || !lift_opt.ok) {
    *err = "UcodeAnalyzer::AnalyzeAndLiftShader failed on Suite 5 PS";
    return false;
  }
  const auto emit_tier_a = gpu::ucode::EmitMsl4(lift_no_opt.module);
  const auto emit_tier_a_opt = gpu::ucode::EmitMsl4(lift_opt.module);
  gpu::ucode::EmitOptions rov_opts{};
  rov_opts.rov_edram_mode = true;
  const auto emit_tier_b = gpu::ucode::EmitMsl4(lift_opt.module, rov_opts);
  if (!emit_tier_a.ok || !emit_tier_a_opt.ok || !emit_tier_b.ok) {
    *err = "Msl4Emitter::EmitMsl4 failed on Suite 5 PS";
    return false;
  }

  // Verify scalar-const W/X lane convention (addsc0, subsc0, mulsc1)
  const bool has_addsc0 =
      emit_tier_a.msl_source.find("(float_consts[254].z + r[2].y)") != std::string::npos;
  const bool has_subsc0 =
      emit_tier_a.msl_source.find("(float_consts[255].x - r[0].y)") != std::string::npos;
  const bool has_mulsc1 =
      emit_tier_a.msl_source.find("xenos_mul(fabs(float_consts[10].w), r[5].x)") !=
          std::string::npos ||
      emit_tier_a.msl_source.find("(fabs(float_consts[10].w) * r[5].x)") != std::string::npos;
  const std::uint32_t scalar_const_flags =
      (has_addsc0 ? 1U : 0U) | (has_subsc0 ? 2U : 0U) | (has_mulsc1 ? 4U : 0U);

  // Verify cube + tfetchCube + killed-pixel XelloPsMemExportQueue suppression across eM0..eM3!
  const bool has_cube_helpers =
      emit_tier_a_opt.msl_source.find("inline float4 xenos_cube(") != std::string::npos &&
      emit_tier_a_opt.msl_source.find("inline float3 xenos_cube_face_uv_to_dir(") !=
          std::string::npos;
  const bool has_ps_memexport_guard =
      emit_tier_a_opt.memexport_info.active &&
      emit_tier_a_opt.memexport_info.data_register_mask == 0x0FU &&  // eM0..eM3!
      emit_tier_a_opt.msl_source.find("XelloPsMemExportQueue memexport_ps_q = {};") !=
          std::string::npos &&
      emit_tier_a_opt.msl_source.find("xenos_ps_memexport_stage(") != std::string::npos &&
      emit_tier_a_opt.msl_source.find("memexport_killed = true; memexport_ps_q.count = 0u;") !=
          std::string::npos &&
      emit_tier_a_opt.msl_source.find("!memexport_killed") != std::string::npos &&
      emit_tier_a_opt.msl_source.find("xenos_ps_memexport_commit_all(") != std::string::npos &&
      emit_tier_b.msl_source.find("!memexport_killed") != std::string::npos &&
      emit_tier_b.msl_source.find("!out.killed") != std::string::npos;
  const std::uint32_t ps_kill_memexport_flags =
      (has_cube_helpers ? 1U : 0U) | (has_ps_memexport_guard ? 2U : 0U) |
      (static_cast<std::uint32_t>(emit_tier_a_opt.memexport_info.data_register_mask) << 8U);

  // 4. CPU reference evaluation of Xenos CUBEv <-> xenos_cube_face_uv_to_dir across all 6 faces
  const std::array<std::array<float, 3U>, 6U> face_test_dirs = {{
      {2.0F, 0.5F, -1.0F},    // Face 0 (+X): normalized major = (1.0, +0.25, -0.5)
      {-4.0F, -1.0F, 2.0F},   // Face 1 (-X): normalized major = (-1.0, -0.25, +0.5)
      {1.5F, 3.0F, -0.75F},   // Face 2 (+Y): normalized major = (+0.5, 1.0, -0.25)
      {-1.5F, -3.0F, 0.75F},  // Face 3 (-Y): normalized major = (-0.5, -1.0, +0.25)
      {0.5F, -1.0F, 2.0F},    // Face 4 (+Z): normalized major = (+0.25, -0.5, 1.0)
      {-0.5F, 1.0F, -2.0F},   // Face 5 (-Z): normalized major = (-0.25, +0.5, -1.0)
  }};

  std::uint32_t face_ids_packed = 0U;
  std::uint32_t exact_roundtrip_mask = 0U;
  std::array<std::uint32_t, 6U> face_dir_hashes{};
  for (std::uint32_t f = 0U; f < 6U; ++f) {
    const float x = face_test_dirs[f][0];
    const float y = face_test_dirs[f][1];
    const float z = face_test_dirs[f][2];
    const auto cube_out = EvalXenosCubeRef({z, z, x, y}, {y, x, z, z});
    const auto face_id = static_cast<std::uint32_t>(std::lround(cube_out[3]));
    face_ids_packed |= ((face_id & 0xFU) << (f * 4U));

    const float inv_2ma = 1.0F / std::fabs(cube_out[2]);
    const float s_biased = (cube_out[1] * inv_2ma) + 1.5F;
    const float t_biased = (cube_out[0] * inv_2ma) + 1.5F;
    const auto recon = EvalXenosCubeFaceUvToDirRef(s_biased, t_biased, cube_out[3]);

    const float ma = std::max({std::fabs(x), std::fabs(y), std::fabs(z)});
    const float ex = x / ma;
    const float ey = y / ma;
    const float ez = z / ma;
    if (std::fabs(recon[0] - ex) <= 1e-6F && std::fabs(recon[1] - ey) <= 1e-6F &&
        std::fabs(recon[2] - ez) <= 1e-6F && face_id == f) {
      exact_roundtrip_mask |= (1U << f);
    }
    const std::array<std::uint32_t, 3U> dir_bits = {
        std::bit_cast<std::uint32_t>(recon[0]),
        std::bit_cast<std::uint32_t>(recon[1]),
        std::bit_cast<std::uint32_t>(recon[2]),
    };
    face_dir_hashes[f] = ComputeBigEndianWordsCrc32(dir_bits);
  }

  // 5. Real PM4 -> Metal4GraphicsSystem live cube + kill_gt memexport verification (--gpu=metal4)
  const LiveMetal4ProbeStatus probe =
      ProbeLiveMetal4ForGolden(try_live_metal4, require_live_metal4, suite_res, err);
  if (probe == LiveMetal4ProbeStatus::kUnavailableRequiredFail) {
    return false;
  }
  if (probe == LiveMetal4ProbeStatus::kReady) {
    constexpr std::uint32_t k_w = 64U;
    constexpr std::uint32_t k_h = 64U;
    memory::Memory mem;
    if (!mem.Initialize(memory::MemoryConfig{.protect_zero = true})) {
      *err = "Suite 5: failed to initialize Memory for live Metal 4";
      return false;
    }
    gpu::metal4::Metal4GraphicsSystem gpu(MakeLiveGoldenMetal4Config(k_w, k_h));
    if (!gpu.Initialize(&mem)) {
      *err = "Suite 5: Metal4GraphicsSystem::Initialize failed";
      return false;
    }
    const std::uint32_t scratch_va =
        mem.AllocatePhysical(0x80000U, 4096U, memory::PageAccess::kReadWrite);
    if (scratch_va == 0U) {
      gpu.Shutdown();
      *err = "Suite 5: failed to allocate live Metal 4 guest buffers";
      return false;
    }
    const std::uint32_t base_phys = memory::Memory::PhysicalMirrorToPhysical(scratch_va);
    const std::uint32_t vs_phys = base_phys + 0x00000U;
    const std::uint32_t ps_phys = base_phys + 0x01000U;
    const std::uint32_t vb_phys = base_phys + 0x02000U;
    const std::uint32_t ib_live_phys = base_phys + 0x04000U;
    const std::uint32_t ib_kill_phys = base_phys + 0x06000U;
    const std::uint32_t me_live_phys = base_phys + 0x08000U;
    const std::uint32_t me_kill_phys = base_phys + 0x09000U;
    const std::uint32_t fb_phys = base_phys + 0x10000U;
    const std::uint32_t cube_phys = base_phys + 0x20000U;  // 6 * 64 * 64 * 4 = 98,304 B

    // Use vfetch slot 3 so tfetchCube slot 0 (0x4800..0x4805) never aliases vertex fetch!
    const auto vs = BuildGoldenPos3InterpVsUcode(3U);
    WriteBeWordsToPhysical(mem, vs_phys, vs);
    WriteBeWordsToPhysical(mem, ps_phys, alu_cube_kill_ps_words);

    const std::array<float, 4U> r0_dir = {0.5F, 0.25F, 1.0F, 0.5F};
    const std::array<float, 48U> verts = {
        -1.0F, 1.0F,  0.5F, 1.0F, r0_dir[0], r0_dir[1], r0_dir[2], r0_dir[3],
        0.0F,  0.0F,  0.0F, 1.0F, 0.25F,     0.50F,     0.75F,     1.0F,
        3.0F,  1.0F,  0.5F, 1.0F, r0_dir[0], r0_dir[1], r0_dir[2], r0_dir[3],
        0.0F,  0.0F,  0.0F, 1.0F, 0.25F,     0.50F,     0.75F,     1.0F,
        -1.0F, -3.0F, 0.5F, 1.0F, r0_dir[0], r0_dir[1], r0_dir[2], r0_dir[3],
        0.0F,  0.0F,  0.0F, 1.0F, 0.25F,     0.50F,     0.75F,     1.0F,
    };
    WriteBeFloatsToPhysical(mem, vb_phys, verts);

    // Populate 6 distinct 64x64 linear RGBA8 cubemap faces (256 B/row aligned).
    const std::array<std::array<std::uint8_t, 4U>, 6U> face_colors = {{
        {240U, 64U, 64U, 255U},
        {64U, 240U, 64U, 255U},
        {64U, 64U, 240U, 255U},
        {240U, 240U, 64U, 255U},
        {240U, 64U, 240U, 255U},
        {64U, 240U, 240U, 255U},
    }};
    auto* cube_ram = mem.TranslatePhysical(cube_phys);
    for (std::uint32_t f = 0U; f < 6U; ++f) {
      std::uint8_t* face_dst = cube_ram + (static_cast<std::size_t>(f) * k_w * k_h * 4U);
      for (std::uint32_t px = 0U; px < k_w * k_h; ++px) {
        std::memcpy(face_dst + (static_cast<std::size_t>(px) * 4U), face_colors[f].data(), 4U);
      }
    }
    mem.dirty_tracker().MarkRangeDirty(cube_phys, 6U * k_w * k_h * 4U);

    gpu::TextureFetchConstant cube_tfc{};
    cube_tfc.words[0] = 2U | (2U << 10U) | (2U << 13U) | (2U << 16U);  // linear, clamp-to-edge
    cube_tfc.words[1] =
        static_cast<std::uint32_t>(gpu::TextureFormat::k_8_8_8_8) | (cube_phys & 0xFFFFF000U);
    cube_tfc.words[2] = ((k_w - 1U) & 0x1FFFU) | (((k_h - 1U) & 0x1FFFU) << 13U);
    cube_tfc.words[3] = gpu::PackTextureFetchSwizzle(0x688U);
    cube_tfc.words[4] = 0U;
    cube_tfc.words[5] = static_cast<std::uint32_t>(gpu::TextureDimension::kCube) << 9U;

    std::memset(mem.TranslatePhysical(me_live_phys), 0, 256U);
    std::memset(mem.TranslatePhysical(me_kill_phys), 0, 256U);
    std::memset(mem.TranslatePhysical(fb_phys), 0, k_w * k_h * 4U);

    const gpu::ucode::MemExportStreamDesc live_stream{
        .base_address_bytes = me_live_phys,
        .max_elements = 4U,
        .format = gpu::ucode::MemExportFormat::k_32_32_32_32_FLOAT,
        .endian = gpu::ucode::Endian::k8in32,
        .element_stride_dwords = 4U,
    };

    // Draw A (live): c[1]=(0,0,0,0) -> kill_gt(c[1], r0) is FALSE -> commits eM0..eM3 + color!
    GoldenPm4StreamBuilder pm4;
    pm4.ImLoad(gpu::ShaderType::kVertex, vs_phys, static_cast<std::uint32_t>(vs.size()));
    pm4.ImLoad(gpu::ShaderType::kPixel, ps_phys,
               static_cast<std::uint32_t>(alu_cube_kill_ps_words.size()));
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                               gpu::MsaaSamples::k1X, 0U, 512U,
                               gpu::DepthRenderTargetFormat::kD24S8);
    pm4.WriteTextureFetchConst(0U, cube_tfc);
    pm4.WriteVertexFetchConst(3U, vb_phys, static_cast<std::uint32_t>(verts.size()),
                              gpu::Endian::k8in32);
    pm4.WriteAluConstRaw(gpu::ps_const_base, 0U,
                         gpu::metal4::PackXenosGpuMemExportConstant(live_stream));
    pm4.WriteAluConstFloat(gpu::ps_const_base, 1U, {0.0F, 0.0F, 0.0F, 0.0F});
    pm4.WriteAluConstFloat(gpu::ps_const_base, 2U, {0.0F, 0.0F, 0.0F, 0.0F});
    pm4.WriteAluConstFloat(gpu::ps_const_base, 10U, {1.0F, 1.0F, 1.0F, 1.0F});
    pm4.WriteAluConstFloat(gpu::ps_const_base, 254U, {0.1F, 0.1F, 0.1F, 0.1F});
    pm4.WriteAluConstFloat(gpu::ps_const_base, 255U, {1.0F, 1.0F, 1.0F, 1.0F});
    pm4.DrawAuto(gpu::PrimitiveType::kTriangleList, 3U);
    pm4.EmitResolveToGuest(fb_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                           gpu::CopySampleSelect::kSample0, 0, false, 0U);
    pm4.EmitXeSwapTiledRgba8(fb_phys, k_w, k_h);

    std::vector<std::uint8_t> rgba_live;
    if (!pm4.Submit(mem, *gpu.command_processor(), ib_live_phys) ||
        gpu.FlushMemExportForCpuRead(/*wait_for_gpu=*/true) == 0U ||
        !gpu.ReadbackLastFrameRGBA8(&rgba_live)) {
      gpu.Shutdown();
      *err = "Suite 5: live Metal 4 PM4 cube+memexport draw failed";
      return false;
    }

    const std::uint32_t me_live_va = memory::physical_mirror_64k_base | me_live_phys;
    bool em3_matches = true;
    for (std::uint32_t c = 0U; c < 4U; ++c) {
      const auto got = std::bit_cast<float>(mem.Read<std::uint32_t>(me_live_va + 48U + (c * 4U)));
      if (!std::isfinite(got) || std::fabs(got - r0_dir[c]) > 1e-4F) {
        em3_matches = false;
      }
    }
    const auto live_px = SampleRgba8Golden(rgba_live, k_w, 32U, 32U);
    const bool live_color_nonzero = (live_px[0] > 0U || live_px[1] > 0U || live_px[2] > 0U);

    // Draw B (killed): c[1]=(2,2,2,2) -> kill_gt(c[1], r0) is TRUE -> eM0..eM3 MUST stay 0!
    gpu::ucode::MemExportStreamDesc kill_stream = live_stream;
    kill_stream.base_address_bytes = me_kill_phys;
    pm4.Clear();
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                               gpu::MsaaSamples::k1X, 0U, 512U,
                               gpu::DepthRenderTargetFormat::kD24S8);
    pm4.WriteAluConstRaw(gpu::ps_const_base, 0U,
                         gpu::metal4::PackXenosGpuMemExportConstant(kill_stream));
    pm4.WriteAluConstFloat(gpu::ps_const_base, 1U, {2.0F, 2.0F, 2.0F, 2.0F});
    pm4.DrawAuto(gpu::PrimitiveType::kTriangleList, 3U);

    const bool kill_submit_ok = pm4.Submit(mem, *gpu.command_processor(), ib_kill_phys);
    const std::uint64_t kill_fence =
        kill_submit_ok ? gpu.FlushMemExportForCpuRead(/*wait_for_gpu=*/true) : 0U;
    gpu.Shutdown();

    if (!em3_matches || !live_color_nonzero || !kill_submit_ok || kill_fence == 0U) {
      *err = "Suite 5: live Metal 4 PM4 cube sample or live eM0..eM3 memexport mismatch";
      return false;
    }
    const std::uint8_t* kill_bytes = mem.TranslatePhysical(me_kill_phys);
    for (std::size_t i = 0U; i < 64U; ++i) {
      if (kill_bytes[i] != 0U) {
        *err = "Suite 5: killed pixel failed to suppress XelloPsMemExportQueue writes";
        return false;
      }
    }

    std::uint32_t gpu_crc = 0xFFFFFFFFU;
    gpu_crc = UpdateCrc32(gpu_crc,
                          std::span<const std::uint8_t>(mem.TranslatePhysical(me_live_phys), 64U));
    gpu_crc = UpdateCrc32(
        gpu_crc, std::span<const std::uint8_t>(mem.TranslatePhysical(fb_phys), k_w * k_h * 4U));
    suite_res->live_gpu_crc32 = ~gpu_crc;
    suite_res->live_gpu_parity_passed = true;
  }

  const std::array<std::uint32_t, 12U> results = {
      swiz_packed,        cf_addr_flags,        scalar_const_flags, ps_kill_memexport_flags,
      face_ids_packed,    exact_roundtrip_mask, face_dir_hashes[0], face_dir_hashes[1],
      face_dir_hashes[2], face_dir_hashes[3],   face_dir_hashes[4], face_dir_hashes[5],
  };
  out_words->assign(results.begin(), results.end());
  return true;
}

// ----------------------------------------------------------------------------
// Suite 6: hw_xenos_memexport_tess
// ----------------------------------------------------------------------------
[[nodiscard]] bool RunSuiteXenosMemexportTess(const toml::table& manifest, bool try_live_metal4,
                                              bool require_live_metal4,
                                              HwGoldenSuiteResult* suite_res,
                                              std::vector<std::uint32_t>* out_words,
                                              std::string* err) {
  std::vector<std::uint32_t> vs_memexport_words;
  std::vector<std::uint32_t> pm4_words;
  if (!ParseRequiredU32Array(manifest, "vs_memexport_words", &vs_memexport_words, err) ||
      !ParseRequiredU32Array(manifest, "pm4_words", &pm4_words, err)) {
    return false;
  }

  // 1. 0x4B000000 constant-bias eA + const0100 stream descriptor + dirty range clamping
  constexpr std::uint32_t ea_x_elem_42 = 0x4B000000U | 42U;
  constexpr std::uint32_t ea_y_const0100_c12 = 0x4B000000U | 12U;
  const std::uint32_t decoded_elem_idx = ea_x_elem_42 & 0x007FFFFFU;
  const std::uint32_t decoded_const_idx =
      ((ea_y_const0100_c12 & 0xFF800000U) == 0x4B000000U) ? (ea_y_const0100_c12 & 0xFFU) : 0U;

  const gpu::ucode::MemExportStreamDesc stream_desc{
      .base_address_bytes = 0x02400000U,
      .max_elements = 256U,
      .format = gpu::ucode::MemExportFormat::k_32_32_32_32_FLOAT,
      .endian = gpu::ucode::Endian::k8in32,
      .is_signed = false,
      .is_normalized = false,
      .swap_rb = false,
      .element_stride_dwords = 4U,
      .exp_adjust = 0,
  };
  const auto packed_stream = gpu::ucode::PackMemExportStreamConstant(stream_desc);
  const auto dirty_range = gpu::ucode::ComputeMemExportDirtyRange(packed_stream, 0U);

  // 2. Rasterization-disabled `vertex void xenos_vs_memexport_main` (Field Note #4) +
  //    compute memexport + tessellation domain + mesh callable VS
  gpu::ucode::EmitOptions void_vs_opts{};
  void_vs_opts.rasterization_disabled_memexport = true;
  const auto void_vs = gpu::ucode::CompileUcodeToMsl4(
      vs_memexport_words, gpu::ucode::ShaderType::kVertex, void_vs_opts);

  gpu::ucode::EmitOptions cs_opts{};
  cs_opts.compute_memexport_mode = true;
  const auto cs_vs =
      gpu::ucode::CompileUcodeToMsl4(vs_memexport_words, gpu::ucode::ShaderType::kVertex, cs_opts);

  gpu::ucode::EmitOptions tess_opts{};
  tess_opts.tessellation_domain_mode = true;
  const auto tess_vs = gpu::ucode::CompileUcodeToMsl4(vs_memexport_words,
                                                      gpu::ucode::ShaderType::kVertex, tess_opts);

  gpu::ucode::EmitOptions mesh_opts{};
  mesh_opts.emit_mesh_callable_vs = true;
  const auto mesh_vs = gpu::ucode::CompileUcodeToMsl4(vs_memexport_words,
                                                      gpu::ucode::ShaderType::kVertex, mesh_opts);

  if (!void_vs.ok || !cs_vs.ok || !tess_vs.ok || !mesh_vs.ok) {
    *err = "CompileUcodeToMsl4 failed on Suite 6 VS memexport/tessellation variants";
    return false;
  }

  const bool void_vs_sig_ok =
      void_vs.is_rasterization_disabled_memexport &&
      void_vs.entry_point_name == "xenos_vs_memexport_main" && void_vs.memexport_info.active &&
      void_vs.memexport_info.requires_device_alias_barrier &&
      void_vs.memexport_info.requires_shared_event_signal &&
      void_vs.memexport_info.stream_const_indices[0] == 12 &&
      void_vs.msl_source.find("vertex void xenos_vs_memexport_main(") != std::string::npos &&
      void_vs.msl_source.find("device uint* guest_ram [[buffer(3)]]") != std::string::npos &&
      void_vs.msl_source.find("[[position") == std::string::npos &&
      void_vs.msl_source.find("return out;") == std::string::npos;
  const bool other_modes_ok =
      cs_vs.is_compute_memexport &&
      cs_vs.msl_source.find("kernel void xenos_cs_memexport_main(") != std::string::npos &&
      tess_vs.is_tessellation_domain &&
      tess_vs.msl_source.find("xenos_domain_eval(") != std::string::npos &&
      mesh_vs.is_mesh_callable_vs &&
      mesh_vs.msl_source.find("[[mesh]] void xenos_vs_mesh_main(") != std::string::npos;
  const auto stream_c0 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(void_vs.memexport_info.stream_const_indices[0]));
  const std::uint32_t msl_mode_flags =
      (void_vs_sig_ok ? 1U : 0U) | (other_modes_ok ? 2U : 0U) |
      (static_cast<std::uint32_t>(void_vs.memexport_info.data_register_mask) << 8U) |
      (stream_c0 << 16U);

  // 3. Primitive & tessellation index expansion + CommandProcessor dispatch
  std::vector<std::uint32_t> quad_indices;
  gpu::PrimitiveType quad_dst = gpu::PrimitiveType::kNone;
  const std::array<std::uint16_t, 4U> quad_src_be = {
      std::byteswap(static_cast<std::uint16_t>(10U)),
      std::byteswap(static_cast<std::uint16_t>(11U)),
      std::byteswap(static_cast<std::uint16_t>(12U)),
      std::byteswap(static_cast<std::uint16_t>(13U)),
  };
  const auto quad_conv = gpu::ConvertPrimitiveIndices(
      gpu::PrimitiveType::kQuadList, gpu::IndexFormat::kInt16, gpu::Endian::k8in16,
      std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(quad_src_be.data()),
                                    quad_src_be.size() * sizeof(std::uint16_t)),
      4U, false, 0xFFFFU, quad_indices, &quad_dst);
  const std::uint32_t quad_crc = ComputeBigEndianWordsCrc32(quad_indices);

  std::vector<std::uint32_t> rect_indices;
  std::vector<gpu::RectListSynthesisRecord> rect_records;
  gpu::PrimitiveType rect_dst = gpu::PrimitiveType::kNone;
  const std::array<std::uint16_t, 3U> rect_src_be = {
      std::byteswap(static_cast<std::uint16_t>(4U)),
      std::byteswap(static_cast<std::uint16_t>(5U)),
      std::byteswap(static_cast<std::uint16_t>(6U)),
  };
  const auto rect_conv = gpu::ConvertPrimitiveIndices(
      gpu::PrimitiveType::kRectangleList, gpu::IndexFormat::kInt16, gpu::Endian::k8in16,
      std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(rect_src_be.data()),
                                    rect_src_be.size() * sizeof(std::uint16_t)),
      3U, false, 0xFFFFU, rect_indices, &rect_dst, &rect_records);
  const std::uint32_t rect_crc = ComputeBigEndianWordsCrc32(rect_indices);
  const gpu::Float4 v3_extrap = gpu::ExtrapolateRectangleListVertex(
      gpu::Float4{.x = -1.0F, .y = 1.0F, .z = 0.5F, .w = 1.0F},
      gpu::Float4{.x = 1.0F, .y = 1.0F, .z = 0.5F, .w = 1.0F},
      gpu::Float4{.x = -1.0F, .y = -1.0F, .z = 0.5F, .w = 1.0F});

  // Non-restart 0xFFFF strip promotion vs restart 0xFFFF -> 0xFFFFFFFF
  const std::array<std::uint16_t, 4U> strip_src_be = {
      std::byteswap(static_cast<std::uint16_t>(1U)),
      std::byteswap(static_cast<std::uint16_t>(2U)),
      std::byteswap(static_cast<std::uint16_t>(0xFFFFU)),
      std::byteswap(static_cast<std::uint16_t>(3U)),
  };
  std::vector<std::uint32_t> strip_no_reset;
  std::vector<std::uint32_t> strip_with_reset;
  const auto strip_conv_no_rst = gpu::ConvertPrimitiveIndices(
      gpu::PrimitiveType::kTriangleStrip, gpu::IndexFormat::kInt16, gpu::Endian::k8in16,
      std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(strip_src_be.data()),
                                    strip_src_be.size() * sizeof(std::uint16_t)),
      4U, /*reset_enabled=*/false, 0xFFFFU, strip_no_reset, nullptr);
  const auto strip_conv_rst = gpu::ConvertPrimitiveIndices(
      gpu::PrimitiveType::kTriangleStrip, gpu::IndexFormat::kInt16, gpu::Endian::k8in16,
      std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(strip_src_be.data()),
                                    strip_src_be.size() * sizeof(std::uint16_t)),
      4U, /*reset_enabled=*/true, 0xFFFFU, strip_with_reset, nullptr);

  // Execute PM4 memexport + tessellation draw stream through CommandProcessor
  memory::Memory mem;
  if (!mem.Initialize(memory::MemoryConfig{.protect_zero = true})) {
    *err = "Failed to initialize Memory for Suite 6 CommandProcessor";
    return false;
  }
  const std::uint32_t ib_guest =
      mem.AllocatePhysical(0x10000U, 4096U, memory::PageAccess::kReadWrite);
  for (std::size_t i = 0U; i < pm4_words.size(); ++i) {
    mem.Write<std::uint32_t>(ib_guest + static_cast<std::uint32_t>(i * 4U), pm4_words[i]);
  }
  GoldenMockCommandBackend mock_backend;
  gpu::CommandProcessor cp(&mem, &mock_backend);
  if (!cp.ExecuteIndirectBuffer(memory::Memory::PhysicalMirrorToPhysical(ib_guest),
                                static_cast<std::uint32_t>(pm4_words.size()))) {
    *err = "CommandProcessor::ExecuteIndirectBuffer failed on Suite 6 PM4 stream";
    return false;
  }
  if (mock_backend.draws.size() != 3U) {
    *err = "Expected 3 draws (memexport point, rect list, quad patch) from Suite 6 PM4 stream";
    return false;
  }

  const auto mode_ctrl =
      gpu::RbModeControl{.raw = cp.register_file().Read(gpu::Register::kRbModeControl)};
  const std::uint32_t cp_draw_summary =
      (static_cast<std::uint32_t>(mode_ctrl.edram_mode()) << 24U) |
      (static_cast<std::uint32_t>(mock_backend.draws[0].primitive_type) << 16U) |
      (static_cast<std::uint32_t>(mock_backend.draws[1].primitive_type) << 8U) |
      static_cast<std::uint32_t>(mock_backend.draws[2].primitive_type);

  // 4. Real PM4 -> Metal4GraphicsSystem live memexport + Mesh + QuadPatch tess (--gpu=metal4)
  const LiveMetal4ProbeStatus probe =
      ProbeLiveMetal4ForGolden(try_live_metal4, require_live_metal4, suite_res, err);
  if (probe == LiveMetal4ProbeStatus::kUnavailableRequiredFail) {
    return false;
  }
  if (probe == LiveMetal4ProbeStatus::kReady) {
    constexpr std::uint32_t k_w = 64U;
    constexpr std::uint32_t k_h = 64U;
    gpu::metal4::Metal4GraphicsSystem gpu(MakeLiveGoldenMetal4Config(k_w, k_h));
    if (!gpu.Initialize(&mem)) {
      *err = "Suite 6: Metal4GraphicsSystem::Initialize failed";
      return false;
    }
    const std::uint32_t scratch_va =
        mem.AllocatePhysical(0x80000U, 4096U, memory::PageAccess::kReadWrite);
    if (scratch_va == 0U) {
      gpu.Shutdown();
      *err = "Suite 6: failed to allocate live Metal 4 guest buffers";
      return false;
    }
    const std::uint32_t base_phys = memory::Memory::PhysicalMirrorToPhysical(scratch_va);
    const std::uint32_t vs_me_phys = base_phys + 0x00000U;
    const std::uint32_t vs_rect_phys = base_phys + 0x01000U;
    const std::uint32_t ps_rect_phys = base_phys + 0x02000U;
    const std::uint32_t vb_rect_phys = base_phys + 0x03000U;
    const std::uint32_t vb_tess_phys = base_phys + 0x04000U;
    const std::uint32_t ib_me_phys = base_phys + 0x06000U;
    const std::uint32_t ib_rect_phys = base_phys + 0x08000U;
    const std::uint32_t ib_tess_phys = base_phys + 0x0A000U;
    const std::uint32_t me_out_phys = base_phys + 0x10000U;
    const std::uint32_t tess_out_phys = base_phys + 0x12000U;
    const std::uint32_t fb_rect_phys = base_phys + 0x20000U;

    // 4A: Manifest vs_memexport_words (`vertex void`, EdramMode::kNop, stream c[12], 4 verts)
    WriteBeWordsToPhysical(mem, vs_me_phys, vs_memexport_words);
    std::memset(mem.TranslatePhysical(me_out_phys), 0, 256U);
    mem.dirty_tracker().ResetAllClean();

    const gpu::ucode::MemExportStreamDesc live_me_stream{
        .base_address_bytes = me_out_phys,
        .max_elements = 16U,
        .format = gpu::ucode::MemExportFormat::k_32_32_32_32_FLOAT,
        .endian = gpu::ucode::Endian::k8in32,
        .element_stride_dwords = 4U,
    };
    GoldenPm4StreamBuilder pm4;
    pm4.ImLoad(gpu::ShaderType::kVertex, vs_me_phys,
               static_cast<std::uint32_t>(vs_memexport_words.size()));
    pm4.WriteAluConstFloat(gpu::vs_const_base, 0U, {2.0F, 0.0F, 0.0F, 0.0F});
    pm4.WriteAluConstFloat(gpu::vs_const_base, 1U, {10.0F, 20.0F, 30.0F, 40.0F});
    pm4.WriteAluConstFloat(gpu::vs_const_base, 2U, {3.0F, 5.0F, 7.0F, 9.0F});
    pm4.WriteAluConstFloat(gpu::vs_const_base, 3U, {0.0F, 0.0F, 0.0F, 1.0F});
    pm4.WriteAluConstRaw(gpu::vs_const_base, 12U,
                         gpu::metal4::PackXenosGpuMemExportConstant(live_me_stream));
    gpu::RbModeControl nop_mc{};
    nop_mc.set_edram_mode(gpu::EdramMode::kNop);
    pm4.WriteReg(gpu::Register::kRbModeControl, nop_mc.raw);
    pm4.DrawAuto(gpu::PrimitiveType::kPointList, 4U);

    if (!pm4.Submit(mem, *gpu.command_processor(), ib_me_phys) ||
        gpu.FlushMemExportForCpuRead(/*wait_for_gpu=*/true) == 0U ||
        !mem.dirty_tracker().HasDirtyPagesInRange(me_out_phys, 128U)) {
      gpu.Shutdown();
      *err = "Suite 6: live Metal 4 PM4 vertex-void memexport draw failed";
      return false;
    }

    const std::uint32_t me_out_va = memory::physical_mirror_64k_base | me_out_phys;
    for (std::uint32_t vid = 0U; vid < 4U; ++vid) {
      const std::uint32_t em0_off = (vid * 2U) * 16U;
      const std::uint32_t em1_off = (vid * 2U + 1U) * 16U;
      const auto em0_x = std::bit_cast<float>(mem.Read<std::uint32_t>(me_out_va + em0_off + 0U));
      const auto em0_y = std::bit_cast<float>(mem.Read<std::uint32_t>(me_out_va + em0_off + 4U));
      const auto em0_z = std::bit_cast<float>(mem.Read<std::uint32_t>(me_out_va + em0_off + 8U));
      const auto em0_w = std::bit_cast<float>(mem.Read<std::uint32_t>(me_out_va + em0_off + 12U));
      const auto em1_x = std::bit_cast<float>(mem.Read<std::uint32_t>(me_out_va + em1_off + 0U));
      if (std::fabs(em0_x - (static_cast<float>(vid) + 10.0F)) > 1e-4F ||
          std::fabs(em0_y - 20.0F) > 1e-4F || std::fabs(em0_z - 30.0F) > 1e-4F ||
          std::fabs(em0_w - 40.0F) > 1e-4F ||
          std::fabs(em1_x - (static_cast<float>(vid) * 3.0F)) > 1e-4F) {
        gpu.Shutdown();
        *err = "Suite 6: live Metal 4 PM4 vertex-void memexport payload mismatch";
        return false;
      }
    }

    // 4B: PM4 kRectangleList Mesh Shader draw (extrapolated v3 corner) + resolve + swap
    const auto vs_rect = BuildGoldenPosColorVsUcode(0U);
    const auto ps_rect = BuildGoldenPassThroughPsUcode();
    WriteBeWordsToPhysical(mem, vs_rect_phys, vs_rect);
    WriteBeWordsToPhysical(mem, ps_rect_phys, ps_rect);
    const std::array<float, 24U> rect_verts = {
        -1.0F, 1.0F,  0.5F,  1.0F, 0.25F, 0.75F, 0.50F, 1.0F, 1.0F,  1.0F,  0.5F,  1.0F,
        0.25F, 0.75F, 0.50F, 1.0F, -1.0F, -1.0F, 0.5F,  1.0F, 0.25F, 0.75F, 0.50F, 1.0F,
    };
    WriteBeFloatsToPhysical(mem, vb_rect_phys, rect_verts);
    std::memset(mem.TranslatePhysical(fb_rect_phys), 0, k_w * k_h * 4U);

    pm4.Clear();
    pm4.ImLoad(gpu::ShaderType::kVertex, vs_rect_phys, static_cast<std::uint32_t>(vs_rect.size()));
    pm4.ImLoad(gpu::ShaderType::kPixel, ps_rect_phys, static_cast<std::uint32_t>(ps_rect.size()));
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                               gpu::MsaaSamples::k1X, 0U, 512U,
                               gpu::DepthRenderTargetFormat::kD24S8);
    pm4.WriteVertexFetchConst(0U, vb_rect_phys, static_cast<std::uint32_t>(rect_verts.size()),
                              gpu::Endian::k8in32);
    const std::array<std::uint32_t, 3U> rect_imm = {0U, 1U, 2U};
    pm4.DrawImmediateU32(gpu::PrimitiveType::kRectangleList, rect_imm);
    pm4.EmitResolveToGuest(fb_rect_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                           gpu::CopySampleSelect::kSample0, 0, false, 0U);
    pm4.EmitXeSwapTiledRgba8(fb_rect_phys, k_w, k_h);

    std::vector<std::uint8_t> rgba_rect;
    if (!pm4.Submit(mem, *gpu.command_processor(), ib_rect_phys) ||
        !gpu.ReadbackLastFrameRGBA8(&rgba_rect)) {
      gpu.Shutdown();
      *err = "Suite 6: live Metal 4 PM4 kRectangleList mesh draw/resolve failed";
      return false;
    }
    const auto p_tl = SampleRgba8Golden(rgba_rect, k_w, 8U, 8U);
    const auto p_v3 = SampleRgba8Golden(rgba_rect, k_w, 56U, 56U);
    if (!PixelNearRgba(p_tl, 64U, 191U, 128U, 255U, 10) ||
        !PixelNearRgba(p_v3, 64U, 191U, 128U, 255U, 10)) {
      gpu.Shutdown();
      *err = "Suite 6: live Metal 4 PM4 kRectangleList extrapolated v3 pixel mismatch";
      return false;
    }

    // 4C: PM4 kQuadPatch Compute Tessellation + zero-copy UMA memexport
    const std::array<float, 32U> quad_cps = {
        -0.5F, -0.5F, 0.25F, 1.0F, 1.0F,  0.0F, 0.0F, 1.0F,  0.5F, -0.5F, 0.25F,
        1.0F,  0.0F,  1.0F,  0.0F, 1.0F,  0.5F, 0.5F, 0.25F, 1.0F, 0.0F,  0.0F,
        1.0F,  1.0F,  -0.5F, 0.5F, 0.25F, 1.0F, 1.0F, 1.0F,  0.0F, 1.0F,
    };
    WriteBeFloatsToPhysical(mem, vb_tess_phys, quad_cps);
    std::memset(mem.TranslatePhysical(tess_out_phys), 0, 1024U);

    gpu.SetMemExportStreamOverride(0U,
                                   gpu::ucode::MemExportStreamDesc{
                                       .base_address_bytes = tess_out_phys,
                                       .max_elements = 16U,
                                       .format = gpu::ucode::MemExportFormat::k_32_32_32_32_FLOAT,
                                       .endian = gpu::ucode::Endian::k8in32,
                                       .element_stride_dwords = 8U,
                                   });
    pm4.Clear();
    pm4.WriteVertexFetchConst(0U, vb_tess_phys, static_cast<std::uint32_t>(quad_cps.size()),
                              gpu::Endian::k8in32);
    pm4.WriteReg(gpu::Register::kVgtHosCntl, 0U);
    pm4.WriteReg(gpu::Register::kVgtHosMinTessLevel, std::bit_cast<std::uint32_t>(1.0F));
    pm4.WriteReg(gpu::Register::kVgtHosMaxTessLevel, std::bit_cast<std::uint32_t>(2.0F));
    pm4.WriteReg(gpu::Register::kRbModeControl, nop_mc.raw);
    pm4.DrawAuto(gpu::PrimitiveType::kQuadPatch, 4U);

    const bool tess_ok = pm4.Submit(mem, *gpu.command_processor(), ib_tess_phys);
    gpu.ClearMemExportStreamOverrides();
    const std::uint64_t tess_fence =
        tess_ok ? gpu.FlushMemExportForCpuRead(/*wait_for_gpu=*/true) : 0U;
    const auto stats = gpu.Stats();
    gpu.Shutdown();

    if (!tess_ok || tess_fence == 0U || stats.memexport_draws < 2U ||
        stats.guest_mesh_shader_draws < 1U || stats.tess_draws < 1U) {
      *err = "Suite 6: live Metal 4 PM4 kQuadPatch tessellation memexport failed";
      return false;
    }
    const std::uint32_t tess_va = memory::physical_mirror_64k_base | tess_out_phys;
    const auto v0x = std::bit_cast<float>(mem.Read<std::uint32_t>(tess_va + 0U));
    const auto v0y = std::bit_cast<float>(mem.Read<std::uint32_t>(tess_va + 4U));
    const auto v0z = std::bit_cast<float>(mem.Read<std::uint32_t>(tess_va + 8U));
    const auto v0w = std::bit_cast<float>(mem.Read<std::uint32_t>(tess_va + 12U));
    if (std::fabs(v0x - (-0.5F)) > 1e-4F || std::fabs(v0y - (-0.5F)) > 1e-4F ||
        std::fabs(v0z - 0.25F) > 1e-4F || std::fabs(v0w - 1.0F) > 1e-4F) {
      *err = "Suite 6: live Metal 4 PM4 kQuadPatch exported CP0 mismatch";
      return false;
    }

    std::uint32_t gpu_crc = 0xFFFFFFFFU;
    gpu_crc = UpdateCrc32(gpu_crc,
                          std::span<const std::uint8_t>(mem.TranslatePhysical(me_out_phys), 128U));
    gpu_crc = UpdateCrc32(gpu_crc, std::span<const std::uint8_t>(
                                       mem.TranslatePhysical(fb_rect_phys), k_w * k_h * 4U));
    gpu_crc = UpdateCrc32(
        gpu_crc, std::span<const std::uint8_t>(mem.TranslatePhysical(tess_out_phys), 256U));
    suite_res->live_gpu_crc32 = ~gpu_crc;
    suite_res->live_gpu_parity_passed = true;
  }

  const std::array<std::uint32_t, 16U> results = {
      (decoded_elem_idx << 16U) | decoded_const_idx,
      packed_stream[0],
      dirty_range.physical_base_bytes,
      dirty_range.size_bytes,
      msl_mode_flags,
      (quad_conv.output_index_count << 16U) | quad_conv.primitive_count,
      quad_crc,
      (rect_conv.output_index_count << 16U) | rect_conv.rect_v3_base_index,
      rect_crc,
      std::bit_cast<std::uint32_t>(v3_extrap.x),
      std::bit_cast<std::uint32_t>(v3_extrap.y),
      strip_no_reset[2],
      strip_with_reset[2],
      (strip_conv_no_rst.primitive_count << 16U) | strip_conv_rst.primitive_count,
      gpu::IsPatchPrimitiveType(mock_backend.draws[2].primitive_type) ? 1U : 0U,
      cp_draw_summary,
  };
  out_words->assign(results.begin(), results.end());
  return true;
}

// ----------------------------------------------------------------------------
// Suite 7: hw_xma2_loop_straddle
// ----------------------------------------------------------------------------
class XmaBitWriter {
 public:
  void WriteBits(std::uint32_t value, std::uint32_t count) {
    for (std::uint32_t i = 0U; i < count; ++i) {
      const std::uint32_t shift = count - 1U - i;
      WriteBit((value >> shift) & 1U);
    }
  }

  void WriteBit(std::uint32_t bit) {
    const std::size_t byte_idx = bit_pos_ >> 3U;
    const std::uint32_t bit_shift = 7U - (bit_pos_ & 7U);
    if (byte_idx >= bytes_.size()) {
      bytes_.resize(byte_idx + 1U, 0U);
    }
    if ((bit & 1U) != 0U) {
      bytes_[byte_idx] |= static_cast<std::uint8_t>(1U << bit_shift);
    }
    ++bit_pos_;
  }

  [[nodiscard]] std::uint32_t bit_count() const noexcept { return bit_pos_; }
  [[nodiscard]] std::uint32_t ReadBit(std::uint32_t idx) const noexcept {
    return (static_cast<std::uint32_t>(bytes_[idx >> 3U]) >> (7U - (idx & 7U))) & 1U;
  }

 private:
  std::vector<std::uint8_t> bytes_;
  std::uint32_t bit_pos_ = 0U;
};

[[nodiscard]] XmaBitWriter BuildCleanRoomXma2MonoFrame(bool more_frames) {
  XmaBitWriter bw;
  bw.WriteBits(31U, 15U);  // 15-bit frame length prefix (31 bits total)
  bw.WriteBit(1U);         // fixed_channel_layout = 1
  bw.WriteBit(0U);         // max_subframe_len_bit = 0 -> 512 samples
  bw.WriteBits(0U, 8U);    // drc_gain = 0
  bw.WriteBit(0U);         // has_trim = 0
  bw.WriteBit(0U);         // ext_header = 0
  bw.WriteBit(0U);         // reserved = 0
  bw.WriteBit(0U);         // transmit_coefs[0] = 0
  bw.WriteBit(0U);         // 1-bit frame pad
  bw.WriteBit(more_frames ? 1U : 0U);
  return bw;
}

void WriteXmaPacketBit(std::array<std::uint8_t, apu::xma_packet_size_bytes>* pkt,
                       std::uint32_t bit_index, std::uint32_t bit_val) noexcept {
  const std::uint32_t byte_idx = bit_index >> 3U;
  const std::uint32_t shift = 7U - (bit_index & 7U);
  if (bit_val != 0U) {
    (*pkt)[byte_idx] |= static_cast<std::uint8_t>(1U << shift);
  } else {
    (*pkt)[byte_idx] &= static_cast<std::uint8_t>(~(1U << shift));
  }
}

void WriteXmaPacketBits(std::array<std::uint8_t, apu::xma_packet_size_bytes>* pkt,
                        std::uint32_t start_bit, std::uint32_t value,
                        std::uint32_t count) noexcept {
  for (std::uint32_t i = 0U; i < count; ++i) {
    WriteXmaPacketBit(pkt, start_bit + i, (value >> (count - 1U - i)) & 1U);
  }
}

[[nodiscard]] bool RunSuiteXma2LoopStraddle(const toml::table& manifest,
                                            std::vector<std::uint32_t>* out_words,
                                            std::string* err) {
  std::uint32_t inf_loop_ticks = 0U;
  std::uint32_t inf_subframe_start = 0U;
  std::uint32_t inf_subframe_end = 0U;
  std::uint32_t fin_loop_count = 0U;
  std::uint32_t fin_subframe_start = 0U;
  std::uint32_t fin_subframe_end = 0U;
  if (!ParseRequiredU32(manifest, "infinite_loop_ticks", &inf_loop_ticks, err) ||
      !ParseRequiredU32(manifest, "infinite_loop_subframe_start", &inf_subframe_start, err) ||
      !ParseRequiredU32(manifest, "infinite_loop_subframe_end", &inf_subframe_end, err) ||
      !ParseRequiredU32(manifest, "finite_loop_count", &fin_loop_count, err) ||
      !ParseRequiredU32(manifest, "finite_loop_subframe_start", &fin_subframe_start, err) ||
      !ParseRequiredU32(manifest, "finite_loop_subframe_end", &fin_subframe_end, err)) {
    return false;
  }

  memory::Memory mem;
  if (!mem.Initialize(memory::MemoryConfig{.protect_zero = true})) {
    *err = "Failed to initialize Memory for XMA2 loop straddle suite";
    return false;
  }

  const std::uint32_t ctx_guest =
      mem.AllocatePhysical(0x10000U, 4096U, memory::PageAccess::kReadWrite);
  const std::uint32_t in_buf0 =
      mem.AllocatePhysical(0x10000U, 4096U, memory::PageAccess::kReadWrite);
  const std::uint32_t in_buf1 =
      mem.AllocatePhysical(0x10000U, 4096U, memory::PageAccess::kReadWrite);
  const std::uint32_t out_buf =
      mem.AllocatePhysical(0x10000U, 4096U, memory::PageAccess::kReadWrite);
  if (ctx_guest == 0U || in_buf0 == 0U || in_buf1 == 0U || out_buf == 0U) {
    *err = "Failed to allocate guest XMA2 buffers";
    return false;
  }

  // Build 2 packets in input_buffer_0 + 1 packet in input_buffer_1:
  // - buf0 pkt0: Frame 0 at bit 32 (loop_start = 32), followed by 0x7FFF -> advances to pkt1.
  // - buf0 pkt1: Frame 1 starts at bit 16368 of pkt1 (bit 32752 of buf0: 16 bits in buf0 +
  //   15 continuation bits at bit 32..46 of buf1 pkt0 -> straddling input_buffer_0 ->
  //   input_buffer_1!).
  // - buf1 pkt0: 15 continuation bits of Frame 1 at bits 32..46, then Frame 2 at bits 47..77,
  //   then 0x7FFF with packet_skip_count = 0xFF (EOS).
  std::array<std::uint8_t, apu::xma_packet_size_bytes> b0_p0{};
  std::array<std::uint8_t, apu::xma_packet_size_bytes> b0_p1{};
  std::array<std::uint8_t, apu::xma_packet_size_bytes> b1_p0{};

  const XmaBitWriter frame0 = BuildCleanRoomXma2MonoFrame(false);
  const XmaBitWriter frame1 = BuildCleanRoomXma2MonoFrame(false);
  const XmaBitWriter frame2 = BuildCleanRoomXma2MonoFrame(false);

  const apu::XmaPacketHeader h_b0_p0{
      .frame_count = 1U,
      .frame_offset_in_bits = 0U,
      .packet_metadata = 1U,
      .packet_skip_count = 0U,
  };
  base::StoreBigEndian<std::uint32_t>(b0_p0.data(), apu::PackXmaPacketHeader(h_b0_p0));
  for (std::uint32_t b = 0U; b < frame0.bit_count(); ++b) {
    WriteXmaPacketBit(&b0_p0, apu::xma_packet_header_bits + b, frame0.ReadBit(b));
  }
  WriteXmaPacketBits(&b0_p0, apu::xma_packet_header_bits + frame0.bit_count(), 0x7FFFU, 15U);

  constexpr std::uint32_t p1_straddle_bit = apu::xma_packet_size_bits - 16U;  // 16368
  constexpr std::uint32_t buf0_straddle_start_bit =
      apu::xma_packet_size_bits + p1_straddle_bit;  // 32752
  const apu::XmaPacketHeader h_b0_p1{
      .frame_count = 1U,
      .frame_offset_in_bits =
          static_cast<std::uint16_t>(p1_straddle_bit - apu::xma_packet_header_bits),
      .packet_metadata = 1U,
      .packet_skip_count = 0U,
  };
  base::StoreBigEndian<std::uint32_t>(b0_p1.data(), apu::PackXmaPacketHeader(h_b0_p1));
  for (std::uint32_t b = 0U; b < 16U; ++b) {
    WriteXmaPacketBit(&b0_p1, p1_straddle_bit + b, frame1.ReadBit(b));
  }

  constexpr std::uint32_t tail_bits_in_b1 = 31U - 16U;  // 15 bits
  const apu::XmaPacketHeader h_b1_p0{
      .frame_count = 1U,
      .frame_offset_in_bits = static_cast<std::uint16_t>(tail_bits_in_b1),
      .packet_metadata = 1U,
      .packet_skip_count = apu::xma_packet_skip_eos,
  };
  base::StoreBigEndian<std::uint32_t>(b1_p0.data(), apu::PackXmaPacketHeader(h_b1_p0));
  for (std::uint32_t b = 16U; b < 31U; ++b) {
    WriteXmaPacketBit(&b1_p0, apu::xma_packet_header_bits + (b - 16U), frame1.ReadBit(b));
  }
  const std::uint32_t frame2_start_in_b1 = apu::xma_packet_header_bits + tail_bits_in_b1;  // 47
  for (std::uint32_t b = 0U; b < frame2.bit_count(); ++b) {
    WriteXmaPacketBit(&b1_p0, frame2_start_in_b1 + b, frame2.ReadBit(b));
  }
  WriteXmaPacketBits(&b1_p0, frame2_start_in_b1 + frame2.bit_count(), 0x7FFFU, 15U);

  mem.CopyToGuest(in_buf0, b0_p0.data(), b0_p0.size());
  mem.CopyToGuest(in_buf0 + apu::xma_packet_size_bytes, b0_p1.data(), b0_p1.size());
  mem.CopyToGuest(in_buf1, b1_p0.data(), b1_p0.size());
  mem.ZeroGuest(out_buf, 0x4000U);

  apu::XmaDecoder decoder;
  if (!decoder.Initialize(&mem, apu::XmaDecoderConfig{.enable_worker_thread = false})) {
    *err = "Failed to initialize XmaDecoder";
    return false;
  }

  // Case A: Infinite loop (loop_count == 255) straddling input_buffer_0 -> input_buffer_1
  // with loop_end = 32752 (start of straddling frame in buf0) + 128-sample seam trim!
  apu::XmaContextData inf_ctx{};
  inf_ctx.input_buffer_0_ptr = in_buf0;
  inf_ctx.input_buffer_0_packet_count = 2U;
  inf_ctx.input_buffer_0_valid = true;
  inf_ctx.input_buffer_1_ptr = in_buf1;
  inf_ctx.input_buffer_1_packet_count = 1U;
  inf_ctx.input_buffer_1_valid = true;
  inf_ctx.output_buffer_ptr = out_buf;
  inf_ctx.output_buffer_block_count = 31U;
  inf_ctx.output_buffer_valid = true;
  inf_ctx.subframe_decode_count = 4U;  // Decode ~1 frame worth of subframes per tick
  inf_ctx.loop_start = apu::xma_packet_header_bits;
  inf_ctx.loop_end = buf0_straddle_start_bit;
  inf_ctx.loop_count = apu::xma_infinite_loop_count;
  inf_ctx.loop_subframe_start = static_cast<std::uint8_t>(inf_subframe_start);
  inf_ctx.loop_subframe_end = static_cast<std::uint8_t>(inf_subframe_end);
  inf_ctx.sample_rate = 3U;
  inf_ctx.StoreToGuest(mem, ctx_guest);

  if (!decoder.BindContextGuestPtr(0U, ctx_guest) || !decoder.EnableContext(0U)) {
    *err = "Failed to bind/enable XMA context 0";
    return false;
  }

  std::uint32_t inf_loops_taken = 0U;
  std::uint32_t inf_frames_decoded = 0U;
  std::uint32_t inf_subframes_written = 0U;
  for (std::uint32_t tick = 0U; tick < inf_loop_ticks; ++tick) {
    apu::XmaContextData cur = apu::XmaContextData::LoadFromGuest(mem, ctx_guest);
    cur.output_buffer_read_offset = cur.output_buffer_write_offset;
    cur.output_buffer_valid = true;
    cur.StoreToGuest(mem, ctx_guest);

    const auto r = decoder.ProcessContext(0U);
    inf_loops_taken += r.loops_taken;
    inf_frames_decoded += r.frames_decoded;
    inf_subframes_written += r.subframes_written;
  }
  const apu::XmaContextData inf_after = apu::XmaContextData::LoadFromGuest(mem, ctx_guest);

  // Case B: Finite loop (loop_count == 2) with loop_end = 40 (inside straddled tail in buf1!)
  // running to completion through Frame 2 EOS, verifying exact decoded & trimmed sample counts!
  const std::uint32_t ctx_guest_fin = ctx_guest + 128U;
  const std::uint32_t out_buf_fin = out_buf + 0x4000U;
  mem.ZeroGuest(out_buf_fin, 0x4000U);

  apu::XmaContextData fin_ctx{};
  fin_ctx.input_buffer_0_ptr = in_buf0;
  fin_ctx.input_buffer_0_packet_count = 2U;
  fin_ctx.input_buffer_0_valid = true;
  fin_ctx.input_buffer_1_ptr = in_buf1;
  fin_ctx.input_buffer_1_packet_count = 1U;
  fin_ctx.input_buffer_1_valid = true;
  fin_ctx.output_buffer_ptr = out_buf_fin;
  fin_ctx.output_buffer_block_count = 31U;
  fin_ctx.output_buffer_valid = true;
  fin_ctx.subframe_decode_count = 15U;
  fin_ctx.loop_start = apu::xma_packet_header_bits;
  fin_ctx.loop_end = 40U;  // Inside Frame 1's straddled 15-bit tail in input_buffer_1!
  fin_ctx.loop_count = static_cast<std::uint8_t>(fin_loop_count);
  fin_ctx.loop_subframe_start = static_cast<std::uint8_t>(fin_subframe_start);
  fin_ctx.loop_subframe_end = static_cast<std::uint8_t>(fin_subframe_end);
  fin_ctx.sample_rate = 3U;
  fin_ctx.StoreToGuest(mem, ctx_guest_fin);

  if (!decoder.BindContextGuestPtr(1U, ctx_guest_fin) || !decoder.EnableContext(1U)) {
    *err = "Failed to bind/enable XMA context 1";
    return false;
  }

  std::uint32_t fin_loops_taken = 0U;
  std::uint32_t fin_frames_decoded = 0U;
  std::uint32_t fin_subframes_written = 0U;
  for (std::uint32_t tick = 0U; tick < 8U; ++tick) {
    apu::XmaContextData cur = apu::XmaContextData::LoadFromGuest(mem, ctx_guest_fin);
    cur.output_buffer_read_offset = cur.output_buffer_write_offset;
    cur.output_buffer_valid = true;
    cur.StoreToGuest(mem, ctx_guest_fin);

    const auto r = decoder.ProcessContext(1U);
    fin_loops_taken += r.loops_taken;
    fin_frames_decoded += r.frames_decoded;
    fin_subframes_written += r.subframes_written;
  }
  const apu::XmaContextData fin_after = apu::XmaContextData::LoadFromGuest(mem, ctx_guest_fin);

  const std::uint32_t fin_decoded_samples = fin_subframes_written * apu::xma_samples_per_subframe;
  const std::uint32_t fin_untrimmed_samples = fin_frames_decoded * apu::xma_samples_per_frame;
  const std::uint32_t fin_trimmed_samples = (fin_untrimmed_samples >= fin_decoded_samples)
                                                ? (fin_untrimmed_samples - fin_decoded_samples)
                                                : 0U;

  std::array<std::uint8_t, 31U * 256U> pcm_ring_bytes{};
  mem.CopyFromGuest(pcm_ring_bytes.data(), out_buf_fin, pcm_ring_bytes.size());
  const std::uint32_t fin_pcm_crc32 = ComputeCrc32(pcm_ring_bytes);

  decoder.Shutdown();

  const std::array<std::uint32_t, 12U> results = {
      inf_after.loop_count,   inf_loops_taken,
      inf_frames_decoded,     inf_subframes_written * apu::xma_samples_per_subframe,
      inf_after.error_status, fin_loops_taken,
      fin_after.loop_count,   fin_frames_decoded,
      fin_decoded_samples,    fin_trimmed_samples,
      fin_after.error_status, fin_pcm_crc32,
  };
  out_words->assign(results.begin(), results.end());
  return true;
}

// ----------------------------------------------------------------------------
// Suite 8: hw_xenos_tess_patches
// ----------------------------------------------------------------------------
[[nodiscard]] bool RunSuiteXenosTessPatches(const toml::table& manifest, bool try_live_metal4,
                                            bool require_live_metal4,
                                            HwGoldenSuiteResult* suite_res,
                                            std::vector<std::uint32_t>* out_words,
                                            std::string* err) {
  std::vector<std::uint32_t> pm4_words;
  std::vector<std::uint32_t> domain_vs_words;
  if (!ParseRequiredU32Array(manifest, "pm4_words", &pm4_words, err) ||
      !ParseRequiredU32Array(manifest, "domain_vs_words", &domain_vs_words, err)) {
    return false;
  }
  if (!VerifyGoldenHelperShadersCompile(err)) {
    return false;
  }

  // 1. VGT_HOS_CNTL mode decode & tessellation factor clamping across DISCRETE/CONTINUOUS/ADAPTIVE
  const auto m_disc = gpu::metal4::DecodeVgtHosTessMode(0U);
  const auto m_cont = gpu::metal4::DecodeVgtHosTessMode(1U);
  const auto m_adap = gpu::metal4::DecodeVgtHosTessMode(2U);
  const auto m_masked = gpu::metal4::DecodeVgtHosTessMode(0xFFFFFC02U);
  const std::uint32_t hos_modes_packed =
      (static_cast<std::uint32_t>(m_disc) << 24U) | (static_cast<std::uint32_t>(m_cont) << 16U) |
      (static_cast<std::uint32_t>(m_adap) << 8U) | static_cast<std::uint32_t>(m_masked);

  const auto d_lo =
      gpu::metal4::ComputeTessFactor(0.25F, gpu::metal4::TessellationMode::kDiscrete, 1.0F, 16.0F);
  const auto d_mid =
      gpu::metal4::ComputeTessFactor(3.95F, gpu::metal4::TessellationMode::kDiscrete, 1.0F, 16.0F);
  const auto d_hi =
      gpu::metal4::ComputeTessFactor(25.0F, gpu::metal4::TessellationMode::kDiscrete, 2.0F, 8.0F);
  const auto d_nan =
      gpu::metal4::ComputeTessFactor(std::numeric_limits<float>::quiet_NaN(),
                                     gpu::metal4::TessellationMode::kDiscrete, 3.0F, 12.0F);
  const std::uint32_t disc_segs_packed = ((d_lo.segments & 0xFFU) << 24U) |
                                         ((d_mid.segments & 0xFFU) << 16U) |
                                         ((d_hi.segments & 0xFFU) << 8U) | (d_nan.segments & 0xFFU);
  const auto disc_mid_f32_bits = std::bit_cast<std::uint32_t>(d_mid.clamped_factor);

  const auto c_1 =
      gpu::metal4::ComputeTessFactor(1.0F, gpu::metal4::TessellationMode::kContinuous, 1.0F, 16.0F);
  const auto c_105 = gpu::metal4::ComputeTessFactor(
      1.05F, gpu::metal4::TessellationMode::kContinuous, 1.0F, 16.0F);
  const auto c_201 = gpu::metal4::ComputeTessFactor(
      2.01F, gpu::metal4::TessellationMode::kContinuous, 1.0F, 16.0F);
  const auto c_55 =
      gpu::metal4::ComputeTessFactor(5.5F, gpu::metal4::TessellationMode::kContinuous, 1.0F, 16.0F);
  const std::uint32_t cont_segs_packed = ((c_1.segments & 0xFFU) << 24U) |
                                         ((c_105.segments & 0xFFU) << 16U) |
                                         ((c_201.segments & 0xFFU) << 8U) | (c_55.segments & 0xFFU);

  const auto a_25 =
      gpu::metal4::ComputeTessFactor(2.5F, gpu::metal4::TessellationMode::kAdaptive, 1.0F, 16.0F);
  const auto a_40 =
      gpu::metal4::ComputeTessFactor(4.0F, gpu::metal4::TessellationMode::kAdaptive, 1.0F, 16.0F);
  const auto a_45 =
      gpu::metal4::ComputeTessFactor(4.5F, gpu::metal4::TessellationMode::kAdaptive, 1.0F, 16.0F);
  const auto a_152 =
      gpu::metal4::ComputeTessFactor(15.2F, gpu::metal4::TessellationMode::kAdaptive, 1.0F, 16.0F);
  const std::uint32_t adap_segs_packed = ((a_25.segments & 0xFFU) << 24U) |
                                         ((a_40.segments & 0xFFU) << 16U) |
                                         ((a_45.segments & 0xFFU) << 8U) | (a_152.segments & 0xFFU);

  // 2. C0 continuous symmetry + barycentric / UV domain-coordinate invariance
  std::vector<std::uint32_t> coord_words;
  const auto record_spacing_curve = [&](float factor, gpu::metal4::TessellationMode mode) -> bool {
    const auto tf = gpu::metal4::ComputeTessFactor(factor, mode, 1.0F, 16.0F);
    std::vector<float> vals(tf.segments + 1U, 0.0F);
    for (std::uint32_t i = 0U; i <= tf.segments; ++i) {
      vals[i] = gpu::metal4::EvaluateTessCoord(i, tf.segments, tf.clamped_factor, mode);
      coord_words.push_back(std::bit_cast<std::uint32_t>(vals[i]));
      if (i > 0U && vals[i] < vals[i - 1U]) {
        return false;
      }
    }
    if (std::fabs(vals.front()) > 1e-6F || std::fabs(vals.back() - 1.0F) > 1e-6F) {
      return false;
    }
    for (std::uint32_t i = 0U; i <= tf.segments; ++i) {
      const float mirror_sum = vals[i] + vals[tf.segments - i];
      if (std::fabs(mirror_sum - 1.0F) > 1e-5F) {
        return false;
      }
    }
    return true;
  };
  if (!record_spacing_curve(2.5F, gpu::metal4::TessellationMode::kContinuous) ||
      !record_spacing_curve(4.0F, gpu::metal4::TessellationMode::kContinuous) ||
      !record_spacing_curve(5.5F, gpu::metal4::TessellationMode::kAdaptive) ||
      !record_spacing_curve(5.0F, gpu::metal4::TessellationMode::kDiscrete)) {
    *err = "Tessellation EvaluateTessCoord symmetry or monotonicity invariant failed";
    return false;
  }
  const std::uint32_t coord_curve_crc = ComputeBigEndianWordsCrc32(coord_words);

  std::vector<std::uint32_t> domain_words;
  // Triangle patch N=4 barycentric coordinates: u + v + w == 1.0 for all 15 vertices.
  constexpr std::uint32_t k_tri_n = 4U;
  for (std::uint32_t row = 0U; row <= k_tri_n; ++row) {
    for (std::uint32_t col = 0U; col <= (k_tri_n - row); ++col) {
      const std::uint32_t a_idx = k_tri_n - row - col;
      const float w = gpu::metal4::EvaluateTessCoord(row, k_tri_n, static_cast<float>(k_tri_n),
                                                     gpu::metal4::TessellationMode::kDiscrete);
      const float v = gpu::metal4::EvaluateTessCoord(col, k_tri_n, static_cast<float>(k_tri_n),
                                                     gpu::metal4::TessellationMode::kDiscrete);
      const float u = gpu::metal4::EvaluateTessCoord(a_idx, k_tri_n, static_cast<float>(k_tri_n),
                                                     gpu::metal4::TessellationMode::kDiscrete);
      if (std::fabs((u + v + w) - 1.0F) > 1e-6F) {
        *err = "Triangle patch barycentric partition-of-unity failed";
        return false;
      }
      domain_words.push_back(std::bit_cast<std::uint32_t>(u));
      domain_words.push_back(std::bit_cast<std::uint32_t>(v));
      domain_words.push_back(std::bit_cast<std::uint32_t>(w));
    }
  }
  // Quad patch continuous T=3.5 -> 4x4 grid (25 vertices) UV symmetry check.
  const auto quad_tf =
      gpu::metal4::ComputeTessFactor(3.5F, gpu::metal4::TessellationMode::kContinuous, 1.0F, 16.0F);
  for (std::uint32_t iy = 0U; iy <= quad_tf.segments; ++iy) {
    const float v = gpu::metal4::EvaluateTessCoord(iy, quad_tf.segments, quad_tf.clamped_factor,
                                                   gpu::metal4::TessellationMode::kContinuous);
    for (std::uint32_t ix = 0U; ix <= quad_tf.segments; ++ix) {
      const float u = gpu::metal4::EvaluateTessCoord(ix, quad_tf.segments, quad_tf.clamped_factor,
                                                     gpu::metal4::TessellationMode::kContinuous);
      domain_words.push_back(std::bit_cast<std::uint32_t>(u));
      domain_words.push_back(std::bit_cast<std::uint32_t>(v));
    }
  }
  const std::uint32_t domain_invariance_crc = ComputeBigEndianWordsCrc32(domain_words);

  // 3. Exact topology vertex / primitive / mesh-threadgroup counts across tri, quad, and line
  const auto tri4 = gpu::metal4::ComputeTessTopologyCounts(gpu::PrimitiveType::kTrianglePatch,
                                                           gpu::metal4::TessellationMode::kDiscrete,
                                                           {4.0F, 4.0F, 4.0F, 4.0F}, {4.0F, 4.0F});
  const auto tri16 = gpu::metal4::ComputeTessTopologyCounts(
      gpu::PrimitiveType::kTrianglePatch, gpu::metal4::TessellationMode::kDiscrete,
      {16.0F, 16.0F, 16.0F, 16.0F}, {16.0F, 16.0F});
  const auto quad8 = gpu::metal4::ComputeTessTopologyCounts(
      gpu::PrimitiveType::kQuadPatch, gpu::metal4::TessellationMode::kDiscrete,
      {8.0F, 8.0F, 8.0F, 8.0F}, {8.0F, 8.0F});
  const auto quad16 = gpu::metal4::ComputeTessTopologyCounts(
      gpu::PrimitiveType::kQuadPatch, gpu::metal4::TessellationMode::kDiscrete,
      {16.0F, 16.0F, 16.0F, 16.0F}, {16.0F, 16.0F});
  const auto line6 = gpu::metal4::ComputeTessTopologyCounts(
      gpu::PrimitiveType::kLinePatch, gpu::metal4::TessellationMode::kDiscrete,
      {6.0F, 1.0F, 1.0F, 1.0F}, {1.0F, 1.0F});
  const auto line55 = gpu::metal4::ComputeTessTopologyCounts(
      gpu::PrimitiveType::kLinePatch, gpu::metal4::TessellationMode::kContinuous,
      {5.5F, 1.0F, 1.0F, 1.0F}, {1.0F, 1.0F});
  const auto atri_ring = gpu::metal4::ComputeTessTopologyCounts(
      gpu::PrimitiveType::kTrianglePatch, gpu::metal4::TessellationMode::kAdaptive,
      {2.0F, 4.0F, 6.0F, 1.0F}, {4.0F, 4.0F});
  const auto aquad = gpu::metal4::ComputeTessTopologyCounts(
      gpu::PrimitiveType::kQuadPatch, gpu::metal4::TessellationMode::kAdaptive,
      {2.0F, 4.0F, 6.0F, 8.0F}, {4.0F, 4.0F});

  // 4. MTL4MeshRenderPipelineDescriptor domain/mesh MSL 4.1 invariance (zero legacy drawPatches)
  gpu::ucode::EmitOptions dom_opts{};
  dom_opts.tessellation_domain_mode = true;
  const auto dom_vs =
      gpu::ucode::CompileUcodeToMsl4(domain_vs_words, gpu::ucode::ShaderType::kVertex, dom_opts);

  gpu::ucode::EmitOptions mesh_opts{};
  mesh_opts.emit_mesh_callable_vs = true;
  const auto mesh_vs =
      gpu::ucode::CompileUcodeToMsl4(domain_vs_words, gpu::ucode::ShaderType::kVertex, mesh_opts);
  if (!dom_vs.ok || !mesh_vs.ok) {
    *err = "CompileUcodeToMsl4 failed on Suite 8 domain/mesh VS";
    return false;
  }

  const bool supports_all_patches =
      gpu::metal4::SupportsPrimitiveType(gpu::PrimitiveType::kTrianglePatch) &&
      gpu::metal4::SupportsPrimitiveType(gpu::PrimitiveType::kQuadPatch) &&
      gpu::metal4::SupportsPrimitiveType(gpu::PrimitiveType::kLinePatch) &&
      gpu::IsPatchPrimitiveType(gpu::PrimitiveType::kTrianglePatch) &&
      gpu::IsPatchPrimitiveType(gpu::PrimitiveType::kQuadPatch) &&
      gpu::IsPatchPrimitiveType(gpu::PrimitiveType::kLinePatch);
  const bool dom_sig_ok = dom_vs.is_tessellation_domain &&
                          dom_vs.msl_source.find("xenos_domain_eval(") != std::string::npos &&
                          dom_vs.msl_source.find("[[patch(") == std::string::npos &&
                          dom_vs.msl_source.find("drawPatches") == std::string::npos;
  const bool mesh_sig_ok =
      mesh_vs.is_mesh_callable_vs &&
      mesh_vs.msl_source.find("[[mesh]] void xenos_vs_mesh_main(") != std::string::npos &&
      mesh_vs.msl_source.find("[[patch(") == std::string::npos;
  const std::uint32_t mesh_msl4_flags =
      (supports_all_patches ? 1U : 0U) | (dom_sig_ok ? 2U : 0U) | (mesh_sig_ok ? 4U : 0U);

  // 5. Execute PM4 VGT_HOS_* + triangle/quad/line patch draws through CommandProcessor
  memory::Memory mem;
  if (!mem.Initialize(memory::MemoryConfig{.protect_zero = true})) {
    *err = "Failed to initialize Memory for Suite 8 CommandProcessor";
    return false;
  }
  const std::uint32_t ib_guest =
      mem.AllocatePhysical(0x10000U, 4096U, memory::PageAccess::kReadWrite);
  if (ib_guest == 0U) {
    *err = "Failed to allocate guest PM4 indirect buffer for Suite 8";
    return false;
  }
  for (std::size_t i = 0U; i < pm4_words.size(); ++i) {
    mem.Write<std::uint32_t>(ib_guest + static_cast<std::uint32_t>(i * 4U), pm4_words[i]);
  }
  GoldenMockCommandBackend mock_backend;
  gpu::CommandProcessor cp(&mem, &mock_backend);
  if (!cp.ExecuteIndirectBuffer(memory::Memory::PhysicalMirrorToPhysical(ib_guest),
                                static_cast<std::uint32_t>(pm4_words.size()))) {
    *err = "CommandProcessor::ExecuteIndirectBuffer failed on Suite 8 PM4 stream";
    return false;
  }
  if (mock_backend.draws.size() != 3U) {
    *err = "Expected 3 patch draws (tri, quad, line) from Suite 8 PM4 stream";
    return false;
  }
  const std::uint32_t pm4_draws_packed =
      (static_cast<std::uint32_t>(mock_backend.draws.size()) << 24U) |
      (static_cast<std::uint32_t>(mock_backend.draws[0].primitive_type) << 16U) |
      (static_cast<std::uint32_t>(mock_backend.draws[1].primitive_type) << 8U) |
      static_cast<std::uint32_t>(mock_backend.draws[2].primitive_type);
  const std::uint32_t final_hos_cntl = cp.register_file().Read(gpu::Register::kVgtHosCntl);
  const std::uint32_t final_hos_max = cp.register_file().Read(gpu::Register::kVgtHosMaxTessLevel);
  const std::uint32_t final_hos_min = cp.register_file().Read(gpu::Register::kVgtHosMinTessLevel);
  const std::uint32_t final_hos_reuse = cp.register_file().Read(gpu::Register::kVgtHosReuseDepth);

  // 6. Real PM4 -> Metal4GraphicsSystem live Mesh-shader tessellation verification (--gpu=metal4)
  const LiveMetal4ProbeStatus probe =
      ProbeLiveMetal4ForGolden(try_live_metal4, require_live_metal4, suite_res, err);
  if (probe == LiveMetal4ProbeStatus::kUnavailableRequiredFail) {
    return false;
  }
  if (probe == LiveMetal4ProbeStatus::kReady) {
    constexpr std::uint32_t k_w = 64U;
    constexpr std::uint32_t k_h = 64U;
    gpu::metal4::Metal4GraphicsSystem gpu(MakeLiveGoldenMetal4Config(k_w, k_h));
    if (!gpu.Initialize(&mem)) {
      *err = "Suite 8: Metal4GraphicsSystem::Initialize failed";
      return false;
    }
    const std::uint32_t scratch_va =
        mem.AllocatePhysical(0x80000U, 4096U, memory::PageAccess::kReadWrite);
    if (scratch_va == 0U) {
      gpu.Shutdown();
      *err = "Suite 8: failed to allocate live Metal 4 guest buffers";
      return false;
    }
    const std::uint32_t base_phys = memory::Memory::PhysicalMirrorToPhysical(scratch_va);
    const std::uint32_t ps_phys = base_phys + 0x00000U;
    const std::uint32_t vb_tri_phys = base_phys + 0x01000U;
    const std::uint32_t vb_quad_phys = base_phys + 0x02000U;
    const std::uint32_t vb_line_phys = base_phys + 0x03000U;
    const std::uint32_t ib_tri_phys = base_phys + 0x04000U;
    const std::uint32_t ib_quad_phys = base_phys + 0x06000U;
    const std::uint32_t ib_line_phys = base_phys + 0x08000U;
    const std::uint32_t fb_tri_phys = base_phys + 0x10000U;
    const std::uint32_t fb_quad_phys = base_phys + 0x20000U;
    const std::uint32_t fb_line_phys = base_phys + 0x30000U;

    const auto ps = BuildGoldenPassThroughPsUcode();
    WriteBeWordsToPhysical(mem, ps_phys, ps);

    // 32-byte control points: pos(float4) + color(float4).
    const std::array<float, 24U> tri_cps = {
        -1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F,  0.0F, 1.0F, -1.0F, -1.0F, 0.5F, 1.0F,
        1.0F,  0.0F, 0.0F, 1.0F, 1.0F, -1.0F, 0.5F, 1.0F, 1.0F,  0.0F,  0.0F, 1.0F,
    };
    const std::array<float, 32U> quad_cps = {
        -1.0F, -1.0F, 0.5F,  1.0F, 0.0F, 1.0F, 0.0F, 1.0F, 1.0F, -1.0F, 0.5F,
        1.0F,  0.0F,  1.0F,  0.0F, 1.0F, 1.0F, 1.0F, 0.5F, 1.0F, 0.0F,  1.0F,
        0.0F,  1.0F,  -1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F,
    };
    const std::array<float, 16U> line_cps = {
        -1.0F, 0.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F,
        1.0F,  0.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F,
    };
    WriteBeFloatsToPhysical(mem, vb_tri_phys, tri_cps);
    WriteBeFloatsToPhysical(mem, vb_quad_phys, quad_cps);
    WriteBeFloatsToPhysical(mem, vb_line_phys, line_cps);
    std::memset(mem.TranslatePhysical(fb_tri_phys), 0, k_w * k_h * 4U);
    std::memset(mem.TranslatePhysical(fb_quad_phys), 0, k_w * k_h * 4U);
    std::memset(mem.TranslatePhysical(fb_line_phys), 0, k_w * k_h * 4U);

    // Pass A: Discrete Triangle Patch (N=4) via MTL4MeshRenderPipelineDescriptor + guest PS
    GoldenPm4StreamBuilder pm4;
    pm4.ImLoad(gpu::ShaderType::kPixel, ps_phys, static_cast<std::uint32_t>(ps.size()));
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                               gpu::MsaaSamples::k1X, 0U, 512U,
                               gpu::DepthRenderTargetFormat::kD24S8);
    pm4.WriteReg(gpu::Register::kPaSuScModeCntl, 0U);
    pm4.WriteReg(gpu::Register::kVgtHosCntl, 0U);
    pm4.WriteReg(gpu::Register::kVgtHosMinTessLevel, std::bit_cast<std::uint32_t>(1.0F));
    pm4.WriteReg(gpu::Register::kVgtHosMaxTessLevel, std::bit_cast<std::uint32_t>(4.0F));
    pm4.WriteReg(gpu::Register::kVgtHosReuseDepth, 16U);
    pm4.WriteVertexFetchConst(0U, vb_tri_phys, static_cast<std::uint32_t>(tri_cps.size()),
                              gpu::Endian::k8in32);
    pm4.DrawAuto(gpu::PrimitiveType::kTrianglePatch, 3U);
    pm4.EmitResolveToGuest(fb_tri_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                           gpu::CopySampleSelect::kSample0, 0, true, 0U);
    pm4.EmitXeSwapTiledRgba8(fb_tri_phys, k_w, k_h);

    std::vector<std::uint8_t> rgba_tri;
    if (!pm4.Submit(mem, *gpu.command_processor(), ib_tri_phys) ||
        !gpu.ReadbackLastFrameRGBA8(&rgba_tri)) {
      gpu.Shutdown();
      *err = "Suite 8: live Metal 4 PM4 discrete kTrianglePatch mesh draw/resolve failed";
      return false;
    }
    const auto p_tri_in = SampleRgba8Golden(rgba_tri, k_w, 12U, 52U);
    const auto p_tri_out = SampleRgba8Golden(rgba_tri, k_w, 52U, 12U);
    if (!PixelNearRgba(p_tri_in, 255U, 0U, 0U, 255U, 8) || p_tri_out[0] > 8U || p_tri_out[1] > 8U ||
        p_tri_out[2] > 8U) {
      gpu.Shutdown();
      *err = "Suite 8: live Metal 4 PM4 kTrianglePatch pixel coverage mismatch";
      return false;
    }

    // Pass B: Continuous Quad Patch (T=5.5 -> fractional-even 6x6, 100% watertight!)
    pm4.Clear();
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                               gpu::MsaaSamples::k1X, 0U, 512U,
                               gpu::DepthRenderTargetFormat::kD24S8);
    pm4.WriteReg(gpu::Register::kPaSuScModeCntl, 0U);
    pm4.WriteReg(gpu::Register::kVgtHosCntl, 1U);
    pm4.WriteReg(gpu::Register::kVgtHosMinTessLevel, std::bit_cast<std::uint32_t>(1.0F));
    pm4.WriteReg(gpu::Register::kVgtHosMaxTessLevel, std::bit_cast<std::uint32_t>(5.5F));
    pm4.WriteReg(gpu::Register::kVgtHosReuseDepth, 16U);
    pm4.WriteVertexFetchConst(0U, vb_quad_phys, static_cast<std::uint32_t>(quad_cps.size()),
                              gpu::Endian::k8in32);
    pm4.DrawAuto(gpu::PrimitiveType::kQuadPatch, 4U);
    pm4.EmitResolveToGuest(fb_quad_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                           gpu::CopySampleSelect::kSample0, 0, true, 0U);
    pm4.EmitXeSwapTiledRgba8(fb_quad_phys, k_w, k_h);

    std::vector<std::uint8_t> rgba_quad;
    if (!pm4.Submit(mem, *gpu.command_processor(), ib_quad_phys) ||
        !gpu.ReadbackLastFrameRGBA8(&rgba_quad)) {
      gpu.Shutdown();
      *err = "Suite 8: live Metal 4 PM4 continuous kQuadPatch mesh draw/resolve failed";
      return false;
    }
    for (std::uint32_t y = 0U; y < k_h; ++y) {
      for (std::uint32_t x = 0U; x < k_w; ++x) {
        const auto px = SampleRgba8Golden(rgba_quad, k_w, x, y);
        if (!PixelNearRgba(px, 0U, 255U, 0U, 255U, 8)) {
          gpu.Shutdown();
          *err = "Suite 8: live Metal 4 PM4 continuous kQuadPatch crack/coverage mismatch";
          return false;
        }
      }
    }
    // Verify bit-exact resolved guest RAM matches CPU mathematical reference (all 0xFF00FF00).
    const auto* quad_raw =
        reinterpret_cast<const std::uint32_t*>(mem.TranslatePhysical(fb_quad_phys));
    for (std::size_t i = 0U; i < static_cast<std::size_t>(k_w) * k_h; ++i) {
      if (quad_raw[i] != 0xFF00FF00U) {
        gpu.Shutdown();
        *err = "Suite 8: live Metal 4 PM4 kQuadPatch resolved guest RAM word mismatch";
        return false;
      }
    }

    // Pass C: Adaptive Line Patch (min=2.0, max=8.0) along horizontal center y=0
    pm4.Clear();
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                               gpu::MsaaSamples::k1X, 0U, 512U,
                               gpu::DepthRenderTargetFormat::kD24S8);
    pm4.WriteReg(gpu::Register::kPaSuScModeCntl, 0U);
    pm4.WriteReg(gpu::Register::kVgtHosCntl, 2U);
    pm4.WriteReg(gpu::Register::kVgtHosMinTessLevel, std::bit_cast<std::uint32_t>(2.0F));
    pm4.WriteReg(gpu::Register::kVgtHosMaxTessLevel, std::bit_cast<std::uint32_t>(8.0F));
    pm4.WriteReg(gpu::Register::kVgtHosReuseDepth, 16U);
    pm4.WriteVertexFetchConst(0U, vb_line_phys, static_cast<std::uint32_t>(line_cps.size()),
                              gpu::Endian::k8in32);
    pm4.DrawAuto(gpu::PrimitiveType::kLinePatch, 2U);
    pm4.EmitResolveToGuest(fb_line_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                           gpu::CopySampleSelect::kSample0, 0, true, 0U);
    pm4.EmitXeSwapTiledRgba8(fb_line_phys, k_w, k_h);

    std::vector<std::uint8_t> rgba_line;
    const bool line_submit_ok = pm4.Submit(mem, *gpu.command_processor(), ib_line_phys);
    const bool line_read_ok = line_submit_ok && gpu.ReadbackLastFrameRGBA8(&rgba_line);
    const auto stats = gpu.Stats();
    gpu.Shutdown();

    if (!line_submit_ok || !line_read_ok || stats.tess_draws < 3U || stats.mesh_shader_draws < 3U ||
        stats.resolves_executed < 3U) {
      *err = "Suite 8: live Metal 4 PM4 adaptive kLinePatch mesh draw/resolve failed";
      return false;
    }
    std::uint32_t lit_line_cols = 0U;
    for (std::uint32_t x = 4U; x < k_w - 4U; ++x) {
      bool col_lit = false;
      for (std::uint32_t y = 30U; y <= 34U; ++y) {
        const auto px = SampleRgba8Golden(rgba_line, k_w, x, y);
        if (px[2] >= 240U && px[0] <= 8U && px[1] <= 8U) {
          col_lit = true;
          break;
        }
      }
      if (col_lit) {
        ++lit_line_cols;
      }
    }
    const auto p_line_top = SampleRgba8Golden(rgba_line, k_w, 32U, 8U);
    const auto p_line_bot = SampleRgba8Golden(rgba_line, k_w, 32U, 56U);
    if (lit_line_cols < 50U || p_line_top[2] > 8U || p_line_bot[2] > 8U) {
      *err = "Suite 8: live Metal 4 PM4 adaptive kLinePatch rasterized line coverage mismatch";
      return false;
    }

    std::uint32_t gpu_crc = 0xFFFFFFFFU;
    gpu_crc = UpdateCrc32(
        gpu_crc, std::span<const std::uint8_t>(mem.TranslatePhysical(fb_tri_phys), k_w * k_h * 4U));
    gpu_crc = UpdateCrc32(gpu_crc, std::span<const std::uint8_t>(
                                       mem.TranslatePhysical(fb_quad_phys), k_w * k_h * 4U));
    gpu_crc = UpdateCrc32(gpu_crc, std::span<const std::uint8_t>(
                                       mem.TranslatePhysical(fb_line_phys), k_w * k_h * 4U));
    suite_res->live_gpu_crc32 = ~gpu_crc;
    suite_res->live_gpu_parity_passed = true;
  }

  const std::array<std::uint32_t, 20U> results = {
      hos_modes_packed,
      disc_segs_packed,
      disc_mid_f32_bits,
      cont_segs_packed,
      adap_segs_packed,
      coord_curve_crc,
      domain_invariance_crc,
      (tri4.vertex_count << 16U) | (tri4.primitive_count << 8U) | tri4.mesh_threadgroups,
      (tri16.vertex_count << 16U) | (tri16.primitive_count << 4U) | tri16.mesh_threadgroups,
      (quad8.vertex_count << 16U) | (quad8.primitive_count << 4U) | quad8.mesh_threadgroups,
      (quad16.vertex_count << 16U) | (quad16.primitive_count << 4U) | quad16.mesh_threadgroups,
      (line6.vertex_count << 24U) | (line6.primitive_count << 16U) | (line55.vertex_count << 8U) |
          line55.primitive_count,
      (atri_ring.vertex_count << 16U) | (atri_ring.primitive_count << 8U) |
          atri_ring.mesh_threadgroups,
      (aquad.vertex_count << 16U) | (aquad.primitive_count << 8U) | aquad.mesh_threadgroups,
      mesh_msl4_flags,
      pm4_draws_packed,
      final_hos_cntl,
      final_hos_max,
      final_hos_min,
      final_hos_reuse,
  };
  out_words->assign(results.begin(), results.end());
  return true;
}

// ----------------------------------------------------------------------------
// Suite 9: hw_xenos_cube_array_resolve
// ----------------------------------------------------------------------------
[[nodiscard]] bool RunSuiteXenosCubeArrayResolve(const toml::table& manifest, bool try_live_metal4,
                                                 bool require_live_metal4,
                                                 HwGoldenSuiteResult* suite_res,
                                                 std::vector<std::uint32_t>* out_words,
                                                 std::string* err) {
  std::vector<std::uint32_t> pm4_words;
  std::vector<std::uint32_t> ps_cube_lod_words;
  if (!ParseRequiredU32Array(manifest, "pm4_words", &pm4_words, err) ||
      !ParseRequiredU32Array(manifest, "ps_cube_lod_words", &ps_cube_lod_words, err)) {
    return false;
  }
  if (!VerifyGoldenHelperShadersCompile(err)) {
    return false;
  }

  // 1. All 6 cubemap faces (+X/-X/+Y/-Y/+Z/-Z): xenos_cube <-> xenos_cube_face_uv_to_dir
  const std::array<std::array<float, 3U>, 6U> offcenter_dirs = {{
      {4.0F, -1.5F, 2.5F},    // Face 0 (+X)
      {-4.0F, 1.5F, -2.5F},   // Face 1 (-X)
      {-1.0F, 4.0F, 2.0F},    // Face 2 (+Y)
      {1.0F, -4.0F, -2.0F},   // Face 3 (-Y)
      {2.0F, 1.0F, 4.0F},     // Face 4 (+Z)
      {-2.0F, -1.0F, -4.0F},  // Face 5 (-Z)
  }};
  std::uint32_t face_ids_packed = 0U;
  std::uint32_t exact_rt_mask = 0U;
  std::array<std::uint32_t, 18U> recon_dir_words{};
  for (std::uint32_t f = 0U; f < 6U; ++f) {
    const float x = offcenter_dirs[f][0];
    const float y = offcenter_dirs[f][1];
    const float z = offcenter_dirs[f][2];
    const auto cube_out = EvalXenosCubeRef({z, z, x, y}, {y, x, z, z});
    const auto face_id = static_cast<std::uint32_t>(std::lround(cube_out[3]));
    face_ids_packed |= ((face_id & 0xFU) << (f * 4U));

    const float inv_2ma = 1.0F / std::fabs(cube_out[2]);
    const float s_biased = (cube_out[1] * inv_2ma) + 1.5F;
    const float t_biased = (cube_out[0] * inv_2ma) + 1.5F;
    const auto recon = EvalXenosCubeFaceUvToDirRef(s_biased, t_biased, cube_out[3]);

    const float ma = std::max({std::fabs(x), std::fabs(y), std::fabs(z)});
    if (std::fabs(recon[0] - (x / ma)) <= 1e-6F && std::fabs(recon[1] - (y / ma)) <= 1e-6F &&
        std::fabs(recon[2] - (z / ma)) <= 1e-6F && face_id == f) {
      exact_rt_mask |= (1U << f);
    }
    recon_dir_words[f * 3U + 0U] = std::bit_cast<std::uint32_t>(recon[0]);
    recon_dir_words[f * 3U + 1U] = std::bit_cast<std::uint32_t>(recon[1]);
    recon_dir_words[f * 3U + 2U] = std::bit_cast<std::uint32_t>(recon[2]);
  }
  const std::uint32_t cube_ids_and_mask = (face_ids_packed << 8U) | exact_rt_mask;
  const std::uint32_t cube_dirs_crc = ComputeBigEndianWordsCrc32(recon_dir_words);

  // 2. SQ_TEX Cube & 2D-Array fetch descriptors, mip packing, and 64x64 2D tiling bijectivity
  gpu::TextureFetchConstant cube_tfc{};
  cube_tfc.words[0] = 2U | (1U << 31U);  // type=2, tiled=1
  cube_tfc.words[1] = static_cast<std::uint32_t>(gpu::TextureFormat::k_8_8_8_8) | 0x02000000U;
  cube_tfc.words[2] = (63U & 0x1FFFU) | ((63U & 0x1FFFU) << 13U);
  cube_tfc.words[3] = gpu::PackTextureFetchSwizzle(0x688U);
  cube_tfc.words[4] = (6U << 6U);  // mip_max_level = 6 (7 mips: 64..1)
  cube_tfc.words[5] =
      (static_cast<std::uint32_t>(gpu::TextureDimension::kCube) << 9U) | (1U << 11U);

  const gpu::TextureMipLayout cube_layout = gpu::CalculateTextureMipLayout(gpu::TextureLayoutDesc{
      .format = gpu::TextureFormat::k_8_8_8_8,
      .dimension = gpu::TextureDimension::kCube,
      .width = 64U,
      .height = 64U,
      .depth = 6U,
      .mip_levels = 7U,
      .tiled = true,
      .packed_mips = true,
  });
  const std::uint32_t cube_dim_and_base =
      (static_cast<std::uint32_t>(cube_tfc.dimension()) << 24U) |
      (cube_layout.base_level_bytes & 0xFFFFFFU);
  const std::uint32_t cube_mip_summary = (cube_layout.mip_count << 16U) |
                                         (cube_layout.packed_mip_level << 8U) |
                                         (cube_layout.levels[2].packed_offset.x_blocks & 0xFFU);

  std::vector<std::uint32_t> packed_mip_words;
  for (std::uint32_t lv = cube_layout.packed_mip_level; lv < cube_layout.mip_count; ++lv) {
    const auto off = cube_layout.levels[lv].packed_offset;
    packed_mip_words.push_back((off.x_blocks << 16U) | (off.y_blocks << 8U) | off.z_slices);
  }
  std::bitset<4096U> seen_tiled_blocks{};
  for (std::uint32_t y = 0U; y < 64U; ++y) {
    for (std::uint32_t x = 0U; x < 64U; ++x) {
      const std::uint32_t blk = gpu::TiledBlockIndex2D(x, y, 64U, 4U);
      if (blk < 4096U) {
        seen_tiled_blocks.set(blk);
      }
    }
  }
  packed_mip_words.push_back(static_cast<std::uint32_t>(seen_tiled_blocks.count()));
  const std::uint32_t packed_mips_and_tiling_crc = ComputeBigEndianWordsCrc32(packed_mip_words);

  gpu::TextureFetchConstant arr_tfc{};
  arr_tfc.words[0] = 2U | (1U << 31U);
  arr_tfc.words[1] =
      static_cast<std::uint32_t>(gpu::TextureFormat::k_8_8_8_8) | (1U << 10U) | 0x02100000U;
  arr_tfc.words[2] = (63U & 0x1FFFU) | ((63U & 0x1FFFU) << 13U) | ((3U & 0x3FU) << 26U);  // depth=4
  arr_tfc.words[3] = gpu::PackTextureFetchSwizzle(0x688U);
  arr_tfc.words[4] = 0U;
  arr_tfc.words[5] = static_cast<std::uint32_t>(gpu::TextureDimension::k2D) << 9U;

  const gpu::TextureMipLayout arr_layout = gpu::CalculateTextureMipLayout(gpu::TextureLayoutDesc{
      .format = gpu::TextureFormat::k_8_8_8_8,
      .dimension = gpu::TextureDimension::k2D,
      .width = 64U,
      .height = 64U,
      .depth = 4U,
      .mip_levels = 1U,
      .tiled = true,
      .packed_mips = false,
  });
  const std::uint32_t arr_tfc_dims = ((arr_tfc.stacked() ? 1U : 0U) << 28U) |
                                     (arr_tfc.depth_stack() << 20U) |
                                     (arr_tfc.width_stack() << 10U) | arr_tfc.height_stack();
  const std::uint32_t arr_layout_kib = ((arr_layout.base_level_bytes / 1024U) << 16U) |
                                       (arr_layout.levels[0].slice_pitch_bytes / 1024U);

  // 3. Execute PM4 stream: 6 cubemap face resolves (64x64) + 4 2D-array slice resolves (48x48)
  memory::Memory mem;
  if (!mem.Initialize(memory::MemoryConfig{.protect_zero = true})) {
    *err = "Failed to initialize Memory for Suite 9 CommandProcessor";
    return false;
  }
  const std::uint32_t ib_guest =
      mem.AllocatePhysical(0x10000U, 4096U, memory::PageAccess::kReadWrite);
  if (ib_guest == 0U) {
    *err = "Failed to allocate guest PM4 indirect buffer for Suite 9";
    return false;
  }
  for (std::size_t i = 0U; i < pm4_words.size(); ++i) {
    mem.Write<std::uint32_t>(ib_guest + static_cast<std::uint32_t>(i * 4U), pm4_words[i]);
  }
  GoldenMockCommandBackend mock_backend;
  gpu::CommandProcessor cp(&mem, &mock_backend);
  if (!cp.ExecuteIndirectBuffer(memory::Memory::PhysicalMirrorToPhysical(ib_guest),
                                static_cast<std::uint32_t>(pm4_words.size()))) {
    *err = "CommandProcessor::ExecuteIndirectBuffer failed on Suite 9 PM4 stream";
    return false;
  }
  if (mock_backend.resolves.size() != 10U) {
    *err = "Expected 10 resolves (6 cube faces + 4 array slices) from Suite 9 PM4 stream";
    return false;
  }

  std::array<std::uint32_t, 6U> cube_face_bases{};
  for (std::uint32_t f = 0U; f < 6U; ++f) {
    const auto creq =
        gpu::metal4::EdramManager::BuildColorResolveRequest(mock_backend.resolves[f], 64U, 64U);
    cube_face_bases[f] = creq.dest_base_bytes;
  }
  const auto face3_dreq =
      gpu::metal4::EdramManager::BuildDepthResolveRequest(mock_backend.resolves[3], 64U, 64U);

  gpu::ResolveInfo non_array_info = mock_backend.resolves[3];
  non_array_info.copy_dest_info.set_copy_dest_array(false);
  const auto non_array_creq =
      gpu::metal4::EdramManager::BuildColorResolveRequest(non_array_info, 64U, 64U);

  std::array<std::uint32_t, 4U> arr_slice_bases{};
  for (std::uint32_t s = 0U; s < 4U; ++s) {
    const auto creq = gpu::metal4::EdramManager::BuildColorResolveRequest(
        mock_backend.resolves[6U + s], 48U, 48U);
    arr_slice_bases[s] = creq.dest_base_bytes;
  }

  const std::uint32_t cube_resolve_summary =
      (6U << 24U) | ((cube_face_bases[1] - cube_face_bases[0]) & 0xFFFFFFU);
  const std::uint32_t cube_f0_f5_delta = cube_face_bases[5] - cube_face_bases[0];
  const std::uint32_t non_array_delta = non_array_creq.dest_base_bytes - 0x02000000U;
  const std::uint32_t arr_48x48_stride = arr_slice_bases[1] - arr_slice_bases[0];
  const std::uint32_t arr_bases_crc = ComputeBigEndianWordsCrc32(arr_slice_bases);

  // 4. SQ_TEX_4 mip_min_level [5:2], mip_max_level [9:6], S5.5 lod_bias [21:12] + MSL 4.1 emission
  gpu::TextureFetchConstant tfc_lod_pos{};
  // mip_min=2 (2<<2), mip_max=5 (5<<6), lod_bias_raw=+48 (+1.5f) at [21:12]
  tfc_lod_pos.words[4] = (2U << 2U) | (5U << 6U) | ((48U & 0x3FFU) << 12U);

  gpu::TextureFetchConstant tfc_lod_neg{};
  // mip_min=6, mip_max=2 (inverted -> effective max clamps to 6!), lod_bias_raw=-32 (-1.0f)
  tfc_lod_neg.words[4] =
      (6U << 2U) | (2U << 6U) | ((static_cast<std::uint32_t>(-32) & 0x3FFU) << 12U);

  gpu::TextureFetchConstant tfc_lod_min_ext{};
  tfc_lod_min_ext.words[4] = (static_cast<std::uint32_t>(-512) & 0x3FFU) << 12U;  // -16.0f
  gpu::TextureFetchConstant tfc_lod_max_ext{};
  tfc_lod_max_ext.words[4] = (511U & 0x3FFU) << 12U;  // +15.96875f

  const std::uint32_t mip_normal_packed =
      (tfc_lod_pos.mip_min_level() << 16U) | tfc_lod_pos.mip_max_level();
  const std::uint32_t mip_inverted_clamped =
      (tfc_lod_neg.mip_min_level() << 16U) |
      std::max(tfc_lod_neg.mip_min_level(), tfc_lod_neg.mip_max_level());
  const auto lod_pos_bits = std::bit_cast<std::uint32_t>(tfc_lod_pos.lod_bias());
  const auto lod_neg_bits = std::bit_cast<std::uint32_t>(tfc_lod_neg.lod_bias());
  const std::array<std::uint32_t, 2U> lod_extreme_bits = {
      std::bit_cast<std::uint32_t>(tfc_lod_min_ext.lod_bias()),
      std::bit_cast<std::uint32_t>(tfc_lod_max_ext.lod_bias()),
  };
  const std::uint32_t lod_extremes_crc = ComputeBigEndianWordsCrc32(lod_extreme_bits);

  const std::uint32_t packed_meta_neg =
      gpu::ucode::PackTextureFetchMetaWord(0x688U, tfc_lod_neg.lod_bias_raw(), 2U, 2U, 2U, false);
  const std::int32_t signed_bias_raw = base::SignExtend<10U>((packed_meta_neg >> 12U) & 0x3FFU);
  if (signed_bias_raw != -32) {
    *err = "PackTextureFetchMetaWord S5.5 lod_bias round-trip mismatch";
    return false;
  }

  const auto compiled_ps =
      gpu::ucode::CompileUcodeToMsl4(ps_cube_lod_words, gpu::ucode::ShaderType::kPixel);
  if (!compiled_ps.ok) {
    *err = "CompileUcodeToMsl4 failed on Suite 9 cube+lod PS: " + compiled_ps.error;
    return false;
  }
  const bool has_cube_fn =
      compiled_ps.msl_source.find("xenos_cube(") != std::string::npos &&
      compiled_ps.msl_source.find("xenos_cube_face_uv_to_dir(") != std::string::npos;
  const bool has_tex_types =
      compiled_ps.msl_source.find("texturecube<float, access::sample>") != std::string::npos &&
      compiled_ps.msl_source.find("texture2d<float, access::sample>") != std::string::npos;
  const bool has_cube_lod_bias =
      compiled_ps.msl_source.find("bias(1.0f + xenos_sampler_lod_bias(fetch_consts, 1u))") !=
      std::string::npos;
  const bool has_2d_lod_bias =
      compiled_ps.msl_source.find("bias(xenos_sampler_lod_bias(fetch_consts, 2u))") !=
      std::string::npos;
  const std::uint32_t msl_cube_lod_flags = (has_cube_fn ? 1U : 0U) | (has_tex_types ? 2U : 0U) |
                                           (has_cube_lod_bias ? 4U : 0U) |
                                           (has_2d_lod_bias ? 8U : 0U);

  // 5. Real PM4 -> Metal4GraphicsSystem live 6-face cubemap + 2D-array + mip clamp (--gpu=metal4)
  const LiveMetal4ProbeStatus probe =
      ProbeLiveMetal4ForGolden(try_live_metal4, require_live_metal4, suite_res, err);
  if (probe == LiveMetal4ProbeStatus::kUnavailableRequiredFail) {
    return false;
  }
  if (probe == LiveMetal4ProbeStatus::kReady) {
    constexpr std::uint32_t k_w = 64U;
    constexpr std::uint32_t k_h = 64U;
    constexpr std::uint32_t k_slice_bytes = k_w * k_h * 4U;  // 16,384 B
    gpu::metal4::Metal4GraphicsSystem gpu(MakeLiveGoldenMetal4Config(k_w, k_h));
    if (!gpu.Initialize(&mem)) {
      *err = "Suite 9: Metal4GraphicsSystem::Initialize failed";
      return false;
    }
    const std::uint32_t scratch_va =
        mem.AllocatePhysical(0x100000U, 4096U, memory::PageAccess::kReadWrite);
    if (scratch_va == 0U) {
      gpu.Shutdown();
      *err = "Suite 9: failed to allocate live Metal 4 guest buffers";
      return false;
    }
    const std::uint32_t base_phys = memory::Memory::PhysicalMirrorToPhysical(scratch_va);
    const std::uint32_t vs_phys = base_phys + 0x00000U;
    const std::uint32_t ps_pass_phys = base_phys + 0x01000U;
    const std::uint32_t ps_cube_phys = base_phys + 0x02000U;
    const std::uint32_t ps_2d_phys = base_phys + 0x03000U;
    const std::uint32_t vb_pool_phys = base_phys + 0x04000U;
    const std::uint32_t ib_pool_phys = base_phys + 0x08000U;
    const std::uint32_t cube_phys = base_phys + 0x20000U;  // 6 * 16 KiB = 96 KiB
    const std::uint32_t arr_phys = base_phys + 0x40000U;   // 4 * 16 KiB = 64 KiB
    const std::uint32_t mip_phys = base_phys + 0x60000U;   // 32x32 base + mip chain
    const std::uint32_t fb_cube_sample_phys = base_phys + 0x80000U;
    const std::uint32_t fb_mip_phys = base_phys + 0x90000U;

    const auto vs = BuildGoldenPosColorVsUcode(0U);
    const auto ps_pass = BuildGoldenPassThroughPsUcode();
    const auto ps_cube = BuildGoldenCubeSamplePsUcode(1U);
    const auto ps_2d = BuildGoldenTex2DSamplePsUcode(1U);
    WriteBeWordsToPhysical(mem, vs_phys, vs);
    WriteBeWordsToPhysical(mem, ps_pass_phys, ps_pass);
    WriteBeWordsToPhysical(mem, ps_cube_phys, ps_cube);
    WriteBeWordsToPhysical(mem, ps_2d_phys, ps_2d);
    std::memset(mem.TranslatePhysical(cube_phys), 0, k_slice_bytes * 6U);
    std::memset(mem.TranslatePhysical(arr_phys), 0, k_slice_bytes * 4U);
    std::memset(mem.TranslatePhysical(fb_cube_sample_phys), 0, k_slice_bytes);
    std::memset(mem.TranslatePhysical(fb_mip_phys), 0, k_slice_bytes);

    // 6 distinct bit-exact primary/secondary RGBA8 colors (copy_dest_swap=false -> LE 0xAABBGGRR).
    const std::array<std::array<float, 4U>, 6U> face_rgb_f = {{
        {1.0F, 0.0F, 0.0F, 1.0F},  // Face 0 (+X): Red     0xFF0000FF
        {0.0F, 1.0F, 0.0F, 1.0F},  // Face 1 (-X): Green   0xFF00FF00
        {0.0F, 0.0F, 1.0F, 1.0F},  // Face 2 (+Y): Blue    0xFFFF0000
        {1.0F, 1.0F, 0.0F, 1.0F},  // Face 3 (-Y): Yellow  0xFF00FFFF
        {1.0F, 0.0F, 1.0F, 1.0F},  // Face 4 (+Z): Magenta 0xFFFF00FF
        {0.0F, 1.0F, 1.0F, 1.0F},  // Face 5 (-Z): Cyan    0xFFFFFF00
    }};
    const std::array<std::uint32_t, 6U> expected_face_u32 = {
        0xFF0000FFU, 0xFF00FF00U, 0xFFFF0000U, 0xFF00FFFFU, 0xFFFF00FFU, 0xFFFFFF00U,
    };

    // 5A: Dynamic 6-face cubemap resolve via PM4 (copy_dest_array=true, copy_dest_slice=0..5)
    GoldenPm4StreamBuilder pm4;
    pm4.ImLoad(gpu::ShaderType::kVertex, vs_phys, static_cast<std::uint32_t>(vs.size()));
    pm4.ImLoad(gpu::ShaderType::kPixel, ps_pass_phys, static_cast<std::uint32_t>(ps_pass.size()));
    for (std::uint32_t f = 0U; f < 6U; ++f) {
      const std::uint32_t vb_f = vb_pool_phys + (f * 256U);
      const auto& c = face_rgb_f[f];
      const std::array<float, 24U> tri = {
          -1.0F, 1.0F, 0.5F, 1.0F, c[0],  c[1],  c[2], c[3], 3.0F, 1.0F, 0.5F, 1.0F,
          c[0],  c[1], c[2], c[3], -1.0F, -3.0F, 0.5F, 1.0F, c[0], c[1], c[2], c[3],
      };
      WriteBeFloatsToPhysical(mem, vb_f, tri);
      pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                                 gpu::MsaaSamples::k1X, 0U, 512U,
                                 gpu::DepthRenderTargetFormat::kD24S8);
      pm4.WriteVertexFetchConst(0U, vb_f, static_cast<std::uint32_t>(tri.size()),
                                gpu::Endian::k8in32);
      pm4.DrawAuto(gpu::PrimitiveType::kTriangleList, 3U);
      pm4.EmitResolveToGuest(cube_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                             gpu::CopySampleSelect::kSample0, 0, true, 0U,
                             /*copy_dest_array=*/true, /*copy_dest_slice=*/f,
                             /*copy_dest_swap=*/false);
    }
    // 5B: Dynamic 4-slice 2D-array resolve via PM4 (copy_dest_array=true, copy_dest_slice=0..3)
    for (std::uint32_t s = 0U; s < 4U; ++s) {
      const std::uint32_t vb_s = vb_pool_phys + (((s + 2U) % 6U) * 256U);
      pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                                 gpu::MsaaSamples::k1X, 0U, 512U,
                                 gpu::DepthRenderTargetFormat::kD24S8);
      pm4.WriteVertexFetchConst(0U, vb_s, 24U, gpu::Endian::k8in32);
      pm4.DrawAuto(gpu::PrimitiveType::kTriangleList, 3U);
      pm4.EmitResolveToGuest(arr_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                             gpu::CopySampleSelect::kSample0, 0, true, 0U,
                             /*copy_dest_array=*/true, /*copy_dest_slice=*/s,
                             /*copy_dest_swap=*/false);
    }
    if (!pm4.Submit(mem, *gpu.command_processor(), ib_pool_phys)) {
      gpu.Shutdown();
      *err = "Suite 9: live Metal 4 PM4 6-face cube + 4-slice array resolves failed";
      return false;
    }
    gpu.OnFlushPendingWork();

    const std::uint32_t center_off = gpu::TiledOffset2D(32U, 32U, k_w, 4U);
    for (std::uint32_t f = 0U; f < 6U; ++f) {
      const auto* base_u8 = mem.TranslatePhysical(cube_phys + (f * k_slice_bytes));
      std::uint32_t w0 = 0U;
      std::uint32_t wc = 0U;
      std::memcpy(&w0, base_u8, sizeof(w0));
      std::memcpy(&wc, base_u8 + center_off, sizeof(wc));
      if (w0 != expected_face_u32[f] || wc != expected_face_u32[f]) {
        gpu.Shutdown();
        *err = "Suite 9: live Metal 4 PM4 resolved cubemap face " + std::to_string(f) + " mismatch";
        return false;
      }
    }
    for (std::uint32_t s = 0U; s < 4U; ++s) {
      const auto* base_u8 = mem.TranslatePhysical(arr_phys + (s * k_slice_bytes));
      std::uint32_t w0 = 0U;
      std::memcpy(&w0, base_u8, sizeof(w0));
      if (w0 != expected_face_u32[(s + 2U) % 6U]) {
        gpu.Shutdown();
        *err =
            "Suite 9: live Metal 4 PM4 resolved 2D-array slice " + std::to_string(s) + " mismatch";
        return false;
      }
    }

    // 5C: Sample all 6 GPU-resolved cubemap faces in 6 vertical strips via cube + tfetchCube!
    gpu::TextureFetchConstant live_cube_tfc{};
    live_cube_tfc.words[0] = 2U | (2U << 10U) | (2U << 13U) | (2U << 16U) | (1U << 31U);
    live_cube_tfc.words[1] =
        static_cast<std::uint32_t>(gpu::TextureFormat::k_8_8_8_8) | (cube_phys & 0xFFFFF000U);
    live_cube_tfc.words[2] = ((k_w - 1U) & 0x1FFFU) | (((k_h - 1U) & 0x1FFFU) << 13U);
    live_cube_tfc.words[3] = gpu::PackTextureFetchSwizzle(0x688U);
    live_cube_tfc.words[4] = 0U;
    live_cube_tfc.words[5] = static_cast<std::uint32_t>(gpu::TextureDimension::kCube) << 9U;

    const std::array<std::array<float, 3U>, 6U> sample_dirs = {{
        {1.0F, 0.0F, 0.0F},   // +X -> Face 0 (Red)
        {-1.0F, 0.0F, 0.0F},  // -X -> Face 1 (Green)
        {0.0F, 1.0F, 0.0F},   // +Y -> Face 2 (Blue)
        {0.0F, -1.0F, 0.0F},  // -Y -> Face 3 (Yellow)
        {0.0F, 0.0F, 1.0F},   // +Z -> Face 4 (Magenta)
        {0.0F, 0.0F, -1.0F},  // -Z -> Face 5 (Cyan)
    }};
    // Build 6 vertical strips (10 px wide each: x in [f*10 .. f*10+10)) as 6 quads = 36 vertices.
    const std::uint32_t vb_strips_phys = vb_pool_phys + 0x1000U;
    std::vector<float> strip_verts;
    strip_verts.reserve(36U * 8U);
    for (std::uint32_t f = 0U; f < 6U; ++f) {
      const float x0 = -1.0F + (static_cast<float>(f * 10U) / 32.0F);
      const float x1 = -1.0F + (static_cast<float>((f + 1U) * 10U) / 32.0F);
      const auto& d = sample_dirs[f];
      const std::array<std::array<float, 2U>, 6U> corners = {{
          {x0, 1.0F},
          {x1, 1.0F},
          {x0, -1.0F},
          {x1, 1.0F},
          {x1, -1.0F},
          {x0, -1.0F},
      }};
      for (const auto& xy : corners) {
        strip_verts.insert(strip_verts.end(), {xy[0], xy[1], 0.5F, 1.0F, d[0], d[1], d[2], 1.0F});
      }
    }
    WriteBeFloatsToPhysical(mem, vb_strips_phys, strip_verts);

    pm4.Clear();
    pm4.ImLoad(gpu::ShaderType::kPixel, ps_cube_phys, static_cast<std::uint32_t>(ps_cube.size()));
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                               gpu::MsaaSamples::k1X, 0U, 512U,
                               gpu::DepthRenderTargetFormat::kD24S8);
    pm4.WriteTextureFetchConst(1U, live_cube_tfc);
    pm4.WriteVertexFetchConst(0U, vb_strips_phys, static_cast<std::uint32_t>(strip_verts.size()),
                              gpu::Endian::k8in32);
    pm4.WriteAluConstFloat(gpu::ps_const_base, 0U, {1.5F, 1.5F, 1.5F, 1.5F});
    pm4.DrawAuto(gpu::PrimitiveType::kTriangleList, 36U);
    pm4.EmitResolveToGuest(fb_cube_sample_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                           gpu::CopySampleSelect::kSample0, 0, true, 0U);
    pm4.EmitXeSwapTiledRgba8(fb_cube_sample_phys, k_w, k_h);

    std::vector<std::uint8_t> rgba_cube;
    if (!pm4.Submit(mem, *gpu.command_processor(), ib_pool_phys + 0x2000U) ||
        !gpu.ReadbackLastFrameRGBA8(&rgba_cube)) {
      gpu.Shutdown();
      *err = "Suite 9: live Metal 4 PM4 6-face cubemap sample draw failed";
      return false;
    }
    for (std::uint32_t f = 0U; f < 6U; ++f) {
      const auto px = SampleRgba8Golden(rgba_cube, k_w, (f * 10U) + 5U, 32U);
      const auto er = static_cast<std::uint8_t>(face_rgb_f[f][0] * 255.0F);
      const auto eg = static_cast<std::uint8_t>(face_rgb_f[f][1] * 255.0F);
      const auto eb = static_cast<std::uint8_t>(face_rgb_f[f][2] * 255.0F);
      if (!PixelNearRgba(px, er, eg, eb, 255U, 10)) {
        gpu.Shutdown();
        *err = "Suite 9: live Metal 4 PM4 sampled cubemap face " + std::to_string(f) + " mismatch";
        return false;
      }
    }

    // 5D: Verify TextureCache MTLTextureType2DArray (depth=4) + Mip minLOD/lodMaxClamp live draw!
    gpu::TextureFetchConstant live_arr_tfc{};
    live_arr_tfc.words[0] = 2U | (2U << 10U) | (2U << 13U) | (2U << 16U) | (1U << 31U);
    live_arr_tfc.words[1] = static_cast<std::uint32_t>(gpu::TextureFormat::k_8_8_8_8) |
                            (1U << 10U) | (arr_phys & 0xFFFFF000U);
    live_arr_tfc.words[2] =
        ((k_w - 1U) & 0x1FFFU) | (((k_h - 1U) & 0x1FFFU) << 13U) | ((3U & 0x3FU) << 26U);
    live_arr_tfc.words[3] = gpu::PackTextureFetchSwizzle(0x688U);
    live_arr_tfc.words[4] = 0U;
    live_arr_tfc.words[5] = static_cast<std::uint32_t>(gpu::TextureDimension::k2D) << 9U;

    const gpu::TextureMipLayout mip_layout = gpu::CalculateTextureMipLayout(gpu::TextureLayoutDesc{
        .format = gpu::TextureFormat::k_8_8_8_8,
        .dimension = gpu::TextureDimension::k2D,
        .width = 32U,
        .height = 32U,
        .depth = 1U,
        .mip_levels = 3U,
        .tiled = true,
        .packed_mips = false,
    });
    const std::uint32_t mip_chain_phys = mip_phys + mip_layout.base_level_bytes;
    std::memset(mem.TranslatePhysical(mip_phys), 0, mip_layout.total_bytes);
    const std::array<std::uint32_t, 3U> mip_colors_u32 = {
        0xFF0000FFU,  // Mip 0 (32x32): Red
        0xFF00FF00U,  // Mip 1 (16x16): Green
        0xFFFF0000U,  // Mip 2 (8x8):   Blue
    };
    for (std::uint32_t lv = 0U; lv < 3U; ++lv) {
      const auto& l = mip_layout.levels[lv];
      const std::uint32_t lv_base = (lv == 0U) ? mip_phys : (mip_chain_phys + l.byte_offset);
      auto* dst = mem.TranslatePhysical(lv_base);
      for (std::uint32_t y = 0U; y < l.height_texels; ++y) {
        for (std::uint32_t x = 0U; x < l.width_texels; ++x) {
          const std::uint32_t off = gpu::TiledOffset2D(x, y, l.storage_width_blocks, 4U);
          std::memcpy(dst + off, &mip_colors_u32[lv], sizeof(std::uint32_t));
        }
      }
    }
    mem.dirty_tracker().MarkRangeDirty(mip_phys, mip_layout.total_bytes);

    gpu::TextureFetchConstant live_mip_tfc{};
    live_mip_tfc.words[0] = 2U | (2U << 10U) | (2U << 13U) | (2U << 16U) | (1U << 31U);
    live_mip_tfc.words[1] =
        static_cast<std::uint32_t>(gpu::TextureFormat::k_8_8_8_8) | (mip_phys & 0xFFFFF000U);
    live_mip_tfc.words[2] = (31U & 0x1FFFU) | ((31U & 0x1FFFU) << 13U);
    live_mip_tfc.words[3] = gpu::PackTextureFetchSwizzle(0x688U);  // point mag/min/mip
    live_mip_tfc.words[4] = (2U << 2U) | (2U << 6U);  // minLOD = 2, maxLOD = 2 -> Blue!
    live_mip_tfc.words[5] = (static_cast<std::uint32_t>(gpu::TextureDimension::k2D) << 9U) |
                            (mip_chain_phys & 0xFFFFF000U);

    // Confirm TextureCache resolves stacked 2DArray (depth=4) and mip minLOD=2/maxLOD=2!
    auto* mctx = gpu.context();
    auto* tc = gpu.texture_cache();
    auto* bt = gpu.barrier_tracker();
    if (mctx == nullptr || tc == nullptr || bt == nullptr || !mctx->BeginFrame()) {
      gpu.Shutdown();
      *err = "Suite 9: failed to begin Metal 4 frame for TextureCache 2DArray/LOD check";
      return false;
    }
    bt->BeginCommandBuffer();
    const auto arr_res = tc->ResolveTexture(live_arr_tfc, bt);
    const auto mip_res = tc->ResolveTexture(live_mip_tfc, bt);
    bt->EndCommandBuffer();
    const std::uint64_t tc_fence = mctx->EndAndCommitFrame();
    const bool tc_wait_ok = (tc_fence != 0U) && mctx->WaitForFence(tc_fence, 5000U);
    if (!tc_wait_ok || !arr_res.ok || !arr_res.is_2d_array || arr_res.depth != 4U || !mip_res.ok ||
        mip_res.mip_levels != 3U || std::fabs(mip_res.applied_min_lod - 2.0F) > 1e-4F ||
        std::fabs(mip_res.applied_max_lod - 2.0F) > 1e-4F) {
      gpu.Shutdown();
      *err = "Suite 9: live Metal 4 TextureCache 2DArray or minLOD/lodMaxClamp mismatch";
      return false;
    }

    // Live PM4 draw sampling live_mip_tfc -> minLOD=2 MUST sample Mip 2 (Blue), not Mip 0 (Red)!
    const std::uint32_t vb_uv_phys = vb_pool_phys + 0x2000U;
    const std::array<float, 24U> uv_tri = {
        -1.0F, 1.0F, 0.5F, 1.0F, 0.0F,  0.0F,  0.0F, 1.0F, 3.0F, 1.0F, 0.5F, 1.0F,
        2.0F,  0.0F, 0.0F, 1.0F, -1.0F, -3.0F, 0.5F, 1.0F, 0.0F, 2.0F, 0.0F, 1.0F,
    };
    WriteBeFloatsToPhysical(mem, vb_uv_phys, uv_tri);

    pm4.Clear();
    pm4.ImLoad(gpu::ShaderType::kPixel, ps_2d_phys, static_cast<std::uint32_t>(ps_2d.size()));
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                               gpu::MsaaSamples::k1X, 0U, 512U,
                               gpu::DepthRenderTargetFormat::kD24S8);
    pm4.WriteTextureFetchConst(1U, live_mip_tfc);
    pm4.WriteVertexFetchConst(0U, vb_uv_phys, static_cast<std::uint32_t>(uv_tri.size()),
                              gpu::Endian::k8in32);
    pm4.DrawAuto(gpu::PrimitiveType::kTriangleList, 3U);
    pm4.EmitResolveToGuest(fb_mip_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                           gpu::CopySampleSelect::kSample0, 0, true, 0U);
    pm4.EmitXeSwapTiledRgba8(fb_mip_phys, k_w, k_h);

    std::vector<std::uint8_t> rgba_mip;
    const bool mip_submit_ok = pm4.Submit(mem, *gpu.command_processor(), ib_pool_phys + 0x4000U);
    const bool mip_read_ok = mip_submit_ok && gpu.ReadbackLastFrameRGBA8(&rgba_mip);
    gpu.Shutdown();

    if (!mip_submit_ok || !mip_read_ok) {
      *err = "Suite 9: live Metal 4 PM4 mip minLOD/lodMaxClamp draw failed";
      return false;
    }
    const auto p_mip = SampleRgba8Golden(rgba_mip, k_w, 32U, 32U);
    if (!PixelNearRgba(p_mip, 0U, 0U, 255U, 255U, 10)) {
      *err = "Suite 9: live Metal 4 PM4 mip minLOD=2 draw did not sample Mip 2 (Blue)";
      return false;
    }

    std::uint32_t gpu_crc = 0xFFFFFFFFU;
    gpu_crc = UpdateCrc32(gpu_crc, std::span<const std::uint8_t>(mem.TranslatePhysical(cube_phys),
                                                                 k_slice_bytes * 6U));
    gpu_crc = UpdateCrc32(gpu_crc, std::span<const std::uint8_t>(mem.TranslatePhysical(arr_phys),
                                                                 k_slice_bytes * 4U));
    gpu_crc = UpdateCrc32(gpu_crc, std::span<const std::uint8_t>(
                                       mem.TranslatePhysical(fb_cube_sample_phys), k_slice_bytes));
    gpu_crc = UpdateCrc32(
        gpu_crc, std::span<const std::uint8_t>(mem.TranslatePhysical(fb_mip_phys), k_slice_bytes));
    suite_res->live_gpu_crc32 = ~gpu_crc;
    suite_res->live_gpu_parity_passed = true;
  }

  const std::array<std::uint32_t, 20U> results = {
      cube_ids_and_mask,
      cube_dirs_crc,
      cube_dim_and_base,
      cube_mip_summary,
      packed_mips_and_tiling_crc,
      cube_resolve_summary,
      cube_f0_f5_delta,
      face3_dreq.guest_base_bytes,
      non_array_delta,
      arr_tfc_dims,
      arr_layout_kib,
      arr_48x48_stride,
      arr_bases_crc,
      mip_normal_packed,
      mip_inverted_clamped,
      lod_pos_bits,
      lod_neg_bits,
      lod_extremes_crc,
      packed_meta_neg,
      msl_cube_lod_flags,
  };
  out_words->assign(results.begin(), results.end());
  return true;
}

// ----------------------------------------------------------------------------
// Suite 10: hw_krnl_dll_tls_seh (Tier-1 JIT + Tier-2 .xlaot AOT Parity)
// ----------------------------------------------------------------------------
struct GoldenXexCodeBlock {
  std::uint32_t rva = 0U;
  std::vector<std::uint32_t> words;
};

struct GoldenXexPdataSpec {
  std::uint32_t begin_rva = 0U;
  std::uint8_t prolog_insns = 0U;
  std::uint32_t func_insns = 0U;
  bool has_exception_handler = false;
  std::uint32_t handler_va = 0U;
  std::uint32_t handler_data = 0U;
};

struct GoldenXexExportSpec {
  std::uint16_t ordinal = 1U;
  std::string name;
  std::uint32_t rva = 0U;
};

struct GoldenXexImportSpec {
  std::string library;
  std::uint16_t ordinal = 0U;
};

struct GoldenSyntheticXexSpec {
  std::uint32_t base_address = 0x82000000U;
  std::uint32_t image_size = 0x5000U;
  kernel::Xex2ModuleFlags module_flags =
      kernel::Xex2ModuleFlags::kTitle | kernel::Xex2ModuleFlags::kUserMode;
  std::uint32_t entry_rva = 0x1000U;
  std::uint32_t title_id = 0x584D0010U;
  std::uint32_t tls_template_rva = 0x3000U;
  std::array<std::uint32_t, 2U> tls_init_words = {0U, 0U};
  std::uint32_t tls_index_rva = 0U;  // 0 => stripped PE DataDirectory[9]
  std::vector<std::uint32_t> tls_callback_rvas;
  std::vector<GoldenXexCodeBlock> code_blocks;
  std::vector<GoldenXexPdataSpec> pdata_entries;
  std::vector<GoldenXexExportSpec> exports;
  std::vector<GoldenXexImportSpec> imports;
};

[[nodiscard]] std::vector<std::byte> BuildGoldenSyntheticXex2(const GoldenSyntheticXexSpec& spec) {
  std::vector<std::byte> pe(spec.image_size, std::byte{0});
  auto* pe_u8 = reinterpret_cast<std::uint8_t*>(pe.data());

  // 1. DOS + PE32 headers (big-endian PowerPC Xbox 360 image).
  base::StoreLittleEndian<std::uint16_t>(pe_u8 + 0x00U, 0x5A4DU);
  constexpr std::uint32_t k_pe_off = 0x80U;
  base::StoreLittleEndian<std::uint32_t>(pe_u8 + 0x3CU, k_pe_off);
  base::StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_off, 0x00004550U);
  base::StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 4U, 0x01F2U);
  base::StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 6U, 4U);
  base::StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 20U, 0xE0U);
  base::StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 22U, 0x0102U);

  const std::size_t opt_off = k_pe_off + 24U;
  base::StoreLittleEndian<std::uint16_t>(pe_u8 + opt_off + 0U, 0x010BU);
  base::StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 16U, spec.entry_rva);
  base::StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 28U, spec.base_address);
  base::StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 56U, spec.image_size);
  base::StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 92U, 16U);

  const auto write_sec = [&](std::size_t idx, std::string_view name, std::uint32_t rva,
                             std::uint32_t sz, std::uint32_t chars) {
    std::uint8_t* s = pe_u8 + opt_off + 0xE0U + (idx * 40U);
    const std::size_t n = std::min<std::size_t>(name.size(), 8U);
    std::copy_n(reinterpret_cast<const std::uint8_t*>(name.data()), n, s);
    base::StoreLittleEndian<std::uint32_t>(s + 8U, sz);
    base::StoreLittleEndian<std::uint32_t>(s + 12U, rva);
    base::StoreLittleEndian<std::uint32_t>(s + 16U, sz);
    base::StoreLittleEndian<std::uint32_t>(s + 20U, rva);
    base::StoreLittleEndian<std::uint32_t>(s + 36U, chars);
  };
  write_sec(0U, ".text", 0x1000U, 0x1000U, 0x60000020U);
  write_sec(1U, ".rdata", 0x2000U, 0x1000U, 0x40000040U);
  write_sec(2U, ".data", 0x3000U, 0x1000U, 0xC0000040U);
  write_sec(3U, ".pdata", 0x4000U, 0x1000U, 0x40000040U);

  // 2. Write PPC64 code blocks + static .tls template bytes.
  for (const auto& blk : spec.code_blocks) {
    for (std::size_t i = 0U; i < blk.words.size(); ++i) {
      base::StoreBigEndian<std::uint32_t>(pe_u8 + blk.rva + (i * 4U), blk.words[i]);
    }
  }
  base::StoreBigEndian<std::uint32_t>(pe_u8 + spec.tls_template_rva + 0U, spec.tls_init_words[0]);
  base::StoreBigEndian<std::uint32_t>(pe_u8 + spec.tls_template_rva + 4U, spec.tls_init_words[1]);

  // 3. Write .pdata (DataDirectory[3]) and inline [fn_begin - 8] / [fn_begin - 4] handler records.
  if (!spec.pdata_entries.empty()) {
    const auto pdata_sz = static_cast<std::uint32_t>(spec.pdata_entries.size() * 8U);
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 0U, 0x4000U);
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 4U, pdata_sz);
    for (std::size_t i = 0U; i < spec.pdata_entries.size(); ++i) {
      const auto& p = spec.pdata_entries[i];
      const std::uint32_t begin_va = spec.base_address + p.begin_rva;
      const std::uint32_t packed = static_cast<std::uint32_t>(p.prolog_insns) |
                                   ((p.func_insns & 0x3FFFFFU) << 8U) | (1U << 30U) |
                                   (p.has_exception_handler ? (1U << 31U) : 0U);
      base::StoreBigEndian<std::uint32_t>(pe_u8 + 0x4000U + (i * 8U) + 0U, begin_va);
      base::StoreBigEndian<std::uint32_t>(pe_u8 + 0x4000U + (i * 8U) + 4U, packed);
      if (p.has_exception_handler && p.begin_rva >= 8U) {
        base::StoreBigEndian<std::uint32_t>(pe_u8 + p.begin_rva - 8U, p.handler_va);
        base::StoreBigEndian<std::uint32_t>(pe_u8 + p.begin_rva - 4U, p.handler_data);
      }
    }
  }

  // 4. Write XEX2 Export Table (RVA 0x2200) + PE32 DataDirectory[0] Export Directory (RVA 0x2400).
  std::uint32_t xex_export_table_va = 0U;
  if (!spec.exports.empty()) {
    constexpr std::uint32_t k_xex_exp_rva = 0x2200U;
    xex_export_table_va = spec.base_address + k_xex_exp_rva;
    base::StoreBigEndian<std::uint32_t>(pe_u8 + k_xex_exp_rva + 0x20U, spec.base_address >> 16U);
    base::StoreBigEndian<std::uint32_t>(pe_u8 + k_xex_exp_rva + 0x24U,
                                        static_cast<std::uint32_t>(spec.exports.size()));
    base::StoreBigEndian<std::uint32_t>(pe_u8 + k_xex_exp_rva + 0x28U, 1U);
    for (std::size_t i = 0U; i < spec.exports.size(); ++i) {
      base::StoreBigEndian<std::uint32_t>(pe_u8 + k_xex_exp_rva + 0x2CU + (i * 4U),
                                          spec.exports[i].rva);
    }

    constexpr std::uint32_t k_pe_exp_rva = 0x2400U;
    constexpr std::uint32_t k_funcs_rva = 0x2430U;
    constexpr std::uint32_t k_names_rva = 0x2450U;
    constexpr std::uint32_t k_ords_rva = 0x2470U;
    std::uint32_t name_cursor = 0x2490U;
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + 0U, k_pe_exp_rva);
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + 4U, 0x180U);
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_exp_rva + 16U, 1U);
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_exp_rva + 20U,
                                           static_cast<std::uint32_t>(spec.exports.size()));
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_exp_rva + 24U,
                                           static_cast<std::uint32_t>(spec.exports.size()));
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_exp_rva + 28U, k_funcs_rva);
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_exp_rva + 32U, k_names_rva);
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_exp_rva + 36U, k_ords_rva);
    for (std::size_t i = 0U; i < spec.exports.size(); ++i) {
      base::StoreLittleEndian<std::uint32_t>(pe_u8 + k_funcs_rva + (i * 4U), spec.exports[i].rva);
      base::StoreLittleEndian<std::uint32_t>(pe_u8 + k_names_rva + (i * 4U), name_cursor);
      base::StoreLittleEndian<std::uint16_t>(
          pe_u8 + k_ords_rva + (i * 2U), static_cast<std::uint16_t>(spec.exports[i].ordinal - 1U));
      std::memcpy(pe_u8 + name_cursor, spec.exports[i].name.c_str(),
                  spec.exports[i].name.size() + 1U);
      name_cursor += static_cast<std::uint32_t>(spec.exports[i].name.size() + 1U);
    }
  }

  // 5. Optional PE32 DataDirectory[9] IMAGE_TLS_DIRECTORY32 (RVA 0x2600, AddressOfIndex in RO
  // rdata).
  if (spec.tls_index_rva != 0U || !spec.tls_callback_rvas.empty()) {
    constexpr std::uint32_t k_tls_dir_rva = 0x2600U;
    constexpr std::uint32_t k_tls_cbs_rva = 0x2640U;
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (9U * 8U) + 0U, k_tls_dir_rva);
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (9U * 8U) + 4U, 24U);
    if (spec.tls_index_rva != 0U) {
      base::StoreBigEndian<std::uint32_t>(pe_u8 + k_tls_dir_rva + 0x08U,
                                          spec.base_address + spec.tls_index_rva);
    }
    if (!spec.tls_callback_rvas.empty()) {
      base::StoreBigEndian<std::uint32_t>(pe_u8 + k_tls_dir_rva + 0x0CU,
                                          spec.base_address + k_tls_cbs_rva);
      for (std::size_t i = 0U; i < spec.tls_callback_rvas.size(); ++i) {
        base::StoreBigEndian<std::uint32_t>(pe_u8 + k_tls_cbs_rva + (i * 4U),
                                            spec.base_address + spec.tls_callback_rvas[i]);
      }
      base::StoreBigEndian<std::uint32_t>(
          pe_u8 + k_tls_cbs_rva + (spec.tls_callback_rvas.size() * 4U), 0U);
    }
  }

  // 6. Populate import records (IAT @ 0x2000 + i*4, thunk @ 0x1800 + i*16).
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
  std::uint32_t next_iat_rva = 0x2000U;
  std::uint32_t next_thunk_rva = 0x1800U;
  for (const auto& imp : spec.imports) {
    const std::uint16_t lib_idx = get_lib_idx(imp.library);
    if (records_by_lib.size() <= lib_idx) {
      records_by_lib.resize(static_cast<std::size_t>(lib_idx) + 1U);
    }
    const std::uint32_t iat_va = spec.base_address + next_iat_rva;
    const std::uint32_t thunk_va = spec.base_address + next_thunk_rva;
    base::StoreBigEndian<std::uint32_t>(
        pe_u8 + next_iat_rva,
        (0x00U << 24U) | (static_cast<std::uint32_t>(lib_idx) << 16U) | imp.ordinal);
    base::StoreBigEndian<std::uint32_t>(
        pe_u8 + next_thunk_rva,
        (0x01U << 24U) | (static_cast<std::uint32_t>(lib_idx) << 16U) | imp.ordinal);
    records_by_lib[lib_idx].push_back(iat_va);
    records_by_lib[lib_idx].push_back(thunk_va);
    next_iat_rva += 4U;
    next_thunk_rva += 16U;
  }

  // 7. Wrap PE inside a clean-room unencrypted, uncompressed XEX2 header.
  std::vector<std::byte> hdr;
  const auto append_zeros = [&](std::size_t n) -> std::size_t {
    const std::size_t off = hdr.size();
    hdr.resize(off + n, std::byte{0});
    return off;
  };
  const auto align_hdr = [&](std::size_t align) {
    hdr.resize(base::AlignUp<std::size_t>(hdr.size(), align), std::byte{0});
  };

  const std::uint32_t opt_count = spec.imports.empty() ? 6U : 7U;
  (void)append_zeros(sizeof(kernel::Xex2RawHeader) +
                     (opt_count * sizeof(kernel::Xex2RawOptHeader)));
  std::vector<kernel::Xex2OptHeader> opts;
  const auto add_opt = [&](kernel::Xex2OptHeaderKey key, std::uint32_t val) {
    opts.push_back(kernel::Xex2OptHeader{.key = static_cast<std::uint32_t>(key), .value = val});
  };

  align_hdr(4U);
  const auto fmt_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(8U);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + fmt_off + 0U, 8U);
  base::StoreBigEndian<std::uint16_t>(
      hdr.data() + fmt_off + 4U,
      static_cast<std::uint16_t>(kernel::Xex2EncryptionType::kNotEncrypted));
  base::StoreBigEndian<std::uint16_t>(
      hdr.data() + fmt_off + 6U, static_cast<std::uint16_t>(kernel::Xex2CompressionType::kNone));
  add_opt(kernel::Xex2OptHeaderKey::kBaseFileFormat, fmt_off);

  add_opt(kernel::Xex2OptHeaderKey::kEntryPoint, spec.base_address + spec.entry_rva);
  add_opt(kernel::Xex2OptHeaderKey::kImageBaseAddress, spec.base_address);
  add_opt(kernel::Xex2OptHeaderKey::kDefaultStackSize, 0x10000U);

  align_hdr(4U);
  const auto exec_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(kernel::Xex2RawExecutionInfo));
  constexpr std::uint32_t k_ver_raw = (2U << 28U) | (17559U << 8U);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x00U, 0x10101010U);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x04U, k_ver_raw);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x08U, k_ver_raw);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x0CU, spec.title_id);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x14U, spec.title_id);
  add_opt(kernel::Xex2OptHeaderKey::kExecutionInfo, exec_off);

  align_hdr(4U);
  const auto tls_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(kernel::Xex2RawTlsInfo));
  base::StoreBigEndian<std::uint32_t>(hdr.data() + tls_off + 0x00U, 8U);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + tls_off + 0x04U,
                                      spec.base_address + spec.tls_template_rva);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + tls_off + 0x08U, 0x20U);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + tls_off + 0x0CU, 0x08U);
  add_opt(kernel::Xex2OptHeaderKey::kTlsInfo, tls_off);

  if (!spec.imports.empty()) {
    align_hdr(4U);
    const auto imp_off = static_cast<std::uint32_t>(hdr.size());
    std::vector<std::byte> str_tbl;
    for (const std::string& lib : unique_libs) {
      const std::size_t off = str_tbl.size();
      const auto padded = base::AlignUp<std::size_t>(lib.size() + 1U, 4U);
      str_tbl.resize(off + padded, std::byte{0});
      std::memcpy(str_tbl.data() + off, lib.c_str(), lib.size() + 1U);
    }
    std::vector<std::byte> lib_entries;
    for (std::size_t li = 0U; li < unique_libs.size(); ++li) {
      const auto& recs = records_by_lib[li];
      const auto entry_sz = static_cast<std::uint32_t>(0x28U + (recs.size() * 4U));
      const std::size_t off = lib_entries.size();
      lib_entries.resize(off + entry_sz, std::byte{0});
      base::StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x00U, entry_sz);
      base::StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x18U,
                                          static_cast<std::uint32_t>(li));
      base::StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x1CU, k_ver_raw);
      base::StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x20U, k_ver_raw);
      base::StoreBigEndian<std::uint16_t>(lib_entries.data() + off + 0x24U,
                                          static_cast<std::uint16_t>(li));
      base::StoreBigEndian<std::uint16_t>(lib_entries.data() + off + 0x26U,
                                          static_cast<std::uint16_t>(recs.size()));
      for (std::size_t r = 0U; r < recs.size(); ++r) {
        base::StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x28U + (r * 4U), recs[r]);
      }
    }
    const auto imp_total = static_cast<std::uint32_t>(12U + str_tbl.size() + lib_entries.size());
    (void)append_zeros(imp_total);
    base::StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 0U, imp_total);
    base::StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 4U,
                                        static_cast<std::uint32_t>(str_tbl.size()));
    base::StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 8U,
                                        static_cast<std::uint32_t>(unique_libs.size()));
    std::memcpy(hdr.data() + imp_off + 12U, str_tbl.data(), str_tbl.size());
    std::memcpy(hdr.data() + imp_off + 12U + str_tbl.size(), lib_entries.data(),
                lib_entries.size());
    add_opt(kernel::Xex2OptHeaderKey::kImportLibraries, imp_off);
  }

  align_hdr(16U);
  const auto sec_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(kernel::Xex2RawSecurityInfo));
  base::StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x000U,
                                      sizeof(kernel::Xex2RawSecurityInfo));
  base::StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x004U, spec.image_size);
  base::StoreBigEndian<std::uint32_t>(
      hdr.data() + sec_off + 0x10CU,
      static_cast<std::uint32_t>(kernel::Xex2ImageFlags::kPageSize4KB));
  base::StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x110U, spec.base_address);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x128U,
                                      static_cast<std::uint32_t>(unique_libs.size()));
  base::StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x160U, xex_export_table_va);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x178U, 0xFFFFFFFFU);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x17CU, 0x000000FFU);

  align_hdr(0x100U);
  const auto pe_data_offset = static_cast<std::uint32_t>(hdr.size());
  base::StoreBigEndian<std::uint32_t>(hdr.data() + 0x00U, kernel::kXex2Magic);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + 0x04U,
                                      static_cast<std::uint32_t>(spec.module_flags));
  base::StoreBigEndian<std::uint32_t>(hdr.data() + 0x08U, pe_data_offset);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + 0x10U, sec_off);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + 0x14U, opt_count);
  for (std::size_t i = 0U; i < opts.size(); ++i) {
    const std::size_t off = sizeof(kernel::Xex2RawHeader) + (i * sizeof(kernel::Xex2RawOptHeader));
    base::StoreBigEndian<std::uint32_t>(hdr.data() + off + 0U, opts[i].key);
    base::StoreBigEndian<std::uint32_t>(hdr.data() + off + 4U, opts[i].value);
  }
  hdr.insert(hdr.end(), pe.begin(), pe.end());
  return hdr;
}

[[nodiscard]] bool RunSuiteKrnlDllTlsSeh(const toml::table& manifest,
                                         HwGoldenSuiteResult* suite_res,
                                         std::vector<std::uint32_t>* out_words, std::string* err) {
  std::vector<std::uint32_t> default_main_tls_words;
  std::vector<std::uint32_t> default_outer_seh_words;
  std::vector<std::uint32_t> default_middle_seh_words;
  std::vector<std::uint32_t> default_seh_handler_words;
  std::vector<std::uint32_t> dll_main_words;
  std::vector<std::uint32_t> dll_tls_cb_words;
  std::vector<std::uint32_t> dll_math_add_tls_words;
  std::vector<std::uint32_t> dll_trigger_unwind_words;
  std::vector<std::uint32_t> dll_seh_handler_words;
  std::vector<std::uint32_t> stripped_dll_main_words;
  std::vector<std::uint32_t> stripped_ping_words;
  if (!ParseRequiredU32Array(manifest, "default_main_tls_words", &default_main_tls_words, err) ||
      !ParseRequiredU32Array(manifest, "default_outer_seh_words", &default_outer_seh_words, err) ||
      !ParseRequiredU32Array(manifest, "default_middle_seh_words", &default_middle_seh_words,
                             err) ||
      !ParseRequiredU32Array(manifest, "default_seh_handler_words", &default_seh_handler_words,
                             err) ||
      !ParseRequiredU32Array(manifest, "dll_main_words", &dll_main_words, err) ||
      !ParseRequiredU32Array(manifest, "dll_tls_cb_words", &dll_tls_cb_words, err) ||
      !ParseRequiredU32Array(manifest, "dll_math_add_tls_words", &dll_math_add_tls_words, err) ||
      !ParseRequiredU32Array(manifest, "dll_trigger_unwind_words", &dll_trigger_unwind_words,
                             err) ||
      !ParseRequiredU32Array(manifest, "dll_seh_handler_words", &dll_seh_handler_words, err) ||
      !ParseRequiredU32Array(manifest, "stripped_dll_main_words", &stripped_dll_main_words, err) ||
      !ParseRequiredU32Array(manifest, "stripped_ping_words", &stripped_ping_words, err)) {
    return false;
  }

  constexpr std::uint32_t k_exe_base = 0x82000000U;
  constexpr std::uint32_t k_dll_base = 0x83000000U;
  constexpr std::uint32_t k_stripped_base = 0x83100000U;
  constexpr std::uint32_t k_attach_log_va = k_dll_base + 0x3100U;
  constexpr std::uint32_t k_unwind_log_va = k_exe_base + 0x3200U;
  constexpr std::uint32_t k_dll_tls_index_va = k_dll_base + 0x2620U;

  // Build 3 clean-room synthetic XEX2 binaries:
  //   1. default.xex      (0x82000000): main title + .tls + .pdata + imports math_helper.xex
  //   2. math_helper.xex  (0x83000000): DLL + PE/XEX exports + RO _tls_index + TLS cb + .pdata
  //   3. tls_stripped.xex (0x83100000): dynamically loaded DLL with stripped PE DataDirectory[9]
  const auto exe_xex = BuildGoldenSyntheticXex2(GoldenSyntheticXexSpec{
      .base_address = k_exe_base,
      .image_size = 0x5000U,
      .module_flags = kernel::Xex2ModuleFlags::kTitle | kernel::Xex2ModuleFlags::kUserMode,
      .entry_rva = 0x1000U,
      .title_id = 0x584D0010U,
      .tls_template_rva = 0x3000U,
      .tls_init_words = {0x11223344U, 0x55667788U},
      .tls_index_rva = 0U,
      .tls_callback_rvas = {},
      .code_blocks =
          {
              {.rva = 0x1000U, .words = default_main_tls_words},
              {.rva = 0x1100U, .words = default_outer_seh_words},
              {.rva = 0x1200U, .words = default_middle_seh_words},
              {.rva = 0x1300U, .words = default_seh_handler_words},
          },
      .pdata_entries =
          {
              {
                  .begin_rva = 0x1200U,
                  .prolog_insns = 5U,
                  .func_insns = static_cast<std::uint32_t>(default_middle_seh_words.size()),
                  .has_exception_handler = true,
                  .handler_va = k_exe_base + 0x1300U,
                  .handler_data = 0xDEFA5E42U,
              },
          },
      .exports = {},
      .imports =
          {
              {.library = "math_helper.xex", .ordinal = 1U},
              {.library = "math_helper.xex", .ordinal = 2U},
          },
  });

  const auto math_dll_xex = BuildGoldenSyntheticXex2(GoldenSyntheticXexSpec{
      .base_address = k_dll_base,
      .image_size = 0x5000U,
      .module_flags =
          kernel::Xex2ModuleFlags::kDllModule | kernel::Xex2ModuleFlags::kExportsToTitle,
      .entry_rva = 0x1000U,
      .title_id = 0x584D0011U,
      .tls_template_rva = 0x3000U,
      .tls_init_words = {0xAABB0001U, 0xCCDD0002U},
      .tls_index_rva = 0x2620U,
      .tls_callback_rvas = {0x1080U},
      .code_blocks =
          {
              {.rva = 0x1000U, .words = dll_main_words},
              {.rva = 0x1080U, .words = dll_tls_cb_words},
              {.rva = 0x1100U, .words = dll_math_add_tls_words},
              {.rva = 0x1200U, .words = dll_trigger_unwind_words},
              {.rva = 0x1300U, .words = dll_seh_handler_words},
          },
      .pdata_entries =
          {
              {
                  .begin_rva = 0x1200U,
                  .prolog_insns = 5U,
                  .func_insns = static_cast<std::uint32_t>(dll_trigger_unwind_words.size()),
                  .has_exception_handler = true,
                  .handler_va = k_dll_base + 0x1300U,
                  .handler_data = 0xD1105E41U,
              },
          },
      .exports =
          {
              {.ordinal = 1U, .name = "MathAddTls", .rva = 0x1100U},
              {.ordinal = 2U, .name = "MathTriggerUnwind", .rva = 0x1200U},
          },
      .imports =
          {
              {.library = "xboxkrnl.exe", .ordinal = 0x0147U},  // RtlUnwind
          },
  });

  const auto stripped_dll_xex = BuildGoldenSyntheticXex2(GoldenSyntheticXexSpec{
      .base_address = k_stripped_base,
      .image_size = 0x5000U,
      .module_flags =
          kernel::Xex2ModuleFlags::kDllModule | kernel::Xex2ModuleFlags::kExportsToTitle,
      .entry_rva = 0x1000U,
      .title_id = 0x584D0012U,
      .tls_template_rva = 0x3000U,
      .tls_init_words = {0x55AA1234U, 0x99887766U},
      .tls_index_rva = 0U,  // Intentionally stripped PE DataDirectory[9]!
      .tls_callback_rvas = {},
      .code_blocks =
          {
              {.rva = 0x1000U, .words = stripped_dll_main_words},
              {.rva = 0x1100U, .words = stripped_ping_words},
          },
      .pdata_entries = {},
      .exports =
          {
              {.ordinal = 1U, .name = "StrippedPing", .rva = 0x1100U},
          },
      .imports = {},
  });

  const auto run_kernel_tier = [&](bool use_tier2_aot, std::string_view tier_name,
                                   std::array<std::uint32_t, 20U>* out_results) -> bool {
    memory::Memory mem;
    if (!mem.Initialize(memory::MemoryConfig{.protect_zero = true})) {
      *err = std::string(tier_name) + ": failed to initialize Memory";
      return false;
    }
    cpu::a64::A64Backend backend;
    cpu::a64::A64BackendConfig bcfg{};
    bcfg.code_cache_size = 8ULL * 1024ULL * 1024ULL;
    bcfg.install_exception_handler = !use_tier2_aot;
    if (!backend.Initialize(&mem, bcfg)) {
      *err = std::string(tier_name) + ": failed to initialize A64Backend";
      return false;
    }
    kernel::KernelState ks;
    kernel::KernelConfig kcfg{};
    kcfg.memory = &mem;
    kcfg.a64_backend = &backend;
    if (!ks.Initialize(kcfg)) {
      backend.Shutdown();
      *err = std::string(tier_name) + ": failed to initialize KernelState";
      return false;
    }
    kernel::xboxkrnl::RegisterXboxkrnlExports(ks);

    kernel::XexKeyRing keys{};
    kernel::XexLoadResult exe_res{};
    kernel::XexModule* exe_mod =
        ks.module_manager().LoadModuleFromBuffer("default.xex", exe_xex, keys, &exe_res);
    kernel::XexLoadResult math_res{};
    kernel::XexModule* math_mod =
        ks.module_manager().LoadModuleFromBuffer("math_helper.xex", math_dll_xex, keys, &math_res);
    if (exe_mod == nullptr || !exe_res.ok() || math_mod == nullptr || !math_res.ok()) {
      kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
      ks.Shutdown();
      backend.Shutdown();
      *err = std::string(tier_name) + ": failed to load synthetic default.xex / math_helper.xex";
      return false;
    }
    ks.set_executable_module(exe_mod);

    const kernel::ImportResolutionReport math_imp =
        ks.module_manager().ResolveImports(*math_mod, nullptr, &keys);
    const kernel::ImportResolutionReport exe_imp =
        ks.module_manager().ResolveImports(*exe_mod, nullptr, &keys);
    const std::uint32_t imp_counts =
        (static_cast<std::uint32_t>(exe_imp.resolved_guest_dll) << 16U) |
        (static_cast<std::uint32_t>(math_imp.resolved_hle + exe_imp.resolved_hle) << 8U) |
        static_cast<std::uint32_t>(math_imp.unresolved + exe_imp.unresolved);

    // Verify math_helper.xex's _tls_index lives on a strictly read-only .rdata page before sync,
    // gets patched to slot 1, and preserves PageAccess::kReadOnly afterwards (Field Note #24/28)!
    if (math_mod->tls_index_guest_addr() != k_dll_tls_index_va ||
        mem.shadow_page_table().LoadAddress(k_dll_tls_index_va).Access() !=
            memory::PageAccess::kReadOnly) {
      kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
      ks.Shutdown();
      backend.Shutdown();
      *err = std::string(tier_name) + ": math_helper _tls_index not on read-only page";
      return false;
    }
    ks.SyncModuleTlsAcrossThreads(math_mod);
    const auto math_tls_idx = mem.Read<std::uint32_t>(k_dll_tls_index_va);
    const bool ro_preserved = (mem.shadow_page_table().LoadAddress(k_dll_tls_index_va).Access() ==
                               memory::PageAccess::kReadOnly);

    // Stage stripped_dll_xex in guest RAM for real XexLoadImageFromMemory loading!
    const std::uint32_t scratch_va =
        mem.AllocateVirtual(0x10000U, 0x1000U, memory::PageAccess::kReadWrite);
    if (scratch_va == 0U) {
      kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
      ks.Shutdown();
      backend.Shutdown();
      *err = std::string(tier_name) + ": failed to allocate scratch guest region";
      return false;
    }
    mem.ZeroGuest(scratch_va, 0x10000U);
    const std::uint32_t stripped_buf_va = scratch_va + 0x0000U;
    const std::uint32_t str_math_name_va = scratch_va + 0x8000U;
    const std::uint32_t str_stripped_name_va = scratch_va + 0x8040U;
    const std::uint32_t str_exp_add_va = scratch_va + 0x8080U;
    const std::uint32_t str_exp_ping_va = scratch_va + 0x80C0U;
    const std::uint32_t out_handle_math_va = scratch_va + 0x8100U;
    const std::uint32_t out_handle_stripped_va = scratch_va + 0x8104U;
    const std::uint32_t out_proc_va = scratch_va + 0x8108U;
    const std::uint32_t out_t0_va = scratch_va + 0x8200U;
    const std::uint32_t out_t1_va = scratch_va + 0x8300U;

    mem.CopyToGuest(stripped_buf_va, stripped_dll_xex.data(), stripped_dll_xex.size());
    (void)kernel::WriteGuestString(mem, str_math_name_va, "math_helper.xex", 32U);
    (void)kernel::WriteGuestString(mem, str_stripped_name_va, "tls_stripped.xex", 32U);
    (void)kernel::WriteGuestString(mem, str_exp_add_va, "MathAddTls", 32U);
    (void)kernel::WriteGuestString(mem, str_exp_ping_va, "StrippedPing", 32U);

    // Pre-compile all guest functions under Tier-1 MAP_JIT or Tier-2 .xlaot AOT!
    const auto make_fn = [](std::uint32_t start, std::uint32_t end) {
      cpu::aot::AotBatchFunctionInput f{};
      f.start_addr = start;
      f.end_addr = end;
      return f;
    };
    const std::vector<cpu::aot::AotBatchFunctionInput> mapped_funcs = {
        make_fn(
            k_exe_base + 0x1000U,
            k_exe_base + 0x1000U + static_cast<std::uint32_t>(default_main_tls_words.size() * 4U)),
        make_fn(
            k_exe_base + 0x1100U,
            k_exe_base + 0x1100U + static_cast<std::uint32_t>(default_outer_seh_words.size() * 4U)),
        make_fn(k_exe_base + 0x1200U,
                k_exe_base + 0x1200U +
                    static_cast<std::uint32_t>(default_middle_seh_words.size() * 4U)),
        make_fn(k_exe_base + 0x1300U,
                k_exe_base + 0x1300U +
                    static_cast<std::uint32_t>(default_seh_handler_words.size() * 4U)),
        make_fn(k_exe_base + 0x1800U, k_exe_base + 0x1810U),
        make_fn(k_exe_base + 0x1810U, k_exe_base + 0x1820U),
        make_fn(k_dll_base + 0x1000U,
                k_dll_base + 0x1000U + static_cast<std::uint32_t>(dll_main_words.size() * 4U)),
        make_fn(k_dll_base + 0x1080U,
                k_dll_base + 0x1080U + static_cast<std::uint32_t>(dll_tls_cb_words.size() * 4U)),
        make_fn(
            k_dll_base + 0x1100U,
            k_dll_base + 0x1100U + static_cast<std::uint32_t>(dll_math_add_tls_words.size() * 4U)),
        make_fn(k_dll_base + 0x1200U,
                k_dll_base + 0x1200U +
                    static_cast<std::uint32_t>(dll_trigger_unwind_words.size() * 4U)),
        make_fn(
            k_dll_base + 0x1300U,
            k_dll_base + 0x1300U + static_cast<std::uint32_t>(dll_seh_handler_words.size() * 4U)),
        make_fn(k_dll_base + 0x1800U, k_dll_base + 0x1810U),
    };

    cpu::aot::AotLoader aot_loader;
    if (!use_tier2_aot) {
      for (const auto& fn : mapped_funcs) {
        cpu::hir::HIRBuilder hb;
        cpu::ppc::PpcFrontendOptions fe_opts{};
        fe_opts.optimize = true;
        fe_opts.validate_hir = true;
        const auto tr =
            cpu::ppc::PpcFrontend::TranslateFunction(mem, fn.start_addr, fn.end_addr, hb, fe_opts);
        if (!tr.ok || !backend.CompileHIR(hb.Module(), fn.start_addr, "s10_krnl_t1").ok) {
          kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
          ks.Shutdown();
          backend.Shutdown();
          *err = std::string(tier_name) + ": Tier-1 CompileHIR failed at " +
                 FormatHex32(fn.start_addr);
          return false;
        }
      }
    } else {
      cpu::aot::AotCompileOptions aot_opts{};
      aot_opts.validate_hir = true;
      aot_opts.guest_code_base = backend.code_cache().guest_code_base();
      aot_opts.guest_code_size = backend.code_cache().guest_code_size();
      cpu::aot::AotCompiler compiler(backend.features(), aot_opts);

      const auto batch = compiler.CompileGuestFunctionBatch(mem, mapped_funcs);
      const auto aot_smain =
          compiler.CompileInstructionSlice(stripped_dll_main_words, k_stripped_base + 0x1000U);
      const auto aot_sping =
          compiler.CompileInstructionSlice(stripped_ping_words, k_stripped_base + 0x1100U);

      cpu::aot::AotArchive archive{};
      const std::span<const std::uint8_t> hash_seed(
          reinterpret_cast<const std::uint8_t*>(default_main_tls_words.data()),
          default_main_tls_words.size() * sizeof(std::uint32_t));
      archive.xex_sha256 = cpu::aot::ComputeSha256(hash_seed);
      archive.cpu_feature_mask = cpu::aot::ComputeCpuFeatureMask(backend.features());
      for (const auto& r : batch.results) {
        if (!r.ok || !r.audit_report.IsClean()) {
          kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
          ks.Shutdown();
          backend.Shutdown();
          *err = std::string(tier_name) + ": AotCompiler batch failed: " + r.error;
          return false;
        }
        archive.functions.push_back(r.function);
      }
      if (!aot_smain.ok || !aot_smain.audit_report.IsClean() || !aot_sping.ok ||
          !aot_sping.audit_report.IsClean()) {
        kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
        ks.Shutdown();
        backend.Shutdown();
        *err = std::string(tier_name) + ": AotCompiler failed on tls_stripped.xex functions";
        return false;
      }
      archive.functions.push_back(aot_smain.function);
      archive.functions.push_back(aot_sping.function);

      std::vector<std::uint8_t> xlaot_bytes;
      if (cpu::aot::SerializeArchive(archive, xlaot_bytes) != cpu::aot::AotFormatStatus::kOk) {
        kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
        ks.Shutdown();
        backend.Shutdown();
        *err = std::string(tier_name) + ": SerializeArchive failed";
        return false;
      }
      cpu::aot::AotArchive decoded{};
      if (cpu::aot::DeserializeArchive(xlaot_bytes, archive.xex_sha256, archive.cpu_feature_mask,
                                       decoded) != cpu::aot::AotFormatStatus::kOk) {
        kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
        ks.Shutdown();
        backend.Shutdown();
        *err = std::string(tier_name) + ": DeserializeArchive failed";
        return false;
      }
      const auto load_res = aot_loader.LoadArchive(
          decoded, cpu::aot::AotRuntimeSymbols::FromBackend(backend), backend.code_cache(),
          &mem.shadow_page_table(), &backend.symbol_table());
      if (!load_res.ok || !load_res.audit_report.IsClean() ||
          load_res.loaded_function_count != archive.functions.size()) {
        aot_loader.Unload();
        kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
        ks.Shutdown();
        backend.Shutdown();
        *err = std::string(tier_name) + ": AotLoader::LoadArchive failed: " + load_res.error;
        return false;
      }
      for (const auto& fn : archive.functions) {
        void* const entry = aot_loader.LookupAotEntry(fn.guest_addr);
        if (entry == nullptr || backend.code_cache().LookupCompiledEntry(fn.guest_addr) != entry) {
          aot_loader.Unload();
          kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
          ks.Shutdown();
          backend.Shutdown();
          *err = std::string(tier_name) + ": .xlaot entry did not bind at " +
                 FormatHex32(fn.guest_addr);
          return false;
        }
      }
    }

    // Run DLL attach, XexLoadImageFromMemory, XexGetProcedureAddress, dynamic KeTlsAlloc,
    // 2-thread isolated per-module TLS execution, nested cross-module .pdata RtlUnwind, and
    // XexUnloadImage inside real XHostThread guest threads!
    std::uint32_t stripped_tls_idx = 0U;
    std::uint32_t dyn_slot = 0U;
    std::uint32_t proc_flags = 0U;
    std::uint32_t attach_order_word = 0U;
    std::uint32_t stripped_ping_ret = 0U;
    std::uint32_t detach_log_word = 0U;
    bool workload_ok = true;
    std::string workload_err;

    auto make_hle_ctx = [&](std::initializer_list<std::uint64_t> args) {
      cpu::ppc::PPCContext ctx{};
      ctx.virtual_membase = mem.virtual_membase();
      ctx.physical_membase = mem.physical_ram_backing_rw();
      ctx.dirty_table_base = mem.dirty_table_base();
      ctx.kernel_state = &ks;
      std::size_t idx = 0U;
      for (const std::uint64_t a : args) {
        ctx.r[3U + idx] = a;
        ++idx;
      }
      return ctx;
    };

    // Main guest driver thread: exercises XexLoadImage + XexLoadImageFromMemory +
    // XexGetProcedureAddress (ordinal & ANSI name) + nested cross-module .pdata RtlUnwind!
    std::uint32_t stripped_handle = 0U;
    auto driver_thr = kernel::MakeObject<kernel::XHostThread>(
        &ks, "s10-golden-driver", [&](kernel::XHostThread& self) -> std::uint32_t {
          // 1. XexLoadImage("math_helper.xex") invokes TlsCallback(0x11) -> DllMain(0x31).
          auto c1 = make_hle_ctx({str_math_name_va, 0x8U, 0U, out_handle_math_va});
          kernel::xboxkrnl::XexLoadImage(ks, c1);
          const auto math_handle = mem.Read<std::uint32_t>(out_handle_math_va);
          if (static_cast<std::uint32_t>(c1.r[3]) != kernel::x_status_success ||
              math_handle == 0U) {
            workload_ok = false;
            workload_err = "XexLoadImage(math_helper.xex) failed";
            return 1U;
          }

          // 2. XexLoadImageFromMemory("tls_stripped.xex") invokes StrippedDllMain(0x51) and
          //    assigns fresh negative-offset TLS slot 2 despite stripped PE DataDirectory[9]!
          auto c2 =
              make_hle_ctx({stripped_buf_va, static_cast<std::uint32_t>(stripped_dll_xex.size()),
                            str_stripped_name_va, 0x8U, 0U, out_handle_stripped_va});
          kernel::xboxkrnl::XexLoadImageFromMemory(ks, c2);
          stripped_handle = mem.Read<std::uint32_t>(out_handle_stripped_va);
          kernel::XexModule* stripped_mod = ks.module_manager().FindModule("tls_stripped.xex");
          if (static_cast<std::uint32_t>(c2.r[3]) != kernel::x_status_success ||
              stripped_handle == 0U || stripped_mod == nullptr ||
              stripped_mod->tls_index_guest_addr() != 0U) {
            workload_ok = false;
            workload_err = "XexLoadImageFromMemory(tls_stripped.xex) failed";
            return 1U;
          }
          stripped_tls_idx = ks.GetOrAssignModuleTlsIndex(stripped_mod);
          dyn_slot = ks.tls_allocator().AllocateSlot();

          const auto attach_cnt = mem.Read<std::uint32_t>(k_attach_log_va + 0U);
          attach_order_word = ((attach_cnt & 0xFFU) << 24U) |
                              ((mem.Read<std::uint32_t>(k_attach_log_va + 4U) & 0xFFU) << 16U) |
                              ((mem.Read<std::uint32_t>(k_attach_log_va + 8U) & 0xFFU) << 8U) |
                              (mem.Read<std::uint32_t>(k_attach_log_va + 12U) & 0xFFU);

          // 3. XexGetProcedureAddress(handle, ordinal_or_name, out_addr) across both DLLs.
          auto check_proc = [&](std::uint32_t h, std::uint32_t ord, std::uint32_t name_va,
                                std::uint32_t expected_va) -> bool {
            mem.Write<std::uint32_t>(out_proc_va, 0U);
            auto cp_ctx = make_hle_ctx({h, (name_va != 0U) ? name_va : ord, out_proc_va});
            kernel::xboxkrnl::XexGetProcedureAddress(ks, cp_ctx);
            return static_cast<std::uint32_t>(cp_ctx.r[3]) == kernel::x_status_success &&
                   mem.Read<std::uint32_t>(out_proc_va) == expected_va;
          };
          if (check_proc(math_handle, 1U, 0U, k_dll_base + 0x1100U)) {
            proc_flags |= 1U;
          }
          if (check_proc(math_handle, 0U, str_exp_add_va, k_dll_base + 0x1100U)) {
            proc_flags |= 2U;
          }
          if (check_proc(math_handle, 2U, 0U, k_dll_base + 0x1200U)) {
            proc_flags |= 4U;
          }
          if (check_proc(stripped_handle, 1U, 0U, k_stripped_base + 0x1100U)) {
            proc_flags |= 8U;
          }
          if (check_proc(stripped_handle, 0U, str_exp_ping_va, k_stripped_base + 0x1100U)) {
            proc_flags |= 16U;
          }
          stripped_ping_ret =
              static_cast<std::uint32_t>(self.ExecuteGuestCallback(k_stripped_base + 0x1100U));

          // 4. Nested cross-module .pdata SEH RtlUnwind:
          //    default.xex::outer_seh_entry -> default.xex::middle_seh_frame (.pdata)
          //      -> math_helper.xex::MathTriggerUnwind (.pdata) -> xboxkrnl.exe!RtlUnwind
          (void)self.ExecuteGuestCallback(k_exe_base + 0x1100U, k_unwind_log_va);
          return 0U;
        });
    if (!driver_thr->Create(/*register_in_kernel=*/true)) {
      aot_loader.Unload();
      kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
      ks.Shutdown();
      backend.Shutdown();
      *err = std::string(tier_name) + ": failed to create driver XHostThread";
      return false;
    }
    driver_thr->Join();
    if (!workload_ok) {
      aot_loader.Unload();
      kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
      ks.Shutdown();
      backend.Shutdown();
      *err = std::string(tier_name) + ": " + workload_err;
      return false;
    }

    // 5. Two concurrent guest threads verifying per-module KPCR+0x00 & negative-offset TLS
    //    isolation across default.xex, math_helper.xex (slot 1), tls_stripped.xex (slot 2),
    //    and dynamic KeTlsAlloc (slot 3)!
    std::promise<void> t0_done_mutate;
    std::promise<void> t1_done_mutate;
    auto t0_mut_f = t0_done_mutate.get_future();
    auto t1_mut_f = t1_done_mutate.get_future();
    std::atomic<bool> tls_iso_ok{true};

    auto run_tls_thread =
        [&](std::uint32_t tid_idx, std::uint32_t out_va, std::uint32_t dyn_val,
            std::promise<void>& my_done,
            std::future<void>& peer_done) -> kernel::ObjectRef<kernel::XHostThread> {
      return kernel::MakeObject<kernel::XHostThread>(
          &ks, tid_idx == 0U ? "s10-tls-t0" : "s10-tls-t1",
          [&, tid_idx, out_va, dyn_val](kernel::XHostThread& self) -> std::uint32_t {
            if (!self.SetTlsValue(dyn_slot, dyn_val)) {
              tls_iso_ok.store(false, std::memory_order_release);
            }
            (void)self.ExecuteGuestCallback(k_exe_base + 0x1000U, tid_idx, out_va, dyn_slot,
                                            stripped_tls_idx);
            my_done.set_value();
            peer_done.wait();
            // After peer thread mutated its own default.xex + math_helper.xex TLS, verify ours
            // remained 100% isolated!
            const auto my_tls_base = mem.Read<std::uint32_t>(self.kpcr_guest_addr());
            const auto my_def_tls2 = mem.Read<std::uint32_t>(my_tls_base + 8U);
            const auto my_math_ptr = mem.Read<std::uint32_t>(my_tls_base - 4U);
            const auto my_math_tls0 = mem.Read<std::uint32_t>(my_math_ptr);
            const std::uint32_t expected_def_tls2 = 0xA0001234U | (tid_idx << 16U);
            const std::uint32_t expected_math_tls0 = 0xAABB0001U + tid_idx + 1U;
            if (my_def_tls2 != expected_def_tls2 || my_math_tls0 != expected_math_tls0 ||
                self.GetTlsValue(dyn_slot) != dyn_val) {
              tls_iso_ok.store(false, std::memory_order_release);
            }
            return 0U;
          });
    };

    auto t0 = run_tls_thread(0U, out_t0_va, 0x3000BEEFU, t0_done_mutate, t1_mut_f);
    auto t1 = run_tls_thread(1U, out_t1_va, 0x3001CAFEU, t1_done_mutate, t0_mut_f);
    const bool t0_ok = t0->Create(/*register_in_kernel=*/true);
    const bool t1_ok = t0_ok && t1->Create(/*register_in_kernel=*/true);
    if (!t0_ok || !t1_ok) {
      if (t0_ok) {
        t1_done_mutate.set_value();
        t0->Join();
      }
      if (t1_ok) {
        t0_done_mutate.set_value();
        t1->Join();
      }
      aot_loader.Unload();
      kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
      ks.Shutdown();
      backend.Shutdown();
      *err = std::string(tier_name) + ": failed to create TLS isolation worker threads";
      return false;
    }
    t0->Join();
    t1->Join();

    // 6. Detach tls_stripped.xex via XexUnloadImage (verifying DLL_PROCESS_DETACH callback 0x50).
    auto unload_thr = kernel::MakeObject<kernel::XHostThread>(
        &ks, "s10-golden-unload", [&](kernel::XHostThread& /*self*/) -> std::uint32_t {
          auto cu = make_hle_ctx({stripped_handle});
          kernel::xboxkrnl::XexUnloadImage(ks, cu);
          const auto cnt = mem.Read<std::uint32_t>(k_attach_log_va + 0U);
          if (cnt >= 4U) {
            detach_log_word = mem.Read<std::uint32_t>(k_attach_log_va + (cnt * 4U));
          }
          return 0U;
        });
    if (!unload_thr->Create(/*register_in_kernel=*/true)) {
      aot_loader.Unload();
      kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
      ks.Shutdown();
      backend.Shutdown();
      *err = std::string(tier_name) + ": failed to create unload thread";
      return false;
    }
    unload_thr->Join();

    const auto t0_def0 = mem.Read<std::uint32_t>(out_t0_va + 0U);
    const auto t0_def2 = mem.Read<std::uint32_t>(out_t0_va + 4U);
    const auto t0_dyn = mem.Read<std::uint32_t>(out_t0_va + 8U);
    const auto t0_strip = mem.Read<std::uint32_t>(out_t0_va + 12U);
    const auto t0_math = mem.Read<std::uint32_t>(out_t0_va + 16U);

    const auto t1_def2 = mem.Read<std::uint32_t>(out_t1_va + 4U);
    const auto t1_dyn = mem.Read<std::uint32_t>(out_t1_va + 8U);
    const auto t1_math = mem.Read<std::uint32_t>(out_t1_va + 16U);

    const auto seh_cnt = mem.Read<std::uint32_t>(k_unwind_log_va + 0x00U);
    const auto inner_flags = mem.Read<std::uint32_t>(k_unwind_log_va + 0x04U);
    const auto inner_data = mem.Read<std::uint32_t>(k_unwind_log_va + 0x08U);
    const auto inner_base = mem.Read<std::uint32_t>(k_unwind_log_va + 0x0CU);
    const auto outer_flags = mem.Read<std::uint32_t>(k_unwind_log_va + 0x10U);
    const auto outer_data = mem.Read<std::uint32_t>(k_unwind_log_va + 0x14U);
    const auto outer_base = mem.Read<std::uint32_t>(k_unwind_log_va + 0x18U);
    const auto seh_ret = mem.Read<std::uint32_t>(k_unwind_log_va + 0x40U);
    const auto seh_r30 = mem.Read<std::uint32_t>(k_unwind_log_va + 0x44U);
    const auto seh_r31 = mem.Read<std::uint32_t>(k_unwind_log_va + 0x48U);
    const auto seh_sp_delta = mem.Read<std::uint32_t>(k_unwind_log_va + 0x4CU);

    const std::uint64_t gameplay_wx = use_tier2_aot ? aot_loader.gameplay_wx_toggles() : 0U;
    const bool t1_audit_clean =
        use_tier2_aot || backend.code_cache().AuditAllCommittedCode().IsClean();

    // Release thread refs before checking ActiveHandleCount() == 0 and tearing down!
    driver_thr.Reset();
    t0.Reset();
    t1.Reset();
    unload_thr.Reset();
    const auto active_handles = static_cast<std::uint32_t>(ks.object_table().ActiveHandleCount());

    aot_loader.Unload();
    kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
    ks.Shutdown();
    backend.Shutdown();

    if (!tls_iso_ok.load(std::memory_order_acquire)) {
      *err = std::string(tier_name) + ": cross-thread or cross-module TLS isolation violated";
      return false;
    }
    if (!t1_audit_clean) {
      *err = std::string(tier_name) + ": A64CodeCache audit failed";
      return false;
    }
    if (use_tier2_aot && gameplay_wx != 0U) {
      *err = "Tier-2 .xlaot execution triggered non-zero gameplay MAP_JIT W^X toggles";
      return false;
    }

    const std::array<std::uint32_t, 4U> tail_words = {
        inner_data,
        outer_data,
        detach_log_word,
        active_handles,
    };
    const std::uint32_t tail_crc = ComputeBigEndianWordsCrc32(tail_words);

    *out_results = {
        imp_counts,
        ((math_tls_idx & 0xFFFFU) << 16U) | ((stripped_tls_idx & 0xFFU) << 8U) |
            (ro_preserved ? 1U : 0U),
        ((dyn_slot & 0xFFFFU) << 16U) | (proc_flags & 0xFFFFU),
        attach_order_word,
        stripped_ping_ret,
        t0_def0,
        t0_def2,
        t0_dyn,
        t0_strip,
        t0_math,
        t1_def2,
        t1_dyn,
        t1_math,
        seh_ret,
        seh_r30,
        seh_r31,
        ((seh_cnt & 0xFFFFU) << 16U) | (seh_sp_delta & 0xFFFFU),
        ((inner_flags & 0xFFFFU) << 16U) | ((inner_base >> 16U) & 0xFFFFU),
        ((outer_flags & 0xFFFFU) << 16U) | ((outer_base >> 16U) & 0xFFFFU),
        tail_crc,
    };
    return true;
  };

  // --- Tier-1 Baseline MAP_JIT Execution ---
  std::array<std::uint32_t, 20U> tier1_results{};
  if (!run_kernel_tier(/*use_tier2_aot=*/false, "Tier-1 JIT", &tier1_results)) {
    return false;
  }

  // --- Tier-2 Optimizing .xlaot AOT Parity Execution ---
  if (suite_res != nullptr) {
    suite_res->tier2_aot_parity_checked = true;
    suite_res->tier2_aot_parity_passed = false;
  }
  std::array<std::uint32_t, 20U> tier2_results{};
  if (!run_kernel_tier(/*use_tier2_aot=*/true, "Tier-2 .xlaot AOT", &tier2_results)) {
    return false;
  }

  const std::uint32_t tier1_crc = ComputeBigEndianWordsCrc32(tier1_results);
  const std::uint32_t tier2_crc = ComputeBigEndianWordsCrc32(tier2_results);
  if (tier2_results != tier1_results || tier2_crc != tier1_crc) {
    *err = "Tier-1 JIT vs Tier-2 .xlaot AOT CRC32 parity mismatch on hw_krnl_dll_tls_seh (Tier-1=" +
           FormatHex32(tier1_crc) + ", Tier-2=" + FormatHex32(tier2_crc) + ")";
    return false;
  }
  if (suite_res != nullptr) {
    suite_res->tier2_aot_parity_passed = true;
  }

  out_words->assign(tier1_results.begin(), tier1_results.end());
  return true;
}

[[nodiscard]] HwGoldenSuiteResult ExecuteSingleHwSuite(std::string_view suite_id,
                                                       const HwGoldenVerifyOptions& options) {
  const auto t0 = std::chrono::steady_clock::now();
  HwGoldenSuiteResult res{};
  res.suite_id = std::string(suite_id);
  const fs::path manifest_path = options.fixtures_dir / (std::string(suite_id) + ".golden.toml");
  res.manifest_path = manifest_path.string();

  std::error_code ec;
  if (!fs::is_regular_file(manifest_path, ec)) {
    res.error_message = "Manifest file not found: " + manifest_path.string();
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  toml::table tbl;
  try {
    tbl = toml::parse_file(manifest_path.string());
  } catch (const toml::parse_error& pe) {
    res.error_message = std::string("TOML parse error: ") + std::string(pe.description());
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  const std::string manifest_id = tbl["suite_id"].value_or(std::string{});
  if (manifest_id != suite_id) {
    res.error_message =
        "Manifest suite_id '" + manifest_id + "' does not match '" + std::string(suite_id) + "'";
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  res.subsystem = tbl["subsystem"].value_or(std::string{"unknown"});
  res.description = tbl["description"].value_or(std::string{});

  std::string err;
  if (!ParseRequiredU32(tbl, "output_word_count", &res.output_word_count, &err) ||
      !ParseRequiredU32(tbl, "expected_crc32", &res.expected_crc32, &err)) {
    res.error_message = err;
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  std::vector<std::uint32_t> actual_words;
  bool run_ok = false;
  if (suite_id == "hw_vmx128_d3d_pack") {
    run_ok = RunSuiteVmx128D3dPack(tbl, &res, &actual_words, &err);
  } else if (suite_id == "hw_ppc_llsc_mem") {
    run_ok = RunSuitePpcLlscMem(tbl, &res, &actual_words, &err);
  } else if (suite_id == "hw_xenos_edram_alias") {
    run_ok = RunSuiteXenosEdramAlias(tbl, options.try_live_metal4, options.require_live_metal4,
                                     &res, &actual_words, &err);
  } else if (suite_id == "hw_xenos_msaa_centroid") {
    run_ok = RunSuiteXenosMsaaCentroid(tbl, options.try_live_metal4, options.require_live_metal4,
                                       &res, &actual_words, &err);
  } else if (suite_id == "hw_xenos_alu_cube_kill") {
    run_ok = RunSuiteXenosAluCubeKill(tbl, options.try_live_metal4, options.require_live_metal4,
                                      &res, &actual_words, &err);
  } else if (suite_id == "hw_xenos_memexport_tess") {
    run_ok = RunSuiteXenosMemexportTess(tbl, options.try_live_metal4, options.require_live_metal4,
                                        &res, &actual_words, &err);
  } else if (suite_id == "hw_xma2_loop_straddle") {
    run_ok = RunSuiteXma2LoopStraddle(tbl, &actual_words, &err);
  } else if (suite_id == "hw_xenos_tess_patches") {
    run_ok = RunSuiteXenosTessPatches(tbl, options.try_live_metal4, options.require_live_metal4,
                                      &res, &actual_words, &err);
  } else if (suite_id == "hw_xenos_cube_array_resolve") {
    run_ok = RunSuiteXenosCubeArrayResolve(tbl, options.try_live_metal4,
                                           options.require_live_metal4, &res, &actual_words, &err);
  } else if (suite_id == "hw_krnl_dll_tls_seh") {
    run_ok = RunSuiteKrnlDllTlsSeh(tbl, &res, &actual_words, &err);
  } else {
    err = "Unknown hardware golden suite '" + std::string(suite_id) + "'";
  }

  if (!run_ok) {
    res.error_message = err;
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  if (actual_words.size() != res.output_word_count) {
    res.error_message = "Output word count mismatch (expected " +
                        std::to_string(res.output_word_count) + ", got " +
                        std::to_string(actual_words.size()) + ")";
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  res.ok = true;
  res.computed_crc32 = ComputeBigEndianWordsCrc32(actual_words);

  const auto* checks_arr = tbl["checks"].as_array();
  if (checks_arr == nullptr || checks_arr->empty()) {
    res.ok = false;
    res.error_message = "Manifest contains zero [[checks]] entries";
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  res.checks_total = checks_arr->size();
  for (std::size_t i = 0U; i < checks_arr->size(); ++i) {
    const auto* ctbl = (*checks_arr)[i].as_table();
    if (ctbl == nullptr) {
      res.ok = false;
      res.error_message = "Invalid table in [[checks]] at index " + std::to_string(i);
      res.elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return res;
    }
    HwGoldenCaseCheck chk{};
    chk.name = (*ctbl)["name"].value_or("check_" + std::to_string(i));
    if (!ParseRequiredU32(*ctbl, "word_index", &chk.word_index, &err) ||
        !ParseRequiredU32(*ctbl, "expected", &chk.expected_u32, &err)) {
      res.ok = false;
      res.error_message = "Check '" + chk.name + "': " + err;
      res.elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return res;
    }
    if (chk.word_index >= actual_words.size()) {
      res.ok = false;
      res.error_message = "Check '" + chk.name + "' word_index out of range";
      res.elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return res;
    }
    chk.actual_u32 = actual_words[chk.word_index];
    chk.passed = (chk.actual_u32 == chk.expected_u32);
    if (chk.passed) {
      ++res.checks_passed;
    } else {
      res.failed_checks.push_back(chk);
    }
  }

  const bool crc_ok = (res.computed_crc32 == res.expected_crc32);
  const bool aot_ok = (!res.tier2_aot_parity_checked || res.tier2_aot_parity_passed);
  const bool gpu_ok = (!res.live_gpu_parity_checked || res.live_gpu_parity_passed);
  res.passed = res.ok && (res.checks_passed == res.checks_total) && crc_ok && aot_ok && gpu_ok;
  if (!res.passed && res.error_message.empty()) {
    if (!res.failed_checks.empty()) {
      const auto& f0 = res.failed_checks.front();
      res.error_message = "Check '" + f0.name + "' (word[" + std::to_string(f0.word_index) +
                          "]) expected " + FormatHex32(f0.expected_u32) + ", got " +
                          FormatHex32(f0.actual_u32);
    } else if (!crc_ok) {
      res.error_message = "Golden CRC32 mismatch: expected " + FormatHex32(res.expected_crc32) +
                          ", computed " + FormatHex32(res.computed_crc32);
    }
  }

  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

}  // namespace

std::span<const std::string_view> HwGoldenVerifier::CanonicalSuiteIds() noexcept {
  return k_canonical_hw_golden_suites;
}

HwGoldenVerifySummary HwGoldenVerifier::Verify(const HwGoldenVerifyOptions& options) {
  const auto t0 = std::chrono::steady_clock::now();
  HwGoldenVerifySummary summary{};
  summary.fixtures_dir = options.fixtures_dir.string();

  std::error_code ec;
  if (!fs::is_directory(options.fixtures_dir, ec)) {
    summary.ok = false;
    summary.passed = false;
    summary.error_message = "Fixtures directory not found: " + options.fixtures_dir.string();
    return summary;
  }

  std::vector<std::string_view> selected;
  if (options.suite_filter.empty() || EqualsIgnoreCaseAscii(options.suite_filter, "all")) {
    selected.assign(k_canonical_hw_golden_suites.begin(), k_canonical_hw_golden_suites.end());
  } else {
    for (const std::string_view id : k_canonical_hw_golden_suites) {
      if (EqualsIgnoreCaseAscii(id, options.suite_filter)) {
        selected.push_back(id);
        break;
      }
    }
    if (selected.empty()) {
      summary.ok = false;
      summary.passed = false;
      summary.error_message = "Unknown suite '" + options.suite_filter + "'";
      return summary;
    }
  }

  summary.ok = true;
  summary.suites_requested = selected.size();
  summary.suites.reserve(selected.size());

  for (const std::string_view id : selected) {
    HwGoldenSuiteResult r = ExecuteSingleHwSuite(id, options);
    if (r.passed) {
      ++summary.suites_passed;
    } else {
      ++summary.suites_failed;
    }
    summary.suites.push_back(std::move(r));
  }

  summary.passed = summary.ok && (summary.suites_failed == 0U) &&
                   (summary.suites_passed == summary.suites_requested);
  summary.total_elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return summary;
}

std::string HwGoldenVerifier::FormatTableReport(const HwGoldenVerifySummary& summary) {
  std::ostringstream os;
  os << "Xello Clean-Room Hardware Micro-Test ROM & Golden Verification (BSD-3-Clause)\n";
  os << "Fixtures: " << summary.fixtures_dir << "\n";
  if (!summary.ok) {
    os << "ERROR: " << summary.error_message << "\n";
    return os.str();
  }

  os << "+------------------------------+--------------------------+---------+------------+--------"
        "----"
        "+---------+--------+\n";
  os << "| Suite                        | Subsystem                | Checks  | Exp CRC32  | Cmp "
        "CRC32  "
        "| Time ms | Status |\n";
  os << "+------------------------------+--------------------------+---------+------------+--------"
        "----"
        "+---------+--------+\n";
  for (const auto& s : summary.suites) {
    std::string checks_col = std::to_string(s.checks_passed) + "/" + std::to_string(s.checks_total);
    std::string sub = s.subsystem;
    if (sub.size() > 24U) {
      sub.resize(24U);
    }
    os << "| " << std::left << std::setw(28) << s.suite_id << " | " << std::setw(24) << sub << " | "
       << std::right << std::setw(7) << checks_col << " | " << std::setw(10)
       << FormatHex32(s.expected_crc32) << " | " << std::setw(10) << FormatHex32(s.computed_crc32)
       << " | " << std::setw(7) << std::fixed << std::setprecision(2) << s.elapsed_ms << " | "
       << std::left << std::setw(6) << (s.passed ? "PASS" : "FAIL") << " |\n";
  }
  os << "+------------------------------+--------------------------+---------+------------+--------"
        "----"
        "+---------+--------+\n";
  os << "Result: " << summary.suites_passed << "/" << summary.suites_requested << " suites "
     << (summary.passed ? "PASSED" : "FAILED") << " in " << std::fixed << std::setprecision(2)
     << summary.total_elapsed_ms << " ms\n";

  std::size_t aot_checked = 0U;
  std::size_t aot_passed = 0U;
  std::size_t gpu_checked = 0U;
  std::size_t gpu_passed = 0U;
  std::size_t gpu_skipped = 0U;
  for (const auto& s : summary.suites) {
    if (s.tier2_aot_parity_checked) {
      ++aot_checked;
      if (s.tier2_aot_parity_passed) {
        ++aot_passed;
      }
    }
    if (s.live_gpu_parity_checked) {
      ++gpu_checked;
      if (s.live_gpu_parity_passed) {
        ++gpu_passed;
      }
    } else if (s.suite_id.starts_with("hw_xenos_")) {
      ++gpu_skipped;
    }
  }
  if (aot_checked > 0U || gpu_checked > 0U || gpu_skipped > 0U) {
    os << "Parity:";
    if (aot_checked > 0U) {
      os << " Tier-2 .xlaot AOT " << aot_passed << "/" << aot_checked
         << (aot_passed == aot_checked ? " PASS" : " FAIL");
    }
    if (gpu_checked > 0U) {
      os << (aot_checked > 0U ? " |" : "") << " Live Metal 4.1 PM4 " << gpu_passed << "/"
         << gpu_checked << (gpu_passed == gpu_checked ? " PASS" : " FAIL");
    }
    if (gpu_skipped > 0U) {
      os << ((aot_checked > 0U || gpu_checked > 0U) ? " |" : "") << " " << gpu_skipped
         << " GPU suites (NullGraphicsSystem — GPU draw verification skipped)";
    }
    os << "\n";
  }

  for (const auto& s : summary.suites) {
    if (s.suite_id.starts_with("hw_xenos_") && !s.live_gpu_parity_checked) {
      os << "  [SKIP-GPU] " << s.suite_id
         << " (NullGraphicsSystem — GPU draw verification skipped)\n";
    }
  }

  for (const auto& s : summary.suites) {
    if (!s.passed && !s.error_message.empty()) {
      os << "  [FAIL] " << s.suite_id << ": " << s.error_message << "\n";
      for (const auto& fc : s.failed_checks) {
        os << "         word[" << fc.word_index << "] " << fc.name << ": expected "
           << FormatHex32(fc.expected_u32) << ", got " << FormatHex32(fc.actual_u32) << "\n";
      }
    }
  }
  return os.str();
}

std::string HwGoldenVerifier::SerializeJsonReport(const HwGoldenVerifySummary& summary) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(2);
  os << "{\n"
     << R"(  "ok": )" << (summary.ok ? "true" : "false") << ",\n"
     << R"(  "passed": )" << (summary.passed ? "true" : "false") << ",\n"
     << R"(  "fixtures_dir": ")" << JsonEscape(summary.fixtures_dir) << "\",\n"
     << R"(  "suites_requested": )" << summary.suites_requested << ",\n"
     << R"(  "suites_passed": )" << summary.suites_passed << ",\n"
     << R"(  "suites_failed": )" << summary.suites_failed << ",\n"
     << R"(  "total_elapsed_ms": )" << summary.total_elapsed_ms;
  if (!summary.error_message.empty()) {
    os << ",\n" << R"(  "error_message": ")" << JsonEscape(summary.error_message) << "\"";
  }
  os << ",\n  \"suites\": [\n";
  for (std::size_t i = 0U; i < summary.suites.size(); ++i) {
    const auto& s = summary.suites[i];
    os << "    {\n"
       << R"(      "suite_id": ")" << JsonEscape(s.suite_id) << "\",\n"
       << R"(      "manifest_path": ")" << JsonEscape(s.manifest_path) << "\",\n"
       << R"(      "subsystem": ")" << JsonEscape(s.subsystem) << "\",\n"
       << R"(      "description": ")" << JsonEscape(s.description) << "\",\n"
       << R"(      "ok": )" << (s.ok ? "true" : "false") << ",\n"
       << R"(      "passed": )" << (s.passed ? "true" : "false") << ",\n"
       << R"(      "output_word_count": )" << s.output_word_count << ",\n"
       << R"(      "expected_crc32": ")" << FormatHex32(s.expected_crc32) << "\",\n"
       << R"(      "computed_crc32": ")" << FormatHex32(s.computed_crc32) << "\",\n"
       << R"(      "checks_passed": )" << s.checks_passed << ",\n"
       << R"(      "checks_total": )" << s.checks_total << ",\n"
       << R"(      "tier2_aot_parity_checked": )" << (s.tier2_aot_parity_checked ? "true" : "false")
       << ",\n"
       << R"(      "tier2_aot_parity_passed": )" << (s.tier2_aot_parity_passed ? "true" : "false")
       << ",\n"
       << R"(      "live_gpu_parity_checked": )" << (s.live_gpu_parity_checked ? "true" : "false")
       << ",\n"
       << R"(      "live_gpu_parity_passed": )" << (s.live_gpu_parity_passed ? "true" : "false")
       << ",\n";
    if (s.live_gpu_parity_checked && s.live_gpu_crc32 != 0U) {
      os << R"(      "live_gpu_crc32": ")" << FormatHex32(s.live_gpu_crc32) << "\",\n";
    }
    os << R"(      "elapsed_ms": )" << s.elapsed_ms;
    if (!s.error_message.empty()) {
      os << ",\n" << R"(      "error_message": ")" << JsonEscape(s.error_message) << "\"";
    }
    os << "\n    }" << ((i + 1U < summary.suites.size()) ? "," : "") << "\n";
  }
  os << "  ]\n}\n";
  return os.str();
}

}  // namespace xello::runtime
