// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "playtest_internal.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <vector>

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
  const std::uint32_t crc = detail::ComputeCrc32(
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

}  // namespace

namespace detail {

std::uint32_t UpdateCrc32(std::uint32_t crc, std::span<const std::uint8_t> data) noexcept {
  const auto& table = Crc32Table();
  std::uint32_t c = crc;
  for (const std::uint8_t b : data) {
    c = table[(c ^ b) & 0xFFU] ^ (c >> 8U);
  }
  return c;
}

std::uint32_t ComputeCrc32(std::span<const std::uint8_t> data) noexcept {
  return UpdateCrc32(0xFFFFFFFFU, data) ^ 0xFFFFFFFFU;
}

}  // namespace detail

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
        detail::ComputeCrc32(png_bytes.subspan(pos + 4U, 4U + static_cast<std::size_t>(chunk_len)));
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

}  // namespace xello::runtime
