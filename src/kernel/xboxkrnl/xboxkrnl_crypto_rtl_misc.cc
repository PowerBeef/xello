// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/bit_ops.h"
#include "xello/base/clock.h"
#include "xello/base/endian.h"
#include "xello/base/logging.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/ppc/ppc_fpscr.h"
#include "xello/kernel/export_resolver.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xex_headers.h"
#include "xello/kernel/xex_module.h"
#include "xello/kernel/xthread.h"
#include "xello/memory/memory.h"

#include "xboxkrnl_internal.h"

#include <CommonCrypto/CommonCryptor.h>
#include <CommonCrypto/CommonHMAC.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xello::kernel::xboxkrnl {

namespace {

// ============================================================================
// Guest Printf Formatting Helpers (PPC64 Register / Stack / va_list Varargs)
// ============================================================================

struct PrintfArgReader {
  const memory::Memory* mem = nullptr;
  const cpu::ppc::PPCContext* ctx = nullptr;
  std::uint32_t next_gp_arg = 0U;
  std::uint32_t next_fp_arg = 0U;
  std::uint32_t va_list_guest_ptr = 0U;
  bool use_va_list = false;

  [[nodiscard]] std::uint64_t NextU64() noexcept {
    if (use_va_list) {
      if (mem == nullptr || !mem->IsInitialized() || va_list_guest_ptr == 0U) {
        return 0ULL;
      }
      const auto val = mem->Read<std::uint64_t>(va_list_guest_ptr);
      va_list_guest_ptr += 8U;
      return val;
    }
    const std::uint32_t idx = next_gp_arg++;
    if (mem != nullptr && mem->IsInitialized()) {
      return ArgU64(*mem, *ctx, idx);
    }
    return ArgU64(*ctx, idx);
  }

  [[nodiscard]] std::uint32_t NextU32() noexcept {
    if (use_va_list) {
      if (mem == nullptr || !mem->IsInitialized() || va_list_guest_ptr == 0U) {
        return 0U;
      }
      // Xbox 360 PPC64 vararg slots on the stack are 8-byte aligned with 32-bit values in low word.
      const auto val = mem->Read<std::uint32_t>(va_list_guest_ptr + 4U);
      va_list_guest_ptr += 8U;
      return val;
    }
    const std::uint32_t idx = next_gp_arg++;
    if (mem != nullptr && mem->IsInitialized()) {
      return ArgU32(*mem, *ctx, idx);
    }
    return ArgU32(*ctx, idx);
  }

  [[nodiscard]] double NextF64() noexcept {
    if (use_va_list) {
      return std::bit_cast<double>(NextU64());
    }
    // Xbox 360 PPC64 varargs ABI: every double consumes both an FPR slot (f1..f13) AND a GPR
    // parameter slot (r3..r10 / stack), spilling past f13 to the stack slot.
    const std::uint32_t gp_idx = next_gp_arg++;
    const std::uint32_t fp_idx = next_fp_arg++;
    if (fp_idx < 13U) {
      return ArgF64(*ctx, fp_idx);
    }
    const std::uint64_t bits = (mem != nullptr && mem->IsInitialized()) ? ArgU64(*mem, *ctx, gp_idx)
                                                                        : ArgU64(*ctx, gp_idx);
    return std::bit_cast<double>(bits);
  }
};

[[nodiscard]] bool IsGuestRangeMapped(const memory::Memory& mem, std::uint32_t guest_addr,
                                      std::uint32_t size) noexcept {
  if (!mem.IsInitialized() || size == 0U) {
    return false;
  }
  const std::uint64_t end =
      static_cast<std::uint64_t>(guest_addr) + static_cast<std::uint64_t>(size);
  if (end > 0x100000000ULL) {
    return false;
  }
  std::uint64_t page = static_cast<std::uint64_t>(guest_addr) & ~0xFFFULL;
  while (page < end) {
    if (mem.shadow_page_table().LoadAddress(static_cast<std::uint32_t>(page)).Access() ==
        memory::PageAccess::kNoAccess) {
      return false;
    }
    page += memory::guest_page_size_4k;
  }
  return true;
}

[[nodiscard]] bool IsGuestRangeReadable(const memory::Memory& mem, std::uint32_t guest_addr,
                                        std::uint32_t size) noexcept {
  if (!mem.IsInitialized() || guest_addr == 0U || size == 0U) {
    return false;
  }
  const std::uint64_t end =
      static_cast<std::uint64_t>(guest_addr) + static_cast<std::uint64_t>(size);
  if (end > 0x100000000ULL || memory::Memory::OverlapsMmioWindow(guest_addr, size)) {
    return false;
  }
  std::uint64_t page = static_cast<std::uint64_t>(guest_addr) & ~0xFFFULL;
  while (page < end) {
    if (!mem.shadow_page_table().LoadAddress(static_cast<std::uint32_t>(page)).IsReadable()) {
      return false;
    }
    page += memory::guest_page_size_4k;
  }
  return true;
}

[[nodiscard]] bool IsGuestRangeWritable(const memory::Memory& mem, std::uint32_t guest_addr,
                                        std::uint32_t size) noexcept {
  if (!mem.IsInitialized() || guest_addr == 0U || size == 0U) {
    return false;
  }
  const std::uint64_t end =
      static_cast<std::uint64_t>(guest_addr) + static_cast<std::uint64_t>(size);
  if (end > 0x100000000ULL || memory::Memory::OverlapsMmioWindow(guest_addr, size)) {
    return false;
  }
  std::uint64_t page = static_cast<std::uint64_t>(guest_addr) & ~0xFFFULL;
  while (page < end) {
    if (!mem.shadow_page_table().LoadAddress(static_cast<std::uint32_t>(page)).IsWritable()) {
      return false;
    }
    page += memory::guest_page_size_4k;
  }
  return true;
}

[[nodiscard]] std::string ReadGuestUtf16AsNarrow(const memory::Memory& mem,
                                                 std::uint32_t guest_addr,
                                                 std::size_t max_chars = 1024U) {
  if (!mem.IsInitialized() || guest_addr == 0U) {
    return {};
  }
  std::string out;
  for (std::size_t i = 0U; i < max_chars; ++i) {
    const std::uint32_t addr = guest_addr + static_cast<std::uint32_t>(i * 2U);
    if (!IsGuestRangeMapped(mem, addr, 2U)) {
      break;
    }
    const auto cu = mem.Read<std::uint16_t>(addr);
    if (cu == 0U) {
      break;
    }
    out.push_back((cu < 0x100U) ? static_cast<char>(cu & 0xFFU) : '?');
  }
  return out;
}

[[nodiscard]] std::string FormatGuestPrintfFromString(const memory::Memory& mem,
                                                      std::string_view fmt, PrintfArgReader& reader,
                                                      bool is_wide_fmt = false) {
  if (!mem.IsInitialized() || fmt.empty()) {
    return {};
  }

  std::string out;
  out.reserve(fmt.size() + 32U);

  std::size_t pos = 0U;
  while (pos < fmt.size()) {
    if (fmt[pos] != '%') {
      out.push_back(fmt[pos++]);
      continue;
    }
    ++pos;
    if (pos >= fmt.size()) {
      break;
    }
    if (fmt[pos] == '%') {
      out.push_back('%');
      ++pos;
      continue;
    }

    std::string spec = "%";
    while (pos < fmt.size() && (fmt[pos] == '-' || fmt[pos] == '+' || fmt[pos] == ' ' ||
                                fmt[pos] == '#' || fmt[pos] == '0')) {
      spec.push_back(fmt[pos++]);
    }
    if (pos < fmt.size() && fmt[pos] == '*') {
      spec += std::to_string(static_cast<std::int32_t>(reader.NextU32()));
      ++pos;
    } else {
      while (pos < fmt.size() && std::isdigit(static_cast<unsigned char>(fmt[pos])) != 0) {
        spec.push_back(fmt[pos++]);
      }
    }
    if (pos < fmt.size() && fmt[pos] == '.') {
      spec.push_back(fmt[pos++]);
      if (pos < fmt.size() && fmt[pos] == '*') {
        spec += std::to_string(static_cast<std::int32_t>(reader.NextU32()));
        ++pos;
      } else {
        while (pos < fmt.size() && std::isdigit(static_cast<unsigned char>(fmt[pos])) != 0) {
          spec.push_back(fmt[pos++]);
        }
      }
    }

    int long_count = 0;
    bool is_short = false;
    while (pos < fmt.size()) {
      if (fmt[pos] == 'l') {
        ++long_count;
        ++pos;
      } else if (fmt[pos] == 'h') {
        is_short = true;
        ++pos;
      } else if (fmt[pos] == 'I' && (pos + 2U) < fmt.size() && fmt[pos + 1U] == '6' &&
                 fmt[pos + 2U] == '4') {
        long_count = 2;
        pos += 3U;
      } else if (fmt[pos] == 'z') {
        ++pos;
      } else {
        break;
      }
    }
    (void)is_short;

    if (pos >= fmt.size()) {
      break;
    }
    const char conv = fmt[pos++];
    char tmp[128]{};

    switch (conv) {
      case 'd':
      case 'i': {
        if (long_count >= 2) {
          spec += "lld";
          const auto val = static_cast<long long>(reader.NextU64());
          std::snprintf(tmp, sizeof(tmp), spec.c_str(), val);
        } else {
          spec += 'd';
          const auto val = static_cast<int>(static_cast<std::int32_t>(reader.NextU32()));
          std::snprintf(tmp, sizeof(tmp), spec.c_str(), val);
        }
        out += tmp;
        break;
      }
      case 'u':
      case 'x':
      case 'X':
      case 'o': {
        if (long_count >= 2) {
          spec += "ll";
          spec.push_back(conv);
          const auto val = static_cast<unsigned long long>(reader.NextU64());
          std::snprintf(tmp, sizeof(tmp), spec.c_str(), val);
        } else {
          spec.push_back(conv);
          const auto val = static_cast<unsigned int>(reader.NextU32());
          std::snprintf(tmp, sizeof(tmp), spec.c_str(), val);
        }
        out += tmp;
        break;
      }
      case 'p': {
        const std::uint32_t ptr_val = reader.NextU32();
        std::snprintf(tmp, sizeof(tmp), "%08X", ptr_val);
        out += tmp;
        break;
      }
      case 'c': {
        const auto ch = static_cast<char>(reader.NextU32() & 0xFFU);
        out.push_back(ch);
        break;
      }
      case 's':
      case 'S': {
        const std::uint32_t str_ptr = reader.NextU32();
        const bool read_wide =
            (conv == 's') ? (is_wide_fmt ? !is_short : (long_count >= 1)) : (!is_wide_fmt);
        std::string s = "(null)";
        if (str_ptr != 0U) {
          s = read_wide ? ReadGuestUtf16AsNarrow(mem, str_ptr, 1024U)
                        : ReadGuestString(mem, str_ptr, 1024U);
        }
        spec.push_back('s');
        const int needed = std::snprintf(nullptr, 0U, spec.c_str(), s.c_str());
        if (needed > 0) {
          std::string piece(static_cast<std::size_t>(needed) + 1U, '\0');
          std::snprintf(piece.data(), piece.size(), spec.c_str(), s.c_str());
          piece.resize(static_cast<std::size_t>(needed));
          out += piece;
        }
        break;
      }
      case 'f':
      case 'F':
      case 'e':
      case 'E':
      case 'g':
      case 'G': {
        spec.push_back(conv);
        const double val = reader.NextF64();
        std::snprintf(tmp, sizeof(tmp), spec.c_str(), val);
        out += tmp;
        break;
      }
      default:
        out.push_back('%');
        out.push_back(conv);
        break;
    }
  }

  return out;
}

[[nodiscard]] std::string FormatGuestPrintfInternal(const memory::Memory& mem,
                                                    std::uint32_t fmt_guest_ptr,
                                                    PrintfArgReader& reader) {
  if (!mem.IsInitialized() || fmt_guest_ptr == 0U) {
    return {};
  }
  const std::string fmt = ReadGuestString(mem, fmt_guest_ptr, 2048U);
  return FormatGuestPrintfFromString(mem, fmt, reader, /*is_wide_fmt=*/false);
}

// ============================================================================
// Clean-Room FIPS 180-4 SHA-1 Operating Directly on GuestXeCryptShaState
// ============================================================================

void Sha1Transform(std::uint32_t state[5], const std::uint8_t block[64]) noexcept {
  std::uint32_t w[80]{};
  for (std::size_t i = 0U; i < 16U; ++i) {
    w[i] = base::LoadBigEndian<std::uint32_t>(block + (i * 4U));
  }
  for (std::size_t i = 16U; i < 80U; ++i) {
    w[i] = std::rotl(w[i - 3U] ^ w[i - 8U] ^ w[i - 14U] ^ w[i - 16U], 1);
  }

  std::uint32_t a = state[0];
  std::uint32_t b = state[1];
  std::uint32_t c = state[2];
  std::uint32_t d = state[3];
  std::uint32_t e = state[4];

  for (std::size_t i = 0U; i < 80U; ++i) {
    std::uint32_t f = 0U;
    std::uint32_t k = 0U;
    if (i < 20U) {
      f = (b & c) | ((~b) & d);
      k = 0x5A827999U;
    } else if (i < 40U) {
      f = b ^ c ^ d;
      k = 0x6ED9EBA1U;
    } else if (i < 60U) {
      f = (b & c) | (b & d) | (c & d);
      k = 0x8F1BBCDCU;
    } else {
      f = b ^ c ^ d;
      k = 0xCA62C1D6U;
    }
    const std::uint32_t temp = std::rotl(a, 5) + f + e + k + w[i];
    e = d;
    d = c;
    c = std::rotl(b, 30);
    b = a;
    a = temp;
  }

  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
  state[4] += e;
}

void Sha1InitGuest(GuestXeCryptShaState& s) noexcept {
  s.count = 0U;
  s.state[0] = 0x67452301U;
  s.state[1] = 0xEFCDAB89U;
  s.state[2] = 0x98BADCFEU;
  s.state[3] = 0x10325476U;
  s.state[4] = 0xC3D2E1F0U;
  std::memset(s.buffer, 0, sizeof(s.buffer));
}

void Sha1UpdateGuest(GuestXeCryptShaState& s, const std::uint8_t* data, std::size_t len) noexcept {
  if (len == 0U || data == nullptr) {
    return;
  }
  std::uint32_t h[5]{
      s.state[0].Value(), s.state[1].Value(), s.state[2].Value(),
      s.state[3].Value(), s.state[4].Value(),
  };

  const std::uint32_t prev_count = s.count.Value();
  std::size_t buf_used = prev_count & 63U;
  s.count = prev_count + static_cast<std::uint32_t>(len);

  std::size_t offset = 0U;
  if (buf_used > 0U) {
    const std::size_t fill = std::min<std::size_t>(64U - buf_used, len);
    std::memcpy(s.buffer + buf_used, data, fill);
    buf_used += fill;
    offset += fill;
    if (buf_used == 64U) {
      Sha1Transform(h, s.buffer);
      buf_used = 0U;
    }
  }

  while ((len - offset) >= 64U) {
    Sha1Transform(h, data + offset);
    offset += 64U;
  }

  if (offset < len) {
    std::memcpy(s.buffer, data + offset, len - offset);
  }

  for (std::size_t i = 0U; i < 5U; ++i) {
    s.state[i] = h[i];
  }
}

void Sha1FinalGuest(GuestXeCryptShaState& s, std::uint8_t out_digest[20]) noexcept {
  std::uint32_t h[5]{
      s.state[0].Value(), s.state[1].Value(), s.state[2].Value(),
      s.state[3].Value(), s.state[4].Value(),
  };

  const std::uint32_t total_bytes = s.count.Value();
  const std::uint64_t total_bits = static_cast<std::uint64_t>(total_bytes) * 8ULL;
  std::size_t buf_used = total_bytes & 63U;

  s.buffer[buf_used++] = 0x80U;
  if (buf_used > 56U) {
    std::memset(s.buffer + buf_used, 0, 64U - buf_used);
    Sha1Transform(h, s.buffer);
    buf_used = 0U;
  }
  std::memset(s.buffer + buf_used, 0, 56U - buf_used);
  base::StoreBigEndian<std::uint64_t>(s.buffer + 56U, total_bits);
  Sha1Transform(h, s.buffer);

  for (std::size_t i = 0U; i < 5U; ++i) {
    base::StoreBigEndian<std::uint32_t>(out_digest + (i * 4U), h[i]);
    s.state[i] = h[i];
  }
}

// ============================================================================
// Clean-Room RFC 1321 MD5 Operating Directly on GuestXeCryptMd5State
// ============================================================================

constexpr std::array<std::uint32_t, 64> k_md5_k = {
    0xD76AA478U, 0xE8C7B756U, 0x242070DBU, 0xC1BDCEEEU, 0xF57C0FAFU, 0x4787C62AU, 0xA8304613U,
    0xFD469501U, 0x698098D8U, 0x8B44F7AFU, 0xFFFF5BB1U, 0x895CD7BEU, 0x6B901122U, 0xFD987193U,
    0xA679438EU, 0x49B40821U, 0xF61E2562U, 0xC040B340U, 0x265E5A51U, 0xE9B6C7AAU, 0xD62F105DU,
    0x02441453U, 0xD8A1E681U, 0xE7D3FBC8U, 0x21E1CDE6U, 0xC33707D6U, 0xF4D50D87U, 0x455A14EDU,
    0xA9E3E905U, 0xFCEFA3F8U, 0x676F02D9U, 0x8D2A4C8AU, 0xFFFA3942U, 0x8771F681U, 0x6D9D6122U,
    0xFDE5380CU, 0xA4BEEA44U, 0x4BDECFA9U, 0xF6BB4B60U, 0xBEBFBC70U, 0x289B7EC6U, 0xEAA127FAU,
    0xD4EF3085U, 0x04881D05U, 0xD9D4D039U, 0xE6DB99E5U, 0x1FA27CF8U, 0xC4AC5665U, 0xF4292244U,
    0x432AFF97U, 0xAB9423A7U, 0xFC93A039U, 0x655B59C3U, 0x8F0CCC92U, 0xFFEFF47DU, 0x85845DD1U,
    0x6FA87E4FU, 0xFE2CE6E0U, 0xA3014314U, 0x4E0811A1U, 0xF7537E82U, 0xBD3AF235U, 0x2AD7D2BBU,
    0xEB86D391U,
};

constexpr std::array<int, 64> k_md5_s = {
    7,  12, 17, 22, 7,  12, 17, 22, 7,  12, 17, 22, 7,  12, 17, 22, 5,  9,  14, 20, 5,  9,
    14, 20, 5,  9,  14, 20, 5,  9,  14, 20, 4,  11, 16, 23, 4,  11, 16, 23, 4,  11, 16, 23,
    4,  11, 16, 23, 6,  10, 15, 21, 6,  10, 15, 21, 6,  10, 15, 21, 6,  10, 15, 21,
};

void Md5Transform(std::uint32_t state[4], const std::uint8_t block[64]) noexcept {
  std::uint32_t m[16]{};
  for (std::size_t i = 0U; i < 16U; ++i) {
    m[i] = base::LoadLittleEndian<std::uint32_t>(block + (i * 4U));
  }

  std::uint32_t a = state[0];
  std::uint32_t b = state[1];
  std::uint32_t c = state[2];
  std::uint32_t d = state[3];

  for (std::size_t i = 0U; i < 64U; ++i) {
    std::uint32_t f = 0U;
    std::size_t g = 0U;
    if (i < 16U) {
      f = (b & c) | ((~b) & d);
      g = i;
    } else if (i < 32U) {
      f = (d & b) | ((~d) & c);
      g = ((5U * i) + 1U) & 15U;
    } else if (i < 48U) {
      f = b ^ c ^ d;
      g = ((3U * i) + 5U) & 15U;
    } else {
      f = c ^ (b | (~d));
      g = (7U * i) & 15U;
    }
    const std::uint32_t next_d = d;
    d = c;
    c = b;
    b = b + std::rotl(a + f + k_md5_k[i] + m[g], k_md5_s[i]);
    a = next_d;
  }

  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
}

void Md5InitGuest(GuestXeCryptMd5State& s) noexcept {
  s.count = 0U;
  s.state[0] = 0x67452301U;
  s.state[1] = 0xEFCDAB89U;
  s.state[2] = 0x98BADCFEU;
  s.state[3] = 0x10325476U;
  std::memset(s.buffer, 0, sizeof(s.buffer));
}

void Md5UpdateGuest(GuestXeCryptMd5State& s, const std::uint8_t* data, std::size_t len) noexcept {
  if (len == 0U || data == nullptr) {
    return;
  }
  std::uint32_t h[4]{
      s.state[0].Value(),
      s.state[1].Value(),
      s.state[2].Value(),
      s.state[3].Value(),
  };

  const std::uint32_t prev_count = s.count.Value();
  std::size_t buf_used = prev_count & 63U;
  s.count = prev_count + static_cast<std::uint32_t>(len);

  std::size_t offset = 0U;
  if (buf_used > 0U) {
    const std::size_t fill = std::min<std::size_t>(64U - buf_used, len);
    std::memcpy(s.buffer + buf_used, data, fill);
    buf_used += fill;
    offset += fill;
    if (buf_used == 64U) {
      Md5Transform(h, s.buffer);
      buf_used = 0U;
    }
  }

  while ((len - offset) >= 64U) {
    Md5Transform(h, data + offset);
    offset += 64U;
  }

  if (offset < len) {
    std::memcpy(s.buffer, data + offset, len - offset);
  }

  for (std::size_t i = 0U; i < 4U; ++i) {
    s.state[i] = h[i];
  }
}

void Md5FinalGuest(GuestXeCryptMd5State& s, std::uint8_t out_digest[16]) noexcept {
  std::uint32_t h[4]{
      s.state[0].Value(),
      s.state[1].Value(),
      s.state[2].Value(),
      s.state[3].Value(),
  };

  const std::uint32_t total_bytes = s.count.Value();
  const std::uint64_t total_bits = static_cast<std::uint64_t>(total_bytes) * 8ULL;
  std::size_t buf_used = total_bytes & 63U;

  s.buffer[buf_used++] = 0x80U;
  if (buf_used > 56U) {
    std::memset(s.buffer + buf_used, 0, 64U - buf_used);
    Md5Transform(h, s.buffer);
    buf_used = 0U;
  }
  std::memset(s.buffer + buf_used, 0, 56U - buf_used);
  base::StoreLittleEndian<std::uint64_t>(s.buffer + 56U, total_bits);
  Md5Transform(h, s.buffer);

  for (std::size_t i = 0U; i < 4U; ++i) {
    base::StoreLittleEndian<std::uint32_t>(out_digest + (i * 4U), h[i]);
    s.state[i] = h[i];
  }
}

// ============================================================================
// Clean-Room FIPS 180-4 SHA-256 Operating Directly on GuestXeCryptSha256State
// ============================================================================

constexpr std::array<std::uint32_t, 64> k_sha256_k = {
    0x428A2F98U, 0x71374491U, 0xB5C0FBCFU, 0xE9B5DBA5U, 0x3956C25BU, 0x59F111F1U, 0x923F82A4U,
    0xAB1C5ED5U, 0xD807AA98U, 0x12835B01U, 0x243185BEU, 0x550C7DC3U, 0x72BE5D74U, 0x80DEB1FEU,
    0x9BDC06A7U, 0xC19BF174U, 0xE49B69C1U, 0xEFBE4786U, 0x0FC19DC6U, 0x240CA1CCU, 0x2DE92C6FU,
    0x4A7484AAU, 0x5CB0A9DCU, 0x76F988DAU, 0x983E5152U, 0xA831C66DU, 0xB00327C8U, 0xBF597FC7U,
    0xC6E00BF3U, 0xD5A79147U, 0x06CA6351U, 0x14292967U, 0x27B70A85U, 0x2E1B2138U, 0x4D2C6DFCU,
    0x53380D13U, 0x650A7354U, 0x766A0ABBU, 0x81C2C92EU, 0x92722C85U, 0xA2BFE8A1U, 0xA81A664BU,
    0xC24B8B70U, 0xC76C51A3U, 0xD192E819U, 0xD6990624U, 0xF40E3585U, 0x106AA070U, 0x19A4C116U,
    0x1E376C08U, 0x2748774CU, 0x34B0BCB5U, 0x391C0CB3U, 0x4ED8AA4AU, 0x5B9CCA4FU, 0x682E6FF3U,
    0x748F82EEU, 0x78A5636FU, 0x84C87814U, 0x8CC70208U, 0x90BEFFFAU, 0xA4506CEBU, 0xBEF9A3F7U,
    0xC67178F2U,
};

void Sha256Transform(std::uint32_t state[8], const std::uint8_t block[64]) noexcept {
  std::uint32_t w[64]{};
  for (std::size_t i = 0U; i < 16U; ++i) {
    w[i] = base::LoadBigEndian<std::uint32_t>(block + (i * 4U));
  }
  for (std::size_t i = 16U; i < 64U; ++i) {
    const std::uint32_t s0 =
        std::rotr(w[i - 15U], 7) ^ std::rotr(w[i - 15U], 18) ^ (w[i - 15U] >> 3U);
    const std::uint32_t s1 =
        std::rotr(w[i - 2U], 17) ^ std::rotr(w[i - 2U], 19) ^ (w[i - 2U] >> 10U);
    w[i] = w[i - 16U] + s0 + w[i - 7U] + s1;
  }

  std::uint32_t a = state[0];
  std::uint32_t b = state[1];
  std::uint32_t c = state[2];
  std::uint32_t d = state[3];
  std::uint32_t e = state[4];
  std::uint32_t f = state[5];
  std::uint32_t g = state[6];
  std::uint32_t h = state[7];

  for (std::size_t i = 0U; i < 64U; ++i) {
    const std::uint32_t s1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
    const std::uint32_t ch = (e & f) ^ ((~e) & g);
    const std::uint32_t temp1 = h + s1 + ch + k_sha256_k[i] + w[i];
    const std::uint32_t s0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
    const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    const std::uint32_t temp2 = s0 + maj;

    h = g;
    g = f;
    f = e;
    e = d + temp1;
    d = c;
    c = b;
    b = a;
    a = temp1 + temp2;
  }

  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
  state[4] += e;
  state[5] += f;
  state[6] += g;
  state[7] += h;
}

void Sha256InitGuest(GuestXeCryptSha256State& s) noexcept {
  s.count = 0U;
  s.state[0] = 0x6A09E667U;
  s.state[1] = 0xBB67AE85U;
  s.state[2] = 0x3C6EF372U;
  s.state[3] = 0xA54FF53AU;
  s.state[4] = 0x510E527FU;
  s.state[5] = 0x9B05688CU;
  s.state[6] = 0x1F83D9ABU;
  s.state[7] = 0x5BE0CD19U;
  std::memset(s.buffer, 0, sizeof(s.buffer));
}

void Sha256UpdateGuest(GuestXeCryptSha256State& s, const std::uint8_t* data,
                       std::size_t len) noexcept {
  if (len == 0U || data == nullptr) {
    return;
  }
  std::uint32_t h[8]{};
  for (std::size_t i = 0U; i < 8U; ++i) {
    h[i] = s.state[i].Value();
  }

  const std::uint32_t prev_count = s.count.Value();
  std::size_t buf_used = prev_count & 63U;
  s.count = prev_count + static_cast<std::uint32_t>(len);

  std::size_t offset = 0U;
  if (buf_used > 0U) {
    const std::size_t fill = std::min<std::size_t>(64U - buf_used, len);
    std::memcpy(s.buffer + buf_used, data, fill);
    buf_used += fill;
    offset += fill;
    if (buf_used == 64U) {
      Sha256Transform(h, s.buffer);
      buf_used = 0U;
    }
  }

  while ((len - offset) >= 64U) {
    Sha256Transform(h, data + offset);
    offset += 64U;
  }

  if (offset < len) {
    std::memcpy(s.buffer, data + offset, len - offset);
  }

  for (std::size_t i = 0U; i < 8U; ++i) {
    s.state[i] = h[i];
  }
}

void Sha256FinalGuest(GuestXeCryptSha256State& s, std::uint8_t out_digest[32]) noexcept {
  std::uint32_t h[8]{};
  for (std::size_t i = 0U; i < 8U; ++i) {
    h[i] = s.state[i].Value();
  }

  const std::uint32_t total_bytes = s.count.Value();
  const std::uint64_t total_bits = static_cast<std::uint64_t>(total_bytes) * 8ULL;
  std::size_t buf_used = total_bytes & 63U;

  s.buffer[buf_used++] = 0x80U;
  if (buf_used > 56U) {
    std::memset(s.buffer + buf_used, 0, 64U - buf_used);
    Sha256Transform(h, s.buffer);
    buf_used = 0U;
  }
  std::memset(s.buffer + buf_used, 0, 56U - buf_used);
  base::StoreBigEndian<std::uint64_t>(s.buffer + 56U, total_bits);
  Sha256Transform(h, s.buffer);

  for (std::size_t i = 0U; i < 8U; ++i) {
    base::StoreBigEndian<std::uint32_t>(out_digest + (i * 4U), h[i]);
    s.state[i] = h[i];
  }
}

// ============================================================================
// Clean-Room FIPS 180-4 SHA-384 & SHA-512 on GuestXeCryptSha512State
// ============================================================================

constexpr std::array<std::uint64_t, 80> k_sha512_k = {
    0x428A2F98D728AE22ULL, 0x7137449123EF65CDULL, 0xB5C0FBCFEC4D3B2FULL, 0xE9B5DBA58189DBBCULL,
    0x3956C25BF348B538ULL, 0x59F111F1B605D019ULL, 0x923F82A4AF194F9BULL, 0xAB1C5ED5DA6D8118ULL,
    0xD807AA98A3030242ULL, 0x12835B0145706FBEULL, 0x243185BE4EE4B28CULL, 0x550C7DC3D5FFB4E2ULL,
    0x72BE5D74F27B896FULL, 0x80DEB1FE3B1696B1ULL, 0x9BDC06A725C71235ULL, 0xC19BF174CF692694ULL,
    0xE49B69C19EF14AD2ULL, 0xEFBE4786384F25E3ULL, 0x0FC19DC68B8CD5B5ULL, 0x240CA1CC77AC9C65ULL,
    0x2DE92C6F592B0275ULL, 0x4A7484AA6EA6E483ULL, 0x5CB0A9DCBD41FBD4ULL, 0x76F988DA831153B5ULL,
    0x983E5152EE66DFABULL, 0xA831C66D2DB43210ULL, 0xB00327C898FB213FULL, 0xBF597FC7BEEF0EE4ULL,
    0xC6E00BF33DA88FC2ULL, 0xD5A79147930AA725ULL, 0x06CA6351E003826FULL, 0x142929670A0E6E70ULL,
    0x27B70A8546D22FFCULL, 0x2E1B21385C26C926ULL, 0x4D2C6DFC5AC42AEDULL, 0x53380D139D95B3DFULL,
    0x650A73548BAF63DEULL, 0x766A0ABB3C77B2A8ULL, 0x81C2C92E47EDAEE6ULL, 0x92722C851482353BULL,
    0xA2BFE8A14CF10364ULL, 0xA81A664BBC423001ULL, 0xC24B8B70D0F89791ULL, 0xC76C51A30654BE30ULL,
    0xD192E819D6EF5218ULL, 0xD69906245565A910ULL, 0xF40E35855771202AULL, 0x106AA07032BBD1B8ULL,
    0x19A4C116B8D2D0C8ULL, 0x1E376C085141AB53ULL, 0x2748774CDF8EEB99ULL, 0x34B0BCB5E19B48A8ULL,
    0x391C0CB3C5C95A63ULL, 0x4ED8AA4AE3418ACBULL, 0x5B9CCA4F7763E373ULL, 0x682E6FF3D6B2B8A3ULL,
    0x748F82EE5DEFB2FCULL, 0x78A5636F43172F60ULL, 0x84C87814A1F0AB72ULL, 0x8CC702081A6439ECULL,
    0x90BEFFFA23631E28ULL, 0xA4506CEBDE82BDE9ULL, 0xBEF9A3F7B2C67915ULL, 0xC67178F2E372532BULL,
    0xCA273ECEEA26619CULL, 0xD186B8C721C0C207ULL, 0xEADA7DD6CDE0EB1EULL, 0xF57D4F7FEE6ED178ULL,
    0x06F067AA72176FBAULL, 0x0A637DC5A2C898A6ULL, 0x113F9804BEF90DAEULL, 0x1B710B35131C471BULL,
    0x28DB77F523047D84ULL, 0x32CAAB7B40C72493ULL, 0x3C9EBE0A15C9BEBCULL, 0x431D67C49C100D4CULL,
    0x4CC5D4BECB3E42B6ULL, 0x597F299CFC657E2AULL, 0x5FCB6FAB3AD6FAECULL, 0x6C44198C4A475817ULL,
};

void Sha512Transform(std::uint64_t state[8], const std::uint8_t block[128]) noexcept {
  std::uint64_t w[80]{};
  for (std::size_t i = 0U; i < 16U; ++i) {
    w[i] = base::LoadBigEndian<std::uint64_t>(block + (i * 8U));
  }
  for (std::size_t i = 16U; i < 80U; ++i) {
    const std::uint64_t s0 =
        std::rotr(w[i - 15U], 1) ^ std::rotr(w[i - 15U], 8) ^ (w[i - 15U] >> 7U);
    const std::uint64_t s1 =
        std::rotr(w[i - 2U], 19) ^ std::rotr(w[i - 2U], 61) ^ (w[i - 2U] >> 6U);
    w[i] = w[i - 16U] + s0 + w[i - 7U] + s1;
  }

  std::uint64_t a = state[0];
  std::uint64_t b = state[1];
  std::uint64_t c = state[2];
  std::uint64_t d = state[3];
  std::uint64_t e = state[4];
  std::uint64_t f = state[5];
  std::uint64_t g = state[6];
  std::uint64_t h = state[7];

  for (std::size_t i = 0U; i < 80U; ++i) {
    const std::uint64_t s1 = std::rotr(e, 14) ^ std::rotr(e, 18) ^ std::rotr(e, 41);
    const std::uint64_t ch = (e & f) ^ ((~e) & g);
    const std::uint64_t temp1 = h + s1 + ch + k_sha512_k[i] + w[i];
    const std::uint64_t s0 = std::rotr(a, 28) ^ std::rotr(a, 34) ^ std::rotr(a, 39);
    const std::uint64_t maj = (a & b) ^ (a & c) ^ (b & c);
    const std::uint64_t temp2 = s0 + maj;

    h = g;
    g = f;
    f = e;
    e = d + temp1;
    d = c;
    c = b;
    b = a;
    a = temp1 + temp2;
  }

  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
  state[4] += e;
  state[5] += f;
  state[6] += g;
  state[7] += h;
}

void Sha384InitGuest(GuestXeCryptSha512State& s) noexcept {
  s.count = 0ULL;
  s.state[0] = 0xCBBB9D5DC1059ED8ULL;
  s.state[1] = 0x629A292A367CD507ULL;
  s.state[2] = 0x9159015A3070DD17ULL;
  s.state[3] = 0x152FECD8F70E5939ULL;
  s.state[4] = 0x67332667FFC00B31ULL;
  s.state[5] = 0x8EB44A8768581511ULL;
  s.state[6] = 0xDB0C2E0D64F98FA7ULL;
  s.state[7] = 0x47B5481DBEFA4FA4ULL;
  std::memset(s.buffer, 0, sizeof(s.buffer));
}

void Sha512InitGuest(GuestXeCryptSha512State& s) noexcept {
  s.count = 0ULL;
  s.state[0] = 0x6A09E667F3BCC908ULL;
  s.state[1] = 0xBB67AE8584CAA73BULL;
  s.state[2] = 0x3C6EF372FE94F82BULL;
  s.state[3] = 0xA54FF53A5F1D36F1ULL;
  s.state[4] = 0x510E527FADE682D1ULL;
  s.state[5] = 0x9B05688C2B3E6C1FULL;
  s.state[6] = 0x1F83D9ABFB41BD6BULL;
  s.state[7] = 0x5BE0CD19137E2179ULL;
  std::memset(s.buffer, 0, sizeof(s.buffer));
}

void Sha512UpdateGuest(GuestXeCryptSha512State& s, const std::uint8_t* data,
                       std::size_t len) noexcept {
  if (len == 0U || data == nullptr) {
    return;
  }
  std::uint64_t h[8]{};
  for (std::size_t i = 0U; i < 8U; ++i) {
    h[i] = s.state[i].Value();
  }

  const std::uint64_t prev_count = s.count.Value();
  auto buf_used = static_cast<std::size_t>(prev_count & 127ULL);
  s.count = prev_count + static_cast<std::uint64_t>(len);

  std::size_t offset = 0U;
  if (buf_used > 0U) {
    const std::size_t fill = std::min<std::size_t>(128U - buf_used, len);
    std::memcpy(s.buffer + buf_used, data, fill);
    buf_used += fill;
    offset += fill;
    if (buf_used == 128U) {
      Sha512Transform(h, s.buffer);
      buf_used = 0U;
    }
  }

  while ((len - offset) >= 128U) {
    Sha512Transform(h, data + offset);
    offset += 128U;
  }

  if (offset < len) {
    std::memcpy(s.buffer, data + offset, len - offset);
  }

  for (std::size_t i = 0U; i < 8U; ++i) {
    s.state[i] = h[i];
  }
}

void Sha512FinalGuest(GuestXeCryptSha512State& s, std::uint8_t* out_digest,
                      std::size_t digest_words) noexcept {
  std::uint64_t h[8]{};
  for (std::size_t i = 0U; i < 8U; ++i) {
    h[i] = s.state[i].Value();
  }

  const std::uint64_t total_bytes = s.count.Value();
  const std::uint64_t total_bits_hi = total_bytes >> 61U;
  const std::uint64_t total_bits_lo = total_bytes << 3U;
  auto buf_used = static_cast<std::size_t>(total_bytes & 127ULL);

  s.buffer[buf_used++] = 0x80U;
  if (buf_used > 112U) {
    std::memset(s.buffer + buf_used, 0, 128U - buf_used);
    Sha512Transform(h, s.buffer);
    buf_used = 0U;
  }
  std::memset(s.buffer + buf_used, 0, 112U - buf_used);
  base::StoreBigEndian<std::uint64_t>(s.buffer + 112U, total_bits_hi);
  base::StoreBigEndian<std::uint64_t>(s.buffer + 120U, total_bits_lo);
  Sha512Transform(h, s.buffer);

  for (std::size_t i = 0U; i < 8U; ++i) {
    s.state[i] = h[i];
  }
  for (std::size_t i = 0U; i < digest_words; ++i) {
    base::StoreBigEndian<std::uint64_t>(out_digest + (i * 8U), h[i]);
  }
}

// ============================================================================
// Proleptic Gregorian Calendar <-> Windows FILETIME (Epoch 1601-01-01 UTC)
// ============================================================================

inline constexpr std::int64_t ticks_per_ms = 10'000LL;
inline constexpr std::int64_t ticks_per_sec = 10'000'000LL;
inline constexpr std::int64_t ticks_per_day = 86'400LL * ticks_per_sec;
inline constexpr std::int64_t days_1601_to_1970 = 134'774LL;

// Howard Hinnant's branch-free days_from_civil (days since 1970-01-01).
[[nodiscard]] constexpr std::int64_t DaysFromCivil(std::int64_t y, std::uint32_t m,
                                                   std::uint32_t d) noexcept {
  y -= (m <= 2U) ? 1LL : 0LL;
  const std::int64_t era = ((y >= 0) ? y : (y - 399)) / 400;
  const auto yoe = static_cast<std::uint32_t>(y - (era * 400));
  const std::uint32_t doy = (((153U * (m + ((m > 2U) ? -3U : 9U))) + 2U) / 5U) + d - 1U;
  const std::uint32_t doe = (yoe * 365U) + (yoe / 4U) - (yoe / 100U) + doy;
  return (era * 146097LL) + static_cast<std::int64_t>(doe) - 719468LL;
}

void CivilFromDays(std::int64_t z, std::int32_t* out_y, std::uint32_t* out_m,
                   std::uint32_t* out_d) noexcept {
  z += 719468LL;
  const std::int64_t era = ((z >= 0) ? z : (z - 146096)) / 146097;
  const auto doe = static_cast<std::uint32_t>(z - (era * 146097));
  const std::uint32_t yoe = (doe - (doe / 1460U) + (doe / 36524U) - (doe / 146096U)) / 365U;
  std::int64_t y = static_cast<std::int64_t>(yoe) + (era * 400LL);
  const std::uint32_t doy = doe - ((365U * yoe) + (yoe / 4U) - (yoe / 100U));
  const std::uint32_t mp = ((5U * doy) + 2U) / 153U;
  const std::uint32_t d = doy - (((153U * mp) + 2U) / 5U) + 1U;
  const std::uint32_t m = mp + ((mp < 10U) ? 3U : -9U);
  y += (m <= 2U) ? 1LL : 0LL;
  *out_y = static_cast<std::int32_t>(y);
  *out_m = m;
  *out_d = d;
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

[[nodiscard]] std::uint32_t MakeXConfigKey(std::uint16_t category, std::uint16_t setting) noexcept {
  return (static_cast<std::uint32_t>(category) << 16U) | static_cast<std::uint32_t>(setting);
}

[[nodiscard]] XexModule* ResolveModuleByHandle(KernelState& ks, std::uint32_t module_handle) {
  if (module_handle == 0U) {
    return ks.executable_module();
  }
  const auto state = GetXboxkrnlState(ks);
  if (module_handle == state->vars.xex_executable_module_handle) {
    return ks.executable_module();
  }
  if (state->vars.xex_executable_module_handle != 0U && ks.memory() != nullptr &&
      ks.memory()->IsInitialized()) {
    const auto ldr_ptr = ks.memory()->Read<std::uint32_t>(state->vars.xex_executable_module_handle);
    if (ldr_ptr != 0U && module_handle == ldr_ptr) {
      return ks.executable_module();
    }
  }
  if (XexModule* exe = ks.executable_module();
      exe != nullptr &&
      (module_handle == exe->base_address() ||
       (exe->xex_header_guest_addr() != 0U && module_handle == exe->xex_header_guest_addr()) ||
       (exe->ldr_entry_guest_addr() != 0U && module_handle == exe->ldr_entry_guest_addr()))) {
    return exe;
  }

  std::string mod_name;
  {
    std::scoped_lock lock(state->misc_mutex);
    if (const auto it = state->module_handle_to_name.find(module_handle);
        it != state->module_handle_to_name.end()) {
      mod_name = it->second;
    }
  }
  if (!mod_name.empty()) {
    return ks.module_manager().FindModule(mod_name);
  }
  for (XexModule* mod : ks.module_manager().SnapshotModules()) {
    if (mod != nullptr &&
        (mod->base_address() == module_handle ||
         (mod->xex_header_guest_addr() != 0U && mod->xex_header_guest_addr() == module_handle) ||
         (mod->ldr_entry_guest_addr() != 0U && mod->ldr_entry_guest_addr() == module_handle))) {
      return mod;
    }
  }
  return nullptr;
}

// Reads an optional header field directly from a mapped guest XEX2 header ("XEX2" magic at
// `header_base`). Follows authentic retail Xbox 360 RtlImageXexHeaderField semantics:
//   - (key & 0xFF) == 0x00: returns inline 32-bit value `opt.value`
//   - (key & 0xFF) == 0x01: returns guest VA of the 4-byte BE inline value (`header_base + 24 + i*8
//   + 4`)
//   - (key & 0xFF) >= 0x02: returns guest VA `header_base + opt.value` (bounds-checked)
[[nodiscard]] std::optional<std::uint32_t> ReadMappedXexHeaderField(const memory::Memory& mem,
                                                                    std::uint32_t header_base,
                                                                    std::uint32_t field_key) {
  if (header_base == 0U || !IsGuestRangeMapped(mem, header_base, sizeof(Xex2RawHeader))) {
    return std::nullopt;
  }
  if (mem.Read<std::uint32_t>(header_base) != kXex2Magic) {
    return std::nullopt;
  }
  const auto pe_data_offset = mem.Read<std::uint32_t>(header_base + 8U);
  const auto opt_count = mem.Read<std::uint32_t>(header_base + 20U);
  if (opt_count > 1024U) {
    return 0U;
  }
  const std::uint32_t table_bytes = opt_count * 8U;
  if (!IsGuestRangeMapped(mem, header_base + 24U, table_bytes)) {
    return 0U;
  }

  for (std::uint32_t i = 0U; i < opt_count; ++i) {
    const std::uint32_t entry_va = header_base + 24U + (i * 8U);
    const auto key = mem.Read<std::uint32_t>(entry_va);
    if (key != field_key) {
      continue;
    }
    const auto value = mem.Read<std::uint32_t>(entry_va + 4U);
    const std::uint32_t size_tag = field_key & 0xFFU;
    if (size_tag == 0U) {
      return value;
    }
    if (size_tag == 1U) {
      return entry_va + 4U;
    }
    if (value == 0U || (pe_data_offset != 0U && value >= pe_data_offset)) {
      return 0U;
    }
    const std::uint32_t field_va = header_base + value;
    if (field_va < header_base || !IsGuestRangeMapped(mem, field_va, 4U)) {
      return 0U;
    }
    return field_va;
  }
  return 0U;
}

// Invokes PE TLS callbacks (`AddressOfCallBacks`) followed by `DllMain(handle, 1, 0)` once for a
// newly loaded executable DLL module (`[S7-KRN-04]`).
void InvokeDllAttachCallbacks(KernelState& ks, XexModule* mod, std::uint32_t handle,
                              std::uint32_t module_flags) {
  constexpr std::uint32_t k_xex_load_flag_dll_no_init = 0x00000040U;
  if (mod == nullptr || mod == ks.executable_module() || mod->is_resource_only() ||
      (module_flags & k_xex_load_flag_dll_no_init) != 0U) {
    return;
  }
  const bool has_entry = (mod->entry_point() != 0U);
  const bool has_tls_callbacks = !mod->tls_callbacks().empty();
  if (!has_entry && !has_tls_callbacks) {
    return;
  }

  bool should_invoke = false;
  {
    const std::shared_ptr<XboxkrnlState> state = GetXboxkrnlState(ks);
    std::scoped_lock lock(state->misc_mutex);
    should_invoke = state->dll_main_initialized_modules.insert(mod).second;
  }
  if (!should_invoke) {
    return;
  }

  XELLO_LOG_INFO(base::LogCategory::kKernel,
                 "XexLoadImage('{}') -> handle=0x{:08X} base=0x{:08X} entry=0x{:08X} tls_cbs={} "
                 "(DLL_PROCESS_ATTACH)",
                 mod->name(), handle, mod->base_address(), mod->entry_point(),
                 mod->tls_callbacks().size());
  XThread* cur = XThread::GetCurrentThread();
  if (cur == nullptr || ks.a64_backend() == nullptr || !ks.a64_backend()->IsInitialized()) {
    return;
  }

  constexpr std::uint64_t k_dll_process_attach = 1ULL;
  // Windows/Xbox 360 PE loader invokes IMAGE_TLS_DIRECTORY32 callbacks before DllMain.
  for (const std::uint32_t cb_va : mod->tls_callbacks()) {
    if (cb_va == 0U || ks.IsTitleTerminationRequested() || ks.IsShuttingDown()) {
      break;
    }
    (void)cur->ExecuteGuestCallback(cb_va, mod->base_address(), k_dll_process_attach, 0ULL);
  }
  if (has_entry && !ks.IsTitleTerminationRequested() && !ks.IsShuttingDown()) {
    const std::uint64_t dll_ok =
        cur->ExecuteGuestCallback(mod->entry_point(), handle, k_dll_process_attach, 0ULL);
    if (dll_ok == 0ULL && !ks.IsTitleTerminationRequested() && !ks.IsShuttingDown()) {
      XELLO_LOG_WARN(base::LogCategory::kKernel,
                     "XexLoadImage('{}'): DllMain(0x{:08X}) returned FALSE", mod->name(),
                     mod->entry_point());
    }
  }
}

void InvokeDllDetachCallbacks(KernelState& ks, XexModule* mod, std::uint32_t handle) {
  if (mod == nullptr || mod == ks.executable_module() || mod->is_resource_only()) {
    return;
  }
  XThread* cur = XThread::GetCurrentThread();
  if (cur == nullptr || ks.a64_backend() == nullptr || !ks.a64_backend()->IsInitialized()) {
    return;
  }

  constexpr std::uint64_t k_dll_process_detach = 0ULL;
  if (mod->entry_point() != 0U && !ks.IsTitleTerminationRequested() && !ks.IsShuttingDown()) {
    (void)cur->ExecuteGuestCallback(mod->entry_point(), handle, k_dll_process_detach, 0ULL);
  }
  // Tear down PE TLS callbacks in reverse registration order after DllMain detaches.
  for (auto it = mod->tls_callbacks().rbegin(); it != mod->tls_callbacks().rend(); ++it) {
    if (*it == 0U || ks.IsTitleTerminationRequested() || ks.IsShuttingDown()) {
      break;
    }
    (void)cur->ExecuteGuestCallback(*it, mod->base_address(), k_dll_process_detach, 0ULL);
  }
}

}  // namespace

std::string FormatGuestPrintf(const memory::Memory& mem, const cpu::ppc::PPCContext& ctx,
                              std::uint32_t fmt_guest_ptr, std::uint32_t first_vararg_index) {
  PrintfArgReader reader{};
  reader.mem = &mem;
  reader.ctx = &ctx;
  reader.next_gp_arg = first_vararg_index;
  reader.next_fp_arg = 0U;
  reader.use_va_list = false;
  return FormatGuestPrintfInternal(mem, fmt_guest_ptr, reader);
}

// ============================================================================
// Modules, XConfig, Notifications, HAL & Debug
// ============================================================================

void XexLoadImage(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t name_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t module_flags = ArgU32(ctx, 1U);
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 3U);

  if (mem == nullptr || !mem->IsInitialized() || name_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  if (out_handle_ptr != 0U && !IsGuestRangeWritable(*mem, out_handle_ptr, sizeof(std::uint32_t))) {
    ReturnStatus(ctx, x_status_access_violation);
    return;
  }

  const std::string name = ReadGuestString(*mem, name_ptr, 512U);
  const std::string norm = ExportResolver::NormalizeLibraryName(name);

  if (norm == "xboxkrnl.exe" || norm == "xam.xex" || norm == "xbdm.xex") {
    std::uint32_t h = hle_module_handle_xboxkrnl;
    if (norm == "xam.xex") {
      h = hle_module_handle_xam;
    } else if (norm == "xbdm.xex") {
      h = hle_module_handle_xbdm;
    }
    if (out_handle_ptr != 0U) {
      mem->Write<std::uint32_t>(out_handle_ptr, h);
    }
    ReturnStatus(ctx, x_status_success);
    return;
  }

  XexModule* mod = ks.module_manager().FindModule(name);
  if (mod == nullptr && ks.vfs() != nullptr) {
    XexKeyRing keys;
    XexLoadResult res{};
    std::string vfs_path = name;
    if (ks.vfs()->ResolvePath(vfs_path) == nullptr) {
      vfs_path = "game:\\" + name;
    }
    mod = ks.module_manager().LoadModuleFromVfs(vfs_path, *ks.vfs(), keys, &res);
    if (mod != nullptr && mod->is_loaded()) {
      (void)ks.module_manager().ResolveImports(*mod, ks.vfs(), &keys);
    }
  }

  if (mod == nullptr || !mod->is_loaded()) {
    ReturnStatus(ctx, x_status_no_such_file);
    return;
  }

  const std::uint32_t handle = EnsureModuleLdrEntry(ks, mod);
  if (out_handle_ptr != 0U) {
    mem->Write<std::uint32_t>(out_handle_ptr, handle);
  }

  InvokeDllAttachCallbacks(ks, mod, handle, module_flags);
  ReturnStatus(ctx, x_status_success);
}

void XexLoadImageFromMemory(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t buf_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t buf_size = ArgU32(ctx, 1U);
  const std::uint32_t name_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t module_flags = ArgU32(ctx, 3U);
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 5U);

  constexpr std::uint32_t k_max_memory_xex_bytes = 128U * 1024U * 1024U;
  if (mem == nullptr || !mem->IsInitialized() || buf_ptr == 0U || buf_size == 0U ||
      buf_size > k_max_memory_xex_bytes) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  if (!IsGuestRangeReadable(*mem, buf_ptr, buf_size) ||
      (out_handle_ptr != 0U &&
       !IsGuestRangeWritable(*mem, out_handle_ptr, sizeof(std::uint32_t)))) {
    ReturnStatus(ctx, x_status_access_violation);
    return;
  }

  std::string name;
  if (name_ptr != 0U && IsGuestRangeReadable(*mem, name_ptr, 1U)) {
    name = ReadGuestString(*mem, name_ptr, 512U);
  }
  if (name.empty()) {
    name = "memory_module.xex";
  }

  XexModule* mod = ks.module_manager().FindModule(name);
  if (mod == nullptr || !mod->is_loaded()) {
    std::vector<std::byte> xex_bytes(buf_size);
    mem->CopyFromGuest(xex_bytes.data(), buf_ptr, buf_size);
    XexKeyRing keys;
    XexLoadResult res{};
    mod = ks.module_manager().LoadModuleFromBuffer(name, xex_bytes, keys, &res);
    if (mod != nullptr && mod->is_loaded()) {
      (void)ks.module_manager().ResolveImports(*mod, ks.vfs(), &keys);
    }
  }

  if (mod == nullptr || !mod->is_loaded()) {
    ReturnStatus(ctx, x_status_invalid_image_format);
    return;
  }

  const std::uint32_t handle = EnsureModuleLdrEntry(ks, mod);
  if (out_handle_ptr != 0U) {
    mem->Write<std::uint32_t>(out_handle_ptr, handle);
  }

  InvokeDllAttachCallbacks(ks, mod, handle, module_flags);
  ReturnStatus(ctx, x_status_success);
}

void XexUnloadImage(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t module_handle = ArgU32(ctx, 0U);
  if (module_handle == 0U || module_handle == hle_module_handle_xboxkrnl ||
      module_handle == hle_module_handle_xam || module_handle == hle_module_handle_xbdm) {
    ReturnStatus(ctx, x_status_success);
    return;
  }

  XexModule* mod = ResolveModuleByHandle(ks, module_handle);
  if (mod != nullptr && mod != ks.executable_module()) {
    bool was_initialized = false;
    {
      const std::shared_ptr<XboxkrnlState> state = GetXboxkrnlState(ks);
      std::scoped_lock lock(state->misc_mutex);
      was_initialized = (state->dll_main_initialized_modules.erase(mod) > 0U);
    }
    if (was_initialized) {
      const std::uint32_t handle = EnsureModuleLdrEntry(ks, mod);
      InvokeDllDetachCallbacks(ks, mod, handle);
    }
  }
  ReturnStatus(ctx, x_status_success);
}

void XexGetModuleHandle(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t name_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 1U);

  if (mem == nullptr || !mem->IsInitialized() || out_handle_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const auto state = GetXboxkrnlState(ks);
  if (name_ptr == 0U) {
    std::uint32_t exe_handle = 0U;
    if (ks.executable_module() != nullptr) {
      exe_handle = EnsureModuleLdrEntry(ks, ks.executable_module());
    }
    if (exe_handle == 0U && state->vars.xex_executable_module_handle != 0U) {
      exe_handle = mem->Read<std::uint32_t>(state->vars.xex_executable_module_handle);
    }
    mem->Write<std::uint32_t>(out_handle_ptr, exe_handle);
    ReturnStatus(ctx, x_status_success);
    return;
  }

  const std::string name = ReadGuestString(*mem, name_ptr, 256U);
  const std::string norm = ExportResolver::NormalizeLibraryName(name);
  if (norm == "xboxkrnl.exe") {
    mem->Write<std::uint32_t>(out_handle_ptr, hle_module_handle_xboxkrnl);
    ReturnStatus(ctx, x_status_success);
    return;
  }
  if (norm == "xam.xex") {
    mem->Write<std::uint32_t>(out_handle_ptr, hle_module_handle_xam);
    ReturnStatus(ctx, x_status_success);
    return;
  }
  if (norm == "xbdm.xex") {
    mem->Write<std::uint32_t>(out_handle_ptr, hle_module_handle_xbdm);
    ReturnStatus(ctx, x_status_success);
    return;
  }

  XexModule* mod = ks.module_manager().FindModule(name);
  if (mod == nullptr && ks.executable_module() != nullptr &&
      ExportResolver::NormalizeLibraryName(ks.executable_module()->name()) == norm) {
    mod = ks.executable_module();
  }
  if (mod == nullptr) {
    mem->Write<std::uint32_t>(out_handle_ptr, 0U);
    ReturnStatus(ctx, x_status_not_found);
    return;
  }

  const std::uint32_t handle = EnsureModuleLdrEntry(ks, mod);
  mem->Write<std::uint32_t>(out_handle_ptr, handle);
  ReturnStatus(ctx, x_status_success);
}

void XexGetProcedureAddress(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t module_handle = ArgU32(ctx, 0U);
  const std::uint32_t ordinal_or_name = ArgU32(ctx, 1U);
  const std::uint32_t out_addr_ptr = ArgGuestAddr(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || out_addr_ptr == 0U ||
      !IsGuestRangeWritable(*mem, out_addr_ptr, sizeof(std::uint32_t))) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  // Authentic Xbox 360 ABI (mirrors Win32 GetProcAddress): values <= 0xFFFF are 16-bit ordinals;
  // values > 0xFFFF (`(arg & 0xFFFF0000U) != 0U`) are guest ANSI export name pointers (used by XNA
  // titles to resolve `HostLoader_CreateInstance` from `game:\HostLoader.dll`).
  const bool lookup_by_name = (ordinal_or_name & 0xFFFF0000U) != 0U;
  std::string export_name;
  if (lookup_by_name) {
    if (!IsGuestRangeReadable(*mem, ordinal_or_name, 1U)) {
      mem->Write<std::uint32_t>(out_addr_ptr, 0U);
      ReturnStatus(ctx, x_status_invalid_parameter);
      return;
    }
    export_name = ReadGuestString(*mem, ordinal_or_name, 256U);
    if (export_name.empty()) {
      mem->Write<std::uint32_t>(out_addr_ptr, 0U);
      ReturnStatus(ctx, x_status_invalid_parameter);
      return;
    }
  }

  std::string_view builtin_lib;
  if (module_handle == hle_module_handle_xboxkrnl) {
    builtin_lib = "xboxkrnl.exe";
  } else if (module_handle == hle_module_handle_xam) {
    builtin_lib = "xam.xex";
  } else if (module_handle == hle_module_handle_xbdm) {
    builtin_lib = "xbdm.xex";
  }

  if (!builtin_lib.empty()) {
    const ExportEntry* exp = lookup_by_name
                                 ? ks.export_resolver().FindExportByName(builtin_lib, export_name)
                                 : ks.export_resolver().FindExport(
                                       builtin_lib, static_cast<std::uint16_t>(ordinal_or_name));
    if (exp == nullptr || exp->guest_address == 0U) {
      mem->Write<std::uint32_t>(out_addr_ptr, 0U);
      ReturnStatus(ctx, x_status_entrypoint_not_found);
      return;
    }
    mem->Write<std::uint32_t>(out_addr_ptr, exp->guest_address);
    ReturnStatus(ctx, x_status_success);
    return;
  }

  XexModule* mod = ResolveModuleByHandle(ks, module_handle);
  if (mod != nullptr) {
    const XexExportEntry* exp =
        lookup_by_name ? mod->FindExportByName(export_name)
                       : mod->FindExportByOrdinal(static_cast<std::uint16_t>(ordinal_or_name));
    if (exp != nullptr && exp->guest_address != 0U) {
      mem->Write<std::uint32_t>(out_addr_ptr, exp->guest_address);
      ReturnStatus(ctx, x_status_success);
      return;
    }
  }

  mem->Write<std::uint32_t>(out_addr_ptr, 0U);
  ReturnStatus(ctx, x_status_entrypoint_not_found);
}

void XexCheckExecutablePrivilege(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t privilege = ArgU32(ctx, 0U);
  if (privilege >= 32U) {
    ReturnBool(ctx, false);
    return;
  }
  const XexModule* exe = ks.executable_module();
  if (exe != nullptr) {
    ReturnBool(ctx, (exe->headers().system_flags & (1U << privilege)) != 0U);
    return;
  }
  ReturnBool(ctx, false);
}

void XexGetModuleSection(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t module_handle = ArgU32(ctx, 0U);
  const std::uint32_t section_name_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_data_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t out_size_ptr = ArgGuestAddr(ctx, 3U);

  if (mem == nullptr || !mem->IsInitialized() || section_name_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::string target_name = ReadGuestString(*mem, section_name_ptr, 64U);
  XexModule* mod = ResolveModuleByHandle(ks, module_handle);
  if (mod == nullptr) {
    ReturnStatus(ctx, x_status_not_found);
    return;
  }

  for (const Xex2ResourceEntry& res : mod->headers().resources) {
    if (EqualsIgnoreCaseAscii(res.name, target_name)) {
      if (out_data_ptr != 0U) {
        mem->Write<std::uint32_t>(out_data_ptr, res.address);
      }
      if (out_size_ptr != 0U) {
        mem->Write<std::uint32_t>(out_size_ptr, res.size);
      }
      ReturnStatus(ctx, x_status_success);
      return;
    }
  }

  for (const PeSectionInfo& sec : mod->sections()) {
    if (EqualsIgnoreCaseAscii(sec.name, target_name)) {
      if (out_data_ptr != 0U) {
        mem->Write<std::uint32_t>(out_data_ptr, sec.guest_address);
      }
      if (out_size_ptr != 0U) {
        mem->Write<std::uint32_t>(out_size_ptr, sec.virtual_size);
      }
      ReturnStatus(ctx, x_status_success);
      return;
    }
  }

  ReturnStatus(ctx, x_status_not_found);
}

void XexPcToFileHeader(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t pc = ArgU32(ctx, 0U);
  const std::uint32_t out_header_ptr = ArgGuestAddr(ctx, 1U);

  std::uint32_t base = 0U;
  if (XexModule* mod = ks.module_manager().FindModuleContainingAddress(pc); mod != nullptr) {
    base = mod->base_address();
  }
  if (base == 0U && ks.executable_module() != nullptr &&
      ks.executable_module()->ContainsGuestAddress(pc)) {
    base = ks.executable_module()->base_address();
  }
  if (out_header_ptr != 0U && mem != nullptr && mem->IsInitialized()) {
    mem->Write<std::uint32_t>(out_header_ptr, base);
  }
  ReturnU32(ctx, base);
}

void ExGetXConfigSetting(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const auto category = static_cast<std::uint16_t>(ArgU32(ctx, 0U) & 0xFFFFU);
  const auto setting = static_cast<std::uint16_t>(ArgU32(ctx, 1U) & 0xFFFFU);
  const std::uint32_t buffer_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t buffer_size = ArgU32(ctx, 3U);
  const std::uint32_t required_size_ptr = ArgGuestAddr(ctx, 4U);

  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const auto state = GetXboxkrnlState(ks);
  std::vector<std::uint8_t> value;
  {
    std::scoped_lock lock(state->misc_mutex);
    const auto it = state->xconfig_settings.find(MakeXConfigKey(category, setting));
    if (it == state->xconfig_settings.end()) {
      ReturnStatus(ctx, x_status_invalid_parameter);
      return;
    }
    value = it->second;
  }

  const auto required_size = static_cast<std::uint16_t>(value.size());
  if (required_size_ptr != 0U) {
    mem->Write<std::uint16_t>(required_size_ptr, required_size);
  }

  if (buffer_size < value.size()) {
    ReturnStatus(ctx, x_status_buffer_too_small);
    return;
  }
  if (buffer_ptr != 0U && !value.empty()) {
    mem->CopyToGuest(buffer_ptr, value.data(), value.size());
  }
  ReturnStatus(ctx, x_status_success);
}

void ExSetXConfigSetting(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const auto category = static_cast<std::uint16_t>(ArgU32(ctx, 0U) & 0xFFFFU);
  const auto setting = static_cast<std::uint16_t>(ArgU32(ctx, 1U) & 0xFFFFU);
  const std::uint32_t buffer_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t buffer_size = ArgU32(ctx, 3U);

  if (mem == nullptr || !mem->IsInitialized() || buffer_ptr == 0U || buffer_size == 0U ||
      buffer_size > 256U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  std::vector<std::uint8_t> value(buffer_size);
  mem->CopyFromGuest(value.data(), buffer_ptr, buffer_size);

  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->misc_mutex);
  state->xconfig_settings[MakeXConfigKey(category, setting)] = std::move(value);
  ReturnStatus(ctx, x_status_success);
}

namespace {

[[nodiscard]] bool IsGuestTitleTerminateCallable(const KernelState& ks, const memory::Memory& mem,
                                                 std::uint32_t addr) noexcept {
  if (addr == 0U || (addr & 3U) != 0U) {
    return false;
  }
  if (ks.hle_dispatcher().IsThunkAddress(addr)) {
    return true;
  }
  if (!IsGuestRangeReadable(mem, addr, sizeof(std::uint32_t))) {
    return false;
  }
  if (mem.shadow_page_table().LoadAddress(addr).IsExecutable()) {
    return true;
  }
  if (ks.module_manager().FindModuleContainingAddress(addr) != nullptr) {
    return true;
  }
  if (const XexModule* exe = ks.executable_module();
      exe != nullptr && exe->ContainsGuestAddress(addr)) {
    return true;
  }
  return false;
}

}  // namespace

void InvokeTitleTerminateNotifications(KernelState& ks) {
  memory::Memory* mem = ks.memory();
  const auto state = GetXboxkrnlState(ks);

  std::vector<TitleTerminateNotificationEntry> callbacks;
  {
    std::scoped_lock lock(state->misc_mutex);
    if (state->title_terminate_invoked || state->title_terminate_notifs.empty()) {
      return;
    }
    state->title_terminate_invoked = true;
    callbacks = std::move(state->title_terminate_notifs);
    state->title_terminate_notifs.clear();
  }

  if (mem == nullptr || !mem->IsInitialized()) {
    return;
  }

  // Authentic Xbox 360 ExRegisterTitleTerminateNotification executes higher-priority
  // registrations first, preserving FIFO registration order on equal priorities.
  std::ranges::stable_sort(callbacks, [](const TitleTerminateNotificationEntry& a,
                                         const TitleTerminateNotificationEntry& b) noexcept {
    return a.priority > b.priority;
  });

  for (const auto& entry : callbacks) {
    if (entry.registration_ptr != 0U &&
        IsGuestRangeWritable(*mem, entry.registration_ptr,
                             sizeof(GuestExTitleTerminateRegistration))) {
      mem->Write<std::uint32_t>(
          entry.registration_ptr + offsetof(GuestExTitleTerminateRegistration, list_flink), 0U);
      mem->Write<std::uint32_t>(
          entry.registration_ptr + offsetof(GuestExTitleTerminateRegistration, list_blink), 0U);
    }
  }

  if (XThread* cur_thread = XThread::GetCurrentThread();
      cur_thread != nullptr && ks.a64_backend() != nullptr && ks.a64_backend()->IsInitialized()) {
    for (const auto& entry : callbacks) {
      if (IsGuestTitleTerminateCallable(ks, *mem, entry.routine)) {
        (void)cur_thread->ExecuteGuestCallback(entry.routine, entry.registration_ptr);
      }
    }
    return;
  }

  if (ks.dpc_dispatcher().IsRunning() && ks.a64_backend() != nullptr &&
      ks.a64_backend()->IsInitialized() && !ks.IsShuttingDown()) {
    auto done = std::make_shared<std::promise<void>>();
    std::future<void> done_f = done->get_future();
    ks.QueueHostDpc([&ks, callbacks = std::move(callbacks), done]() {
      memory::Memory* m = ks.memory();
      XThread* dpc_thread = XThread::GetCurrentThread();
      if (m != nullptr && m->IsInitialized() && dpc_thread != nullptr && !ks.IsShuttingDown()) {
        for (const auto& entry : callbacks) {
          if (IsGuestTitleTerminateCallable(ks, *m, entry.routine)) {
            (void)dpc_thread->ExecuteGuestCallback(entry.routine, entry.registration_ptr);
          }
        }
      }
      done->set_value();
    });
    done_f.wait();
    return;
  }

  // Lightweight HLE thunk fallback when A64Backend is not initialized in unit tests.
  for (const auto& entry : callbacks) {
    if (ks.hle_dispatcher().IsThunkAddress(entry.routine) &&
        IsGuestRangeReadable(*mem, entry.routine, sizeof(std::uint32_t))) {
      const auto w0 = mem->Read<std::uint32_t>(entry.routine);
      if ((w0 & 0xFFFF0000U) == 0x38000000U) {
        const std::uint32_t hle_id = w0 & 0xFFFFU;
        cpu::ppc::PPCContext cb_ctx{};
        cb_ctx.r[3] = entry.registration_ptr;
        cb_ctx.virtual_membase = mem->virtual_membase();
        cb_ctx.physical_membase = mem->physical_ram_backing_rw();
        cb_ctx.dirty_table_base = mem->dirty_table_base();
        cb_ctx.kernel_state = &ks;
        cpu::ppc::PPCFPSCR::InitHost(cb_ctx.fpscr);
        ks.hle_dispatcher().DispatchExternCall(
            &cb_ctx, HleThunkDispatcher::hle_extern_id_base | static_cast<std::uint64_t>(hle_id));
      }
    }
  }
}

void ExRegisterTitleTerminateNotification(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t notif_ptr = ArgGuestAddr(ctx, 0U);
  const bool create = ArgU32(ctx, 1U) != 0U;
  if (notif_ptr != 0U) {
    std::uint32_t routine = 0U;
    std::uint32_t priority = 0U;
    if (create && mem != nullptr && mem->IsInitialized()) {
      if (IsGuestTitleTerminateCallable(ks, *mem, notif_ptr)) {
        routine = notif_ptr;
      } else if (IsGuestRangeReadable(*mem, notif_ptr, sizeof(GuestExTitleTerminateRegistration))) {
        GuestExTitleTerminateRegistration reg{};
        mem->CopyFromGuest(&reg, notif_ptr, sizeof(reg));
        routine = reg.notification_routine.Value();
        priority = reg.priority.Value();
      }
    }

    const auto state = GetXboxkrnlState(ks);
    std::scoped_lock lock(state->misc_mutex);
    if (create) {
      const auto it = std::ranges::find_if(state->title_terminate_notifs,
                                           [notif_ptr](const TitleTerminateNotificationEntry& e) {
                                             return e.registration_ptr == notif_ptr;
                                           });
      if (it != state->title_terminate_notifs.end()) {
        it->routine = routine;
        it->priority = priority;
      } else {
        state->title_terminate_notifs.push_back(TitleTerminateNotificationEntry{
            .registration_ptr = notif_ptr,
            .routine = routine,
            .priority = priority,
        });
      }
      if (mem != nullptr && mem->IsInitialized() &&
          !IsGuestTitleTerminateCallable(ks, *mem, notif_ptr) &&
          IsGuestRangeWritable(*mem, notif_ptr, sizeof(GuestExTitleTerminateRegistration))) {
        mem->Write<std::uint32_t>(
            notif_ptr + offsetof(GuestExTitleTerminateRegistration, list_flink), notif_ptr);
        mem->Write<std::uint32_t>(
            notif_ptr + offsetof(GuestExTitleTerminateRegistration, list_blink), notif_ptr);
      }
    } else {
      std::erase_if(state->title_terminate_notifs,
                    [notif_ptr](const TitleTerminateNotificationEntry& e) noexcept {
                      return e.registration_ptr == notif_ptr;
                    });
      if (mem != nullptr && mem->IsInitialized() &&
          !IsGuestTitleTerminateCallable(ks, *mem, notif_ptr) &&
          IsGuestRangeWritable(*mem, notif_ptr, sizeof(GuestExTitleTerminateRegistration))) {
        mem->Write<std::uint32_t>(
            notif_ptr + offsetof(GuestExTitleTerminateRegistration, list_flink), 0U);
        mem->Write<std::uint32_t>(
            notif_ptr + offsetof(GuestExTitleTerminateRegistration, list_blink), 0U);
      }
    }
  }
  ReturnU32(ctx, 0U);
}

void ExRegisterThreadNotification(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t notif_ptr = ArgGuestAddr(ctx, 0U);
  const bool create = ArgU32(ctx, 1U) != 0U;
  if (notif_ptr != 0U) {
    const auto state = GetXboxkrnlState(ks);
    std::scoped_lock lock(state->misc_mutex);
    if (create) {
      if (std::ranges::find(state->thread_notifs, notif_ptr) == state->thread_notifs.end()) {
        state->thread_notifs.push_back(notif_ptr);
      }
    } else {
      std::erase(state->thread_notifs, notif_ptr);
    }
  }
  ReturnU32(ctx, 0U);
}

void HalReturnToFirmware(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t routine = ArgU32(ctx, 0U);
  XELLO_LOG_INFO(base::LogCategory::kKernel, "Guest HalReturnToFirmware(routine={})", routine);
  InvokeTitleTerminateNotifications(ks);
  ks.RequestTitleTermination(routine);
  ReturnU32(ctx, 0U);
}

void HalSendSMCMessage(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t input_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t output_ptr = ArgGuestAddr(ctx, 1U);
  if (mem != nullptr && mem->IsInitialized() && input_ptr != 0U && output_ptr != 0U) {
    std::uint8_t cmd[16]{};
    std::uint8_t resp[16]{};
    mem->CopyFromGuest(cmd, input_ptr, sizeof(cmd));
    resp[0] = cmd[0];
    if (cmd[0] == 0x0AU) {
      // Query tray state: 0x60 = closed with disc.
      resp[1] = 0x60U;
    } else if (cmd[0] == 0x0FU) {
      // Query AV pack: 0x1F = HDMI.
      resp[1] = 0x1FU;
    }
    mem->CopyToGuest(output_ptr, resp, sizeof(resp));
  }
  ReturnU32(ctx, 0U);
}

void DbgPrint(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t fmt_ptr = ArgGuestAddr(ctx, 0U);
  if (mem != nullptr && mem->IsInitialized() && fmt_ptr != 0U) {
    std::string formatted = FormatGuestPrintf(*mem, ctx, fmt_ptr, /*first_vararg_index=*/1U);
    while (!formatted.empty() && (formatted.back() == '\n' || formatted.back() == '\r')) {
      formatted.pop_back();
    }
    XELLO_LOG_INFO(base::LogCategory::kKernel, "[Guest DbgPrint] {}", formatted);
  }
  ReturnStatus(ctx, x_status_success);
}

void DbgBreakPoint(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  XELLO_LOG_WARN(base::LogCategory::kKernel, "Guest DbgBreakPoint() triggered");
  ReturnU32(ctx, 0U);
}

void DbgBreakPointWithStatus(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t status = ArgU32(ctx, 0U);
  XELLO_LOG_WARN(base::LogCategory::kKernel, "Guest DbgBreakPointWithStatus(0x{:08X}) triggered",
                 status);
  ReturnU32(ctx, 0U);
}

// ============================================================================
// RTL String, Memory, Status, Formatting & Time Helpers
// ============================================================================

void RtlInitAnsiString(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t dest_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t src_ptr = ArgGuestAddr(ctx, 1U);
  if (mem == nullptr || !mem->IsInitialized() || dest_ptr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestAnsiString str{};
  if (src_ptr != 0U) {
    const std::string text = ReadGuestString(*mem, src_ptr, 65534U);
    str.length = static_cast<std::uint16_t>(text.size());
    str.maximum_length = static_cast<std::uint16_t>(text.size() + 1U);
    str.buffer = src_ptr;
  }
  mem->CopyToGuest(dest_ptr, &str, sizeof(str));
  ReturnU32(ctx, 0U);
}

void RtlInitUnicodeString(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t dest_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t src_ptr = ArgGuestAddr(ctx, 1U);
  if (mem == nullptr || !mem->IsInitialized() || dest_ptr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestUnicodeString str{};
  if (src_ptr != 0U) {
    std::uint32_t units = 0U;
    while (units < 32766U && mem->Read<std::uint16_t>(src_ptr + (units * 2U)) != 0U) {
      ++units;
    }
    str.length = static_cast<std::uint16_t>(units * 2U);
    str.maximum_length = static_cast<std::uint16_t>((units + 1U) * 2U);
    str.buffer = src_ptr;
  }
  mem->CopyToGuest(dest_ptr, &str, sizeof(str));
  ReturnU32(ctx, 0U);
}

void RtlFreeAnsiString(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t str_ptr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || str_ptr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestAnsiString str{};
  mem->CopyFromGuest(&str, str_ptr, sizeof(str));
  if (str.buffer.Value() != 0U) {
    ks.FreeKernelMemory(str.buffer.Value());
  }
  mem->ZeroGuest(str_ptr, sizeof(GuestAnsiString));
  ReturnU32(ctx, 0U);
}

void RtlFreeUnicodeString(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  RtlFreeAnsiString(ks, ctx);
}

void RtlAnsiStringToUnicodeString(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t dest_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t src_ptr = ArgGuestAddr(ctx, 1U);
  const bool alloc_dest = ArgU32(ctx, 2U) != 0U;

  if (mem == nullptr || !mem->IsInitialized() || dest_ptr == 0U || src_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::string src = ReadGuestAnsiString(*mem, src_ptr);
  const auto byte_len = static_cast<std::uint16_t>(src.size() * 2U);
  const auto needed_bytes = static_cast<std::uint16_t>(byte_len + 2U);

  GuestUnicodeString dst{};
  mem->CopyFromGuest(&dst, dest_ptr, sizeof(dst));
  std::uint32_t buf_ptr = dst.buffer.Value();
  std::uint16_t max_bytes = dst.maximum_length.Value();

  if (alloc_dest) {
    buf_ptr = ks.AllocateKernelMemory(needed_bytes, 16U);
    if (buf_ptr == 0U) {
      ReturnStatus(ctx, x_status_no_memory);
      return;
    }
    max_bytes = needed_bytes;
  } else if (buf_ptr == 0U || max_bytes < needed_bytes) {
    ReturnStatus(ctx, x_status_buffer_overflow);
    return;
  }

  for (std::size_t i = 0U; i < src.size(); ++i) {
    mem->Write<std::uint16_t>(buf_ptr + static_cast<std::uint32_t>(i * 2U),
                              static_cast<std::uint8_t>(src[i]));
  }
  mem->Write<std::uint16_t>(buf_ptr + byte_len, 0U);

  dst.length = byte_len;
  dst.maximum_length = max_bytes;
  dst.buffer = buf_ptr;
  mem->CopyToGuest(dest_ptr, &dst, sizeof(dst));
  ReturnStatus(ctx, x_status_success);
}

void RtlUnicodeStringToAnsiString(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t dest_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t src_ptr = ArgGuestAddr(ctx, 1U);
  const bool alloc_dest = ArgU32(ctx, 2U) != 0U;

  if (mem == nullptr || !mem->IsInitialized() || dest_ptr == 0U || src_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::string text = ReadGuestUnicodeString(*mem, src_ptr);
  const auto byte_len = static_cast<std::uint16_t>(text.size());
  const auto needed_bytes = static_cast<std::uint16_t>(byte_len + 1U);

  GuestAnsiString dst{};
  mem->CopyFromGuest(&dst, dest_ptr, sizeof(dst));
  std::uint32_t buf_ptr = dst.buffer.Value();
  std::uint16_t max_bytes = dst.maximum_length.Value();

  if (alloc_dest) {
    buf_ptr = ks.AllocateKernelMemory(needed_bytes, 16U);
    if (buf_ptr == 0U) {
      ReturnStatus(ctx, x_status_no_memory);
      return;
    }
    max_bytes = needed_bytes;
  } else if (buf_ptr == 0U || max_bytes < needed_bytes) {
    ReturnStatus(ctx, x_status_buffer_overflow);
    return;
  }

  if (!text.empty()) {
    mem->CopyToGuest(buf_ptr, text.data(), text.size());
  }
  mem->Write<std::uint8_t>(buf_ptr + byte_len, 0U);

  dst.length = byte_len;
  dst.maximum_length = max_bytes;
  dst.buffer = buf_ptr;
  mem->CopyToGuest(dest_ptr, &dst, sizeof(dst));
  ReturnStatus(ctx, x_status_success);
}

void RtlCompareMemory(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t src1 = ArgGuestAddr(ctx, 0U);
  const std::uint32_t src2 = ArgGuestAddr(ctx, 1U);
  const std::uint32_t length = ArgU32(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || src1 == 0U || src2 == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::uint32_t matched = 0U;
  while (matched < length &&
         mem->Read<std::uint8_t>(src1 + matched) == mem->Read<std::uint8_t>(src2 + matched)) {
    ++matched;
  }
  ReturnU32(ctx, matched);
}

void RtlCompareMemoryUlong(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t src = ArgGuestAddr(ctx, 0U);
  const std::uint32_t length = ArgU32(ctx, 1U);
  const std::uint32_t pattern = ArgU32(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || src == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }

  const std::uint32_t words = length / 4U;
  std::uint32_t matched_words = 0U;
  while (matched_words < words && mem->Read<std::uint32_t>(src + (matched_words * 4U)) == pattern) {
    ++matched_words;
  }
  ReturnU32(ctx, matched_words * 4U);
}

void RtlFillMemoryUlong(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t dest = ArgGuestAddr(ctx, 0U);
  const std::uint32_t length = ArgU32(ctx, 1U);
  const std::uint32_t pattern = ArgU32(ctx, 2U);

  if (mem != nullptr && mem->IsInitialized() && dest != 0U) {
    const std::uint32_t words = length / 4U;
    for (std::uint32_t i = 0U; i < words; ++i) {
      mem->Write<std::uint32_t>(dest + (i * 4U), pattern);
    }
  }
  ReturnU32(ctx, 0U);
}

void RtlCompareString(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t s1_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t s2_ptr = ArgGuestAddr(ctx, 1U);
  const bool case_insensitive = ArgU32(ctx, 2U) != 0U;
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnS32(ctx, 0);
    return;
  }
  const std::string s1 = ReadGuestAnsiString(*mem, s1_ptr);
  const std::string s2 = ReadGuestAnsiString(*mem, s2_ptr);
  const std::size_t n = std::min(s1.size(), s2.size());
  for (std::size_t i = 0U; i < n; ++i) {
    const int c1 = case_insensitive ? std::tolower(static_cast<unsigned char>(s1[i]))
                                    : static_cast<unsigned char>(s1[i]);
    const int c2 = case_insensitive ? std::tolower(static_cast<unsigned char>(s2[i]))
                                    : static_cast<unsigned char>(s2[i]);
    if (c1 != c2) {
      ReturnS32(ctx, c1 - c2);
      return;
    }
  }
  ReturnS32(ctx, static_cast<std::int32_t>(s1.size()) - static_cast<std::int32_t>(s2.size()));
}

void RtlCompareUnicodeString(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t s1_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t s2_ptr = ArgGuestAddr(ctx, 1U);
  const bool case_insensitive = ArgU32(ctx, 2U) != 0U;
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnS32(ctx, 0);
    return;
  }
  const std::string s1 = ReadGuestUnicodeString(*mem, s1_ptr);
  const std::string s2 = ReadGuestUnicodeString(*mem, s2_ptr);
  const std::size_t n = std::min(s1.size(), s2.size());
  for (std::size_t i = 0U; i < n; ++i) {
    const int c1 = case_insensitive ? std::tolower(static_cast<unsigned char>(s1[i]))
                                    : static_cast<unsigned char>(s1[i]);
    const int c2 = case_insensitive ? std::tolower(static_cast<unsigned char>(s2[i]))
                                    : static_cast<unsigned char>(s2[i]);
    if (c1 != c2) {
      ReturnS32(ctx, c1 - c2);
      return;
    }
  }
  ReturnS32(ctx, static_cast<std::int32_t>(s1.size()) - static_cast<std::int32_t>(s2.size()));
}

void RtlMultiByteToUnicodeN(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t uni_buf = ArgGuestAddr(ctx, 0U);
  const std::uint32_t max_uni_bytes = ArgU32(ctx, 1U);
  const std::uint32_t res_uni_bytes_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t mb_buf = ArgGuestAddr(ctx, 3U);
  const std::uint32_t mb_bytes = ArgU32(ctx, 4U);

  if (mem == nullptr || !mem->IsInitialized() || uni_buf == 0U || mb_buf == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::uint32_t count = std::min<std::uint32_t>(mb_bytes, max_uni_bytes / 2U);
  for (std::uint32_t i = 0U; i < count; ++i) {
    const auto ch = mem->Read<std::uint8_t>(mb_buf + i);
    mem->Write<std::uint16_t>(uni_buf + (i * 2U), ch);
  }
  if (res_uni_bytes_ptr != 0U) {
    mem->Write<std::uint32_t>(res_uni_bytes_ptr, count * 2U);
  }
  ReturnStatus(ctx, x_status_success);
}

void RtlUnicodeToMultiByteN(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t mb_buf = ArgGuestAddr(ctx, 0U);
  const std::uint32_t max_mb_bytes = ArgU32(ctx, 1U);
  const std::uint32_t res_mb_bytes_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t uni_buf = ArgGuestAddr(ctx, 3U);
  const std::uint32_t uni_bytes = ArgU32(ctx, 4U);

  if (mem == nullptr || !mem->IsInitialized() || mb_buf == 0U || uni_buf == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::uint32_t count = std::min<std::uint32_t>(uni_bytes / 2U, max_mb_bytes);
  for (std::uint32_t i = 0U; i < count; ++i) {
    const auto cu = mem->Read<std::uint16_t>(uni_buf + (i * 2U));
    mem->Write<std::uint8_t>(mb_buf + i, (cu < 0x100U) ? static_cast<std::uint8_t>(cu) : '?');
  }
  if (res_mb_bytes_ptr != 0U) {
    mem->Write<std::uint32_t>(res_mb_bytes_ptr, count);
  }
  ReturnStatus(ctx, x_status_success);
}

void RtlImageXexHeaderField(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t header_base = ArgGuestAddr(ctx, 0U);
  const std::uint32_t field_key = ArgU32(ctx, 1U);

  // 1. Direct XEX2 header pointer in guest RAM (authentic Xbox 360 call pattern from
  //    X_LDR_DATA_TABLE_ENTRY::XexHeaderBase or XexLoadImageHeaders buffer).
  if (header_base != 0U && mem != nullptr && mem->IsInitialized()) {
    if (const std::optional<std::uint32_t> direct =
            ReadMappedXexHeaderField(*mem, header_base, field_key);
        direct.has_value()) {
      ReturnU32(ctx, *direct);
      return;
    }
  }

  // 2. Resolve module handle / LDR entry / image base (no fallback for unknown handles!).
  const XexModule* mod = ResolveModuleByHandle(ks, header_base);
  if (mod == nullptr) {
    ReturnU32(ctx, 0U);
    return;
  }

  if (mem != nullptr && mem->IsInitialized() && mod->xex_header_guest_addr() != 0U) {
    if (const std::optional<std::uint32_t> mapped =
            ReadMappedXexHeaderField(*mem, mod->xex_header_guest_addr(), field_key);
        mapped.has_value()) {
      ReturnU32(ctx, *mapped);
      return;
    }
  }

  // 3. Fallback when raw XEX2 header was not mapped into guest RAM: serve cached kernel-heap
  //    copies for known structs and inline values ONLY (never return raw file offsets as
  //    pointers!).
  const Xex2ParsedHeaders& hdrs = mod->headers();
  const auto key_enum = static_cast<Xex2OptHeaderKey>(field_key);

  if (key_enum == Xex2OptHeaderKey::kExecutionInfo && hdrs.execution_info.has_value() &&
      mem != nullptr && mem->IsInitialized()) {
    const auto state = GetXboxkrnlState(ks);
    std::uint32_t ptr = 0U;
    {
      std::scoped_lock lock(state->misc_mutex);
      std::uint32_t& cached = state->cached_xex_exec_info_ptrs[mod];
      if (cached == 0U) {
        cached = ks.AllocateKernelMemory(sizeof(Xex2RawExecutionInfo), 16U);
      }
      ptr = cached;
    }
    if (ptr != 0U) {
      Xex2RawExecutionInfo raw{};
      raw.media_id = hdrs.execution_info->media_id;
      raw.version = hdrs.execution_info->version.raw;
      raw.base_version = hdrs.execution_info->base_version.raw;
      raw.title_id = hdrs.execution_info->title_id;
      raw.platform = hdrs.execution_info->platform;
      raw.executable_type = hdrs.execution_info->executable_type;
      raw.disc_number = hdrs.execution_info->disc_number;
      raw.disc_count = hdrs.execution_info->disc_count;
      raw.savegame_id = hdrs.execution_info->savegame_id;
      mem->CopyToGuest(ptr, &raw, sizeof(raw));
    }
    ReturnU32(ctx, ptr);
    return;
  }

  if (key_enum == Xex2OptHeaderKey::kTlsInfo && hdrs.tls_info.has_value() && mem != nullptr &&
      mem->IsInitialized()) {
    const auto state = GetXboxkrnlState(ks);
    std::uint32_t ptr = 0U;
    {
      std::scoped_lock lock(state->misc_mutex);
      std::uint32_t& cached = state->cached_xex_tls_info_ptrs[mod];
      if (cached == 0U) {
        cached = ks.AllocateKernelMemory(sizeof(Xex2RawTlsInfo), 16U);
      }
      ptr = cached;
    }
    if (ptr != 0U) {
      Xex2RawTlsInfo raw{};
      raw.slot_count = hdrs.tls_info->slot_count;
      raw.raw_data_address = hdrs.tls_info->raw_data_address;
      raw.data_size = hdrs.tls_info->data_size;
      raw.raw_data_size = hdrs.tls_info->raw_data_size;
      mem->CopyToGuest(ptr, &raw, sizeof(raw));
    }
    ReturnU32(ctx, ptr);
    return;
  }

  for (const Xex2OptHeader& opt : hdrs.opt_headers) {
    if (opt.key == field_key) {
      if ((field_key & 0xFFU) == 0U) {
        ReturnU32(ctx, opt.value);
      } else {
        ReturnU32(ctx, 0U);
      }
      return;
    }
  }
  ReturnU32(ctx, 0U);
}

void RtlNtStatusToDosError(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t status = ArgU32(ctx, 0U);
  std::uint32_t dos_error = 317U;  // ERROR_MR_MID_NOT_FOUND
  switch (status) {
    case x_status_success:
      dos_error = 0U;
      break;
    case x_status_timeout:
      dos_error = 1460U;  // ERROR_TIMEOUT
      break;
    case x_status_pending:
      dos_error = 997U;  // ERROR_IO_PENDING
      break;
    case x_status_no_more_files:
      dos_error = 18U;  // ERROR_NO_MORE_FILES
      break;
    case x_status_not_implemented:
      dos_error = 1U;  // ERROR_INVALID_FUNCTION
      break;
    case x_status_info_length_mismatch:
      dos_error = 24U;  // ERROR_BAD_LENGTH
      break;
    case x_status_access_violation:
      dos_error = 998U;  // ERROR_NOACCESS
      break;
    case x_status_invalid_handle:
      dos_error = 6U;  // ERROR_INVALID_HANDLE
      break;
    case x_status_invalid_parameter:
      dos_error = 87U;  // ERROR_INVALID_PARAMETER
      break;
    case x_status_no_such_file:
    case x_status_object_name_not_found:
      dos_error = 2U;  // ERROR_FILE_NOT_FOUND
      break;
    case x_status_object_path_not_found:
      dos_error = 3U;  // ERROR_PATH_NOT_FOUND
      break;
    case x_status_end_of_file:
      dos_error = 38U;  // ERROR_HANDLE_EOF
      break;
    case x_status_no_memory:
      dos_error = 8U;  // ERROR_NOT_ENOUGH_MEMORY
      break;
    case x_status_access_denied:
      dos_error = 5U;  // ERROR_ACCESS_DENIED
      break;
    case x_status_buffer_too_small:
      dos_error = 122U;  // ERROR_INSUFFICIENT_BUFFER
      break;
    case x_status_object_name_collision:
    case x_status_object_name_exists:
      dos_error = 183U;  // ERROR_ALREADY_EXISTS
      break;
    case x_status_semaphore_limit_exceeded:
      dos_error = 298U;  // ERROR_TOO_MANY_POSTS
      break;
    case x_status_not_supported:
      dos_error = 50U;  // ERROR_NOT_SUPPORTED
      break;
    case x_status_not_a_directory:
      dos_error = 267U;  // ERROR_DIRECTORY
      break;
    case x_status_cancelled:
      dos_error = 1223U;  // ERROR_CANCELLED
      break;
    case x_status_not_found:
      dos_error = 1168U;  // ERROR_NOT_FOUND
      break;
    case x_status_unsuccessful:
      dos_error = 31U;  // ERROR_GEN_FAILURE
      break;
    default:
      break;
  }
  ReturnU32(ctx, dos_error);
}

void RtlScprintf(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t fmt_ptr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || fmt_ptr == 0U) {
    ReturnS32(ctx, -1);
    return;
  }
  const std::string formatted = FormatGuestPrintf(*mem, ctx, fmt_ptr, /*first_vararg_index=*/1U);
  ReturnS32(ctx, static_cast<std::int32_t>(formatted.size()));
}

void RtlSnprintf(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t dst_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t count = ArgU32(ctx, 1U);
  const std::uint32_t fmt_ptr = ArgGuestAddr(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || fmt_ptr == 0U) {
    ReturnS32(ctx, -1);
    return;
  }

  const std::string formatted = FormatGuestPrintf(*mem, ctx, fmt_ptr, /*first_vararg_index=*/3U);
  if (dst_ptr != 0U && count > 0U) {
    (void)WriteGuestString(*mem, dst_ptr, formatted, count);
  }
  if (count == 0U || formatted.size() >= count) {
    ReturnS32(ctx, -1);
    return;
  }
  ReturnS32(ctx, static_cast<std::int32_t>(formatted.size()));
}

void RtlSprintf(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t dst_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t fmt_ptr = ArgGuestAddr(ctx, 1U);

  if (mem == nullptr || !mem->IsInitialized() || dst_ptr == 0U || fmt_ptr == 0U) {
    ReturnS32(ctx, -1);
    return;
  }

  const std::string formatted = FormatGuestPrintf(*mem, ctx, fmt_ptr, /*first_vararg_index=*/2U);
  (void)WriteGuestString(*mem, dst_ptr, formatted, formatted.size() + 1U);
  ReturnS32(ctx, static_cast<std::int32_t>(formatted.size()));
}

void RtlVscprintf(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t fmt_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t va_ptr = ArgGuestAddr(ctx, 1U);
  if (mem == nullptr || !mem->IsInitialized() || fmt_ptr == 0U) {
    ReturnS32(ctx, -1);
    return;
  }
  PrintfArgReader reader{};
  reader.mem = mem;
  reader.ctx = &ctx;
  reader.va_list_guest_ptr = va_ptr;
  reader.use_va_list = true;
  const std::string formatted = FormatGuestPrintfInternal(*mem, fmt_ptr, reader);
  ReturnS32(ctx, static_cast<std::int32_t>(formatted.size()));
}

void RtlVsnprintf(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t dst_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t count = ArgU32(ctx, 1U);
  const std::uint32_t fmt_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t va_ptr = ArgGuestAddr(ctx, 3U);

  if (mem == nullptr || !mem->IsInitialized() || fmt_ptr == 0U) {
    ReturnS32(ctx, -1);
    return;
  }

  PrintfArgReader reader{};
  reader.mem = mem;
  reader.ctx = &ctx;
  reader.va_list_guest_ptr = va_ptr;
  reader.use_va_list = true;
  const std::string formatted = FormatGuestPrintfInternal(*mem, fmt_ptr, reader);

  if (dst_ptr != 0U && count > 0U) {
    (void)WriteGuestString(*mem, dst_ptr, formatted, count);
  }
  if (count == 0U || formatted.size() >= count) {
    ReturnS32(ctx, -1);
    return;
  }
  ReturnS32(ctx, static_cast<std::int32_t>(formatted.size()));
}

void RtlVsprintf(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t dst_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t fmt_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t va_ptr = ArgGuestAddr(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || dst_ptr == 0U || fmt_ptr == 0U) {
    ReturnS32(ctx, -1);
    return;
  }

  PrintfArgReader reader{};
  reader.mem = mem;
  reader.ctx = &ctx;
  reader.va_list_guest_ptr = va_ptr;
  reader.use_va_list = true;
  const std::string formatted = FormatGuestPrintfInternal(*mem, fmt_ptr, reader);

  (void)WriteGuestString(*mem, dst_ptr, formatted, formatted.size() + 1U);
  ReturnS32(ctx, static_cast<std::int32_t>(formatted.size()));
}

void RtlTimeToTimeFields(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t time_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t fields_ptr = ArgGuestAddr(ctx, 1U);
  if (mem == nullptr || !mem->IsInitialized() || time_ptr == 0U || fields_ptr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }

  const auto filetime = static_cast<std::int64_t>(mem->Read<std::uint64_t>(time_ptr));
  const std::int64_t total_days = (filetime >= 0) ? (filetime / ticks_per_day) : 0LL;
  const std::int64_t rem_ticks = (filetime >= 0) ? (filetime % ticks_per_day) : 0LL;

  std::int32_t year = 1601;
  std::uint32_t month = 1U;
  std::uint32_t day = 1U;
  CivilFromDays(total_days - days_1601_to_1970, &year, &month, &day);

  const std::int64_t total_ms = rem_ticks / ticks_per_ms;
  const auto millisecond = static_cast<std::int16_t>(total_ms % 1000LL);
  const std::int64_t total_sec = total_ms / 1000LL;
  const auto second = static_cast<std::int16_t>(total_sec % 60LL);
  const std::int64_t total_min = total_sec / 60LL;
  const auto minute = static_cast<std::int16_t>(total_min % 60LL);
  const auto hour = static_cast<std::int16_t>(total_min / 60LL);
  // 1601-01-01 was Monday (weekday = 1, Sunday = 0).
  const auto weekday = static_cast<std::int16_t>((total_days + 1LL) % 7LL);

  GuestTimeFields fields{};
  fields.year = static_cast<std::int16_t>(year);
  fields.month = static_cast<std::int16_t>(month);
  fields.day = static_cast<std::int16_t>(day);
  fields.hour = hour;
  fields.minute = minute;
  fields.second = second;
  fields.millisecond = millisecond;
  fields.weekday = weekday;
  mem->CopyToGuest(fields_ptr, &fields, sizeof(fields));
  ReturnU32(ctx, 0U);
}

void RtlTimeFieldsToTime(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t fields_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t time_ptr = ArgGuestAddr(ctx, 1U);
  if (mem == nullptr || !mem->IsInitialized() || fields_ptr == 0U || time_ptr == 0U) {
    ReturnBool(ctx, false);
    return;
  }

  GuestTimeFields f{};
  mem->CopyFromGuest(&f, fields_ptr, sizeof(f));
  const std::int16_t year = f.year.Value();
  const std::int16_t month = f.month.Value();
  const std::int16_t day = f.day.Value();
  const std::int16_t hour = f.hour.Value();
  const std::int16_t minute = f.minute.Value();
  const std::int16_t second = f.second.Value();
  const std::int16_t ms = f.millisecond.Value();

  if (year < 1601 || month < 1 || month > 12 || day < 1 || day > 31 || hour < 0 || hour > 23 ||
      minute < 0 || minute > 59 || second < 0 || second > 59 || ms < 0 || ms > 999) {
    ReturnBool(ctx, false);
    return;
  }

  const std::int64_t days_since_1601 =
      DaysFromCivil(year, static_cast<std::uint32_t>(month), static_cast<std::uint32_t>(day)) +
      days_1601_to_1970;
  if (days_since_1601 < 0) {
    ReturnBool(ctx, false);
    return;
  }

  const std::int64_t total_sec = (hour * 3600LL) + (minute * 60LL) + second;
  const auto filetime = static_cast<std::uint64_t>(
      (days_since_1601 * ticks_per_day) + (total_sec * ticks_per_sec) + (ms * ticks_per_ms));
  mem->Write<std::uint64_t>(time_ptr, filetime);
  ReturnBool(ctx, true);
}

// ============================================================================
// XeCrypt Cryptographic Suite (SHA-1, HMAC-SHA1, RotSumSha, AES-128, RC4, CSPRNG, RSA/BigNum)
// ============================================================================

namespace {

inline constexpr std::uint32_t k_xecrypt_chunk_bytes = 64U * 1024U;
inline constexpr std::uint32_t k_max_bignum_cqw = 64U;
inline constexpr std::uint32_t k_max_bignum_bytes = k_max_bignum_cqw * 8U;

void Rc4InitState(std::array<std::uint8_t, 256>& s, const std::uint8_t* key,
                  std::size_t key_len) noexcept {
  for (std::size_t i = 0U; i < 256U; ++i) {
    s[i] = static_cast<std::uint8_t>(i);
  }
  std::uint8_t j = 0U;
  for (std::size_t i = 0U; i < 256U; ++i) {
    j = static_cast<std::uint8_t>(j + s[i] + key[i % key_len]);
    std::swap(s[i], s[j]);
  }
}

void Rc4XorBytes(std::array<std::uint8_t, 256>& s, std::uint8_t& i_state, std::uint8_t& j_state,
                 std::uint8_t* data, std::size_t len) noexcept {
  std::uint8_t i = i_state;
  std::uint8_t j = j_state;
  for (std::size_t idx = 0U; idx < len; ++idx) {
    i = static_cast<std::uint8_t>(i + 1U);
    j = static_cast<std::uint8_t>(j + s[i]);
    std::swap(s[i], s[j]);
    data[idx] ^= s[static_cast<std::uint8_t>(s[i] + s[j])];
  }
  i_state = i;
  j_state = j;
}

void RotSumUpdateQwords(std::array<std::uint64_t, 4>& state, const std::uint8_t* bytes,
                        std::size_t byte_len) noexcept {
  std::uint64_t qw1 = state[0];
  std::uint64_t qw2 = state[1];
  std::uint64_t qw3 = state[2];
  std::uint64_t qw4 = state[3];
  const std::size_t qwords = byte_len / 8U;
  for (std::size_t i = 0U; i < qwords; ++i) {
    const auto tqw = base::LoadBigEndian<std::uint64_t>(bytes + (i * 8U));
    const std::uint64_t qw2_next = qw2 + tqw;
    if (qw2_next < tqw) {
      ++qw1;
    }
    qw2 = std::rotl(qw2_next, 29);

    const std::uint64_t qw4_next = qw4 - tqw;
    if (qw4 < tqw) {
      --qw3;
    }
    qw4 = std::rotl(qw4_next, 31);
  }
  state[0] = qw1;
  state[1] = qw2;
  state[2] = qw3;
  state[3] = qw4;
}

}  // namespace

void XeCryptShaInit(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  if (mem != nullptr && mem->IsInitialized() &&
      IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptShaState))) {
    GuestXeCryptShaState s{};
    Sha1InitGuest(s);
    mem->CopyToGuest(state_ptr, &s, sizeof(s));
  }
  ReturnU32(ctx, 0U);
}

void XeCryptShaUpdate(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t inp_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() || inp_size == 0U ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptShaState)) ||
      !IsGuestRangeReadable(*mem, inp_ptr, inp_size)) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestXeCryptShaState s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < inp_size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, inp_size - offset);
    mem->CopyFromGuest(chunk.data(), inp_ptr + offset, step);
    Sha1UpdateGuest(s, chunk.data(), step);
    offset += step;
  }
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptShaFinal(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptShaState))) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 20U) : 0U;
  if (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out)) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestXeCryptShaState s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::uint8_t digest[20]{};
  Sha1FinalGuest(s, digest);
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptSha(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnU32(ctx, 0U);
    return;
  }

  const std::uint32_t inp1 = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp1_size = ArgU32(ctx, 1U);
  const std::uint32_t inp2 = ArgGuestAddr(ctx, 2U);
  const std::uint32_t inp2_size = ArgU32(ctx, 3U);
  const std::uint32_t inp3 = ArgGuestAddr(ctx, 4U);
  const std::uint32_t inp3_size = ArgU32(ctx, 5U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 6U);
  const std::uint32_t out_size = ArgU32(ctx, 7U);

  const auto valid_in = [&](std::uint32_t ptr, std::uint32_t sz) noexcept {
    return (sz == 0U || ptr == 0U) || IsGuestRangeReadable(*mem, ptr, sz);
  };
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 20U) : 0U;
  if (!valid_in(inp1, inp1_size) || !valid_in(inp2, inp2_size) || !valid_in(inp3, inp3_size) ||
      (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out))) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestXeCryptShaState s{};
  Sha1InitGuest(s);

  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  const auto feed = [&](std::uint32_t ptr, std::uint32_t size) {
    if (ptr == 0U || size == 0U) {
      return;
    }
    std::uint32_t offset = 0U;
    while (offset < size) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
      mem->CopyFromGuest(chunk.data(), ptr + offset, step);
      Sha1UpdateGuest(s, chunk.data(), step);
      offset += step;
    }
  };
  feed(inp1, inp1_size);
  feed(inp2, inp2_size);
  feed(inp3, inp3_size);

  std::uint8_t digest[20]{};
  Sha1FinalGuest(s, digest);
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptRotSumSha(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnU32(ctx, 0U);
    return;
  }

  const std::uint32_t inp1 = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp1_size = ArgU32(ctx, 1U);
  const std::uint32_t inp2 = ArgGuestAddr(ctx, 2U);
  const std::uint32_t inp2_size = ArgU32(ctx, 3U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t out_size = ArgU32(ctx, 5U);

  const auto valid_in = [&](std::uint32_t ptr, std::uint32_t sz) noexcept {
    return (sz == 0U || ptr == 0U) || IsGuestRangeReadable(*mem, ptr, sz);
  };
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 20U) : 0U;
  if (!valid_in(inp1, inp1_size) || !valid_in(inp2, inp2_size) ||
      (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out))) {
    ReturnU32(ctx, 0U);
    return;
  }

  // Pass 1: stream big-endian 64-bit qwords of inp1 then inp2 into the 4-qword rotating sum.
  std::array<std::uint64_t, 4> rot_state{};
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  const auto feed_rotsum = [&](std::uint32_t ptr, std::uint32_t size) {
    if (ptr == 0U || size < 8U) {
      return;
    }
    const std::uint32_t qword_bytes = size & ~7U;
    std::uint32_t offset = 0U;
    while (offset < qword_bytes) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, qword_bytes - offset);
      mem->CopyFromGuest(chunk.data(), ptr + offset, step);
      RotSumUpdateQwords(rot_state, chunk.data(), step);
      offset += step;
    }
  };
  feed_rotsum(inp1, inp1_size);
  feed_rotsum(inp2, inp2_size);

  std::array<std::uint8_t, 32> rot_bytes{};
  std::array<std::uint8_t, 32> comp_rot_bytes{};
  for (std::size_t i = 0U; i < 4U; ++i) {
    base::StoreBigEndian<std::uint64_t>(rot_bytes.data() + (i * 8U), rot_state[i]);
    base::StoreBigEndian<std::uint64_t>(comp_rot_bytes.data() + (i * 8U), ~rot_state[i]);
  }

  // Pass 2: authentic Xbox 360 SHA-1(rot || rot || inp1 || inp2 || ~rot || ~rot).
  GuestXeCryptShaState sha{};
  Sha1InitGuest(sha);
  Sha1UpdateGuest(sha, rot_bytes.data(), rot_bytes.size());
  Sha1UpdateGuest(sha, rot_bytes.data(), rot_bytes.size());
  const auto feed_sha = [&](std::uint32_t ptr, std::uint32_t size) {
    if (ptr == 0U || size == 0U) {
      return;
    }
    std::uint32_t offset = 0U;
    while (offset < size) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
      mem->CopyFromGuest(chunk.data(), ptr + offset, step);
      Sha1UpdateGuest(sha, chunk.data(), step);
      offset += step;
    }
  };
  feed_sha(inp1, inp1_size);
  feed_sha(inp2, inp2_size);
  Sha1UpdateGuest(sha, comp_rot_bytes.data(), comp_rot_bytes.size());
  Sha1UpdateGuest(sha, comp_rot_bytes.data(), comp_rot_bytes.size());

  std::uint8_t digest[20]{};
  Sha1FinalGuest(sha, digest);
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptAesKey(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 1U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptAesState)) ||
      !IsGuestRangeReadable(*mem, key_ptr, 16U)) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestXeCryptAesState s{};
  mem->CopyFromGuest(s.key, key_ptr, sizeof(s.key));
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptAesEcb(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 2U);
  const bool encrypt = ArgU32(ctx, 3U) != 0U;

  if (mem == nullptr || !mem->IsInitialized() || !IsGuestRangeReadable(*mem, state_ptr, 16U) ||
      !IsGuestRangeReadable(*mem, inp_ptr, 16U) || !IsGuestRangeWritable(*mem, out_ptr, 16U)) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::uint8_t key[16]{};
  std::uint8_t inp[16]{};
  std::uint8_t out[16]{};
  mem->CopyFromGuest(key, state_ptr, sizeof(key));
  mem->CopyFromGuest(inp, inp_ptr, sizeof(inp));

  std::size_t moved = 0U;
  const CCCryptorStatus st =
      CCCrypt(encrypt ? kCCEncrypt : kCCDecrypt, kCCAlgorithmAES128, kCCOptionECBMode, key,
              kCCKeySizeAES128, nullptr, inp, sizeof(inp), out, sizeof(out), &moved);
  if (st == kCCSuccess && moved == sizeof(out)) {
    mem->CopyToGuest(out_ptr, out, sizeof(out));
  }
  ReturnU32(ctx, 0U);
}

void XeCryptAesCbc(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t inp_size = ArgU32(ctx, 2U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t feed_iv_ptr = ArgGuestAddr(ctx, 4U);
  const bool encrypt = ArgU32(ctx, 5U) != 0U;

  // Xbox 360 XeCryptAesCbc operates strictly on whole 16-byte AES blocks (truncating any
  // trailing <16-byte remainder without failing the entire call).
  const std::uint32_t whole_bytes = inp_size & ~15U;
  if (mem == nullptr || !mem->IsInitialized() || whole_bytes == 0U ||
      !IsGuestRangeReadable(*mem, state_ptr, 16U) ||
      !IsGuestRangeReadable(*mem, inp_ptr, whole_bytes) ||
      !IsGuestRangeWritable(*mem, out_ptr, whole_bytes) ||
      (feed_iv_ptr != 0U && !IsGuestRangeWritable(*mem, feed_iv_ptr, 16U))) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::array<std::uint8_t, 16> key{};
  std::array<std::uint8_t, 16> iv{};
  mem->CopyFromGuest(key.data(), state_ptr, key.size());
  if (feed_iv_ptr != 0U) {
    mem->CopyFromGuest(iv.data(), feed_iv_ptr, iv.size());
  }

  const bool forward_overlap =
      (out_ptr > inp_ptr) &&
      (static_cast<std::uint64_t>(out_ptr) < static_cast<std::uint64_t>(inp_ptr) + whole_bytes);
  bool ok = true;
  if (forward_overlap) {
    constexpr std::uint32_t k_max_overlap_staging = 64U * 1024U * 1024U;
    if (whole_bytes > k_max_overlap_staging) {
      ReturnU32(ctx, 0U);
      return;
    }
    std::vector<std::uint8_t> staging(whole_bytes);
    mem->CopyFromGuest(staging.data(), inp_ptr, whole_bytes);
    const auto all = std::span<std::uint8_t>(staging.data(), whole_bytes);
    ok = encrypt ? Aes128CbcEncrypt(key, iv, all, all) : Aes128CbcDecrypt(key, iv, all, all);
    if (ok) {
      mem->CopyToGuest(out_ptr, staging.data(), whole_bytes);
    }
  } else {
    // Stream in fixed 64 KiB chunks (an exact multiple of the 16-byte AES block size) with IV
    // chained across chunks inside `Aes128CbcEncrypt`/`Aes128CbcDecrypt` (`[S7-KRN-03]`).
    std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
    std::uint32_t offset = 0U;
    while (offset < whole_bytes) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, whole_bytes - offset);
      mem->CopyFromGuest(chunk.data(), inp_ptr + offset, step);
      const auto slice = std::span<std::uint8_t>(chunk.data(), step);
      ok = encrypt ? Aes128CbcEncrypt(key, iv, slice, slice)
                   : Aes128CbcDecrypt(key, iv, slice, slice);
      if (!ok) {
        break;
      }
      mem->CopyToGuest(out_ptr + offset, chunk.data(), step);
      offset += step;
    }
  }
  if (ok && feed_iv_ptr != 0U) {
    mem->CopyToGuest(feed_iv_ptr, iv.data(), iv.size());
  }
  ReturnU32(ctx, 0U);
}

namespace {

[[nodiscard]] bool DesOrDes3CbcCryptSpan(CCAlgorithm alg, const std::uint8_t* key,
                                         std::size_t key_len, std::array<std::uint8_t, 8>& iv,
                                         std::span<std::uint8_t> buf, bool encrypt) noexcept {
  if (buf.empty() || (buf.size() % 8U) != 0U) {
    return false;
  }
  std::array<std::uint8_t, 8> next_iv{};
  if (!encrypt) {
    std::memcpy(next_iv.data(), buf.data() + (buf.size() - 8U), 8U);
  }
  std::size_t moved = 0U;
  const CCCryptorStatus st =
      CCCrypt(encrypt ? kCCEncrypt : kCCDecrypt, alg, /*options=*/0U, key, key_len, iv.data(),
              buf.data(), buf.size(), buf.data(), buf.size(), &moved);
  if (st != kCCSuccess || moved != buf.size()) {
    return false;
  }
  if (encrypt) {
    std::memcpy(iv.data(), buf.data() + (buf.size() - 8U), 8U);
  } else {
    iv = next_iv;
  }
  return true;
}

void ExecuteDesOrDes3Cbc(memory::Memory* mem, CCAlgorithm alg, const std::uint8_t* key,
                         std::size_t key_len, std::uint32_t inp_ptr, std::uint32_t inp_size,
                         std::uint32_t out_ptr, std::uint32_t feed_iv_ptr, bool encrypt) {
  const std::uint32_t whole_bytes = inp_size & ~7U;
  if (mem == nullptr || !mem->IsInitialized() || whole_bytes == 0U ||
      !IsGuestRangeReadable(*mem, inp_ptr, whole_bytes) ||
      !IsGuestRangeWritable(*mem, out_ptr, whole_bytes) ||
      (feed_iv_ptr != 0U && !IsGuestRangeWritable(*mem, feed_iv_ptr, 8U))) {
    return;
  }

  std::array<std::uint8_t, 8> iv{};
  if (feed_iv_ptr != 0U) {
    mem->CopyFromGuest(iv.data(), feed_iv_ptr, iv.size());
  }

  const bool forward_overlap =
      (out_ptr > inp_ptr) &&
      (static_cast<std::uint64_t>(out_ptr) < static_cast<std::uint64_t>(inp_ptr) + whole_bytes);
  bool ok = true;
  if (forward_overlap) {
    constexpr std::uint32_t k_max_overlap_staging = 64U * 1024U * 1024U;
    if (whole_bytes > k_max_overlap_staging) {
      return;
    }
    std::vector<std::uint8_t> staging(whole_bytes);
    mem->CopyFromGuest(staging.data(), inp_ptr, whole_bytes);
    ok = DesOrDes3CbcCryptSpan(alg, key, key_len, iv,
                               std::span<std::uint8_t>(staging.data(), whole_bytes), encrypt);
    if (ok) {
      mem->CopyToGuest(out_ptr, staging.data(), whole_bytes);
    }
  } else {
    std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
    std::uint32_t offset = 0U;
    while (offset < whole_bytes) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, whole_bytes - offset);
      mem->CopyFromGuest(chunk.data(), inp_ptr + offset, step);
      ok = DesOrDes3CbcCryptSpan(alg, key, key_len, iv, std::span<std::uint8_t>(chunk.data(), step),
                                 encrypt);
      if (!ok) {
        break;
      }
      mem->CopyToGuest(out_ptr + offset, chunk.data(), step);
      offset += step;
    }
  }
  if (ok && feed_iv_ptr != 0U) {
    mem->CopyToGuest(feed_iv_ptr, iv.data(), iv.size());
  }
}

void PrepareHmacShaKeyBlock(const memory::Memory& mem, std::uint32_t key_ptr,
                            std::uint32_t key_size, std::array<std::uint8_t, 64>& out_k0) {
  out_k0.fill(0U);
  if (key_ptr == 0U || key_size == 0U) {
    return;
  }
  if (key_size <= out_k0.size()) {
    mem.CopyFromGuest(out_k0.data(), key_ptr, key_size);
    return;
  }
  GuestXeCryptShaState key_sha{};
  Sha1InitGuest(key_sha);
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < key_size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, key_size - offset);
    mem.CopyFromGuest(chunk.data(), key_ptr + offset, step);
    Sha1UpdateGuest(key_sha, chunk.data(), step);
    offset += step;
  }
  Sha1FinalGuest(key_sha, out_k0.data());
}

void PrepareHmacMd5KeyBlock(const memory::Memory& mem, std::uint32_t key_ptr,
                            std::uint32_t key_size, std::array<std::uint8_t, 64>& out_k0) {
  out_k0.fill(0U);
  if (key_ptr == 0U || key_size == 0U) {
    return;
  }
  if (key_size <= out_k0.size()) {
    mem.CopyFromGuest(out_k0.data(), key_ptr, key_size);
    return;
  }
  GuestXeCryptMd5State key_md5{};
  Md5InitGuest(key_md5);
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < key_size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, key_size - offset);
    mem.CopyFromGuest(chunk.data(), key_ptr + offset, step);
    Md5UpdateGuest(key_md5, chunk.data(), step);
    offset += step;
  }
  Md5FinalGuest(key_md5, out_k0.data());
}

void HmacShaInitFromKeyBlock(GuestXeCryptHmacShaState& s,
                             const std::array<std::uint8_t, 64>& k0) noexcept {
  std::array<std::uint8_t, 64> ipad{};
  std::array<std::uint8_t, 64> opad{};
  for (std::size_t i = 0U; i < 64U; ++i) {
    ipad[i] = static_cast<std::uint8_t>(k0[i] ^ 0x36U);
    opad[i] = static_cast<std::uint8_t>(k0[i] ^ 0x5CU);
  }
  Sha1InitGuest(s.sha_state[0]);
  Sha1UpdateGuest(s.sha_state[0], ipad.data(), ipad.size());
  Sha1InitGuest(s.sha_state[1]);
  Sha1UpdateGuest(s.sha_state[1], opad.data(), opad.size());
}

void HmacMd5InitFromKeyBlock(GuestXeCryptHmacMd5State& s,
                             const std::array<std::uint8_t, 64>& k0) noexcept {
  std::array<std::uint8_t, 64> ipad{};
  std::array<std::uint8_t, 64> opad{};
  for (std::size_t i = 0U; i < 64U; ++i) {
    ipad[i] = static_cast<std::uint8_t>(k0[i] ^ 0x36U);
    opad[i] = static_cast<std::uint8_t>(k0[i] ^ 0x5CU);
  }
  Md5InitGuest(s.md5_state[0]);
  Md5UpdateGuest(s.md5_state[0], ipad.data(), ipad.size());
  Md5InitGuest(s.md5_state[1]);
  Md5UpdateGuest(s.md5_state[1], opad.data(), opad.size());
}

}  // namespace

void XeCryptDesKey(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 1U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptDesState)) ||
      !IsGuestRangeReadable(*mem, key_ptr, 8U)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptDesState s{};
  mem->CopyFromGuest(s.key, key_ptr, sizeof(s.key));
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptDesEcb(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 2U);
  const bool encrypt = ArgU32(ctx, 3U) != 0U;
  if (mem == nullptr || !mem->IsInitialized() || !IsGuestRangeReadable(*mem, state_ptr, 8U) ||
      !IsGuestRangeReadable(*mem, inp_ptr, 8U) || !IsGuestRangeWritable(*mem, out_ptr, 8U)) {
    ReturnU32(ctx, 0U);
    return;
  }
  std::uint8_t key[8]{};
  std::uint8_t inp[8]{};
  std::uint8_t out[8]{};
  mem->CopyFromGuest(key, state_ptr, sizeof(key));
  mem->CopyFromGuest(inp, inp_ptr, sizeof(inp));
  std::size_t moved = 0U;
  const CCCryptorStatus st =
      CCCrypt(encrypt ? kCCEncrypt : kCCDecrypt, kCCAlgorithmDES, kCCOptionECBMode, key,
              kCCKeySizeDES, nullptr, inp, sizeof(inp), out, sizeof(out), &moved);
  if (st == kCCSuccess && moved == sizeof(out)) {
    mem->CopyToGuest(out_ptr, out, sizeof(out));
  }
  ReturnU32(ctx, 0U);
}

void XeCryptDesCbc(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t inp_size = ArgU32(ctx, 2U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t feed_iv_ptr = ArgGuestAddr(ctx, 4U);
  const bool encrypt = ArgU32(ctx, 5U) != 0U;
  if (mem != nullptr && mem->IsInitialized() && IsGuestRangeReadable(*mem, state_ptr, 8U)) {
    std::uint8_t key[8]{};
    mem->CopyFromGuest(key, state_ptr, sizeof(key));
    ExecuteDesOrDes3Cbc(mem, kCCAlgorithmDES, key, kCCKeySizeDES, inp_ptr, inp_size, out_ptr,
                        feed_iv_ptr, encrypt);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptDes3Key(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 1U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptDes3State)) ||
      !IsGuestRangeReadable(*mem, key_ptr, 24U)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptDes3State s{};
  std::uint8_t key24[24]{};
  mem->CopyFromGuest(key24, key_ptr, sizeof(key24));
  std::memcpy(s.des_state[0].key, key24 + 0U, 8U);
  std::memcpy(s.des_state[1].key, key24 + 8U, 8U);
  std::memcpy(s.des_state[2].key, key24 + 16U, 8U);
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptDes3Ecb(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 2U);
  const bool encrypt = ArgU32(ctx, 3U) != 0U;
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeReadable(*mem, state_ptr, sizeof(GuestXeCryptDes3State)) ||
      !IsGuestRangeReadable(*mem, inp_ptr, 8U) || !IsGuestRangeWritable(*mem, out_ptr, 8U)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptDes3State s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::uint8_t key24[24]{};
  std::memcpy(key24 + 0U, s.des_state[0].key, 8U);
  std::memcpy(key24 + 8U, s.des_state[1].key, 8U);
  std::memcpy(key24 + 16U, s.des_state[2].key, 8U);

  std::uint8_t inp[8]{};
  std::uint8_t out[8]{};
  mem->CopyFromGuest(inp, inp_ptr, sizeof(inp));
  std::size_t moved = 0U;
  const CCCryptorStatus st =
      CCCrypt(encrypt ? kCCEncrypt : kCCDecrypt, kCCAlgorithm3DES, kCCOptionECBMode, key24,
              kCCKeySize3DES, nullptr, inp, sizeof(inp), out, sizeof(out), &moved);
  if (st == kCCSuccess && moved == sizeof(out)) {
    mem->CopyToGuest(out_ptr, out, sizeof(out));
  }
  ReturnU32(ctx, 0U);
}

void XeCryptDes3Cbc(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t inp_size = ArgU32(ctx, 2U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t feed_iv_ptr = ArgGuestAddr(ctx, 4U);
  const bool encrypt = ArgU32(ctx, 5U) != 0U;
  if (mem != nullptr && mem->IsInitialized() &&
      IsGuestRangeReadable(*mem, state_ptr, sizeof(GuestXeCryptDes3State))) {
    GuestXeCryptDes3State s{};
    mem->CopyFromGuest(&s, state_ptr, sizeof(s));
    std::uint8_t key24[24]{};
    std::memcpy(key24 + 0U, s.des_state[0].key, 8U);
    std::memcpy(key24 + 8U, s.des_state[1].key, 8U);
    std::memcpy(key24 + 16U, s.des_state[2].key, 8U);
    ExecuteDesOrDes3Cbc(mem, kCCAlgorithm3DES, key24, kCCKeySize3DES, inp_ptr, inp_size, out_ptr,
                        feed_iv_ptr, encrypt);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptMd5Init(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  if (mem != nullptr && mem->IsInitialized() &&
      IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptMd5State))) {
    GuestXeCryptMd5State s{};
    Md5InitGuest(s);
    mem->CopyToGuest(state_ptr, &s, sizeof(s));
  }
  ReturnU32(ctx, 0U);
}

void XeCryptMd5Update(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t inp_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() || inp_size == 0U ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptMd5State)) ||
      !IsGuestRangeReadable(*mem, inp_ptr, inp_size)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptMd5State s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < inp_size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, inp_size - offset);
    mem->CopyFromGuest(chunk.data(), inp_ptr + offset, step);
    Md5UpdateGuest(s, chunk.data(), step);
    offset += step;
  }
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptMd5Final(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptMd5State))) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 16U) : 0U;
  if (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptMd5State s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::uint8_t digest[16]{};
  Md5FinalGuest(s, digest);
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptMd5(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t inp1 = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp1_size = ArgU32(ctx, 1U);
  const std::uint32_t inp2 = ArgGuestAddr(ctx, 2U);
  const std::uint32_t inp2_size = ArgU32(ctx, 3U);
  const std::uint32_t inp3 = ArgGuestAddr(ctx, 4U);
  const std::uint32_t inp3_size = ArgU32(ctx, 5U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 6U);
  const std::uint32_t out_size = ArgU32(ctx, 7U);

  const auto valid_in = [&](std::uint32_t ptr, std::uint32_t sz) noexcept {
    return (sz == 0U || ptr == 0U) || IsGuestRangeReadable(*mem, ptr, sz);
  };
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 16U) : 0U;
  if (!valid_in(inp1, inp1_size) || !valid_in(inp2, inp2_size) || !valid_in(inp3, inp3_size) ||
      (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out))) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestXeCryptMd5State s{};
  Md5InitGuest(s);
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  const auto feed = [&](std::uint32_t ptr, std::uint32_t size) {
    if (ptr == 0U || size == 0U) {
      return;
    }
    std::uint32_t offset = 0U;
    while (offset < size) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
      mem->CopyFromGuest(chunk.data(), ptr + offset, step);
      Md5UpdateGuest(s, chunk.data(), step);
      offset += step;
    }
  };
  feed(inp1, inp1_size);
  feed(inp2, inp2_size);
  feed(inp3, inp3_size);

  std::uint8_t digest[16]{};
  Md5FinalGuest(s, digest);
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptSha256Init(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  if (mem != nullptr && mem->IsInitialized() &&
      IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptSha256State))) {
    GuestXeCryptSha256State s{};
    Sha256InitGuest(s);
    mem->CopyToGuest(state_ptr, &s, sizeof(s));
  }
  ReturnU32(ctx, 0U);
}

void XeCryptSha256Update(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t inp_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() || inp_size == 0U ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptSha256State)) ||
      !IsGuestRangeReadable(*mem, inp_ptr, inp_size)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptSha256State s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < inp_size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, inp_size - offset);
    mem->CopyFromGuest(chunk.data(), inp_ptr + offset, step);
    Sha256UpdateGuest(s, chunk.data(), step);
    offset += step;
  }
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptSha256Final(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptSha256State))) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 32U) : 0U;
  if (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptSha256State s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::uint8_t digest[32]{};
  Sha256FinalGuest(s, digest);
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptSha256(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t inp1 = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp1_size = ArgU32(ctx, 1U);
  const std::uint32_t inp2 = ArgGuestAddr(ctx, 2U);
  const std::uint32_t inp2_size = ArgU32(ctx, 3U);
  const std::uint32_t inp3 = ArgGuestAddr(ctx, 4U);
  const std::uint32_t inp3_size = ArgU32(ctx, 5U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 6U);
  const std::uint32_t out_size = ArgU32(ctx, 7U);

  const auto valid_in = [&](std::uint32_t ptr, std::uint32_t sz) noexcept {
    return (sz == 0U || ptr == 0U) || IsGuestRangeReadable(*mem, ptr, sz);
  };
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 32U) : 0U;
  if (!valid_in(inp1, inp1_size) || !valid_in(inp2, inp2_size) || !valid_in(inp3, inp3_size) ||
      (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out))) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestXeCryptSha256State s{};
  Sha256InitGuest(s);
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  const auto feed = [&](std::uint32_t ptr, std::uint32_t size) {
    if (ptr == 0U || size == 0U) {
      return;
    }
    std::uint32_t offset = 0U;
    while (offset < size) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
      mem->CopyFromGuest(chunk.data(), ptr + offset, step);
      Sha256UpdateGuest(s, chunk.data(), step);
      offset += step;
    }
  };
  feed(inp1, inp1_size);
  feed(inp2, inp2_size);
  feed(inp3, inp3_size);

  std::uint8_t digest[32]{};
  Sha256FinalGuest(s, digest);
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptSha384Init(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  if (mem != nullptr && mem->IsInitialized() &&
      IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptSha512State))) {
    GuestXeCryptSha512State s{};
    Sha384InitGuest(s);
    mem->CopyToGuest(state_ptr, &s, sizeof(s));
  }
  ReturnU32(ctx, 0U);
}

void XeCryptSha384Update(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  XeCryptSha512Update(ks, ctx);
}

void XeCryptSha384Final(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptSha512State))) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 48U) : 0U;
  if (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptSha512State s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::uint8_t digest[48]{};
  Sha512FinalGuest(s, digest, 6U);
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptSha384(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t inp1 = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp1_size = ArgU32(ctx, 1U);
  const std::uint32_t inp2 = ArgGuestAddr(ctx, 2U);
  const std::uint32_t inp2_size = ArgU32(ctx, 3U);
  const std::uint32_t inp3 = ArgGuestAddr(ctx, 4U);
  const std::uint32_t inp3_size = ArgU32(ctx, 5U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 6U);
  const std::uint32_t out_size = ArgU32(ctx, 7U);

  const auto valid_in = [&](std::uint32_t ptr, std::uint32_t sz) noexcept {
    return (sz == 0U || ptr == 0U) || IsGuestRangeReadable(*mem, ptr, sz);
  };
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 48U) : 0U;
  if (!valid_in(inp1, inp1_size) || !valid_in(inp2, inp2_size) || !valid_in(inp3, inp3_size) ||
      (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out))) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestXeCryptSha512State s{};
  Sha384InitGuest(s);
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  const auto feed = [&](std::uint32_t ptr, std::uint32_t size) {
    if (ptr == 0U || size == 0U) {
      return;
    }
    std::uint32_t offset = 0U;
    while (offset < size) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
      mem->CopyFromGuest(chunk.data(), ptr + offset, step);
      Sha512UpdateGuest(s, chunk.data(), step);
      offset += step;
    }
  };
  feed(inp1, inp1_size);
  feed(inp2, inp2_size);
  feed(inp3, inp3_size);

  std::uint8_t digest[48]{};
  Sha512FinalGuest(s, digest, 6U);
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptSha512Init(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  if (mem != nullptr && mem->IsInitialized() &&
      IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptSha512State))) {
    GuestXeCryptSha512State s{};
    Sha512InitGuest(s);
    mem->CopyToGuest(state_ptr, &s, sizeof(s));
  }
  ReturnU32(ctx, 0U);
}

void XeCryptSha512Update(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t inp_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() || inp_size == 0U ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptSha512State)) ||
      !IsGuestRangeReadable(*mem, inp_ptr, inp_size)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptSha512State s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < inp_size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, inp_size - offset);
    mem->CopyFromGuest(chunk.data(), inp_ptr + offset, step);
    Sha512UpdateGuest(s, chunk.data(), step);
    offset += step;
  }
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptSha512Final(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptSha512State))) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 64U) : 0U;
  if (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptSha512State s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::uint8_t digest[64]{};
  Sha512FinalGuest(s, digest, 8U);
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptSha512(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t inp1 = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp1_size = ArgU32(ctx, 1U);
  const std::uint32_t inp2 = ArgGuestAddr(ctx, 2U);
  const std::uint32_t inp2_size = ArgU32(ctx, 3U);
  const std::uint32_t inp3 = ArgGuestAddr(ctx, 4U);
  const std::uint32_t inp3_size = ArgU32(ctx, 5U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 6U);
  const std::uint32_t out_size = ArgU32(ctx, 7U);

  const auto valid_in = [&](std::uint32_t ptr, std::uint32_t sz) noexcept {
    return (sz == 0U || ptr == 0U) || IsGuestRangeReadable(*mem, ptr, sz);
  };
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 64U) : 0U;
  if (!valid_in(inp1, inp1_size) || !valid_in(inp2, inp2_size) || !valid_in(inp3, inp3_size) ||
      (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out))) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestXeCryptSha512State s{};
  Sha512InitGuest(s);
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  const auto feed = [&](std::uint32_t ptr, std::uint32_t size) {
    if (ptr == 0U || size == 0U) {
      return;
    }
    std::uint32_t offset = 0U;
    while (offset < size) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
      mem->CopyFromGuest(chunk.data(), ptr + offset, step);
      Sha512UpdateGuest(s, chunk.data(), step);
      offset += step;
    }
  };
  feed(inp1, inp1_size);
  feed(inp2, inp2_size);
  feed(inp3, inp3_size);

  std::uint8_t digest[64]{};
  Sha512FinalGuest(s, digest, 8U);
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptHmacMd5Init(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t key_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptHmacMd5State)) ||
      (key_size > 0U && key_ptr != 0U && !IsGuestRangeReadable(*mem, key_ptr, key_size))) {
    ReturnU32(ctx, 0U);
    return;
  }
  std::array<std::uint8_t, 64> k0{};
  PrepareHmacMd5KeyBlock(*mem, key_ptr, key_size, k0);
  GuestXeCryptHmacMd5State s{};
  HmacMd5InitFromKeyBlock(s, k0);
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptHmacMd5Update(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t inp_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() || inp_size == 0U ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptHmacMd5State)) ||
      !IsGuestRangeReadable(*mem, inp_ptr, inp_size)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptHmacMd5State s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < inp_size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, inp_size - offset);
    mem->CopyFromGuest(chunk.data(), inp_ptr + offset, step);
    Md5UpdateGuest(s.md5_state[0], chunk.data(), step);
    offset += step;
  }
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptHmacMd5Final(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptHmacMd5State))) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 16U) : 0U;
  if (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptHmacMd5State s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::uint8_t inner_digest[16]{};
  Md5FinalGuest(s.md5_state[0], inner_digest);
  Md5UpdateGuest(s.md5_state[1], inner_digest, sizeof(inner_digest));
  std::uint8_t mac[16]{};
  Md5FinalGuest(s.md5_state[1], mac);
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, mac, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptHmacMd5(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t key_size = ArgU32(ctx, 1U);
  const std::uint32_t inp1 = ArgGuestAddr(ctx, 2U);
  const std::uint32_t inp1_size = ArgU32(ctx, 3U);
  const std::uint32_t inp2 = ArgGuestAddr(ctx, 4U);
  const std::uint32_t inp2_size = ArgU32(ctx, 5U);
  const std::uint32_t inp3 = ArgGuestAddr(ctx, 6U);
  const std::uint32_t inp3_size = ArgU32(ctx, 7U);
  const std::uint32_t out_ptr = ArgU32(*mem, ctx, 8U);
  const std::uint32_t out_size = ArgU32(*mem, ctx, 9U);

  const auto valid_in = [&](std::uint32_t ptr, std::uint32_t sz) noexcept {
    return (sz == 0U || ptr == 0U) || IsGuestRangeReadable(*mem, ptr, sz);
  };
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 16U) : 0U;
  if (!valid_in(key_ptr, key_size) || !valid_in(inp1, inp1_size) || !valid_in(inp2, inp2_size) ||
      !valid_in(inp3, inp3_size) ||
      (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out))) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::array<std::uint8_t, 64> k0{};
  PrepareHmacMd5KeyBlock(*mem, key_ptr, key_size, k0);
  GuestXeCryptHmacMd5State s{};
  HmacMd5InitFromKeyBlock(s, k0);

  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  const auto feed = [&](std::uint32_t ptr, std::uint32_t size) {
    if (ptr == 0U || size == 0U) {
      return;
    }
    std::uint32_t offset = 0U;
    while (offset < size) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
      mem->CopyFromGuest(chunk.data(), ptr + offset, step);
      Md5UpdateGuest(s.md5_state[0], chunk.data(), step);
      offset += step;
    }
  };
  feed(inp1, inp1_size);
  feed(inp2, inp2_size);
  feed(inp3, inp3_size);

  std::uint8_t inner_digest[16]{};
  Md5FinalGuest(s.md5_state[0], inner_digest);
  Md5UpdateGuest(s.md5_state[1], inner_digest, sizeof(inner_digest));
  std::uint8_t mac[16]{};
  Md5FinalGuest(s.md5_state[1], mac);
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, mac, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptHmacShaInit(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t key_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptHmacShaState)) ||
      (key_size > 0U && key_ptr != 0U && !IsGuestRangeReadable(*mem, key_ptr, key_size))) {
    ReturnU32(ctx, 0U);
    return;
  }
  std::array<std::uint8_t, 64> k0{};
  PrepareHmacShaKeyBlock(*mem, key_ptr, key_size, k0);
  GuestXeCryptHmacShaState s{};
  HmacShaInitFromKeyBlock(s, k0);
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptHmacShaUpdate(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t inp_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() || inp_size == 0U ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptHmacShaState)) ||
      !IsGuestRangeReadable(*mem, inp_ptr, inp_size)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptHmacShaState s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < inp_size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, inp_size - offset);
    mem->CopyFromGuest(chunk.data(), inp_ptr + offset, step);
    Sha1UpdateGuest(s.sha_state[0], chunk.data(), step);
    offset += step;
  }
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptHmacShaFinal(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptHmacShaState))) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 20U) : 0U;
  if (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptHmacShaState s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::uint8_t inner_digest[20]{};
  Sha1FinalGuest(s.sha_state[0], inner_digest);
  Sha1UpdateGuest(s.sha_state[1], inner_digest, sizeof(inner_digest));
  std::uint8_t mac[20]{};
  Sha1FinalGuest(s.sha_state[1], mac);
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, mac, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptHmacShaVerify(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t key_size = ArgU32(ctx, 1U);
  const std::uint32_t inp1 = ArgGuestAddr(ctx, 2U);
  const std::uint32_t inp1_size = ArgU32(ctx, 3U);
  const std::uint32_t inp2 = ArgGuestAddr(ctx, 4U);
  const std::uint32_t inp2_size = ArgU32(ctx, 5U);
  const std::uint32_t inp3 = ArgGuestAddr(ctx, 6U);
  const std::uint32_t inp3_size = ArgU32(ctx, 7U);
  const std::uint32_t ver_ptr = ArgU32(*mem, ctx, 8U);
  const std::uint32_t ver_size = ArgU32(*mem, ctx, 9U);

  const auto valid_in = [&](std::uint32_t ptr, std::uint32_t sz) noexcept {
    return (sz == 0U || ptr == 0U) || IsGuestRangeReadable(*mem, ptr, sz);
  };
  const std::uint32_t cmp_len = std::min<std::uint32_t>(ver_size, 20U);
  if (cmp_len == 0U || ver_ptr == 0U || !valid_in(key_ptr, key_size) ||
      !valid_in(inp1, inp1_size) || !valid_in(inp2, inp2_size) || !valid_in(inp3, inp3_size) ||
      !IsGuestRangeReadable(*mem, ver_ptr, cmp_len)) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::array<std::uint8_t, 64> k0{};
  PrepareHmacShaKeyBlock(*mem, key_ptr, key_size, k0);
  GuestXeCryptHmacShaState s{};
  HmacShaInitFromKeyBlock(s, k0);

  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  const auto feed = [&](std::uint32_t ptr, std::uint32_t size) {
    if (ptr == 0U || size == 0U) {
      return;
    }
    std::uint32_t offset = 0U;
    while (offset < size) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
      mem->CopyFromGuest(chunk.data(), ptr + offset, step);
      Sha1UpdateGuest(s.sha_state[0], chunk.data(), step);
      offset += step;
    }
  };
  feed(inp1, inp1_size);
  feed(inp2, inp2_size);
  feed(inp3, inp3_size);

  std::uint8_t inner_digest[20]{};
  Sha1FinalGuest(s.sha_state[0], inner_digest);
  Sha1UpdateGuest(s.sha_state[1], inner_digest, sizeof(inner_digest));
  std::uint8_t mac[20]{};
  Sha1FinalGuest(s.sha_state[1], mac);

  std::uint8_t expected[20]{};
  mem->CopyFromGuest(expected, ver_ptr, cmp_len);
  std::uint8_t diff = 0U;
  for (std::uint32_t i = 0U; i < cmp_len; ++i) {
    diff |= static_cast<std::uint8_t>(mac[i] ^ expected[i]);
  }
  ReturnU32(ctx, (diff == 0U) ? 1U : 0U);
}

void XeCryptRc4Key(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t key_size = ArgU32(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || key_size == 0U ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptRc4State)) ||
      !IsGuestRangeReadable(*mem, key_ptr, key_size)) {
    ReturnU32(ctx, 0U);
    return;
  }

  // RC4 KSA indexes `key[i % key_size]` strictly for `i in [0, 255]`, so at most 256 key bytes
  // are ever consumed.
  const std::uint32_t eff_key_len = std::min<std::uint32_t>(key_size, 256U);
  std::array<std::uint8_t, 256> key{};
  mem->CopyFromGuest(key.data(), key_ptr, eff_key_len);

  std::array<std::uint8_t, 256> s{};
  Rc4InitState(s, key.data(), eff_key_len);

  GuestXeCryptRc4State rc4{};
  std::memcpy(rc4.s, s.data(), sizeof(rc4.s));
  rc4.i = 0U;
  rc4.j = 0U;
  mem->CopyToGuest(state_ptr, &rc4, sizeof(rc4));
  ReturnU32(ctx, 0U);
}

void XeCryptRc4Ecb(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t buf_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t size = ArgU32(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || size == 0U ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptRc4State)) ||
      !IsGuestRangeWritable(*mem, buf_ptr, size)) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestXeCryptRc4State rc4{};
  mem->CopyFromGuest(&rc4, state_ptr, sizeof(rc4));
  std::array<std::uint8_t, 256> s{};
  std::memcpy(s.data(), rc4.s, sizeof(rc4.s));

  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
    mem->CopyFromGuest(chunk.data(), buf_ptr + offset, step);
    Rc4XorBytes(s, rc4.i, rc4.j, chunk.data(), step);
    mem->CopyToGuest(buf_ptr + offset, chunk.data(), step);
    offset += step;
  }

  std::memcpy(rc4.s, s.data(), sizeof(rc4.s));
  mem->CopyToGuest(state_ptr, &rc4, sizeof(rc4));
  ReturnU32(ctx, 0U);
}

void XeCryptRc4(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t key_size = ArgU32(ctx, 1U);
  const std::uint32_t buf_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t size = ArgU32(ctx, 3U);

  if (mem == nullptr || !mem->IsInitialized() || key_size == 0U || size == 0U ||
      !IsGuestRangeReadable(*mem, key_ptr, key_size) ||
      !IsGuestRangeWritable(*mem, buf_ptr, size)) {
    ReturnU32(ctx, 0U);
    return;
  }

  const std::uint32_t eff_key_len = std::min<std::uint32_t>(key_size, 256U);
  std::array<std::uint8_t, 256> key{};
  mem->CopyFromGuest(key.data(), key_ptr, eff_key_len);

  std::array<std::uint8_t, 256> s{};
  Rc4InitState(s, key.data(), eff_key_len);
  std::uint8_t i_state = 0U;
  std::uint8_t j_state = 0U;

  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
    mem->CopyFromGuest(chunk.data(), buf_ptr + offset, step);
    Rc4XorBytes(s, i_state, j_state, chunk.data(), step);
    mem->CopyToGuest(buf_ptr + offset, chunk.data(), step);
    offset += step;
  }
  ReturnU32(ctx, 0U);
}

void XeCryptRandom(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t size = ArgU32(ctx, 1U);

  if (mem == nullptr || !mem->IsInitialized() || size == 0U ||
      !IsGuestRangeWritable(*mem, out_ptr, size)) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
    ::arc4random_buf(chunk.data(), step);
    mem->CopyToGuest(out_ptr + offset, chunk.data(), step);
    offset += step;
  }
  ReturnU32(ctx, 0U);
}

void XeCryptHmacSha(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnU32(ctx, 0U);
    return;
  }

  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t key_size = ArgU32(ctx, 1U);
  const std::uint32_t inp1 = ArgGuestAddr(ctx, 2U);
  const std::uint32_t inp1_size = ArgU32(ctx, 3U);
  const std::uint32_t inp2 = ArgGuestAddr(ctx, 4U);
  const std::uint32_t inp2_size = ArgU32(ctx, 5U);
  const std::uint32_t inp3 = ArgGuestAddr(ctx, 6U);
  const std::uint32_t inp3_size = ArgU32(ctx, 7U);
  const std::uint32_t out_ptr = ArgU32(*mem, ctx, 8U);
  const std::uint32_t out_size = ArgU32(*mem, ctx, 9U);

  const auto valid_in = [&](std::uint32_t ptr, std::uint32_t sz) noexcept {
    return (sz == 0U || ptr == 0U) || IsGuestRangeReadable(*mem, ptr, sz);
  };
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 20U) : 0U;
  if (!valid_in(key_ptr, key_size) || !valid_in(inp1, inp1_size) || !valid_in(inp2, inp2_size) ||
      !valid_in(inp3, inp3_size) ||
      (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out))) {
    ReturnU32(ctx, 0U);
    return;
  }

  // RFC 2104 bounded HMAC-SHA1 key preparation: keys > 64 bytes are hashed down to 20 bytes via
  // fixed 64 KiB chunk streaming so arbitrary guest key_size never allocates unbounded RAM.
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::array<std::uint8_t, 64> key_block{};
  std::size_t key_len = 0U;
  if (key_ptr != 0U && key_size > 0U) {
    if (key_size <= key_block.size()) {
      mem->CopyFromGuest(key_block.data(), key_ptr, key_size);
      key_len = key_size;
    } else {
      GuestXeCryptShaState key_sha{};
      Sha1InitGuest(key_sha);
      std::uint32_t offset = 0U;
      while (offset < key_size) {
        const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, key_size - offset);
        mem->CopyFromGuest(chunk.data(), key_ptr + offset, step);
        Sha1UpdateGuest(key_sha, chunk.data(), step);
        offset += step;
      }
      Sha1FinalGuest(key_sha, key_block.data());
      key_len = 20U;
    }
  }

  CCHmacContext hmac_ctx{};
  CCHmacInit(&hmac_ctx, kCCHmacAlgSHA1, key_block.data(), key_len);

  const auto feed = [&](std::uint32_t ptr, std::uint32_t size) {
    if (ptr == 0U || size == 0U) {
      return;
    }
    std::uint32_t offset = 0U;
    while (offset < size) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
      mem->CopyFromGuest(chunk.data(), ptr + offset, step);
      CCHmacUpdate(&hmac_ctx, chunk.data(), step);
      offset += step;
    }
  };
  feed(inp1, inp1_size);
  feed(inp2, inp2_size);
  feed(inp3, inp3_size);

  std::uint8_t mac[20]{};
  CCHmacFinal(&hmac_ctx, mac);
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, mac, copy_out);
  }
  ReturnU32(ctx, 0U);
}

namespace {

// Standard RFC 3447 / RFC 8017 SHA-1 PKCS#1 v1.5 ASN.1 DigestInfo prefixes (big-endian byte order).
// Type 0: full DigestInfo with ASN.1 NULL AlgorithmIdentifier parameter (15 bytes).
// Type 1: compact DigestInfo omitting optional NULL parameter (13 bytes).
// Type 2: raw hash with no ASN.1 OID prefix (0 bytes).
constexpr std::array<std::uint8_t, 15> k_pkcs1_sha1_prefix_type0 = {
    0x30U, 0x21U, 0x30U, 0x09U, 0x06U, 0x05U, 0x2BU, 0x0EU,
    0x03U, 0x02U, 0x1AU, 0x05U, 0x00U, 0x04U, 0x14U};
constexpr std::array<std::uint8_t, 13> k_pkcs1_sha1_prefix_type1 = {
    0x30U, 0x1FU, 0x30U, 0x07U, 0x06U, 0x05U, 0x2BU, 0x0EU, 0x03U, 0x02U, 0x1AU, 0x04U, 0x14U};

[[nodiscard]] bool BuildPkcs1Sha1BlockLe(const std::array<std::uint8_t, 20>& hash,
                                         std::uint32_t format_type, std::uint32_t sig_bytes,
                                         std::array<std::uint8_t, k_max_bignum_bytes>& out_le) {
  std::span<const std::uint8_t> prefix{};
  if (format_type == 0U) {
    prefix = k_pkcs1_sha1_prefix_type0;
  } else if (format_type == 1U) {
    prefix = k_pkcs1_sha1_prefix_type1;
  } else if (format_type != 2U) {
    return false;
  }

  // RFC 8017 §9.2 PKCS#1 v1.5 block (big-endian):
  //   0x00 || 0x01 || PS (>= 8 bytes of 0xFF) || 0x00 || prefix || hash(20).
  const std::size_t suffix_len = prefix.size() + hash.size();
  if (sig_bytes < suffix_len + 11U || sig_bytes > k_max_bignum_bytes) {
    return false;
  }

  std::array<std::uint8_t, k_max_bignum_bytes> be{};
  std::fill_n(be.begin(), sig_bytes, static_cast<std::uint8_t>(0xFFU));
  be[0] = 0x00U;
  be[1] = 0x01U;
  const std::size_t sep_pos = sig_bytes - suffix_len - 1U;
  be[sep_pos] = 0x00U;
  if (!prefix.empty()) {
    std::ranges::copy(prefix, be.begin() + static_cast<std::ptrdiff_t>(sep_pos + 1U));
  }
  std::ranges::copy(hash, be.begin() + static_cast<std::ptrdiff_t>(sep_pos + 1U + prefix.size()));

  // XeCrypt DwLe representation stores the exact byte-reversed big-endian PKCS#1 block.
  std::reverse_copy(be.begin(), be.begin() + static_cast<std::ptrdiff_t>(sig_bytes),
                    out_le.begin());
  return true;
}

[[nodiscard]] bool BigNumGe(const std::uint64_t* a, const std::uint64_t* b,
                            std::size_t count) noexcept {
  for (std::size_t i = count; i > 0U; --i) {
    const std::size_t idx = i - 1U;
    if (a[idx] != b[idx]) {
      return a[idx] > b[idx];
    }
  }
  return true;
}

void BigNumSubInPlace(std::uint64_t* a, const std::uint64_t* b, std::size_t count) noexcept {
  std::uint64_t borrow = 0ULL;
  for (std::size_t i = 0U; i < count; ++i) {
    const auto ai = static_cast<unsigned __int128>(a[i]);
    const unsigned __int128 bi =
        static_cast<unsigned __int128>(b[i]) + static_cast<unsigned __int128>(borrow);
    a[i] = static_cast<std::uint64_t>(ai - bi);
    borrow = (ai < bi) ? 1ULL : 0ULL;
  }
}

void BigNumReduceModInPlace(std::uint64_t* a, const std::uint64_t* n, std::size_t count) noexcept {
  if (!BigNumGe(a, n, count)) {
    return;
  }
  std::array<std::uint64_t, k_max_bignum_cqw> rem{};
  const std::size_t total_bits = count * 64U;
  for (std::size_t bit_idx = total_bits; bit_idx > 0U; --bit_idx) {
    const std::size_t b = bit_idx - 1U;
    const std::uint64_t next_bit = (a[b / 64U] >> (b % 64U)) & 1ULL;
    std::uint64_t carry = next_bit;
    for (std::size_t i = 0U; i < count; ++i) {
      const std::uint64_t next_carry = rem[i] >> 63U;
      rem[i] = (rem[i] << 1U) | carry;
      carry = next_carry;
    }
    if (carry != 0ULL || BigNumGe(rem.data(), n, count)) {
      BigNumSubInPlace(rem.data(), n, count);
    }
  }
  std::copy_n(rem.data(), count, a);
}

[[nodiscard]] std::uint64_t ComputeMontgomeryN0Prime(std::uint64_t n0) noexcept {
  // Newton-Raphson modular inverse mod 2^64 for odd n0: inv * n0 == 1 (mod 2^64).
  std::uint64_t inv = 1ULL;
  for (int i = 0; i < 6; ++i) {
    inv *= (2ULL - (n0 * inv));
  }
  return 0ULL - inv;
}

// CIOS Montgomery multiplication: computes (a * b * R^-1) mod n where R = 2^(64*k), n odd.
void MontgomeryMultiplyFixed(const std::uint64_t* a, const std::uint64_t* b, const std::uint64_t* n,
                             std::size_t k, std::uint64_t n0_prime,
                             std::array<std::uint64_t, k_max_bignum_cqw + 2U>& scratch,
                             std::uint64_t* out) noexcept {
  std::fill_n(scratch.begin(), k + 2U, 0ULL);

  for (std::size_t i = 0U; i < k; ++i) {
    const auto ai = static_cast<unsigned __int128>(a[i]);
    unsigned __int128 carry = 0U;
    for (std::size_t j = 0U; j < k; ++j) {
      const unsigned __int128 sum = static_cast<unsigned __int128>(scratch[j]) +
                                    (ai * static_cast<unsigned __int128>(b[j])) + carry;
      scratch[j] = static_cast<std::uint64_t>(sum);
      carry = sum >> 64U;
    }
    const unsigned __int128 top = static_cast<unsigned __int128>(scratch[k]) + carry;
    scratch[k] = static_cast<std::uint64_t>(top);
    scratch[k + 1U] = static_cast<std::uint64_t>(top >> 64U);

    const std::uint64_t m = scratch[0] * n0_prime;
    const auto m128 = static_cast<unsigned __int128>(m);
    const unsigned __int128 sum0 =
        static_cast<unsigned __int128>(scratch[0]) + (m128 * static_cast<unsigned __int128>(n[0]));
    carry = sum0 >> 64U;
    for (std::size_t j = 1U; j < k; ++j) {
      const unsigned __int128 sum = static_cast<unsigned __int128>(scratch[j]) +
                                    (m128 * static_cast<unsigned __int128>(n[j])) + carry;
      scratch[j - 1U] = static_cast<std::uint64_t>(sum);
      carry = sum >> 64U;
    }
    const unsigned __int128 sk = static_cast<unsigned __int128>(scratch[k]) + carry;
    scratch[k - 1U] = static_cast<std::uint64_t>(sk);
    scratch[k] = scratch[k + 1U] + static_cast<std::uint64_t>(sk >> 64U);
    scratch[k + 1U] = 0ULL;
  }

  if (scratch[k] != 0ULL || BigNumGe(scratch.data(), n, k)) {
    BigNumSubInPlace(scratch.data(), n, k);
  }
  std::copy_n(scratch.data(), k, out);
}

// Fixed-buffer modular exponentiation `out = base^exp mod n` in QwNe limb order (odd n > 1,
// base < n, cqw <= 64). Zero heap allocations (`[S7-KRN-03]` / `[S7-KRN-05]`).
void ModExpMontgomeryFixed(const std::uint64_t* base_limbs, const std::uint64_t* exp_limbs,
                           std::size_t exp_count, const std::uint64_t* n_limbs, std::size_t cqw,
                           std::uint64_t* out_limbs) noexcept {
  std::fill_n(out_limbs, cqw, 0ULL);

  // Locate the highest non-zero bit of the exponent.
  std::size_t highest_bit = 0U;
  bool exp_is_zero = true;
  for (std::size_t idx = exp_count; idx > 0U; --idx) {
    const std::uint64_t word = exp_limbs[idx - 1U];
    if (word != 0ULL) {
      highest_bit = ((idx - 1U) * 64U) + (63U - static_cast<std::size_t>(std::countl_zero(word)));
      exp_is_zero = false;
      break;
    }
  }
  if (exp_is_zero) {
    out_limbs[0] = 1ULL;
    return;
  }

  const std::uint64_t n0_prime = ComputeMontgomeryN0Prime(n_limbs[0]);

  // Compute R^2 mod n = 2^(128 * cqw) mod n via repeated modular doubling.
  std::array<std::uint64_t, k_max_bignum_cqw> r2{};
  r2[0] = 1ULL;
  const std::size_t double_steps = cqw * 128U;
  for (std::size_t step = 0U; step < double_steps; ++step) {
    std::uint64_t carry = 0ULL;
    for (std::size_t i = 0U; i < cqw; ++i) {
      const std::uint64_t next_carry = r2[i] >> 63U;
      r2[i] = (r2[i] << 1U) | carry;
      carry = next_carry;
    }
    if (carry != 0ULL || BigNumGe(r2.data(), n_limbs, cqw)) {
      BigNumSubInPlace(r2.data(), n_limbs, cqw);
    }
  }

  std::array<std::uint64_t, k_max_bignum_cqw + 2U> scratch{};
  std::array<std::uint64_t, k_max_bignum_cqw> one{};
  one[0] = 1ULL;
  std::array<std::uint64_t, k_max_bignum_cqw> base_m{};
  std::array<std::uint64_t, k_max_bignum_cqw> acc_m{};
  std::array<std::uint64_t, k_max_bignum_cqw> tmp{};

  MontgomeryMultiplyFixed(base_limbs, r2.data(), n_limbs, cqw, n0_prime, scratch, base_m.data());
  MontgomeryMultiplyFixed(one.data(), r2.data(), n_limbs, cqw, n0_prime, scratch, acc_m.data());

  for (std::size_t bit = 0U; bit <= highest_bit; ++bit) {
    if (((exp_limbs[bit / 64U] >> (bit % 64U)) & 1ULL) != 0ULL) {
      MontgomeryMultiplyFixed(acc_m.data(), base_m.data(), n_limbs, cqw, n0_prime, scratch,
                              tmp.data());
      acc_m = tmp;
    }
    if (bit < highest_bit) {
      MontgomeryMultiplyFixed(base_m.data(), base_m.data(), n_limbs, cqw, n0_prime, scratch,
                              tmp.data());
      base_m = tmp;
    }
  }

  MontgomeryMultiplyFixed(acc_m.data(), one.data(), n_limbs, cqw, n0_prime, scratch, out_limbs);
}

[[nodiscard]] bool IsValidOddModulusGtOne(const std::uint64_t* n_limbs, std::size_t cqw) noexcept {
  if (cqw == 0U || (n_limbs[0] & 1ULL) == 0ULL) {
    return false;
  }
  if (n_limbs[0] > 1ULL) {
    return true;
  }
  for (std::size_t i = 1U; i < cqw; ++i) {
    if (n_limbs[i] != 0ULL) {
      return true;
    }
  }
  return false;
}

}  // namespace

void XeCryptBnDwLePkcs1Format(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t hash_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t format_type = ArgU32(ctx, 1U);
  const std::uint32_t sig_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t sig_bytes = ArgU32(ctx, 3U);

  if (mem == nullptr || !mem->IsInitialized() || sig_bytes == 0U ||
      sig_bytes > k_max_bignum_bytes || !IsGuestRangeReadable(*mem, hash_ptr, 20U) ||
      !IsGuestRangeWritable(*mem, sig_ptr, sig_bytes)) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::array<std::uint8_t, 20> hash{};
  mem->CopyFromGuest(hash.data(), hash_ptr, hash.size());

  std::array<std::uint8_t, k_max_bignum_bytes> block_le{};
  if (!BuildPkcs1Sha1BlockLe(hash, format_type, sig_bytes, block_le)) {
    ReturnU32(ctx, 0U);
    return;
  }
  mem->CopyToGuest(sig_ptr, block_le.data(), sig_bytes);
  ReturnU32(ctx, 0U);
}

void XeCryptBnDwLePkcs1Verify(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t hash_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t sig_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t sig_bytes = ArgU32(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || sig_bytes < 31U ||
      sig_bytes > k_max_bignum_bytes || !IsGuestRangeReadable(*mem, hash_ptr, 20U) ||
      !IsGuestRangeReadable(*mem, sig_ptr, sig_bytes)) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::array<std::uint8_t, 20> hash{};
  mem->CopyFromGuest(hash.data(), hash_ptr, hash.size());

  std::array<std::uint8_t, k_max_bignum_bytes> actual{};
  mem->CopyFromGuest(actual.data(), sig_ptr, sig_bytes);

  std::array<std::uint8_t, k_max_bignum_bytes> expected{};
  for (std::uint32_t format_type = 0U; format_type <= 2U; ++format_type) {
    if (!BuildPkcs1Sha1BlockLe(hash, format_type, sig_bytes, expected)) {
      continue;
    }
    std::uint8_t diff = 0U;
    for (std::uint32_t i = 0U; i < sig_bytes; ++i) {
      diff |= static_cast<std::uint8_t>(actual[i] ^ expected[i]);
    }
    if (diff == 0U) {
      ReturnU32(ctx, 1U);
      return;
    }
  }
  ReturnU32(ctx, 0U);
}

void XeCryptBnQw_SwapDwQwLeBe(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t src_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t dst_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t cqw = ArgU32(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || cqw == 0U || cqw > k_max_bignum_cqw) {
    return;
  }
  const std::uint32_t byte_len = cqw * 8U;
  if (!IsGuestRangeReadable(*mem, src_ptr, byte_len) ||
      !IsGuestRangeWritable(*mem, dst_ptr, byte_len)) {
    return;
  }

  std::array<std::uint8_t, k_max_bignum_bytes> buf{};
  mem->CopyFromGuest(buf.data(), src_ptr, byte_len);
  for (std::uint32_t i = 0U; i < cqw; ++i) {
    const std::ptrdiff_t off = static_cast<std::ptrdiff_t>(i) * 8;
    std::reverse(buf.begin() + off, buf.begin() + off + 8);
  }
  mem->CopyToGuest(dst_ptr, buf.data(), byte_len);
}

void XeCryptBnQwNeModExp(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t dst_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t base_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t exp_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t mod_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t cqw = ArgU32(ctx, 4U);

  if (mem == nullptr || !mem->IsInitialized() || cqw == 0U || cqw > k_max_bignum_cqw) {
    ReturnU32(ctx, 0U);
    return;
  }

  const std::uint32_t byte_len = cqw * 8U;
  if (!IsGuestRangeWritable(*mem, dst_ptr, byte_len) ||
      !IsGuestRangeReadable(*mem, base_ptr, byte_len) ||
      !IsGuestRangeReadable(*mem, exp_ptr, byte_len) ||
      !IsGuestRangeReadable(*mem, mod_ptr, byte_len)) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::array<std::uint64_t, k_max_bignum_cqw> b{};
  std::array<std::uint64_t, k_max_bignum_cqw> e{};
  std::array<std::uint64_t, k_max_bignum_cqw> m{};
  for (std::uint32_t i = 0U; i < cqw; ++i) {
    b[i] = mem->Read<std::uint64_t>(base_ptr + (i * 8U));
    e[i] = mem->Read<std::uint64_t>(exp_ptr + (i * 8U));
    m[i] = mem->Read<std::uint64_t>(mod_ptr + (i * 8U));
  }

  if (!IsValidOddModulusGtOne(m.data(), cqw)) {
    ReturnU32(ctx, 0U);
    return;
  }

  BigNumReduceModInPlace(b.data(), m.data(), cqw);

  std::array<std::uint64_t, k_max_bignum_cqw> result{};
  ModExpMontgomeryFixed(b.data(), e.data(), cqw, m.data(), cqw, result.data());

  for (std::uint32_t i = 0U; i < cqw; ++i) {
    mem->Write<std::uint64_t>(dst_ptr + (i * 8U), result[i]);
  }
  ReturnU32(ctx, 1U);
}

void XeCryptBnQwNeRsaPubCrypt(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t src_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t dst_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t rsa_ptr = ArgGuestAddr(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || !IsGuestRangeReadable(*mem, rsa_ptr, 16U)) {
    ReturnU32(ctx, 0U);
    return;
  }

  const auto cqw = mem->Read<std::uint32_t>(rsa_ptr + 0U);
  const auto pub_exp = mem->Read<std::uint32_t>(rsa_ptr + 4U);
  if (cqw == 0U || cqw > k_max_bignum_cqw) {
    ReturnU32(ctx, 0U);
    return;
  }

  const std::uint32_t byte_len = cqw * 8U;
  if (!IsGuestRangeReadable(*mem, src_ptr, byte_len) ||
      !IsGuestRangeWritable(*mem, dst_ptr, byte_len) ||
      !IsGuestRangeReadable(*mem, rsa_ptr + 16U, byte_len)) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::array<std::uint64_t, k_max_bignum_cqw> a{};
  std::array<std::uint64_t, k_max_bignum_cqw> n{};
  for (std::uint32_t i = 0U; i < cqw; ++i) {
    a[i] = mem->Read<std::uint64_t>(src_ptr + (i * 8U));
    n[i] = mem->Read<std::uint64_t>(rsa_ptr + 16U + (i * 8U));
  }

  // RSA modulus must be odd (> 1) and input message must satisfy 0 <= a < n.
  if (!IsValidOddModulusGtOne(n.data(), cqw) || BigNumGe(a.data(), n.data(), cqw)) {
    ReturnU32(ctx, 0U);
    return;
  }

  const auto exp_word = static_cast<std::uint64_t>(pub_exp);
  std::array<std::uint64_t, k_max_bignum_cqw> result{};
  ModExpMontgomeryFixed(a.data(), &exp_word, 1U, n.data(), cqw, result.data());

  for (std::uint32_t i = 0U; i < cqw; ++i) {
    mem->Write<std::uint64_t>(dst_ptr + (i * 8U), result[i]);
  }
  ReturnU32(ctx, 1U);
}

void XeCryptBnQwBeSigVerify(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t sig_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t hash_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t salt_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t rsa_ptr = ArgGuestAddr(ctx, 3U);

  constexpr std::uint32_t k_sig_cqw = 32U;
  constexpr std::uint32_t k_sig_bytes = k_sig_cqw * 8U;  // 256 bytes (RSA-2048 XECRYPT_SIG)

  if (mem == nullptr || !mem->IsInitialized() || !IsGuestRangeReadable(*mem, rsa_ptr, 16U)) {
    ReturnU32(ctx, 0U);
    return;
  }

  const auto cqw = mem->Read<std::uint32_t>(rsa_ptr + 0U);
  const auto pub_exp = mem->Read<std::uint32_t>(rsa_ptr + 4U);
  if (cqw != k_sig_cqw || !IsGuestRangeReadable(*mem, sig_ptr, k_sig_bytes) ||
      !IsGuestRangeReadable(*mem, hash_ptr, 20U) || !IsGuestRangeReadable(*mem, salt_ptr, 10U) ||
      !IsGuestRangeReadable(*mem, rsa_ptr + 16U, k_sig_bytes)) {
    ReturnU32(ctx, 0U);
    return;
  }

  // Convert big-endian XECRYPT_SIG (MSW first) -> QwNe limbs (LSW first) for Montgomery RSA.
  std::array<std::uint64_t, k_sig_cqw> a{};
  std::array<std::uint64_t, k_sig_cqw> n{};
  for (std::uint32_t i = 0U; i < k_sig_cqw; ++i) {
    a[k_sig_cqw - 1U - i] = mem->Read<std::uint64_t>(sig_ptr + (i * 8U));
    n[i] = mem->Read<std::uint64_t>(rsa_ptr + 16U + (i * 8U));
  }

  if (!IsValidOddModulusGtOne(n.data(), k_sig_cqw) || BigNumGe(a.data(), n.data(), k_sig_cqw)) {
    ReturnU32(ctx, 0U);
    return;
  }

  const auto exp_word = static_cast<std::uint64_t>(pub_exp);
  std::array<std::uint64_t, k_sig_cqw> decrypted{};
  ModExpMontgomeryFixed(a.data(), &exp_word, 1U, n.data(), k_sig_cqw, decrypted.data());

  // Reconstruct big-endian 256-byte decrypted XECRYPT_SIG block.
  std::array<std::uint8_t, k_sig_bytes> sig{};
  for (std::uint32_t i = 0U; i < k_sig_cqw; ++i) {
    base::StoreBigEndian<std::uint64_t>(sig.data() + (i * 8U), decrypted[k_sig_cqw - 1U - i]);
  }

  // Verify XECRYPT_SIG structure:
  //   [0x00..0xDF] = 224 zero pad bytes (after RC4 unmask + sig[0] &= 0x7F)
  //   [0xE0]       = 0x01 marker
  //   [0xE1..0xEA] = 10-byte salt
  //   [0xEB..0xFE] = 20-byte SHA-1(8 zero bytes || pbHash[20] || pbSalt[10])
  //   [0xFF]       = 0xBC trailer
  if (sig[0xFFU] != 0xBCU) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::array<std::uint8_t, 20> embedded_hash{};
  std::memcpy(embedded_hash.data(), sig.data() + 0xEBU, embedded_hash.size());

  std::array<std::uint8_t, 256> rc4_s{};
  Rc4InitState(rc4_s, embedded_hash.data(), embedded_hash.size());
  std::uint8_t rc4_i = 0U;
  std::uint8_t rc4_j = 0U;
  Rc4XorBytes(rc4_s, rc4_i, rc4_j, sig.data(), 0xEBU);
  sig[0] &= 0x7FU;

  std::array<std::uint8_t, 20> input_hash{};
  std::array<std::uint8_t, 10> input_salt{};
  mem->CopyFromGuest(input_hash.data(), hash_ptr, input_hash.size());
  mem->CopyFromGuest(input_salt.data(), salt_ptr, input_salt.size());

  std::array<std::uint8_t, 38> hash_input{};
  std::memcpy(hash_input.data() + 8U, input_hash.data(), input_hash.size());
  std::memcpy(hash_input.data() + 28U, input_salt.data(), input_salt.size());

  GuestXeCryptShaState sha{};
  Sha1InitGuest(sha);
  Sha1UpdateGuest(sha, hash_input.data(), hash_input.size());
  std::array<std::uint8_t, 20> expected_hash{};
  Sha1FinalGuest(sha, expected_hash.data());

  std::uint8_t diff = 0U;
  for (std::size_t i = 0U; i < 0xE0U; ++i) {
    diff |= sig[i];
  }
  diff |= static_cast<std::uint8_t>(sig[0xE0U] ^ 0x01U);
  for (std::size_t i = 0U; i < input_salt.size(); ++i) {
    diff |= static_cast<std::uint8_t>(sig[0xE1U + i] ^ input_salt[i]);
  }
  for (std::size_t i = 0U; i < expected_hash.size(); ++i) {
    diff |= static_cast<std::uint8_t>(embedded_hash[i] ^ expected_hash[i]);
  }
  ReturnU32(ctx, (diff == 0U) ? 1U : 0U);
}

// ============================================================================
// High-Frequency Retail SEH, Wide-Format RTL, XEX Header & XeKeys Helpers
// ============================================================================

void RtlCompareStringN(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t s1_ptr = ArgGuestAddr(ctx, 0U);
  const auto s1_len_raw = static_cast<std::int32_t>(ArgU32(ctx, 1U));
  const std::uint32_t s2_ptr = ArgGuestAddr(ctx, 2U);
  const auto s2_len_raw = static_cast<std::int32_t>(ArgU32(ctx, 3U));
  const bool case_insensitive = ArgU32(ctx, 4U) != 0U;

  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnU32(ctx, 0U);
    return;
  }

  const auto read_bounded = [&](std::uint32_t ptr, std::int32_t len_raw) -> std::string {
    if (ptr == 0U) {
      return {};
    }
    if (len_raw < 0) {
      return ReadGuestString(*mem, ptr, 4096U);
    }
    const std::size_t n = std::min<std::size_t>(static_cast<std::size_t>(len_raw), 4096U);
    std::string out(n, '\0');
    mem->CopyFromGuest(out.data(), ptr, n);
    if (const std::size_t nul = out.find('\0'); nul != std::string::npos) {
      out.resize(nul);
    }
    return out;
  };

  const std::string a = read_bounded(s1_ptr, s1_len_raw);
  const std::string b = read_bounded(s2_ptr, s2_len_raw);
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0U; i < n; ++i) {
    auto ca = static_cast<unsigned char>(a[i]);
    auto cb = static_cast<unsigned char>(b[i]);
    if (case_insensitive) {
      ca = static_cast<unsigned char>(std::toupper(ca));
      cb = static_cast<unsigned char>(std::toupper(cb));
    }
    if (ca != cb) {
      ReturnS32(ctx, static_cast<std::int32_t>(ca) - static_cast<std::int32_t>(cb));
      return;
    }
  }
  ReturnS32(ctx, static_cast<std::int32_t>(a.size()) - static_cast<std::int32_t>(b.size()));
}

void RtlUpcaseUnicodeChar(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  const auto ch = static_cast<std::uint16_t>(ArgU32(ctx, 0U) & 0xFFFFU);
  std::uint16_t upper = ch;
  if (ch >= u'a' && ch <= u'z') {
    upper = static_cast<std::uint16_t>(ch - (u'a' - u'A'));
  } else if (ch >= 0x00E0U && ch <= 0x00FEU && ch != 0x00F7U) {
    upper = static_cast<std::uint16_t>(ch - 0x20U);
  }
  ReturnU32(ctx, upper);
}

namespace {

constexpr std::uint32_t k_exception_unwinding = 0x00000002U;
constexpr std::uint32_t k_exception_exit_unwind = 0x00000004U;
constexpr std::uint32_t k_exception_target_unwind = 0x00000020U;
constexpr std::uint32_t k_status_unwind = 0xC0000027U;
constexpr std::uint32_t k_max_unwind_frames = 256U;
constexpr std::uint32_t k_max_single_frame_bytes = 16U * 1024U * 1024U;
constexpr std::uint32_t k_guest_ppc_context_bytes = 0x228U;
constexpr std::uint32_t k_guest_exception_record_bytes = 0x50U;
constexpr std::uint32_t k_guest_dispatcher_context_bytes = 0x20U;

[[nodiscard]] bool IsValidGuestStackAddress(const memory::Memory& mem,
                                            std::uint32_t addr) noexcept {
  if (addr < 0x10000U || (addr & 3U) != 0U) {
    return false;
  }
  return mem.shadow_page_table().LoadAddress(addr).IsAllocated();
}

[[nodiscard]] bool IsValidGuestCodeAddress(const KernelState& ks, const memory::Memory& mem,
                                           std::uint32_t addr) noexcept {
  if (addr < 0x10000U || (addr & 3U) != 0U) {
    return false;
  }
  if (ks.hle_dispatcher().IsThunkAddress(addr)) {
    return true;
  }
  if (ks.module_manager().FindModuleContainingAddress(addr) != nullptr) {
    return true;
  }
  if (const XexModule* exe = ks.executable_module();
      exe != nullptr && exe->ContainsGuestAddress(addr)) {
    return true;
  }
  return mem.shadow_page_table().LoadAddress(addr).IsAllocated();
}

[[nodiscard]] const PdataFunction* FindPdataEntry(const KernelState& ks, std::uint32_t pc,
                                                  const XexModule** out_module) noexcept {
  if (out_module != nullptr) {
    *out_module = nullptr;
  }
  const auto search_mod = [&](const XexModule* mod) noexcept -> const PdataFunction* {
    if (mod == nullptr) {
      return nullptr;
    }
    for (const PdataFunction& fn : mod->pdata_functions()) {
      if (fn.begin_address <= pc && pc < fn.end_address) {
        if (out_module != nullptr) {
          *out_module = mod;
        }
        return &fn;
      }
    }
    return nullptr;
  };

  if (const XexModule* mod = ks.module_manager().FindModuleContainingAddress(pc); mod != nullptr) {
    if (const PdataFunction* hit = search_mod(mod); hit != nullptr) {
      return hit;
    }
  }
  return search_mod(ks.executable_module());
}

[[nodiscard]] std::uint32_t ReadSavedLrFromGuestFrame(const KernelState& ks,
                                                      const memory::Memory& mem,
                                                      std::uint32_t caller_sp) noexcept {
  if (caller_sp >= 8U && IsValidGuestStackAddress(mem, caller_sp - 8U)) {
    const auto hi32 = mem.Read<std::uint32_t>(caller_sp - 8U);
    const auto lo32 = mem.Read<std::uint32_t>(caller_sp - 4U);
    // Xenon 32-bit `stw r12, -8(r1)` places the 32-bit PC at caller_sp - 8;
    // 64-bit `std r12, -8(r1)` stores zero in the high word and the 32-bit PC at caller_sp - 4.
    if (hi32 != 0U && IsValidGuestCodeAddress(ks, mem, hi32)) {
      return hi32;
    }
    if (hi32 == 0U && lo32 != 0U && IsValidGuestCodeAddress(ks, mem, lo32)) {
      return lo32;
    }
  }
  if (IsValidGuestStackAddress(mem, caller_sp + 4U)) {
    const auto lr4 = mem.Read<std::uint32_t>(caller_sp + 4U);
    if (lr4 != 0U && IsValidGuestCodeAddress(ks, mem, lr4)) {
      return lr4;
    }
  }
  if (IsValidGuestStackAddress(mem, caller_sp + 8U)) {
    const auto lr8 = mem.Read<std::uint32_t>(caller_sp + 8U);
    if (lr8 != 0U && IsValidGuestCodeAddress(ks, mem, lr8)) {
      return lr8;
    }
  }
  return 0U;
}

void RestoreCalleeSavedRegistersFromProlog(const memory::Memory& mem, const PdataFunction& fn,
                                           std::uint32_t frame_sp, std::uint32_t caller_sp,
                                           cpu::ppc::PPCContext& ctx) noexcept {
  const std::uint32_t max_insns = std::min<std::uint32_t>(fn.prolog_length_insns, 64U);
  bool sp_adjusted = false;
  for (std::uint32_t i = 0U; i < max_insns; ++i) {
    const std::uint32_t insn_addr = fn.begin_address + (i * 4U);
    if (insn_addr >= fn.end_address ||
        !mem.shadow_page_table().LoadAddress(insn_addr).IsAllocated()) {
      break;
    }
    const auto word = mem.Read<std::uint32_t>(insn_addr);
    const std::uint32_t op = (word >> 26U) & 0x3FU;
    const std::uint32_t rs = (word >> 21U) & 0x1FU;
    const std::uint32_t ra = (word >> 16U) & 0x1FU;
    const auto disp16 = static_cast<std::int16_t>(word & 0xFFFFU);

    // Track `stwu r1, -frame(r1)` or `stdu r1, -frame(r1)` stack frame allocation.
    if ((op == 37U && rs == 1U && ra == 1U) ||
        (op == 62U && (word & 3U) == 1U && rs == 1U && ra == 1U)) {
      sp_adjusted = true;
      continue;
    }

    if (ra != 1U) {
      continue;
    }
    const std::uint32_t base_sp = sp_adjusted ? frame_sp : caller_sp;

    if (op == 62U && (word & 3U) == 0U && rs >= 14U) {
      // std rS, ds(r1)
      const auto ds = static_cast<std::int16_t>(word & 0xFFFCU);
      const auto save_addr = static_cast<std::uint32_t>(static_cast<std::int32_t>(base_sp) + ds);
      if (IsValidGuestStackAddress(mem, save_addr)) {
        ctx.r[rs] = mem.Read<std::uint64_t>(save_addr);
      }
    } else if (op == 36U && rs >= 14U) {
      // stw rS, d(r1)
      const auto save_addr =
          static_cast<std::uint32_t>(static_cast<std::int32_t>(base_sp) + disp16);
      if (IsValidGuestStackAddress(mem, save_addr)) {
        ctx.r[rs] = static_cast<std::uint64_t>(mem.Read<std::uint32_t>(save_addr));
      }
    } else if (op == 54U && rs >= 14U) {
      // stfd fS, d(r1)
      const auto save_addr =
          static_cast<std::uint32_t>(static_cast<std::int32_t>(base_sp) + disp16);
      if (IsValidGuestStackAddress(mem, save_addr)) {
        ctx.f[rs] = std::bit_cast<double>(mem.Read<std::uint64_t>(save_addr));
      }
    }
  }
}

void WriteGuestPpcContextRecord(memory::Memory& mem, std::uint32_t dst_ptr,
                                const cpu::ppc::PPCContext& ctx, std::uint32_t pc) {
  // Xbox 360 PPC CONTEXT layout: flags (+0x00), msr (+0x04), iar (+0x08), lr (+0x0C),
  // ctr (+0x10), cr (+0x14), xer (+0x18), gpr[0..31] (+0x20, 8 B each), fpscr (+0x120, 8 B),
  // fpr[0..31] (+0x128, 8 B each -> total 0x228 B).
  mem.Write<std::uint32_t>(dst_ptr + 0x00U, 0x00000007U);
  mem.Write<std::uint32_t>(dst_ptr + 0x08U, pc);
  mem.Write<std::uint32_t>(dst_ptr + 0x0CU, static_cast<std::uint32_t>(ctx.lr));
  mem.Write<std::uint32_t>(dst_ptr + 0x10U, static_cast<std::uint32_t>(ctx.ctr));
  std::uint32_t cr_packed = 0U;
  for (std::uint32_t i = 0U; i < cpu::ppc::num_cr_fields; ++i) {
    cr_packed |= (ctx.cr_fields[i] & cpu::ppc::cr_field_mask) << ((7U - i) * 4U);
  }
  const std::uint32_t xer_packed =
      (ctx.xer_so != 0U ? cpu::ppc::xer_so_bit : 0U) |
      (ctx.xer_ov != 0U ? cpu::ppc::xer_ov_bit : 0U) |
      (ctx.xer_ca != 0U ? cpu::ppc::xer_ca_bit : 0U) |
      (static_cast<std::uint32_t>(ctx.xer_byte_count) & cpu::ppc::xer_byte_count_mask);
  mem.Write<std::uint32_t>(dst_ptr + 0x14U, cr_packed);
  mem.Write<std::uint32_t>(dst_ptr + 0x18U, xer_packed);
  for (std::uint32_t i = 0U; i < 32U; ++i) {
    mem.Write<std::uint64_t>(dst_ptr + 0x20U + (i * 8U), ctx.r[i]);
  }
  mem.Write<std::uint64_t>(dst_ptr + 0x120U, static_cast<std::uint64_t>(ctx.fpscr));
  for (std::uint32_t i = 0U; i < 32U; ++i) {
    mem.Write<std::uint64_t>(dst_ptr + 0x128U + (i * 8U), std::bit_cast<std::uint64_t>(ctx.f[i]));
  }
}

[[nodiscard]] std::uint32_t InvokeGuestUnwindHandler(
    KernelState& ks, const cpu::ppc::PPCContext& caller_ctx, std::uint32_t handler_addr,
    std::uint32_t exc_rec_ptr, std::uint32_t establisher_frame, std::uint32_t guest_ctx_ptr,
    std::uint32_t disp_ctx_ptr) {
  if (XThread* cur = XThread::GetCurrentThread();
      cur != nullptr && ks.a64_backend() != nullptr && ks.a64_backend()->IsInitialized()) {
    return static_cast<std::uint32_t>(cur->ExecuteGuestCallback(
        handler_addr, exc_rec_ptr, establisher_frame, guest_ctx_ptr, disp_ctx_ptr));
  }

  if (ks.a64_backend() != nullptr && ks.a64_backend()->IsInitialized()) {
    const std::uint32_t cb_stack = ks.AllocateKernelMemory(0x4000U, 16U);
    if (cb_stack != 0U) {
      cpu::ppc::PPCContext cb_ctx{};
      cb_ctx.r[1] = static_cast<std::uint64_t>((cb_stack + 0x3F80U) & ~0xFU);
      cb_ctx.r[3] = exc_rec_ptr;
      cb_ctx.r[4] = establisher_frame;
      cb_ctx.r[5] = guest_ctx_ptr;
      cb_ctx.r[6] = disp_ctx_ptr;
      cb_ctx.r[13] = caller_ctx.r[13];
      cb_ctx.lr = 0ULL;
      cb_ctx.virtual_membase = ks.memory()->virtual_membase();
      cb_ctx.physical_membase = ks.memory()->physical_ram_backing_rw();
      cb_ctx.dirty_table_base = ks.memory()->dirty_table_base();
      cb_ctx.kernel_state = &ks;
      cpu::ppc::PPCFPSCR::InitHost(cb_ctx.fpscr);
      cpu::a64::GuestFaultRecord fault{};
      const bool ok = ks.a64_backend()->ExecuteGuarded(&cb_ctx, handler_addr, &fault);
      ks.FreeKernelMemory(cb_stack);
      return ok ? static_cast<std::uint32_t>(cb_ctx.r[3]) : 1U;
    }
  }

  // Fallback for direct HLE thunk handlers in unit tests without an active A64Backend.
  if (ks.hle_dispatcher().IsThunkAddress(handler_addr) && ks.memory() != nullptr &&
      ks.memory()->IsInitialized()) {
    const auto w0 = ks.memory()->Read<std::uint32_t>(handler_addr);
    if ((w0 & 0xFFFF0000U) == 0x38000000U) {
      const std::uint32_t hle_id = w0 & 0xFFFFU;
      cpu::ppc::PPCContext cb_ctx{};
      cb_ctx.r[1] = caller_ctx.r[1];
      cb_ctx.r[3] = exc_rec_ptr;
      cb_ctx.r[4] = establisher_frame;
      cb_ctx.r[5] = guest_ctx_ptr;
      cb_ctx.r[6] = disp_ctx_ptr;
      cb_ctx.r[13] = caller_ctx.r[13];
      cb_ctx.virtual_membase = ks.memory()->virtual_membase();
      ks.hle_dispatcher().DispatchExternCall(
          &cb_ctx, HleThunkDispatcher::hle_extern_id_base | static_cast<std::uint64_t>(hle_id));
      return static_cast<std::uint32_t>(cb_ctx.r[3]);
    }
  }
  return 1U;  // ExceptionContinueSearch
}

struct ScopedKernelAlloc {
  KernelState* ks = nullptr;
  std::uint32_t addr = 0U;

  ScopedKernelAlloc(KernelState* k, std::size_t bytes, std::size_t align = 16U)
      : ks(k), addr((k != nullptr) ? k->AllocateKernelMemory(bytes, align) : 0U) {}
  ~ScopedKernelAlloc() {
    if (ks != nullptr && addr != 0U) {
      ks->FreeKernelMemory(addr);
    }
  }

  ScopedKernelAlloc(const ScopedKernelAlloc&) = delete;
  ScopedKernelAlloc& operator=(const ScopedKernelAlloc&) = delete;
};

}  // namespace

void RtlCaptureContext(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_ctx_ptr = ArgGuestAddr(ctx, 0U);
  if (mem != nullptr && mem->IsInitialized() && out_ctx_ptr != 0U) {
    WriteGuestPpcContextRecord(*mem, out_ctx_ptr, ctx, static_cast<std::uint32_t>(ctx.lr));
  }
  ReturnU32(ctx, 0U);
}

void RtlRaiseException(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t record_ptr = ArgGuestAddr(ctx, 0U);
  std::uint32_t code = 0U;
  if (mem != nullptr && mem->IsInitialized() && record_ptr != 0U &&
      IsGuestRangeMapped(*mem, record_ptr, 4U)) {
    code = mem->Read<std::uint32_t>(record_ptr);
  }

  // Authentic Xbox 360 / MSVC SetThreadName debugger notification exception (MS_VC_EXCEPTION).
  // Retail titles raise 0x406D1388 inside __try/__except(EXCEPTION_EXECUTE_HANDLER) with
  // THREADNAME_INFO { dwType=0x1000, szName, dwThreadID, dwFlags } in ExceptionInformation[0..3].
  // Apply the thread name cleanly and return without terminating the thread.
  constexpr std::uint32_t k_ms_vc_exception_set_thread_name = 0x406D1388U;
  if (code == k_ms_vc_exception_set_thread_name) {
    if (mem != nullptr && mem->IsInitialized() && record_ptr != 0U &&
        IsGuestRangeMapped(*mem, record_ptr, 0x20U)) {
      const auto num_params = mem->Read<std::uint32_t>(record_ptr + 0x10U);
      const auto info_type = mem->Read<std::uint32_t>(record_ptr + 0x14U);
      if (num_params >= 3U && info_type == 0x1000U) {
        const auto name_ptr = mem->Read<std::uint32_t>(record_ptr + 0x18U);
        const auto target_tid = mem->Read<std::uint32_t>(record_ptr + 0x1CU);
        if (name_ptr != 0U && IsGuestRangeMapped(*mem, name_ptr, 1U)) {
          const std::string thread_name = ReadGuestString(*mem, name_ptr, 128U);
          if (!thread_name.empty()) {
            if (target_tid == 0xFFFFFFFFU) {
              if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
                cur->set_name(thread_name);
              }
            } else if (ObjectRef<XThread> target = ks.GetThreadById(target_tid); target) {
              target->set_name(thread_name);
            }
          }
        }
      }
    }
    ReturnU32(ctx, 0U);
    return;
  }

  XELLO_LOG_WARN(base::LogCategory::kKernel, "Guest RtlRaiseException(code=0x{:08X})", code);

  if (mem == nullptr || !mem->IsInitialized() || record_ptr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }

  // Walk .pdata frames to dispatch SEH / C++ exception handlers before giving up.
  ScopedKernelAlloc guest_ctx_alloc(&ks, k_guest_ppc_context_bytes);
  ScopedKernelAlloc disp_ctx_alloc(&ks, k_guest_dispatcher_context_bytes);
  ScopedKernelAlloc rt_fn_alloc(&ks, 8U, 4U);

  auto frame_sp = static_cast<std::uint32_t>(ctx.r[1]);
  auto control_pc = static_cast<std::uint32_t>(ctx.lr);
  std::uint32_t frames_walked = 0U;
  bool handled = false;

  while (frames_walked < k_max_unwind_frames && IsValidGuestStackAddress(*mem, frame_sp)) {
    const auto caller_sp = mem->Read<std::uint32_t>(frame_sp);
    if (caller_sp <= frame_sp || (caller_sp - frame_sp) > k_max_single_frame_bytes ||
        !IsValidGuestStackAddress(*mem, caller_sp)) {
      break;
    }
    const std::uint32_t saved_lr = ReadSavedLrFromGuestFrame(ks, *mem, caller_sp);
    const XexModule* owning_mod = nullptr;
    const PdataFunction* fn =
        (control_pc != 0U) ? FindPdataEntry(ks, control_pc, &owning_mod) : nullptr;
    if (fn != nullptr && fn->has_exception_handler && fn->begin_address >= 8U &&
        mem->shadow_page_table().LoadAddress(fn->begin_address - 8U).IsAllocated()) {
      const auto handler_addr = mem->Read<std::uint32_t>(fn->begin_address - 8U);
      const auto handler_data = mem->Read<std::uint32_t>(fn->begin_address - 4U);
      if (handler_addr != 0U && IsValidGuestCodeAddress(ks, *mem, handler_addr)) {
        if (guest_ctx_alloc.addr != 0U) {
          WriteGuestPpcContextRecord(*mem, guest_ctx_alloc.addr, ctx, control_pc);
        }
        if (rt_fn_alloc.addr != 0U) {
          mem->Write<std::uint32_t>(rt_fn_alloc.addr + 0x00U, fn->begin_address);
          const std::uint32_t packed_meta =
              (static_cast<std::uint32_t>(fn->prolog_length_insns) & 0xFFU) |
              ((fn->function_length_insns & 0x3FFFFFU) << 8U) | (fn->is_32bit ? (1U << 30U) : 0U) |
              (fn->has_exception_handler ? (1U << 31U) : 0U);
          mem->Write<std::uint32_t>(rt_fn_alloc.addr + 0x04U, packed_meta);
        }
        if (disp_ctx_alloc.addr != 0U) {
          mem->Write<std::uint32_t>(disp_ctx_alloc.addr + 0x00U, control_pc);
          mem->Write<std::uint32_t>(disp_ctx_alloc.addr + 0x04U, rt_fn_alloc.addr);
          mem->Write<std::uint32_t>(disp_ctx_alloc.addr + 0x08U, frame_sp);
          mem->Write<std::uint32_t>(disp_ctx_alloc.addr + 0x0CU, guest_ctx_alloc.addr);
          mem->Write<std::uint32_t>(disp_ctx_alloc.addr + 0x10U, handler_data);
          mem->Write<std::uint32_t>(disp_ctx_alloc.addr + 0x14U,
                                    (owning_mod != nullptr) ? owning_mod->base_address() : 0U);
        }
        const std::uint32_t disp_res = InvokeGuestUnwindHandler(
            ks, ctx, handler_addr, record_ptr, frame_sp, guest_ctx_alloc.addr, disp_ctx_alloc.addr);
        if (disp_res == 0U) {  // ExceptionContinueExecution
          handled = true;
          break;
        }
      }
    }
    frame_sp = caller_sp;
    if (saved_lr != 0U) {
      control_pc = saved_lr;
    }
    ++frames_walked;
  }

  if (!handled) {
    if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr && frames_walked > 0U) {
      cur->Terminate(code);
    }
  }
  ReturnU32(ctx, 0U);
}

void RtlUnwind(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t target_frame = ArgGuestAddr(ctx, 0U);
  const std::uint32_t target_ip = ArgGuestAddr(ctx, 1U);
  const std::uint32_t supplied_exc_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint64_t return_value = ArgU64(ctx, 3U);

  if (mem == nullptr || !mem->IsInitialized()) {
    ctx.r[3] = return_value;
    if (target_frame != 0U) {
      ctx.r[1] = static_cast<std::uint64_t>(target_frame);
    }
    if (target_ip != 0U) {
      ctx.lr = static_cast<std::uint64_t>(target_ip);
    }
    return;
  }

  // Allocate temporary guest structures for SEH handler callbacks.
  ScopedKernelAlloc synth_exc_alloc(&ks,
                                    (supplied_exc_ptr == 0U) ? k_guest_exception_record_bytes : 0U);
  ScopedKernelAlloc guest_ctx_alloc(&ks, k_guest_ppc_context_bytes);
  ScopedKernelAlloc disp_ctx_alloc(&ks, k_guest_dispatcher_context_bytes);
  ScopedKernelAlloc rt_fn_alloc(&ks, 8U, 4U);

  const std::uint32_t exc_rec_ptr =
      (supplied_exc_ptr != 0U) ? supplied_exc_ptr : synth_exc_alloc.addr;
  std::uint32_t base_exc_flags = k_exception_unwinding;
  if (target_frame == 0U) {
    base_exc_flags |= k_exception_exit_unwind;
  }

  if (exc_rec_ptr != 0U) {
    if (supplied_exc_ptr == 0U) {
      mem->Write<std::uint32_t>(exc_rec_ptr + 0x00U, k_status_unwind);
      mem->Write<std::uint32_t>(exc_rec_ptr + 0x04U, base_exc_flags);
      mem->Write<std::uint32_t>(exc_rec_ptr + 0x08U, 0U);
      mem->Write<std::uint32_t>(exc_rec_ptr + 0x0CU, static_cast<std::uint32_t>(ctx.lr));
      mem->Write<std::uint32_t>(exc_rec_ptr + 0x10U, 0U);
    } else {
      const auto prev_flags = mem->Read<std::uint32_t>(exc_rec_ptr + 0x04U);
      base_exc_flags |= prev_flags;
      mem->Write<std::uint32_t>(exc_rec_ptr + 0x04U, base_exc_flags);
    }
  }

  auto frame_sp = static_cast<std::uint32_t>(ctx.r[1]);
  auto control_pc = static_cast<std::uint32_t>(ctx.lr);
  std::uint32_t frames_unwound = 0U;

  while (frames_unwound < k_max_unwind_frames && IsValidGuestStackAddress(*mem, frame_sp)) {
    if (target_frame != 0U && frame_sp >= target_frame) {
      break;
    }

    const auto caller_sp = mem->Read<std::uint32_t>(frame_sp);
    if (caller_sp <= frame_sp || (caller_sp - frame_sp) > k_max_single_frame_bytes ||
        !IsValidGuestStackAddress(*mem, caller_sp)) {
      break;
    }

    const std::uint32_t saved_lr = ReadSavedLrFromGuestFrame(ks, *mem, caller_sp);
    const XexModule* owning_mod = nullptr;
    const PdataFunction* fn =
        (control_pc != 0U) ? FindPdataEntry(ks, control_pc, &owning_mod) : nullptr;

    if (fn != nullptr && fn->has_exception_handler && fn->begin_address >= 8U &&
        mem->shadow_page_table().LoadAddress(fn->begin_address - 8U).IsAllocated()) {
      const auto handler_addr = mem->Read<std::uint32_t>(fn->begin_address - 8U);
      const auto handler_data = mem->Read<std::uint32_t>(fn->begin_address - 4U);
      if (handler_addr != 0U && IsValidGuestCodeAddress(ks, *mem, handler_addr)) {
        const bool is_target = (target_frame != 0U && caller_sp >= target_frame);
        if (exc_rec_ptr != 0U) {
          mem->Write<std::uint32_t>(
              exc_rec_ptr + 0x04U,
              is_target ? (base_exc_flags | k_exception_target_unwind) : base_exc_flags);
        }
        if (guest_ctx_alloc.addr != 0U) {
          WriteGuestPpcContextRecord(*mem, guest_ctx_alloc.addr, ctx, control_pc);
        }
        if (rt_fn_alloc.addr != 0U) {
          mem->Write<std::uint32_t>(rt_fn_alloc.addr + 0x00U, fn->begin_address);
          const std::uint32_t packed_meta =
              (static_cast<std::uint32_t>(fn->prolog_length_insns) & 0xFFU) |
              ((fn->function_length_insns & 0x3FFFFFU) << 8U) | (fn->is_32bit ? (1U << 30U) : 0U) |
              (fn->has_exception_handler ? (1U << 31U) : 0U);
          mem->Write<std::uint32_t>(rt_fn_alloc.addr + 0x04U, packed_meta);
        }
        if (disp_ctx_alloc.addr != 0U) {
          mem->Write<std::uint32_t>(disp_ctx_alloc.addr + 0x00U, control_pc);
          mem->Write<std::uint32_t>(disp_ctx_alloc.addr + 0x04U, rt_fn_alloc.addr);
          mem->Write<std::uint32_t>(disp_ctx_alloc.addr + 0x08U, frame_sp);
          mem->Write<std::uint32_t>(disp_ctx_alloc.addr + 0x0CU, guest_ctx_alloc.addr);
          mem->Write<std::uint32_t>(disp_ctx_alloc.addr + 0x10U, handler_data);
          mem->Write<std::uint32_t>(disp_ctx_alloc.addr + 0x14U,
                                    (owning_mod != nullptr) ? owning_mod->base_address() : 0U);
        }
        (void)InvokeGuestUnwindHandler(ks, ctx, handler_addr, exc_rec_ptr, frame_sp,
                                       guest_ctx_alloc.addr, disp_ctx_alloc.addr);
      }
    }

    if (fn != nullptr) {
      RestoreCalleeSavedRegistersFromProlog(*mem, *fn, frame_sp, caller_sp, ctx);
    }

    frame_sp = caller_sp;
    if (saved_lr != 0U) {
      control_pc = saved_lr;
    }
    ++frames_unwound;
  }

  // Restore target stack pointer, return value (r3), and resume PC (LR -> thunk `blr`).
  if (target_frame != 0U) {
    ctx.r[1] = static_cast<std::uint64_t>(target_frame);
  } else if (frames_unwound > 0U && frame_sp != 0U) {
    ctx.r[1] = static_cast<std::uint64_t>(frame_sp);
  }

  bool redirected_lr = false;
  if (target_ip != 0U) {
    ctx.lr = static_cast<std::uint64_t>(target_ip);
    redirected_lr = true;
  } else if (frames_unwound > 0U && control_pc != 0U) {
    ctx.lr = static_cast<std::uint64_t>(control_pc);
    redirected_lr = true;
  }
  // `[S6-CPU-01]`: Publish unwound resume PC into `dynamic_blr_target_pc` so `EmitLinkedCall`
  // unwinds intervening Darwin frames cleanly back to `target_frame`/`target_ip` instead of
  // returning straight into the `bl RtlUnwind` callsite.
  if (redirected_lr) {
    ctx.dynamic_blr_target_pc = static_cast<std::uint32_t>(ctx.lr) & ~3U;
  }

  ctx.r[3] = return_value;
}

void CSpecificHandler(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  // ExceptionContinueSearch = 1.
  ReturnU32(ctx, 1U);
}

void RtlScwprintf(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t fmt_ptr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || fmt_ptr == 0U) {
    ReturnS32(ctx, -1);
    return;
  }
  const std::string narrow_fmt = ReadGuestUtf16AsNarrow(*mem, fmt_ptr, 4096U);
  PrintfArgReader reader{};
  reader.mem = mem;
  reader.ctx = &ctx;
  reader.next_gp_arg = 1U;
  reader.next_fp_arg = 0U;
  reader.use_va_list = false;
  const std::string formatted =
      FormatGuestPrintfFromString(*mem, narrow_fmt, reader, /*is_wide_fmt=*/true);
  ReturnS32(ctx, static_cast<std::int32_t>(formatted.size()));
}

void RtlSnwprintf(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t dst_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t max_chars = ArgU32(ctx, 1U);
  const std::uint32_t fmt_ptr = ArgGuestAddr(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() || dst_ptr == 0U || fmt_ptr == 0U ||
      max_chars == 0U) {
    ReturnS32(ctx, -1);
    return;
  }

  const std::string narrow_fmt = ReadGuestUtf16AsNarrow(*mem, fmt_ptr, 4096U);
  PrintfArgReader reader{};
  reader.mem = mem;
  reader.ctx = &ctx;
  reader.next_gp_arg = 3U;
  reader.next_fp_arg = 0U;
  reader.use_va_list = false;
  const std::string formatted =
      FormatGuestPrintfFromString(*mem, narrow_fmt, reader, /*is_wide_fmt=*/true);

  const bool truncated = formatted.size() >= static_cast<std::size_t>(max_chars);
  const std::uint32_t to_write =
      std::min<std::uint32_t>(static_cast<std::uint32_t>(formatted.size()), max_chars - 1U);
  for (std::uint32_t i = 0U; i < to_write; ++i) {
    mem->Write<std::uint16_t>(dst_ptr + (i * 2U),
                              static_cast<std::uint16_t>(static_cast<unsigned char>(formatted[i])));
  }
  mem->Write<std::uint16_t>(dst_ptr + (to_write * 2U), 0U);
  if (truncated) {
    ReturnS32(ctx, -1);
  } else {
    ReturnS32(ctx, static_cast<std::int32_t>(to_write));
  }
}

void RtlSwprintf(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t dst_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t fmt_ptr = ArgGuestAddr(ctx, 1U);
  if (mem == nullptr || !mem->IsInitialized() || dst_ptr == 0U || fmt_ptr == 0U) {
    ReturnS32(ctx, -1);
    return;
  }
  const std::string narrow_fmt = ReadGuestUtf16AsNarrow(*mem, fmt_ptr, 4096U);
  PrintfArgReader reader{};
  reader.mem = mem;
  reader.ctx = &ctx;
  reader.next_gp_arg = 2U;
  reader.next_fp_arg = 0U;
  reader.use_va_list = false;
  const std::string formatted =
      FormatGuestPrintfFromString(*mem, narrow_fmt, reader, /*is_wide_fmt=*/true);
  for (std::size_t i = 0U; i < formatted.size(); ++i) {
    mem->Write<std::uint16_t>(dst_ptr + static_cast<std::uint32_t>(i * 2U),
                              static_cast<std::uint16_t>(static_cast<unsigned char>(formatted[i])));
  }
  mem->Write<std::uint16_t>(dst_ptr + static_cast<std::uint32_t>(formatted.size() * 2U), 0U);
  ReturnS32(ctx, static_cast<std::int32_t>(formatted.size()));
}

void RtlVscwprintf(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t fmt_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t va_ptr = ArgGuestAddr(ctx, 1U);
  if (mem == nullptr || !mem->IsInitialized() || fmt_ptr == 0U) {
    ReturnS32(ctx, -1);
    return;
  }
  const std::string narrow_fmt = ReadGuestUtf16AsNarrow(*mem, fmt_ptr, 4096U);
  PrintfArgReader reader{};
  reader.mem = mem;
  reader.ctx = &ctx;
  reader.va_list_guest_ptr = va_ptr;
  reader.use_va_list = true;
  const std::string formatted =
      FormatGuestPrintfFromString(*mem, narrow_fmt, reader, /*is_wide_fmt=*/true);
  ReturnS32(ctx, static_cast<std::int32_t>(formatted.size()));
}

void RtlVsnwprintf(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t dst_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t max_chars = ArgU32(ctx, 1U);
  const std::uint32_t fmt_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t va_ptr = ArgGuestAddr(ctx, 3U);
  if (mem == nullptr || !mem->IsInitialized() || fmt_ptr == 0U) {
    ReturnS32(ctx, -1);
    return;
  }
  const std::string narrow_fmt = ReadGuestUtf16AsNarrow(*mem, fmt_ptr, 4096U);
  PrintfArgReader reader{};
  reader.mem = mem;
  reader.ctx = &ctx;
  reader.va_list_guest_ptr = va_ptr;
  reader.use_va_list = true;
  const std::string formatted =
      FormatGuestPrintfFromString(*mem, narrow_fmt, reader, /*is_wide_fmt=*/true);

  if (dst_ptr != 0U && max_chars > 0U) {
    const std::uint32_t to_write =
        std::min<std::uint32_t>(static_cast<std::uint32_t>(formatted.size()), max_chars - 1U);
    for (std::uint32_t i = 0U; i < to_write; ++i) {
      mem->Write<std::uint16_t>(
          dst_ptr + (i * 2U), static_cast<std::uint16_t>(static_cast<unsigned char>(formatted[i])));
    }
    mem->Write<std::uint16_t>(dst_ptr + (to_write * 2U), 0U);
  }
  if (max_chars == 0U || formatted.size() >= static_cast<std::size_t>(max_chars)) {
    ReturnS32(ctx, -1);
    return;
  }
  ReturnS32(ctx, static_cast<std::int32_t>(formatted.size()));
}

void RtlVswprintf(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t dst_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t fmt_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t va_ptr = ArgGuestAddr(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() || dst_ptr == 0U || fmt_ptr == 0U) {
    ReturnS32(ctx, -1);
    return;
  }
  constexpr std::uint32_t k_max_vswprintf_chars = 1023U;
  if (va_ptr == 0U) {
    std::uint32_t count = 0U;
    bool found_nul = false;
    for (; count < k_max_vswprintf_chars; ++count) {
      const auto ch = mem->Read<std::uint16_t>(fmt_ptr + (count * 2U));
      mem->Write<std::uint16_t>(dst_ptr + (count * 2U), ch);
      if (ch == 0U) {
        found_nul = true;
        break;
      }
    }
    if (!found_nul) {
      mem->Write<std::uint16_t>(dst_ptr + (k_max_vswprintf_chars * 2U), 0U);
      ReturnS32(ctx, -1);
      return;
    }
    ReturnS32(ctx, static_cast<std::int32_t>(count));
    return;
  }

  const std::string narrow_fmt = ReadGuestUtf16AsNarrow(*mem, fmt_ptr, 1024U);
  PrintfArgReader reader{};
  reader.mem = mem;
  reader.ctx = &ctx;
  reader.va_list_guest_ptr = va_ptr;
  reader.use_va_list = true;
  const std::string formatted =
      FormatGuestPrintfFromString(*mem, narrow_fmt, reader, /*is_wide_fmt=*/true);

  const bool truncated = formatted.size() > static_cast<std::size_t>(k_max_vswprintf_chars);
  const std::uint32_t to_write =
      std::min<std::uint32_t>(static_cast<std::uint32_t>(formatted.size()), k_max_vswprintf_chars);
  for (std::uint32_t i = 0U; i < to_write; ++i) {
    mem->Write<std::uint16_t>(dst_ptr + (i * 2U),
                              static_cast<std::uint16_t>(static_cast<unsigned char>(formatted[i])));
  }
  mem->Write<std::uint16_t>(dst_ptr + (to_write * 2U), 0U);
  if (truncated) {
    ReturnS32(ctx, -1);
  } else {
    ReturnS32(ctx, static_cast<std::int32_t>(to_write));
  }
}

void XexLoadImageHeaders(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  vfs::VirtualFileSystem* vfs = ks.vfs();
  const std::uint32_t path_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_size = ArgU32(ctx, 2U);

  constexpr std::uint32_t k_max_xex_header_read = 16U * 1024U * 1024U;
  if (mem == nullptr || !mem->IsInitialized() || vfs == nullptr || path_ptr == 0U ||
      out_ptr == 0U || out_size == 0U || out_size > k_max_xex_header_read ||
      !IsGuestRangeMapped(*mem, out_ptr, out_size)) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  const std::string path = vfs::VirtualFileSystem::NormalizePath(ReadGuestString(*mem, path_ptr));
  vfs::VfsEntry* entry = vfs->ResolvePath(path);
  if (entry == nullptr || entry->is_directory()) {
    ReturnStatus(ctx, x_status_no_such_file);
    return;
  }
  std::unique_ptr<vfs::VfsFile> file;
  if (entry->Open(vfs::VfsFileAccess::kReadOnly, &file) != vfs::VfsStatus::kSuccess || !file) {
    ReturnStatus(ctx, x_status_unsuccessful);
    return;
  }
  constexpr std::uint32_t k_chunk_bytes = 64U * 1024U;
  std::array<std::byte, k_chunk_bytes> chunk{};
  std::uint32_t total_copied = 0U;
  while (total_copied < out_size) {
    const std::uint32_t step = std::min(k_chunk_bytes, out_size - total_copied);
    std::size_t read_bytes = 0U;
    const vfs::VfsStatus st =
        file->ReadSync(std::span<std::byte>(chunk.data(), step), total_copied, &read_bytes);
    if (st != vfs::VfsStatus::kSuccess) {
      ReturnStatus(ctx, x_status_unsuccessful);
      return;
    }
    if (read_bytes == 0U) {
      break;
    }
    mem->CopyToGuest(out_ptr + total_copied, chunk.data(), read_bytes);
    total_copied += static_cast<std::uint32_t>(read_bytes);
    if (read_bytes < step) {
      break;
    }
  }
  ReturnStatus(ctx, x_status_success);
}

void XeKeysGetConsoleID(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t raw_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t hex_ptr = ArgGuestAddr(ctx, 1U);
  if (mem != nullptr && mem->IsInitialized()) {
    constexpr std::array<std::uint8_t, 5> synthetic_id = {0x00U, 0x11U, 0x22U, 0x33U, 0x44U};
    if (raw_ptr != 0U) {
      mem->CopyToGuest(raw_ptr, synthetic_id.data(), synthetic_id.size());
    }
    if (hex_ptr != 0U) {
      (void)WriteGuestString(*mem, hex_ptr, "0011223344", 12U);
    }
  }
  ReturnStatus(ctx, x_status_success);
}

void XeKeysConsolePrivateKeySign(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_sig_ptr = ArgGuestAddr(ctx, 1U);
  if (mem != nullptr && mem->IsInitialized() && out_sig_ptr != 0U) {
    mem->ZeroGuest(out_sig_ptr, 0x100U);
  }
  ReturnBool(ctx, true);
}

void XeKeysConsoleSignatureVerification(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnBool(ctx, true);
}

// ============================================================================
// Xbox Live Vision USB Camera (XUsbcam* — Ordinals 0x021A..0x0223)
// ============================================================================

namespace {
inline constexpr std::uint32_t k_xusbcam_error_device_not_connected = 0x0000048FU;
inline constexpr std::uint32_t k_xusbcam_state_not_connected = 0U;
}  // namespace

void XUsbcamSetCaptureMode(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, k_xusbcam_error_device_not_connected);
}

void XUsbcamGetConfig(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, k_xusbcam_error_device_not_connected);
}

void XUsbcamSetConfig(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, k_xusbcam_error_device_not_connected);
}

void XUsbcamGetState(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, k_xusbcam_state_not_connected);
}

void XUsbcamReadFrame(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, k_xusbcam_error_device_not_connected);
}

void XUsbcamSnapshot(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, k_xusbcam_error_device_not_connected);
}

void XUsbcamSetView(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, k_xusbcam_error_device_not_connected);
}

void XUsbcamGetView(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, k_xusbcam_error_device_not_connected);
}

void XUsbcamCreate(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 2U);
  if (mem != nullptr && mem->IsInitialized() && out_handle_ptr != 0U &&
      IsGuestRangeWritable(*mem, out_handle_ptr, sizeof(std::uint32_t))) {
    mem->Write<std::uint32_t>(out_handle_ptr, 0U);
  }
  ReturnU32(ctx, k_xusbcam_error_device_not_connected);
}

void XUsbcamDestroy(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, 0U);
}

}  // namespace xello::kernel::xboxkrnl
