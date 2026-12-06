// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/endian.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/memory/memory.h"

#include "xboxkrnl_internal.h"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>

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
  if (count == 0U) {
    ReturnS32(ctx, formatted.empty() ? 0 : -1);
    return;
  }
  if (formatted.size() == count) {
    if (dst_ptr != 0U && IsGuestRangeWritable(*mem, dst_ptr, count)) {
      mem->CopyToGuest(dst_ptr, formatted.data(), count);
    }
    ReturnS32(ctx, static_cast<std::int32_t>(count));
    return;
  }
  if (dst_ptr != 0U) {
    (void)WriteGuestString(*mem, dst_ptr, formatted, count);
  }
  if (formatted.size() > count) {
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

  if (count == 0U) {
    ReturnS32(ctx, formatted.empty() ? 0 : -1);
    return;
  }
  if (formatted.size() == count) {
    if (dst_ptr != 0U && IsGuestRangeWritable(*mem, dst_ptr, count)) {
      mem->CopyToGuest(dst_ptr, formatted.data(), count);
    }
    ReturnS32(ctx, static_cast<std::int32_t>(count));
    return;
  }
  if (dst_ptr != 0U) {
    (void)WriteGuestString(*mem, dst_ptr, formatted, count);
  }
  if (formatted.size() > count) {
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
  if (mem == nullptr || !mem->IsInitialized() || fmt_ptr == 0U ||
      (dst_ptr == 0U && max_chars > 0U)) {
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

  if (max_chars == 0U) {
    ReturnS32(ctx, formatted.empty() ? 0 : -1);
    return;
  }
  if (formatted.size() == static_cast<std::size_t>(max_chars)) {
    if (dst_ptr != 0U && IsGuestRangeWritable(*mem, dst_ptr, max_chars * 2U)) {
      for (std::uint32_t i = 0U; i < max_chars; ++i) {
        mem->Write<std::uint16_t>(
            dst_ptr + (i * 2U),
            static_cast<std::uint16_t>(static_cast<unsigned char>(formatted[i])));
      }
    }
    ReturnS32(ctx, static_cast<std::int32_t>(max_chars));
    return;
  }

  const bool truncated = formatted.size() > static_cast<std::size_t>(max_chars);
  const std::uint32_t to_write =
      std::min<std::uint32_t>(static_cast<std::uint32_t>(formatted.size()), max_chars - 1U);
  if (dst_ptr != 0U && IsGuestRangeWritable(*mem, dst_ptr, (to_write + 1U) * 2U)) {
    for (std::uint32_t i = 0U; i < to_write; ++i) {
      mem->Write<std::uint16_t>(
          dst_ptr + (i * 2U), static_cast<std::uint16_t>(static_cast<unsigned char>(formatted[i])));
    }
    mem->Write<std::uint16_t>(dst_ptr + (to_write * 2U), 0U);
  }
  ReturnS32(ctx, truncated ? -1 : static_cast<std::int32_t>(to_write));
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

  if (max_chars == 0U) {
    ReturnS32(ctx, formatted.empty() ? 0 : -1);
    return;
  }
  if (formatted.size() == static_cast<std::size_t>(max_chars)) {
    if (dst_ptr != 0U && IsGuestRangeWritable(*mem, dst_ptr, max_chars * 2U)) {
      for (std::uint32_t i = 0U; i < max_chars; ++i) {
        mem->Write<std::uint16_t>(
            dst_ptr + (i * 2U),
            static_cast<std::uint16_t>(static_cast<unsigned char>(formatted[i])));
      }
    }
    ReturnS32(ctx, static_cast<std::int32_t>(max_chars));
    return;
  }

  const bool truncated = formatted.size() > static_cast<std::size_t>(max_chars);
  const std::uint32_t to_write =
      std::min<std::uint32_t>(static_cast<std::uint32_t>(formatted.size()), max_chars - 1U);
  if (dst_ptr != 0U && IsGuestRangeWritable(*mem, dst_ptr, (to_write + 1U) * 2U)) {
    for (std::uint32_t i = 0U; i < to_write; ++i) {
      mem->Write<std::uint16_t>(
          dst_ptr + (i * 2U), static_cast<std::uint16_t>(static_cast<unsigned char>(formatted[i])));
    }
    mem->Write<std::uint16_t>(dst_ptr + (to_write * 2U), 0U);
  }
  ReturnS32(ctx, truncated ? -1 : static_cast<std::int32_t>(formatted.size()));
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

}  // namespace xello::kernel::xboxkrnl
