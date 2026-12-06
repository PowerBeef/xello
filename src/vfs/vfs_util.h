// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <fcntl.h>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace xello::vfs::detail {

[[nodiscard]] inline char AsciiToLower(char c) noexcept {
  if (c >= 'A' && c <= 'Z') {
    return static_cast<char>(c + ('a' - 'A'));
  }
  return c;
}

[[nodiscard]] inline std::string ToLowerAscii(std::string_view text) {
  std::string result;
  result.reserve(text.size());
  for (const char c : text) {
    result.push_back(AsciiToLower(c));
  }
  return result;
}

[[nodiscard]] inline bool EqualsIgnoreCaseAscii(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (AsciiToLower(a[i]) != AsciiToLower(b[i])) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] inline bool StartsWithIgnoreCaseAscii(std::string_view text,
                                                    std::string_view prefix) noexcept {
  if (text.size() < prefix.size()) {
    return false;
  }
  return EqualsIgnoreCaseAscii(text.substr(0, prefix.size()), prefix);
}

[[nodiscard]] inline std::uint16_t ReadLE16(const std::uint8_t* p) noexcept {
  return static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[0]) |
                                    (static_cast<std::uint16_t>(p[1]) << 8U));
}

[[nodiscard]] inline std::uint32_t ReadLE24(const std::uint8_t* p) noexcept {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8U) |
         (static_cast<std::uint32_t>(p[2]) << 16U);
}

[[nodiscard]] inline std::uint32_t ReadLE32(const std::uint8_t* p) noexcept {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8U) |
         (static_cast<std::uint32_t>(p[2]) << 16U) | (static_cast<std::uint32_t>(p[3]) << 24U);
}

[[nodiscard]] inline std::uint64_t ReadLE64(const std::uint8_t* p) noexcept {
  return static_cast<std::uint64_t>(ReadLE32(p)) |
         (static_cast<std::uint64_t>(ReadLE32(p + 4)) << 32U);
}

[[nodiscard]] inline std::uint16_t ReadBE16(const std::uint8_t* p) noexcept {
  return static_cast<std::uint16_t>((static_cast<std::uint16_t>(p[0]) << 8U) |
                                    static_cast<std::uint16_t>(p[1]));
}

[[nodiscard]] inline std::uint32_t ReadBE24(const std::uint8_t* p) noexcept {
  return (static_cast<std::uint32_t>(p[0]) << 16U) | (static_cast<std::uint32_t>(p[1]) << 8U) |
         static_cast<std::uint32_t>(p[2]);
}

[[nodiscard]] inline std::uint32_t ReadBE32(const std::uint8_t* p) noexcept {
  return (static_cast<std::uint32_t>(p[0]) << 24U) | (static_cast<std::uint32_t>(p[1]) << 16U) |
         (static_cast<std::uint32_t>(p[2]) << 8U) | static_cast<std::uint32_t>(p[3]);
}

[[nodiscard]] inline std::uint64_t ReadBE64(const std::uint8_t* p) noexcept {
  return (static_cast<std::uint64_t>(ReadBE32(p)) << 32U) |
         static_cast<std::uint64_t>(ReadBE32(p + 4));
}

// Decodes a UTF-16BE string (terminated by 0x0000 or end of span) into UTF-8.
[[nodiscard]] inline std::string DecodeUtf16BE(std::span<const std::uint8_t> bytes) {
  std::string out;
  const std::size_t code_units = bytes.size() / 2U;
  out.reserve(code_units);
  for (std::size_t i = 0; i < code_units; ++i) {
    const std::uint16_t cu = ReadBE16(bytes.data() + (i * 2U));
    if (cu == 0U) {
      break;
    }
    std::uint32_t cp = cu;
    if (cu >= 0xD800U && cu <= 0xDBFFU && (i + 1U) < code_units) {
      const std::uint16_t low = ReadBE16(bytes.data() + ((i + 1U) * 2U));
      if (low >= 0xDC00U && low <= 0xDFFFU) {
        cp = 0x10000U + ((static_cast<std::uint32_t>(cu - 0xD800U) << 10U) |
                         static_cast<std::uint32_t>(low - 0xDC00U));
        ++i;
      }
    }
    if (cp <= 0x7FU) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFU) {
      out.push_back(static_cast<char>(0xC0U | ((cp >> 6U) & 0x1FU)));
      out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0xFFFFU) {
      out.push_back(static_cast<char>(0xE0U | ((cp >> 12U) & 0x0FU)));
      out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
      out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
      out.push_back(static_cast<char>(0xF0U | ((cp >> 18U) & 0x07U)));
      out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
      out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
      out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
  }
  return out;
}

// Converts a Unix epoch timestamp (seconds + nanoseconds) to Windows FILETIME.
[[nodiscard]] inline std::uint64_t UnixTimeToFiletime(std::int64_t unix_seconds,
                                                      std::int64_t nanoseconds = 0) noexcept {
  constexpr std::int64_t kEpochDiffSeconds = 11644473600LL;  // 1601-01-01 to 1970-01-01
  const std::int64_t total_seconds = unix_seconds + kEpochDiffSeconds;
  if (total_seconds < 0) {
    return 0U;
  }
  const std::uint64_t hundred_ns =
      static_cast<std::uint64_t>(total_seconds) * 10000000ULL +
      static_cast<std::uint64_t>(std::max<std::int64_t>(0, nanoseconds) / 100LL);
  return hundred_ns;
}

// Converts an STFS 32-bit DOS/FAT timestamp to Windows FILETIME.
[[nodiscard]] inline std::uint64_t DosTimestampToFiletime(std::uint32_t dos_timestamp) noexcept {
  if (dos_timestamp == 0U) {
    return 0U;
  }
  const int year = static_cast<int>((dos_timestamp >> 25U) & 0x7FU) + 1980;
  const int month = static_cast<int>((dos_timestamp >> 21U) & 0x0FU);
  const int day = static_cast<int>((dos_timestamp >> 16U) & 0x1FU);
  const int hour = static_cast<int>((dos_timestamp >> 11U) & 0x1FU);
  const int minute = static_cast<int>((dos_timestamp >> 5U) & 0x3FU);
  const int second = static_cast<int>((dos_timestamp & 0x1FU) * 2U);

  if (month < 1 || month > 12 || day < 1 || day > 31 || hour > 23 || minute > 59 || second > 59) {
    return 0U;
  }

  std::tm tm_val{};
  tm_val.tm_year = year - 1900;
  tm_val.tm_mon = month - 1;
  tm_val.tm_mday = day;
  tm_val.tm_hour = hour;
  tm_val.tm_min = minute;
  tm_val.tm_sec = second;

  const std::time_t unix_sec = ::timegm(&tm_val);
  if (unix_sec < 0) {
    return 0U;
  }
  return UnixTimeToFiletime(static_cast<std::int64_t>(unix_sec));
}

// Splits a normalized path (using '\' or '/') into non-empty components.
[[nodiscard]] inline std::vector<std::string_view> SplitPathComponents(std::string_view path) {
  std::vector<std::string_view> parts;
  std::size_t pos = 0U;
  while (pos < path.size()) {
    while (pos < path.size() && (path[pos] == '\\' || path[pos] == '/')) {
      ++pos;
    }
    if (pos >= path.size()) {
      break;
    }
    const std::size_t start = pos;
    while (pos < path.size() && path[pos] != '\\' && path[pos] != '/') {
      ++pos;
    }
    parts.push_back(path.substr(start, pos - start));
  }
  return parts;
}

[[nodiscard]] inline std::string JoinRelativePath(std::string_view parent_path,
                                                  std::string_view child_name) {
  if (parent_path.empty()) {
    return std::string(child_name);
  }
  std::string result;
  result.reserve(parent_path.size() + 1U + child_name.size());
  result.append(parent_path);
  if (result.back() != '\\') {
    result.push_back('\\');
  }
  result.append(child_name);
  return result;
}

// Move-only RAII wrapper around a POSIX file descriptor.
class UniqueFd {
 public:
  UniqueFd() noexcept = default;
  explicit UniqueFd(int fd) noexcept : fd_(fd) {}
  ~UniqueFd() { Reset(); }

  UniqueFd(const UniqueFd&) = delete;
  UniqueFd& operator=(const UniqueFd&) = delete;

  UniqueFd(UniqueFd&& other) noexcept : fd_(other.fd_) { other.fd_ = -1; }
  UniqueFd& operator=(UniqueFd&& other) noexcept {
    if (this != &other) {
      Reset();
      fd_ = other.fd_;
      other.fd_ = -1;
    }
    return *this;
  }

  void Reset(int new_fd = -1) noexcept {
    if (fd_ >= 0) {
      ::close(fd_);
    }
    fd_ = new_fd;
  }

  [[nodiscard]] int Release() noexcept {
    const int released = fd_;
    fd_ = -1;
    return released;
  }

  [[nodiscard]] int get() const noexcept { return fd_; }
  [[nodiscard]] bool is_valid() const noexcept { return fd_ >= 0; }
  explicit operator bool() const noexcept { return is_valid(); }

 private:
  int fd_ = -1;
};

[[nodiscard]] inline bool IsValidVfsEntryName(std::string_view name) noexcept {
  if (name.empty() || name == "." || name == "..") {
    return false;
  }
  for (const char ch : name) {
    if (ch == '/' || ch == '\\' || ch == '\0') {
      return false;
    }
  }
  return true;
}

// Stateless 64-bit pread wrapper handling EINTR, short reads, and off_t overflow.
[[nodiscard]] inline bool PreadLoop(int fd, std::uint64_t offset, std::span<std::byte> dest,
                                    std::size_t* out_bytes_read) noexcept {
  constexpr auto k_max_off = static_cast<std::uint64_t>(std::numeric_limits<off_t>::max());
  std::size_t total = 0U;
  if (offset > k_max_off) {
    if (out_bytes_read != nullptr) {
      *out_bytes_read = 0U;
    }
    return false;
  }
  while (total < dest.size()) {
    const std::uint64_t total_u64 = static_cast<std::uint64_t>(total);
    if (total_u64 > (k_max_off - offset)) {
      if (out_bytes_read != nullptr) {
        *out_bytes_read = total;
      }
      return false;
    }
    const ssize_t n = ::pread(fd, dest.data() + total, dest.size() - total,
                              static_cast<off_t>(offset + total_u64));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      if (out_bytes_read != nullptr) {
        *out_bytes_read = total;
      }
      return false;
    }
    if (n == 0) {
      break;  // EOF
    }
    total += static_cast<std::size_t>(n);
  }
  if (out_bytes_read != nullptr) {
    *out_bytes_read = total;
  }
  return true;
}

[[nodiscard]] inline bool PreadExact(int fd, std::uint64_t offset,
                                     std::span<std::byte> dest) noexcept {
  std::size_t read_bytes = 0U;
  return PreadLoop(fd, offset, dest, &read_bytes) && (read_bytes == dest.size());
}

[[nodiscard]] inline bool PwriteLoop(int fd, std::uint64_t offset, std::span<const std::byte> src,
                                     std::size_t* out_bytes_written) noexcept {
  constexpr auto k_max_off = static_cast<std::uint64_t>(std::numeric_limits<off_t>::max());
  std::size_t total = 0U;
  if (offset > k_max_off) {
    if (out_bytes_written != nullptr) {
      *out_bytes_written = 0U;
    }
    return false;
  }
  while (total < src.size()) {
    const std::uint64_t total_u64 = static_cast<std::uint64_t>(total);
    if (total_u64 > (k_max_off - offset)) {
      if (out_bytes_written != nullptr) {
        *out_bytes_written = total;
      }
      return false;
    }
    const ssize_t n = ::pwrite(fd, src.data() + total, src.size() - total,
                               static_cast<off_t>(offset + total_u64));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      if (out_bytes_written != nullptr) {
        *out_bytes_written = total;
      }
      return false;
    }
    if (n == 0) {
      break;
    }
    total += static_cast<std::size_t>(n);
  }
  if (out_bytes_written != nullptr) {
    *out_bytes_written = total;
  }
  return total == src.size();
}

}  // namespace xello::vfs::detail
