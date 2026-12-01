// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

namespace xello::vfs {

class VfsDevice;
class VfsEntry;

enum class VfsStatus : std::uint32_t {
  kSuccess = 0,
  kNotFound,
  kInvalidPath,
  kAccessDenied,
  kReadOnly,
  kAlreadyExists,
  kNotADirectory,
  kIsADirectory,
  kInvalidFormat,
  kIoError,
  kOutOfRange,
  kNotSupported,
  kNotMounted,
  kClosed,
};

[[nodiscard]] constexpr std::string_view ToString(VfsStatus status) noexcept {
  switch (status) {
    case VfsStatus::kSuccess:
      return "Success";
    case VfsStatus::kNotFound:
      return "NotFound";
    case VfsStatus::kInvalidPath:
      return "InvalidPath";
    case VfsStatus::kAccessDenied:
      return "AccessDenied";
    case VfsStatus::kReadOnly:
      return "ReadOnly";
    case VfsStatus::kAlreadyExists:
      return "AlreadyExists";
    case VfsStatus::kNotADirectory:
      return "NotADirectory";
    case VfsStatus::kIsADirectory:
      return "IsADirectory";
    case VfsStatus::kInvalidFormat:
      return "InvalidFormat";
    case VfsStatus::kIoError:
      return "IoError";
    case VfsStatus::kOutOfRange:
      return "OutOfRange";
    case VfsStatus::kNotSupported:
      return "NotSupported";
    case VfsStatus::kNotMounted:
      return "NotMounted";
    case VfsStatus::kClosed:
      return "Closed";
  }
  return "Unknown";
}

enum class VfsFileAccess : std::uint32_t {
  kReadOnly = 1U << 0,
  kWriteOnly = 1U << 1,
  kReadWrite = kReadOnly | kWriteOnly,
};

[[nodiscard]] constexpr bool HasReadAccess(VfsFileAccess access) noexcept {
  return (static_cast<std::uint32_t>(access) &
          static_cast<std::uint32_t>(VfsFileAccess::kReadOnly)) != 0U;
}

[[nodiscard]] constexpr bool HasWriteAccess(VfsFileAccess access) noexcept {
  return (static_cast<std::uint32_t>(access) &
          static_cast<std::uint32_t>(VfsFileAccess::kWriteOnly)) != 0U;
}

class VfsFile {
 public:
  VfsFile(VfsEntry* entry, VfsFileAccess access) noexcept;
  VfsFile(VfsEntry* entry, std::shared_ptr<VfsEntry> retained_entry,
          std::shared_ptr<VfsDevice> retained_device, VfsFileAccess access) noexcept;
  virtual ~VfsFile();

  VfsFile(const VfsFile&) = delete;
  VfsFile& operator=(const VfsFile&) = delete;
  VfsFile(VfsFile&&) = delete;
  VfsFile& operator=(VfsFile&&) = delete;

  [[nodiscard]] VfsEntry* entry() const noexcept { return entry_; }
  [[nodiscard]] std::shared_ptr<VfsEntry> entry_shared() const noexcept { return retained_entry_; }
  [[nodiscard]] std::shared_ptr<VfsDevice> device_shared() const noexcept {
    return retained_device_;
  }
  [[nodiscard]] VfsFileAccess access() const noexcept { return access_; }
  [[nodiscard]] bool is_open() const noexcept { return is_open_.load(std::memory_order_acquire); }

  virtual VfsStatus ReadSync(std::span<std::byte> buffer, std::uint64_t byte_offset,
                             std::size_t* out_bytes_read) = 0;

  virtual VfsStatus WriteSync(std::span<const std::byte> buffer, std::uint64_t byte_offset,
                              std::size_t* out_bytes_written) {
    (void)buffer;
    (void)byte_offset;
    if (out_bytes_written != nullptr) {
      *out_bytes_written = 0U;
    }
    return VfsStatus::kReadOnly;
  }

  virtual VfsStatus SetLength(std::uint64_t new_length) {
    (void)new_length;
    return VfsStatus::kReadOnly;
  }

  // Flushes buffered writes to durable storage (e.g. fsync / atomic commit for save files).
  virtual VfsStatus Flush() { return VfsStatus::kSuccess; }

  // Atomically commits staged writes (temp file -> fsync -> close -> rename -> fsync parent dir).
  virtual VfsStatus CommitAtomic() { return Flush(); }

  virtual void Close() noexcept { MarkClosed(); }

 protected:
  void MarkClosed() noexcept { is_open_.store(false, std::memory_order_release); }

  [[nodiscard]] const std::shared_ptr<VfsDevice>& retained_device() const noexcept {
    return retained_device_;
  }
  [[nodiscard]] const std::shared_ptr<VfsEntry>& retained_entry() const noexcept {
    return retained_entry_;
  }

 private:
  // Retain device before entry so entry is always destroyed before its owning device.
  std::shared_ptr<VfsDevice> retained_device_;
  std::shared_ptr<VfsEntry> retained_entry_;
  VfsEntry* entry_ = nullptr;
  VfsFileAccess access_ = VfsFileAccess::kReadOnly;
  std::atomic<bool> is_open_{true};
};

}  // namespace xello::vfs
