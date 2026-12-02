// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/kernel/xobject.h"
#include "xello/vfs/vfs_entry.h"
#include "xello/vfs/vfs_file.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>

namespace xello::kernel {

// Snapshot of file metadata returned by XFile::QueryInfo() for NtQueryInformationFile.
struct FileInfo {
  std::uint64_t size = 0U;
  std::uint64_t allocation_size = 0U;
  std::uint64_t position = 0U;
  std::uint64_t create_time = 0U;
  std::uint64_t access_time = 0U;
  std::uint64_t write_time = 0U;
  vfs::VfsAttributes attributes = vfs::VfsAttributes::kNormal;
  bool is_directory = false;
  std::string path;
  std::string name;
};

// Maps a VFS status code onto its corresponding Xbox 360 NT status code.
[[nodiscard]] std::uint32_t VfsStatusToNtStatus(vfs::VfsStatus status) noexcept;

// Xbox 360 kernel file object wrapping an open xello::vfs::VfsFile with NT file pointer,
// access/share flags, synchronous I/O semantics, and directory enumeration cursor.
class XFile final : public XObject {
 public:
  static constexpr ObjectType object_type = ObjectType::kFile;

  explicit XFile(KernelState* kernel_state) noexcept;
  ~XFile() override;

  bool Initialize(std::unique_ptr<vfs::VfsFile> file, std::uint32_t access,
                  std::uint32_t share_access, bool is_sync = true);

  // Reads up to buffer.size() bytes at `byte_offset` (or current file position when omitted).
  // Updates file position automatically when `is_sync_` is true or `byte_offset` is omitted.
  [[nodiscard]] std::uint32_t Read(std::span<std::byte> buffer,
                                   std::optional<std::uint64_t> byte_offset = std::nullopt,
                                   std::size_t* out_bytes_read = nullptr);

  // Writes buffer.size() bytes at `byte_offset` (or current file position when omitted).
  [[nodiscard]] std::uint32_t Write(std::span<const std::byte> buffer,
                                    std::optional<std::uint64_t> byte_offset = std::nullopt,
                                    std::size_t* out_bytes_written = nullptr);

  // Atomically resolves (and advances when `explicit_offset` is nullopt or `append_to_eof` is set)
  // the starting file offset for an overlapped async Read/Write so back-to-back submissions
  // serialize their file pointer, while returning file size and directory state for fast
  // synchronous validation.
  [[nodiscard]] std::uint32_t PrepareIoRange(std::optional<std::uint64_t> explicit_offset,
                                             std::size_t byte_length, bool is_write,
                                             std::uint64_t* out_effective_offset,
                                             std::uint64_t* out_file_size = nullptr,
                                             bool* out_is_directory = nullptr,
                                             bool append_to_eof = false);

  // Reads/writes at an already-resolved explicit offset without re-advancing `position_` unless
  // `advance_position_to_end` is true.
  [[nodiscard]] std::uint32_t ReadAtOffset(std::span<std::byte> buffer, std::uint64_t offset,
                                           bool update_position,
                                           std::size_t* out_bytes_read = nullptr);
  [[nodiscard]] std::uint32_t WriteAtOffset(std::span<const std::byte> buffer, std::uint64_t offset,
                                            bool update_position,
                                            std::size_t* out_bytes_written = nullptr);

  // NT FILE_OBJECT.Event state (allows waiting directly on FileHandle when hEvent == NULL).
  void ResetIoEvent() noexcept;
  void SignalIoEvent() noexcept;

  // Bound IoCompletion port + key (`NtSetInformationFile(FileCompletionInformation = 30)`).
  void SetIoCompletion(std::uint32_t port_handle, std::uint32_t key_context) noexcept;
  void GetIoCompletion(std::uint32_t* out_port_handle,
                       std::uint32_t* out_key_context) const noexcept;

  [[nodiscard]] std::uint32_t SetPosition(std::uint64_t new_position);
  [[nodiscard]] std::uint32_t SetLength(std::uint64_t new_length);
  [[nodiscard]] std::uint32_t Flush();
  [[nodiscard]] std::uint32_t CommitAtomic();
  [[nodiscard]] std::uint32_t QueryInfo(FileInfo* out_info) const;
  void RebindAfterRename(std::unique_ptr<vfs::VfsFile> new_file, std::string new_name);

  void Close();

  [[nodiscard]] std::uint64_t position() const noexcept;
  [[nodiscard]] std::uint32_t access() const noexcept { return access_; }
  [[nodiscard]] std::uint32_t share_access() const noexcept { return share_access_; }
  [[nodiscard]] bool is_sync() const noexcept { return is_sync_; }
  [[nodiscard]] bool is_open() const noexcept;
  [[nodiscard]] vfs::VfsFileAccess vfs_access() const noexcept;

  [[nodiscard]] vfs::VfsFile* vfs_file() const noexcept { return vfs_file_.get(); }
  [[nodiscard]] vfs::VfsEntry* entry() const noexcept {
    return (vfs_file_ != nullptr) ? vfs_file_->entry() : nullptr;
  }

  [[nodiscard]] std::size_t directory_enum_index() const noexcept;
  void set_directory_enum_index(std::size_t index) noexcept;
  [[nodiscard]] std::string directory_enum_pattern() const;
  void set_directory_enum_pattern(std::string pattern);

 protected:
  void OnAllHandlesClosed() override;
  [[nodiscard]] bool IsSignaledLocked(std::uint32_t waiter_thread_id, bool entered_wait,
                                      std::uint64_t wait_start_pulse_epoch) const noexcept override;
  [[nodiscard]] WaitAcquireResult TryAcquireLocked(
      std::uint32_t waiter_thread_id, bool entered_wait,
      std::uint64_t wait_start_pulse_epoch) noexcept override;

 private:
  mutable std::mutex io_mutex_;
  std::unique_ptr<vfs::VfsFile> vfs_file_;
  std::uint64_t position_ = 0U;
  std::uint32_t access_ = 0U;
  std::uint32_t share_access_ = 0U;
  bool is_sync_ = true;
  bool io_signaled_ = false;
  std::atomic<std::uint64_t> io_completion_binding_{0ULL};
  std::size_t directory_enum_index_ = 0U;
  std::string directory_enum_pattern_;
};

}  // namespace xello::kernel
