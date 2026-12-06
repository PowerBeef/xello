// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/vfs/vfs_device.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>

namespace xello::vfs {

// Durably flushes a directory entry table to disk via component-wise O_NOFOLLOW traversal and
// fsync(dir_fd). Rejects symlink directory components with VfsStatus::kAccessDenied.
[[nodiscard]] VfsStatus FsyncHostDirectory(const std::filesystem::path& dir_path) noexcept;

// Durably flushes a directory relative to a pinned directory descriptor using O_NOFOLLOW traversal.
[[nodiscard]] VfsStatus FsyncHostDirectory(int root_fd, std::string_view relative_path) noexcept;

// Crash-safe atomic file write:
//   sibling temp file -> write all -> fsync(fd) -> close -> renameat -> fsync(parent_dir).
[[nodiscard]] VfsStatus WriteHostFileAtomic(const std::filesystem::path& target_path,
                                            std::span<const std::byte> data);

class HostPathDevice final : public VfsDevice {
 public:
  HostPathDevice(std::string_view mount_path, std::filesystem::path host_root,
                 bool read_only = false, bool atomic_writes = false);
  ~HostPathDevice() override;

  VfsStatus Mount() override;
  VfsStatus RenameEntry(std::string_view src_relative_path, std::string_view dst_relative_path,
                        bool replace_if_exists) override;

  [[nodiscard]] bool IsReadOnly() const noexcept override { return read_only_; }
  [[nodiscard]] bool atomic_writes() const noexcept {
    return atomic_writes_.load(std::memory_order_acquire);
  }
  void set_atomic_writes(bool enabled) noexcept {
    atomic_writes_.store(enabled && !read_only_, std::memory_order_release);
  }
  [[nodiscard]] std::string_view DeviceName() const noexcept override { return "HostPath"; }
  [[nodiscard]] std::string_view FormatName() const noexcept override { return "HostDirectory"; }

  [[nodiscard]] const std::filesystem::path& host_path() const noexcept { return host_root_; }
  [[nodiscard]] const std::filesystem::path& canonical_root() const noexcept {
    return canonical_root_;
  }
  [[nodiscard]] int root_fd() const noexcept { return root_fd_; }
  // Synchronizes in-place RenameEntry path/parent mutations (unique lock) against concurrent
  // HostPathEntry/HostPathFile operations (shared lock). Lock order: tree_mutex_ -> io_mutex_.
  [[nodiscard]] std::shared_mutex& tree_mutex() const noexcept { return tree_mutex_; }

  // Durably flushes a directory strictly relative to pinned root_fd_ using O_NOFOLLOW traversal.
  [[nodiscard]] VfsStatus FsyncDirectory(std::string_view relative_path = {}) const noexcept;

  [[nodiscard]] std::uint32_t total_allocation_units() const noexcept override;
  [[nodiscard]] std::uint32_t available_allocation_units() const noexcept override;
  [[nodiscard]] std::uint32_t bytes_per_sector() const noexcept override { return 4096U; }

 private:
  void CloseRootFd() noexcept;

  std::filesystem::path host_root_;
  std::filesystem::path canonical_root_;
  int root_fd_ = -1;
  bool read_only_ = false;
  std::atomic<bool> atomic_writes_{false};
  mutable std::shared_mutex tree_mutex_;
};

}  // namespace xello::vfs
