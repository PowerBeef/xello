// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/vfs/vfs_device.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace xello::vfs {

// Durably flushes a directory entry table to disk via fsync(dir_fd).
[[nodiscard]] VfsStatus FsyncHostDirectory(const std::filesystem::path& dir_path) noexcept;

// Crash-safe atomic file write:
//   sibling temp file -> write all -> fsync(fd) -> close -> rename -> fsync(parent_dir).
[[nodiscard]] VfsStatus WriteHostFileAtomic(const std::filesystem::path& target_path,
                                            std::span<const std::byte> data);

class HostPathDevice final : public VfsDevice {
 public:
  HostPathDevice(std::string_view mount_path, std::filesystem::path host_root,
                 bool read_only = false, bool atomic_writes = false);
  ~HostPathDevice() override;

  VfsStatus Mount() override;

  [[nodiscard]] bool IsReadOnly() const noexcept override { return read_only_; }
  [[nodiscard]] bool atomic_writes() const noexcept { return atomic_writes_; }
  void set_atomic_writes(bool enabled) noexcept { atomic_writes_ = enabled; }
  [[nodiscard]] std::string_view DeviceName() const noexcept override { return "HostPath"; }
  [[nodiscard]] std::string_view FormatName() const noexcept override { return "HostDirectory"; }

  [[nodiscard]] const std::filesystem::path& host_path() const noexcept { return host_root_; }
  [[nodiscard]] const std::filesystem::path& canonical_root() const noexcept {
    return canonical_root_;
  }
  [[nodiscard]] int root_fd() const noexcept { return root_fd_; }

  [[nodiscard]] std::uint32_t total_allocation_units() const noexcept override;
  [[nodiscard]] std::uint32_t available_allocation_units() const noexcept override;
  [[nodiscard]] std::uint32_t bytes_per_sector() const noexcept override { return 4096U; }

 private:
  void CloseRootFd() noexcept;

  std::filesystem::path host_root_;
  std::filesystem::path canonical_root_;
  int root_fd_ = -1;
  bool read_only_ = false;
  bool atomic_writes_ = false;
};

}  // namespace xello::vfs
