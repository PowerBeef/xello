// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/vfs/vfs_device.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>

class ZArchiveReader;

namespace xmetal::vfs {

class DiscZArchiveDevice final : public VfsDevice {
 public:
  DiscZArchiveDevice(std::string_view mount_path, std::filesystem::path host_path);
  ~DiscZArchiveDevice() override;

  VfsStatus Mount() override;

  [[nodiscard]] bool IsReadOnly() const noexcept override { return true; }
  [[nodiscard]] std::string_view DeviceName() const noexcept override { return "DiscZArchive"; }
  [[nodiscard]] std::string_view FormatName() const noexcept override { return "ZArchive (.zar)"; }

  [[nodiscard]] const std::filesystem::path& host_path() const noexcept { return host_path_; }
  [[nodiscard]] std::uint64_t archive_file_size() const noexcept { return archive_file_size_; }

  [[nodiscard]] std::uint32_t total_allocation_units() const noexcept override;
  [[nodiscard]] std::uint32_t available_allocation_units() const noexcept override { return 0U; }

  VfsStatus ReadNode(std::uint32_t node_handle, std::uint64_t offset, std::span<std::byte> buffer,
                     std::size_t* out_bytes_read) const;

 private:
  std::filesystem::path host_path_;
  std::unique_ptr<ZArchiveReader> reader_;
  std::uint64_t archive_file_size_ = 0U;
};

}  // namespace xmetal::vfs
