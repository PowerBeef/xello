// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/vfs/vfs_device.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace xmetal::vfs {

class HostPathDevice final : public VfsDevice {
 public:
  HostPathDevice(std::string_view mount_path, std::filesystem::path host_root,
                 bool read_only = false);
  ~HostPathDevice() override = default;

  VfsStatus Mount() override;

  [[nodiscard]] bool IsReadOnly() const noexcept override { return read_only_; }
  [[nodiscard]] std::string_view DeviceName() const noexcept override { return "HostPath"; }
  [[nodiscard]] std::string_view FormatName() const noexcept override { return "HostDirectory"; }

  [[nodiscard]] const std::filesystem::path& host_path() const noexcept { return host_root_; }

  [[nodiscard]] std::uint32_t total_allocation_units() const noexcept override;
  [[nodiscard]] std::uint32_t available_allocation_units() const noexcept override;
  [[nodiscard]] std::uint32_t bytes_per_sector() const noexcept override { return 4096U; }

 private:
  std::filesystem::path host_root_;
  bool read_only_ = false;
};

}  // namespace xmetal::vfs
