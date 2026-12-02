// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/vfs/vfs_device.h"

#include <memory>
#include <string_view>
#include <vector>

namespace xello::vfs {

// Read-only union/overlay VfsDevice merging one or more upper Title Update layers over an optional
// base disc device. Layers are ordered from highest priority (index 0) to lowest priority (back).
class OverlayDevice final : public VfsDevice {
 public:
  OverlayDevice(std::string_view mount_path, std::vector<std::shared_ptr<VfsDevice>> layers);
  ~OverlayDevice() override;

  VfsStatus Mount() override;

  [[nodiscard]] bool IsReadOnly() const noexcept override { return true; }
  [[nodiscard]] std::string_view DeviceName() const noexcept override { return "OverlayDevice"; }
  [[nodiscard]] std::string_view FormatName() const noexcept override { return "Overlay"; }

  [[nodiscard]] std::uint32_t total_allocation_units() const noexcept override;
  [[nodiscard]] std::uint32_t available_allocation_units() const noexcept override { return 0U; }
  [[nodiscard]] std::uint32_t sectors_per_allocation_unit() const noexcept override;
  [[nodiscard]] std::uint32_t bytes_per_sector() const noexcept override;

  [[nodiscard]] const std::vector<std::shared_ptr<VfsDevice>>& layers() const noexcept {
    return layers_;
  }

 private:
  std::vector<std::shared_ptr<VfsDevice>> layers_;
};

}  // namespace xello::vfs
