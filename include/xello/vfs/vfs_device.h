// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/vfs/vfs_entry.h"
#include "xello/vfs/vfs_file.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <ostream>
#include <string>
#include <string_view>

namespace xello::vfs {

class VfsDevice : public std::enable_shared_from_this<VfsDevice> {
 public:
  explicit VfsDevice(std::string_view mount_path);
  virtual ~VfsDevice() = default;

  VfsDevice(const VfsDevice&) = delete;
  VfsDevice& operator=(const VfsDevice&) = delete;
  VfsDevice(VfsDevice&&) = delete;
  VfsDevice& operator=(VfsDevice&&) = delete;

  [[nodiscard]] std::shared_ptr<VfsDevice> shared_self() noexcept {
    return weak_from_this().lock();
  }
  [[nodiscard]] std::shared_ptr<const VfsDevice> shared_self() const noexcept {
    return weak_from_this().lock();
  }

  virtual VfsStatus Mount() = 0;

  [[nodiscard]] virtual std::shared_ptr<VfsEntry> ResolvePathShared(std::string_view relative_path);
  [[nodiscard]] virtual std::shared_ptr<const VfsEntry> ResolvePathShared(
      std::string_view relative_path) const;
  [[nodiscard]] virtual VfsEntry* ResolvePath(std::string_view relative_path);
  [[nodiscard]] virtual const VfsEntry* ResolvePath(std::string_view relative_path) const;

  virtual VfsStatus CreateEntry(std::string_view relative_path, VfsAttributes attributes,
                                VfsEntry** out_entry);
  virtual VfsStatus DeleteEntry(std::string_view relative_path);

  virtual void DumpTree(std::ostream& out) const;

  [[nodiscard]] virtual bool IsReadOnly() const noexcept = 0;
  [[nodiscard]] virtual std::string_view DeviceName() const noexcept = 0;
  [[nodiscard]] virtual std::string_view FormatName() const noexcept = 0;

  [[nodiscard]] const std::string& MountPath() const noexcept { return mount_path_; }
  void SetMountPath(std::string_view mount_path);

  [[nodiscard]] bool is_mounted() const noexcept {
    return is_mounted_.load(std::memory_order_acquire);
  }
  [[nodiscard]] VfsEntry* root_entry() const noexcept { return root_entry_.get(); }
  [[nodiscard]] std::shared_ptr<VfsEntry> root_entry_shared() const noexcept { return root_entry_; }

  [[nodiscard]] virtual std::uint32_t total_allocation_units() const noexcept { return 0U; }
  [[nodiscard]] virtual std::uint32_t available_allocation_units() const noexcept { return 0U; }
  [[nodiscard]] virtual std::uint32_t sectors_per_allocation_unit() const noexcept { return 1U; }
  [[nodiscard]] virtual std::uint32_t bytes_per_sector() const noexcept { return 2048U; }

 protected:
  void set_mounted(bool mounted) noexcept { is_mounted_.store(mounted, std::memory_order_release); }
  void set_root_entry(std::shared_ptr<VfsEntry> root) noexcept { root_entry_ = std::move(root); }

  std::string mount_path_;
  std::atomic<bool> is_mounted_{false};
  std::shared_ptr<VfsEntry> root_entry_;
};

}  // namespace xello::vfs
