// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/vfs/vfs_file.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

namespace xmetal::vfs {

class VfsDevice;

enum class VfsAttributes : std::uint32_t {
  kNone = 0x0000,
  kReadOnly = 0x0001,
  kHidden = 0x0002,
  kSystem = 0x0004,
  kDirectory = 0x0010,
  kArchive = 0x0020,
  kNormal = 0x0080,
};

[[nodiscard]] constexpr VfsAttributes operator|(VfsAttributes lhs, VfsAttributes rhs) noexcept {
  return static_cast<VfsAttributes>(static_cast<std::uint32_t>(lhs) |
                                    static_cast<std::uint32_t>(rhs));
}

[[nodiscard]] constexpr VfsAttributes operator&(VfsAttributes lhs, VfsAttributes rhs) noexcept {
  return static_cast<VfsAttributes>(static_cast<std::uint32_t>(lhs) &
                                    static_cast<std::uint32_t>(rhs));
}

constexpr VfsAttributes& operator|=(VfsAttributes& lhs, VfsAttributes rhs) noexcept {
  lhs = lhs | rhs;
  return lhs;
}

[[nodiscard]] constexpr bool HasAttribute(VfsAttributes value, VfsAttributes flag) noexcept {
  return (static_cast<std::uint32_t>(value) & static_cast<std::uint32_t>(flag)) != 0U;
}

struct VfsTimestamps {
  std::uint64_t create_timestamp = 0U;  // Windows FILETIME (100-ns intervals since 1601-01-01)
  std::uint64_t access_timestamp = 0U;
  std::uint64_t write_timestamp = 0U;
};

class VfsEntry {
 public:
  VfsEntry(VfsDevice* device, VfsEntry* parent, std::string path);
  virtual ~VfsEntry() = default;

  VfsEntry(const VfsEntry&) = delete;
  VfsEntry& operator=(const VfsEntry&) = delete;
  VfsEntry(VfsEntry&&) = delete;
  VfsEntry& operator=(VfsEntry&&) = delete;

  [[nodiscard]] VfsDevice* device() const noexcept { return device_; }
  [[nodiscard]] VfsEntry* parent() const noexcept { return parent_; }
  [[nodiscard]] const std::string& path() const noexcept { return path_; }
  [[nodiscard]] const std::string& name() const noexcept { return name_; }
  [[nodiscard]] std::string absolute_path() const;

  [[nodiscard]] VfsAttributes attributes() const noexcept { return attributes_; }
  [[nodiscard]] bool is_directory() const noexcept {
    return HasAttribute(attributes_, VfsAttributes::kDirectory);
  }
  [[nodiscard]] bool is_read_only() const noexcept {
    return HasAttribute(attributes_, VfsAttributes::kReadOnly);
  }

  [[nodiscard]] std::uint64_t size() const noexcept { return size_; }
  [[nodiscard]] std::uint64_t allocation_size() const noexcept { return allocation_size_; }
  [[nodiscard]] const VfsTimestamps& timestamps() const noexcept { return timestamps_; }

  [[nodiscard]] const std::vector<std::unique_ptr<VfsEntry>>& children() const noexcept {
    return children_;
  }

  // Case-insensitive direct child lookup.
  [[nodiscard]] virtual VfsEntry* GetChild(std::string_view name);
  [[nodiscard]] virtual const VfsEntry* GetChild(std::string_view name) const;

  // Case-insensitive relative path resolution from this entry ('\' or '/').
  [[nodiscard]] VfsEntry* ResolvePath(std::string_view relative_path);
  [[nodiscard]] const VfsEntry* ResolvePath(std::string_view relative_path) const;

  virtual VfsStatus Open(VfsFileAccess access, std::unique_ptr<VfsFile>* out_file) = 0;

  // Convenience helper reading the full file payload into a byte vector.
  VfsStatus ReadAll(std::vector<std::byte>* out_data);

  virtual VfsStatus CreateEntry(std::string_view name, VfsAttributes attributes,
                                VfsEntry** out_entry);
  virtual VfsStatus Delete();

  void DumpTree(std::ostream& out, std::size_t indent = 0U) const;

 protected:
  VfsEntry* AddChild(std::unique_ptr<VfsEntry> child);
  bool RemoveChild(const VfsEntry* child);

  void set_attributes(VfsAttributes attributes) noexcept { attributes_ = attributes; }
  void set_size(std::uint64_t size) noexcept { size_ = size; }
  void set_allocation_size(std::uint64_t allocation_size) noexcept {
    allocation_size_ = allocation_size;
  }
  void set_timestamps(const VfsTimestamps& timestamps) noexcept { timestamps_ = timestamps; }

  VfsDevice* device_ = nullptr;
  VfsEntry* parent_ = nullptr;
  std::string path_;
  std::string name_;
  VfsAttributes attributes_ = VfsAttributes::kNormal;
  std::uint64_t size_ = 0U;
  std::uint64_t allocation_size_ = 0U;
  VfsTimestamps timestamps_{};
  std::vector<std::unique_ptr<VfsEntry>> children_;
};

}  // namespace xmetal::vfs
