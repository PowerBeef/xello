// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/vfs/vfs_file.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

namespace xello::vfs {

class VfsDevice;

namespace detail {
struct VfsDeviceAnchor;
}  // namespace detail

struct LockedVfsDevice {
  std::shared_ptr<VfsDevice> owner;
  VfsDevice* raw = nullptr;

  explicit operator bool() const noexcept { return raw != nullptr; }
};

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

class VfsEntry : public std::enable_shared_from_this<VfsEntry> {
 public:
  VfsEntry(VfsDevice* device, VfsEntry* parent, std::string path);
  virtual ~VfsEntry();

  VfsEntry(const VfsEntry&) = delete;
  VfsEntry& operator=(const VfsEntry&) = delete;
  VfsEntry(VfsEntry&&) = delete;
  VfsEntry& operator=(VfsEntry&&) = delete;

  [[nodiscard]] std::shared_ptr<VfsEntry> shared_self() noexcept { return weak_from_this().lock(); }
  [[nodiscard]] std::shared_ptr<const VfsEntry> shared_self() const noexcept {
    return weak_from_this().lock();
  }

  [[nodiscard]] VfsDevice* device() const noexcept;
  [[nodiscard]] std::shared_ptr<VfsDevice> device_shared() const noexcept;
  [[nodiscard]] VfsEntry* parent() const noexcept { return parent_; }
  [[nodiscard]] std::shared_ptr<VfsEntry> parent_shared() const noexcept {
    return weak_parent_.lock();
  }
  [[nodiscard]] const std::string& path() const noexcept { return path_; }
  [[nodiscard]] const std::string& name() const noexcept { return name_; }
  [[nodiscard]] std::string absolute_path() const;

  [[nodiscard]] VfsAttributes attributes() const noexcept {
    return attributes_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool is_directory() const noexcept {
    return HasAttribute(attributes(), VfsAttributes::kDirectory);
  }
  [[nodiscard]] bool is_read_only() const noexcept {
    return HasAttribute(attributes(), VfsAttributes::kReadOnly);
  }

  [[nodiscard]] virtual std::uint64_t size() const noexcept {
    return size_.load(std::memory_order_acquire);
  }
  [[nodiscard]] virtual std::uint64_t allocation_size() const noexcept {
    return allocation_size_.load(std::memory_order_acquire);
  }
  [[nodiscard]] virtual VfsTimestamps timestamps() const noexcept {
    return VfsTimestamps{
        .create_timestamp = create_timestamp_.load(std::memory_order_acquire),
        .access_timestamp = access_timestamp_.load(std::memory_order_acquire),
        .write_timestamp = write_timestamp_.load(std::memory_order_acquire),
    };
  }

  // Returns a thread-safe snapshot of child entries.
  [[nodiscard]] std::vector<std::shared_ptr<VfsEntry>> children() const;

  // Case-insensitive direct child lookup.
  [[nodiscard]] virtual std::shared_ptr<VfsEntry> GetChildShared(std::string_view name);
  [[nodiscard]] virtual std::shared_ptr<const VfsEntry> GetChildShared(std::string_view name) const;
  [[nodiscard]] virtual VfsEntry* GetChild(std::string_view name);
  [[nodiscard]] virtual const VfsEntry* GetChild(std::string_view name) const;

  // Case-insensitive relative path resolution from this entry ('\' or '/').
  [[nodiscard]] std::shared_ptr<VfsEntry> ResolvePathShared(std::string_view relative_path);
  [[nodiscard]] std::shared_ptr<const VfsEntry> ResolvePathShared(
      std::string_view relative_path) const;
  [[nodiscard]] VfsEntry* ResolvePath(std::string_view relative_path);
  [[nodiscard]] const VfsEntry* ResolvePath(std::string_view relative_path) const;

  virtual VfsStatus Open(VfsFileAccess access, std::unique_ptr<VfsFile>* out_file) = 0;

  // Convenience helper reading the full file payload into a byte vector.
  VfsStatus ReadAll(std::vector<std::byte>* out_data);

  virtual VfsStatus CreateEntryShared(std::string_view name, VfsAttributes attributes,
                                      std::shared_ptr<VfsEntry>* out_entry);
  virtual VfsStatus CreateEntry(std::string_view name, VfsAttributes attributes,
                                VfsEntry** out_entry);
  virtual VfsStatus Delete();

  void DumpTree(std::ostream& out, std::size_t indent = 0U) const;

 protected:
  [[nodiscard]] LockedVfsDevice LockDevice() const noexcept;

  VfsEntry* AddChild(std::shared_ptr<VfsEntry> child);
  // Inserts `child` if no case-insensitive match exists; returns existing or newly inserted entry.
  std::shared_ptr<VfsEntry> AddChildIfMissing(std::shared_ptr<VfsEntry> child,
                                              bool* out_inserted = nullptr);
  bool RemoveChild(const VfsEntry* child);

  // Updates parent pointer, relative path, and leaf name in-place while the owning device holds
  // exclusive tree synchronization.
  void RelocateLocked(VfsEntry* new_parent, std::string new_path);

  void set_attributes(VfsAttributes attributes) noexcept {
    attributes_.store(attributes, std::memory_order_release);
  }
  void set_size(std::uint64_t size) noexcept { size_.store(size, std::memory_order_release); }
  void set_allocation_size(std::uint64_t allocation_size) noexcept {
    allocation_size_.store(allocation_size, std::memory_order_release);
  }
  void set_timestamps(const VfsTimestamps& timestamps) noexcept {
    create_timestamp_.store(timestamps.create_timestamp, std::memory_order_release);
    access_timestamp_.store(timestamps.access_timestamp, std::memory_order_release);
    write_timestamp_.store(timestamps.write_timestamp, std::memory_order_release);
  }

  VfsDevice* device_ = nullptr;
  std::shared_ptr<detail::VfsDeviceAnchor> device_anchor_;
  VfsEntry* parent_ = nullptr;
  std::weak_ptr<VfsEntry> weak_parent_;
  std::string path_;
  std::string name_;
  std::atomic<VfsAttributes> attributes_{VfsAttributes::kNormal};
  std::atomic<std::uint64_t> size_{0U};
  std::atomic<std::uint64_t> allocation_size_{0U};
  std::atomic<std::uint64_t> create_timestamp_{0U};
  std::atomic<std::uint64_t> access_timestamp_{0U};
  std::atomic<std::uint64_t> write_timestamp_{0U};
  mutable std::mutex children_mutex_;
  std::vector<std::shared_ptr<VfsEntry>> children_;
};

}  // namespace xello::vfs
