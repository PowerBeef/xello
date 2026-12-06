// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/vfs/zarchive_device.h"

#include "vfs_util.h"

#include <algorithm>
#include <limits>
#include <utility>
#include <zarchive/zarchivereader.h>

namespace xello::vfs {

namespace {

constexpr std::size_t k_max_zarchive_depth = 64U;

class ZArchiveFile final : public VfsFile {
 public:
  ZArchiveFile(std::shared_ptr<VfsDevice> device_owner, const DiscZArchiveDevice* device,
               std::shared_ptr<VfsEntry> entry_owner, VfsEntry* entry,
               ZArchiveNodeHandle node_handle, std::uint64_t file_size,
               VfsFileAccess access) noexcept
      : VfsFile(entry, std::move(entry_owner), std::move(device_owner), access),
        device_(device),
        node_handle_(node_handle),
        file_size_(file_size) {}

  VfsStatus ReadSync(std::span<std::byte> buffer, std::uint64_t byte_offset,
                     std::size_t* out_bytes_read) override {
    if (out_bytes_read != nullptr) {
      *out_bytes_read = 0U;
    }
    if (!is_open()) {
      return VfsStatus::kClosed;
    }
    if (!HasReadAccess(access())) {
      return VfsStatus::kAccessDenied;
    }
    if (byte_offset >= file_size_ || buffer.empty()) {
      return VfsStatus::kSuccess;
    }

    const std::uint64_t remaining = file_size_ - byte_offset;
    const std::size_t to_read =
        static_cast<std::size_t>(std::min<std::uint64_t>(buffer.size(), remaining));
    return device_->ReadNode(node_handle_, byte_offset, buffer.subspan(0, to_read), out_bytes_read);
  }

 private:
  const DiscZArchiveDevice* device_ = nullptr;
  ZArchiveNodeHandle node_handle_ = ZARCHIVE_INVALID_NODE;
  std::uint64_t file_size_ = 0U;
};

class ZArchiveEntry final : public VfsEntry {
 public:
  ZArchiveEntry(DiscZArchiveDevice* device, VfsEntry* parent, std::string path,
                ZArchiveNodeHandle node_handle, std::uint64_t size, VfsAttributes attributes)
      : VfsEntry(device, parent, std::move(path)), zar_device_(device), node_handle_(node_handle) {
    set_attributes(attributes);
    set_size(size);
    set_allocation_size(size);
  }

  VfsStatus Open(VfsFileAccess access, std::unique_ptr<VfsFile>* out_file) override {
    if (out_file != nullptr) {
      out_file->reset();
    }
    if (is_directory()) {
      return VfsStatus::kIsADirectory;
    }
    if (HasWriteAccess(access)) {
      return VfsStatus::kReadOnly;
    }
    const LockedVfsDevice dev_lock = LockDevice();
    if (!dev_lock) {
      return VfsStatus::kNotMounted;
    }
    if (out_file != nullptr) {
      auto* zar_dev = static_cast<const DiscZArchiveDevice*>(dev_lock.raw);
      *out_file = std::make_unique<ZArchiveFile>(dev_lock.owner, zar_dev, shared_self(), this,
                                                 node_handle_, size(), access);
    }
    return VfsStatus::kSuccess;
  }

  VfsStatus PopulateTree(ZArchiveReader* reader, std::string_view zar_rel_path, std::size_t depth) {
    if (depth > k_max_zarchive_depth) {
      return VfsStatus::kInvalidFormat;
    }

    const std::uint32_t count = reader->GetDirEntryCount(node_handle_);
    for (std::uint32_t i = 0U; i < count; ++i) {
      ZArchiveReader::DirEntry dir_entry{};
      if (!reader->GetDirEntry(node_handle_, i, dir_entry) ||
          !detail::IsValidVfsEntryName(dir_entry.name)) {
        return VfsStatus::kInvalidFormat;
      }

      std::string child_zar_path;
      if (zar_rel_path.empty()) {
        child_zar_path = std::string(dir_entry.name);
      } else {
        child_zar_path.reserve(zar_rel_path.size() + 1U + dir_entry.name.size());
        child_zar_path.append(zar_rel_path);
        child_zar_path.push_back('/');
        child_zar_path.append(dir_entry.name);
      }

      const ZArchiveNodeHandle child_handle =
          reader->LookUp(child_zar_path, dir_entry.isFile, dir_entry.isDirectory);
      if (child_handle == ZARCHIVE_INVALID_NODE) {
        return VfsStatus::kInvalidFormat;
      }

      const VfsAttributes attrs = dir_entry.isDirectory
                                      ? (VfsAttributes::kDirectory | VfsAttributes::kReadOnly)
                                      : (VfsAttributes::kNormal | VfsAttributes::kReadOnly);
      const std::uint64_t child_size = dir_entry.isFile ? reader->GetFileSize(child_handle) : 0ULL;
      std::string child_vfs_path = detail::JoinRelativePath(path(), dir_entry.name);

      auto child = std::make_shared<ZArchiveEntry>(zar_device_, this, std::move(child_vfs_path),
                                                   child_handle, child_size, attrs);
      ZArchiveEntry* child_raw = child.get();
      AddChild(std::move(child));

      if (dir_entry.isDirectory) {
        const VfsStatus status = child_raw->PopulateTree(reader, child_zar_path, depth + 1U);
        if (status != VfsStatus::kSuccess) {
          return status;
        }
      }
    }
    return VfsStatus::kSuccess;
  }

 private:
  DiscZArchiveDevice* zar_device_ = nullptr;
  ZArchiveNodeHandle node_handle_ = ZARCHIVE_INVALID_NODE;
};

}  // namespace

DiscZArchiveDevice::DiscZArchiveDevice(std::string_view mount_path, std::filesystem::path host_path)
    : VfsDevice(mount_path), host_path_(std::move(host_path)) {}

DiscZArchiveDevice::~DiscZArchiveDevice() = default;

VfsStatus DiscZArchiveDevice::Mount() {
  set_mounted(false);
  set_root_entry(nullptr);
  reader_.reset();
  archive_file_size_ = 0U;

  std::error_code ec;
  if (!std::filesystem::is_regular_file(host_path_, ec)) {
    return VfsStatus::kNotFound;
  }
  archive_file_size_ = std::filesystem::file_size(host_path_, ec);
  if (ec) {
    return VfsStatus::kIoError;
  }

  std::unique_ptr<ZArchiveReader> reader(ZArchiveReader::OpenFromFile(host_path_));
  if (reader == nullptr) {
    return VfsStatus::kInvalidFormat;
  }

  const ZArchiveNodeHandle root_handle = reader->LookUp("", false, true);
  if (root_handle == ZARCHIVE_INVALID_NODE || !reader->IsDirectory(root_handle)) {
    return VfsStatus::kInvalidFormat;
  }

  auto root = std::make_shared<ZArchiveEntry>(this, nullptr, "", root_handle, 0ULL,
                                              VfsAttributes::kDirectory | VfsAttributes::kReadOnly);
  const VfsStatus populate_status = root->PopulateTree(reader.get(), "", 0U);
  if (populate_status != VfsStatus::kSuccess) {
    return populate_status;
  }

  reader_ = std::move(reader);
  set_root_entry(std::move(root));
  set_mounted(true);
  return VfsStatus::kSuccess;
}

std::uint32_t DiscZArchiveDevice::total_allocation_units() const noexcept {
  const std::uint64_t units = archive_file_size_ / bytes_per_sector();
  return static_cast<std::uint32_t>(
      std::min<std::uint64_t>(units, std::numeric_limits<std::uint32_t>::max()));
}

VfsStatus DiscZArchiveDevice::ReadNode(std::uint32_t node_handle, std::uint64_t offset,
                                       std::span<std::byte> buffer,
                                       std::size_t* out_bytes_read) const {
  if (out_bytes_read != nullptr) {
    *out_bytes_read = 0U;
  }
  if (reader_ == nullptr || !is_mounted()) {
    return VfsStatus::kNotMounted;
  }
  if (buffer.empty()) {
    return VfsStatus::kSuccess;
  }

  const std::uint64_t n = reader_->ReadFromFile(node_handle, offset, buffer.size(), buffer.data());
  if (out_bytes_read != nullptr) {
    *out_bytes_read = static_cast<std::size_t>(n);
  }
  return VfsStatus::kSuccess;
}

}  // namespace xello::vfs
