// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/vfs/host_path_device.h"

#include "vfs_util.h"

#include <algorithm>
#include <fcntl.h>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace xmetal::vfs {

namespace {

constexpr std::uint64_t k_host_block_size = 4096ULL;

[[nodiscard]] VfsTimestamps StatToTimestamps(const struct stat& st) noexcept {
  VfsTimestamps ts{};
  ts.create_timestamp =
      detail::UnixTimeToFiletime(st.st_birthtimespec.tv_sec, st.st_birthtimespec.tv_nsec);
  ts.access_timestamp = detail::UnixTimeToFiletime(st.st_atimespec.tv_sec, st.st_atimespec.tv_nsec);
  ts.write_timestamp = detail::UnixTimeToFiletime(st.st_mtimespec.tv_sec, st.st_mtimespec.tv_nsec);
  return ts;
}

[[nodiscard]] bool IsValidHostEntryName(std::string_view name) noexcept {
  if (name.empty() || name == "." || name == "..") {
    return false;
  }
  for (const char c : name) {
    if (c == '\0' || c == '/' || c == '\\') {
      return false;
    }
  }
  return true;
}

class HostPathEntry;

class HostPathFile final : public VfsFile {
 public:
  HostPathFile(VfsEntry* entry, HostPathEntry* host_entry, int fd, VfsFileAccess access) noexcept
      : VfsFile(entry, access), host_entry_(host_entry), fd_(fd) {}

  ~HostPathFile() override { Close(); }

  VfsStatus ReadSync(std::span<std::byte> buffer, std::uint64_t byte_offset,
                     std::size_t* out_bytes_read) override;
  VfsStatus WriteSync(std::span<const std::byte> buffer, std::uint64_t byte_offset,
                      std::size_t* out_bytes_written) override;
  VfsStatus SetLength(std::uint64_t new_length) override;
  void Close() noexcept override;

 private:
  void SyncEntryFromFd() noexcept;

  HostPathEntry* host_entry_ = nullptr;
  int fd_ = -1;
};

class HostPathEntry final : public VfsEntry {
 public:
  HostPathEntry(HostPathDevice* device, VfsEntry* parent, std::string path,
                std::filesystem::path host_path, VfsAttributes attributes, std::uint64_t size,
                VfsTimestamps timestamps)
      : VfsEntry(device, parent, std::move(path)),
        host_device_(device),
        host_path_(std::move(host_path)) {
    set_attributes(attributes);
    set_size(size);
    set_allocation_size((size + k_host_block_size - 1ULL) & ~(k_host_block_size - 1ULL));
    set_timestamps(timestamps);
  }

  [[nodiscard]] const std::filesystem::path& host_path() const noexcept { return host_path_; }

  void RefreshMetadataFromStat(const struct stat& st) noexcept {
    if (!is_directory()) {
      const auto new_size = static_cast<std::uint64_t>(std::max<off_t>(0, st.st_size));
      set_size(new_size);
      set_allocation_size((new_size + k_host_block_size - 1ULL) & ~(k_host_block_size - 1ULL));
    }
    set_timestamps(StatToTimestamps(st));
  }

  void PopulateRecursive(std::size_t depth = 0U) {
    constexpr std::size_t k_max_depth = 64U;
    if (!is_directory() || depth > k_max_depth) {
      return;
    }

    std::error_code ec;
    for (const auto& dir_entry : std::filesystem::directory_iterator(host_path_, ec)) {
      if (ec) {
        break;
      }
      const std::filesystem::path& child_host = dir_entry.path();
      const std::string child_name = child_host.filename().string();
      if (!IsValidHostEntryName(child_name)) {
        continue;
      }
      if (GetChildWithoutDiskScan(child_name) != nullptr) {
        continue;
      }

      struct stat st{};
      if (::stat(child_host.c_str(), &st) != 0) {
        continue;
      }
      const bool is_dir = S_ISDIR(st.st_mode);
      if (!is_dir && !S_ISREG(st.st_mode)) {
        continue;
      }

      VfsAttributes attrs = is_dir ? VfsAttributes::kDirectory : VfsAttributes::kNormal;
      if (host_device_->IsReadOnly()) {
        attrs |= VfsAttributes::kReadOnly;
      }
      const std::uint64_t file_size =
          is_dir ? 0ULL : static_cast<std::uint64_t>(std::max<off_t>(0, st.st_size));

      std::string child_vfs_path = detail::JoinRelativePath(path(), child_name);
      auto child =
          std::make_unique<HostPathEntry>(host_device_, this, std::move(child_vfs_path), child_host,
                                          attrs, file_size, StatToTimestamps(st));
      HostPathEntry* child_raw = child.get();
      AddChild(std::move(child));
      if (is_dir) {
        child_raw->PopulateRecursive(depth + 1U);
      }
    }
  }

  VfsEntry* GetChild(std::string_view name) override {
    if (VfsEntry* existing = GetChildWithoutDiskScan(name); existing != nullptr) {
      return existing;
    }
    if (!is_directory()) {
      return nullptr;
    }
    // Check host directory on disk in case files were added externally after mount.
    std::error_code ec;
    for (const auto& dir_entry : std::filesystem::directory_iterator(host_path_, ec)) {
      if (ec) {
        break;
      }
      const std::string entry_name = dir_entry.path().filename().string();
      if (!detail::EqualsIgnoreCaseAscii(entry_name, name)) {
        continue;
      }
      struct stat st{};
      if (::stat(dir_entry.path().c_str(), &st) != 0) {
        return nullptr;
      }
      const bool is_dir = S_ISDIR(st.st_mode);
      if (!is_dir && !S_ISREG(st.st_mode)) {
        return nullptr;
      }
      VfsAttributes attrs = is_dir ? VfsAttributes::kDirectory : VfsAttributes::kNormal;
      if (host_device_->IsReadOnly()) {
        attrs |= VfsAttributes::kReadOnly;
      }
      const std::uint64_t file_size =
          is_dir ? 0ULL : static_cast<std::uint64_t>(std::max<off_t>(0, st.st_size));
      std::string child_vfs_path = detail::JoinRelativePath(path(), entry_name);
      auto child =
          std::make_unique<HostPathEntry>(host_device_, this, std::move(child_vfs_path),
                                          dir_entry.path(), attrs, file_size, StatToTimestamps(st));
      HostPathEntry* child_raw = child.get();
      AddChild(std::move(child));
      if (is_dir) {
        child_raw->PopulateRecursive(1U);
      }
      return child_raw;
    }
    return nullptr;
  }

  VfsStatus Open(VfsFileAccess access, std::unique_ptr<VfsFile>* out_file) override {
    if (out_file != nullptr) {
      out_file->reset();
    }
    if (is_directory()) {
      return VfsStatus::kIsADirectory;
    }
    if (HasWriteAccess(access) && (host_device_->IsReadOnly() || is_read_only())) {
      return VfsStatus::kReadOnly;
    }

    int flags = O_RDONLY;
    if (HasReadAccess(access) && HasWriteAccess(access)) {
      flags = O_RDWR;
    } else if (HasWriteAccess(access)) {
      flags = O_WRONLY;
    }

    const int fd = ::open(host_path_.c_str(), flags);
    if (fd < 0) {
      return VfsStatus::kIoError;
    }

    struct stat st{};
    if (::fstat(fd, &st) == 0) {
      RefreshMetadataFromStat(st);
    }

    if (out_file != nullptr) {
      *out_file = std::make_unique<HostPathFile>(this, this, fd, access);
    } else {
      ::close(fd);
    }
    return VfsStatus::kSuccess;
  }

  VfsStatus CreateEntry(std::string_view name, VfsAttributes attributes,
                        VfsEntry** out_entry) override {
    if (out_entry != nullptr) {
      *out_entry = nullptr;
    }
    if (!is_directory()) {
      return VfsStatus::kNotADirectory;
    }
    if (host_device_->IsReadOnly()) {
      return VfsStatus::kReadOnly;
    }
    if (!IsValidHostEntryName(name)) {
      return VfsStatus::kInvalidPath;
    }
    if (GetChild(name) != nullptr) {
      return VfsStatus::kAlreadyExists;
    }

    const std::filesystem::path new_host_path = host_path_ / std::string(name);
    const bool create_dir = HasAttribute(attributes, VfsAttributes::kDirectory);
    if (create_dir) {
      std::error_code ec;
      if (!std::filesystem::create_directory(new_host_path, ec) || ec) {
        return VfsStatus::kIoError;
      }
    } else {
      const int fd = ::open(new_host_path.c_str(), O_CREAT | O_EXCL | O_RDWR, 0644);
      if (fd < 0) {
        return (errno == EEXIST) ? VfsStatus::kAlreadyExists : VfsStatus::kIoError;
      }
      ::close(fd);
    }

    struct stat st{};
    if (::stat(new_host_path.c_str(), &st) != 0) {
      return VfsStatus::kIoError;
    }

    const VfsAttributes final_attrs = create_dir ? (attributes | VfsAttributes::kDirectory)
                                                 : (attributes | VfsAttributes::kNormal);
    std::string child_vfs_path = detail::JoinRelativePath(path(), name);
    auto child =
        std::make_unique<HostPathEntry>(host_device_, this, std::move(child_vfs_path),
                                        new_host_path, final_attrs, 0ULL, StatToTimestamps(st));
    VfsEntry* child_raw = AddChild(std::move(child));
    if (out_entry != nullptr) {
      *out_entry = child_raw;
    }
    return VfsStatus::kSuccess;
  }

  VfsStatus Delete() override {
    if (host_device_->IsReadOnly()) {
      return VfsStatus::kReadOnly;
    }
    if (parent() == nullptr) {
      return VfsStatus::kAccessDenied;
    }
    std::error_code ec;
    if (!std::filesystem::remove(host_path_, ec) || ec) {
      return VfsStatus::kIoError;
    }
    auto* parent_host = static_cast<HostPathEntry*>(parent());
    parent_host->RemoveChildEntry(this);
    return VfsStatus::kSuccess;
  }

  void RemoveChildEntry(const VfsEntry* child) { (void)RemoveChild(child); }

 private:
  VfsEntry* GetChildWithoutDiskScan(std::string_view name) { return VfsEntry::GetChild(name); }

  HostPathDevice* host_device_ = nullptr;
  std::filesystem::path host_path_;
};

VfsStatus HostPathFile::ReadSync(std::span<std::byte> buffer, std::uint64_t byte_offset,
                                 std::size_t* out_bytes_read) {
  if (out_bytes_read != nullptr) {
    *out_bytes_read = 0U;
  }
  if (!is_open() || fd_ < 0) {
    return VfsStatus::kClosed;
  }
  if (!HasReadAccess(access())) {
    return VfsStatus::kAccessDenied;
  }
  if (buffer.empty()) {
    return VfsStatus::kSuccess;
  }
  if (!detail::PreadLoop(fd_, byte_offset, buffer, out_bytes_read)) {
    return VfsStatus::kIoError;
  }
  return VfsStatus::kSuccess;
}

VfsStatus HostPathFile::WriteSync(std::span<const std::byte> buffer, std::uint64_t byte_offset,
                                  std::size_t* out_bytes_written) {
  if (out_bytes_written != nullptr) {
    *out_bytes_written = 0U;
  }
  if (!is_open() || fd_ < 0) {
    return VfsStatus::kClosed;
  }
  if (!HasWriteAccess(access())) {
    return VfsStatus::kReadOnly;
  }
  if (buffer.empty()) {
    return VfsStatus::kSuccess;
  }
  if (!detail::PwriteLoop(fd_, byte_offset, buffer, out_bytes_written)) {
    return VfsStatus::kIoError;
  }
  // Immediately synchronize host file size and timestamps back to the VfsEntry.
  SyncEntryFromFd();
  return VfsStatus::kSuccess;
}

VfsStatus HostPathFile::SetLength(std::uint64_t new_length) {
  if (!is_open() || fd_ < 0) {
    return VfsStatus::kClosed;
  }
  if (!HasWriteAccess(access())) {
    return VfsStatus::kReadOnly;
  }
  if (::ftruncate(fd_, static_cast<off_t>(new_length)) != 0) {
    return VfsStatus::kIoError;
  }
  SyncEntryFromFd();
  return VfsStatus::kSuccess;
}

void HostPathFile::Close() noexcept {
  if (fd_ >= 0) {
    SyncEntryFromFd();
    ::close(fd_);
    fd_ = -1;
  }
  MarkClosed();
}

void HostPathFile::SyncEntryFromFd() noexcept {
  if (fd_ < 0 || host_entry_ == nullptr) {
    return;
  }
  struct stat st{};
  if (::fstat(fd_, &st) == 0) {
    host_entry_->RefreshMetadataFromStat(st);
  }
}

}  // namespace

HostPathDevice::HostPathDevice(std::string_view mount_path, std::filesystem::path host_root,
                               bool read_only)
    : VfsDevice(mount_path), host_root_(std::move(host_root)), read_only_(read_only) {}

VfsStatus HostPathDevice::Mount() {
  set_mounted(false);
  set_root_entry(nullptr);

  std::error_code ec;
  if (!std::filesystem::exists(host_root_, ec) || !std::filesystem::is_directory(host_root_, ec)) {
    return VfsStatus::kNotFound;
  }

  struct stat st{};
  if (::stat(host_root_.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
    return VfsStatus::kIoError;
  }

  VfsAttributes root_attrs = VfsAttributes::kDirectory;
  if (read_only_) {
    root_attrs |= VfsAttributes::kReadOnly;
  }

  auto root = std::make_unique<HostPathEntry>(this, nullptr, "", host_root_, root_attrs, 0ULL,
                                              StatToTimestamps(st));
  root->PopulateRecursive();
  set_root_entry(std::move(root));
  set_mounted(true);
  return VfsStatus::kSuccess;
}

std::uint32_t HostPathDevice::total_allocation_units() const noexcept {
  std::error_code ec;
  const auto info = std::filesystem::space(host_root_, ec);
  if (ec) {
    return 0U;
  }
  const std::uint64_t units = info.capacity / bytes_per_sector();
  return static_cast<std::uint32_t>(
      std::min<std::uint64_t>(units, std::numeric_limits<std::uint32_t>::max()));
}

std::uint32_t HostPathDevice::available_allocation_units() const noexcept {
  if (read_only_) {
    return 0U;
  }
  std::error_code ec;
  const auto info = std::filesystem::space(host_root_, ec);
  if (ec) {
    return 0U;
  }
  const std::uint64_t units = info.available / bytes_per_sector();
  return static_cast<std::uint32_t>(
      std::min<std::uint64_t>(units, std::numeric_limits<std::uint32_t>::max()));
}

}  // namespace xmetal::vfs
