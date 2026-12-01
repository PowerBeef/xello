// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/vfs/host_path_device.h"

#include "vfs_util.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace xello::vfs {

namespace {

constexpr std::uint64_t k_host_block_size = 4096ULL;
constexpr std::string_view k_atomic_temp_marker = ".xello_tmp.";

[[nodiscard]] bool IsAtomicTempFileName(std::string_view name) noexcept {
  return !name.empty() && name.front() == '.' &&
         name.find(k_atomic_temp_marker) != std::string_view::npos;
}

[[nodiscard]] bool FsyncFdLoop(int fd) noexcept {
  if (fd < 0) {
    return false;
  }
  while (::fsync(fd) != 0) {
    if (errno == EINTR) {
      continue;
    }
    return false;
  }
  return true;
}

[[nodiscard]] std::filesystem::path MakeSiblingTempPath(const std::filesystem::path& target_path) {
  static std::atomic<std::uint64_t> temp_seq{0U};
  const std::uint64_t seq = temp_seq.fetch_add(1U, std::memory_order_relaxed);
  const std::string base = target_path.filename().string();
  const std::string tmp_name = "." + base + std::string(k_atomic_temp_marker) +
                               std::to_string(static_cast<long long>(::getpid())) + "." +
                               std::to_string(seq);
  const std::filesystem::path parent = target_path.parent_path();
  return parent.empty() ? std::filesystem::path(tmp_name) : (parent / tmp_name);
}

[[nodiscard]] bool CopyFdContents(int src_fd, int dst_fd) noexcept {
  if (src_fd < 0 || dst_fd < 0) {
    return false;
  }
  struct stat st{};
  if (::fstat(src_fd, &st) != 0) {
    return false;
  }
  const auto total_size = static_cast<std::uint64_t>(std::max<off_t>(0, st.st_size));
  std::array<std::byte, 64U * 1024U> buf{};
  std::uint64_t offset = 0U;
  while (offset < total_size) {
    const std::size_t chunk =
        static_cast<std::size_t>(std::min<std::uint64_t>(buf.size(), total_size - offset));
    std::size_t bytes_read = 0U;
    if (!detail::PreadLoop(src_fd, offset, std::span<std::byte>(buf.data(), chunk), &bytes_read)) {
      return false;
    }
    if (bytes_read == 0U) {
      break;
    }
    std::size_t bytes_written = 0U;
    if (!detail::PwriteLoop(dst_fd, offset, std::span<const std::byte>(buf.data(), bytes_read),
                            &bytes_written) ||
        bytes_written != bytes_read) {
      return false;
    }
    offset += bytes_read;
  }
  return true;
}

[[nodiscard]] int OpenSiblingTempFile(const std::filesystem::path& target_path,
                                      std::filesystem::path* out_temp_path) {
  for (int attempt = 0; attempt < 32; ++attempt) {
    std::filesystem::path candidate = MakeSiblingTempPath(target_path);
    const int fd = ::open(candidate.c_str(), O_CREAT | O_EXCL | O_RDWR, 0644);
    if (fd >= 0) {
      if (out_temp_path != nullptr) {
        *out_temp_path = std::move(candidate);
      }
      return fd;
    }
    if (errno != EEXIST) {
      return -1;
    }
  }
  return -1;
}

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
  HostPathFile(VfsEntry* entry, HostPathEntry* host_entry, int fd, VfsFileAccess access,
               bool atomic_mode) noexcept
      : VfsFile(entry, access),
        host_entry_(host_entry),
        fd_(fd),
        atomic_mode_(atomic_mode && HasWriteAccess(access)) {}

  ~HostPathFile() override { Close(); }

  VfsStatus ReadSync(std::span<std::byte> buffer, std::uint64_t byte_offset,
                     std::size_t* out_bytes_read) override;
  VfsStatus WriteSync(std::span<const std::byte> buffer, std::uint64_t byte_offset,
                      std::size_t* out_bytes_written) override;
  VfsStatus SetLength(std::uint64_t new_length) override;
  VfsStatus Flush() override;
  VfsStatus CommitAtomic() override;
  void Close() noexcept override;

 private:
  [[nodiscard]] VfsStatus EnsureAtomicStaging();
  [[nodiscard]] VfsStatus CommitAtomicInternal(bool reopen_after_commit);
  [[nodiscard]] int OpenTargetFd() const noexcept;
  void SyncEntryFromFd() noexcept;
  void SyncEntryFromPath() noexcept;

  HostPathEntry* host_entry_ = nullptr;
  int fd_ = -1;
  bool atomic_mode_ = false;
  bool using_staging_ = false;
  bool dirty_ = false;
  std::filesystem::path staging_path_;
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
      if (!IsValidHostEntryName(child_name) || IsAtomicTempFileName(child_name)) {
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
      if (IsAtomicTempFileName(entry_name) || !detail::EqualsIgnoreCaseAscii(entry_name, name)) {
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
      *out_file =
          std::make_unique<HostPathFile>(this, this, fd, access, host_device_->atomic_writes());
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

int HostPathFile::OpenTargetFd() const noexcept {
  if (host_entry_ == nullptr) {
    return -1;
  }
  int flags = O_RDONLY;
  if (HasReadAccess(access()) && HasWriteAccess(access())) {
    flags = O_RDWR;
  } else if (HasWriteAccess(access())) {
    flags = O_WRONLY;
  }
  return ::open(host_entry_->host_path().c_str(), flags);
}

VfsStatus HostPathFile::EnsureAtomicStaging() {
  if (using_staging_) {
    return VfsStatus::kSuccess;
  }
  if (host_entry_ == nullptr) {
    return VfsStatus::kIoError;
  }

  std::filesystem::path temp_path;
  const int staging_fd = OpenSiblingTempFile(host_entry_->host_path(), &temp_path);
  if (staging_fd < 0) {
    return VfsStatus::kIoError;
  }

  const int src_fd = ::open(host_entry_->host_path().c_str(), O_RDONLY);
  if (src_fd >= 0) {
    const bool copied = CopyFdContents(src_fd, staging_fd);
    ::close(src_fd);
    if (!copied) {
      ::close(staging_fd);
      (void)::unlink(temp_path.c_str());
      return VfsStatus::kIoError;
    }
  } else if (errno != ENOENT) {
    ::close(staging_fd);
    (void)::unlink(temp_path.c_str());
    return VfsStatus::kIoError;
  }

  if (fd_ >= 0) {
    ::close(fd_);
  }
  fd_ = staging_fd;
  staging_path_ = std::move(temp_path);
  using_staging_ = true;
  return VfsStatus::kSuccess;
}

VfsStatus HostPathFile::CommitAtomicInternal(bool reopen_after_commit) {
  if (host_entry_ == nullptr) {
    return VfsStatus::kIoError;
  }
  const std::filesystem::path& target_path = host_entry_->host_path();
  const std::filesystem::path parent_dir = target_path.parent_path();

  if (using_staging_) {
    if (!dirty_) {
      if (!reopen_after_commit) {
        if (fd_ >= 0) {
          ::close(fd_);
          fd_ = -1;
        }
        if (!staging_path_.empty()) {
          (void)::unlink(staging_path_.c_str());
          staging_path_.clear();
        }
        using_staging_ = false;
      }
      return VfsStatus::kSuccess;
    }

    if (fd_ < 0 || !FsyncFdLoop(fd_)) {
      return VfsStatus::kIoError;
    }
    if (::close(fd_) != 0) {
      fd_ = -1;
      (void)::unlink(staging_path_.c_str());
      staging_path_.clear();
      using_staging_ = false;
      return VfsStatus::kIoError;
    }
    fd_ = -1;

    if (::rename(staging_path_.c_str(), target_path.c_str()) != 0) {
      (void)::unlink(staging_path_.c_str());
      staging_path_.clear();
      using_staging_ = false;
      return VfsStatus::kIoError;
    }

    staging_path_.clear();
    using_staging_ = false;
    dirty_ = false;

    const VfsStatus dir_sync = FsyncHostDirectory(parent_dir);
    SyncEntryFromPath();

    if (reopen_after_commit) {
      fd_ = OpenTargetFd();
      if (fd_ < 0) {
        return VfsStatus::kIoError;
      }
    }
    return dir_sync;
  }

  // Non-staged writable file: snapshot through sibling temp -> fsync -> close -> rename -> fsync.
  if (fd_ < 0) {
    return VfsStatus::kClosed;
  }
  if (!HasWriteAccess(access())) {
    return VfsStatus::kSuccess;
  }
  if (!FsyncFdLoop(fd_)) {
    return VfsStatus::kIoError;
  }

  std::filesystem::path temp_path;
  const int tmp_fd = OpenSiblingTempFile(target_path, &temp_path);
  if (tmp_fd < 0) {
    return VfsStatus::kIoError;
  }
  const int src_fd = ::open(target_path.c_str(), O_RDONLY);
  const bool copied = (src_fd >= 0) && CopyFdContents(src_fd, tmp_fd);
  if (src_fd >= 0) {
    ::close(src_fd);
  }
  if (!copied || !FsyncFdLoop(tmp_fd)) {
    ::close(tmp_fd);
    (void)::unlink(temp_path.c_str());
    return VfsStatus::kIoError;
  }
  if (::close(tmp_fd) != 0) {
    (void)::unlink(temp_path.c_str());
    return VfsStatus::kIoError;
  }
  if (::rename(temp_path.c_str(), target_path.c_str()) != 0) {
    (void)::unlink(temp_path.c_str());
    return VfsStatus::kIoError;
  }

  const VfsStatus dir_sync = FsyncHostDirectory(parent_dir);
  SyncEntryFromPath();
  dirty_ = false;

  if (reopen_after_commit) {
    const int reopened = OpenTargetFd();
    if (reopened < 0) {
      return VfsStatus::kIoError;
    }
    ::close(fd_);
    fd_ = reopened;
  }
  return dir_sync;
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
  if (atomic_mode_) {
    const VfsStatus stage_status = EnsureAtomicStaging();
    if (stage_status != VfsStatus::kSuccess) {
      return stage_status;
    }
  }
  if (!detail::PwriteLoop(fd_, byte_offset, buffer, out_bytes_written)) {
    return VfsStatus::kIoError;
  }
  dirty_ = true;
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
  if (atomic_mode_) {
    const VfsStatus stage_status = EnsureAtomicStaging();
    if (stage_status != VfsStatus::kSuccess) {
      return stage_status;
    }
  }
  if (::ftruncate(fd_, static_cast<off_t>(new_length)) != 0) {
    return VfsStatus::kIoError;
  }
  dirty_ = true;
  SyncEntryFromFd();
  return VfsStatus::kSuccess;
}

VfsStatus HostPathFile::Flush() {
  if (!is_open() || fd_ < 0) {
    return VfsStatus::kClosed;
  }
  if (!HasWriteAccess(access())) {
    return VfsStatus::kSuccess;
  }
  if (atomic_mode_) {
    return CommitAtomicInternal(/*reopen_after_commit=*/true);
  }
  if (!FsyncFdLoop(fd_)) {
    return VfsStatus::kIoError;
  }
  SyncEntryFromFd();
  dirty_ = false;
  return VfsStatus::kSuccess;
}

VfsStatus HostPathFile::CommitAtomic() {
  if (!is_open() || fd_ < 0) {
    return VfsStatus::kClosed;
  }
  if (!HasWriteAccess(access())) {
    return VfsStatus::kSuccess;
  }
  return CommitAtomicInternal(/*reopen_after_commit=*/true);
}

void HostPathFile::Close() noexcept {
  if (using_staging_) {
    if (dirty_) {
      try {
        (void)CommitAtomicInternal(/*reopen_after_commit=*/false);
      } catch (...) {
        dirty_ = false;
      }
    }
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
    if (!staging_path_.empty()) {
      (void)::unlink(staging_path_.c_str());
      staging_path_.clear();
    }
    using_staging_ = false;
  } else if (fd_ >= 0) {
    if (dirty_ && HasWriteAccess(access())) {
      (void)FsyncFdLoop(fd_);
    }
    SyncEntryFromFd();
    ::close(fd_);
    fd_ = -1;
  }
  dirty_ = false;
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

void HostPathFile::SyncEntryFromPath() noexcept {
  if (host_entry_ == nullptr) {
    return;
  }
  struct stat st{};
  if (::stat(host_entry_->host_path().c_str(), &st) == 0) {
    host_entry_->RefreshMetadataFromStat(st);
  }
}

}  // namespace

VfsStatus FsyncHostDirectory(const std::filesystem::path& dir_path) noexcept {
  const char* dir_cstr = dir_path.empty() ? "." : dir_path.c_str();
  const int dir_fd = ::open(dir_cstr, O_RDONLY | O_DIRECTORY);
  if (dir_fd < 0) {
    return VfsStatus::kIoError;
  }
  const bool synced = FsyncFdLoop(dir_fd);
  ::close(dir_fd);
  return synced ? VfsStatus::kSuccess : VfsStatus::kIoError;
}

VfsStatus WriteHostFileAtomic(const std::filesystem::path& target_path,
                              std::span<const std::byte> data) {
  if (target_path.empty()) {
    return VfsStatus::kInvalidPath;
  }
  const std::filesystem::path parent_dir = target_path.parent_path();
  if (!parent_dir.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(parent_dir, ec);
    if (ec) {
      return VfsStatus::kIoError;
    }
  }

  std::filesystem::path temp_path;
  const int tmp_fd = OpenSiblingTempFile(target_path, &temp_path);
  if (tmp_fd < 0) {
    return VfsStatus::kIoError;
  }

  std::size_t written = 0U;
  if (!data.empty() &&
      (!detail::PwriteLoop(tmp_fd, 0U, data, &written) || written != data.size())) {
    ::close(tmp_fd);
    (void)::unlink(temp_path.c_str());
    return VfsStatus::kIoError;
  }

  if (!FsyncFdLoop(tmp_fd)) {
    ::close(tmp_fd);
    (void)::unlink(temp_path.c_str());
    return VfsStatus::kIoError;
  }

  if (::close(tmp_fd) != 0) {
    (void)::unlink(temp_path.c_str());
    return VfsStatus::kIoError;
  }

  if (::rename(temp_path.c_str(), target_path.c_str()) != 0) {
    (void)::unlink(temp_path.c_str());
    return VfsStatus::kIoError;
  }

  return FsyncHostDirectory(parent_dir);
}

HostPathDevice::HostPathDevice(std::string_view mount_path, std::filesystem::path host_root,
                               bool read_only, bool atomic_writes)
    : VfsDevice(mount_path),
      host_root_(std::move(host_root)),
      read_only_(read_only),
      atomic_writes_(atomic_writes && !read_only) {}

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

}  // namespace xello::vfs
