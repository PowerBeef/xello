// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/vfs/host_path_device.h"

#include "vfs_util.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <dirent.h>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace xello::vfs {

namespace {

constexpr std::uint64_t k_host_block_size = 4096ULL;
constexpr std::string_view k_atomic_temp_marker = ".xello_tmp.";

class UniqueDir {
 public:
  UniqueDir() noexcept = default;
  explicit UniqueDir(DIR* dir) noexcept : dir_(dir) {}
  ~UniqueDir() { Reset(); }

  UniqueDir(const UniqueDir&) = delete;
  UniqueDir& operator=(const UniqueDir&) = delete;

  void Reset(DIR* new_dir = nullptr) noexcept {
    if (dir_ != nullptr) {
      (void)::closedir(dir_);
    }
    dir_ = new_dir;
  }

  [[nodiscard]] DIR* get() const noexcept { return dir_; }
  explicit operator bool() const noexcept { return dir_ != nullptr; }

 private:
  DIR* dir_ = nullptr;
};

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

[[nodiscard]] std::string MakeSiblingTempName(std::string_view base_name) {
  static std::atomic<std::uint64_t> temp_seq{0U};
  const std::uint64_t seq = temp_seq.fetch_add(1U, std::memory_order_relaxed);
  std::string tmp_name;
  tmp_name.reserve(base_name.size() + k_atomic_temp_marker.size() + 32U);
  tmp_name.push_back('.');
  tmp_name.append(base_name);
  tmp_name.append(k_atomic_temp_marker);
  tmp_name.append(std::to_string(static_cast<long long>(::getpid())));
  tmp_name.push_back('.');
  tmp_name.append(std::to_string(seq));
  return tmp_name;
}

[[nodiscard]] std::filesystem::path MakeSiblingTempPath(const std::filesystem::path& target_path) {
  const std::string tmp_name = MakeSiblingTempName(target_path.filename().string());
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

[[nodiscard]] int OpenSiblingTempFileAt(int parent_fd, std::string_view base_name,
                                        std::string* out_temp_name) {
  if (parent_fd < 0) {
    return -1;
  }
  for (int attempt = 0; attempt < 32; ++attempt) {
    std::string candidate = MakeSiblingTempName(base_name);
    const int fd = ::openat(parent_fd, candidate.c_str(),
                            O_CREAT | O_EXCL | O_RDWR | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (fd >= 0) {
      if (out_temp_name != nullptr) {
        *out_temp_name = std::move(candidate);
      }
      return fd;
    }
    if (errno != EEXIST) {
      return -1;
    }
  }
  return -1;
}

[[nodiscard]] int OpenSiblingTempFile(const std::filesystem::path& target_path,
                                      std::filesystem::path* out_temp_path) {
  for (int attempt = 0; attempt < 32; ++attempt) {
    std::filesystem::path candidate = MakeSiblingTempPath(target_path);
    const int fd =
        ::open(candidate.c_str(), O_CREAT | O_EXCL | O_RDWR | O_NOFOLLOW | O_CLOEXEC, 0644);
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

[[nodiscard]] std::string StripTrailingSlashes(const std::filesystem::path& p) {
  std::string s = p.string();
  while (s.size() > 1U && s.back() == '/') {
    s.pop_back();
  }
  return s;
}

[[nodiscard]] bool PathHasPrefixComponents(const std::filesystem::path& root,
                                           const std::filesystem::path& candidate) {
  auto root_it = root.begin();
  auto cand_it = candidate.begin();
  for (; root_it != root.end(); ++root_it, ++cand_it) {
    if (cand_it == candidate.end() || *root_it != *cand_it) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool VerifyFdContainedInRoot(int fd, const std::filesystem::path& canonical_root) {
  if (fd < 0 || canonical_root.empty()) {
    return false;
  }
  std::array<char, PATH_MAX> path_buf{};
  if (::fcntl(fd, F_GETPATH, path_buf.data()) != 0) {
    return false;
  }
  const std::filesystem::path actual_path(path_buf.data());
  return PathHasPrefixComponents(canonical_root, actual_path);
}

[[nodiscard]] bool VerifyPathContainedInRoot(const std::filesystem::path& candidate_path,
                                             const std::filesystem::path& canonical_root) {
  if (candidate_path.empty() || canonical_root.empty()) {
    return false;
  }
  std::error_code ec;
  const std::filesystem::path resolved = std::filesystem::canonical(candidate_path, ec);
  if (ec) {
    return false;
  }
  return PathHasPrefixComponents(canonical_root, resolved);
}

[[nodiscard]] bool OpenDirFdRelative(const HostPathDevice* device,
                                     std::span<const std::string_view> components,
                                     detail::UniqueFd* out_dir_fd, VfsStatus* out_status) {
  if (out_dir_fd != nullptr) {
    out_dir_fd->Reset();
  }
  if (device == nullptr || device->root_fd() < 0 || device->canonical_root().empty()) {
    if (out_status != nullptr) {
      *out_status = VfsStatus::kNotMounted;
    }
    return false;
  }

  if (components.empty()) {
    // Open "." relative to the pinned root_fd_ to get an independent open file description
    // (fresh directory offset, safe for concurrent readdir without sharing root_fd_'s offset).
    const int independent_fd =
        ::openat(device->root_fd(), ".", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (independent_fd < 0) {
      if (out_status != nullptr) {
        *out_status = VfsStatus::kIoError;
      }
      return false;
    }
    detail::UniqueFd root_open(independent_fd);
    if (!VerifyFdContainedInRoot(root_open.get(), device->canonical_root())) {
      if (out_status != nullptr) {
        *out_status = VfsStatus::kAccessDenied;
      }
      return false;
    }
    if (out_dir_fd != nullptr) {
      *out_dir_fd = std::move(root_open);
    }
    if (out_status != nullptr) {
      *out_status = VfsStatus::kSuccess;
    }
    return true;
  }

  int cur_fd = device->root_fd();
  detail::UniqueFd owned_fd;
  for (const std::string_view comp : components) {
    if (!IsValidHostEntryName(comp)) {
      if (out_status != nullptr) {
        *out_status = VfsStatus::kInvalidPath;
      }
      return false;
    }
    const std::string comp_str(comp);
    const int next_fd =
        ::openat(cur_fd, comp_str.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (next_fd < 0) {
      if (out_status != nullptr) {
        if (errno == ELOOP || errno == EACCES || errno == EPERM) {
          *out_status = VfsStatus::kAccessDenied;
        } else if (errno == ENOENT) {
          *out_status = VfsStatus::kNotFound;
        } else if (errno == ENOTDIR) {
          *out_status = VfsStatus::kNotADirectory;
        } else {
          *out_status = VfsStatus::kIoError;
        }
      }
      return false;
    }
    detail::UniqueFd candidate(next_fd);
    struct stat st{};
    if (::fstat(candidate.get(), &st) != 0 || !S_ISDIR(st.st_mode) ||
        !VerifyFdContainedInRoot(candidate.get(), device->canonical_root())) {
      if (out_status != nullptr) {
        *out_status = VfsStatus::kAccessDenied;
      }
      return false;
    }
    owned_fd = std::move(candidate);
    cur_fd = owned_fd.get();
  }

  if (out_dir_fd != nullptr) {
    *out_dir_fd = std::move(owned_fd);
  }
  if (out_status != nullptr) {
    *out_status = VfsStatus::kSuccess;
  }
  return true;
}

class HostPathEntry;

class HostPathFile final : public VfsFile {
 public:
  HostPathFile(std::shared_ptr<VfsDevice> device_owner,
               std::shared_ptr<HostPathEntry> host_entry_owner, HostPathDevice* host_device,
               HostPathEntry* host_entry, int fd, VfsFileAccess access, bool atomic_mode) noexcept;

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
  [[nodiscard]] VfsStatus EnsureAtomicStagingLocked();
  [[nodiscard]] VfsStatus CommitAtomicLocked(bool reopen_after_commit);
  [[nodiscard]] int OpenTargetFdLocked(int parent_fd, const std::string& leaf_name) const;
  void UnlinkStagingBestEffortLocked() noexcept;
  void SyncEntryFromFdLocked() noexcept;
  void SyncEntryFromParentLocked(int parent_fd, const std::string& leaf_name) noexcept;

  mutable std::mutex io_mutex_;
  std::shared_ptr<HostPathEntry> host_entry_owner_;
  HostPathDevice* host_device_ = nullptr;
  HostPathEntry* host_entry_ = nullptr;
  int fd_ = -1;
  bool atomic_mode_ = false;
  bool using_staging_ = false;
  bool dirty_ = false;
  std::string staging_name_;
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
  [[nodiscard]] bool is_deleted() const noexcept {
    return deleted_.load(std::memory_order_acquire);
  }

  void RefreshMetadataFromStat(const struct stat& st) noexcept {
    if (!is_directory()) {
      const auto new_size = static_cast<std::uint64_t>(std::max<off_t>(0, st.st_size));
      set_size(new_size);
      set_allocation_size((new_size + k_host_block_size - 1ULL) & ~(k_host_block_size - 1ULL));
    }
    set_timestamps(StatToTimestamps(st));
  }

  void PopulateRecursive(int dir_fd, std::size_t depth = 0U) {
    constexpr std::size_t k_max_depth = 64U;
    if (!is_directory() || depth > k_max_depth || dir_fd < 0 || host_device_ == nullptr) {
      return;
    }

    struct PendingDir {
      std::shared_ptr<HostPathEntry> entry;
      std::string name;
    };
    std::vector<PendingDir> pending_dirs;

    {
      const int scan_fd = ::openat(dir_fd, ".", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      if (scan_fd < 0) {
        return;
      }
      UniqueDir dir(::fdopendir(scan_fd));
      if (!dir) {
        ::close(scan_fd);
        return;
      }

      while (const struct dirent* ent = ::readdir(dir.get())) {
        const std::string_view child_name(ent->d_name);
        if (!IsValidHostEntryName(child_name) || IsAtomicTempFileName(child_name)) {
          continue;
        }
        if (VfsEntry::GetChildShared(child_name) != nullptr) {
          continue;
        }

        struct stat st{};
        if (::fstatat(dir_fd, ent->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0) {
          continue;
        }
        if (S_ISLNK(st.st_mode)) {
          continue;
        }
        const bool is_dir = S_ISDIR(st.st_mode);
        if (!is_dir && !S_ISREG(st.st_mode)) {
          continue;
        }

        const std::filesystem::path child_host = host_path_ / std::string(child_name);
        if (!VerifyPathContainedInRoot(child_host, host_device_->canonical_root())) {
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
            std::make_shared<HostPathEntry>(host_device_, this, std::move(child_vfs_path),
                                            child_host, attrs, file_size, StatToTimestamps(st));
        bool inserted = false;
        std::shared_ptr<VfsEntry> stored = AddChildIfMissing(child, &inserted);
        if (is_dir && inserted && stored != nullptr) {
          pending_dirs.push_back(PendingDir{
              .entry = std::static_pointer_cast<HostPathEntry>(stored),
              .name = std::string(child_name),
          });
        }
      }
    }

    for (const PendingDir& sub : pending_dirs) {
      const int sub_fd =
          ::openat(dir_fd, sub.name.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      if (sub_fd < 0) {
        continue;
      }
      detail::UniqueFd owned_sub_fd(sub_fd);
      struct stat sub_st{};
      if (::fstat(owned_sub_fd.get(), &sub_st) != 0 || !S_ISDIR(sub_st.st_mode) ||
          !VerifyFdContainedInRoot(owned_sub_fd.get(), host_device_->canonical_root())) {
        continue;
      }
      sub.entry->PopulateRecursive(owned_sub_fd.get(), depth + 1U);
    }
  }

  std::shared_ptr<VfsEntry> GetChildShared(std::string_view name) override {
    if (std::shared_ptr<VfsEntry> existing = VfsEntry::GetChildShared(name)) {
      return existing;
    }
    if (!is_directory() || !IsValidHostEntryName(name) || IsAtomicTempFileName(name) ||
        host_device_ == nullptr) {
      return nullptr;
    }

    // Check host directory on disk via pinned root FD + O_NOFOLLOW in case files were added
    // externally after mount.
    const std::vector<std::string_view> dir_parts = detail::SplitPathComponents(path());
    detail::UniqueFd dir_fd;
    VfsStatus dir_status = VfsStatus::kSuccess;
    if (!OpenDirFdRelative(host_device_, dir_parts, &dir_fd, &dir_status)) {
      return nullptr;
    }

    std::string matched_name;
    struct stat matched_st{};
    bool found = false;
    {
      const int scan_fd =
          ::openat(dir_fd.get(), ".", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      if (scan_fd < 0) {
        return nullptr;
      }
      UniqueDir dir(::fdopendir(scan_fd));
      if (!dir) {
        ::close(scan_fd);
        return nullptr;
      }
      while (const struct dirent* ent = ::readdir(dir.get())) {
        const std::string_view entry_name(ent->d_name);
        if (!IsValidHostEntryName(entry_name) || IsAtomicTempFileName(entry_name) ||
            !detail::EqualsIgnoreCaseAscii(entry_name, name)) {
          continue;
        }
        struct stat st{};
        if (::fstatat(dir_fd.get(), ent->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0) {
          return nullptr;
        }
        if (S_ISLNK(st.st_mode)) {
          return nullptr;
        }
        if (!S_ISDIR(st.st_mode) && !S_ISREG(st.st_mode)) {
          return nullptr;
        }
        matched_name = std::string(entry_name);
        matched_st = st;
        found = true;
        break;
      }
    }

    if (!found) {
      return nullptr;
    }

    const bool is_dir = S_ISDIR(matched_st.st_mode);
    const std::filesystem::path child_host = host_path_ / matched_name;
    detail::UniqueFd sub_dir_fd;
    if (is_dir) {
      const int raw_sub = ::openat(dir_fd.get(), matched_name.c_str(),
                                   O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      if (raw_sub < 0) {
        return nullptr;
      }
      sub_dir_fd.Reset(raw_sub);
      struct stat sub_st{};
      if (::fstat(sub_dir_fd.get(), &sub_st) != 0 || !S_ISDIR(sub_st.st_mode) ||
          !VerifyFdContainedInRoot(sub_dir_fd.get(), host_device_->canonical_root())) {
        return nullptr;
      }
      matched_st = sub_st;
    } else if (!VerifyPathContainedInRoot(child_host, host_device_->canonical_root())) {
      return nullptr;
    }

    VfsAttributes attrs = is_dir ? VfsAttributes::kDirectory : VfsAttributes::kNormal;
    if (host_device_->IsReadOnly()) {
      attrs |= VfsAttributes::kReadOnly;
    }
    const std::uint64_t file_size =
        is_dir ? 0ULL : static_cast<std::uint64_t>(std::max<off_t>(0, matched_st.st_size));
    std::string child_vfs_path = detail::JoinRelativePath(path(), matched_name);
    auto child =
        std::make_shared<HostPathEntry>(host_device_, this, std::move(child_vfs_path), child_host,
                                        attrs, file_size, StatToTimestamps(matched_st));
    bool inserted = false;
    std::shared_ptr<VfsEntry> stored = AddChildIfMissing(child, &inserted);
    if (is_dir && inserted && stored != nullptr && sub_dir_fd) {
      std::static_pointer_cast<HostPathEntry>(stored)->PopulateRecursive(sub_dir_fd.get(), 1U);
    }
    return stored;
  }

  VfsEntry* GetChild(std::string_view name) override { return GetChildShared(name).get(); }

  VfsStatus Open(VfsFileAccess access, std::unique_ptr<VfsFile>* out_file) override {
    if (out_file != nullptr) {
      out_file->reset();
    }
    if (is_directory()) {
      return VfsStatus::kIsADirectory;
    }
    if (host_device_ == nullptr) {
      return VfsStatus::kNotMounted;
    }
    if (HasWriteAccess(access) && (host_device_->IsReadOnly() || is_read_only())) {
      return VfsStatus::kReadOnly;
    }

    const std::vector<std::string_view> parts = detail::SplitPathComponents(path());
    if (parts.empty()) {
      return VfsStatus::kInvalidPath;
    }
    const std::string leaf_name(parts.back());
    if (!IsValidHostEntryName(leaf_name)) {
      return VfsStatus::kInvalidPath;
    }

    detail::UniqueFd parent_fd;
    VfsStatus dir_status = VfsStatus::kSuccess;
    const std::span<const std::string_view> parent_parts(parts.data(), parts.size() - 1U);
    if (!OpenDirFdRelative(host_device_, parent_parts, &parent_fd, &dir_status)) {
      return dir_status;
    }

    int flags = O_RDONLY | O_NOFOLLOW | O_CLOEXEC;
    if (HasReadAccess(access) && HasWriteAccess(access)) {
      flags = O_RDWR | O_NOFOLLOW | O_CLOEXEC;
    } else if (HasWriteAccess(access)) {
      flags = O_WRONLY | O_NOFOLLOW | O_CLOEXEC;
    }

    const int raw_fd = ::openat(parent_fd.get(), leaf_name.c_str(), flags);
    if (raw_fd < 0) {
      if (errno == ELOOP || errno == EACCES || errno == EPERM) {
        return VfsStatus::kAccessDenied;
      }
      return VfsStatus::kIoError;
    }
    detail::UniqueFd fd(raw_fd);

    struct stat st{};
    if (::fstat(fd.get(), &st) != 0) {
      return VfsStatus::kIoError;
    }
    if (!S_ISREG(st.st_mode)) {
      return S_ISDIR(st.st_mode) ? VfsStatus::kIsADirectory : VfsStatus::kAccessDenied;
    }
    if (!VerifyFdContainedInRoot(fd.get(), host_device_->canonical_root())) {
      return VfsStatus::kAccessDenied;
    }
    RefreshMetadataFromStat(st);

    if (out_file != nullptr) {
      std::shared_ptr<VfsDevice> dev_owner = host_device_->shared_self();
      std::shared_ptr<HostPathEntry> entry_owner =
          std::static_pointer_cast<HostPathEntry>(shared_self());
      *out_file =
          std::make_unique<HostPathFile>(std::move(dev_owner), std::move(entry_owner), host_device_,
                                         this, fd.Release(), access, host_device_->atomic_writes());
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
    if (host_device_ == nullptr) {
      return VfsStatus::kNotMounted;
    }
    if (host_device_->IsReadOnly()) {
      return VfsStatus::kReadOnly;
    }
    if (!IsValidHostEntryName(name) || IsAtomicTempFileName(name)) {
      return VfsStatus::kInvalidPath;
    }
    if (GetChildShared(name) != nullptr) {
      return VfsStatus::kAlreadyExists;
    }

    const std::vector<std::string_view> dir_parts = detail::SplitPathComponents(path());
    detail::UniqueFd dir_fd;
    VfsStatus dir_status = VfsStatus::kSuccess;
    if (!OpenDirFdRelative(host_device_, dir_parts, &dir_fd, &dir_status)) {
      return dir_status;
    }

    const std::string name_str(name);
    struct stat existing_st{};
    if (::fstatat(dir_fd.get(), name_str.c_str(), &existing_st, AT_SYMLINK_NOFOLLOW) == 0) {
      return S_ISLNK(existing_st.st_mode) ? VfsStatus::kAccessDenied : VfsStatus::kAlreadyExists;
    }

    const std::filesystem::path new_host_path = host_path_ / name_str;
    const bool create_dir = HasAttribute(attributes, VfsAttributes::kDirectory);
    if (create_dir) {
      if (::mkdirat(dir_fd.get(), name_str.c_str(), 0755) != 0) {
        return (errno == EEXIST) ? VfsStatus::kAlreadyExists : VfsStatus::kIoError;
      }
    } else {
      const int fd = ::openat(dir_fd.get(), name_str.c_str(),
                              O_CREAT | O_EXCL | O_RDWR | O_NOFOLLOW | O_CLOEXEC, 0644);
      if (fd < 0) {
        if (errno == ELOOP) {
          return VfsStatus::kAccessDenied;
        }
        return (errno == EEXIST) ? VfsStatus::kAlreadyExists : VfsStatus::kIoError;
      }
      const bool contained = VerifyFdContainedInRoot(fd, host_device_->canonical_root());
      ::close(fd);
      if (!contained) {
        (void)::unlinkat(dir_fd.get(), name_str.c_str(), 0);
        return VfsStatus::kAccessDenied;
      }
    }

    struct stat st{};
    if (::fstatat(dir_fd.get(), name_str.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0 ||
        S_ISLNK(st.st_mode) ||
        !VerifyPathContainedInRoot(new_host_path, host_device_->canonical_root())) {
      return VfsStatus::kAccessDenied;
    }

    const VfsAttributes final_attrs = create_dir ? (attributes | VfsAttributes::kDirectory)
                                                 : (attributes | VfsAttributes::kNormal);
    std::string child_vfs_path = detail::JoinRelativePath(path(), name);
    auto child =
        std::make_shared<HostPathEntry>(host_device_, this, std::move(child_vfs_path),
                                        new_host_path, final_attrs, 0ULL, StatToTimestamps(st));
    std::shared_ptr<VfsEntry> stored = AddChildIfMissing(std::move(child));
    if (out_entry != nullptr) {
      *out_entry = stored.get();
    }
    return VfsStatus::kSuccess;
  }

  VfsStatus Delete() override {
    // Keep `this` alive across parent detachment even if no HostPathFile currently references it.
    const std::shared_ptr<VfsEntry> self = shared_self();
    if (host_device_ == nullptr) {
      return VfsStatus::kNotMounted;
    }
    if (host_device_->IsReadOnly()) {
      return VfsStatus::kReadOnly;
    }
    if (parent() == nullptr) {
      return VfsStatus::kAccessDenied;
    }

    bool expected = false;
    if (!deleted_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
      return VfsStatus::kNotFound;
    }

    const std::vector<std::string_view> parts = detail::SplitPathComponents(path());
    if (parts.empty()) {
      deleted_.store(false, std::memory_order_release);
      return VfsStatus::kAccessDenied;
    }
    const std::string leaf_name(parts.back());
    if (!IsValidHostEntryName(leaf_name)) {
      deleted_.store(false, std::memory_order_release);
      return VfsStatus::kInvalidPath;
    }

    detail::UniqueFd parent_fd;
    VfsStatus dir_status = VfsStatus::kSuccess;
    const std::span<const std::string_view> parent_parts(parts.data(), parts.size() - 1U);
    if (!OpenDirFdRelative(host_device_, parent_parts, &parent_fd, &dir_status)) {
      deleted_.store(false, std::memory_order_release);
      return dir_status;
    }

    struct stat st{};
    if (::fstatat(parent_fd.get(), leaf_name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
      const int err = errno;
      deleted_.store(false, std::memory_order_release);
      return (err == ENOENT) ? VfsStatus::kNotFound : VfsStatus::kIoError;
    }
    if (S_ISLNK(st.st_mode)) {
      deleted_.store(false, std::memory_order_release);
      return VfsStatus::kAccessDenied;
    }

    const int unlink_flags = S_ISDIR(st.st_mode) ? AT_REMOVEDIR : 0;
    if (::unlinkat(parent_fd.get(), leaf_name.c_str(), unlink_flags) != 0) {
      deleted_.store(false, std::memory_order_release);
      return VfsStatus::kIoError;
    }

    auto* parent_host = static_cast<HostPathEntry*>(parent());
    parent_host->RemoveChildEntry(this);
    (void)self;
    return VfsStatus::kSuccess;
  }

  void RemoveChildEntry(const VfsEntry* child) { (void)RemoveChild(child); }

 private:
  HostPathDevice* host_device_ = nullptr;
  std::filesystem::path host_path_;
  std::atomic<bool> deleted_{false};
};

HostPathFile::HostPathFile(std::shared_ptr<VfsDevice> device_owner,
                           std::shared_ptr<HostPathEntry> host_entry_owner,
                           HostPathDevice* host_device, HostPathEntry* host_entry, int fd,
                           VfsFileAccess access, bool atomic_mode) noexcept
    : VfsFile(host_entry, host_entry_owner, std::move(device_owner), access),
      host_entry_owner_(std::move(host_entry_owner)),
      host_device_(host_device),
      host_entry_(host_entry),
      fd_(fd),
      atomic_mode_(atomic_mode && HasWriteAccess(access)) {}

VfsStatus HostPathFile::ReadSync(std::span<std::byte> buffer, std::uint64_t byte_offset,
                                 std::size_t* out_bytes_read) {
  if (out_bytes_read != nullptr) {
    *out_bytes_read = 0U;
  }
  std::scoped_lock lock(io_mutex_);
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

int HostPathFile::OpenTargetFdLocked(int parent_fd, const std::string& leaf_name) const {
  if (parent_fd < 0 || host_device_ == nullptr || !IsValidHostEntryName(leaf_name)) {
    return -1;
  }
  int flags = O_RDONLY | O_NOFOLLOW | O_CLOEXEC;
  if (HasReadAccess(access()) && HasWriteAccess(access())) {
    flags = O_RDWR | O_NOFOLLOW | O_CLOEXEC;
  } else if (HasWriteAccess(access())) {
    flags = O_WRONLY | O_NOFOLLOW | O_CLOEXEC;
  }
  const int fd = ::openat(parent_fd, leaf_name.c_str(), flags);
  if (fd < 0) {
    return -1;
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
      !VerifyFdContainedInRoot(fd, host_device_->canonical_root())) {
    ::close(fd);
    return -1;
  }
  return fd;
}

void HostPathFile::UnlinkStagingBestEffortLocked() noexcept {
  if (staging_name_.empty() || host_entry_ == nullptr || host_device_ == nullptr) {
    staging_name_.clear();
    return;
  }
  try {
    const std::vector<std::string_view> parts = detail::SplitPathComponents(host_entry_->path());
    if (!parts.empty()) {
      detail::UniqueFd parent_fd;
      VfsStatus status = VfsStatus::kSuccess;
      const std::span<const std::string_view> parent_parts(parts.data(), parts.size() - 1U);
      if (OpenDirFdRelative(host_device_, parent_parts, &parent_fd, &status)) {
        (void)::unlinkat(parent_fd.get(), staging_name_.c_str(), 0);
      }
    }
  } catch (...) {
    staging_name_.clear();
    return;
  }
  staging_name_.clear();
}

VfsStatus HostPathFile::EnsureAtomicStagingLocked() {
  if (using_staging_) {
    return VfsStatus::kSuccess;
  }
  if (host_entry_ == nullptr || host_device_ == nullptr) {
    return VfsStatus::kIoError;
  }
  if (host_entry_->is_deleted()) {
    // Entry has already been unlinked; keep operating directly on the open unlinked fd.
    return VfsStatus::kSuccess;
  }

  const std::vector<std::string_view> parts = detail::SplitPathComponents(host_entry_->path());
  if (parts.empty()) {
    return VfsStatus::kInvalidPath;
  }
  const std::string leaf_name(parts.back());
  detail::UniqueFd parent_fd;
  VfsStatus dir_status = VfsStatus::kSuccess;
  const std::span<const std::string_view> parent_parts(parts.data(), parts.size() - 1U);
  if (!OpenDirFdRelative(host_device_, parent_parts, &parent_fd, &dir_status)) {
    return dir_status;
  }

  std::string temp_name;
  const int staging_fd = OpenSiblingTempFileAt(parent_fd.get(), leaf_name, &temp_name);
  if (staging_fd < 0) {
    return VfsStatus::kIoError;
  }

  bool copied = false;
  if (fd_ >= 0 && HasReadAccess(access())) {
    copied = CopyFdContents(fd_, staging_fd);
  } else {
    const int src_fd =
        ::openat(parent_fd.get(), leaf_name.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (src_fd >= 0) {
      struct stat src_st{};
      copied = (::fstat(src_fd, &src_st) == 0 && S_ISREG(src_st.st_mode) &&
                VerifyFdContainedInRoot(src_fd, host_device_->canonical_root()) &&
                CopyFdContents(src_fd, staging_fd));
      ::close(src_fd);
    } else if (errno == ENOENT) {
      copied = true;
    } else {
      const int err = errno;
      ::close(staging_fd);
      (void)::unlinkat(parent_fd.get(), temp_name.c_str(), 0);
      return (err == ELOOP) ? VfsStatus::kAccessDenied : VfsStatus::kIoError;
    }
  }

  if (!copied) {
    ::close(staging_fd);
    (void)::unlinkat(parent_fd.get(), temp_name.c_str(), 0);
    return VfsStatus::kIoError;
  }

  if (fd_ >= 0) {
    ::close(fd_);
  }
  fd_ = staging_fd;
  staging_name_ = std::move(temp_name);
  using_staging_ = true;
  return VfsStatus::kSuccess;
}

VfsStatus HostPathFile::CommitAtomicLocked(bool reopen_after_commit) {
  if (host_entry_ == nullptr || host_device_ == nullptr) {
    return VfsStatus::kIoError;
  }

  const std::vector<std::string_view> parts = detail::SplitPathComponents(host_entry_->path());
  if (parts.empty()) {
    return VfsStatus::kInvalidPath;
  }
  const std::string leaf_name(parts.back());
  detail::UniqueFd parent_fd;
  VfsStatus dir_status = VfsStatus::kSuccess;
  const std::span<const std::string_view> parent_parts(parts.data(), parts.size() - 1U);
  if (!OpenDirFdRelative(host_device_, parent_parts, &parent_fd, &dir_status)) {
    return dir_status;
  }

  if (using_staging_) {
    if (!dirty_ || host_entry_->is_deleted()) {
      if (!reopen_after_commit) {
        if (fd_ >= 0) {
          ::close(fd_);
          fd_ = -1;
        }
        if (!staging_name_.empty()) {
          (void)::unlinkat(parent_fd.get(), staging_name_.c_str(), 0);
          staging_name_.clear();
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
      (void)::unlinkat(parent_fd.get(), staging_name_.c_str(), 0);
      staging_name_.clear();
      using_staging_ = false;
      return VfsStatus::kIoError;
    }
    fd_ = -1;

    // Never replace a symlink at the target location.
    struct stat target_st{};
    if (::fstatat(parent_fd.get(), leaf_name.c_str(), &target_st, AT_SYMLINK_NOFOLLOW) == 0 &&
        S_ISLNK(target_st.st_mode)) {
      (void)::unlinkat(parent_fd.get(), staging_name_.c_str(), 0);
      staging_name_.clear();
      using_staging_ = false;
      return VfsStatus::kAccessDenied;
    }

    if (::renameat(parent_fd.get(), staging_name_.c_str(), parent_fd.get(), leaf_name.c_str()) !=
        0) {
      (void)::unlinkat(parent_fd.get(), staging_name_.c_str(), 0);
      staging_name_.clear();
      using_staging_ = false;
      return VfsStatus::kIoError;
    }

    staging_name_.clear();
    using_staging_ = false;
    dirty_ = false;

    const VfsStatus dir_sync =
        FsyncFdLoop(parent_fd.get()) ? VfsStatus::kSuccess : VfsStatus::kIoError;
    SyncEntryFromParentLocked(parent_fd.get(), leaf_name);

    if (reopen_after_commit) {
      fd_ = OpenTargetFdLocked(parent_fd.get(), leaf_name);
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
  if (host_entry_->is_deleted()) {
    SyncEntryFromFdLocked();
    dirty_ = false;
    return VfsStatus::kSuccess;
  }

  struct stat target_st{};
  if (::fstatat(parent_fd.get(), leaf_name.c_str(), &target_st, AT_SYMLINK_NOFOLLOW) == 0 &&
      S_ISLNK(target_st.st_mode)) {
    return VfsStatus::kAccessDenied;
  }

  std::string temp_name;
  const int tmp_fd = OpenSiblingTempFileAt(parent_fd.get(), leaf_name, &temp_name);
  if (tmp_fd < 0) {
    return VfsStatus::kIoError;
  }
  const int src_fd =
      ::openat(parent_fd.get(), leaf_name.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  bool copied = false;
  if (src_fd >= 0) {
    struct stat src_st{};
    copied = (::fstat(src_fd, &src_st) == 0 && S_ISREG(src_st.st_mode) &&
              VerifyFdContainedInRoot(src_fd, host_device_->canonical_root()) &&
              CopyFdContents(src_fd, tmp_fd));
    ::close(src_fd);
  }
  if (!copied || !FsyncFdLoop(tmp_fd)) {
    ::close(tmp_fd);
    (void)::unlinkat(parent_fd.get(), temp_name.c_str(), 0);
    return VfsStatus::kIoError;
  }
  if (::close(tmp_fd) != 0) {
    (void)::unlinkat(parent_fd.get(), temp_name.c_str(), 0);
    return VfsStatus::kIoError;
  }
  if (::renameat(parent_fd.get(), temp_name.c_str(), parent_fd.get(), leaf_name.c_str()) != 0) {
    (void)::unlinkat(parent_fd.get(), temp_name.c_str(), 0);
    return VfsStatus::kIoError;
  }

  const VfsStatus dir_sync =
      FsyncFdLoop(parent_fd.get()) ? VfsStatus::kSuccess : VfsStatus::kIoError;
  SyncEntryFromParentLocked(parent_fd.get(), leaf_name);
  dirty_ = false;

  if (reopen_after_commit) {
    const int reopened = OpenTargetFdLocked(parent_fd.get(), leaf_name);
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
  std::scoped_lock lock(io_mutex_);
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
    const VfsStatus stage_status = EnsureAtomicStagingLocked();
    if (stage_status != VfsStatus::kSuccess) {
      return stage_status;
    }
  }
  if (!detail::PwriteLoop(fd_, byte_offset, buffer, out_bytes_written)) {
    return VfsStatus::kIoError;
  }
  dirty_ = true;
  // Immediately synchronize host file size and timestamps back to the VfsEntry.
  SyncEntryFromFdLocked();
  return VfsStatus::kSuccess;
}

VfsStatus HostPathFile::SetLength(std::uint64_t new_length) {
  std::scoped_lock lock(io_mutex_);
  if (!is_open() || fd_ < 0) {
    return VfsStatus::kClosed;
  }
  if (!HasWriteAccess(access())) {
    return VfsStatus::kReadOnly;
  }
  if (atomic_mode_) {
    const VfsStatus stage_status = EnsureAtomicStagingLocked();
    if (stage_status != VfsStatus::kSuccess) {
      return stage_status;
    }
  }
  if (::ftruncate(fd_, static_cast<off_t>(new_length)) != 0) {
    return VfsStatus::kIoError;
  }
  dirty_ = true;
  SyncEntryFromFdLocked();
  return VfsStatus::kSuccess;
}

VfsStatus HostPathFile::Flush() {
  std::scoped_lock lock(io_mutex_);
  if (!is_open() || fd_ < 0) {
    return VfsStatus::kClosed;
  }
  if (!HasWriteAccess(access())) {
    return VfsStatus::kSuccess;
  }
  if (atomic_mode_) {
    return CommitAtomicLocked(/*reopen_after_commit=*/true);
  }
  if (!FsyncFdLoop(fd_)) {
    return VfsStatus::kIoError;
  }
  SyncEntryFromFdLocked();
  dirty_ = false;
  return VfsStatus::kSuccess;
}

VfsStatus HostPathFile::CommitAtomic() {
  std::scoped_lock lock(io_mutex_);
  if (!is_open() || fd_ < 0) {
    return VfsStatus::kClosed;
  }
  if (!HasWriteAccess(access())) {
    return VfsStatus::kSuccess;
  }
  return CommitAtomicLocked(/*reopen_after_commit=*/true);
}

void HostPathFile::Close() noexcept {
  try {
    std::scoped_lock lock(io_mutex_);
    if (using_staging_) {
      if (dirty_) {
        try {
          (void)CommitAtomicLocked(/*reopen_after_commit=*/false);
        } catch (...) {
          dirty_ = false;
        }
      }
      if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
      }
      if (!staging_name_.empty()) {
        UnlinkStagingBestEffortLocked();
      }
      using_staging_ = false;
    } else if (fd_ >= 0) {
      if (dirty_ && HasWriteAccess(access())) {
        (void)FsyncFdLoop(fd_);
      }
      SyncEntryFromFdLocked();
      ::close(fd_);
      fd_ = -1;
    }
    dirty_ = false;
    MarkClosed();
  } catch (...) {
    MarkClosed();
  }
}

void HostPathFile::SyncEntryFromFdLocked() noexcept {
  if (fd_ < 0 || host_entry_ == nullptr) {
    return;
  }
  struct stat st{};
  if (::fstat(fd_, &st) == 0) {
    host_entry_->RefreshMetadataFromStat(st);
  }
}

void HostPathFile::SyncEntryFromParentLocked(int parent_fd, const std::string& leaf_name) noexcept {
  if (parent_fd < 0 || host_entry_ == nullptr || !IsValidHostEntryName(leaf_name)) {
    return;
  }
  struct stat st{};
  if (::fstatat(parent_fd, leaf_name.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0 &&
      !S_ISLNK(st.st_mode)) {
    host_entry_->RefreshMetadataFromStat(st);
  }
}

}  // namespace

VfsStatus FsyncHostDirectory(const std::filesystem::path& dir_path) noexcept {
  const char* dir_cstr = dir_path.empty() ? "." : dir_path.c_str();
  const int dir_fd = ::open(dir_cstr, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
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
  struct stat target_st{};
  if (::lstat(target_path.c_str(), &target_st) == 0 && S_ISLNK(target_st.st_mode)) {
    return VfsStatus::kAccessDenied;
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

HostPathDevice::~HostPathDevice() {
  CloseRootFd();
}

void HostPathDevice::CloseRootFd() noexcept {
  if (root_fd_ >= 0) {
    ::close(root_fd_);
    root_fd_ = -1;
  }
}

VfsStatus HostPathDevice::Mount() {
  set_mounted(false);
  set_root_entry(nullptr);
  CloseRootFd();
  canonical_root_.clear();

  const std::string root_no_trailing = StripTrailingSlashes(host_root_);
  if (root_no_trailing.empty()) {
    return VfsStatus::kNotFound;
  }

  struct stat lst{};
  if (::lstat(root_no_trailing.c_str(), &lst) != 0) {
    return (errno == ENOENT || errno == ENOTDIR) ? VfsStatus::kNotFound : VfsStatus::kIoError;
  }
  if (S_ISLNK(lst.st_mode)) {
    return VfsStatus::kAccessDenied;
  }
  if (!S_ISDIR(lst.st_mode)) {
    return VfsStatus::kNotFound;
  }

  std::error_code ec;
  const std::filesystem::path resolved_root = std::filesystem::canonical(host_root_, ec);
  if (ec) {
    return VfsStatus::kIoError;
  }

  detail::UniqueFd root_fd(
      ::open(resolved_root.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
  if (!root_fd) {
    return (errno == ELOOP) ? VfsStatus::kAccessDenied : VfsStatus::kIoError;
  }

  struct stat st{};
  if (::fstat(root_fd.get(), &st) != 0 || !S_ISDIR(st.st_mode)) {
    return VfsStatus::kIoError;
  }

  std::array<char, PATH_MAX> real_buf{};
  if (::fcntl(root_fd.get(), F_GETPATH, real_buf.data()) != 0) {
    return VfsStatus::kIoError;
  }

  canonical_root_ = std::filesystem::path(real_buf.data());
  root_fd_ = root_fd.Release();

  VfsAttributes root_attrs = VfsAttributes::kDirectory;
  if (read_only_) {
    root_attrs |= VfsAttributes::kReadOnly;
  }

  auto root = std::make_shared<HostPathEntry>(this, nullptr, "", canonical_root_, root_attrs, 0ULL,
                                              StatToTimestamps(st));
  root->PopulateRecursive(root_fd_);
  set_root_entry(std::move(root));
  set_mounted(true);
  return VfsStatus::kSuccess;
}

std::uint32_t HostPathDevice::total_allocation_units() const noexcept {
  std::error_code ec;
  const std::filesystem::path& query_path = canonical_root_.empty() ? host_root_ : canonical_root_;
  const auto info = std::filesystem::space(query_path, ec);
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
  const std::filesystem::path& query_path = canonical_root_.empty() ? host_root_ : canonical_root_;
  const auto info = std::filesystem::space(query_path, ec);
  if (ec) {
    return 0U;
  }
  const std::uint64_t units = info.available / bytes_per_sector();
  return static_cast<std::uint32_t>(
      std::min<std::uint64_t>(units, std::numeric_limits<std::uint32_t>::max()));
}

}  // namespace xello::vfs
