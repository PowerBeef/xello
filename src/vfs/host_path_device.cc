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
#include <shared_mutex>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace xello::vfs {

namespace {

constexpr std::uint64_t k_host_block_size = 4096ULL;
constexpr std::string_view k_atomic_temp_marker = ".xello_tmp.";
#ifdef O_SEARCH
constexpr unsigned k_dir_search_flag = static_cast<unsigned>(O_SEARCH);
#else
constexpr unsigned k_dir_search_flag = static_cast<unsigned>(O_RDONLY);
#endif
constexpr unsigned k_dir_rdonly_flag = static_cast<unsigned>(O_RDONLY);
constexpr unsigned k_dir_open_flags = static_cast<unsigned>(O_DIRECTORY) |
                                      static_cast<unsigned>(O_NOFOLLOW) |
                                      static_cast<unsigned>(O_CLOEXEC);
constexpr unsigned k_dir_root_open_flags =
    static_cast<unsigned>(O_DIRECTORY) | static_cast<unsigned>(O_CLOEXEC);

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

[[nodiscard]] VfsStatus ClassifyOpenAtDirError(int parent_fd, const std::string& comp,
                                               int err) noexcept {
  if (err == ELOOP || err == EACCES || err == EPERM) {
    return VfsStatus::kAccessDenied;
  }
  if (err == ENOTDIR) {
    struct stat st{};
    if (parent_fd >= 0 && ::fstatat(parent_fd, comp.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0 &&
        S_ISLNK(st.st_mode)) {
      return VfsStatus::kAccessDenied;
    }
    return VfsStatus::kNotADirectory;
  }
  if (err == ENOENT) {
    return VfsStatus::kNotFound;
  }
  return VfsStatus::kIoError;
}

// On macOS, /tmp -> private/tmp, /var -> private/var, and /etc -> private/etc are immutable root
// system symlinks. When traversing an absolute host path that continues beneath one of these three
// canonical system prefixes, step strictly through /private/<comp> with O_NOFOLLOW | O_DIRECTORY.
[[nodiscard]] bool TryStepMacOsPrivateRootSymlink(int root_dir_fd, std::string_view comp,
                                                  detail::UniqueFd* out_fd) {
  if (comp != "tmp" && comp != "var" && comp != "etc") {
    return false;
  }
  const std::string comp_str(comp);
  struct stat st{};
  if (::fstatat(root_dir_fd, comp_str.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0 ||
      !S_ISLNK(st.st_mode)) {
    return false;
  }
  std::array<char, 64> link_buf{};
  const ssize_t link_len =
      ::readlinkat(root_dir_fd, comp_str.c_str(), link_buf.data(), link_buf.size() - 1U);
  if (link_len <= 0) {
    return false;
  }
  const std::string_view target(link_buf.data(), static_cast<std::size_t>(link_len));
  const std::string expected_target = "private/" + comp_str;
  if (target != expected_target) {
    return false;
  }

  detail::UniqueFd priv_fd(
      ::openat(root_dir_fd, "private", static_cast<int>(k_dir_search_flag | k_dir_open_flags)));
  if (!priv_fd) {
    return false;
  }
  struct stat priv_st{};
  if (::fstat(priv_fd.get(), &priv_st) != 0 || !S_ISDIR(priv_st.st_mode)) {
    return false;
  }

  detail::UniqueFd target_fd(::openat(priv_fd.get(), comp_str.c_str(),
                                      static_cast<int>(k_dir_search_flag | k_dir_open_flags)));
  if (!target_fd) {
    return false;
  }
  struct stat target_st{};
  if (::fstat(target_fd.get(), &target_st) != 0 || !S_ISDIR(target_st.st_mode)) {
    return false;
  }
  *out_fd = std::move(target_fd);
  return true;
}

[[nodiscard]] bool OpenHostDirFdNoFollow(const std::filesystem::path& dir_path, bool create_missing,
                                         detail::UniqueFd* out_dir_fd, VfsStatus* out_status) {
  if (out_dir_fd != nullptr) {
    out_dir_fd->Reset();
  }
  const std::string raw = dir_path.string();
  if (raw.empty()) {
    detail::UniqueFd dot_fd(::open(".", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    if (!dot_fd) {
      if (out_status != nullptr) {
        *out_status = VfsStatus::kIoError;
      }
      return false;
    }
    struct stat st{};
    if (::fstat(dot_fd.get(), &st) != 0 || !S_ISDIR(st.st_mode)) {
      if (out_status != nullptr) {
        *out_status = VfsStatus::kNotADirectory;
      }
      return false;
    }
    if (out_dir_fd != nullptr) {
      *out_dir_fd = std::move(dot_fd);
    }
    if (out_status != nullptr) {
      *out_status = VfsStatus::kSuccess;
    }
    return true;
  }

  const bool is_absolute = raw.front() == '/';
  std::vector<std::string_view> components;
  std::size_t pos = 0U;
  while (pos < raw.size()) {
    while (pos < raw.size() && raw[pos] == '/') {
      ++pos;
    }
    if (pos >= raw.size()) {
      break;
    }
    const std::size_t start = pos;
    while (pos < raw.size() && raw[pos] != '/') {
      ++pos;
    }
    const std::string_view comp(raw.data() + start, pos - start);
    if (comp == ".") {
      continue;
    }
    if (comp == "..") {
      if (out_status != nullptr) {
        *out_status = VfsStatus::kAccessDenied;
      }
      return false;
    }
    components.push_back(comp);
  }

  const unsigned base_mode = components.empty() ? k_dir_rdonly_flag : k_dir_search_flag;
  const unsigned base_flags = base_mode | (is_absolute ? k_dir_root_open_flags : k_dir_open_flags);
  detail::UniqueFd owned_fd(::open(is_absolute ? "/" : ".", static_cast<int>(base_flags)));
  if (!owned_fd) {
    if (out_status != nullptr) {
      *out_status = (errno == ELOOP || errno == EACCES || errno == EPERM) ? VfsStatus::kAccessDenied
                                                                          : VfsStatus::kIoError;
    }
    return false;
  }

  for (std::size_t i = 0U; i < components.size(); ++i) {
    const std::string_view comp = components[i];
    const bool is_final = (i + 1U == components.size());
    if (is_absolute && i == 0U && !is_final) {
      detail::UniqueFd macos_step;
      if (TryStepMacOsPrivateRootSymlink(owned_fd.get(), comp, &macos_step)) {
        owned_fd = std::move(macos_step);
        continue;
      }
    }

    const int step_flags =
        static_cast<int>((is_final ? k_dir_rdonly_flag : k_dir_search_flag) | k_dir_open_flags);
    const std::string comp_str(comp);
    int next_fd = ::openat(owned_fd.get(), comp_str.c_str(), step_flags);
    if (next_fd < 0 && create_missing && errno == ENOENT) {
      if (::mkdirat(owned_fd.get(), comp_str.c_str(), 0755) == 0 || errno == EEXIST) {
        next_fd = ::openat(owned_fd.get(), comp_str.c_str(), step_flags);
      }
    }
    if (next_fd < 0) {
      if (out_status != nullptr) {
        *out_status = ClassifyOpenAtDirError(owned_fd.get(), comp_str, errno);
      }
      return false;
    }

    detail::UniqueFd candidate(next_fd);
    struct stat st{};
    if (::fstat(candidate.get(), &st) != 0 || !S_ISDIR(st.st_mode)) {
      if (out_status != nullptr) {
        *out_status = VfsStatus::kAccessDenied;
      }
      return false;
    }
    owned_fd = std::move(candidate);
  }

  if (out_dir_fd != nullptr) {
    *out_dir_fd = std::move(owned_fd);
  }
  if (out_status != nullptr) {
    *out_status = VfsStatus::kSuccess;
  }
  return true;
}

[[nodiscard]] bool OpenDirFdRelative(int root_fd, const std::filesystem::path& canonical_root,
                                     std::span<const std::string_view> components,
                                     detail::UniqueFd* out_dir_fd, VfsStatus* out_status) {
  if (out_dir_fd != nullptr) {
    out_dir_fd->Reset();
  }
  if (root_fd < 0) {
    if (out_status != nullptr) {
      *out_status = VfsStatus::kNotMounted;
    }
    return false;
  }

  const auto check_contained = [&canonical_root](int fd) -> bool {
    return canonical_root.empty() || VerifyFdContainedInRoot(fd, canonical_root);
  };

  if (components.empty()) {
    // Open "." relative to the pinned root_fd to get an independent open file description
    // (fresh directory offset, safe for concurrent readdir without sharing root_fd's offset).
    const int independent_fd =
        ::openat(root_fd, ".", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (independent_fd < 0) {
      if (out_status != nullptr) {
        *out_status = VfsStatus::kIoError;
      }
      return false;
    }
    detail::UniqueFd root_open(independent_fd);
    struct stat st{};
    if (::fstat(root_open.get(), &st) != 0 || !S_ISDIR(st.st_mode) ||
        !check_contained(root_open.get())) {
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

  int cur_fd = root_fd;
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
        *out_status = ClassifyOpenAtDirError(cur_fd, comp_str, errno);
      }
      return false;
    }
    detail::UniqueFd candidate(next_fd);
    struct stat st{};
    if (::fstat(candidate.get(), &st) != 0 || !S_ISDIR(st.st_mode) ||
        !check_contained(candidate.get())) {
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

[[nodiscard]] bool OpenDirFdRelative(const HostPathDevice* device,
                                     std::span<const std::string_view> components,
                                     detail::UniqueFd* out_dir_fd, VfsStatus* out_status) {
  if (device == nullptr || device->root_fd() < 0 || device->canonical_root().empty()) {
    if (out_dir_fd != nullptr) {
      out_dir_fd->Reset();
    }
    if (out_status != nullptr) {
      *out_status = VfsStatus::kNotMounted;
    }
    return false;
  }
  return OpenDirFdRelative(device->root_fd(), device->canonical_root(), components, out_dir_fd,
                           out_status);
}

class HostPathEntry;

class HostPathFile final : public VfsFile {
 public:
  HostPathFile(std::shared_ptr<VfsDevice> device_owner,
               std::shared_ptr<HostPathEntry> host_entry_owner, HostPathDevice* host_device,
               HostPathEntry* host_entry, int fd, std::uint64_t fd_generation, VfsFileAccess access,
               bool atomic_mode) noexcept;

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
  [[nodiscard]] VfsStatus RefreshFdIfStaleLocked();
  [[nodiscard]] int OpenTargetFdLocked(int parent_fd, const std::string& leaf_name) const;

  std::shared_ptr<HostPathEntry> host_entry_owner_;
  HostPathDevice* host_device_ = nullptr;
  HostPathEntry* host_entry_ = nullptr;
  int fd_ = -1;
  std::uint64_t fd_generation_ = 0U;
  bool atomic_mode_ = false;
  bool handle_registered_ = false;
  bool has_uncommitted_write_ = false;
  std::uint64_t dirty_generation_ = 0U;
};

class HostPathEntry final : public VfsEntry {
 public:
  using VfsEntry::GetChild;
  using VfsEntry::GetChildShared;

  HostPathEntry(HostPathDevice* device, VfsEntry* parent, std::string path,
                std::filesystem::path host_path, VfsAttributes attributes, std::uint64_t size,
                VfsTimestamps timestamps)
      : VfsEntry(device, parent, std::move(path)), host_path_(std::move(host_path)) {
    set_attributes(attributes);
    set_size(size);
    set_allocation_size((size + k_host_block_size - 1ULL) & ~(k_host_block_size - 1ULL));
    set_timestamps(timestamps);
  }

  ~HostPathEntry() override {
    try {
      std::scoped_lock lock(io_mutex_);
      if (staging_fd_ >= 0) {
        ::close(staging_fd_);
        staging_fd_ = -1;
      }
      if (!staging_name_.empty()) {
        if (const LockedVfsDevice dev_lock = LockDevice()) {
          UnlinkStagingBestEffortLocked(static_cast<const HostPathDevice*>(dev_lock.raw));
        } else {
          staging_name_.clear();
        }
      }
      staging_dirty_ = false;
    } catch (...) {
      if (staging_fd_ >= 0) {
        ::close(staging_fd_);
        staging_fd_ = -1;
      }
      staging_name_.clear();
      staging_dirty_ = false;
    }
  }

  [[nodiscard]] const std::filesystem::path& host_path() const noexcept { return host_path_; }
  [[nodiscard]] bool is_deleted() const noexcept {
    return deleted_.load(std::memory_order_acquire);
  }

  [[nodiscard]] std::mutex& io_mutex() const noexcept { return io_mutex_; }
  [[nodiscard]] int staging_fd() const noexcept { return staging_fd_; }
  [[nodiscard]] bool staging_dirty() const noexcept { return staging_dirty_; }
  [[nodiscard]] std::uint64_t commit_generation() const noexcept { return commit_generation_; }
  [[nodiscard]] std::uint64_t host_inode_generation() const noexcept {
    return host_inode_generation_;
  }
  [[nodiscard]] std::size_t active_open_handles() const noexcept { return active_open_handles_; }
  [[nodiscard]] std::size_t active_writable_handles() const noexcept {
    return active_writable_handles_;
  }

  void RegisterOpenHandleLocked(bool writable) noexcept {
    ++active_open_handles_;
    if (writable) {
      ++active_writable_handles_;
    }
  }

  void UnregisterOpenHandleLocked(bool writable) noexcept {
    if (active_open_handles_ > 0U) {
      --active_open_handles_;
    }
    if (writable && active_writable_handles_ > 0U) {
      --active_writable_handles_;
    }
  }

  void MarkStagingDirtyLocked() noexcept { staging_dirty_ = true; }

  void RefreshMetadataFromStat(const struct stat& st) noexcept {
    if (!is_directory()) {
      const auto new_size = static_cast<std::uint64_t>(std::max<off_t>(0, st.st_size));
      set_size(new_size);
      set_allocation_size((new_size + k_host_block_size - 1ULL) & ~(k_host_block_size - 1ULL));
    }
    set_timestamps(StatToTimestamps(st));
  }

  void SyncFromFdLocked(int fd) noexcept {
    if (fd < 0) {
      return;
    }
    struct stat st{};
    if (::fstat(fd, &st) == 0) {
      RefreshMetadataFromStat(st);
    }
  }

  void SyncFromParentLocked(int parent_fd, const std::string& leaf_name) noexcept {
    if (parent_fd < 0 || !IsValidHostEntryName(leaf_name)) {
      return;
    }
    struct stat st{};
    if (::fstatat(parent_fd, leaf_name.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0 &&
        !S_ISLNK(st.st_mode)) {
      RefreshMetadataFromStat(st);
    }
  }

  void UnlinkStagingBestEffortLocked(const HostPathDevice* host_dev) noexcept {
    if (staging_name_.empty() || host_dev == nullptr) {
      staging_name_.clear();
      return;
    }
    try {
      const std::vector<std::string_view> parts = detail::SplitPathComponents(path());
      if (!parts.empty()) {
        detail::UniqueFd parent_fd;
        VfsStatus status = VfsStatus::kSuccess;
        const std::span<const std::string_view> parent_parts(parts.data(), parts.size() - 1U);
        if (OpenDirFdRelative(host_dev, parent_parts, &parent_fd, &status)) {
          (void)::unlinkat(parent_fd.get(), staging_name_.c_str(), 0);
        }
      }
    } catch (...) {
      staging_name_.clear();
      return;
    }
    staging_name_.clear();
  }

  void DiscardStagingLocked(const HostPathDevice* host_dev) noexcept {
    if (staging_fd_ >= 0) {
      ::close(staging_fd_);
      staging_fd_ = -1;
    }
    if (!staging_name_.empty()) {
      UnlinkStagingBestEffortLocked(host_dev);
    }
    staging_dirty_ = false;
  }

  // Ensures a single shared sibling temp staging file exists on this HostPathEntry so multiple
  // simultaneous writable HostPathFile handles merge writes into the same staging inode.
  [[nodiscard]] VfsStatus EnsureAtomicStagingLocked(const HostPathDevice* host_dev) {
    if (staging_fd_ >= 0) {
      return VfsStatus::kSuccess;
    }
    if (host_dev == nullptr) {
      return VfsStatus::kNotMounted;
    }
    if (is_deleted()) {
      return VfsStatus::kSuccess;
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
    if (!OpenDirFdRelative(host_dev, parent_parts, &parent_fd, &dir_status)) {
      return dir_status;
    }

    std::string temp_name;
    const int new_staging_fd = OpenSiblingTempFileAt(parent_fd.get(), leaf_name, &temp_name);
    if (new_staging_fd < 0) {
      return VfsStatus::kIoError;
    }

    // Always seed the shared staging file from the latest committed on-disk target opened strictly
    // relative to parent_fd with O_NOFOLLOW so stale handle FDs can never overwrite newer commits.
    bool copied = false;
    const int src_fd =
        ::openat(parent_fd.get(), leaf_name.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (src_fd >= 0) {
      struct stat src_st{};
      copied = (::fstat(src_fd, &src_st) == 0 && S_ISREG(src_st.st_mode) &&
                VerifyFdContainedInRoot(src_fd, host_dev->canonical_root()) &&
                CopyFdContents(src_fd, new_staging_fd));
      ::close(src_fd);
    } else if (errno == ENOENT) {
      copied = true;
    } else {
      const int err = errno;
      ::close(new_staging_fd);
      (void)::unlinkat(parent_fd.get(), temp_name.c_str(), 0);
      return (err == ELOOP || err == EACCES || err == EPERM) ? VfsStatus::kAccessDenied
                                                             : VfsStatus::kIoError;
    }

    if (!copied) {
      ::close(new_staging_fd);
      (void)::unlinkat(parent_fd.get(), temp_name.c_str(), 0);
      return VfsStatus::kIoError;
    }

    staging_fd_ = new_staging_fd;
    staging_name_ = std::move(temp_name);
    staging_dirty_ = false;
    return VfsStatus::kSuccess;
  }

  // Atomically commits this entry's shared staging file:
  //   fsync(staging_fd) -> close -> renameat(parent_fd) -> fsync(parent_fd).
  [[nodiscard]] VfsStatus CommitStagedAtomicLocked(const HostPathDevice* host_dev) {
    if (staging_fd_ < 0) {
      return VfsStatus::kSuccess;
    }
    if (host_dev == nullptr) {
      return VfsStatus::kNotMounted;
    }
    if (is_deleted()) {
      staging_dirty_ = false;
      if (active_open_handles_ == 0U) {
        ::close(staging_fd_);
        staging_fd_ = -1;
      }
      return VfsStatus::kSuccess;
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
    if (!OpenDirFdRelative(host_dev, parent_parts, &parent_fd, &dir_status)) {
      return dir_status;
    }

    if (!staging_dirty_) {
      if (active_writable_handles_ == 0U) {
        ::close(staging_fd_);
        staging_fd_ = -1;
        if (!staging_name_.empty()) {
          (void)::unlinkat(parent_fd.get(), staging_name_.c_str(), 0);
          staging_name_.clear();
        }
      }
      return VfsStatus::kSuccess;
    }

    if (!FsyncFdLoop(staging_fd_)) {
      return VfsStatus::kIoError;
    }
    if (::close(staging_fd_) != 0) {
      staging_fd_ = -1;
      if (!staging_name_.empty()) {
        (void)::unlinkat(parent_fd.get(), staging_name_.c_str(), 0);
        staging_name_.clear();
      }
      staging_dirty_ = false;
      return VfsStatus::kIoError;
    }
    staging_fd_ = -1;

    // Never replace a symlink at the target location.
    struct stat target_st{};
    if (::fstatat(parent_fd.get(), leaf_name.c_str(), &target_st, AT_SYMLINK_NOFOLLOW) == 0 &&
        S_ISLNK(target_st.st_mode)) {
      if (!staging_name_.empty()) {
        (void)::unlinkat(parent_fd.get(), staging_name_.c_str(), 0);
        staging_name_.clear();
      }
      staging_dirty_ = false;
      return VfsStatus::kAccessDenied;
    }

    if (::renameat(parent_fd.get(), staging_name_.c_str(), parent_fd.get(), leaf_name.c_str()) !=
        0) {
      if (!staging_name_.empty()) {
        (void)::unlinkat(parent_fd.get(), staging_name_.c_str(), 0);
        staging_name_.clear();
      }
      staging_dirty_ = false;
      return VfsStatus::kIoError;
    }

    staging_name_.clear();
    staging_dirty_ = false;
    ++commit_generation_;
    ++host_inode_generation_;

    const VfsStatus dir_sync =
        FsyncFdLoop(parent_fd.get()) ? VfsStatus::kSuccess : VfsStatus::kIoError;
    SyncFromParentLocked(parent_fd.get(), leaf_name);
    return dir_sync;
  }

  // Non-staged explicit CommitAtomic() snapshot:
  //   fsync(handle_fd) -> copy to sibling temp -> fsync -> close -> renameat -> fsync(parent_fd).
  [[nodiscard]] VfsStatus CommitDirectSnapshotAtomicLocked(const HostPathDevice* host_dev,
                                                           int handle_fd) {
    if (host_dev == nullptr) {
      return VfsStatus::kNotMounted;
    }
    if (handle_fd < 0) {
      return VfsStatus::kClosed;
    }
    if (!FsyncFdLoop(handle_fd)) {
      return VfsStatus::kIoError;
    }
    if (is_deleted()) {
      SyncFromFdLocked(handle_fd);
      return VfsStatus::kSuccess;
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
    if (!OpenDirFdRelative(host_dev, parent_parts, &parent_fd, &dir_status)) {
      return dir_status;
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
                VerifyFdContainedInRoot(src_fd, host_dev->canonical_root()) &&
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

    if (::fstatat(parent_fd.get(), leaf_name.c_str(), &target_st, AT_SYMLINK_NOFOLLOW) == 0 &&
        S_ISLNK(target_st.st_mode)) {
      (void)::unlinkat(parent_fd.get(), temp_name.c_str(), 0);
      return VfsStatus::kAccessDenied;
    }

    if (::renameat(parent_fd.get(), temp_name.c_str(), parent_fd.get(), leaf_name.c_str()) != 0) {
      (void)::unlinkat(parent_fd.get(), temp_name.c_str(), 0);
      return VfsStatus::kIoError;
    }

    ++commit_generation_;
    ++host_inode_generation_;
    const VfsStatus dir_sync =
        FsyncFdLoop(parent_fd.get()) ? VfsStatus::kSuccess : VfsStatus::kIoError;
    SyncFromParentLocked(parent_fd.get(), leaf_name);
    return dir_sync;
  }

  void PopulateRecursive(int dir_fd, std::size_t depth = 0U) {
    constexpr std::size_t k_max_depth = 64U;
    if (!is_directory() || depth > k_max_depth || dir_fd < 0) {
      return;
    }
    const LockedVfsDevice dev_lock = LockDevice();
    if (!dev_lock) {
      return;
    }
    auto* host_dev = static_cast<HostPathDevice*>(dev_lock.raw);
    if (!VerifyFdContainedInRoot(dir_fd, host_dev->canonical_root())) {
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
        VfsAttributes attrs = is_dir ? VfsAttributes::kDirectory : VfsAttributes::kNormal;
        if (host_dev->IsReadOnly()) {
          attrs |= VfsAttributes::kReadOnly;
        }
        const std::uint64_t file_size =
            is_dir ? 0ULL : static_cast<std::uint64_t>(std::max<off_t>(0, st.st_size));

        std::string child_vfs_path = detail::JoinRelativePath(path(), child_name);
        auto child =
            std::make_shared<HostPathEntry>(host_dev, this, std::move(child_vfs_path), child_host,
                                            attrs, file_size, StatToTimestamps(st));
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
          !VerifyFdContainedInRoot(owned_sub_fd.get(), host_dev->canonical_root())) {
        continue;
      }
      sub.entry->PopulateRecursive(owned_sub_fd.get(), depth + 1U);
    }
  }

  std::shared_ptr<VfsEntry> GetChildShared(std::string_view name) override {
    const LockedVfsDevice dev_lock = LockDevice();
    if (!dev_lock) {
      return VfsEntry::GetChildShared(name);
    }
    auto* host_dev = static_cast<HostPathDevice*>(dev_lock.raw);
    std::shared_lock tree_lock(host_dev->tree_mutex());
    return GetChildSharedLocked(host_dev, name);
  }

  std::shared_ptr<const VfsEntry> GetChildShared(std::string_view name) const override {
    const LockedVfsDevice dev_lock = LockDevice();
    if (!dev_lock) {
      return VfsEntry::GetChildShared(name);
    }
    const auto* host_dev = static_cast<const HostPathDevice*>(dev_lock.raw);
    std::shared_lock tree_lock(host_dev->tree_mutex());
    return VfsEntry::GetChildShared(name);
  }

  std::shared_ptr<VfsEntry> GetChildSharedLocked(HostPathDevice* host_dev, std::string_view name) {
    if (std::shared_ptr<VfsEntry> existing = VfsEntry::GetChildShared(name)) {
      return existing;
    }
    if (!is_directory() || host_dev == nullptr || !IsValidHostEntryName(name) ||
        IsAtomicTempFileName(name)) {
      return nullptr;
    }

    // Check host directory on disk via pinned root FD + O_NOFOLLOW in case files were added
    // externally after mount.
    const std::vector<std::string_view> dir_parts = detail::SplitPathComponents(path());
    detail::UniqueFd dir_fd;
    VfsStatus dir_status = VfsStatus::kSuccess;
    if (!OpenDirFdRelative(host_dev, dir_parts, &dir_fd, &dir_status)) {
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
          !VerifyFdContainedInRoot(sub_dir_fd.get(), host_dev->canonical_root())) {
        return nullptr;
      }
      matched_st = sub_st;
    } else if (!VerifyFdContainedInRoot(dir_fd.get(), host_dev->canonical_root())) {
      return nullptr;
    }

    VfsAttributes attrs = is_dir ? VfsAttributes::kDirectory : VfsAttributes::kNormal;
    if (host_dev->IsReadOnly()) {
      attrs |= VfsAttributes::kReadOnly;
    }
    const std::uint64_t file_size =
        is_dir ? 0ULL : static_cast<std::uint64_t>(std::max<off_t>(0, matched_st.st_size));
    std::string child_vfs_path = detail::JoinRelativePath(path(), matched_name);
    auto child =
        std::make_shared<HostPathEntry>(host_dev, this, std::move(child_vfs_path), child_host,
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
    const LockedVfsDevice dev_lock = LockDevice();
    if (!dev_lock) {
      return VfsStatus::kNotMounted;
    }
    auto* host_dev = static_cast<HostPathDevice*>(dev_lock.raw);
    if (HasWriteAccess(access) && (host_dev->IsReadOnly() || is_read_only())) {
      return VfsStatus::kReadOnly;
    }
    std::shared_lock tree_lock(host_dev->tree_mutex());
    if (is_deleted()) {
      return VfsStatus::kNotFound;
    }

    const std::vector<std::string_view> parts = detail::SplitPathComponents(path());
    if (parts.empty()) {
      return VfsStatus::kInvalidPath;
    }
    const std::string leaf_name(parts.back());
    if (!IsValidHostEntryName(leaf_name)) {
      return VfsStatus::kInvalidPath;
    }

    std::scoped_lock io_lock(io_mutex_);
    if (is_deleted()) {
      return VfsStatus::kNotFound;
    }

    detail::UniqueFd parent_fd;
    VfsStatus dir_status = VfsStatus::kSuccess;
    const std::span<const std::string_view> parent_parts(parts.data(), parts.size() - 1U);
    if (!OpenDirFdRelative(host_dev, parent_parts, &parent_fd, &dir_status)) {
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
      if (errno == ENOENT) {
        return VfsStatus::kNotFound;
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
    if (!VerifyFdContainedInRoot(fd.get(), host_dev->canonical_root())) {
      return VfsStatus::kAccessDenied;
    }
    if (staging_fd_ >= 0) {
      SyncFromFdLocked(staging_fd_);
    } else {
      RefreshMetadataFromStat(st);
    }

    if (out_file != nullptr) {
      std::shared_ptr<HostPathEntry> entry_owner =
          std::static_pointer_cast<HostPathEntry>(shared_self());
      auto file = std::make_unique<HostPathFile>(dev_lock.owner, std::move(entry_owner), host_dev,
                                                 this, fd.get(), host_inode_generation_, access,
                                                 host_dev->atomic_writes());
      (void)fd.Release();
      RegisterOpenHandleLocked(HasWriteAccess(access));
      *out_file = std::move(file);
    }
    return VfsStatus::kSuccess;
  }

  VfsStatus CreateEntryShared(std::string_view name, VfsAttributes attributes,
                              std::shared_ptr<VfsEntry>* out_entry) override {
    if (out_entry != nullptr) {
      out_entry->reset();
    }
    if (!is_directory()) {
      return VfsStatus::kNotADirectory;
    }
    const LockedVfsDevice dev_lock = LockDevice();
    if (!dev_lock) {
      return VfsStatus::kNotMounted;
    }
    auto* host_dev = static_cast<HostPathDevice*>(dev_lock.raw);
    if (host_dev->IsReadOnly()) {
      return VfsStatus::kReadOnly;
    }
    if (!IsValidHostEntryName(name) || IsAtomicTempFileName(name)) {
      return VfsStatus::kInvalidPath;
    }
    std::shared_lock tree_lock(host_dev->tree_mutex());
    if (GetChildSharedLocked(host_dev, name) != nullptr) {
      return VfsStatus::kAlreadyExists;
    }

    const std::vector<std::string_view> dir_parts = detail::SplitPathComponents(path());
    detail::UniqueFd dir_fd;
    VfsStatus dir_status = VfsStatus::kSuccess;
    if (!OpenDirFdRelative(host_dev, dir_parts, &dir_fd, &dir_status)) {
      return dir_status;
    }

    const std::string name_str(name);
    struct stat existing_st{};
    if (::fstatat(dir_fd.get(), name_str.c_str(), &existing_st, AT_SYMLINK_NOFOLLOW) == 0) {
      return S_ISLNK(existing_st.st_mode) ? VfsStatus::kAccessDenied : VfsStatus::kAlreadyExists;
    }

    const std::filesystem::path new_host_path = host_path_ / name_str;
    const bool create_dir = HasAttribute(attributes, VfsAttributes::kDirectory);
    struct stat st{};
    if (create_dir) {
      if (::mkdirat(dir_fd.get(), name_str.c_str(), 0755) != 0) {
        return (errno == EEXIST) ? VfsStatus::kAlreadyExists : VfsStatus::kIoError;
      }
      detail::UniqueFd created_dir_fd(::openat(dir_fd.get(), name_str.c_str(),
                                               O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
      if (!created_dir_fd || ::fstat(created_dir_fd.get(), &st) != 0 || !S_ISDIR(st.st_mode) ||
          !VerifyFdContainedInRoot(created_dir_fd.get(), host_dev->canonical_root())) {
        (void)::unlinkat(dir_fd.get(), name_str.c_str(), AT_REMOVEDIR);
        return VfsStatus::kAccessDenied;
      }
    } else {
      detail::UniqueFd created_fd(::openat(dir_fd.get(), name_str.c_str(),
                                           O_CREAT | O_EXCL | O_RDWR | O_NOFOLLOW | O_CLOEXEC,
                                           0644));
      if (!created_fd) {
        if (errno == ELOOP) {
          return VfsStatus::kAccessDenied;
        }
        return (errno == EEXIST) ? VfsStatus::kAlreadyExists : VfsStatus::kIoError;
      }
      if (::fstat(created_fd.get(), &st) != 0 || !S_ISREG(st.st_mode) ||
          !VerifyFdContainedInRoot(created_fd.get(), host_dev->canonical_root())) {
        created_fd.Reset();
        (void)::unlinkat(dir_fd.get(), name_str.c_str(), 0);
        return VfsStatus::kAccessDenied;
      }
    }

    const VfsAttributes final_attrs = create_dir ? (attributes | VfsAttributes::kDirectory)
                                                 : (attributes | VfsAttributes::kNormal);
    std::string child_vfs_path = detail::JoinRelativePath(path(), name);
    auto child =
        std::make_shared<HostPathEntry>(host_dev, this, std::move(child_vfs_path), new_host_path,
                                        final_attrs, 0ULL, StatToTimestamps(st));
    std::shared_ptr<VfsEntry> stored = AddChildIfMissing(std::move(child));
    if (out_entry != nullptr) {
      *out_entry = std::move(stored);
    }
    return VfsStatus::kSuccess;
  }

  VfsStatus Delete() override {
    // Keep `this` alive across parent detachment even if no HostPathFile currently references it.
    const std::shared_ptr<VfsEntry> self = shared_self();
    const LockedVfsDevice dev_lock = LockDevice();
    if (!dev_lock) {
      return VfsStatus::kNotMounted;
    }
    auto* host_dev = static_cast<HostPathDevice*>(dev_lock.raw);
    if (host_dev->IsReadOnly()) {
      return VfsStatus::kReadOnly;
    }
    std::shared_lock tree_lock(host_dev->tree_mutex());
    if (parent() == nullptr) {
      return VfsStatus::kAccessDenied;
    }

    const std::vector<std::string_view> parts = detail::SplitPathComponents(path());
    if (parts.empty()) {
      return VfsStatus::kAccessDenied;
    }
    const std::string leaf_name(parts.back());
    if (!IsValidHostEntryName(leaf_name)) {
      return VfsStatus::kInvalidPath;
    }

    {
      std::scoped_lock io_lock(io_mutex_);
      if (deleted_.load(std::memory_order_acquire)) {
        return VfsStatus::kNotFound;
      }

      detail::UniqueFd parent_fd;
      VfsStatus dir_status = VfsStatus::kSuccess;
      const std::span<const std::string_view> parent_parts(parts.data(), parts.size() - 1U);
      if (!OpenDirFdRelative(host_dev, parent_parts, &parent_fd, &dir_status)) {
        return dir_status;
      }

      struct stat st{};
      if (::fstatat(parent_fd.get(), leaf_name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
        return (errno == ENOENT) ? VfsStatus::kNotFound : VfsStatus::kIoError;
      }
      if (S_ISLNK(st.st_mode)) {
        return VfsStatus::kAccessDenied;
      }

      const int unlink_flags = S_ISDIR(st.st_mode) ? AT_REMOVEDIR : 0;
      if (::unlinkat(parent_fd.get(), leaf_name.c_str(), unlink_flags) != 0) {
        return VfsStatus::kIoError;
      }

      // Unlink any sibling staging temp file immediately so deleted entries leave no orphans on
      // disk; keep staging_fd_ open if handles still reference it as an anonymous unlinked inode.
      if (!staging_name_.empty()) {
        (void)::unlinkat(parent_fd.get(), staging_name_.c_str(), 0);
        staging_name_.clear();
      }
      staging_dirty_ = false;
      if (staging_fd_ >= 0 && active_open_handles_ == 0U) {
        ::close(staging_fd_);
        staging_fd_ = -1;
      }
      deleted_.store(true, std::memory_order_release);
    }

    if (const std::shared_ptr<VfsEntry> parent_sp = parent_shared()) {
      static_cast<HostPathEntry*>(parent_sp.get())->RemoveChildEntry(this);
    }
    (void)self;
    return VfsStatus::kSuccess;
  }

  void RemoveChildEntry(const VfsEntry* child) { (void)RemoveChild(child); }

  std::shared_ptr<VfsEntry> InsertChildEntry(std::shared_ptr<VfsEntry> child,
                                             bool* out_inserted = nullptr) {
    return AddChildIfMissing(std::move(child), out_inserted);
  }

  void MarkDeletedAndCleanupStagingLocked(const HostPathDevice* host_dev) noexcept {
    if (!staging_name_.empty()) {
      UnlinkStagingBestEffortLocked(host_dev);
    }
    staging_dirty_ = false;
    if (staging_fd_ >= 0 && active_open_handles_ == 0U) {
      ::close(staging_fd_);
      staging_fd_ = -1;
    }
    deleted_.store(true, std::memory_order_release);
  }

  void MarkSubtreeDeleted(const HostPathDevice* host_dev) noexcept {
    const std::vector<std::shared_ptr<VfsEntry>> snapshot = children();
    for (const auto& child : snapshot) {
      if (!child) {
        continue;
      }
      auto* host_child = static_cast<HostPathEntry*>(child.get());
      {
        std::scoped_lock child_lock(host_child->io_mutex_);
        host_child->MarkDeletedAndCleanupStagingLocked(host_dev);
      }
      host_child->MarkSubtreeDeleted(host_dev);
    }
  }

  // Commits dirty staging or discards clean staging on every descendant before renaming a
  // directory so sibling temp files are never orphaned in the old directory.
  [[nodiscard]] VfsStatus FlushSubtreeStagingBeforeRename(const HostPathDevice* host_dev) {
    const std::vector<std::shared_ptr<VfsEntry>> snapshot = children();
    for (const auto& child : snapshot) {
      if (!child) {
        continue;
      }
      auto* host_child = static_cast<HostPathEntry*>(child.get());
      {
        std::scoped_lock child_lock(host_child->io_mutex_);
        if (host_child->staging_fd_ >= 0) {
          if (host_child->staging_dirty_) {
            const VfsStatus status = host_child->CommitStagedAtomicLocked(host_dev);
            if (status != VfsStatus::kSuccess) {
              return status;
            }
          } else {
            host_child->DiscardStagingLocked(host_dev);
          }
        }
      }
      if (host_child->is_directory()) {
        const VfsStatus status = host_child->FlushSubtreeStagingBeforeRename(host_dev);
        if (status != VfsStatus::kSuccess) {
          return status;
        }
      }
    }
    return VfsStatus::kSuccess;
  }

  // Mutates this entry's parent, relative path, host path, and inode generation in-place
  // while caller holds exclusive tree_mutex_ and io_mutex_.
  void RelocateInPlaceLocked(VfsEntry* new_parent, std::string new_vfs_path,
                             std::filesystem::path new_host_path, const struct stat* updated_st) {
    RelocateLocked(new_parent, std::move(new_vfs_path));
    host_path_ = std::move(new_host_path);
    if (updated_st != nullptr) {
      RefreshMetadataFromStat(*updated_st);
    }
    ++host_inode_generation_;
  }

  // Recursively relocates all cached descendants after their parent directory moved in-place,
  // bumping host_inode_generation_ so open child handles reopen via RefreshFdIfStaleLocked.
  void RelocateSubtreeChildrenInPlace() {
    const std::vector<std::shared_ptr<VfsEntry>> snapshot = children();
    for (const auto& child : snapshot) {
      if (!child) {
        continue;
      }
      auto* host_child = static_cast<HostPathEntry*>(child.get());
      const std::string child_name = host_child->name();
      std::string child_vfs_path = detail::JoinRelativePath(path(), child_name);
      std::filesystem::path child_host_path = host_path_ / child_name;
      {
        std::scoped_lock child_lock(host_child->io_mutex_);
        host_child->RelocateInPlaceLocked(this, std::move(child_vfs_path),
                                          std::move(child_host_path), nullptr);
      }
      if (host_child->is_directory()) {
        host_child->RelocateSubtreeChildrenInPlace();
      }
    }
  }

 private:
  std::filesystem::path host_path_;
  std::atomic<bool> deleted_{false};

  mutable std::mutex io_mutex_;
  std::uint64_t commit_generation_ = 0U;
  std::uint64_t host_inode_generation_ = 0U;
  int staging_fd_ = -1;
  std::string staging_name_;
  bool staging_dirty_ = false;
  std::size_t active_open_handles_ = 0U;
  std::size_t active_writable_handles_ = 0U;
};

HostPathFile::HostPathFile(std::shared_ptr<VfsDevice> device_owner,
                           std::shared_ptr<HostPathEntry> host_entry_owner,
                           HostPathDevice* host_device, HostPathEntry* host_entry, int fd,
                           std::uint64_t fd_generation, VfsFileAccess access,
                           bool atomic_mode) noexcept
    : VfsFile(host_entry, host_entry_owner, std::move(device_owner), access),
      host_entry_owner_(std::move(host_entry_owner)),
      host_device_(host_device),
      host_entry_(host_entry),
      fd_(fd),
      fd_generation_(fd_generation),
      atomic_mode_(atomic_mode && HasWriteAccess(access)),
      handle_registered_(true) {}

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

VfsStatus HostPathFile::RefreshFdIfStaleLocked() {
  if (host_entry_ == nullptr || host_device_ == nullptr) {
    return VfsStatus::kNotMounted;
  }
  if (host_entry_->is_deleted()) {
    return VfsStatus::kSuccess;
  }
  const std::uint64_t current_gen = host_entry_->host_inode_generation();
  if (fd_ >= 0 && fd_generation_ == current_gen) {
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

  const int reopened = OpenTargetFdLocked(parent_fd.get(), leaf_name);
  if (reopened < 0) {
    return (errno == ELOOP || errno == EACCES || errno == EPERM) ? VfsStatus::kAccessDenied
                                                                 : VfsStatus::kIoError;
  }
  if (fd_ >= 0) {
    ::close(fd_);
  }
  fd_ = reopened;
  fd_generation_ = current_gen;
  return VfsStatus::kSuccess;
}

VfsStatus HostPathFile::ReadSync(std::span<std::byte> buffer, std::uint64_t byte_offset,
                                 std::size_t* out_bytes_read) {
  if (out_bytes_read != nullptr) {
    *out_bytes_read = 0U;
  }
  if (host_entry_ == nullptr || host_device_ == nullptr) {
    return VfsStatus::kClosed;
  }
  constexpr auto k_max_off = static_cast<std::uint64_t>(std::numeric_limits<off_t>::max());
  if (byte_offset > k_max_off ||
      static_cast<std::uint64_t>(buffer.size()) > (k_max_off - byte_offset)) {
    return VfsStatus::kOutOfRange;
  }
  std::shared_lock tree_lock(host_device_->tree_mutex());
  std::scoped_lock lock(host_entry_->io_mutex());
  if (!is_open() || fd_ < 0) {
    return VfsStatus::kClosed;
  }
  if (!HasReadAccess(access())) {
    return VfsStatus::kAccessDenied;
  }
  if (buffer.empty()) {
    return VfsStatus::kSuccess;
  }

  const int staging_fd = host_entry_->staging_fd();
  if (staging_fd >= 0) {
    if (!detail::PreadLoop(staging_fd, byte_offset, buffer, out_bytes_read)) {
      return VfsStatus::kIoError;
    }
    return VfsStatus::kSuccess;
  }

  const VfsStatus refresh_status = RefreshFdIfStaleLocked();
  if (refresh_status != VfsStatus::kSuccess) {
    return refresh_status;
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
  if (host_entry_ == nullptr || host_device_ == nullptr) {
    return VfsStatus::kClosed;
  }
  constexpr auto k_max_off = static_cast<std::uint64_t>(std::numeric_limits<off_t>::max());
  if (byte_offset > k_max_off ||
      static_cast<std::uint64_t>(buffer.size()) > (k_max_off - byte_offset)) {
    return VfsStatus::kOutOfRange;
  }
  std::shared_lock tree_lock(host_device_->tree_mutex());
  std::scoped_lock lock(host_entry_->io_mutex());
  if (!is_open() || fd_ < 0) {
    return VfsStatus::kClosed;
  }
  if (!HasWriteAccess(access())) {
    return VfsStatus::kReadOnly;
  }
  if (buffer.empty()) {
    return VfsStatus::kSuccess;
  }

  if (atomic_mode_ && !host_entry_->is_deleted()) {
    const VfsStatus stage_status = host_entry_->EnsureAtomicStagingLocked(host_device_);
    if (stage_status != VfsStatus::kSuccess) {
      return stage_status;
    }
  }

  const int staging_fd = host_entry_->staging_fd();
  if (staging_fd >= 0) {
    if (!detail::PwriteLoop(staging_fd, byte_offset, buffer, out_bytes_written)) {
      return VfsStatus::kIoError;
    }
    if (!host_entry_->is_deleted()) {
      host_entry_->MarkStagingDirtyLocked();
    }
    has_uncommitted_write_ = true;
    dirty_generation_ = host_entry_->commit_generation();
    host_entry_->SyncFromFdLocked(staging_fd);
    return VfsStatus::kSuccess;
  }

  const VfsStatus refresh_status = RefreshFdIfStaleLocked();
  if (refresh_status != VfsStatus::kSuccess) {
    return refresh_status;
  }
  if (!detail::PwriteLoop(fd_, byte_offset, buffer, out_bytes_written)) {
    return VfsStatus::kIoError;
  }
  has_uncommitted_write_ = true;
  dirty_generation_ = host_entry_->commit_generation();
  host_entry_->SyncFromFdLocked(fd_);
  return VfsStatus::kSuccess;
}

VfsStatus HostPathFile::SetLength(std::uint64_t new_length) {
  if (host_entry_ == nullptr || host_device_ == nullptr) {
    return VfsStatus::kClosed;
  }
  constexpr auto k_max_off = static_cast<std::uint64_t>(std::numeric_limits<off_t>::max());
  if (new_length > k_max_off) {
    return VfsStatus::kOutOfRange;
  }
  std::shared_lock tree_lock(host_device_->tree_mutex());
  std::scoped_lock lock(host_entry_->io_mutex());
  if (!is_open() || fd_ < 0) {
    return VfsStatus::kClosed;
  }
  if (!HasWriteAccess(access())) {
    return VfsStatus::kReadOnly;
  }

  if (atomic_mode_ && !host_entry_->is_deleted()) {
    const VfsStatus stage_status = host_entry_->EnsureAtomicStagingLocked(host_device_);
    if (stage_status != VfsStatus::kSuccess) {
      return stage_status;
    }
  }

  const int staging_fd = host_entry_->staging_fd();
  if (staging_fd >= 0) {
    if (::ftruncate(staging_fd, static_cast<off_t>(new_length)) != 0) {
      return VfsStatus::kIoError;
    }
    if (!host_entry_->is_deleted()) {
      host_entry_->MarkStagingDirtyLocked();
    }
    has_uncommitted_write_ = true;
    dirty_generation_ = host_entry_->commit_generation();
    host_entry_->SyncFromFdLocked(staging_fd);
    return VfsStatus::kSuccess;
  }

  const VfsStatus refresh_status = RefreshFdIfStaleLocked();
  if (refresh_status != VfsStatus::kSuccess) {
    return refresh_status;
  }
  if (::ftruncate(fd_, static_cast<off_t>(new_length)) != 0) {
    return VfsStatus::kIoError;
  }
  has_uncommitted_write_ = true;
  dirty_generation_ = host_entry_->commit_generation();
  host_entry_->SyncFromFdLocked(fd_);
  return VfsStatus::kSuccess;
}

VfsStatus HostPathFile::Flush() {
  if (host_entry_ == nullptr || host_device_ == nullptr) {
    return VfsStatus::kClosed;
  }
  std::shared_lock tree_lock(host_device_->tree_mutex());
  std::scoped_lock lock(host_entry_->io_mutex());
  if (!is_open() || fd_ < 0) {
    return VfsStatus::kClosed;
  }
  if (!HasWriteAccess(access())) {
    return VfsStatus::kSuccess;
  }

  if (host_entry_->staging_fd() >= 0 && host_entry_->staging_dirty()) {
    const VfsStatus commit_status = host_entry_->CommitStagedAtomicLocked(host_device_);
    if (commit_status != VfsStatus::kSuccess) {
      return commit_status;
    }
    has_uncommitted_write_ = false;
    return RefreshFdIfStaleLocked();
  }

  const VfsStatus refresh_status = RefreshFdIfStaleLocked();
  if (refresh_status != VfsStatus::kSuccess) {
    return refresh_status;
  }
  if (!FsyncFdLoop(fd_)) {
    return VfsStatus::kIoError;
  }
  host_entry_->SyncFromFdLocked(fd_);
  has_uncommitted_write_ = false;
  return VfsStatus::kSuccess;
}

VfsStatus HostPathFile::CommitAtomic() {
  if (host_entry_ == nullptr || host_device_ == nullptr) {
    return VfsStatus::kClosed;
  }
  std::shared_lock tree_lock(host_device_->tree_mutex());
  std::scoped_lock lock(host_entry_->io_mutex());
  if (!is_open() || fd_ < 0) {
    return VfsStatus::kClosed;
  }
  if (!HasWriteAccess(access())) {
    return VfsStatus::kSuccess;
  }

  if (host_entry_->staging_fd() >= 0 && host_entry_->staging_dirty()) {
    const VfsStatus commit_status = host_entry_->CommitStagedAtomicLocked(host_device_);
    if (commit_status != VfsStatus::kSuccess) {
      return commit_status;
    }
    has_uncommitted_write_ = false;
    return RefreshFdIfStaleLocked();
  }

  const VfsStatus refresh_status = RefreshFdIfStaleLocked();
  if (refresh_status != VfsStatus::kSuccess) {
    return refresh_status;
  }

  if (!atomic_mode_) {
    const VfsStatus snap_status = host_entry_->CommitDirectSnapshotAtomicLocked(host_device_, fd_);
    if (snap_status != VfsStatus::kSuccess) {
      return snap_status;
    }
    has_uncommitted_write_ = false;
    return RefreshFdIfStaleLocked();
  }

  if (!FsyncFdLoop(fd_)) {
    return VfsStatus::kIoError;
  }
  host_entry_->SyncFromFdLocked(fd_);
  has_uncommitted_write_ = false;
  return VfsStatus::kSuccess;
}

void HostPathFile::Close() noexcept {
  if (host_entry_ == nullptr) {
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
    MarkClosed();
    return;
  }
  try {
    std::shared_lock<std::shared_mutex> tree_lock;
    if (host_device_ != nullptr) {
      tree_lock = std::shared_lock<std::shared_mutex>(host_device_->tree_mutex());
    }
    std::scoped_lock lock(host_entry_->io_mutex());
    if (!is_open() && !handle_registered_ && fd_ < 0) {
      return;
    }
    const bool writable = HasWriteAccess(access());
    if (handle_registered_) {
      host_entry_->UnregisterOpenHandleLocked(writable);
      handle_registered_ = false;
    }

    const bool this_handle_dirty =
        has_uncommitted_write_ && (dirty_generation_ == host_entry_->commit_generation());

    if (host_entry_->staging_fd() >= 0) {
      if (host_entry_->staging_dirty() && !host_entry_->is_deleted() &&
          (this_handle_dirty || host_entry_->active_writable_handles() == 0U)) {
        try {
          (void)host_entry_->CommitStagedAtomicLocked(host_device_);
        } catch (...) {
          host_entry_->DiscardStagingLocked(host_device_);
        }
      } else if (host_entry_->active_open_handles() == 0U) {
        host_entry_->DiscardStagingLocked(host_device_);
      }
    } else if (fd_ >= 0 && this_handle_dirty && writable) {
      (void)FsyncFdLoop(fd_);
      host_entry_->SyncFromFdLocked(fd_);
    }

    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
    has_uncommitted_write_ = false;
    MarkClosed();
  } catch (...) {
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
    MarkClosed();
  }
}

}  // namespace

VfsStatus FsyncHostDirectory(const std::filesystem::path& dir_path) noexcept {
  try {
    detail::UniqueFd dir_fd;
    VfsStatus open_status = VfsStatus::kSuccess;
    if (!OpenHostDirFdNoFollow(dir_path, /*create_missing=*/false, &dir_fd, &open_status)) {
      return open_status;
    }
    return FsyncFdLoop(dir_fd.get()) ? VfsStatus::kSuccess : VfsStatus::kIoError;
  } catch (...) {
    return VfsStatus::kIoError;
  }
}

VfsStatus FsyncHostDirectory(int root_fd, std::string_view relative_path) noexcept {
  try {
    const std::vector<std::string_view> parts = detail::SplitPathComponents(relative_path);
    detail::UniqueFd dir_fd;
    VfsStatus open_status = VfsStatus::kSuccess;
    if (!OpenDirFdRelative(root_fd, {}, parts, &dir_fd, &open_status)) {
      return open_status;
    }
    return FsyncFdLoop(dir_fd.get()) ? VfsStatus::kSuccess : VfsStatus::kIoError;
  } catch (...) {
    return VfsStatus::kIoError;
  }
}

VfsStatus WriteHostFileAtomic(const std::filesystem::path& target_path,
                              std::span<const std::byte> data) {
  if (target_path.empty()) {
    return VfsStatus::kInvalidPath;
  }
  const std::string leaf_name = target_path.filename().string();
  if (!IsValidHostEntryName(leaf_name)) {
    return VfsStatus::kInvalidPath;
  }

  const std::filesystem::path parent_dir = target_path.parent_path();
  detail::UniqueFd parent_fd;
  VfsStatus dir_status = VfsStatus::kSuccess;
  if (!OpenHostDirFdNoFollow(parent_dir, /*create_missing=*/true, &parent_fd, &dir_status)) {
    return dir_status;
  }

  struct stat target_st{};
  if (::fstatat(parent_fd.get(), leaf_name.c_str(), &target_st, AT_SYMLINK_NOFOLLOW) == 0) {
    if (S_ISLNK(target_st.st_mode)) {
      return VfsStatus::kAccessDenied;
    }
    if (S_ISDIR(target_st.st_mode)) {
      return VfsStatus::kIsADirectory;
    }
  }

  std::string temp_name;
  const int tmp_fd = OpenSiblingTempFileAt(parent_fd.get(), leaf_name, &temp_name);
  if (tmp_fd < 0) {
    return VfsStatus::kIoError;
  }

  std::size_t written = 0U;
  if (!data.empty() &&
      (!detail::PwriteLoop(tmp_fd, 0U, data, &written) || written != data.size())) {
    ::close(tmp_fd);
    (void)::unlinkat(parent_fd.get(), temp_name.c_str(), 0);
    return VfsStatus::kIoError;
  }

  if (!FsyncFdLoop(tmp_fd)) {
    ::close(tmp_fd);
    (void)::unlinkat(parent_fd.get(), temp_name.c_str(), 0);
    return VfsStatus::kIoError;
  }

  if (::close(tmp_fd) != 0) {
    (void)::unlinkat(parent_fd.get(), temp_name.c_str(), 0);
    return VfsStatus::kIoError;
  }

  if (::fstatat(parent_fd.get(), leaf_name.c_str(), &target_st, AT_SYMLINK_NOFOLLOW) == 0 &&
      S_ISLNK(target_st.st_mode)) {
    (void)::unlinkat(parent_fd.get(), temp_name.c_str(), 0);
    return VfsStatus::kAccessDenied;
  }

  if (::renameat(parent_fd.get(), temp_name.c_str(), parent_fd.get(), leaf_name.c_str()) != 0) {
    (void)::unlinkat(parent_fd.get(), temp_name.c_str(), 0);
    return VfsStatus::kIoError;
  }

  return FsyncFdLoop(parent_fd.get()) ? VfsStatus::kSuccess : VfsStatus::kIoError;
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

VfsStatus HostPathDevice::FsyncDirectory(std::string_view relative_path) const noexcept {
  try {
    const std::vector<std::string_view> parts = detail::SplitPathComponents(relative_path);
    detail::UniqueFd dir_fd;
    VfsStatus open_status = VfsStatus::kSuccess;
    if (!OpenDirFdRelative(this, parts, &dir_fd, &open_status)) {
      return open_status;
    }
    return FsyncFdLoop(dir_fd.get()) ? VfsStatus::kSuccess : VfsStatus::kIoError;
  } catch (...) {
    return VfsStatus::kIoError;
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

  detail::UniqueFd root_fd;
  VfsStatus open_status = VfsStatus::kSuccess;
  if (!OpenHostDirFdNoFollow(std::filesystem::path(root_no_trailing), /*create_missing=*/false,
                             &root_fd, &open_status)) {
    if (open_status == VfsStatus::kNotADirectory) {
      return VfsStatus::kNotFound;
    }
    return open_status;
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

VfsStatus HostPathDevice::RenameEntry(std::string_view src_relative_path,
                                      std::string_view dst_relative_path, bool replace_if_exists) {
  const std::shared_ptr<VfsEntry> root = root_entry_shared();
  if (!is_mounted() || !root || root_fd_ < 0 || canonical_root_.empty()) {
    return VfsStatus::kNotMounted;
  }
  if (read_only_) {
    return VfsStatus::kReadOnly;
  }

  const std::vector<std::string_view> src_parts = detail::SplitPathComponents(src_relative_path);
  const std::vector<std::string_view> dst_parts = detail::SplitPathComponents(dst_relative_path);
  if (src_parts.empty() || dst_parts.empty()) {
    return VfsStatus::kInvalidPath;
  }
  for (const std::string_view comp : src_parts) {
    if (!IsValidHostEntryName(comp)) {
      return VfsStatus::kInvalidPath;
    }
  }
  for (const std::string_view comp : dst_parts) {
    if (!IsValidHostEntryName(comp)) {
      return VfsStatus::kInvalidPath;
    }
  }
  if (IsAtomicTempFileName(src_parts.back()) || IsAtomicTempFileName(dst_parts.back())) {
    return VfsStatus::kInvalidPath;
  }

  // Exclusive tree lock synchronizes in-place HostPathEntry relocation against all concurrent
  // HostPathEntry/HostPathFile operations (lock order: tree_mutex_ -> io_mutex_ ->
  // children_mutex_).
  std::unique_lock tree_lock(tree_mutex_);

  const auto resolve_locked =
      [this, &root](std::span<const std::string_view> parts) -> std::shared_ptr<HostPathEntry> {
    std::shared_ptr<HostPathEntry> cur = std::static_pointer_cast<HostPathEntry>(root);
    for (const std::string_view comp : parts) {
      if (!cur || !cur->is_directory()) {
        return nullptr;
      }
      cur = std::static_pointer_cast<HostPathEntry>(cur->GetChildSharedLocked(this, comp));
    }
    return cur;
  };

  std::shared_ptr<HostPathEntry> src_entry = resolve_locked(src_parts);
  if (!src_entry) {
    // Distinguish symlink escape/source symlink from missing entry.
    detail::UniqueFd probe_parent_fd;
    VfsStatus probe_status = VfsStatus::kSuccess;
    const std::span<const std::string_view> src_parent_parts(src_parts.data(),
                                                             src_parts.size() - 1U);
    if (!OpenDirFdRelative(this, src_parent_parts, &probe_parent_fd, &probe_status)) {
      return (probe_status == VfsStatus::kAccessDenied) ? VfsStatus::kAccessDenied
                                                        : VfsStatus::kNotFound;
    }
    struct stat probe_st{};
    const std::string src_leaf_probe(src_parts.back());
    if (::fstatat(probe_parent_fd.get(), src_leaf_probe.c_str(), &probe_st, AT_SYMLINK_NOFOLLOW) ==
            0 &&
        S_ISLNK(probe_st.st_mode)) {
      return VfsStatus::kAccessDenied;
    }
    return VfsStatus::kNotFound;
  }
  if (src_entry == root) {
    return VfsStatus::kAccessDenied;
  }

  auto src_parent_entry = std::static_pointer_cast<HostPathEntry>(src_entry->parent_shared());
  if (!src_parent_entry) {
    return VfsStatus::kNotFound;
  }

  std::shared_ptr<HostPathEntry> dst_parent_entry;
  if (dst_parts.size() == 1U) {
    dst_parent_entry = std::static_pointer_cast<HostPathEntry>(root);
  } else {
    const std::span<const std::string_view> dst_parent_parts(dst_parts.data(),
                                                             dst_parts.size() - 1U);
    dst_parent_entry = resolve_locked(dst_parent_parts);
    if (!dst_parent_entry) {
      detail::UniqueFd probe_dst_parent_fd;
      VfsStatus probe_status = VfsStatus::kSuccess;
      if (!OpenDirFdRelative(this, dst_parent_parts, &probe_dst_parent_fd, &probe_status) &&
          probe_status == VfsStatus::kAccessDenied) {
        return VfsStatus::kAccessDenied;
      }
      return VfsStatus::kNotFound;
    }
    if (!dst_parent_entry->is_directory()) {
      return VfsStatus::kNotADirectory;
    }
  }

  // Reject moving a directory into itself or any of its descendants.
  for (const VfsEntry* anc = dst_parent_entry.get(); anc != nullptr; anc = anc->parent()) {
    if (anc == src_entry.get()) {
      return VfsStatus::kInvalidPath;
    }
  }

  const std::vector<std::string_view> actual_src_parts =
      detail::SplitPathComponents(src_entry->path());
  if (actual_src_parts.empty()) {
    return VfsStatus::kInvalidPath;
  }
  const std::span<const std::string_view> actual_src_parent_parts(actual_src_parts.data(),
                                                                  actual_src_parts.size() - 1U);
  const std::string actual_src_leaf(actual_src_parts.back());
  const std::vector<std::string_view> actual_dst_parent_parts =
      detail::SplitPathComponents(dst_parent_entry->path());
  const std::string dst_leaf_str(dst_parts.back());

  auto dst_entry = std::static_pointer_cast<HostPathEntry>(
      dst_parent_entry->GetChildSharedLocked(this, dst_leaf_str));

  // Exact same directory and exact same casing: flush any staged writes and succeed as a no-op.
  if (dst_entry == src_entry && actual_src_leaf == dst_leaf_str) {
    std::scoped_lock src_lock(src_entry->io_mutex());
    if (src_entry->is_deleted()) {
      return VfsStatus::kNotFound;
    }
    if (src_entry->staging_fd() >= 0 && src_entry->staging_dirty()) {
      return src_entry->CommitStagedAtomicLocked(this);
    }
    return VfsStatus::kSuccess;
  }

  const bool has_distinct_dst = (dst_entry != nullptr && dst_entry != src_entry);
  if (has_distinct_dst) {
    if (!replace_if_exists) {
      return VfsStatus::kAlreadyExists;
    }
    if (src_entry->is_directory() != dst_entry->is_directory()) {
      return VfsStatus::kAccessDenied;
    }
  }

  // Flush/discard any staged writes inside a directory subtree BEFORE renameat so sibling staging
  // temp files are committed at the pre-rename path and never left orphaned.
  if (src_entry->is_directory()) {
    const VfsStatus flush_status = src_entry->FlushSubtreeStagingBeforeRename(this);
    if (flush_status != VfsStatus::kSuccess) {
      return flush_status;
    }
  }

  const auto map_rename_errno = [replace_if_exists](int err) noexcept -> VfsStatus {
    switch (err) {
      case EEXIST:
        return replace_if_exists ? VfsStatus::kAccessDenied : VfsStatus::kAlreadyExists;
      case ENOTEMPTY:
        return VfsStatus::kAccessDenied;
      case ENOENT:
        return VfsStatus::kNotFound;
      case EISDIR:
        return VfsStatus::kIsADirectory;
      case ENOTDIR:
        return VfsStatus::kNotADirectory;
      case EACCES:
      case EPERM:
      case ELOOP:
        return VfsStatus::kAccessDenied;
      case EINVAL:
        return VfsStatus::kInvalidPath;
      default:
        return VfsStatus::kIoError;
    }
  };

  detail::UniqueFd new_dir_fd;
  bool src_was_dir = false;

  auto perform_rename_locked = [&]() -> VfsStatus {
    if (src_entry->is_deleted()) {
      return VfsStatus::kNotFound;
    }
    if (src_entry->staging_fd() >= 0) {
      if (src_entry->staging_dirty()) {
        const VfsStatus commit_status = src_entry->CommitStagedAtomicLocked(this);
        if (commit_status != VfsStatus::kSuccess) {
          return commit_status;
        }
      } else {
        // Always discard clean staging before renameat so no sibling temp file is orphaned in
        // the source directory and subsequent writes re-stage at the renamed path.
        src_entry->DiscardStagingLocked(this);
      }
    }

    detail::UniqueFd src_parent_fd;
    VfsStatus dir_status = VfsStatus::kSuccess;
    if (!OpenDirFdRelative(this, actual_src_parent_parts, &src_parent_fd, &dir_status)) {
      return dir_status;
    }
    detail::UniqueFd dst_parent_fd;
    if (!OpenDirFdRelative(this, actual_dst_parent_parts, &dst_parent_fd, &dir_status)) {
      return dir_status;
    }

    struct stat src_st{};
    if (::fstatat(src_parent_fd.get(), actual_src_leaf.c_str(), &src_st, AT_SYMLINK_NOFOLLOW) !=
        0) {
      return (errno == ENOENT) ? VfsStatus::kNotFound : VfsStatus::kIoError;
    }
    if (S_ISLNK(src_st.st_mode)) {
      return VfsStatus::kAccessDenied;
    }
    src_was_dir = S_ISDIR(src_st.st_mode);
    if (!src_was_dir && !S_ISREG(src_st.st_mode)) {
      return VfsStatus::kAccessDenied;
    }

    struct stat dst_st{};
    const bool dst_exists =
        (::fstatat(dst_parent_fd.get(), dst_leaf_str.c_str(), &dst_st, AT_SYMLINK_NOFOLLOW) == 0);
    bool same_inode = false;
    if (dst_exists) {
      if (S_ISLNK(dst_st.st_mode)) {
        return VfsStatus::kAccessDenied;
      }
      same_inode = (src_st.st_dev == dst_st.st_dev && src_st.st_ino == dst_st.st_ino);
      if (!same_inode) {
        if (!replace_if_exists) {
          return VfsStatus::kAlreadyExists;
        }
        if (src_was_dir != S_ISDIR(dst_st.st_mode)) {
          return VfsStatus::kAccessDenied;
        }
      }
    }

    if (has_distinct_dst && dst_entry->name() != dst_leaf_str) {
      struct stat case_st{};
      if (::fstatat(dst_parent_fd.get(), dst_entry->name().c_str(), &case_st,
                    AT_SYMLINK_NOFOLLOW) == 0 &&
          S_ISLNK(case_st.st_mode)) {
        return VfsStatus::kAccessDenied;
      }
    }

    int rename_rc = -1;
    if (!replace_if_exists && !same_inode) {
#ifdef RENAME_EXCL
      rename_rc = ::renameatx_np(src_parent_fd.get(), actual_src_leaf.c_str(), dst_parent_fd.get(),
                                 dst_leaf_str.c_str(), RENAME_EXCL);
      if (rename_rc != 0 && errno == ENOTSUP) {
        struct stat recheck_st{};
        if (::fstatat(dst_parent_fd.get(), dst_leaf_str.c_str(), &recheck_st,
                      AT_SYMLINK_NOFOLLOW) == 0) {
          return S_ISLNK(recheck_st.st_mode) ? VfsStatus::kAccessDenied : VfsStatus::kAlreadyExists;
        }
        rename_rc = ::renameat(src_parent_fd.get(), actual_src_leaf.c_str(), dst_parent_fd.get(),
                               dst_leaf_str.c_str());
      }
#else
      rename_rc = ::renameat(src_parent_fd.get(), actual_src_leaf.c_str(), dst_parent_fd.get(),
                             dst_leaf_str.c_str());
#endif
    } else {
      rename_rc = ::renameat(src_parent_fd.get(), actual_src_leaf.c_str(), dst_parent_fd.get(),
                             dst_leaf_str.c_str());
    }
    if (rename_rc != 0) {
      return map_rename_errno(errno);
    }

    // On case-sensitive host volumes, remove the replaced case-variant entry if it remained.
    if (replace_if_exists && has_distinct_dst && dst_entry->name() != dst_leaf_str) {
      struct stat old_case_st{};
      if (::fstatat(dst_parent_fd.get(), dst_entry->name().c_str(), &old_case_st,
                    AT_SYMLINK_NOFOLLOW) == 0 &&
          !S_ISLNK(old_case_st.st_mode) &&
          (old_case_st.st_dev != src_st.st_dev || old_case_st.st_ino != src_st.st_ino)) {
        const int unlink_flags = S_ISDIR(old_case_st.st_mode) ? AT_REMOVEDIR : 0;
        (void)::unlinkat(dst_parent_fd.get(), dst_entry->name().c_str(), unlink_flags);
      }
    }

    (void)FsyncFdLoop(dst_parent_fd.get());
    if (src_parent_entry != dst_parent_entry) {
      (void)FsyncFdLoop(src_parent_fd.get());
    }

    // Only mark the replaced distinct destination entry deleted; mutate src_entry in-place so all
    // open HostPathFile handles (and child handles under renamed directories) reopen cleanly via
    // RefreshFdIfStaleLocked instead of writing to unlinked orphan inodes.
    if (has_distinct_dst) {
      dst_entry->MarkDeletedAndCleanupStagingLocked(this);
    }

    struct stat final_st = src_st;
    if (src_was_dir) {
      const int raw_dir = ::openat(dst_parent_fd.get(), dst_leaf_str.c_str(),
                                   O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      if (raw_dir >= 0) {
        new_dir_fd.Reset(raw_dir);
        if (::fstat(new_dir_fd.get(), &final_st) != 0 || !S_ISDIR(final_st.st_mode) ||
            !VerifyFdContainedInRoot(new_dir_fd.get(), canonical_root_)) {
          new_dir_fd.Reset();
          final_st = src_st;
        }
      }
    } else if (::fstatat(dst_parent_fd.get(), dst_leaf_str.c_str(), &final_st,
                         AT_SYMLINK_NOFOLLOW) != 0) {
      final_st = src_st;
    }

    const std::filesystem::path new_host_path = dst_parent_entry->host_path() / dst_leaf_str;
    std::string new_vfs_path = detail::JoinRelativePath(dst_parent_entry->path(), dst_leaf_str);
    src_entry->RelocateInPlaceLocked(dst_parent_entry.get(), std::move(new_vfs_path), new_host_path,
                                     &final_st);
    return VfsStatus::kSuccess;
  };

  VfsStatus rename_status = VfsStatus::kIoError;
  if (has_distinct_dst) {
    std::scoped_lock both_locks(src_entry->io_mutex(), dst_entry->io_mutex());
    rename_status = perform_rename_locked();
  } else {
    std::scoped_lock src_lock(src_entry->io_mutex());
    rename_status = perform_rename_locked();
  }
  if (rename_status != VfsStatus::kSuccess) {
    return rename_status;
  }

  if (has_distinct_dst) {
    if (src_was_dir) {
      dst_entry->MarkSubtreeDeleted(this);
    }
    dst_parent_entry->RemoveChildEntry(dst_entry.get());
  }

  if (src_parent_entry != dst_parent_entry) {
    src_parent_entry->RemoveChildEntry(src_entry.get());
    (void)dst_parent_entry->InsertChildEntry(src_entry);
  }

  if (src_was_dir) {
    src_entry->RelocateSubtreeChildrenInPlace();
    if (new_dir_fd) {
      src_entry->PopulateRecursive(new_dir_fd.get(), 1U);
    }
  }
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
