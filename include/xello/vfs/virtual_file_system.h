// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/vfs/vfs_device.h"
#include "xello/vfs/vfs_entry.h"
#include "xello/vfs/vfs_file.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <ostream>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace xello::vfs {

class OverlayDevice;

inline constexpr std::string_view kCdromDevicePath = R"(\Device\Cdrom0)";
inline constexpr std::string_view kHarddiskPartition1Path = R"(\Device\Harddisk0\Partition1)";
inline constexpr std::string_view kCacheDevicePath = R"(\Device\Harddisk0\Cache0)";
inline constexpr std::string_view kScratchDevicePath = R"(\Device\Harddisk0\SystemAuxPartition)";
inline constexpr std::string_view kContentDevicePath = R"(\Device\Content0)";
inline constexpr std::string_view kUpdateDevicePath = R"(\Device\Update0)";

enum class PackageFormat : std::uint8_t {
  kUnknown = 0,
  kHostDirectory,
  kDiscImage,
  kZArchive,
  kStfs,
  kSvod,
};

[[nodiscard]] constexpr std::string_view ToString(PackageFormat format) noexcept {
  switch (format) {
    case PackageFormat::kUnknown:
      return "Unknown";
    case PackageFormat::kHostDirectory:
      return "HostDirectory";
    case PackageFormat::kDiscImage:
      return "DiscImage";
    case PackageFormat::kZArchive:
      return "ZArchive";
    case PackageFormat::kStfs:
      return "STFS";
    case PackageFormat::kSvod:
      return "SVOD";
  }
  return "Unknown";
}

struct AutoMountResult {
  VfsStatus status = VfsStatus::kInvalidFormat;
  PackageFormat format = PackageFormat::kUnknown;
  VfsDevice* device = nullptr;
  std::string mount_path;
  std::string format_name;
  std::shared_ptr<VfsDevice> shared_device;
};

using DiscChangeCallback = std::function<void(std::string_view mount_path, VfsDevice* new_device,
                                              std::uint64_t generation)>;

// Inspects a host file or directory (read-only) to determine its Xbox 360 package container format.
[[nodiscard]] PackageFormat DetectPackageFormat(const std::filesystem::path& path);

class VirtualFileSystem {
 public:
  VirtualFileSystem();
  ~VirtualFileSystem() = default;

  VirtualFileSystem(const VirtualFileSystem&) = delete;
  VirtualFileSystem& operator=(const VirtualFileSystem&) = delete;
  VirtualFileSystem(VirtualFileSystem&&) = delete;
  VirtualFileSystem& operator=(VirtualFileSystem&&) = delete;

  // Normalizes '/' -> '\', collapses duplicate separators, strips '\??\' prefix and trailing '\'.
  [[nodiscard]] static std::string NormalizePath(std::string_view path);

  // Device mount table management.
  VfsStatus MountDevice(std::unique_ptr<VfsDevice> device);
  VfsStatus MountDevice(std::string_view mount_path, std::unique_ptr<VfsDevice> device);
  VfsStatus UnmountDevice(std::string_view mount_path);
  [[nodiscard]] VfsDevice* FindDevice(std::string_view path) const;
  [[nodiscard]] std::shared_ptr<VfsDevice> FindDeviceShared(std::string_view path) const;
  [[nodiscard]] std::vector<VfsDevice*> MountedDevices() const;
  [[nodiscard]] std::vector<std::shared_ptr<VfsDevice>> MountedDevicesShared() const;

  // Symbolic links (e.g., "game:", "d:", "cache:", "content:", "update:").
  bool RegisterSymbolicLink(std::string_view link, std::string_view target);
  bool UnregisterSymbolicLink(std::string_view link);
  [[nodiscard]] std::string ResolveSymbolicLinks(std::string_view path) const;

  // Path resolution & file operations.
  [[nodiscard]] VfsEntry* ResolvePath(std::string_view path) const;
  [[nodiscard]] std::shared_ptr<VfsEntry> ResolvePathShared(std::string_view path) const;
  VfsStatus OpenFile(std::string_view path, VfsFileAccess access,
                     std::unique_ptr<VfsFile>* out_file) const;
  VfsStatus ReadFileAll(std::string_view path, std::vector<std::byte>* out_data) const;
  VfsStatus CreateEntryShared(std::string_view path, VfsAttributes attributes,
                              std::shared_ptr<VfsEntry>* out_entry) const;
  VfsStatus CreateEntry(std::string_view path, VfsAttributes attributes,
                        VfsEntry** out_entry) const;
  VfsStatus DeleteEntry(std::string_view path) const;
  VfsStatus RenameEntry(std::string_view src_path, std::string_view dst_path,
                        bool replace_if_exists) const;

  // Title Update (\Device\Update0 / update:) transparent read-only overlay over \Device\Cdrom0.
  // Later overlays take precedence over earlier overlays, and all active overlays survive SwapDisc.
  VfsStatus MountTitleUpdateOverlay(std::unique_ptr<VfsDevice> tu_device);
  void ClearTitleUpdateOverlays();
  [[nodiscard]] std::size_t TitleUpdateOverlayCount() const noexcept;

  // Multi-Disc Swap: remounts \Device\Cdrom0 and fires registered disc-change callbacks.
  std::uint64_t RegisterDiscChangeCallback(DiscChangeCallback callback);
  bool UnregisterDiscChangeCallback(std::uint64_t token);
  VfsStatus SwapDisc(std::unique_ptr<VfsDevice> new_device);
  AutoMountResult AutoSwapDiscPackage(const std::filesystem::path& path);
  [[nodiscard]] std::uint64_t disc_swap_generation() const noexcept;

  // Auto-detects .iso/.xiso, .zar, STFS/PIRS, GOD/SVOD, or host directory and mounts it.
  AutoMountResult AutoMountPackage(const std::filesystem::path& path,
                                   std::string_view mount_path = kCdromDevicePath,
                                   bool host_dir_read_only = false);

  void DumpMountTable(std::ostream& out) const;

 private:
  struct SymlinkEntry {
    std::string link;    // Normalized lowercase without trailing '\' (e.g. "game:")
    std::string target;  // Normalized NT target path (e.g. "\Device\Cdrom0")
  };

  struct CallbackEntry {
    std::uint64_t token = 0U;
    DiscChangeCallback callback;
  };

  VfsStatus MountDeviceShared(std::shared_ptr<VfsDevice> shared_device);
  VfsStatus SwapDiscShared(const std::shared_ptr<VfsDevice>& shared_new);
  void RebuildOverlayViewsLocked(std::vector<std::shared_ptr<VfsDevice>>* out_stale_devices);
  [[nodiscard]] std::string ResolveSymbolicLinksLocked(std::string_view path) const;
  [[nodiscard]] std::pair<std::shared_ptr<VfsDevice>, std::string> MatchDeviceLocked(
      std::string_view resolved_path, bool require_base_mount = false) const;

  mutable std::shared_mutex mutex_;
  std::vector<std::shared_ptr<VfsDevice>> devices_;
  std::vector<std::shared_ptr<VfsDevice>> tu_overlays_;
  std::shared_ptr<OverlayDevice> cdrom_overlay_view_;
  bool update_overlay_managed_ = false;
  std::vector<SymlinkEntry> symlinks_;
  std::vector<CallbackEntry> disc_callbacks_;
  std::uint64_t next_callback_token_ = 1U;
  std::atomic<std::uint64_t> disc_swap_generation_{0U};

  mutable std::mutex callback_wait_mutex_;
  std::condition_variable callback_wait_cv_;
  std::size_t active_disc_callbacks_ = 0U;
  std::vector<std::thread::id> active_callback_threads_;
};

}  // namespace xello::vfs
