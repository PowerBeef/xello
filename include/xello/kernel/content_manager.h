// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/base/cvar.h"
#include "xello/vfs/virtual_file_system.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace xello::kernel {
class KernelState;
}  // namespace xello::kernel

namespace xello::kernel::xam {

// Registers the global CVar `xam.license_mask` (default -1 = 0xFFFFFFFFU full offline license,
// 0 = trial) idempotently without static-initialization throw risk.
void RegisterXamLicenseMaskCVar();

// Returns the active `xam.license_mask` CVar value cast to a 32-bit Xbox 360 license bitmask.
[[nodiscard]] std::uint32_t QueryLicenseMaskCVar() noexcept;

// ============================================================================
// Xbox 360 Content Types, Storage Devices & Creation Flags
// ============================================================================

inline constexpr std::uint32_t content_type_saved_game = 0x00000001U;
inline constexpr std::uint32_t content_type_marketplace_content = 0x00000002U;
inline constexpr std::uint32_t content_type_publisher = 0x00000003U;
inline constexpr std::uint32_t content_type_profile = 0x00010000U;
inline constexpr std::uint32_t content_type_installer = 0x000B0000U;
inline constexpr std::uint32_t content_type_arcade_title = 0x000D0000U;

inline constexpr std::uint32_t storage_device_id_any = 0x00000000U;
inline constexpr std::uint32_t storage_device_id_hdd = 0x00000001U;
inline constexpr std::uint32_t storage_device_id_mu = 0x00000002U;

inline constexpr std::uint32_t storage_device_type_hdd = 0x00000001U;
inline constexpr std::uint32_t storage_device_type_mu = 0x00000002U;

inline constexpr std::uint32_t content_flag_create_new = 0x00000001U;
inline constexpr std::uint32_t content_flag_create_always = 0x00000002U;
inline constexpr std::uint32_t content_flag_open_existing = 0x00000003U;
inline constexpr std::uint32_t content_flag_open_always = 0x00000004U;
inline constexpr std::uint32_t content_flag_truncate_existing = 0x00000005U;
inline constexpr std::uint32_t content_flag_action_mask = 0x0000000FU;
inline constexpr std::uint32_t content_flag_enum_exclude_common = 0x00001000U;

inline constexpr std::uint32_t content_disposition_new = 0x00000001U;
inline constexpr std::uint32_t content_disposition_existing = 0x00000002U;

inline constexpr std::uint32_t default_offline_license_mask = 0xFFFFFFFFU;
inline constexpr std::size_t content_max_display_name_chars = 128U;
inline constexpr std::size_t content_max_file_name_chars = 42U;
inline constexpr std::size_t content_max_friendly_name_chars = 27U;

// Standard Win32/Xbox error codes returned by XAM content APIs.
inline constexpr std::uint32_t x_error_success = 0x00000000U;
inline constexpr std::uint32_t x_error_file_not_found = 0x00000002U;
inline constexpr std::uint32_t x_error_path_not_found = 0x00000003U;
inline constexpr std::uint32_t x_error_access_denied = 0x00000005U;
inline constexpr std::uint32_t x_error_invalid_handle = 0x00000006U;
inline constexpr std::uint32_t x_error_not_enough_memory = 0x00000008U;
inline constexpr std::uint32_t x_error_no_more_files = 0x00000012U;
inline constexpr std::uint32_t x_error_sharing_violation = 0x00000020U;
inline constexpr std::uint32_t x_error_not_supported = 0x00000032U;
inline constexpr std::uint32_t x_error_file_exists = 0x00000050U;
inline constexpr std::uint32_t x_error_invalid_parameter = 0x00000057U;
inline constexpr std::uint32_t x_error_call_not_implemented = 0x00000078U;
inline constexpr std::uint32_t x_error_insufficient_buffer = 0x0000007AU;
inline constexpr std::uint32_t x_error_already_exists = 0x000000B7U;
inline constexpr std::uint32_t x_error_io_incomplete = 0x000003E4U;
inline constexpr std::uint32_t x_error_io_pending = 0x000003E5U;
inline constexpr std::uint32_t x_error_device_not_connected = 0x0000048FU;
inline constexpr std::uint32_t x_error_not_found = 0x00000490U;
inline constexpr std::uint32_t x_error_cancelled = 0x000004C7U;
inline constexpr std::uint32_t x_error_no_such_user = 0x00000525U;
inline constexpr std::uint32_t x_error_function_failed = 0x0000065BU;

inline constexpr std::string_view content_root_device_path =
    R"(\Device\Harddisk0\Partition1\Content)";
inline constexpr std::string_view sys_assets_device_path = R"(\Device\SysAssets)";

struct ContentPackageInfo {
  std::uint32_t device_id = storage_device_id_hdd;
  std::uint32_t content_type = content_type_saved_game;
  std::uint32_t title_id = 0U;
  std::uint32_t directory_title_id = 0U;
  std::uint32_t stfs_license_bits = 0U;
  std::uint64_t creator_xuid = 0U;
  std::string display_name;
  std::string file_name;
  std::filesystem::path host_path;
  std::shared_ptr<vfs::VfsEntry> vfs_entry;
  bool is_stfs_package = false;
};

struct StorageDeviceInfo {
  std::uint32_t device_id = storage_device_id_hdd;
  std::uint32_t device_type = storage_device_type_hdd;
  std::uint64_t total_bytes = 250ULL * 1024ULL * 1024ULL * 1024ULL;
  std::uint64_t free_bytes = 200ULL * 1024ULL * 1024ULL * 1024ULL;
  std::string friendly_name = "Hard Drive";
};

struct OptionalSystemAssetsResult {
  bool mounted = false;
  bool has_latin_font = false;
  std::size_t mounted_pirs_packs = 0U;
  std::vector<std::string> mounted_pack_names;
};

// Mounts optional read-only user-supplied retail system assets (e.g., XenonSCLatin.xtt font,
// FFFE07DF* PIRS packs) under `sysassets:` (\Device\SysAssets) ONLY when explicitly passed by
// the user. Core HLE never requires any proprietary firmware or system assets.
[[nodiscard]] OptionalSystemAssetsResult MountOptionalSystemAssets(
    vfs::VirtualFileSystem& vfs, const std::filesystem::path& system_update_dir);

// Manages save-game roots (\Device\Harddisk0\Partition1\Content\), per-package VFS mounting
// (HostPathDevice for saves, StfsContainerDevice for read-only DLC/TU/XBLA packs), read-only
// DLC directory discovery, multi-disc swap notifications, and configurable offline license mask.
class ContentManager {
 public:
  ContentManager(KernelState* kernel_state, vfs::VirtualFileSystem* vfs,
                 std::filesystem::path content_root = {});
  ~ContentManager();

  ContentManager(const ContentManager&) = delete;
  ContentManager& operator=(const ContentManager&) = delete;
  ContentManager(ContentManager&&) = delete;
  ContentManager& operator=(ContentManager&&) = delete;

  // Unmounts open content packages and unregisters VFS disc-swap callback cleanly.
  void Shutdown();

  // Configures and mounts the local save-game root directory on
  // \Device\Harddisk0\Partition1\Content.
  bool SetContentRoot(std::filesystem::path content_root);
  [[nodiscard]] std::filesystem::path content_root() const;

  // Recursively scans a read-only host directory (e.g. ./games/dlc/) for STFS DLC / TU / XBLA
  // packages (including nested <TitleID>/<ContentType>/<STFS> layouts) without modifying any files.
  // Returns the number of newly discovered STFS packages.
  std::size_t RegisterDlcSearchDirectory(const std::filesystem::path& search_dir);

  // Scans the mounted read-only disc device (\Device\Cdrom0\Content\...) for embedded STFS
  // packages (00000002/ DLC, 000B0000/ Title Updates, 00000000/, 00007000/, 000D0000/) zero-copy
  // via VfsEntry without touching host disk. Preserves discovery across @0x0257 PIRS relaunches
  // even when game:/d: are rebound to \Device\ContentLaunchN. Returns total disc STFS packs found.
  std::size_t ScanDiscEmbeddedContent() const;

  // Returns total deduplicated STFS DLC / TU / XBLA packages discovered across both registered
  // host DLC directories and mounted VFS disc-embedded Content/ directories.
  [[nodiscard]] std::size_t DiscoveredDlcCount() const noexcept;
  [[nodiscard]] std::vector<ContentPackageInfo> GetDiscoveredDlcPackages(
      std::uint32_t title_id = 0U) const;
  [[nodiscard]] bool HasDiscoveredDlcPackage(std::uint32_t title_id, std::uint32_t content_type,
                                             std::string_view file_name) const;

  // Scans <content_root>/0000000000000000/<TITLE_ID_HEX>/000B0000/ (both STFS CON/LIVE/PIRS
  // packages with content_type == 0x000B0000 and extracted host directories, plus matching
  // registered DLC search packages) and mounts them onto `vfs_` as Title Update overlays + update:.
  // Returns the number of mounted Title Update overlay layers.
  std::size_t MountInstalledTitleUpdates(std::uint32_t title_id);

  // Subscribes to VirtualFileSystem::SwapDisc so disc swaps broadcast XNotify storage/disc events.
  void AttachDiscSwapNotifications(vfs::VirtualFileSystem* vfs);
  void DetachDiscSwapNotifications();
  void NotifyDiscSwapped(std::uint64_t generation);
  [[nodiscard]] std::uint64_t disc_swap_notifications_sent() const noexcept {
    return disc_swap_notifications_sent_.load(std::memory_order_acquire);
  }

  // Offline license mask (defaults to `xam.license_mask` CVar = -1 / 0xFFFFFFFF full license).
  void SetLicenseMask(std::uint32_t mask) noexcept {
    license_mask_.store(mask, std::memory_order_release);
    has_explicit_license_override_.store(true, std::memory_order_release);
  }
  void ResetLicenseMaskToCVar() noexcept {
    has_explicit_license_override_.store(false, std::memory_order_release);
  }
  [[nodiscard]] std::uint32_t license_mask() const noexcept {
    if (has_explicit_license_override_.load(std::memory_order_acquire)) {
      return license_mask_.load(std::memory_order_acquire);
    }
    return QueryLicenseMaskCVar();
  }

  // Content lifecycle operations (returning Win32/Xbox X_ERROR_* codes).
  [[nodiscard]] std::uint32_t CreateContent(std::uint32_t user_index, std::uint64_t user_xuid,
                                            std::uint32_t title_id, std::string_view root_name,
                                            const ContentPackageInfo& info, std::uint32_t flags,
                                            std::uint32_t* out_disposition);

  [[nodiscard]] std::uint32_t OpenContent(std::uint32_t user_index, std::uint64_t user_xuid,
                                          std::uint32_t title_id, std::string_view root_name,
                                          const ContentPackageInfo& info,
                                          std::uint32_t flags = content_flag_open_existing,
                                          std::uint32_t* out_disposition = nullptr);

  // Mounts an existing read-only STFS content package directly from a VFS path (XamContentOpenFile
  // @0x0269), returning x_error_file_not_found when the target path does not exist or is invalid.
  [[nodiscard]] std::uint32_t OpenContentFile(std::uint32_t user_index, std::string_view root_name,
                                              std::string_view vfs_file_path, std::uint32_t flags,
                                              std::uint32_t* out_disposition = nullptr);

  [[nodiscard]] std::uint32_t CloseContent(std::string_view root_name);
  [[nodiscard]] std::uint32_t FlushContent(std::string_view root_name);
  [[nodiscard]] std::uint32_t DeleteContent(std::uint64_t user_xuid, std::uint32_t title_id,
                                            const ContentPackageInfo& info);

  [[nodiscard]] std::uint32_t GetCreator(std::uint64_t user_xuid, std::uint32_t title_id,
                                         const ContentPackageInfo& info, bool* out_is_user_creator,
                                         std::uint64_t* out_creator_xuid) const;

  [[nodiscard]] std::uint32_t SetThumbnail(std::uint64_t user_xuid, std::uint32_t title_id,
                                           const ContentPackageInfo& info,
                                           std::span<const std::uint8_t> thumbnail_bytes);

  [[nodiscard]] std::uint32_t GetThumbnail(std::uint64_t user_xuid, std::uint32_t title_id,
                                           const ContentPackageInfo& info,
                                           std::vector<std::uint8_t>* out_thumbnail) const;

  [[nodiscard]] std::vector<ContentPackageInfo> ListContent(std::uint64_t user_xuid,
                                                            std::uint32_t title_id,
                                                            std::uint32_t content_type,
                                                            std::uint32_t device_id,
                                                            bool include_common = true) const;

  [[nodiscard]] std::vector<ContentPackageInfo> EnumerateContent(
      std::uint64_t user_xuid, std::uint32_t title_id, std::uint32_t content_type = 0U,
      std::uint32_t device_id = storage_device_id_any, bool include_common = true) const;

  [[nodiscard]] bool IsPackageOpen(std::string_view root_name) const;
  [[nodiscard]] std::size_t OpenPackageCount() const noexcept;

  [[nodiscard]] std::optional<StorageDeviceInfo> GetDeviceInfo(std::uint32_t device_id) const;

 private:
  struct DiscCallbackState {
    std::atomic<ContentManager*> owner{nullptr};
  };

  struct OpenPackage {
    std::string normalized_root;
    std::string symlink_name;
    std::string device_mount_path;
    ContentPackageInfo info;
    std::uint32_t user_index = 0U;
    bool read_only = false;
    bool mounting = false;
  };

  [[nodiscard]] static std::string NormalizeRootName(std::string_view root_name);
  [[nodiscard]] static std::string FormatHex32(std::uint32_t value);
  [[nodiscard]] static std::string FormatHex64(std::uint64_t value);
  [[nodiscard]] static std::optional<ContentPackageInfo> ProbeStfsPackageHeaderFromBytes(
      std::span<const std::uint8_t> bytes, std::string_view raw_file_name,
      std::uint32_t inferred_title_id, std::uint32_t inferred_content_type);
  [[nodiscard]] static std::optional<ContentPackageInfo> ProbeStfsPackageHeader(
      const std::filesystem::path& file_path);
  [[nodiscard]] static std::optional<ContentPackageInfo> ProbeStfsPackageHeader(
      const std::shared_ptr<vfs::VfsEntry>& entry, std::uint32_t inferred_title_id,
      std::uint32_t inferred_content_type);
  void RefreshDiscContentPackages() const;

  [[nodiscard]] std::filesystem::path SavePackagePathLocked(std::uint64_t xuid,
                                                            std::uint32_t title_id,
                                                            std::uint32_t content_type,
                                                            std::string_view file_name) const;
  [[nodiscard]] std::filesystem::path MetadataSidecarPathLocked(std::uint64_t xuid,
                                                                std::uint32_t title_id,
                                                                std::uint32_t content_type,
                                                                std::string_view file_name) const;
  [[nodiscard]] std::filesystem::path ThumbnailSidecarPathLocked(std::uint64_t xuid,
                                                                 std::uint32_t title_id,
                                                                 std::uint32_t content_type,
                                                                 std::string_view file_name) const;
  void WriteMetadataSidecarLocked(std::uint64_t xuid, std::uint32_t title_id,
                                  const ContentPackageInfo& info) const;
  [[nodiscard]] bool ReadMetadataSidecarLocked(std::uint64_t xuid, std::uint32_t title_id,
                                               std::uint32_t content_type,
                                               std::string_view file_name,
                                               std::string* out_display_name,
                                               std::uint64_t* out_creator_xuid) const;

  [[nodiscard]] const ContentPackageInfo* FindDiscoveredDlcLocked(std::uint32_t title_id,
                                                                  std::uint32_t content_type,
                                                                  std::string_view file_name) const;

  KernelState* kernel_state_ = nullptr;
  vfs::VirtualFileSystem* vfs_ = nullptr;
  mutable std::mutex disc_callback_attach_mutex_;
  vfs::VirtualFileSystem* disc_callback_vfs_ = nullptr;
  std::uint64_t disc_callback_token_ = 0U;
  std::shared_ptr<DiscCallbackState> disc_callback_state_;
  std::atomic<std::uint64_t> disc_swap_notifications_sent_{0U};
  std::atomic<std::uint32_t> license_mask_{default_offline_license_mask};
  std::atomic<bool> has_explicit_license_override_{false};

  mutable std::mutex mutex_;
  bool shut_down_ = false;
  std::filesystem::path content_root_;
  bool content_root_mounted_ = false;
  bool cache_root_mounted_ = false;
  bool scratch_root_mounted_ = false;
  std::size_t mounted_tu_overlays_ = 0U;
  std::unordered_map<std::string, OpenPackage> open_packages_;
  std::vector<ContentPackageInfo> dlc_packages_;
  mutable bool disc_content_scanned_ = false;
  mutable std::uint64_t disc_content_generation_ = 0U;
  mutable std::weak_ptr<vfs::VfsDevice> disc_content_device_;
  mutable std::vector<ContentPackageInfo> disc_content_packages_;
};

}  // namespace xello::kernel::xam
