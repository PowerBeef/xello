// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/content_manager.h"

#include "xello/base/endian.h"
#include "xello/base/logging.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xam.h"
#include "xello/kernel/xfile.h"
#include "xello/kernel/xnotify_listener.h"
#include "xello/vfs/host_path_device.h"
#include "xello/vfs/stfs_container_device.h"

#include "xam_internal.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <span>
#include <sstream>
#include <unordered_set>
#include <utility>

namespace xello::kernel::xam {

void RegisterXamLicenseMaskCVar() {
  (void)base::CVarRegistry::Instance().Register<std::int64_t>(
      "xam", "license_mask", -1LL,
      "Xbox 360 XAM content license mask (-1 = 0xFFFFFFFF full license, 0 = trial).");
}

std::uint32_t QueryLicenseMaskCVar() noexcept {
  try {
    auto& reg = base::CVarRegistry::Instance();
    if (!reg.Find("xam.license_mask").has_value()) {
      RegisterXamLicenseMaskCVar();
    }
    if (const auto val = reg.Get<std::int64_t>("xam.license_mask"); val.has_value()) {
      return static_cast<std::uint32_t>(*val);
    }
  } catch (...) {
    return 0xFFFFFFFFU;
  }
  return 0xFFFFFFFFU;
}

namespace {

constexpr std::uint32_t stfs_magic_con = 0x434F4E20U;
constexpr std::uint32_t stfs_magic_live = 0x4C495645U;
constexpr std::uint32_t stfs_magic_pirs = 0x50495253U;
constexpr std::size_t stfs_license_entries_offset = 0x22CU;
constexpr std::size_t stfs_license_entry_count = 16U;
constexpr std::size_t stfs_license_entry_bytes = 16U;
constexpr std::size_t stfs_probe_bytes = 0x520U;
constexpr std::size_t stfs_content_type_offset = 0x344U;
constexpr std::size_t stfs_title_id_offset = 0x360U;
constexpr std::size_t stfs_display_name_offset = 0x411U;
constexpr std::size_t stfs_display_name_units = content_max_display_name_chars;
constexpr int dlc_max_scan_depth = 6;

[[nodiscard]] constexpr bool MatchesPackageTitleId(const ContentPackageInfo& pkg,
                                                   std::uint32_t title_id) noexcept {
  return title_id == 0U || pkg.title_id == 0U || pkg.title_id == title_id ||
         (pkg.directory_title_id != 0U && pkg.directory_title_id == title_id);
}

[[nodiscard]] bool EqualsIgnoreCaseAscii(std::string_view lhs, std::string_view rhs) noexcept {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (std::size_t i = 0U; i < lhs.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(lhs[i])) !=
        std::tolower(static_cast<unsigned char>(rhs[i]))) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool StartsWithIgnoreCaseAscii(std::string_view text,
                                             std::string_view prefix) noexcept {
  if (text.size() < prefix.size()) {
    return false;
  }
  for (std::size_t i = 0U; i < prefix.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(text[i])) !=
        std::tolower(static_cast<unsigned char>(prefix[i]))) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] std::optional<std::uint32_t> ParseHex32Exact(std::string_view text) noexcept {
  if (text.size() != 8U) {
    return std::nullopt;
  }
  std::uint32_t val = 0U;
  for (const char ch : text) {
    val <<= 4U;
    if (ch >= '0' && ch <= '9') {
      val |= static_cast<std::uint32_t>(ch - '0');
    } else if (ch >= 'a' && ch <= 'f') {
      val |= static_cast<std::uint32_t>(ch - 'a' + 10);
    } else if (ch >= 'A' && ch <= 'F') {
      val |= static_cast<std::uint32_t>(ch - 'A' + 10);
    } else {
      return std::nullopt;
    }
  }
  return val;
}

[[nodiscard]] std::string SanitizeFilenameComponent(std::string_view raw) {
  if (raw.empty() || raw == "." || raw == "..") {
    return {};
  }
  std::string out;
  out.reserve(std::min(raw.size(), content_max_file_name_chars));
  for (const char ch : raw) {
    if (out.size() >= content_max_file_name_chars) {
      break;
    }
    if (ch == '/' || ch == '\\' || ch == ':' || ch == '\0') {
      continue;
    }
    out.push_back(ch);
  }
  if (out.empty() || out == "." || out == "..") {
    return {};
  }
  return out;
}

[[nodiscard]] std::filesystem::path ResolveCaseInsensitiveSubdir(
    const std::filesystem::path& parent, std::string_view expected_name) {
  if (parent.empty() || expected_name.empty()) {
    return {};
  }
  std::error_code ec;
  std::filesystem::path exact = parent / std::string(expected_name);
  const std::filesystem::file_status exact_st = std::filesystem::symlink_status(exact, ec);
  if (!ec && exact_st.type() == std::filesystem::file_type::directory) {
    return exact;
  }

  ec.clear();
  if (!std::filesystem::is_directory(parent, ec)) {
    return {};
  }
  for (const auto& entry : std::filesystem::directory_iterator(
           parent, std::filesystem::directory_options::skip_permission_denied, ec)) {
    if (ec) {
      break;
    }
    std::error_code sym_ec;
    const std::filesystem::file_status st = entry.symlink_status(sym_ec);
    if (sym_ec || st.type() != std::filesystem::file_type::directory) {
      continue;
    }
    if (EqualsIgnoreCaseAscii(entry.path().filename().string(), expected_name)) {
      return entry.path();
    }
  }
  return {};
}

[[nodiscard]] std::filesystem::path ResolveExistingChildCaseInsensitive(
    const std::filesystem::path& parent, std::string_view expected_name, bool* out_is_symlink) {
  if (out_is_symlink != nullptr) {
    *out_is_symlink = false;
  }
  if (parent.empty() || expected_name.empty()) {
    return {};
  }
  std::error_code ec;
  std::filesystem::path exact = parent / std::string(expected_name);
  const std::filesystem::file_status exact_st = std::filesystem::symlink_status(exact, ec);
  if (exact_st.type() == std::filesystem::file_type::symlink) {
    if (out_is_symlink != nullptr) {
      *out_is_symlink = true;
    }
    return exact;
  }
  if (!ec && std::filesystem::exists(exact_st)) {
    return exact;
  }

  ec.clear();
  if (!std::filesystem::is_directory(parent, ec)) {
    return {};
  }
  for (const auto& entry : std::filesystem::directory_iterator(
           parent, std::filesystem::directory_options::skip_permission_denied, ec)) {
    if (ec) {
      break;
    }
    if (!EqualsIgnoreCaseAscii(entry.path().filename().string(), expected_name)) {
      continue;
    }
    std::error_code sym_ec;
    const std::filesystem::file_status st = entry.symlink_status(sym_ec);
    if (st.type() == std::filesystem::file_type::symlink) {
      if (out_is_symlink != nullptr) {
        *out_is_symlink = true;
      }
      return entry.path();
    }
    if (!sym_ec && std::filesystem::exists(st)) {
      return entry.path();
    }
  }
  return {};
}

void FsyncDirectoryTreeBestEffort(const std::filesystem::path& root_dir, int max_depth = 16) {
  if (root_dir.empty()) {
    return;
  }
  (void)vfs::FsyncHostDirectory(root_dir);
  std::error_code ec;
  std::filesystem::recursive_directory_iterator it(
      root_dir, std::filesystem::directory_options::skip_permission_denied, ec);
  const std::filesystem::recursive_directory_iterator end;
  while (!ec && it != end) {
    std::error_code sym_ec;
    const std::filesystem::file_status st = it->symlink_status(sym_ec);
    if (sym_ec || st.type() == std::filesystem::file_type::symlink) {
      it.disable_recursion_pending();
      it.increment(ec);
      continue;
    }
    if (st.type() == std::filesystem::file_type::directory) {
      if (it.depth() >= max_depth) {
        it.disable_recursion_pending();
      }
      (void)vfs::FsyncHostDirectory(it->path());
    }
    it.increment(ec);
  }
}

[[nodiscard]] bool CommitOpenPackageXFiles(KernelState* kernel_state, vfs::VirtualFileSystem* vfs,
                                           std::string_view device_mount_path) {
  if (kernel_state == nullptr || vfs == nullptr || device_mount_path.empty()) {
    return true;
  }
  const std::shared_ptr<vfs::VfsDevice> pkg_dev = vfs->FindDeviceShared(device_mount_path);
  if (pkg_dev == nullptr) {
    return true;
  }
  bool all_ok = true;
  const std::vector<ObjectRef<XFile>> open_files =
      kernel_state->object_table().GetObjectsByType<XFile>();
  for (const ObjectRef<XFile>& xf : open_files) {
    if (xf && xf->is_open() && xf->entry() != nullptr && xf->entry()->device() == pkg_dev.get()) {
      if (xf->CommitAtomic() != x_status_success) {
        all_ok = false;
      }
    }
  }
  return all_ok;
}

void TrimTrailingCarriageReturn(std::string* line) noexcept {
  if (line != nullptr && !line->empty() && line->back() == '\r') {
    line->pop_back();
  }
}

}  // namespace

// ============================================================================
// Optional Read-Only System Assets Mounting
// ============================================================================

OptionalSystemAssetsResult MountOptionalSystemAssets(
    vfs::VirtualFileSystem& vfs, const std::filesystem::path& system_update_dir) {
  OptionalSystemAssetsResult result{};
  if (system_update_dir.empty()) {
    return result;
  }

  std::error_code ec;
  if (!std::filesystem::exists(system_update_dir, ec) ||
      !std::filesystem::is_directory(system_update_dir, ec)) {
    return result;
  }

  // Mount the optional user-supplied directory strictly READ-ONLY under \Device\SysAssets.
  auto host_dev = std::make_unique<vfs::HostPathDevice>(sys_assets_device_path, system_update_dir,
                                                        /*read_only=*/true);
  if (vfs.MountDevice(sys_assets_device_path, std::move(host_dev)) != vfs::VfsStatus::kSuccess) {
    return result;
  }
  (void)vfs.RegisterSymbolicLink("sysassets:", sys_assets_device_path);
  result.mounted = true;

  std::vector<std::filesystem::path> pirs_candidates;
  for (const auto& entry : std::filesystem::directory_iterator(
           system_update_dir, std::filesystem::directory_options::skip_permission_denied, ec)) {
    if (ec) {
      break;
    }
    if (!entry.is_regular_file(ec)) {
      continue;
    }
    const std::string fname = entry.path().filename().string();
    if (EqualsIgnoreCaseAscii(fname, "XenonSCLatin.xtt")) {
      result.has_latin_font = true;
    } else if (StartsWithIgnoreCaseAscii(fname, "FFFE07DF")) {
      pirs_candidates.push_back(entry.path());
    }
  }

  std::ranges::sort(pirs_candidates);
  for (const auto& pack_path : pirs_candidates) {
    if (vfs::DetectPackageFormat(pack_path) != vfs::PackageFormat::kStfs) {
      continue;
    }
    const std::string pack_name = pack_path.filename().string();
    const std::string mount_path = std::string(sys_assets_device_path) + "\\" + pack_name;
    auto stfs_dev = std::make_unique<vfs::StfsContainerDevice>(mount_path, pack_path);
    if (vfs.MountDevice(mount_path, std::move(stfs_dev)) == vfs::VfsStatus::kSuccess) {
      ++result.mounted_pirs_packs;
      result.mounted_pack_names.push_back(pack_name);
    }
  }

  XELLO_LOG_INFO(base::LogCategory::kKernel,
                 "Mounted optional read-only system assets at sysassets: (font={}, pirs_packs={})",
                 result.has_latin_font, result.mounted_pirs_packs);
  return result;
}

// ============================================================================
// ContentManager
// ============================================================================

ContentManager::ContentManager(KernelState* kernel_state, vfs::VirtualFileSystem* vfs,
                               std::filesystem::path content_root)
    : kernel_state_(kernel_state), vfs_(vfs) {
  RegisterXamLicenseMaskCVar();
  if (!content_root.empty()) {
    (void)SetContentRoot(std::move(content_root));
  }
  if (vfs_ != nullptr) {
    AttachDiscSwapNotifications(vfs_);
  }
}

ContentManager::~ContentManager() {
  try {
    Shutdown();
  } catch (...) {
    std::fputs("ContentManager::~ContentManager caught unexpected exception during Shutdown()\n",
               stderr);
  }
}

void ContentManager::Shutdown() {
  DetachDiscSwapNotifications();

  std::unordered_map<std::string, OpenPackage> to_close;
  std::vector<ContentPackageInfo> stale_disc_packages;
  bool unmount_root = false;
  bool unmount_cache = false;
  bool unmount_scratch = false;
  bool clear_tu_overlays = false;
  {
    std::scoped_lock lock(mutex_);
    shut_down_ = true;
    to_close = std::move(open_packages_);
    open_packages_.clear();
    stale_disc_packages = std::move(disc_content_packages_);
    disc_content_packages_.clear();
    disc_content_device_.reset();
    disc_content_scanned_ = false;
    unmount_root = content_root_mounted_;
    content_root_mounted_ = false;
    unmount_cache = cache_root_mounted_;
    cache_root_mounted_ = false;
    unmount_scratch = scratch_root_mounted_;
    scratch_root_mounted_ = false;
    clear_tu_overlays = mounted_tu_overlays_ > 0U;
    mounted_tu_overlays_ = 0U;
  }
  stale_disc_packages.clear();

  for (const auto& [key, pkg] : to_close) {
    (void)key;
    if (pkg.mounting) {
      continue;
    }
    if (!pkg.read_only) {
      (void)CommitOpenPackageXFiles(kernel_state_, vfs_, pkg.device_mount_path);
      if (!pkg.info.host_path.empty()) {
        FsyncDirectoryTreeBestEffort(pkg.info.host_path);
      }
    }
    if (vfs_ != nullptr) {
      (void)vfs_->UnregisterSymbolicLink(pkg.symlink_name);
      (void)vfs_->UnmountDevice(pkg.device_mount_path);
    }
  }

  if (vfs_ != nullptr) {
    if (clear_tu_overlays) {
      vfs_->ClearTitleUpdateOverlays();
    }
    if (unmount_root) {
      (void)vfs_->UnmountDevice(content_root_device_path);
    }
    if (unmount_cache) {
      (void)vfs_->UnmountDevice(vfs::kCacheDevicePath);
    }
    if (unmount_scratch) {
      (void)vfs_->UnmountDevice(vfs::kScratchDevicePath);
    }
  }
}

std::string ContentManager::NormalizeRootName(std::string_view root_name) {
  while (!root_name.empty() && (root_name.front() == '\\' || root_name.front() == '/')) {
    root_name.remove_prefix(1U);
  }
  while (!root_name.empty() &&
         (root_name.back() == ':' || root_name.back() == '\\' || root_name.back() == '/')) {
    root_name.remove_suffix(1U);
  }
  if (root_name.empty() || root_name == "." || root_name == "..") {
    return {};
  }
  std::string out;
  out.reserve(root_name.size());
  for (const unsigned char ch : root_name) {
    if (ch == '/' || ch == '\\' || ch == ':' || ch == '\0') {
      return {};
    }
    out.push_back(static_cast<char>(std::tolower(ch)));
  }
  if (out.empty() || out == "." || out == "..") {
    return {};
  }
  return out;
}

std::string ContentManager::FormatHex32(std::uint32_t value) {
  std::ostringstream oss;
  oss << std::uppercase << std::hex << std::setw(8) << std::setfill('0') << value;
  return oss.str();
}

std::string ContentManager::FormatHex64(std::uint64_t value) {
  std::ostringstream oss;
  oss << std::uppercase << std::hex << std::setw(16) << std::setfill('0') << value;
  return oss.str();
}

bool ContentManager::SetContentRoot(std::filesystem::path content_root) {
  if (content_root.empty()) {
    return false;
  }

  std::error_code ec;
  std::filesystem::create_directories(content_root, ec);
  if (ec) {
    XELLO_LOG_ERROR(base::LogCategory::kKernel, "Failed to create content_root '{}': {}",
                    content_root.string(), ec.message());
    return false;
  }

  {
    std::scoped_lock lock(mutex_);
    content_root_ = std::move(content_root);
  }

  if (vfs_ != nullptr) {
    const std::filesystem::path root_copy = this->content_root();
    auto host_dev = std::make_unique<vfs::HostPathDevice>(
        content_root_device_path, root_copy, /*read_only=*/false, /*atomic_writes=*/true);
    if (vfs_->MountDevice(content_root_device_path, std::move(host_dev)) !=
        vfs::VfsStatus::kSuccess) {
      return false;
    }
    (void)vfs_->RegisterSymbolicLink("content:", content_root_device_path);

    // Mount dedicated writable cache: (\Device\Harddisk0\Cache0) and scratch:
    // (\Device\Harddisk0\SystemAuxPartition) subdirectories under content_root (never games/).
    const std::filesystem::path cache_dir = root_copy / "cache";
    const std::filesystem::path scratch_dir = root_copy / "scratch";
    std::error_code dir_ec;
    std::filesystem::create_directories(cache_dir, dir_ec);
    bool cache_ok = false;
    if (!dir_ec) {
      auto cache_dev = std::make_unique<vfs::HostPathDevice>(
          vfs::kCacheDevicePath, cache_dir, /*read_only=*/false, /*atomic_writes=*/false);
      cache_ok = (vfs_->MountDevice(vfs::kCacheDevicePath, std::move(cache_dev)) ==
                  vfs::VfsStatus::kSuccess);
      (void)vfs_->RegisterSymbolicLink("cache:", vfs::kCacheDevicePath);
      (void)vfs_->RegisterSymbolicLink("cache0:", vfs::kCacheDevicePath);
    }

    dir_ec.clear();
    std::filesystem::create_directories(scratch_dir, dir_ec);
    bool scratch_ok = false;
    if (!dir_ec) {
      auto scratch_dev = std::make_unique<vfs::HostPathDevice>(
          vfs::kScratchDevicePath, scratch_dir, /*read_only=*/false, /*atomic_writes=*/false);
      scratch_ok = (vfs_->MountDevice(vfs::kScratchDevicePath, std::move(scratch_dev)) ==
                    vfs::VfsStatus::kSuccess);
      (void)vfs_->RegisterSymbolicLink("scratch:", vfs::kScratchDevicePath);
      (void)vfs_->RegisterSymbolicLink("aux:", vfs::kScratchDevicePath);
    }

    std::scoped_lock lock(mutex_);
    content_root_mounted_ = true;
    cache_root_mounted_ = cache_ok;
    scratch_root_mounted_ = scratch_ok;
  }
  return true;
}

std::filesystem::path ContentManager::content_root() const {
  std::scoped_lock lock(mutex_);
  return content_root_;
}

std::optional<ContentPackageInfo> ContentManager::ProbeStfsPackageHeaderFromBytes(
    std::span<const std::uint8_t> bytes, std::string_view raw_file_name,
    std::uint32_t inferred_title_id, std::uint32_t inferred_content_type) {
  if (bytes.size() < stfs_display_name_offset + 2U || bytes.size() < 0x3ADU) {
    return std::nullopt;
  }

  const auto magic = base::LoadBigEndian<std::uint32_t>(bytes.data());
  if (magic != stfs_magic_con && magic != stfs_magic_live && magic != stfs_magic_pirs) {
    return std::nullopt;
  }

  // Distinguish STFS (volume_type == 0 at 0x3A9, descriptor_size == 0x24 at 0x379) from SVOD.
  const auto volume_type = base::LoadBigEndian<std::uint32_t>(bytes.data() + 0x3A9U);
  if (volume_type != 0U || bytes[0x379U] != 0x24U) {
    return std::nullopt;
  }

  ContentPackageInfo info{};
  info.device_id = storage_device_id_hdd;
  info.content_type = base::LoadBigEndian<std::uint32_t>(bytes.data() + stfs_content_type_offset);
  info.title_id = base::LoadBigEndian<std::uint32_t>(bytes.data() + stfs_title_id_offset);
  info.directory_title_id = inferred_title_id;
  info.file_name = SanitizeFilenameComponent(raw_file_name);
  if (info.file_name.empty()) {
    return std::nullopt;
  }
  info.is_stfs_package = true;

  // Parse STFS license entries (16 x 16 bytes at 0x22C: uint64 id, uint32 bits, uint32 flags).
  std::uint32_t license_bits = 0U;
  for (std::size_t i = 0U; i < stfs_license_entry_count; ++i) {
    const std::size_t entry_off = stfs_license_entries_offset + (i * stfs_license_entry_bytes);
    const auto lic_id = base::LoadBigEndian<std::uint64_t>(bytes.data() + entry_off);
    const auto lic_bits = base::LoadBigEndian<std::uint32_t>(bytes.data() + entry_off + 8U);
    if (lic_id != 0ULL || lic_bits != 0U) {
      license_bits |= lic_bits;
    }
  }
  info.stfs_license_bits = license_bits;

  // Decode UTF-16BE display name at offset 0x411 (up to 128 code units in probe window).
  const std::size_t avail_units = std::min<std::size_t>(
      stfs_display_name_units, (bytes.size() - stfs_display_name_offset) / 2U);
  std::array<base::be<std::uint16_t>, stfs_display_name_units> units{};
  for (std::size_t i = 0U; i < avail_units; ++i) {
    units[i] =
        base::LoadBigEndian<std::uint16_t>(bytes.data() + stfs_display_name_offset + (i * 2U));
  }
  info.display_name = detail::DecodeUtf16BeBuffer(units.data(), avail_units);
  if (info.display_name.empty()) {
    info.display_name = info.file_name;
  }

  if (info.content_type == 0U && inferred_content_type != 0U) {
    info.content_type = inferred_content_type;
  }
  if (info.title_id == 0U && inferred_title_id != 0U) {
    info.title_id = inferred_title_id;
  }
  if (info.content_type == 0U) {
    info.content_type = content_type_marketplace_content;
  }

  return info;
}

std::optional<ContentPackageInfo> ContentManager::ProbeStfsPackageHeader(
    const std::filesystem::path& file_path) {
  std::error_code ec;
  const std::uint64_t file_size = std::filesystem::file_size(file_path, ec);
  if (ec || file_size < stfs_display_name_offset + 2U) {
    return std::nullopt;
  }

  std::ifstream is(file_path, std::ios::binary);
  if (!is) {
    return std::nullopt;
  }

  const std::size_t to_read =
      static_cast<std::size_t>(std::min<std::uint64_t>(file_size, stfs_probe_bytes));
  std::array<std::uint8_t, stfs_probe_bytes> buf{};
  if (!is.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(to_read))) {
    return std::nullopt;
  }

  // Infer missing title_id / content_type from Xbox 360 directory layout <TitleID>/<Type>/<File>.
  std::uint32_t inferred_type = 0U;
  std::uint32_t inferred_tid = 0U;
  const std::filesystem::path parent_type = file_path.parent_path();
  const std::filesystem::path parent_title = parent_type.parent_path();
  if (!parent_type.empty()) {
    if (const auto parsed_type = ParseHex32Exact(parent_type.filename().string());
        parsed_type.has_value()) {
      inferred_type = *parsed_type;
    }
  }
  if (!parent_title.empty()) {
    if (const auto parsed_tid = ParseHex32Exact(parent_title.filename().string());
        parsed_tid.has_value()) {
      inferred_tid = *parsed_tid;
    }
  }

  auto info =
      ProbeStfsPackageHeaderFromBytes(std::span<const std::uint8_t>(buf.data(), to_read),
                                      file_path.filename().string(), inferred_tid, inferred_type);
  if (info.has_value()) {
    info->host_path = file_path;
  }
  return info;
}

std::optional<ContentPackageInfo> ContentManager::ProbeStfsPackageHeader(
    const std::shared_ptr<vfs::VfsEntry>& entry, std::uint32_t inferred_title_id,
    std::uint32_t inferred_content_type) {
  if (!entry || entry->is_directory() || entry->size() < stfs_display_name_offset + 2U) {
    return std::nullopt;
  }

  std::unique_ptr<vfs::VfsFile> file;
  if (entry->Open(vfs::VfsFileAccess::kReadOnly, &file) != vfs::VfsStatus::kSuccess ||
      file == nullptr) {
    return std::nullopt;
  }

  const std::size_t to_read =
      static_cast<std::size_t>(std::min<std::uint64_t>(entry->size(), stfs_probe_bytes));
  std::array<std::uint8_t, stfs_probe_bytes> buf{};
  std::size_t bytes_read = 0U;
  const vfs::VfsStatus status =
      file->ReadSync(std::as_writable_bytes(std::span(buf.data(), to_read)), 0ULL, &bytes_read);
  file->Close();
  if (status != vfs::VfsStatus::kSuccess || bytes_read < stfs_display_name_offset + 2U) {
    return std::nullopt;
  }

  auto info =
      ProbeStfsPackageHeaderFromBytes(std::span<const std::uint8_t>(buf.data(), bytes_read),
                                      entry->name(), inferred_title_id, inferred_content_type);
  if (info.has_value()) {
    info->vfs_entry = entry;
  }
  return info;
}

void ContentManager::RefreshDiscContentPackages() const {
  if (vfs_ == nullptr) {
    return;
  }

  std::shared_ptr<vfs::VfsDevice> cdrom = vfs_->FindDeviceShared(vfs::kCdromDevicePath);
  if (!cdrom) {
    const std::string disc_target = vfs_->ResolveSymbolicLinks("disc:");
    if (!disc_target.empty() && disc_target[0] == '\\') {
      cdrom = vfs_->FindDeviceShared(disc_target);
    }
  }
  if (!cdrom) {
    // Extracted compilation/DLC disc folders may be mounted directly at `game:` without Cdrom0.
    const std::string game_target = vfs_->ResolveSymbolicLinks("game:");
    if (!game_target.empty() && game_target[0] == '\\') {
      cdrom = vfs_->FindDeviceShared(game_target);
    }
  }
  const std::uint64_t gen = vfs_->disc_swap_generation();
  {
    std::scoped_lock lock(mutex_);
    if (shut_down_) {
      return;
    }
    if (!cdrom) {
      disc_content_packages_.clear();
      disc_content_device_.reset();
      disc_content_scanned_ = false;
      return;
    }
    if (disc_content_scanned_ && disc_content_generation_ == gen &&
        disc_content_device_.lock().get() == cdrom.get()) {
      return;
    }
  }

  // Probe read-only disc Content\<XUID>\<TitleID>\<ContentType>\<STFS> packages outside mutex_.
  std::vector<ContentPackageInfo> discovered;
  if (const std::shared_ptr<vfs::VfsEntry> root = cdrom->root_entry_shared(); root != nullptr) {
    if (const std::shared_ptr<vfs::VfsEntry> content_dir = root->GetChildShared("Content");
        content_dir != nullptr && content_dir->is_directory()) {
      const auto walk = [&](auto& self, const std::shared_ptr<vfs::VfsEntry>& node,
                            std::uint32_t grand_parent_hex, std::uint32_t parent_hex,
                            int depth) -> void {
        if (!node || depth > 5) {
          return;
        }
        for (const std::shared_ptr<vfs::VfsEntry>& child : node->children()) {
          if (!child) {
            continue;
          }
          const std::string& cname = child->name();
          if (cname.empty() || cname[0] == '.') {
            continue;
          }
          if (child->is_directory()) {
            const std::uint32_t cur_hex = ParseHex32Exact(cname).value_or(0U);
            self(self, child, parent_hex, cur_hex, depth + 1);
          } else if (child->size() >= stfs_display_name_offset + 2U) {
            if (auto probed = ProbeStfsPackageHeader(child, grand_parent_hex, parent_hex);
                probed.has_value()) {
              discovered.push_back(std::move(*probed));
            }
          }
        }
      };
      walk(walk, content_dir, 0U, 0U, 0);
    }
  }

  std::size_t discovered_count = 0U;
  {
    std::scoped_lock lock(mutex_);
    if (shut_down_ || vfs_->disc_swap_generation() != gen) {
      return;
    }
    disc_content_packages_ = std::move(discovered);
    disc_content_device_ = cdrom;
    disc_content_generation_ = gen;
    disc_content_scanned_ = true;
    discovered_count = disc_content_packages_.size();
  }

  if (discovered_count > 0U) {
    XELLO_LOG_INFO(base::LogCategory::kKernel,
                   "Discovered {} read-only STFS package(s) under \\Device\\Cdrom0\\Content",
                   discovered_count);
  }
}

std::size_t ContentManager::RegisterDlcSearchDirectory(const std::filesystem::path& search_dir) {
  if (search_dir.empty()) {
    return 0U;
  }
  std::error_code ec;
  if (!std::filesystem::exists(search_dir, ec) || !std::filesystem::is_directory(search_dir, ec)) {
    return 0U;
  }

  std::vector<ContentPackageInfo> discovered;
  std::filesystem::recursive_directory_iterator it(
      search_dir, std::filesystem::directory_options::skip_permission_denied, ec);
  const std::filesystem::recursive_directory_iterator end;
  while (!ec && it != end) {
    const std::string fname = it->path().filename().string();
    if (!fname.empty() && fname[0] == '.') {
      if (it->is_directory(ec)) {
        it.disable_recursion_pending();
      }
      it.increment(ec);
      continue;
    }

    if (it.depth() >= dlc_max_scan_depth && it->is_directory(ec)) {
      it.disable_recursion_pending();
    } else if (it->is_regular_file(ec)) {
      if (auto probed = ProbeStfsPackageHeader(it->path()); probed.has_value()) {
        discovered.push_back(std::move(*probed));
      }
    }
    it.increment(ec);
  }

  std::size_t added = 0U;
  {
    std::scoped_lock lock(mutex_);
    std::unordered_set<std::string> known_paths;
    known_paths.reserve(dlc_packages_.size());
    for (const ContentPackageInfo& pkg : dlc_packages_) {
      known_paths.insert(pkg.host_path.lexically_normal().string());
    }
    for (auto& pkg : discovered) {
      const std::string norm_path = pkg.host_path.lexically_normal().string();
      if (known_paths.insert(norm_path).second) {
        dlc_packages_.push_back(std::move(pkg));
        ++added;
      }
    }
  }

  if (added > 0U) {
    XELLO_LOG_INFO(base::LogCategory::kKernel, "Discovered {} read-only STFS DLC/TU packs in '{}'",
                   added, search_dir.string());
  }
  return added;
}

std::size_t ContentManager::ScanDiscEmbeddedContent() const {
  RefreshDiscContentPackages();
  std::scoped_lock lock(mutex_);
  return disc_content_packages_.size();
}

std::size_t ContentManager::DiscoveredDlcCount() const noexcept {
  try {
    RefreshDiscContentPackages();
    std::scoped_lock lock(mutex_);
    std::unordered_set<std::string> seen;
    seen.reserve(dlc_packages_.size() + disc_content_packages_.size());
    const auto make_key = [](const ContentPackageInfo& pkg) -> std::string {
      std::string key = FormatHex32(pkg.title_id);
      key.push_back(':');
      key += FormatHex32(pkg.content_type);
      key.push_back(':');
      key.reserve(key.size() + pkg.file_name.size());
      for (const char ch : pkg.file_name) {
        key.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
      }
      return key;
    };
    for (const ContentPackageInfo& pkg : dlc_packages_) {
      seen.insert(make_key(pkg));
    }
    for (const ContentPackageInfo& pkg : disc_content_packages_) {
      seen.insert(make_key(pkg));
    }
    return seen.size();
  } catch (...) {
    return 0U;
  }
}

std::vector<ContentPackageInfo> ContentManager::GetDiscoveredDlcPackages(
    std::uint32_t title_id) const {
  RefreshDiscContentPackages();
  std::vector<ContentPackageInfo> out;
  std::scoped_lock lock(mutex_);
  std::unordered_set<std::string> seen;
  seen.reserve(dlc_packages_.size() + disc_content_packages_.size());
  const auto append_list = [&](const std::vector<ContentPackageInfo>& list) {
    for (const ContentPackageInfo& pkg : list) {
      if (!MatchesPackageTitleId(pkg, title_id)) {
        continue;
      }
      std::string key = FormatHex32(pkg.title_id);
      key.push_back(':');
      key += FormatHex32(pkg.content_type);
      key.push_back(':');
      key.reserve(key.size() + pkg.file_name.size());
      for (const char ch : pkg.file_name) {
        key.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
      }
      if (seen.insert(std::move(key)).second) {
        out.push_back(pkg);
      }
    }
  };
  append_list(dlc_packages_);
  append_list(disc_content_packages_);
  return out;
}

std::size_t ContentManager::MountInstalledTitleUpdates(std::uint32_t title_id) {
  if (title_id == 0U || vfs_ == nullptr) {
    return 0U;
  }

  RefreshDiscContentPackages();

  std::filesystem::path root_copy;
  std::vector<ContentPackageInfo> dlc_tu_candidates;
  {
    std::scoped_lock lock(mutex_);
    if (shut_down_) {
      return 0U;
    }
    root_copy = content_root_;
    for (const ContentPackageInfo& pkg : dlc_packages_) {
      if (pkg.content_type == content_type_installer && MatchesPackageTitleId(pkg, title_id) &&
          !pkg.host_path.empty()) {
        dlc_tu_candidates.push_back(pkg);
      }
    }
    for (const ContentPackageInfo& pkg : disc_content_packages_) {
      if (pkg.content_type == content_type_installer && MatchesPackageTitleId(pkg, title_id) &&
          pkg.vfs_entry != nullptr) {
        dlc_tu_candidates.push_back(pkg);
      }
    }
    mounted_tu_overlays_ = 0U;
  }

  vfs_->ClearTitleUpdateOverlays();

  struct DiscoveredTuCandidate {
    std::filesystem::path host_path;
    std::shared_ptr<vfs::VfsEntry> vfs_entry;
    bool is_stfs = false;
    std::string sort_key;
  };

  std::vector<DiscoveredTuCandidate> candidates;
  std::unordered_set<std::string> seen_paths;
  const auto add_candidate = [&](const std::filesystem::path& p, bool is_stfs) {
    if (p.empty()) {
      return;
    }
    std::error_code norm_ec;
    std::filesystem::path canonical_or_norm = std::filesystem::weakly_canonical(p, norm_ec);
    if (norm_ec || canonical_or_norm.empty()) {
      canonical_or_norm = p.lexically_normal();
    }
    if (!seen_paths.insert(canonical_or_norm.string()).second) {
      return;
    }
    std::string sort_key = p.filename().string();
    for (char& ch : sort_key) {
      ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    candidates.push_back(DiscoveredTuCandidate{
        .host_path = p,
        .vfs_entry = nullptr,
        .is_stfs = is_stfs,
        .sort_key = std::move(sort_key),
    });
  };
  const auto add_vfs_candidate = [&](const std::shared_ptr<vfs::VfsEntry>& entry) {
    if (!entry || entry->is_directory()) {
      return;
    }
    std::string dedup_key = "vfs:" + entry->path();
    for (char& ch : dedup_key) {
      ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (!seen_paths.insert(std::move(dedup_key)).second) {
      return;
    }
    std::string sort_key = entry->name();
    for (char& ch : sort_key) {
      ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    candidates.push_back(DiscoveredTuCandidate{
        .host_path = {},
        .vfs_entry = entry,
        .is_stfs = true,
        .sort_key = std::move(sort_key),
    });
  };

  if (!root_copy.empty()) {
    const std::filesystem::path common_dir =
        ResolveCaseInsensitiveSubdir(root_copy, FormatHex64(0ULL));
    const std::filesystem::path title_dir =
        ResolveCaseInsensitiveSubdir(common_dir, FormatHex32(title_id));
    const std::filesystem::path tu_dir =
        ResolveCaseInsensitiveSubdir(title_dir, FormatHex32(content_type_installer));

    if (!tu_dir.empty()) {
      std::vector<std::filesystem::path> stfs_files;
      std::vector<std::filesystem::path> extracted_subdirs;
      bool has_loose_extracted_files = false;

      std::error_code ec;
      for (const auto& entry : std::filesystem::directory_iterator(
               tu_dir, std::filesystem::directory_options::skip_permission_denied, ec)) {
        if (ec) {
          break;
        }
        const std::string fname = entry.path().filename().string();
        if (fname.empty() || fname[0] == '.') {
          continue;
        }
        std::error_code sym_ec;
        const std::filesystem::file_status st = entry.symlink_status(sym_ec);
        if (sym_ec || st.type() == std::filesystem::file_type::symlink) {
          continue;
        }
        if (st.type() == std::filesystem::file_type::directory) {
          extracted_subdirs.push_back(entry.path());
        } else if (st.type() == std::filesystem::file_type::regular) {
          if (const auto probed = ProbeStfsPackageHeader(entry.path()); probed.has_value()) {
            const bool tid_ok = (probed->title_id == 0U || probed->title_id == title_id);
            const bool type_ok =
                (probed->content_type == 0U || probed->content_type == content_type_installer);
            if (tid_ok && type_ok) {
              stfs_files.push_back(entry.path());
            }
          } else {
            has_loose_extracted_files = true;
          }
        }
      }

      if (has_loose_extracted_files && stfs_files.empty()) {
        // Extracted TU layout directly inside <content_root>/0000000000000000/<TID>/000B0000/.
        add_candidate(tu_dir, /*is_stfs=*/false);
      } else {
        for (const auto& f : stfs_files) {
          add_candidate(f, /*is_stfs=*/true);
        }
        for (const auto& d : extracted_subdirs) {
          add_candidate(d, /*is_stfs=*/false);
        }
      }
    }
  }

  for (const ContentPackageInfo& dlc_tu : dlc_tu_candidates) {
    if (dlc_tu.vfs_entry != nullptr) {
      add_vfs_candidate(dlc_tu.vfs_entry);
    } else {
      add_candidate(dlc_tu.host_path, /*is_stfs=*/true);
    }
  }

  struct MountedTuLayer {
    std::unique_ptr<vfs::VfsDevice> device;
    bool is_stfs = false;
    std::uint32_t version = 0U;
    std::string sort_key;
  };

  std::vector<MountedTuLayer> ready_layers;
  ready_layers.reserve(candidates.size());
  for (const DiscoveredTuCandidate& cand : candidates) {
    if (cand.is_stfs) {
      std::unique_ptr<vfs::StfsContainerDevice> stfs_dev;
      if (cand.vfs_entry != nullptr) {
        stfs_dev = std::make_unique<vfs::StfsContainerDevice>(
            vfs::kUpdateDevicePath, vfs::MakeVfsEntryStfsBackingReader(cand.vfs_entry));
      } else {
        stfs_dev =
            std::make_unique<vfs::StfsContainerDevice>(vfs::kUpdateDevicePath, cand.host_path);
      }
      if (stfs_dev->Mount() != vfs::VfsStatus::kSuccess) {
        continue;
      }
      const vfs::StfsHeaderInfo& hdr = stfs_dev->header_info();
      if ((hdr.content_type != 0U && hdr.content_type != content_type_installer) ||
          (hdr.title_id != 0U && hdr.title_id != title_id)) {
        continue;
      }
      ready_layers.push_back(MountedTuLayer{
          .device = std::move(stfs_dev),
          .is_stfs = true,
          .version = hdr.version,
          .sort_key = cand.sort_key,
      });
    } else {
      auto host_dev = std::make_unique<vfs::HostPathDevice>(vfs::kUpdateDevicePath, cand.host_path,
                                                            /*read_only=*/true);
      if (host_dev->Mount() != vfs::VfsStatus::kSuccess) {
        continue;
      }
      ready_layers.push_back(MountedTuLayer{
          .device = std::move(host_dev),
          .is_stfs = false,
          .version = 0xFFFFFFFFU,
          .sort_key = cand.sort_key,
      });
    }
  }

  // Mount in ascending (is_extracted, version, filename) order so newer TU versions and explicit
  // extracted directories take highest overlay priority.
  std::ranges::sort(ready_layers, [](const MountedTuLayer& a, const MountedTuLayer& b) {
    if (a.is_stfs != b.is_stfs) {
      return a.is_stfs && !b.is_stfs;
    }
    if (a.version != b.version) {
      return a.version < b.version;
    }
    return a.sort_key < b.sort_key;
  });

  std::size_t mounted = 0U;
  for (MountedTuLayer& layer : ready_layers) {
    if (vfs_->MountTitleUpdateOverlay(std::move(layer.device)) == vfs::VfsStatus::kSuccess) {
      ++mounted;
    }
  }

  if (mounted > 0U) {
    (void)vfs_->RegisterSymbolicLink("update:", vfs::kUpdateDevicePath);
    {
      std::scoped_lock lock(mutex_);
      if (!shut_down_) {
        mounted_tu_overlays_ = mounted;
      }
    }
    XELLO_LOG_INFO(base::LogCategory::kKernel,
                   "Mounted {} Title Update (0x000B0000) overlay(s) for TitleID {:08X} at update:",
                   mounted, title_id);
  }
  return mounted;
}

void ContentManager::AttachDiscSwapNotifications(vfs::VirtualFileSystem* vfs) {
  DetachDiscSwapNotifications();
  if (vfs == nullptr) {
    return;
  }
  auto state = std::make_shared<DiscCallbackState>();
  state->owner.store(this, std::memory_order_release);
  std::weak_ptr<DiscCallbackState> weak_state = state;
  const std::uint64_t token = vfs->RegisterDiscChangeCallback(
      [weak_state = std::move(weak_state)](std::string_view /*mount_path*/,
                                           vfs::VfsDevice* /*new_device*/,
                                           std::uint64_t generation) {
        if (const std::shared_ptr<DiscCallbackState> locked = weak_state.lock()) {
          if (ContentManager* mgr = locked->owner.load(std::memory_order_acquire); mgr != nullptr) {
            mgr->NotifyDiscSwapped(generation);
          }
        }
      });

  std::scoped_lock attach_lock(disc_callback_attach_mutex_);
  disc_callback_vfs_ = vfs;
  disc_callback_token_ = token;
  disc_callback_state_ = std::move(state);
}

void ContentManager::DetachDiscSwapNotifications() {
  vfs::VirtualFileSystem* old_vfs = nullptr;
  std::uint64_t old_token = 0U;
  std::shared_ptr<DiscCallbackState> old_state;
  {
    std::scoped_lock attach_lock(disc_callback_attach_mutex_);
    old_vfs = disc_callback_vfs_;
    old_token = disc_callback_token_;
    old_state = std::move(disc_callback_state_);
    disc_callback_vfs_ = nullptr;
    disc_callback_token_ = 0U;
  }

  if (old_state != nullptr) {
    old_state->owner.store(nullptr, std::memory_order_release);
  }
  if (old_vfs != nullptr && old_token != 0U) {
    // UnregisterDiscChangeCallback drains any in-flight SwapDisc callbacks on other threads before
    // returning without holding any ContentManager mutex across BroadcastNotification.
    (void)old_vfs->UnregisterDiscChangeCallback(old_token);
  }
}

void ContentManager::NotifyDiscSwapped(std::uint64_t generation) {
  std::vector<ContentPackageInfo> stale_disc_packages;
  bool is_shut_down = false;
  {
    std::scoped_lock lock(mutex_);
    is_shut_down = shut_down_;
    disc_content_scanned_ = false;
    disc_content_device_.reset();
    stale_disc_packages = std::move(disc_content_packages_);
    disc_content_packages_.clear();
  }
  stale_disc_packages.clear();
  if (is_shut_down) {
    return;
  }

  disc_swap_notifications_sent_.fetch_add(1U, std::memory_order_acq_rel);
  if (kernel_state_ != nullptr && kernel_state_->IsInitialized() &&
      !kernel_state_->IsShuttingDown()) {
    const auto gen32 = static_cast<std::uint32_t>(generation & 0xFFFFFFFFULL);
    (void)kernel_state_->BroadcastNotification(x_notify_sys_disc_changed, gen32);
    (void)kernel_state_->BroadcastNotification(x_notify_sys_storage_devices_changed, 0U);
  }
}

std::filesystem::path ContentManager::SavePackagePathLocked(std::uint64_t xuid,
                                                            std::uint32_t title_id,
                                                            std::uint32_t content_type,
                                                            std::string_view file_name) const {
  const std::string clean_name = SanitizeFilenameComponent(file_name);
  if (clean_name.empty()) {
    return {};
  }
  return content_root_ / FormatHex64(xuid) / FormatHex32(title_id) / FormatHex32(content_type) /
         clean_name;
}

std::filesystem::path ContentManager::MetadataSidecarPathLocked(std::uint64_t xuid,
                                                                std::uint32_t title_id,
                                                                std::uint32_t content_type,
                                                                std::string_view file_name) const {
  const std::string clean_name = SanitizeFilenameComponent(file_name);
  if (clean_name.empty()) {
    return {};
  }
  const std::string meta_name = FormatHex64(xuid) + "_" + FormatHex32(title_id) + "_" +
                                FormatHex32(content_type) + "_" + clean_name + ".meta";
  return content_root_ / ".meta" / meta_name;
}

std::filesystem::path ContentManager::ThumbnailSidecarPathLocked(std::uint64_t xuid,
                                                                 std::uint32_t title_id,
                                                                 std::uint32_t content_type,
                                                                 std::string_view file_name) const {
  const std::string clean_name = SanitizeFilenameComponent(file_name);
  if (clean_name.empty()) {
    return {};
  }
  const std::string thumb_name = FormatHex64(xuid) + "_" + FormatHex32(title_id) + "_" +
                                 FormatHex32(content_type) + "_" + clean_name + ".thumb";
  return content_root_ / ".meta" / thumb_name;
}

void ContentManager::WriteMetadataSidecarLocked(std::uint64_t xuid, std::uint32_t title_id,
                                                const ContentPackageInfo& info) const {
  if (content_root_.empty()) {
    return;
  }
  const std::filesystem::path meta_path =
      MetadataSidecarPathLocked(xuid, title_id, info.content_type, info.file_name);
  if (meta_path.empty()) {
    return;
  }
  std::error_code ec;
  std::filesystem::create_directories(meta_path.parent_path(), ec);
  if (ec) {
    return;
  }
  std::ostringstream oss;
  oss << FormatHex64(info.creator_xuid != 0U ? info.creator_xuid : xuid) << '\n';
  oss << (info.display_name.empty() ? info.file_name : info.display_name) << '\n';
  const std::string payload = oss.str();
  (void)vfs::WriteHostFileAtomic(
      meta_path, std::span<const std::byte>(reinterpret_cast<const std::byte*>(payload.data()),
                                            payload.size()));
}

bool ContentManager::ReadMetadataSidecarLocked(std::uint64_t xuid, std::uint32_t title_id,
                                               std::uint32_t content_type,
                                               std::string_view file_name,
                                               std::string* out_display_name,
                                               std::uint64_t* out_creator_xuid) const {
  if (content_root_.empty()) {
    return false;
  }
  const std::filesystem::path meta_path =
      MetadataSidecarPathLocked(xuid, title_id, content_type, file_name);
  if (meta_path.empty()) {
    return false;
  }
  std::ifstream is(meta_path);
  if (!is) {
    return false;
  }
  std::string xuid_line;
  std::string name_line;
  if (!std::getline(is, xuid_line)) {
    return false;
  }
  TrimTrailingCarriageReturn(&xuid_line);
  (void)std::getline(is, name_line);
  TrimTrailingCarriageReturn(&name_line);
  if (out_creator_xuid != nullptr) {
    try {
      *out_creator_xuid = std::stoull(xuid_line, nullptr, 16);
    } catch (...) {
      *out_creator_xuid = xuid;
    }
  }
  if (out_display_name != nullptr && !name_line.empty()) {
    *out_display_name = std::move(name_line);
  }
  return true;
}

const ContentPackageInfo* ContentManager::FindDiscoveredDlcLocked(
    std::uint32_t title_id, std::uint32_t content_type, std::string_view file_name) const {
  for (const ContentPackageInfo& pkg : dlc_packages_) {
    const bool title_ok = MatchesPackageTitleId(pkg, title_id);
    const bool type_ok = (content_type == 0U || pkg.content_type == content_type);
    if (title_ok && type_ok && EqualsIgnoreCaseAscii(pkg.file_name, file_name)) {
      return &pkg;
    }
  }
  for (const ContentPackageInfo& pkg : disc_content_packages_) {
    const bool title_ok = MatchesPackageTitleId(pkg, title_id);
    const bool type_ok = (content_type == 0U || pkg.content_type == content_type);
    if (title_ok && type_ok && EqualsIgnoreCaseAscii(pkg.file_name, file_name)) {
      return &pkg;
    }
  }
  return nullptr;
}

bool ContentManager::HasDiscoveredDlcPackage(std::uint32_t title_id, std::uint32_t content_type,
                                             std::string_view file_name) const {
  const std::string clean_file = SanitizeFilenameComponent(file_name);
  if (clean_file.empty()) {
    return false;
  }
  RefreshDiscContentPackages();
  std::scoped_lock lock(mutex_);
  return FindDiscoveredDlcLocked(title_id, content_type, clean_file) != nullptr;
}

std::uint32_t ContentManager::CreateContent(std::uint32_t user_index, std::uint64_t user_xuid,
                                            std::uint32_t title_id, std::string_view root_name,
                                            const ContentPackageInfo& info, std::uint32_t flags,
                                            std::uint32_t* out_disposition) {
  const std::string norm_root = NormalizeRootName(root_name);
  const std::string clean_file = SanitizeFilenameComponent(info.file_name);
  if (norm_root.empty() || clean_file.empty()) {
    return x_error_invalid_parameter;
  }
  if (info.device_id != storage_device_id_any && info.device_id != storage_device_id_hdd &&
      info.device_id != storage_device_id_mu) {
    return x_error_device_not_connected;
  }

  RefreshDiscContentPackages();

  const std::uint32_t action = flags & content_flag_action_mask;
  const std::string symlink_name = norm_root + ":";
  const std::string mount_path = std::string(vfs::kContentDevicePath) + "\\" + norm_root;

  std::unique_ptr<vfs::VfsDevice> device_to_mount;
  OpenPackage open_record{};
  std::uint32_t disposition = content_disposition_existing;

  {
    std::scoped_lock lock(mutex_);
    if (open_packages_.contains(norm_root)) {
      return x_error_already_exists;
    }

    // 1. Check discovered read-only STFS DLC / TU / XBLA packages (host + disc Content\) first.
    if (const ContentPackageInfo* dlc =
            FindDiscoveredDlcLocked(title_id, info.content_type, clean_file);
        dlc != nullptr) {
      if (action == content_flag_create_new) {
        return x_error_file_exists;
      }
      if (action == content_flag_truncate_existing) {
        return x_error_access_denied;
      }
      if (dlc->vfs_entry != nullptr) {
        device_to_mount = std::make_unique<vfs::StfsContainerDevice>(
            mount_path, vfs::MakeVfsEntryStfsBackingReader(dlc->vfs_entry));
      } else {
        device_to_mount = std::make_unique<vfs::StfsContainerDevice>(mount_path, dlc->host_path);
      }
      open_record.normalized_root = norm_root;
      open_record.symlink_name = symlink_name;
      open_record.device_mount_path = mount_path;
      open_record.info = *dlc;
      open_record.user_index = user_index;
      open_record.read_only = true;
      disposition = content_disposition_existing;
    } else {
      // 2. Local save-game / content package backed by HostPathDevice under content_root_.
      if (content_root_.empty()) {
        return x_error_path_not_found;
      }
      const std::uint32_t effective_type =
          (info.content_type != 0U) ? info.content_type : content_type_saved_game;
      std::uint64_t effective_xuid = user_xuid;
      std::filesystem::path pkg_dir =
          SavePackagePathLocked(effective_xuid, title_id, effective_type, clean_file);
      if (pkg_dir.empty() || pkg_dir.filename().string() != clean_file) {
        return x_error_invalid_parameter;
      }

      const auto resolve_existing_pkg_path =
          [&](std::uint64_t candidate_xuid, std::filesystem::path* out_path,
              std::filesystem::file_status* out_st, bool* out_symlink) -> bool {
        *out_symlink = false;
        const std::filesystem::path exact_dir =
            SavePackagePathLocked(candidate_xuid, title_id, effective_type, clean_file);
        if (exact_dir.empty() || exact_dir.filename().string() != clean_file) {
          return false;
        }
        std::error_code probe_ec;
        const std::filesystem::file_status exact_st =
            std::filesystem::symlink_status(exact_dir, probe_ec);
        if (exact_st.type() == std::filesystem::file_type::symlink) {
          *out_symlink = true;
          return false;
        }
        if (!probe_ec && std::filesystem::exists(exact_st)) {
          *out_path = exact_dir;
          *out_st = exact_st;
          return true;
        }

        const std::filesystem::path xuid_dir =
            ResolveCaseInsensitiveSubdir(content_root_, FormatHex64(candidate_xuid));
        const std::filesystem::path tid_dir =
            ResolveCaseInsensitiveSubdir(xuid_dir, FormatHex32(title_id));
        const std::filesystem::path type_dir =
            ResolveCaseInsensitiveSubdir(tid_dir, FormatHex32(effective_type));
        if (type_dir.empty()) {
          return false;
        }
        bool is_sym = false;
        const std::filesystem::path ci_match =
            ResolveExistingChildCaseInsensitive(type_dir, clean_file, &is_sym);
        if (is_sym) {
          *out_symlink = true;
          return false;
        }
        if (ci_match.empty()) {
          return false;
        }
        probe_ec.clear();
        const std::filesystem::file_status ci_st =
            std::filesystem::symlink_status(ci_match, probe_ec);
        if (ci_st.type() == std::filesystem::file_type::symlink) {
          *out_symlink = true;
          return false;
        }
        if (!probe_ec && std::filesystem::exists(ci_st)) {
          *out_path = ci_match;
          *out_st = ci_st;
          return true;
        }
        return false;
      };

      std::error_code ec;
      std::filesystem::file_status sym_st{};
      bool hit_symlink = false;
      bool exists = resolve_existing_pkg_path(effective_xuid, &pkg_dir, &sym_st, &hit_symlink);
      if (hit_symlink) {
        return x_error_access_denied;
      }
      // Fallback to common (0000000000000000) package when opening/truncating existing content.
      if (!exists &&
          (action == content_flag_open_existing || action == content_flag_open_always ||
           action == content_flag_truncate_existing) &&
          effective_xuid != 0ULL) {
        std::filesystem::path common_dir;
        std::filesystem::file_status common_st{};
        bool common_sym = false;
        if (resolve_existing_pkg_path(0ULL, &common_dir, &common_st, &common_sym)) {
          effective_xuid = 0ULL;
          pkg_dir = std::move(common_dir);
          sym_st = common_st;
          exists = true;
        } else if (common_sym) {
          return x_error_access_denied;
        }
      }
      ec.clear();

      // Support STFS packages installed directly under <content_root>/<XUID>/<TID>/<Type>.
      // For saved-game (00000001) `.con` packages opened with writable dispositions (CREATE_ALWAYS,
      // OPEN_ALWAYS, TRUNCATE_EXISTING, or default 0), auto-extract/migrate into a writable
      // HostPathDevice directory on first writable open.
      bool mount_read_only_stfs = false;
      bool migrated_from_con = false;
      std::string migrated_display_name;
      if (exists && sym_st.type() == std::filesystem::file_type::regular) {
        if (action == content_flag_create_new) {
          return x_error_file_exists;
        }
        const bool can_migrate_save =
            (effective_type == content_type_saved_game) && (action != content_flag_open_existing);
        if (can_migrate_save) {
          const auto probed_stfs = ProbeStfsPackageHeader(pkg_dir);
          if (!probed_stfs.has_value()) {
            return (action == content_flag_create_always ||
                    action == content_flag_truncate_existing)
                       ? x_error_access_denied
                       : x_error_file_not_found;
          }
          const bool preserve_con_files =
              (action != content_flag_create_always) && (action != content_flag_truncate_existing);
          const std::filesystem::path parent_dir = pkg_dir.parent_path();
          const std::string base_name = pkg_dir.filename().string();
          const std::filesystem::path staging_dir = parent_dir / (base_name + ".xello_migrate_tmp");
          const std::filesystem::path backup_path = parent_dir / (base_name + ".xello_con_bak");

          std::error_code mig_ec;
          std::filesystem::remove_all(staging_dir, mig_ec);
          mig_ec.clear();
          std::filesystem::create_directories(staging_dir, mig_ec);
          if (mig_ec) {
            return x_error_function_failed;
          }

          bool extract_ok = true;
          if (preserve_con_files) {
            vfs::StfsContainerDevice stfs_src("stfs_migrate:", pkg_dir);
            if (stfs_src.Mount() != vfs::VfsStatus::kSuccess ||
                stfs_src.root_entry_shared() == nullptr) {
              extract_ok = false;
            } else {
              auto copy_tree = [&](auto&& self, const std::shared_ptr<vfs::VfsEntry>& dir_entry,
                                   const std::filesystem::path& host_dir,
                                   std::size_t depth) -> bool {
                if (depth > 64U || dir_entry == nullptr) {
                  return false;
                }
                for (const auto& child : dir_entry->children()) {
                  if (child == nullptr) {
                    continue;
                  }
                  const std::string& child_name = child->name();
                  if (child_name.empty() || child_name == "." || child_name == ".." ||
                      child_name.find('/') != std::string::npos ||
                      child_name.find('\\') != std::string::npos ||
                      child_name.find('\0') != std::string::npos) {
                    return false;
                  }
                  const std::filesystem::path target = host_dir / child_name;
                  if (child->is_directory()) {
                    std::error_code dir_ec;
                    std::filesystem::create_directories(target, dir_ec);
                    if (dir_ec || !self(self, child, target, depth + 1U)) {
                      return false;
                    }
                  } else {
                    std::vector<std::byte> payload;
                    if (child->ReadAll(&payload) != vfs::VfsStatus::kSuccess ||
                        vfs::WriteHostFileAtomic(target, payload) != vfs::VfsStatus::kSuccess) {
                      return false;
                    }
                  }
                }
                return true;
              };
              extract_ok = copy_tree(copy_tree, stfs_src.root_entry_shared(), staging_dir, 0U);
            }
          }

          if (!extract_ok) {
            std::filesystem::remove_all(staging_dir, mig_ec);
            return x_error_function_failed;
          }

          std::filesystem::remove(backup_path, mig_ec);
          mig_ec.clear();
          std::filesystem::rename(pkg_dir, backup_path, mig_ec);
          if (mig_ec) {
            std::filesystem::remove_all(staging_dir, mig_ec);
            return x_error_function_failed;
          }
          std::filesystem::rename(staging_dir, pkg_dir, mig_ec);
          if (mig_ec) {
            std::error_code restore_ec;
            std::filesystem::rename(backup_path, pkg_dir, restore_ec);
            std::filesystem::remove_all(staging_dir, restore_ec);
            return x_error_function_failed;
          }
          std::filesystem::remove(backup_path, mig_ec);
          (void)vfs::FsyncHostDirectory(parent_dir);

          migrated_from_con = true;
          migrated_display_name = probed_stfs->display_name;
          XELLO_LOG_INFO(base::LogCategory::kKernel,
                         "Migrated STFS save container '{}' into writable directory",
                         pkg_dir.string());
        } else {
          if (action == content_flag_create_always || action == content_flag_truncate_existing) {
            return x_error_access_denied;
          }
          const auto probed_stfs = ProbeStfsPackageHeader(pkg_dir);
          if (!probed_stfs.has_value()) {
            return x_error_file_not_found;
          }
          device_to_mount = std::make_unique<vfs::StfsContainerDevice>(mount_path, pkg_dir);
          open_record.normalized_root = norm_root;
          open_record.symlink_name = symlink_name;
          open_record.device_mount_path = mount_path;
          open_record.info = *probed_stfs;
          open_record.user_index = user_index;
          open_record.read_only = true;
          disposition = content_disposition_existing;
          mount_read_only_stfs = true;
        }
      }

      if (!mount_read_only_stfs) {
        const bool preserve_existing_meta = exists && (action != content_flag_create_always) &&
                                            (action != content_flag_truncate_existing) &&
                                            (action != content_flag_create_new);

        if (migrated_from_con) {
          disposition = content_disposition_existing;
        } else if (action == content_flag_create_new) {
          if (exists) {
            return x_error_file_exists;
          }
          std::filesystem::create_directories(pkg_dir, ec);
          if (ec) {
            return x_error_function_failed;
          }
          disposition = content_disposition_new;
        } else if (action == content_flag_create_always) {
          if (exists) {
            std::filesystem::remove_all(pkg_dir, ec);
            disposition = content_disposition_existing;
          } else {
            disposition = content_disposition_new;
          }
          std::filesystem::create_directories(pkg_dir, ec);
          if (ec) {
            return x_error_function_failed;
          }
        } else if (action == content_flag_open_existing) {
          if (!exists) {
            return x_error_file_not_found;
          }
          disposition = content_disposition_existing;
        } else if (action == content_flag_truncate_existing) {
          if (!exists) {
            return x_error_file_not_found;
          }
          std::filesystem::remove_all(pkg_dir, ec);
          std::filesystem::create_directories(pkg_dir, ec);
          if (ec) {
            return x_error_function_failed;
          }
          disposition = content_disposition_existing;
        } else {
          // content_flag_open_always (or default 0).
          if (!exists) {
            std::filesystem::create_directories(pkg_dir, ec);
            if (ec) {
              return x_error_function_failed;
            }
            disposition = content_disposition_new;
          } else {
            disposition = content_disposition_existing;
          }
        }

        ContentPackageInfo stored = info;
        stored.device_id = (stored.device_id != 0U) ? stored.device_id : storage_device_id_hdd;
        stored.content_type = effective_type;
        stored.title_id = title_id;
        stored.file_name = pkg_dir.filename().string();
        if (migrated_from_con && preserve_existing_meta && stored.display_name.empty() &&
            !migrated_display_name.empty()) {
          stored.display_name = migrated_display_name;
        }

        bool had_sidecar = false;
        if (preserve_existing_meta) {
          std::string saved_display_name;
          std::uint64_t saved_creator_xuid = 0ULL;
          had_sidecar =
              ReadMetadataSidecarLocked(effective_xuid, title_id, effective_type, stored.file_name,
                                        &saved_display_name, &saved_creator_xuid);
          if (had_sidecar) {
            if (stored.display_name.empty() && !saved_display_name.empty()) {
              stored.display_name = std::move(saved_display_name);
            }
            if (stored.creator_xuid == 0U && saved_creator_xuid != 0U) {
              stored.creator_xuid = saved_creator_xuid;
            }
          }
        }

        if (stored.display_name.empty()) {
          stored.display_name = stored.file_name;
        }
        if (stored.creator_xuid == 0U) {
          stored.creator_xuid = effective_xuid;
        }
        stored.host_path = pkg_dir;
        stored.is_stfs_package = false;
        if (!preserve_existing_meta || !had_sidecar || !info.display_name.empty()) {
          WriteMetadataSidecarLocked(effective_xuid, title_id, stored);
        }

        device_to_mount = std::make_unique<vfs::HostPathDevice>(mount_path, pkg_dir,
                                                                /*read_only=*/false,
                                                                /*atomic_writes=*/true);
        open_record.normalized_root = norm_root;
        open_record.symlink_name = symlink_name;
        open_record.device_mount_path = mount_path;
        open_record.info = std::move(stored);
        open_record.user_index = user_index;
        open_record.read_only = false;
      }
    }

    // Reserve the slot before dropping mutex_ to eliminate concurrent double-mount / delete races.
    open_record.mounting = true;
    open_packages_.emplace(norm_root, std::move(open_record));
  }

  if (vfs_ != nullptr && device_to_mount != nullptr) {
    const vfs::VfsStatus status = vfs_->MountDevice(mount_path, std::move(device_to_mount));
    if (status != vfs::VfsStatus::kSuccess) {
      {
        std::scoped_lock lock(mutex_);
        open_packages_.erase(norm_root);
      }
      XELLO_LOG_ERROR(base::LogCategory::kKernel, "Failed to mount content package '{}' -> {}: {}",
                      norm_root, mount_path, vfs::ToString(status));
      return x_error_function_failed;
    }
    (void)vfs_->RegisterSymbolicLink(symlink_name, mount_path);
  }

  bool finalized = false;
  {
    std::scoped_lock lock(mutex_);
    if (const auto it = open_packages_.find(norm_root); it != open_packages_.end()) {
      it->second.mounting = false;
      finalized = true;
    }
  }
  if (!finalized) {
    // Shutdown() raced while mounting; undo the VFS mount cleanly.
    if (vfs_ != nullptr) {
      (void)vfs_->UnregisterSymbolicLink(symlink_name);
      (void)vfs_->UnmountDevice(mount_path);
    }
    return x_error_function_failed;
  }

  if (out_disposition != nullptr) {
    *out_disposition = disposition;
  }
  return x_error_success;
}

std::uint32_t ContentManager::OpenContent(std::uint32_t user_index, std::uint64_t user_xuid,
                                          std::uint32_t title_id, std::string_view root_name,
                                          const ContentPackageInfo& info, std::uint32_t flags,
                                          std::uint32_t* out_disposition) {
  const std::uint32_t effective_flags =
      ((flags & content_flag_action_mask) == 0U) ? (flags | content_flag_open_existing) : flags;
  return CreateContent(user_index, user_xuid, title_id, root_name, info, effective_flags,
                       out_disposition);
}

std::uint32_t ContentManager::OpenContentFile(std::uint32_t user_index, std::string_view root_name,
                                              std::string_view vfs_file_path, std::uint32_t flags,
                                              std::uint32_t* out_disposition) {
  const std::string norm_root = NormalizeRootName(root_name);
  if (norm_root.empty() || vfs_file_path.empty()) {
    return x_error_invalid_parameter;
  }
  if (vfs_ == nullptr) {
    return x_error_file_not_found;
  }

  std::shared_ptr<vfs::VfsEntry> entry = vfs_->ResolvePathShared(vfs_file_path);
  if (!entry || entry->is_directory()) {
    return x_error_file_not_found;
  }

  const auto probed = ProbeStfsPackageHeader(entry, 0U, 0U);
  if (!probed.has_value()) {
    return x_error_file_not_found;
  }

  const std::uint32_t action = flags & content_flag_action_mask;
  if (action == content_flag_create_new) {
    return x_error_file_exists;
  }
  if (action == content_flag_truncate_existing) {
    return x_error_access_denied;
  }

  const std::string symlink_name = norm_root + ":";
  const std::string mount_path = std::string(vfs::kContentDevicePath) + "\\" + norm_root;
  auto device_to_mount = std::make_unique<vfs::StfsContainerDevice>(
      mount_path, vfs::MakeVfsEntryStfsBackingReader(entry));

  {
    std::scoped_lock lock(mutex_);
    if (shut_down_) {
      return x_error_function_failed;
    }
    if (open_packages_.contains(norm_root)) {
      return x_error_already_exists;
    }
    OpenPackage open_record{};
    open_record.normalized_root = norm_root;
    open_record.symlink_name = symlink_name;
    open_record.device_mount_path = mount_path;
    open_record.info = *probed;
    open_record.user_index = user_index;
    open_record.read_only = true;
    open_record.mounting = true;
    open_packages_.emplace(norm_root, std::move(open_record));
  }

  const vfs::VfsStatus status = vfs_->MountDevice(mount_path, std::move(device_to_mount));
  if (status != vfs::VfsStatus::kSuccess) {
    {
      std::scoped_lock lock(mutex_);
      open_packages_.erase(norm_root);
    }
    return x_error_file_not_found;
  }
  (void)vfs_->RegisterSymbolicLink(symlink_name, mount_path);

  bool finalized = false;
  {
    std::scoped_lock lock(mutex_);
    if (const auto it = open_packages_.find(norm_root); it != open_packages_.end()) {
      it->second.mounting = false;
      finalized = true;
    }
  }
  if (!finalized) {
    (void)vfs_->UnregisterSymbolicLink(symlink_name);
    (void)vfs_->UnmountDevice(mount_path);
    return x_error_function_failed;
  }

  if (out_disposition != nullptr) {
    *out_disposition = content_disposition_existing;
  }
  return x_error_success;
}

std::uint32_t ContentManager::CloseContent(std::string_view root_name) {
  const std::string norm_root = NormalizeRootName(root_name);
  if (norm_root.empty()) {
    return x_error_invalid_parameter;
  }

  OpenPackage closed{};
  {
    std::scoped_lock lock(mutex_);
    const auto it = open_packages_.find(norm_root);
    if (it == open_packages_.end() || it->second.mounting) {
      return x_error_invalid_handle;
    }
    closed = std::move(it->second);
    open_packages_.erase(it);
  }

  // Commit any still-open atomic XFiles and fsync the save directory tree before unmounting so
  // saves remain crash-safe even when titles close a package without an explicit XamContentFlush.
  if (!closed.read_only) {
    (void)CommitOpenPackageXFiles(kernel_state_, vfs_, closed.device_mount_path);
    if (!closed.info.host_path.empty()) {
      FsyncDirectoryTreeBestEffort(closed.info.host_path);
    }
  }

  if (vfs_ != nullptr) {
    (void)vfs_->UnregisterSymbolicLink(closed.symlink_name);
    (void)vfs_->UnmountDevice(closed.device_mount_path);
  }
  return x_error_success;
}

std::uint32_t ContentManager::FlushContent(std::string_view root_name) {
  const std::string norm_root = NormalizeRootName(root_name);
  if (norm_root.empty()) {
    return x_error_invalid_parameter;
  }

  std::string device_mount_path;
  std::filesystem::path host_dir;
  bool read_only = false;
  {
    std::scoped_lock lock(mutex_);
    const auto it = open_packages_.find(norm_root);
    if (it == open_packages_.end() || it->second.mounting) {
      return x_error_invalid_handle;
    }
    device_mount_path = it->second.device_mount_path;
    host_dir = it->second.info.host_path;
    read_only = it->second.read_only;
  }

  if (read_only) {
    return x_error_success;
  }

  // Atomically commit every open writable XFile belonging to this content package's device.
  if (!CommitOpenPackageXFiles(kernel_state_, vfs_, device_mount_path)) {
    return x_error_function_failed;
  }

  if (!host_dir.empty()) {
    FsyncDirectoryTreeBestEffort(host_dir);
  }
  return x_error_success;
}

std::uint32_t ContentManager::DeleteContent(std::uint64_t user_xuid, std::uint32_t title_id,
                                            const ContentPackageInfo& info) {
  const std::string clean_file = SanitizeFilenameComponent(info.file_name);
  if (clean_file.empty()) {
    return x_error_invalid_parameter;
  }

  RefreshDiscContentPackages();

  std::scoped_lock lock(mutex_);
  if (FindDiscoveredDlcLocked(title_id, info.content_type, clean_file) != nullptr) {
    // Never delete read-only external DLC packs.
    return x_error_access_denied;
  }
  if (content_root_.empty()) {
    return x_error_path_not_found;
  }

  const std::uint32_t effective_type =
      (info.content_type != 0U) ? info.content_type : content_type_saved_game;
  const std::filesystem::path pkg_dir =
      SavePackagePathLocked(user_xuid, title_id, effective_type, clean_file);
  if (pkg_dir.empty() || pkg_dir.filename().string() != clean_file) {
    return x_error_invalid_parameter;
  }

  // Refuse deleting a package that is currently mounted/open (or mounting).
  for (const auto& [root, open_pkg] : open_packages_) {
    (void)root;
    if (open_pkg.info.host_path == pkg_dir) {
      return x_error_sharing_violation;
    }
  }

  std::error_code ec;
  const std::filesystem::file_status sym_st = std::filesystem::symlink_status(pkg_dir, ec);
  if (sym_st.type() == std::filesystem::file_type::symlink) {
    return x_error_access_denied;
  }
  if (!std::filesystem::exists(sym_st)) {
    return x_error_file_not_found;
  }
  ec.clear();
  std::filesystem::remove_all(pkg_dir, ec);
  if (ec) {
    return x_error_function_failed;
  }
  const std::filesystem::path meta_path =
      MetadataSidecarPathLocked(user_xuid, title_id, effective_type, clean_file);
  if (!meta_path.empty()) {
    std::filesystem::remove(meta_path, ec);
  }
  const std::filesystem::path thumb_path =
      ThumbnailSidecarPathLocked(user_xuid, title_id, effective_type, clean_file);
  if (!thumb_path.empty()) {
    ec.clear();
    std::filesystem::remove(thumb_path, ec);
  }
  return x_error_success;
}

std::uint32_t ContentManager::SetThumbnail(std::uint64_t user_xuid, std::uint32_t title_id,
                                           const ContentPackageInfo& info,
                                           std::span<const std::uint8_t> thumbnail_bytes) {
  const std::string clean_file = SanitizeFilenameComponent(info.file_name);
  if (clean_file.empty()) {
    return x_error_invalid_parameter;
  }

  RefreshDiscContentPackages();

  std::scoped_lock lock(mutex_);
  if (FindDiscoveredDlcLocked(title_id, info.content_type, clean_file) != nullptr) {
    return x_error_access_denied;
  }
  if (content_root_.empty()) {
    return x_error_path_not_found;
  }

  const std::uint32_t effective_type =
      (info.content_type != 0U) ? info.content_type : content_type_saved_game;
  const std::filesystem::path thumb_path =
      ThumbnailSidecarPathLocked(user_xuid, title_id, effective_type, clean_file);
  if (thumb_path.empty()) {
    return x_error_invalid_parameter;
  }

  std::error_code ec;
  std::filesystem::create_directories(thumb_path.parent_path(), ec);
  if (ec) {
    return x_error_function_failed;
  }
  if (vfs::WriteHostFileAtomic(
          thumb_path,
          std::span<const std::byte>(reinterpret_cast<const std::byte*>(thumbnail_bytes.data()),
                                     thumbnail_bytes.size())) != vfs::VfsStatus::kSuccess) {
    return x_error_function_failed;
  }
  return x_error_success;
}

std::uint32_t ContentManager::GetThumbnail(std::uint64_t user_xuid, std::uint32_t title_id,
                                           const ContentPackageInfo& info,
                                           std::vector<std::uint8_t>* out_thumbnail) const {
  if (out_thumbnail == nullptr) {
    return x_error_invalid_parameter;
  }
  out_thumbnail->clear();

  const std::string clean_file = SanitizeFilenameComponent(info.file_name);
  if (clean_file.empty()) {
    return x_error_invalid_parameter;
  }

  RefreshDiscContentPackages();

  constexpr std::size_t stfs_thumb_size_offset = 0x1712U;
  constexpr std::size_t stfs_thumb_data_offset = 0x171AU;
  constexpr std::uint32_t stfs_max_thumb_bytes = 0x4000U;

  std::shared_ptr<vfs::VfsEntry> stfs_vfs_entry;
  std::filesystem::path stfs_host_path;
  std::filesystem::path local_thumb_path;
  {
    std::scoped_lock lock(mutex_);
    if (const ContentPackageInfo* dlc =
            FindDiscoveredDlcLocked(title_id, info.content_type, clean_file);
        dlc != nullptr) {
      if (dlc->vfs_entry != nullptr) {
        stfs_vfs_entry = dlc->vfs_entry;
      } else if (!dlc->host_path.empty()) {
        stfs_host_path = dlc->host_path;
      } else {
        return x_error_file_not_found;
      }
    } else {
      if (content_root_.empty()) {
        return x_error_path_not_found;
      }
      const std::uint32_t effective_type =
          (info.content_type != 0U) ? info.content_type : content_type_saved_game;
      local_thumb_path =
          ThumbnailSidecarPathLocked(user_xuid, title_id, effective_type, clean_file);
    }
  }

  if (stfs_vfs_entry != nullptr) {
    std::unique_ptr<vfs::VfsFile> file;
    if (stfs_vfs_entry->Open(vfs::VfsFileAccess::kReadOnly, &file) != vfs::VfsStatus::kSuccess ||
        file == nullptr) {
      return x_error_file_not_found;
    }
    std::array<std::uint8_t, 4> sz_buf{};
    std::size_t nread = 0U;
    if (file->ReadSync(std::as_writable_bytes(std::span(sz_buf)), stfs_thumb_size_offset, &nread) !=
            vfs::VfsStatus::kSuccess ||
        nread != 4U) {
      file->Close();
      return x_error_file_not_found;
    }
    const std::uint32_t thumb_sz =
        std::min(base::LoadBigEndian<std::uint32_t>(sz_buf.data()), stfs_max_thumb_bytes);
    if (thumb_sz == 0U) {
      file->Close();
      return x_error_file_not_found;
    }
    out_thumbnail->resize(thumb_sz);
    nread = 0U;
    const vfs::VfsStatus rd =
        file->ReadSync(std::as_writable_bytes(std::span(out_thumbnail->data(), thumb_sz)),
                       stfs_thumb_data_offset, &nread);
    file->Close();
    if (rd != vfs::VfsStatus::kSuccess || nread != thumb_sz) {
      out_thumbnail->clear();
      return x_error_file_not_found;
    }
    return x_error_success;
  }

  if (!stfs_host_path.empty()) {
    // STFS container header stores thumbnail size at 0x1712 (BE uint32) and PNG bytes at 0x171A.
    std::ifstream is(stfs_host_path, std::ios::binary);
    if (!is) {
      return x_error_file_not_found;
    }
    std::array<std::uint8_t, 4> sz_buf{};
    is.seekg(static_cast<std::streamoff>(stfs_thumb_size_offset));
    if (!is.read(reinterpret_cast<char*>(sz_buf.data()), 4)) {
      return x_error_file_not_found;
    }
    const std::uint32_t thumb_sz =
        std::min(base::LoadBigEndian<std::uint32_t>(sz_buf.data()), stfs_max_thumb_bytes);
    if (thumb_sz == 0U) {
      return x_error_file_not_found;
    }
    out_thumbnail->resize(thumb_sz);
    is.seekg(static_cast<std::streamoff>(stfs_thumb_data_offset));
    if (!is.read(reinterpret_cast<char*>(out_thumbnail->data()),
                 static_cast<std::streamsize>(thumb_sz))) {
      out_thumbnail->clear();
      return x_error_file_not_found;
    }
    return x_error_success;
  }

  std::error_code ec;
  if (local_thumb_path.empty() || !std::filesystem::is_regular_file(local_thumb_path, ec)) {
    return x_error_file_not_found;
  }
  const std::uint64_t fsize = std::filesystem::file_size(local_thumb_path, ec);
  if (ec || fsize > (256ULL * 1024ULL)) {
    return x_error_file_not_found;
  }
  out_thumbnail->resize(static_cast<std::size_t>(fsize));
  if (fsize > 0U) {
    std::ifstream is(local_thumb_path, std::ios::binary);
    if (!is || !is.read(reinterpret_cast<char*>(out_thumbnail->data()),
                        static_cast<std::streamsize>(fsize))) {
      out_thumbnail->clear();
      return x_error_function_failed;
    }
  }
  return x_error_success;
}

std::uint32_t ContentManager::GetCreator(std::uint64_t user_xuid, std::uint32_t title_id,
                                         const ContentPackageInfo& info, bool* out_is_user_creator,
                                         std::uint64_t* out_creator_xuid) const {
  const std::string clean_file = SanitizeFilenameComponent(info.file_name);
  if (clean_file.empty()) {
    return x_error_invalid_parameter;
  }

  RefreshDiscContentPackages();

  std::scoped_lock lock(mutex_);
  if (FindDiscoveredDlcLocked(title_id, info.content_type, clean_file) != nullptr) {
    if (out_is_user_creator != nullptr) {
      *out_is_user_creator = false;
    }
    if (out_creator_xuid != nullptr) {
      *out_creator_xuid = 0ULL;
    }
    return x_error_success;
  }

  const std::uint32_t effective_type =
      (info.content_type != 0U) ? info.content_type : content_type_saved_game;
  std::uint64_t creator = user_xuid;
  std::string ignored_name;
  (void)ReadMetadataSidecarLocked(user_xuid, title_id, effective_type, clean_file, &ignored_name,
                                  &creator);

  if (out_is_user_creator != nullptr) {
    *out_is_user_creator = (creator == user_xuid);
  }
  if (out_creator_xuid != nullptr) {
    *out_creator_xuid = creator;
  }
  return x_error_success;
}

std::vector<ContentPackageInfo> ContentManager::ListContent(std::uint64_t user_xuid,
                                                            std::uint32_t title_id,
                                                            std::uint32_t content_type,
                                                            std::uint32_t device_id,
                                                            bool include_common) const {
  std::vector<ContentPackageInfo> results;
  if (device_id != storage_device_id_any && device_id != storage_device_id_hdd &&
      device_id != storage_device_id_mu) {
    return results;
  }

  if (include_common &&
      (device_id == storage_device_id_any || device_id == storage_device_id_hdd)) {
    RefreshDiscContentPackages();
  }

  std::scoped_lock lock(mutex_);

  std::unordered_set<std::string> seen_keys;
  const auto make_dedup_key = [](std::uint32_t type, std::string_view fname) -> std::string {
    std::string key = FormatHex32(type);
    key.push_back(':');
    key.reserve(key.size() + fname.size());
    for (const char ch : fname) {
      key.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return key;
  };

  const std::uint32_t reported_local_device =
      (device_id == storage_device_id_mu) ? storage_device_id_mu : storage_device_id_hdd;

  // 1. Enumerate local save/content packages under content_root_.
  if (!content_root_.empty()) {
    const auto scan_type_dir = [&](std::uint64_t owner_xuid, std::uint32_t dir_title_id,
                                   const std::filesystem::path& type_dir,
                                   std::uint32_t dir_content_type) {
      std::error_code ec;
      if (!std::filesystem::is_directory(type_dir, ec)) {
        return;
      }
      for (const auto& entry : std::filesystem::directory_iterator(
               type_dir, std::filesystem::directory_options::skip_permission_denied, ec)) {
        if (ec) {
          break;
        }
        const std::string fname = entry.path().filename().string();
        if (fname.empty() || fname[0] == '.') {
          continue;
        }
        std::error_code sym_ec;
        const std::filesystem::file_status st = entry.symlink_status(sym_ec);
        if (sym_ec || st.type() == std::filesystem::file_type::symlink) {
          continue;
        }

        if (st.type() == std::filesystem::file_type::directory) {
          if (!seen_keys.insert(make_dedup_key(dir_content_type, fname)).second) {
            continue;
          }
          ContentPackageInfo pkg{};
          pkg.device_id = reported_local_device;
          pkg.content_type = dir_content_type;
          pkg.title_id = dir_title_id;
          pkg.file_name = fname;
          pkg.display_name = pkg.file_name;
          pkg.creator_xuid = owner_xuid;
          pkg.host_path = entry.path();
          pkg.is_stfs_package = false;
          (void)ReadMetadataSidecarLocked(owner_xuid, dir_title_id, pkg.content_type, pkg.file_name,
                                          &pkg.display_name, &pkg.creator_xuid);
          results.push_back(std::move(pkg));
        } else if (st.type() == std::filesystem::file_type::regular &&
                   (device_id == storage_device_id_any || device_id == storage_device_id_hdd)) {
          if (auto probed = ProbeStfsPackageHeader(entry.path()); probed.has_value()) {
            const bool tid_ok =
                (title_id == 0U || probed->title_id == 0U || probed->title_id == dir_title_id);
            const bool type_ok = (content_type == 0U || probed->content_type == content_type);
            if (tid_ok && type_ok &&
                seen_keys.insert(make_dedup_key(probed->content_type, probed->file_name)).second) {
              results.push_back(std::move(*probed));
            }
          }
        }
      }
    };

    const auto scan_title_dir = [&](std::uint64_t owner_xuid, std::uint32_t dir_title_id,
                                    const std::filesystem::path& title_dir) {
      if (title_dir.empty()) {
        return;
      }
      if (content_type != 0U) {
        const std::filesystem::path type_dir =
            ResolveCaseInsensitiveSubdir(title_dir, FormatHex32(content_type));
        if (!type_dir.empty()) {
          scan_type_dir(owner_xuid, dir_title_id, type_dir, content_type);
        }
      } else {
        // content_type == 0U is a wildcard: scan every valid 8-hex-digit type subdir under
        // title_dir.
        std::error_code ec;
        if (std::filesystem::is_directory(title_dir, ec)) {
          for (const auto& type_entry : std::filesystem::directory_iterator(
                   title_dir, std::filesystem::directory_options::skip_permission_denied, ec)) {
            if (ec) {
              break;
            }
            std::error_code sym_ec;
            if (type_entry.symlink_status(sym_ec).type() != std::filesystem::file_type::directory) {
              continue;
            }
            const std::optional<std::uint32_t> parsed_type =
                ParseHex32Exact(type_entry.path().filename().string());
            if (parsed_type.has_value() && *parsed_type != 0U) {
              scan_type_dir(owner_xuid, dir_title_id, type_entry.path(), *parsed_type);
            }
          }
        }
      }
    };

    const auto scan_xuid_dir = [&](std::uint64_t owner_xuid) {
      const std::filesystem::path xuid_dir =
          ResolveCaseInsensitiveSubdir(content_root_, FormatHex64(owner_xuid));
      if (xuid_dir.empty()) {
        return;
      }
      if (title_id != 0U) {
        const std::filesystem::path title_dir =
            ResolveCaseInsensitiveSubdir(xuid_dir, FormatHex32(title_id));
        if (!title_dir.empty()) {
          scan_title_dir(owner_xuid, title_id, title_dir);
        }
      } else {
        std::error_code ec;
        for (const auto& title_entry : std::filesystem::directory_iterator(
                 xuid_dir, std::filesystem::directory_options::skip_permission_denied, ec)) {
          if (ec) {
            break;
          }
          std::error_code sym_ec;
          if (title_entry.symlink_status(sym_ec).type() != std::filesystem::file_type::directory) {
            continue;
          }
          const std::optional<std::uint32_t> parsed_tid =
              ParseHex32Exact(title_entry.path().filename().string());
          if (parsed_tid.has_value() && *parsed_tid != 0U) {
            scan_title_dir(owner_xuid, *parsed_tid, title_entry.path());
          }
        }
      }
    };

    scan_xuid_dir(user_xuid);
    if (include_common && user_xuid != 0ULL) {
      scan_xuid_dir(0ULL);
    }
  }

  // 2. Append discovered read-only STFS DLC / TU / XBLA packages (host + disc Content\) matching
  // filters when common content is included and HDD/ANY is queried.
  if (include_common &&
      (device_id == storage_device_id_any || device_id == storage_device_id_hdd)) {
    const auto append_stfs_list = [&](const std::vector<ContentPackageInfo>& list) {
      for (const ContentPackageInfo& dlc : list) {
        const bool title_ok = MatchesPackageTitleId(dlc, title_id);
        const bool type_ok = (content_type == 0U || dlc.content_type == content_type);
        if (title_ok && type_ok &&
            seen_keys.insert(make_dedup_key(dlc.content_type, dlc.file_name)).second) {
          results.push_back(dlc);
        }
      }
    };
    append_stfs_list(dlc_packages_);
    append_stfs_list(disc_content_packages_);
  }

  std::ranges::sort(results, [](const ContentPackageInfo& a, const ContentPackageInfo& b) {
    if (a.content_type != b.content_type) {
      return a.content_type < b.content_type;
    }
    return a.file_name < b.file_name;
  });
  return results;
}

std::vector<ContentPackageInfo> ContentManager::EnumerateContent(std::uint64_t user_xuid,
                                                                 std::uint32_t title_id,
                                                                 std::uint32_t content_type,
                                                                 std::uint32_t device_id,
                                                                 bool include_common) const {
  return ListContent(user_xuid, title_id, content_type, device_id, include_common);
}

bool ContentManager::IsPackageOpen(std::string_view root_name) const {
  const std::string norm_root = NormalizeRootName(root_name);
  std::scoped_lock lock(mutex_);
  const auto it = open_packages_.find(norm_root);
  return it != open_packages_.end() && !it->second.mounting;
}

std::size_t ContentManager::OpenPackageCount() const noexcept {
  try {
    std::scoped_lock lock(mutex_);
    std::size_t count = 0U;
    for (const auto& [key, pkg] : open_packages_) {
      (void)key;
      if (!pkg.mounting) {
        ++count;
      }
    }
    return count;
  } catch (...) {
    return 0U;
  }
}

std::optional<StorageDeviceInfo> ContentManager::GetDeviceInfo(std::uint32_t device_id) const {
  if (device_id == storage_device_id_hdd) {
    StorageDeviceInfo info{};
    info.device_id = storage_device_id_hdd;
    info.device_type = storage_device_type_hdd;
    info.friendly_name = "Hard Drive";
    std::scoped_lock lock(mutex_);
    if (!content_root_.empty()) {
      std::error_code ec;
      const auto space = std::filesystem::space(content_root_, ec);
      if (!ec && space.capacity > 0U) {
        info.total_bytes = space.capacity;
        info.free_bytes = space.available;
      }
    }
    return info;
  }
  if (device_id == storage_device_id_mu) {
    StorageDeviceInfo info{};
    info.device_id = storage_device_id_mu;
    info.device_type = storage_device_type_mu;
    info.total_bytes = 512ULL * 1024ULL * 1024ULL;
    info.free_bytes = 400ULL * 1024ULL * 1024ULL;
    info.friendly_name = "Memory Unit";
    return info;
  }
  return std::nullopt;
}

}  // namespace xello::kernel::xam
