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
constexpr std::size_t stfs_probe_bytes = 0x500U;
constexpr std::size_t stfs_content_type_offset = 0x344U;
constexpr std::size_t stfs_title_id_offset = 0x360U;
constexpr std::size_t stfs_display_name_offset = 0x411U;
constexpr std::size_t stfs_display_name_units = 64U;
constexpr int dlc_max_scan_depth = 6;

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
  Shutdown();
}

void ContentManager::Shutdown() {
  DetachDiscSwapNotifications();

  std::unordered_map<std::string, OpenPackage> to_close;
  bool unmount_root = false;
  bool unmount_cache = false;
  bool unmount_scratch = false;
  {
    std::scoped_lock lock(mutex_);
    shut_down_ = true;
    to_close = std::move(open_packages_);
    open_packages_.clear();
    disc_content_packages_.clear();
    disc_content_device_.reset();
    disc_content_scanned_ = false;
    unmount_root = content_root_mounted_;
    content_root_mounted_ = false;
    unmount_cache = cache_root_mounted_;
    cache_root_mounted_ = false;
    unmount_scratch = scratch_root_mounted_;
    scratch_root_mounted_ = false;
  }

  if (vfs_ != nullptr) {
    for (const auto& [key, pkg] : to_close) {
      (void)key;
      if (pkg.mounting) {
        continue;
      }
      (void)vfs_->UnregisterSymbolicLink(pkg.symlink_name);
      (void)vfs_->UnmountDevice(pkg.device_mount_path);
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
  info.file_name = SanitizeFilenameComponent(raw_file_name);
  if (info.file_name.empty()) {
    return std::nullopt;
  }
  info.is_stfs_package = true;

  // Decode UTF-16BE display name at offset 0x411 (up to 64 code units in probe window).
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

  const std::shared_ptr<vfs::VfsDevice> cdrom = vfs_->FindDeviceShared(vfs::kCdromDevicePath);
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
        if (!node || depth > 4) {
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

std::size_t ContentManager::DiscoveredDlcCount() const noexcept {
  try {
    std::scoped_lock lock(mutex_);
    return dlc_packages_.size();
  } catch (...) {
    return 0U;
  }
}

std::vector<ContentPackageInfo> ContentManager::GetDiscoveredDlcPackages(
    std::uint32_t title_id) const {
  std::vector<ContentPackageInfo> out;
  std::scoped_lock lock(mutex_);
  for (const ContentPackageInfo& pkg : dlc_packages_) {
    if (title_id == 0U || pkg.title_id == title_id) {
      out.push_back(pkg);
    }
  }
  return out;
}

void ContentManager::AttachDiscSwapNotifications(vfs::VirtualFileSystem* vfs) {
  DetachDiscSwapNotifications();
  if (vfs == nullptr) {
    return;
  }
  auto state = std::make_shared<DiscCallbackState>();
  state->owner = this;
  std::weak_ptr<DiscCallbackState> weak_state = state;
  const std::uint64_t token = vfs->RegisterDiscChangeCallback(
      [weak_state = std::move(weak_state)](std::string_view /*mount_path*/,
                                           vfs::VfsDevice* /*new_device*/,
                                           std::uint64_t generation) {
        if (const std::shared_ptr<DiscCallbackState> locked = weak_state.lock()) {
          std::scoped_lock cb_lock(locked->mutex);
          if (locked->owner != nullptr) {
            locked->owner->NotifyDiscSwapped(generation);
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
    std::scoped_lock cb_lock(old_state->mutex);
    old_state->owner = nullptr;
  }
  if (old_vfs != nullptr && old_token != 0U) {
    (void)old_vfs->UnregisterDiscChangeCallback(old_token);
  }
}

void ContentManager::NotifyDiscSwapped(std::uint64_t generation) {
  {
    std::scoped_lock lock(mutex_);
    disc_content_scanned_ = false;
    disc_content_device_.reset();
    disc_content_packages_.clear();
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
  (void)std::getline(is, name_line);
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
    const bool title_ok = (title_id == 0U || pkg.title_id == 0U || pkg.title_id == title_id);
    const bool type_ok = (content_type == 0U || pkg.content_type == content_type);
    if (title_ok && type_ok && EqualsIgnoreCaseAscii(pkg.file_name, file_name)) {
      return &pkg;
    }
  }
  for (const ContentPackageInfo& pkg : disc_content_packages_) {
    const bool title_ok = (title_id == 0U || pkg.title_id == 0U || pkg.title_id == title_id);
    const bool type_ok = (content_type == 0U || pkg.content_type == content_type);
    if (title_ok && type_ok && EqualsIgnoreCaseAscii(pkg.file_name, file_name)) {
      return &pkg;
    }
  }
  return nullptr;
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

      std::error_code ec;
      std::filesystem::file_status sym_st = std::filesystem::symlink_status(pkg_dir, ec);
      if (sym_st.type() == std::filesystem::file_type::symlink) {
        return x_error_access_denied;
      }
      bool exists = std::filesystem::exists(sym_st);
      // Fallback to common (0000000000000000) package when opening existing content for a user.
      if (!exists && action == content_flag_open_existing && effective_xuid != 0ULL) {
        const std::filesystem::path common_dir =
            SavePackagePathLocked(0ULL, title_id, effective_type, clean_file);
        if (!common_dir.empty() && common_dir.filename().string() == clean_file) {
          ec.clear();
          const std::filesystem::file_status common_st =
              std::filesystem::symlink_status(common_dir, ec);
          if (common_st.type() == std::filesystem::file_type::symlink) {
            return x_error_access_denied;
          }
          if (std::filesystem::exists(common_st)) {
            effective_xuid = 0ULL;
            pkg_dir = common_dir;
            sym_st = common_st;
            exists = true;
          }
        }
      }
      ec.clear();

      if (action == content_flag_create_new) {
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
      stored.file_name = clean_file;
      if (stored.display_name.empty()) {
        stored.display_name = clean_file;
      }
      if (stored.creator_xuid == 0U) {
        stored.creator_xuid = effective_xuid;
      }
      stored.host_path = pkg_dir;
      stored.is_stfs_package = false;
      WriteMetadataSidecarLocked(effective_xuid, title_id, stored);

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

  // Commit any still-open atomic XFiles and fsync the save directory before unmounting so saves
  // remain crash-safe even when titles close a package without an explicit XamContentFlush.
  if (!closed.read_only) {
    if (kernel_state_ != nullptr && vfs_ != nullptr) {
      const std::shared_ptr<vfs::VfsDevice> pkg_dev =
          vfs_->FindDeviceShared(closed.device_mount_path);
      if (pkg_dev != nullptr) {
        const std::vector<ObjectRef<XFile>> open_files =
            kernel_state_->object_table().GetObjectsByType<XFile>();
        for (const ObjectRef<XFile>& xf : open_files) {
          if (xf && xf->is_open() && xf->entry() != nullptr &&
              xf->entry()->device() == pkg_dev.get()) {
            (void)xf->CommitAtomic();
          }
        }
      }
    }
    if (!closed.info.host_path.empty()) {
      (void)vfs::FsyncHostDirectory(closed.info.host_path);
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
  if (kernel_state_ != nullptr && vfs_ != nullptr) {
    const std::shared_ptr<vfs::VfsDevice> pkg_dev = vfs_->FindDeviceShared(device_mount_path);
    if (pkg_dev != nullptr) {
      const std::vector<ObjectRef<XFile>> open_files =
          kernel_state_->object_table().GetObjectsByType<XFile>();
      for (const ObjectRef<XFile>& xf : open_files) {
        if (xf && xf->is_open() && xf->entry() != nullptr &&
            xf->entry()->device() == pkg_dev.get()) {
          if (xf->CommitAtomic() != x_status_success) {
            return x_error_function_failed;
          }
        }
      }
    }
  }

  if (!host_dir.empty()) {
    (void)vfs::FsyncHostDirectory(host_dir);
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

  // 1. Enumerate local save/content directories under content_root_.
  if (!content_root_.empty()) {
    const auto scan_type_dir = [&](std::uint64_t owner_xuid, const std::filesystem::path& type_dir,
                                   std::uint32_t dir_content_type) {
      std::error_code ec;
      if (!std::filesystem::is_directory(type_dir, ec)) {
        return;
      }
      for (const auto& entry : std::filesystem::directory_iterator(type_dir, ec)) {
        if (ec) {
          break;
        }
        if (!entry.is_directory(ec)) {
          continue;
        }
        const std::string fname = entry.path().filename().string();
        if (!seen_keys.insert(make_dedup_key(dir_content_type, fname)).second) {
          continue;
        }
        ContentPackageInfo pkg{};
        pkg.device_id = reported_local_device;
        pkg.content_type = dir_content_type;
        pkg.title_id = title_id;
        pkg.file_name = fname;
        pkg.display_name = pkg.file_name;
        pkg.creator_xuid = owner_xuid;
        pkg.host_path = entry.path();
        pkg.is_stfs_package = false;
        (void)ReadMetadataSidecarLocked(owner_xuid, title_id, pkg.content_type, pkg.file_name,
                                        &pkg.display_name, &pkg.creator_xuid);
        results.push_back(std::move(pkg));
      }
    };

    const auto scan_xuid_dir = [&](std::uint64_t owner_xuid) {
      const std::filesystem::path title_dir =
          content_root_ / FormatHex64(owner_xuid) / FormatHex32(title_id);
      if (content_type != 0U) {
        scan_type_dir(owner_xuid, title_dir / FormatHex32(content_type), content_type);
      } else {
        // content_type == 0U is a wildcard: scan every valid 8-hex-digit type subdir under
        // title_dir.
        std::error_code ec;
        if (std::filesystem::is_directory(title_dir, ec)) {
          for (const auto& type_entry : std::filesystem::directory_iterator(title_dir, ec)) {
            if (ec) {
              break;
            }
            if (!type_entry.is_directory(ec)) {
              continue;
            }
            const std::optional<std::uint32_t> parsed_type =
                ParseHex32Exact(type_entry.path().filename().string());
            if (parsed_type.has_value() && *parsed_type != 0U) {
              scan_type_dir(owner_xuid, type_entry.path(), *parsed_type);
            }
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
        const bool title_ok = (title_id == 0U || dlc.title_id == 0U || dlc.title_id == title_id);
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
