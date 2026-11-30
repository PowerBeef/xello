// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/vfs/virtual_file_system.h"

#include "xmetal/vfs/disc_image_device.h"
#include "xmetal/vfs/host_path_device.h"
#include "xmetal/vfs/stfs_container_device.h"
#include "xmetal/vfs/xcontent_device.h"
#include "xmetal/vfs/zarchive_device.h"

#include "gdfx_parser.h"
#include "vfs_util.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <utility>
#include <vector>

namespace xmetal::vfs {

namespace {

constexpr std::array<std::uint64_t, 5> k_gdfx_candidate_offsets = {
    0x00000000ULL,  // Trimmed XISO
    0x0000FB20ULL,  // Legacy XISO A
    0x00020600ULL,  // Legacy XISO B
    0x02080000ULL,  // Redump XGD3
    0x0FD90000ULL,  // Redump XGD2
};

constexpr std::uint32_t k_zarchive_footer_magic = 0x169F52D6U;
constexpr std::uint32_t k_zarchive_footer_version1 = 0x61BF3A01U;
constexpr std::uint64_t k_zarchive_footer_size = 144ULL;

[[nodiscard]] bool HasSiblingSvodDataDir(const std::filesystem::path& header_path) {
  std::error_code ec;
  const std::filesystem::path exact_dir =
      header_path.parent_path() / (header_path.filename().string() + ".data");
  if (std::filesystem::is_directory(exact_dir, ec)) {
    return true;
  }

  const std::string expected_name = header_path.filename().string() + ".data";
  const std::filesystem::path parent =
      header_path.parent_path().empty() ? std::filesystem::path(".") : header_path.parent_path();
  for (const auto& entry : std::filesystem::directory_iterator(parent, ec)) {
    if (ec) {
      break;
    }
    if (entry.is_directory(ec) &&
        detail::EqualsIgnoreCaseAscii(entry.path().filename().string(), expected_name)) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] std::string NormalizeMountKey(std::string_view mount_path) {
  std::string norm = VirtualFileSystem::NormalizePath(mount_path);
  return detail::ToLowerAscii(norm);
}

}  // namespace

// ============================================================================
// VfsEntry
// ============================================================================

VfsEntry::VfsEntry(VfsDevice* device, VfsEntry* parent, std::string path)
    : device_(device), parent_(parent), path_(std::move(path)) {
  if (!path_.empty()) {
    const std::size_t slash = path_.find_last_of("\\/");
    if (slash == std::string::npos) {
      name_ = path_;
    } else {
      name_ = path_.substr(slash + 1U);
    }
  }
}

std::string VfsEntry::absolute_path() const {
  std::string base = (device_ != nullptr) ? device_->MountPath() : std::string{};
  if (path_.empty()) {
    return base;
  }
  if (base.empty()) {
    return path_;
  }
  return detail::JoinRelativePath(base, path_);
}

VfsEntry* VfsEntry::GetChild(std::string_view name) {
  for (const auto& child : children_) {
    if (detail::EqualsIgnoreCaseAscii(child->name(), name)) {
      return child.get();
    }
  }
  return nullptr;
}

const VfsEntry* VfsEntry::GetChild(std::string_view name) const {
  for (const auto& child : children_) {
    if (detail::EqualsIgnoreCaseAscii(child->name(), name)) {
      return child.get();
    }
  }
  return nullptr;
}

VfsEntry* VfsEntry::ResolvePath(std::string_view relative_path) {
  const std::vector<std::string_view> components = detail::SplitPathComponents(relative_path);
  VfsEntry* current = this;
  for (const std::string_view part : components) {
    if (part == ".") {
      continue;
    }
    if (part == "..") {
      if (current->parent() != nullptr) {
        current = current->parent();
      }
      continue;
    }
    if (!current->is_directory()) {
      return nullptr;
    }
    current = current->GetChild(part);
    if (current == nullptr) {
      return nullptr;
    }
  }
  return current;
}

const VfsEntry* VfsEntry::ResolvePath(std::string_view relative_path) const {
  const std::vector<std::string_view> components = detail::SplitPathComponents(relative_path);
  const VfsEntry* current = this;
  for (const std::string_view part : components) {
    if (part == ".") {
      continue;
    }
    if (part == "..") {
      if (current->parent() != nullptr) {
        current = current->parent();
      }
      continue;
    }
    if (!current->is_directory()) {
      return nullptr;
    }
    current = current->GetChild(part);
    if (current == nullptr) {
      return nullptr;
    }
  }
  return current;
}

VfsStatus VfsEntry::ReadAll(std::vector<std::byte>* out_data) {
  if (out_data == nullptr) {
    return VfsStatus::kInvalidPath;
  }
  if (is_directory()) {
    return VfsStatus::kIsADirectory;
  }

  std::unique_ptr<VfsFile> file;
  const VfsStatus open_status = Open(VfsFileAccess::kReadOnly, &file);
  if (open_status != VfsStatus::kSuccess || file == nullptr) {
    return open_status;
  }

  out_data->clear();
  out_data->resize(static_cast<std::size_t>(size_));

  std::size_t total_read = 0U;
  while (total_read < out_data->size()) {
    std::size_t chunk_read = 0U;
    const VfsStatus read_status = file->ReadSync(
        std::span<std::byte>(out_data->data() + total_read, out_data->size() - total_read),
        static_cast<std::uint64_t>(total_read), &chunk_read);
    if (read_status != VfsStatus::kSuccess) {
      file->Close();
      return read_status;
    }
    if (chunk_read == 0U) {
      break;
    }
    total_read += chunk_read;
  }
  out_data->resize(total_read);
  file->Close();
  return VfsStatus::kSuccess;
}

VfsStatus VfsEntry::CreateEntry(std::string_view name, VfsAttributes attributes,
                                VfsEntry** out_entry) {
  (void)name;
  (void)attributes;
  if (out_entry != nullptr) {
    *out_entry = nullptr;
  }
  return VfsStatus::kReadOnly;
}

VfsStatus VfsEntry::Delete() {
  return VfsStatus::kReadOnly;
}

void VfsEntry::DumpTree(std::ostream& out, std::size_t indent) const {
  for (std::size_t i = 0; i < indent; ++i) {
    out << "  ";
  }
  if (name_.empty()) {
    out << (device_ != nullptr ? device_->MountPath() : "\\") << " [DIR]\n";
  } else if (is_directory()) {
    out << name_ << "/ [DIR]\n";
  } else {
    out << name_ << " (" << size_ << " bytes)\n";
  }
  for (const auto& child : children_) {
    child->DumpTree(out, indent + 1U);
  }
}

VfsEntry* VfsEntry::AddChild(std::unique_ptr<VfsEntry> child) {
  VfsEntry* raw = child.get();
  children_.push_back(std::move(child));
  return raw;
}

bool VfsEntry::RemoveChild(const VfsEntry* child) {
  const auto it = std::ranges::find_if(
      children_, [child](const std::unique_ptr<VfsEntry>& entry) { return entry.get() == child; });
  if (it == children_.end()) {
    return false;
  }
  children_.erase(it);
  return true;
}

// ============================================================================
// VfsDevice
// ============================================================================

VfsDevice::VfsDevice(std::string_view mount_path)
    : mount_path_(VirtualFileSystem::NormalizePath(mount_path)) {}

void VfsDevice::SetMountPath(std::string_view mount_path) {
  mount_path_ = VirtualFileSystem::NormalizePath(mount_path);
}

VfsEntry* VfsDevice::ResolvePath(std::string_view relative_path) {
  if (!is_mounted_ || root_entry_ == nullptr) {
    return nullptr;
  }
  return root_entry_->ResolvePath(relative_path);
}

const VfsEntry* VfsDevice::ResolvePath(std::string_view relative_path) const {
  if (!is_mounted_ || root_entry_ == nullptr) {
    return nullptr;
  }
  return root_entry_->ResolvePath(relative_path);
}

VfsStatus VfsDevice::CreateEntry(std::string_view relative_path, VfsAttributes attributes,
                                 VfsEntry** out_entry) {
  if (out_entry != nullptr) {
    *out_entry = nullptr;
  }
  if (!is_mounted_ || root_entry_ == nullptr) {
    return VfsStatus::kNotMounted;
  }
  if (IsReadOnly()) {
    return VfsStatus::kReadOnly;
  }

  const std::vector<std::string_view> parts = detail::SplitPathComponents(relative_path);
  if (parts.empty()) {
    return VfsStatus::kInvalidPath;
  }

  VfsEntry* parent = root_entry_.get();
  for (std::size_t i = 0; i + 1U < parts.size(); ++i) {
    parent = parent->GetChild(parts[i]);
    if (parent == nullptr) {
      return VfsStatus::kNotFound;
    }
    if (!parent->is_directory()) {
      return VfsStatus::kNotADirectory;
    }
  }

  return parent->CreateEntry(parts.back(), attributes, out_entry);
}

VfsStatus VfsDevice::DeleteEntry(std::string_view relative_path) {
  if (!is_mounted_ || root_entry_ == nullptr) {
    return VfsStatus::kNotMounted;
  }
  if (IsReadOnly()) {
    return VfsStatus::kReadOnly;
  }
  VfsEntry* entry = ResolvePath(relative_path);
  if (entry == nullptr) {
    return VfsStatus::kNotFound;
  }
  if (entry == root_entry_.get()) {
    return VfsStatus::kAccessDenied;
  }
  return entry->Delete();
}

void VfsDevice::DumpTree(std::ostream& out) const {
  if (root_entry_ != nullptr) {
    root_entry_->DumpTree(out, 0U);
  }
}

// ============================================================================
// Package Format Auto-Detection
// ============================================================================

PackageFormat DetectPackageFormat(const std::filesystem::path& path) {
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) {
    return PackageFormat::kUnknown;
  }
  if (std::filesystem::is_directory(path, ec)) {
    return PackageFormat::kHostDirectory;
  }
  if (!std::filesystem::is_regular_file(path, ec)) {
    return PackageFormat::kUnknown;
  }

  detail::UniqueFd fd(::open(path.c_str(), O_RDONLY));
  if (!fd) {
    return PackageFormat::kUnknown;
  }

  struct stat st{};
  if (::fstat(fd.get(), &st) != 0 || st.st_size <= 0) {
    return PackageFormat::kUnknown;
  }
  const auto file_size = static_cast<std::uint64_t>(st.st_size);

  // 1. Check ZArchive (.zar) footer magic & version at EOF - 8.
  if (file_size >= k_zarchive_footer_size) {
    std::array<std::byte, 8> footer_tail{};
    if (detail::PreadExact(fd.get(), file_size - 8ULL, footer_tail)) {
      const auto* raw = reinterpret_cast<const std::uint8_t*>(footer_tail.data());
      const std::uint32_t version = detail::ReadBE32(raw + 0);
      const std::uint32_t magic = detail::ReadBE32(raw + 4);
      if (version == k_zarchive_footer_version1 && magic == k_zarchive_footer_magic) {
        return PackageFormat::kZArchive;
      }
    }
  }

  // 2. Check XContent magic ("CON ", "LIVE", "PIRS") for STFS/PIRS vs GOD/SVOD.
  if (file_size >= 0x3B9ULL) {
    std::array<std::byte, 0x3C0> hdr{};
    if (detail::PreadExact(fd.get(), 0ULL, hdr)) {
      const auto* raw = reinterpret_cast<const std::uint8_t*>(hdr.data());
      const std::uint32_t magic = detail::ReadBE32(raw);
      if (magic == static_cast<std::uint32_t>(StfsMagic::kCon) ||
          magic == static_cast<std::uint32_t>(StfsMagic::kLive) ||
          magic == static_cast<std::uint32_t>(StfsMagic::kPirs)) {
        const std::uint32_t content_type = detail::ReadBE32(raw + 0x344);
        const std::uint32_t volume_type = detail::ReadBE32(raw + 0x3A9);
        const bool has_data_dir = HasSiblingSvodDataDir(path);
        if (volume_type == 1U ||
            ((content_type == 0x7000U || content_type == 0x5000U) && has_data_dir)) {
          return PackageFormat::kSvod;
        }
        return PackageFormat::kStfs;
      }
    }
  }

  // 3. Probe GDFX Volume Descriptor across all 5 Xbox 360 ISO/XISO candidate offsets.
  std::array<std::byte, 36> probe{};
  for (const std::uint64_t base : k_gdfx_candidate_offsets) {
    const std::uint64_t desc_offset = base + detail::kGdfxVolumeDescriptorOffset;
    if (desc_offset + probe.size() > file_size) {
      continue;
    }
    if (!detail::PreadExact(fd.get(), desc_offset, probe)) {
      continue;
    }
    detail::GdfxVolumeDescriptor desc{};
    if (detail::ParseGdfxVolumeDescriptor(probe, &desc)) {
      const std::uint64_t root_off =
          base + (static_cast<std::uint64_t>(desc.root_sector) * detail::kGdfxSectorSize);
      if (root_off <= file_size &&
          static_cast<std::uint64_t>(desc.root_size) <= (file_size - root_off)) {
        return PackageFormat::kDiscImage;
      }
    }
  }

  return PackageFormat::kUnknown;
}

// ============================================================================
// VirtualFileSystem
// ============================================================================

VirtualFileSystem::VirtualFileSystem() {
  RegisterSymbolicLink("game:", kCdromDevicePath);
  RegisterSymbolicLink("d:", kCdromDevicePath);
  RegisterSymbolicLink("cache:", kCacheDevicePath);
  RegisterSymbolicLink("content:", kContentDevicePath);
  RegisterSymbolicLink("update:", kUpdateDevicePath);
}

std::string VirtualFileSystem::NormalizePath(std::string_view path) {
  if (path.empty()) {
    return {};
  }

  std::string replaced;
  replaced.reserve(path.size());
  for (const char c : path) {
    replaced.push_back((c == '/') ? '\\' : c);
  }

  // Strip NT Win32 DosDevices prefix "\??\" if present.
  std::string_view view = replaced;
  if (view.starts_with(R"(\??\)")) {
    view.remove_prefix(4U);
  }

  const bool leading_slash = !view.empty() && view.front() == '\\';

  // Extract optional drive/symlink prefix (e.g. "game:", "d:", including "game:default.xex")
  // when no leading backslash is present.
  std::string drive_prefix;
  if (!leading_slash) {
    const std::size_t first_sep = view.find('\\');
    const std::string_view first_tok =
        (first_sep == std::string_view::npos) ? view : view.substr(0, first_sep);
    const std::size_t colon = first_tok.find(':');
    if (colon != std::string_view::npos && colon > 0U) {
      drive_prefix = std::string(first_tok.substr(0, colon + 1U));
      view.remove_prefix(colon + 1U);
    }
  }

  std::vector<std::string_view> stack;
  std::size_t pos = 0U;
  while (pos < view.size()) {
    while (pos < view.size() && view[pos] == '\\') {
      ++pos;
    }
    if (pos >= view.size()) {
      break;
    }
    const std::size_t start = pos;
    while (pos < view.size() && view[pos] != '\\') {
      ++pos;
    }
    const std::string_view comp = view.substr(start, pos - start);
    if (comp == ".") {
      continue;
    }
    if (comp == "..") {
      if (!stack.empty()) {
        stack.pop_back();
      }
      continue;
    }
    stack.push_back(comp);
  }

  std::string result;
  result.reserve(path.size());
  if (!drive_prefix.empty()) {
    result.append(drive_prefix);
  } else if (leading_slash) {
    result.push_back('\\');
  }

  for (const std::string_view part : stack) {
    if (!result.empty() && result.back() != '\\') {
      result.push_back('\\');
    }
    result.append(part);
  }
  return result;
}

VfsStatus VirtualFileSystem::MountDevice(std::unique_ptr<VfsDevice> device) {
  if (device == nullptr) {
    return VfsStatus::kInvalidPath;
  }
  const std::string norm_mount = NormalizePath(device->MountPath());
  if (norm_mount.empty()) {
    return VfsStatus::kInvalidPath;
  }
  device->SetMountPath(norm_mount);

  if (!device->is_mounted()) {
    const VfsStatus status = device->Mount();
    if (status != VfsStatus::kSuccess) {
      return status;
    }
  }

  const std::string mount_key = detail::ToLowerAscii(norm_mount);
  std::scoped_lock lock(mutex_);
  for (auto& existing : devices_) {
    if (NormalizeMountKey(existing->MountPath()) == mount_key) {
      existing = std::move(device);
      return VfsStatus::kSuccess;
    }
  }
  devices_.push_back(std::move(device));
  return VfsStatus::kSuccess;
}

VfsStatus VirtualFileSystem::MountDevice(std::string_view mount_path,
                                         std::unique_ptr<VfsDevice> device) {
  if (device == nullptr) {
    return VfsStatus::kInvalidPath;
  }
  device->SetMountPath(mount_path);
  return MountDevice(std::move(device));
}

VfsStatus VirtualFileSystem::UnmountDevice(std::string_view mount_path) {
  const std::string mount_key = NormalizeMountKey(mount_path);
  if (mount_key.empty()) {
    return VfsStatus::kInvalidPath;
  }

  std::scoped_lock lock(mutex_);
  const auto it =
      std::ranges::find_if(devices_, [&mount_key](const std::unique_ptr<VfsDevice>& dev) {
        return NormalizeMountKey(dev->MountPath()) == mount_key;
      });
  if (it == devices_.end()) {
    return VfsStatus::kNotFound;
  }
  devices_.erase(it);
  return VfsStatus::kSuccess;
}

VfsDevice* VirtualFileSystem::FindDevice(std::string_view path) const {
  std::scoped_lock lock(mutex_);
  const std::string resolved = ResolveSymbolicLinksLocked(path);
  return MatchDeviceLocked(resolved).first;
}

std::vector<VfsDevice*> VirtualFileSystem::MountedDevices() const {
  std::scoped_lock lock(mutex_);
  std::vector<VfsDevice*> result;
  result.reserve(devices_.size());
  for (const auto& dev : devices_) {
    result.push_back(dev.get());
  }
  return result;
}

bool VirtualFileSystem::RegisterSymbolicLink(std::string_view link, std::string_view target) {
  const std::string norm_link = detail::ToLowerAscii(NormalizePath(link));
  const std::string norm_target = NormalizePath(target);
  if (norm_link.empty() || norm_target.empty()) {
    return false;
  }

  std::scoped_lock lock(mutex_);
  for (auto& entry : symlinks_) {
    if (entry.link == norm_link) {
      entry.target = norm_target;
      return true;
    }
  }
  symlinks_.push_back(SymlinkEntry{.link = norm_link, .target = norm_target});
  return true;
}

bool VirtualFileSystem::UnregisterSymbolicLink(std::string_view link) {
  const std::string norm_link = detail::ToLowerAscii(NormalizePath(link));
  std::scoped_lock lock(mutex_);
  const auto it = std::ranges::find_if(
      symlinks_, [&norm_link](const SymlinkEntry& entry) { return entry.link == norm_link; });
  if (it == symlinks_.end()) {
    return false;
  }
  symlinks_.erase(it);
  return true;
}

std::string VirtualFileSystem::ResolveSymbolicLinks(std::string_view path) const {
  std::scoped_lock lock(mutex_);
  return ResolveSymbolicLinksLocked(path);
}

std::string VirtualFileSystem::ResolveSymbolicLinksLocked(std::string_view path) const {
  std::string current = NormalizePath(path);
  constexpr std::size_t k_max_symlink_hops = 8U;

  for (std::size_t hop = 0U; hop < k_max_symlink_hops; ++hop) {
    const SymlinkEntry* best = nullptr;
    for (const auto& entry : symlinks_) {
      if (!detail::StartsWithIgnoreCaseAscii(current, entry.link)) {
        continue;
      }
      // Match boundary: exact match, or followed by '\', or link ends with ':'.
      const bool boundary_ok = (current.size() == entry.link.size()) ||
                               (current[entry.link.size()] == '\\') ||
                               (!entry.link.empty() && entry.link.back() == ':');
      if (!boundary_ok) {
        continue;
      }
      if (best == nullptr || entry.link.size() > best->link.size()) {
        best = &entry;
      }
    }
    if (best == nullptr) {
      break;
    }

    std::string_view remainder = std::string_view(current).substr(best->link.size());
    while (!remainder.empty() && remainder.front() == '\\') {
      remainder.remove_prefix(1U);
    }
    if (remainder.empty()) {
      current = best->target;
    } else {
      current = NormalizePath(detail::JoinRelativePath(best->target, remainder));
    }
  }
  return current;
}

std::pair<VfsDevice*, std::string> VirtualFileSystem::MatchDeviceLocked(
    std::string_view resolved_path) const {
  VfsDevice* best_device = nullptr;
  std::size_t best_len = 0U;

  for (const auto& dev : devices_) {
    const std::string& mp = dev->MountPath();
    if (!detail::StartsWithIgnoreCaseAscii(resolved_path, mp)) {
      continue;
    }
    const bool boundary_ok =
        (resolved_path.size() == mp.size()) || (resolved_path[mp.size()] == '\\');
    if (!boundary_ok) {
      continue;
    }
    if (mp.size() > best_len) {
      best_device = dev.get();
      best_len = mp.size();
    }
  }

  if (best_device == nullptr) {
    return {nullptr, {}};
  }

  std::string_view remainder = resolved_path.substr(best_len);
  while (!remainder.empty() && remainder.front() == '\\') {
    remainder.remove_prefix(1U);
  }
  return {best_device, std::string(remainder)};
}

VfsEntry* VirtualFileSystem::ResolvePath(std::string_view path) const {
  std::scoped_lock lock(mutex_);
  const std::string resolved = ResolveSymbolicLinksLocked(path);
  auto [device, rel_path] = MatchDeviceLocked(resolved);
  if (device == nullptr) {
    return nullptr;
  }
  return device->ResolvePath(rel_path);
}

VfsStatus VirtualFileSystem::OpenFile(std::string_view path, VfsFileAccess access,
                                      std::unique_ptr<VfsFile>* out_file) const {
  if (out_file != nullptr) {
    out_file->reset();
  }
  VfsEntry* entry = ResolvePath(path);
  if (entry == nullptr) {
    return VfsStatus::kNotFound;
  }
  return entry->Open(access, out_file);
}

VfsStatus VirtualFileSystem::ReadFileAll(std::string_view path,
                                         std::vector<std::byte>* out_data) const {
  VfsEntry* entry = ResolvePath(path);
  if (entry == nullptr) {
    return VfsStatus::kNotFound;
  }
  return entry->ReadAll(out_data);
}

VfsStatus VirtualFileSystem::CreateEntry(std::string_view path, VfsAttributes attributes,
                                         VfsEntry** out_entry) const {
  if (out_entry != nullptr) {
    *out_entry = nullptr;
  }
  std::scoped_lock lock(mutex_);
  const std::string resolved = ResolveSymbolicLinksLocked(path);
  auto [device, rel_path] = MatchDeviceLocked(resolved);
  if (device == nullptr) {
    return VfsStatus::kNotFound;
  }
  return device->CreateEntry(rel_path, attributes, out_entry);
}

VfsStatus VirtualFileSystem::DeleteEntry(std::string_view path) const {
  std::scoped_lock lock(mutex_);
  const std::string resolved = ResolveSymbolicLinksLocked(path);
  auto [device, rel_path] = MatchDeviceLocked(resolved);
  if (device == nullptr) {
    return VfsStatus::kNotFound;
  }
  return device->DeleteEntry(rel_path);
}

std::uint64_t VirtualFileSystem::RegisterDiscChangeCallback(DiscChangeCallback callback) {
  std::scoped_lock lock(mutex_);
  const std::uint64_t token = next_callback_token_++;
  disc_callbacks_.push_back(CallbackEntry{.token = token, .callback = std::move(callback)});
  return token;
}

bool VirtualFileSystem::UnregisterDiscChangeCallback(std::uint64_t token) {
  std::scoped_lock lock(mutex_);
  const auto it = std::ranges::find_if(
      disc_callbacks_, [token](const CallbackEntry& entry) { return entry.token == token; });
  if (it == disc_callbacks_.end()) {
    return false;
  }
  disc_callbacks_.erase(it);
  return true;
}

VfsStatus VirtualFileSystem::SwapDisc(std::unique_ptr<VfsDevice> new_device) {
  if (new_device == nullptr) {
    return VfsStatus::kInvalidPath;
  }
  new_device->SetMountPath(kCdromDevicePath);
  if (!new_device->is_mounted()) {
    const VfsStatus mount_status = new_device->Mount();
    if (mount_status != VfsStatus::kSuccess) {
      return mount_status;
    }
  }

  VfsDevice* mounted_raw = new_device.get();
  std::vector<DiscChangeCallback> callbacks_snapshot;
  std::uint64_t generation = 0U;

  {
    std::scoped_lock lock(mutex_);
    const std::string cdrom_key = NormalizeMountKey(kCdromDevicePath);
    bool replaced = false;
    for (auto& existing : devices_) {
      if (NormalizeMountKey(existing->MountPath()) == cdrom_key) {
        existing = std::move(new_device);
        replaced = true;
        break;
      }
    }
    if (!replaced) {
      devices_.push_back(std::move(new_device));
    }

    // Ensure standard disc symlinks stay aligned to \Device\Cdrom0.
    const auto ensure_link = [this](std::string_view link_name) {
      for (auto& s : symlinks_) {
        if (s.link == link_name) {
          s.target = std::string(kCdromDevicePath);
          return;
        }
      }
      symlinks_.push_back(
          SymlinkEntry{.link = std::string(link_name), .target = std::string(kCdromDevicePath)});
    };
    ensure_link("game:");
    ensure_link("d:");

    generation = ++disc_swap_generation_;
    callbacks_snapshot.reserve(disc_callbacks_.size());
    for (const auto& cb : disc_callbacks_) {
      if (cb.callback) {
        callbacks_snapshot.push_back(cb.callback);
      }
    }
  }

  for (const auto& cb : callbacks_snapshot) {
    cb(kCdromDevicePath, mounted_raw, generation);
  }
  return VfsStatus::kSuccess;
}

std::uint64_t VirtualFileSystem::disc_swap_generation() const noexcept {
  std::scoped_lock lock(mutex_);
  return disc_swap_generation_;
}

AutoMountResult VirtualFileSystem::AutoMountPackage(const std::filesystem::path& path,
                                                    std::string_view mount_path,
                                                    bool host_dir_read_only) {
  AutoMountResult result{};
  result.mount_path = NormalizePath(mount_path);
  result.format = DetectPackageFormat(path);

  std::unique_ptr<VfsDevice> device;
  switch (result.format) {
    case PackageFormat::kHostDirectory:
      device = std::make_unique<HostPathDevice>(result.mount_path, path, host_dir_read_only);
      break;
    case PackageFormat::kDiscImage:
      device = std::make_unique<DiscImageDevice>(result.mount_path, path);
      break;
    case PackageFormat::kZArchive:
      device = std::make_unique<DiscZArchiveDevice>(result.mount_path, path);
      break;
    case PackageFormat::kStfs:
      device = std::make_unique<StfsContainerDevice>(result.mount_path, path);
      break;
    case PackageFormat::kSvod:
      device = std::make_unique<XContentContainerDevice>(result.mount_path, path);
      break;
    case PackageFormat::kUnknown: {
      std::error_code ec;
      result.status =
          std::filesystem::exists(path, ec) ? VfsStatus::kInvalidFormat : VfsStatus::kNotFound;
      return result;
    }
  }

  VfsDevice* raw = device.get();
  result.status = MountDevice(std::move(device));
  if (result.status == VfsStatus::kSuccess) {
    result.device = raw;
    result.format_name = std::string(raw->FormatName());
  }
  return result;
}

void VirtualFileSystem::DumpMountTable(std::ostream& out) const {
  std::scoped_lock lock(mutex_);
  out << "=== VFS Mount Table ===\n";
  for (const auto& dev : devices_) {
    out << "  " << dev->MountPath() << " -> " << dev->DeviceName() << " [" << dev->FormatName()
        << "]" << (dev->IsReadOnly() ? " (RO)" : " (RW)") << "\n";
  }
  out << "=== Symbolic Links ===\n";
  for (const auto& link : symlinks_) {
    out << "  " << link.link << " -> " << link.target << "\n";
  }
}

}  // namespace xmetal::vfs
