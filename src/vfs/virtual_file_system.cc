// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/vfs/virtual_file_system.h"

#include "xello/vfs/disc_image_device.h"
#include "xello/vfs/host_path_device.h"
#include "xello/vfs/overlay_device.h"
#include "xello/vfs/stfs_container_device.h"
#include "xello/vfs/xcontent_device.h"
#include "xello/vfs/zarchive_device.h"

#include "gdfx_parser.h"
#include "vfs_util.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fcntl.h>
#include <ranges>
#include <sys/stat.h>
#include <utility>
#include <vector>

namespace xello::vfs {

namespace detail {

struct VfsDeviceAnchor {
  mutable std::shared_mutex mutex;
  std::weak_ptr<VfsDevice> weak_device;
  bool managed = false;
  std::atomic<bool> alive{true};
};

}  // namespace detail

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

[[nodiscard]] std::unique_ptr<VfsDevice> CreatePackageDevice(PackageFormat format,
                                                             std::string_view mount_path,
                                                             const std::filesystem::path& path,
                                                             bool host_dir_read_only) {
  switch (format) {
    case PackageFormat::kHostDirectory:
      return std::make_unique<HostPathDevice>(mount_path, path, host_dir_read_only);
    case PackageFormat::kDiscImage:
      return std::make_unique<DiscImageDevice>(mount_path, path);
    case PackageFormat::kZArchive:
      return std::make_unique<DiscZArchiveDevice>(mount_path, path);
    case PackageFormat::kStfs:
      return std::make_unique<StfsContainerDevice>(mount_path, path);
    case PackageFormat::kSvod:
      return std::make_unique<XContentContainerDevice>(mount_path, path);
    case PackageFormat::kUnknown:
      return nullptr;
  }
  return nullptr;
}

}  // namespace

// ============================================================================
// VfsFile
// ============================================================================

VfsFile::VfsFile(VfsEntry* entry, VfsFileAccess access) noexcept
    : VfsFile(entry, nullptr, nullptr, access) {}

VfsFile::VfsFile(VfsEntry* entry, std::shared_ptr<VfsEntry> retained_entry,
                 std::shared_ptr<VfsDevice> retained_device, VfsFileAccess access) noexcept
    : retained_device_(std::move(retained_device)),
      retained_entry_(std::move(retained_entry)),
      entry_(entry != nullptr ? entry : retained_entry_.get()),
      access_(access) {
  if (retained_entry_ == nullptr && entry_ != nullptr) {
    retained_entry_ = entry_->shared_self();
  }
  if (retained_device_ == nullptr && entry_ != nullptr) {
    retained_device_ = entry_->device_shared();
  }
}

VfsFile::~VfsFile() = default;

// ============================================================================
// VfsEntry
// ============================================================================

VfsEntry::VfsEntry(VfsDevice* device, VfsEntry* parent, std::string path)
    : device_(device),
      device_anchor_((device != nullptr) ? device->anchor() : nullptr),
      parent_(parent),
      weak_parent_((parent != nullptr) ? parent->weak_from_this() : std::weak_ptr<VfsEntry>{}),
      path_(std::move(path)) {
  if (!path_.empty()) {
    const std::size_t slash = path_.find_last_of("\\/");
    if (slash == std::string::npos) {
      name_ = path_;
    } else {
      name_ = path_.substr(slash + 1U);
    }
  }
}

VfsEntry::~VfsEntry() = default;

void VfsEntry::RelocateLocked(VfsEntry* new_parent, std::string new_path) {
  parent_ = new_parent;
  weak_parent_ = (new_parent != nullptr) ? new_parent->weak_from_this() : std::weak_ptr<VfsEntry>{};
  path_ = std::move(new_path);
  if (path_.empty()) {
    name_.clear();
  } else {
    const std::size_t slash = path_.find_last_of("\\/");
    if (slash == std::string::npos) {
      name_ = path_;
    } else {
      name_ = path_.substr(slash + 1U);
    }
  }
}

VfsDevice* VfsEntry::device() const noexcept {
  if (device_ == nullptr) {
    return nullptr;
  }
  if (device_anchor_ != nullptr && !device_anchor_->alive.load(std::memory_order_acquire)) {
    return nullptr;
  }
  return device_;
}

std::shared_ptr<VfsDevice> VfsEntry::device_shared() const noexcept {
  if (device_anchor_ == nullptr) {
    return nullptr;
  }
  try {
    std::shared_lock lock(device_anchor_->mutex);
    if (!device_anchor_->managed) {
      return nullptr;
    }
    return device_anchor_->weak_device.lock();
  } catch (...) {
    return nullptr;
  }
}

LockedVfsDevice VfsEntry::LockDevice() const noexcept {
  if (device_ == nullptr) {
    return {};
  }
  if (device_anchor_ == nullptr) {
    return LockedVfsDevice{.owner = nullptr, .raw = device_};
  }
  try {
    std::shared_lock lock(device_anchor_->mutex);
    if (!device_anchor_->managed) {
      if (!device_anchor_->alive.load(std::memory_order_acquire)) {
        return {};
      }
      return LockedVfsDevice{.owner = nullptr, .raw = device_};
    }
    std::shared_ptr<VfsDevice> pinned = device_anchor_->weak_device.lock();
    if (!pinned) {
      return {};
    }
    VfsDevice* raw = pinned.get();
    return LockedVfsDevice{.owner = std::move(pinned), .raw = raw};
  } catch (...) {
    return {};
  }
}

std::string VfsEntry::absolute_path() const {
  const LockedVfsDevice dev_lock = LockDevice();
  std::string base = dev_lock ? dev_lock.raw->MountPath() : std::string{};
  if (path_.empty()) {
    return base;
  }
  if (base.empty()) {
    return path_;
  }
  return detail::JoinRelativePath(base, path_);
}

std::vector<std::shared_ptr<VfsEntry>> VfsEntry::children() const {
  std::scoped_lock lock(children_mutex_);
  return children_;
}

std::shared_ptr<VfsEntry> VfsEntry::GetChildShared(std::string_view name) {
  std::scoped_lock lock(children_mutex_);
  for (const auto& child : children_) {
    if (detail::EqualsIgnoreCaseAscii(child->name(), name)) {
      return child;
    }
  }
  return nullptr;
}

std::shared_ptr<const VfsEntry> VfsEntry::GetChildShared(std::string_view name) const {
  std::scoped_lock lock(children_mutex_);
  for (const auto& child : children_) {
    if (detail::EqualsIgnoreCaseAscii(child->name(), name)) {
      return child;
    }
  }
  return nullptr;
}

VfsEntry* VfsEntry::GetChild(std::string_view name) {
  return GetChildShared(name).get();
}

const VfsEntry* VfsEntry::GetChild(std::string_view name) const {
  return GetChildShared(name).get();
}

std::shared_ptr<VfsEntry> VfsEntry::ResolvePathShared(std::string_view relative_path) {
  std::shared_ptr<VfsEntry> current = shared_self();
  if (!current) {
    return nullptr;
  }
  const std::vector<std::string_view> components = detail::SplitPathComponents(relative_path);
  for (const std::string_view part : components) {
    if (part == ".") {
      continue;
    }
    if (part == "..") {
      if (current->parent_ != nullptr) {
        std::shared_ptr<VfsEntry> parent_sp = current->parent_shared();
        if (!parent_sp) {
          return nullptr;
        }
        current = std::move(parent_sp);
      }
      continue;
    }
    if (!current->is_directory()) {
      return nullptr;
    }
    current = current->GetChildShared(part);
    if (!current) {
      return nullptr;
    }
  }
  return current;
}

std::shared_ptr<const VfsEntry> VfsEntry::ResolvePathShared(std::string_view relative_path) const {
  std::shared_ptr<const VfsEntry> current = shared_self();
  if (!current) {
    return nullptr;
  }
  const std::vector<std::string_view> components = detail::SplitPathComponents(relative_path);
  for (const std::string_view part : components) {
    if (part == ".") {
      continue;
    }
    if (part == "..") {
      if (current->parent_ != nullptr) {
        std::shared_ptr<const VfsEntry> parent_sp = current->parent_shared();
        if (!parent_sp) {
          return nullptr;
        }
        current = std::move(parent_sp);
      }
      continue;
    }
    if (!current->is_directory()) {
      return nullptr;
    }
    current = current->GetChildShared(part);
    if (!current) {
      return nullptr;
    }
  }
  return current;
}

VfsEntry* VfsEntry::ResolvePath(std::string_view relative_path) {
  if (shared_self()) {
    return ResolvePathShared(relative_path).get();
  }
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
  if (shared_self()) {
    return ResolvePathShared(relative_path).get();
  }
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
  out_data->resize(static_cast<std::size_t>(size()));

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

VfsStatus VfsEntry::CreateEntryShared(std::string_view name, VfsAttributes attributes,
                                      std::shared_ptr<VfsEntry>* out_entry) {
  (void)name;
  (void)attributes;
  if (out_entry != nullptr) {
    out_entry->reset();
  }
  return VfsStatus::kReadOnly;
}

VfsStatus VfsEntry::CreateEntry(std::string_view name, VfsAttributes attributes,
                                VfsEntry** out_entry) {
  std::shared_ptr<VfsEntry> created;
  const VfsStatus status = CreateEntryShared(name, attributes, &created);
  if (out_entry != nullptr) {
    *out_entry = (status == VfsStatus::kSuccess) ? created.get() : nullptr;
  }
  return status;
}

VfsStatus VfsEntry::Delete() {
  return VfsStatus::kReadOnly;
}

void VfsEntry::DumpTree(std::ostream& out, std::size_t indent) const {
  for (std::size_t i = 0; i < indent; ++i) {
    out << "  ";
  }
  if (name_.empty()) {
    const LockedVfsDevice dev_lock = LockDevice();
    out << (dev_lock ? dev_lock.raw->MountPath() : "\\") << " [DIR]\n";
  } else if (is_directory()) {
    out << name_ << "/ [DIR]\n";
  } else {
    out << name_ << " (" << size() << " bytes)\n";
  }
  const std::vector<std::shared_ptr<VfsEntry>> snapshot = children();
  for (const auto& child : snapshot) {
    child->DumpTree(out, indent + 1U);
  }
}

VfsEntry* VfsEntry::AddChild(std::shared_ptr<VfsEntry> child) {
  VfsEntry* raw = child.get();
  std::scoped_lock lock(children_mutex_);
  children_.push_back(std::move(child));
  return raw;
}

std::shared_ptr<VfsEntry> VfsEntry::AddChildIfMissing(std::shared_ptr<VfsEntry> child,
                                                      bool* out_inserted) {
  if (out_inserted != nullptr) {
    *out_inserted = false;
  }
  if (!child) {
    return nullptr;
  }
  std::scoped_lock lock(children_mutex_);
  for (const auto& existing : children_) {
    if (detail::EqualsIgnoreCaseAscii(existing->name(), child->name())) {
      return existing;
    }
  }
  children_.push_back(child);
  if (out_inserted != nullptr) {
    *out_inserted = true;
  }
  return child;
}

bool VfsEntry::RemoveChild(const VfsEntry* child) {
  std::shared_ptr<VfsEntry> removed;
  {
    std::scoped_lock lock(children_mutex_);
    const auto it = std::ranges::find_if(
        children_,
        [child](const std::shared_ptr<VfsEntry>& entry) { return entry.get() == child; });
    if (it == children_.end()) {
      return false;
    }
    removed = std::move(*it);
    children_.erase(it);
  }
  return true;
}

// ============================================================================
// VfsDevice
// ============================================================================

VfsDevice::VfsDevice(std::string_view mount_path)
    : mount_path_(VirtualFileSystem::NormalizePath(mount_path)),
      anchor_(std::make_shared<detail::VfsDeviceAnchor>()) {}

VfsDevice::~VfsDevice() {
  if (anchor_ != nullptr) {
    anchor_->alive.store(false, std::memory_order_release);
  }
}

void VfsDevice::BindSharedOwner(const std::shared_ptr<VfsDevice>& owner) noexcept {
  if (!owner || anchor_ == nullptr) {
    return;
  }
  try {
    std::unique_lock lock(anchor_->mutex);
    anchor_->weak_device = owner;
    anchor_->managed = true;
  } catch (...) {
    return;
  }
}

void VfsDevice::set_mounted(bool mounted) noexcept {
  if (mounted) {
    if (const std::shared_ptr<VfsDevice> self = shared_self()) {
      BindSharedOwner(self);
    }
  }
  is_mounted_.store(mounted, std::memory_order_release);
}

std::shared_ptr<VfsEntry> VfsDevice::root_entry_shared() const noexcept {
  try {
    std::scoped_lock lock(root_mutex_);
    return root_entry_;
  } catch (...) {
    return nullptr;
  }
}

void VfsDevice::set_root_entry(std::shared_ptr<VfsEntry> root) noexcept {
  std::shared_ptr<VfsEntry> old_root;
  try {
    std::scoped_lock lock(root_mutex_);
    old_root = std::move(root_entry_);
    root_entry_ = std::move(root);
    root_entry_raw_.store(root_entry_.get(), std::memory_order_release);
  } catch (...) {
    return;
  }
  old_root.reset();
}

void VfsDevice::SetMountPath(std::string_view mount_path) {
  mount_path_ = VirtualFileSystem::NormalizePath(mount_path);
}

std::shared_ptr<VfsEntry> VfsDevice::ResolvePathShared(std::string_view relative_path) {
  const std::shared_ptr<VfsEntry> root = root_entry_shared();
  if (!is_mounted() || !root) {
    return nullptr;
  }
  return root->ResolvePathShared(relative_path);
}

std::shared_ptr<const VfsEntry> VfsDevice::ResolvePathShared(std::string_view relative_path) const {
  const std::shared_ptr<VfsEntry> root = root_entry_shared();
  if (!is_mounted() || !root) {
    return nullptr;
  }
  return static_cast<const VfsEntry*>(root.get())->ResolvePathShared(relative_path);
}

VfsEntry* VfsDevice::ResolvePath(std::string_view relative_path) {
  return ResolvePathShared(relative_path).get();
}

const VfsEntry* VfsDevice::ResolvePath(std::string_view relative_path) const {
  return ResolvePathShared(relative_path).get();
}

VfsStatus VfsDevice::CreateEntryShared(std::string_view relative_path, VfsAttributes attributes,
                                       std::shared_ptr<VfsEntry>* out_entry) {
  if (out_entry != nullptr) {
    out_entry->reset();
  }
  const std::shared_ptr<VfsEntry> root = root_entry_shared();
  if (!is_mounted() || !root) {
    return VfsStatus::kNotMounted;
  }
  if (IsReadOnly()) {
    return VfsStatus::kReadOnly;
  }

  const std::vector<std::string_view> parts = detail::SplitPathComponents(relative_path);
  if (parts.empty()) {
    return VfsStatus::kInvalidPath;
  }

  std::shared_ptr<VfsEntry> parent = root;
  for (std::size_t i = 0; i + 1U < parts.size(); ++i) {
    parent = parent->GetChildShared(parts[i]);
    if (!parent) {
      return VfsStatus::kNotFound;
    }
    if (!parent->is_directory()) {
      return VfsStatus::kNotADirectory;
    }
  }

  return parent->CreateEntryShared(parts.back(), attributes, out_entry);
}

VfsStatus VfsDevice::CreateEntry(std::string_view relative_path, VfsAttributes attributes,
                                 VfsEntry** out_entry) {
  std::shared_ptr<VfsEntry> created;
  const VfsStatus status = CreateEntryShared(relative_path, attributes, &created);
  if (out_entry != nullptr) {
    *out_entry = (status == VfsStatus::kSuccess) ? created.get() : nullptr;
  }
  return status;
}

VfsStatus VfsDevice::DeleteEntry(std::string_view relative_path) {
  const std::shared_ptr<VfsEntry> root = root_entry_shared();
  if (!is_mounted() || !root) {
    return VfsStatus::kNotMounted;
  }
  if (IsReadOnly()) {
    return VfsStatus::kReadOnly;
  }
  const std::shared_ptr<VfsEntry> entry = root->ResolvePathShared(relative_path);
  if (!entry) {
    return VfsStatus::kNotFound;
  }
  if (entry == root) {
    return VfsStatus::kAccessDenied;
  }
  return entry->Delete();
}

VfsStatus VfsDevice::RenameEntry(std::string_view src_relative_path,
                                 std::string_view dst_relative_path, bool replace_if_exists) {
  (void)src_relative_path;
  (void)dst_relative_path;
  (void)replace_if_exists;
  if (!is_mounted()) {
    return VfsStatus::kNotMounted;
  }
  return IsReadOnly() ? VfsStatus::kReadOnly : VfsStatus::kNotSupported;
}

void VfsDevice::DumpTree(std::ostream& out) const {
  if (const std::shared_ptr<VfsEntry> root = root_entry_shared()) {
    root->DumpTree(out, 0U);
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

  detail::UniqueFd fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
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

VfsStatus VirtualFileSystem::MountDeviceShared(std::shared_ptr<VfsDevice> shared_device) {
  if (shared_device == nullptr) {
    return VfsStatus::kInvalidPath;
  }
  const std::string norm_mount = NormalizePath(shared_device->MountPath());
  if (norm_mount.empty()) {
    return VfsStatus::kInvalidPath;
  }
  shared_device->SetMountPath(norm_mount);
  shared_device->BindSharedOwner(shared_device);

  if (!shared_device->is_mounted()) {
    const VfsStatus status = shared_device->Mount();
    if (status != VfsStatus::kSuccess) {
      return status;
    }
  }

  const std::string mount_key = detail::ToLowerAscii(norm_mount);
  const std::string cdrom_key = NormalizeMountKey(kCdromDevicePath);
  const std::string update_key = NormalizeMountKey(kUpdateDevicePath);
  std::shared_ptr<VfsDevice> replaced_device;
  std::vector<std::shared_ptr<VfsDevice>> stale_devices;
  {
    std::unique_lock lock(mutex_);
    if (mount_key == update_key) {
      for (auto& old_tu : tu_overlays_) {
        stale_devices.push_back(std::move(old_tu));
      }
      tu_overlays_.clear();
      update_overlay_managed_ = false;
    }
    for (auto& existing : devices_) {
      if (NormalizeMountKey(existing->MountPath()) == mount_key) {
        replaced_device = std::move(existing);
        existing = std::move(shared_device);
        break;
      }
    }
    if (shared_device != nullptr) {
      devices_.push_back(std::move(shared_device));
    }
    if (mount_key == cdrom_key || mount_key == update_key) {
      RebuildOverlayViewsLocked(&stale_devices);
    }
  }
  return VfsStatus::kSuccess;
}

VfsStatus VirtualFileSystem::MountDevice(std::unique_ptr<VfsDevice> device) {
  if (device == nullptr) {
    return VfsStatus::kInvalidPath;
  }
  return MountDeviceShared(std::shared_ptr<VfsDevice>(std::move(device)));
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

  const std::string cdrom_key = NormalizeMountKey(kCdromDevicePath);
  const std::string update_key = NormalizeMountKey(kUpdateDevicePath);
  std::shared_ptr<VfsDevice> removed_device;
  std::vector<std::shared_ptr<VfsDevice>> stale_devices;
  {
    std::unique_lock lock(mutex_);
    const auto it =
        std::ranges::find_if(devices_, [&mount_key](const std::shared_ptr<VfsDevice>& dev) {
          return NormalizeMountKey(dev->MountPath()) == mount_key;
        });
    if (it == devices_.end()) {
      return VfsStatus::kNotFound;
    }
    removed_device = std::move(*it);
    devices_.erase(it);
    if (mount_key == update_key) {
      for (auto& old_tu : tu_overlays_) {
        stale_devices.push_back(std::move(old_tu));
      }
      tu_overlays_.clear();
      update_overlay_managed_ = false;
    }
    if (mount_key == cdrom_key || mount_key == update_key) {
      RebuildOverlayViewsLocked(&stale_devices);
    }
  }
  return VfsStatus::kSuccess;
}

void VirtualFileSystem::RebuildOverlayViewsLocked(
    std::vector<std::shared_ptr<VfsDevice>>* out_stale_devices) {
  const std::string cdrom_key = NormalizeMountKey(kCdromDevicePath);
  const std::string update_key = NormalizeMountKey(kUpdateDevicePath);

  const auto stash = [out_stale_devices](std::shared_ptr<VfsDevice> dev) {
    if (dev != nullptr && out_stale_devices != nullptr) {
      out_stale_devices->push_back(std::move(dev));
    }
  };

  // 1. Synchronize \Device\Update0 in `devices_` when Title Update overlays are managed via
  //    MountTitleUpdateOverlay / ClearTitleUpdateOverlays.
  if (!tu_overlays_.empty()) {
    std::vector<std::shared_ptr<VfsDevice>> tu_priority;
    tu_priority.reserve(tu_overlays_.size());
    for (const auto& tu_overlay : std::views::reverse(tu_overlays_)) {
      if (tu_overlay != nullptr && tu_overlay->is_mounted()) {
        tu_priority.push_back(tu_overlay);
      }
    }

    std::shared_ptr<VfsDevice> update_mount_dev;
    if (tu_priority.size() == 1U) {
      update_mount_dev = tu_priority.front();
    } else if (tu_priority.size() > 1U) {
      auto merged_update = std::make_shared<OverlayDevice>(kUpdateDevicePath, tu_priority);
      merged_update->BindSharedOwner(merged_update);
      if (merged_update->Mount() == VfsStatus::kSuccess) {
        update_mount_dev = std::move(merged_update);
      }
    }

    if (update_mount_dev != nullptr) {
      bool replaced = false;
      for (auto& existing : devices_) {
        if (NormalizeMountKey(existing->MountPath()) == update_key) {
          if (existing.get() != update_mount_dev.get()) {
            stash(std::move(existing));
            existing = update_mount_dev;
          }
          replaced = true;
          break;
        }
      }
      if (!replaced) {
        devices_.push_back(update_mount_dev);
      }
      update_overlay_managed_ = true;
    }
  } else if (update_overlay_managed_) {
    const auto it =
        std::ranges::find_if(devices_, [&update_key](const std::shared_ptr<VfsDevice>& dev) {
          return NormalizeMountKey(dev->MountPath()) == update_key;
        });
    if (it != devices_.end()) {
      stash(std::move(*it));
      devices_.erase(it);
    }
    update_overlay_managed_ = false;
  }

  // 2. Collect effective Title Update layers (highest priority -> lowest priority).
  std::vector<std::shared_ptr<VfsDevice>> effective_tu_layers;
  effective_tu_layers.reserve(tu_overlays_.size() + 1U);
  for (const auto& tu_overlay : std::views::reverse(tu_overlays_)) {
    if (tu_overlay != nullptr && tu_overlay->is_mounted()) {
      effective_tu_layers.push_back(tu_overlay);
    }
  }
  if (!update_overlay_managed_) {
    for (const auto& dev : devices_) {
      if (NormalizeMountKey(dev->MountPath()) == update_key && dev->is_mounted()) {
        effective_tu_layers.push_back(dev);
        break;
      }
    }
  }

  // 3. Rebuild merged \Device\Cdrom0 overlay view whenever >= 1 TU layer is active.
  if (effective_tu_layers.empty()) {
    if (cdrom_overlay_view_ != nullptr) {
      stash(std::move(cdrom_overlay_view_));
      cdrom_overlay_view_.reset();
    }
    return;
  }

  std::shared_ptr<VfsDevice> base_cdrom;
  for (const auto& dev : devices_) {
    if (NormalizeMountKey(dev->MountPath()) == cdrom_key && dev->is_mounted()) {
      base_cdrom = dev;
      break;
    }
  }

  std::vector<std::shared_ptr<VfsDevice>> cdrom_layers = std::move(effective_tu_layers);
  if (base_cdrom != nullptr) {
    cdrom_layers.push_back(std::move(base_cdrom));
  }

  auto merged_cdrom = std::make_shared<OverlayDevice>(kCdromDevicePath, std::move(cdrom_layers));
  merged_cdrom->BindSharedOwner(merged_cdrom);
  if (merged_cdrom->Mount() == VfsStatus::kSuccess) {
    if (cdrom_overlay_view_ != nullptr) {
      stash(std::move(cdrom_overlay_view_));
    }
    cdrom_overlay_view_ = std::move(merged_cdrom);
  } else if (cdrom_overlay_view_ != nullptr) {
    stash(std::move(cdrom_overlay_view_));
    cdrom_overlay_view_.reset();
  }
}

VfsStatus VirtualFileSystem::MountTitleUpdateOverlay(std::unique_ptr<VfsDevice> tu_device) {
  if (tu_device == nullptr) {
    return VfsStatus::kInvalidPath;
  }
  std::shared_ptr<VfsDevice> shared_tu(std::move(tu_device));
  shared_tu->SetMountPath(kUpdateDevicePath);
  shared_tu->BindSharedOwner(shared_tu);
  if (!shared_tu->is_mounted()) {
    const VfsStatus status = shared_tu->Mount();
    if (status != VfsStatus::kSuccess) {
      return status;
    }
  }

  std::vector<std::shared_ptr<VfsDevice>> stale_devices;
  {
    std::unique_lock lock(mutex_);
    tu_overlays_.push_back(std::move(shared_tu));
    bool found_update_link = false;
    for (auto& s : symlinks_) {
      if (s.link == "update:") {
        s.target = std::string(kUpdateDevicePath);
        found_update_link = true;
        break;
      }
    }
    if (!found_update_link) {
      symlinks_.push_back(
          SymlinkEntry{.link = "update:", .target = std::string(kUpdateDevicePath)});
    }
    RebuildOverlayViewsLocked(&stale_devices);
  }
  return VfsStatus::kSuccess;
}

void VirtualFileSystem::ClearTitleUpdateOverlays() {
  std::vector<std::shared_ptr<VfsDevice>> stale_devices;
  {
    std::unique_lock lock(mutex_);
    for (auto& old_tu : tu_overlays_) {
      stale_devices.push_back(std::move(old_tu));
    }
    tu_overlays_.clear();
    RebuildOverlayViewsLocked(&stale_devices);
  }
}

std::size_t VirtualFileSystem::TitleUpdateOverlayCount() const noexcept {
  try {
    std::shared_lock lock(mutex_);
    if (!tu_overlays_.empty()) {
      return tu_overlays_.size();
    }
    const std::string update_key = NormalizeMountKey(kUpdateDevicePath);
    for (const auto& dev : devices_) {
      if (NormalizeMountKey(dev->MountPath()) == update_key && dev->is_mounted()) {
        return 1U;
      }
    }
    return 0U;
  } catch (...) {
    return 0U;
  }
}

std::shared_ptr<VfsDevice> VirtualFileSystem::FindDeviceShared(std::string_view path) const {
  std::shared_lock lock(mutex_);
  const std::string resolved = ResolveSymbolicLinksLocked(path);
  return MatchDeviceLocked(resolved, /*require_base_mount=*/true).first;
}

VfsDevice* VirtualFileSystem::FindDevice(std::string_view path) const {
  return FindDeviceShared(path).get();
}

std::vector<VfsDevice*> VirtualFileSystem::MountedDevices() const {
  std::shared_lock lock(mutex_);
  std::vector<VfsDevice*> result;
  result.reserve(devices_.size());
  for (const auto& dev : devices_) {
    result.push_back(dev.get());
  }
  return result;
}

std::vector<std::shared_ptr<VfsDevice>> VirtualFileSystem::MountedDevicesShared() const {
  std::shared_lock lock(mutex_);
  return devices_;
}

bool VirtualFileSystem::RegisterSymbolicLink(std::string_view link, std::string_view target) {
  const std::string norm_link = detail::ToLowerAscii(NormalizePath(link));
  const std::string norm_target = NormalizePath(target);
  if (norm_link.empty() || norm_target.empty()) {
    return false;
  }

  std::unique_lock lock(mutex_);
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
  std::unique_lock lock(mutex_);
  const auto it = std::ranges::find_if(
      symlinks_, [&norm_link](const SymlinkEntry& entry) { return entry.link == norm_link; });
  if (it == symlinks_.end()) {
    return false;
  }
  symlinks_.erase(it);
  return true;
}

std::string VirtualFileSystem::ResolveSymbolicLinks(std::string_view path) const {
  std::shared_lock lock(mutex_);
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

std::pair<std::shared_ptr<VfsDevice>, std::string> VirtualFileSystem::MatchDeviceLocked(
    std::string_view resolved_path, bool require_base_mount) const {
  std::shared_ptr<VfsDevice> best_device;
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
      best_device = dev;
      best_len = mp.size();
    }
  }

  if (cdrom_overlay_view_ != nullptr && best_len <= kCdromDevicePath.size() &&
      detail::StartsWithIgnoreCaseAscii(resolved_path, kCdromDevicePath)) {
    const bool boundary_ok = (resolved_path.size() == kCdromDevicePath.size()) ||
                             (resolved_path[kCdromDevicePath.size()] == '\\');
    if (boundary_ok && (!require_base_mount || best_device != nullptr)) {
      best_device = cdrom_overlay_view_;
      best_len = kCdromDevicePath.size();
    }
  }

  if (!best_device) {
    return {nullptr, {}};
  }

  std::string_view remainder = resolved_path.substr(best_len);
  while (!remainder.empty() && remainder.front() == '\\') {
    remainder.remove_prefix(1U);
  }
  return {std::move(best_device), std::string(remainder)};
}

std::shared_ptr<VfsEntry> VirtualFileSystem::ResolvePathShared(std::string_view path) const {
  std::shared_lock lock(mutex_);
  const std::string resolved = ResolveSymbolicLinksLocked(path);
  auto [device, rel_path] = MatchDeviceLocked(resolved);
  if (!device) {
    return nullptr;
  }
  return device->ResolvePathShared(rel_path);
}

VfsEntry* VirtualFileSystem::ResolvePath(std::string_view path) const {
  return ResolvePathShared(path).get();
}

VfsStatus VirtualFileSystem::OpenFile(std::string_view path, VfsFileAccess access,
                                      std::unique_ptr<VfsFile>* out_file) const {
  if (out_file != nullptr) {
    out_file->reset();
  }
  std::shared_lock lock(mutex_);
  const std::string resolved = ResolveSymbolicLinksLocked(path);
  auto [device, rel_path] = MatchDeviceLocked(resolved);
  if (!device) {
    return VfsStatus::kNotFound;
  }
  const std::shared_ptr<VfsEntry> entry = device->ResolvePathShared(rel_path);
  if (!entry) {
    return VfsStatus::kNotFound;
  }
  return entry->Open(access, out_file);
}

VfsStatus VirtualFileSystem::ReadFileAll(std::string_view path,
                                         std::vector<std::byte>* out_data) const {
  if (out_data == nullptr) {
    return VfsStatus::kInvalidPath;
  }
  std::unique_ptr<VfsFile> file;
  const VfsStatus open_status = OpenFile(path, VfsFileAccess::kReadOnly, &file);
  if (open_status != VfsStatus::kSuccess || file == nullptr) {
    return open_status;
  }

  const std::uint64_t expected_size = (file->entry() != nullptr) ? file->entry()->size() : 0U;
  out_data->clear();
  out_data->resize(static_cast<std::size_t>(expected_size));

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

VfsStatus VirtualFileSystem::CreateEntryShared(std::string_view path, VfsAttributes attributes,
                                               std::shared_ptr<VfsEntry>* out_entry) const {
  if (out_entry != nullptr) {
    out_entry->reset();
  }
  std::shared_lock lock(mutex_);
  const std::string resolved = ResolveSymbolicLinksLocked(path);
  auto [device, rel_path] = MatchDeviceLocked(resolved);
  if (!device) {
    return VfsStatus::kNotFound;
  }
  return device->CreateEntryShared(rel_path, attributes, out_entry);
}

VfsStatus VirtualFileSystem::CreateEntry(std::string_view path, VfsAttributes attributes,
                                         VfsEntry** out_entry) const {
  std::shared_ptr<VfsEntry> created;
  const VfsStatus status = CreateEntryShared(path, attributes, &created);
  if (out_entry != nullptr) {
    *out_entry = (status == VfsStatus::kSuccess) ? created.get() : nullptr;
  }
  return status;
}

VfsStatus VirtualFileSystem::DeleteEntry(std::string_view path) const {
  std::shared_lock lock(mutex_);
  const std::string resolved = ResolveSymbolicLinksLocked(path);
  auto [device, rel_path] = MatchDeviceLocked(resolved);
  if (!device) {
    return VfsStatus::kNotFound;
  }
  return device->DeleteEntry(rel_path);
}

VfsStatus VirtualFileSystem::RenameEntry(std::string_view src_path, std::string_view dst_path,
                                         bool replace_if_exists) const {
  std::shared_ptr<VfsDevice> src_device;
  std::string src_rel;
  std::shared_ptr<VfsDevice> dst_device;
  std::string dst_rel;
  {
    std::shared_lock lock(mutex_);
    const std::string resolved_src = ResolveSymbolicLinksLocked(src_path);
    const std::string resolved_dst = ResolveSymbolicLinksLocked(dst_path);
    auto src_match = MatchDeviceLocked(resolved_src);
    auto dst_match = MatchDeviceLocked(resolved_dst);
    src_device = std::move(src_match.first);
    src_rel = std::move(src_match.second);
    dst_device = std::move(dst_match.first);
    dst_rel = std::move(dst_match.second);
  }
  if (!src_device || !dst_device) {
    return VfsStatus::kNotFound;
  }
  if (src_device.get() != dst_device.get()) {
    return VfsStatus::kNotSupported;
  }
  return src_device->RenameEntry(src_rel, dst_rel, replace_if_exists);
}

std::uint64_t VirtualFileSystem::RegisterDiscChangeCallback(DiscChangeCallback callback) {
  std::unique_lock lock(mutex_);
  const std::uint64_t token = next_callback_token_++;
  disc_callbacks_.push_back(CallbackEntry{.token = token, .callback = std::move(callback)});
  return token;
}

bool VirtualFileSystem::UnregisterDiscChangeCallback(std::uint64_t token) {
  bool erased = false;
  {
    std::unique_lock lock(mutex_);
    const auto it = std::ranges::find_if(
        disc_callbacks_, [token](const CallbackEntry& entry) { return entry.token == token; });
    if (it != disc_callbacks_.end()) {
      disc_callbacks_.erase(it);
      erased = true;
    }
  }
  if (!erased) {
    return false;
  }

  // Drain any in-flight SwapDisc callbacks running on other threads so callers can safely destroy
  // callback targets immediately after UnregisterDiscChangeCallback returns.
  const std::thread::id self_tid = std::this_thread::get_id();
  std::unique_lock wait_lock(callback_wait_mutex_);
  callback_wait_cv_.wait(wait_lock, [this, self_tid]() {
    if (active_disc_callbacks_ == 0U) {
      return true;
    }
    return std::ranges::find(active_callback_threads_, self_tid) != active_callback_threads_.end();
  });
  return true;
}

VfsStatus VirtualFileSystem::SwapDiscShared(const std::shared_ptr<VfsDevice>& shared_new) {
  if (shared_new == nullptr) {
    return VfsStatus::kInvalidPath;
  }
  shared_new->SetMountPath(kCdromDevicePath);
  shared_new->BindSharedOwner(shared_new);
  if (!shared_new->is_mounted()) {
    const VfsStatus mount_status = shared_new->Mount();
    if (mount_status != VfsStatus::kSuccess) {
      return mount_status;
    }
  }

  VfsDevice* mounted_raw = shared_new.get();
  std::shared_ptr<VfsDevice> replaced_old;
  std::vector<std::shared_ptr<VfsDevice>> stale_devices;
  std::vector<DiscChangeCallback> callbacks_snapshot;
  std::uint64_t generation = 0U;
  const std::thread::id self_tid = std::this_thread::get_id();

  {
    std::unique_lock lock(mutex_);
    const std::string cdrom_key = NormalizeMountKey(kCdromDevicePath);
    bool replaced = false;
    for (auto& existing : devices_) {
      if (NormalizeMountKey(existing->MountPath()) == cdrom_key) {
        replaced_old = std::move(existing);
        existing = shared_new;
        replaced = true;
        break;
      }
    }
    if (!replaced) {
      devices_.push_back(shared_new);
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

    // Preserve active Title Update overlays transparently across disc swaps.
    RebuildOverlayViewsLocked(&stale_devices);

    generation = disc_swap_generation_.fetch_add(1U, std::memory_order_acq_rel) + 1U;
    callbacks_snapshot.reserve(disc_callbacks_.size());
    for (const auto& cb : disc_callbacks_) {
      if (cb.callback) {
        callbacks_snapshot.push_back(cb.callback);
      }
    }

    if (!callbacks_snapshot.empty()) {
      std::scoped_lock wait_lock(callback_wait_mutex_);
      ++active_disc_callbacks_;
      active_callback_threads_.push_back(self_tid);
    }
  }

  // Drop old device and old overlay views outside mutex_ (still stays alive if any VfsFile retains
  // shared_ptr to them).
  replaced_old.reset();
  stale_devices.clear();

  if (!callbacks_snapshot.empty()) {
    struct CallbackDrainGuard {
      VirtualFileSystem* vfs;
      std::thread::id tid;
      ~CallbackDrainGuard() {
        try {
          {
            std::scoped_lock wait_lock(vfs->callback_wait_mutex_);
            const auto it = std::ranges::find(vfs->active_callback_threads_, tid);
            if (it != vfs->active_callback_threads_.end()) {
              vfs->active_callback_threads_.erase(it);
            }
            if (vfs->active_disc_callbacks_ > 0U) {
              --vfs->active_disc_callbacks_;
            }
          }
          vfs->callback_wait_cv_.notify_all();
        } catch (...) {
          vfs->callback_wait_cv_.notify_all();
        }
      }
    } drain_guard{.vfs = this, .tid = self_tid};

    for (const auto& cb : callbacks_snapshot) {
      cb(kCdromDevicePath, mounted_raw, generation);
    }
  }
  return VfsStatus::kSuccess;
}

VfsStatus VirtualFileSystem::SwapDisc(std::unique_ptr<VfsDevice> new_device) {
  if (new_device == nullptr) {
    return VfsStatus::kInvalidPath;
  }
  return SwapDiscShared(std::shared_ptr<VfsDevice>(std::move(new_device)));
}

AutoMountResult VirtualFileSystem::AutoSwapDiscPackage(const std::filesystem::path& path) {
  AutoMountResult result{};
  result.mount_path = std::string(kCdromDevicePath);
  result.format = DetectPackageFormat(path);

  std::unique_ptr<VfsDevice> device =
      CreatePackageDevice(result.format, result.mount_path, path, /*host_dir_read_only=*/true);
  if (device == nullptr) {
    std::error_code ec;
    result.status =
        std::filesystem::exists(path, ec) ? VfsStatus::kInvalidFormat : VfsStatus::kNotFound;
    return result;
  }

  std::shared_ptr<VfsDevice> shared_device(std::move(device));
  result.status = SwapDiscShared(shared_device);
  if (result.status == VfsStatus::kSuccess) {
    result.shared_device = std::move(shared_device);
    result.device = result.shared_device.get();
    result.format_name = std::string(result.device->FormatName());
  }
  return result;
}

std::uint64_t VirtualFileSystem::disc_swap_generation() const noexcept {
  return disc_swap_generation_.load(std::memory_order_acquire);
}

AutoMountResult VirtualFileSystem::AutoMountPackage(const std::filesystem::path& path,
                                                    std::string_view mount_path,
                                                    bool host_dir_read_only) {
  AutoMountResult result{};
  result.mount_path = NormalizePath(mount_path);
  result.format = DetectPackageFormat(path);

  std::unique_ptr<VfsDevice> device =
      CreatePackageDevice(result.format, result.mount_path, path, host_dir_read_only);
  if (device == nullptr) {
    std::error_code ec;
    result.status =
        std::filesystem::exists(path, ec) ? VfsStatus::kInvalidFormat : VfsStatus::kNotFound;
    return result;
  }

  std::shared_ptr<VfsDevice> shared_device(std::move(device));
  result.status = MountDeviceShared(shared_device);
  if (result.status == VfsStatus::kSuccess) {
    result.shared_device = std::move(shared_device);
    result.device = result.shared_device.get();
    result.format_name = std::string(result.device->FormatName());
  }
  return result;
}

void VirtualFileSystem::DumpMountTable(std::ostream& out) const {
  std::shared_lock lock(mutex_);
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

}  // namespace xello::vfs
