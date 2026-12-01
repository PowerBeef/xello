// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/vfs/disc_image_device.h"

#include "gdfx_parser.h"
#include "vfs_util.h"

#include <algorithm>
#include <array>
#include <fcntl.h>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace xello::vfs {

namespace {

struct CandidateOffset {
  std::uint64_t offset;
  DiscImageFormat format;
};

constexpr std::array<CandidateOffset, 5> k_candidate_offsets = {{
    {.offset = 0x00000000ULL, .format = DiscImageFormat::kTrimmedXiso},
    {.offset = 0x0000FB20ULL, .format = DiscImageFormat::kLegacyXisoA},
    {.offset = 0x00020600ULL, .format = DiscImageFormat::kLegacyXisoB},
    {.offset = 0x02080000ULL, .format = DiscImageFormat::kRedumpXgd3},
    {.offset = 0x0FD90000ULL, .format = DiscImageFormat::kRedumpXgd2},
}};

class DiscImageFile final : public VfsFile {
 public:
  DiscImageFile(std::shared_ptr<VfsDevice> device_owner, const DiscImageDevice* device,
                std::shared_ptr<VfsEntry> entry_owner, VfsEntry* entry, std::uint64_t data_offset,
                std::uint64_t file_size, VfsFileAccess access) noexcept
      : VfsFile(entry, std::move(entry_owner), std::move(device_owner), access),
        device_(device),
        data_offset_(data_offset),
        file_size_(file_size) {}

  VfsStatus ReadSync(std::span<std::byte> buffer, std::uint64_t byte_offset,
                     std::size_t* out_bytes_read) override {
    if (out_bytes_read != nullptr) {
      *out_bytes_read = 0U;
    }
    if (!is_open()) {
      return VfsStatus::kClosed;
    }
    if (!HasReadAccess(access())) {
      return VfsStatus::kAccessDenied;
    }
    if (byte_offset >= file_size_ || buffer.empty()) {
      return VfsStatus::kSuccess;
    }

    const std::uint64_t remaining = file_size_ - byte_offset;
    const std::size_t to_read =
        static_cast<std::size_t>(std::min<std::uint64_t>(buffer.size(), remaining));
    return device_->ReadRaw(data_offset_ + byte_offset, buffer.subspan(0, to_read), out_bytes_read);
  }

 private:
  const DiscImageDevice* device_ = nullptr;
  std::uint64_t data_offset_ = 0U;
  std::uint64_t file_size_ = 0U;
};

class DiscImageEntry final : public VfsEntry {
 public:
  DiscImageEntry(DiscImageDevice* device, VfsEntry* parent, std::string path,
                 std::uint64_t data_offset, std::uint64_t size, VfsAttributes attributes,
                 std::uint64_t timestamp)
      : VfsEntry(device, parent, std::move(path)), disc_device_(device), data_offset_(data_offset) {
    set_attributes(attributes);
    set_size(size);
    const std::uint64_t alloc =
        (size + detail::kGdfxSectorSize - 1ULL) & ~(detail::kGdfxSectorSize - 1ULL);
    set_allocation_size(alloc);
    set_timestamps(VfsTimestamps{
        .create_timestamp = timestamp,
        .access_timestamp = timestamp,
        .write_timestamp = timestamp,
    });
  }

  VfsStatus Open(VfsFileAccess access, std::unique_ptr<VfsFile>* out_file) override {
    if (out_file != nullptr) {
      out_file->reset();
    }
    if (is_directory()) {
      return VfsStatus::kIsADirectory;
    }
    if (HasWriteAccess(access)) {
      return VfsStatus::kReadOnly;
    }
    const LockedVfsDevice dev_lock = LockDevice();
    if (!dev_lock) {
      return VfsStatus::kNotMounted;
    }
    if (out_file != nullptr) {
      auto* disc_dev = static_cast<const DiscImageDevice*>(dev_lock.raw);
      *out_file = std::make_unique<DiscImageFile>(dev_lock.owner, disc_dev, shared_self(), this,
                                                  data_offset_, size(), access);
    }
    return VfsStatus::kSuccess;
  }

  void PopulateFromNode(const detail::GdfxNode& node) {
    for (const auto& child_node : node.children) {
      std::string child_path = detail::JoinRelativePath(path(), child_node->name);
      auto child_entry = std::make_shared<DiscImageEntry>(
          disc_device_, this, std::move(child_path), child_node->data_offset, child_node->size,
          child_node->attributes, child_node->timestamp);
      DiscImageEntry* child_raw = child_entry.get();
      AddChild(std::move(child_entry));
      if (child_node->is_directory()) {
        child_raw->PopulateFromNode(*child_node);
      }
    }
  }

 private:
  DiscImageDevice* disc_device_ = nullptr;
  std::uint64_t data_offset_ = 0U;
};

}  // namespace

DiscImageDevice::DiscImageDevice(std::string_view mount_path, std::filesystem::path host_path)
    : VfsDevice(mount_path), host_path_(std::move(host_path)) {}

DiscImageDevice::~DiscImageDevice() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

VfsStatus DiscImageDevice::Mount() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  set_mounted(false);
  set_root_entry(nullptr);
  detected_format_ = DiscImageFormat::kUnknown;
  partition_offset_ = 0U;
  image_size_ = 0U;
  volume_timestamp_ = 0U;

  detail::UniqueFd fd(::open(host_path_.c_str(), O_RDONLY | O_CLOEXEC));
  if (!fd) {
    return VfsStatus::kNotFound;
  }

  struct stat st{};
  if (::fstat(fd.get(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
    return VfsStatus::kIoError;
  }
  const auto total_size = static_cast<std::uint64_t>(st.st_size);

  detail::GdfxVolumeDescriptor descriptor{};
  DiscImageFormat matched_format = DiscImageFormat::kUnknown;
  std::uint64_t matched_offset = 0U;
  std::array<std::byte, detail::kGdfxSectorSize> sector_buf{};

  for (const CandidateOffset& candidate : k_candidate_offsets) {
    const std::uint64_t vd_offset = candidate.offset + detail::kGdfxVolumeDescriptorOffset;
    if (vd_offset + sector_buf.size() > total_size) {
      continue;
    }
    if (!detail::PreadExact(fd.get(), vd_offset, sector_buf)) {
      continue;
    }
    detail::GdfxVolumeDescriptor probe{};
    if (!detail::ParseGdfxVolumeDescriptor(sector_buf, &probe)) {
      continue;
    }
    const std::uint64_t root_offset =
        candidate.offset +
        (static_cast<std::uint64_t>(probe.root_sector) * detail::kGdfxSectorSize);
    if (root_offset > total_size ||
        static_cast<std::uint64_t>(probe.root_size) > (total_size - root_offset)) {
      continue;
    }
    descriptor = probe;
    matched_format = candidate.format;
    matched_offset = candidate.offset;
    break;
  }

  if (matched_format == DiscImageFormat::kUnknown) {
    return VfsStatus::kInvalidFormat;
  }

  const int raw_fd = fd.get();
  const detail::GdfxReadExactFn read_fn = [raw_fd](std::uint64_t offset,
                                                   std::span<std::byte> dest) -> bool {
    return detail::PreadExact(raw_fd, offset, dest);
  };

  std::unique_ptr<detail::GdfxNode> root_node;
  const VfsStatus parse_status =
      detail::ParseGdfxTree(read_fn, total_size, matched_offset, 0ULL, descriptor, &root_node);
  if (parse_status != VfsStatus::kSuccess || root_node == nullptr) {
    return parse_status;
  }

  fd_ = fd.Release();
  image_size_ = total_size;
  partition_offset_ = matched_offset;
  volume_timestamp_ = descriptor.creation_timestamp;
  detected_format_ = matched_format;

  auto root_entry = std::make_shared<DiscImageEntry>(
      this, nullptr, "", matched_offset, 0ULL, VfsAttributes::kDirectory | VfsAttributes::kReadOnly,
      volume_timestamp_);
  root_entry->PopulateFromNode(*root_node);
  set_root_entry(std::move(root_entry));
  set_mounted(true);
  return VfsStatus::kSuccess;
}

std::uint32_t DiscImageDevice::total_allocation_units() const noexcept {
  const std::uint64_t sectors = image_size_ / detail::kGdfxSectorSize;
  return static_cast<std::uint32_t>(
      std::min<std::uint64_t>(sectors, std::numeric_limits<std::uint32_t>::max()));
}

VfsStatus DiscImageDevice::ReadRaw(std::uint64_t file_offset, std::span<std::byte> buffer,
                                   std::size_t* out_bytes_read) const {
  if (out_bytes_read != nullptr) {
    *out_bytes_read = 0U;
  }
  if (fd_ < 0 || !is_mounted()) {
    return VfsStatus::kNotMounted;
  }
  if (file_offset >= image_size_ || buffer.empty()) {
    return VfsStatus::kSuccess;
  }
  const std::uint64_t clamped = std::min<std::uint64_t>(buffer.size(), image_size_ - file_offset);
  if (!detail::PreadLoop(fd_, file_offset, buffer.subspan(0, static_cast<std::size_t>(clamped)),
                         out_bytes_read)) {
    return VfsStatus::kIoError;
  }
  return VfsStatus::kSuccess;
}

}  // namespace xello::vfs
