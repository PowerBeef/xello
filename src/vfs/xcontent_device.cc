// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/vfs/xcontent_device.h"

#include "gdfx_parser.h"
#include "vfs_util.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <fcntl.h>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace xello::vfs {

namespace {

constexpr std::uint64_t k_svod_min_header_bytes = 0x3C0ULL;
constexpr std::uint64_t k_svod_display_name_offset = 0x411ULL;
constexpr std::size_t k_svod_display_name_bytes = 0x80U;
constexpr std::uint32_t k_max_svod_data_files = 1024U;

[[nodiscard]] std::uint64_t ComputeDataFileLogicalBytes(std::uint64_t physical_size) noexcept {
  if (physical_size <= XContentContainerDevice::kPageSize * 2ULL) {
    return 0ULL;
  }
  const std::uint64_t after_l1 = physical_size - XContentContainerDevice::kPageSize;
  const std::uint64_t full_pages = after_l1 / XContentContainerDevice::kPageSize;
  const std::uint64_t trailing_bytes = after_l1 % XContentContainerDevice::kPageSize;

  const std::uint64_t complete_groups =
      std::min<std::uint64_t>(full_pages / XContentContainerDevice::kPagesPerL0Group,
                              XContentContainerDevice::kL0GroupsPerDataFile);
  std::uint64_t logical_bytes = complete_groups * XContentContainerDevice::kDataBlocksPerL0Group *
                                XContentContainerDevice::kPageSize;

  if (complete_groups < XContentContainerDevice::kL0GroupsPerDataFile) {
    const std::uint64_t rem_pages = full_pages % XContentContainerDevice::kPagesPerL0Group;
    if (rem_pages >= 1U) {
      // Page 0 of each L0 group is the L0 hash page; pages 1..204 are data pages.
      const std::uint64_t rem_data_pages = rem_pages - 1U;
      logical_bytes += rem_data_pages * XContentContainerDevice::kPageSize;
      if (rem_data_pages < XContentContainerDevice::kDataBlocksPerL0Group) {
        logical_bytes += trailing_bytes;
      }
    }
  }
  return logical_bytes;
}

[[nodiscard]] std::filesystem::path FindCaseInsensitiveChild(const std::filesystem::path& dir,
                                                             std::string_view expected_name) {
  std::error_code ec;
  std::filesystem::path exact = dir / expected_name;
  if (std::filesystem::exists(exact, ec)) {
    return exact;
  }
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (ec) {
      break;
    }
    if (detail::EqualsIgnoreCaseAscii(entry.path().filename().string(), expected_name)) {
      return entry.path();
    }
  }
  return {};
}

class SvodEntry;

class SvodFile final : public VfsFile {
 public:
  SvodFile(std::shared_ptr<VfsDevice> device_owner, const XContentContainerDevice* device,
           std::shared_ptr<VfsEntry> entry_owner, VfsEntry* entry, std::uint64_t logical_offset,
           std::uint64_t file_size, VfsFileAccess access) noexcept
      : VfsFile(entry, std::move(entry_owner), std::move(device_owner), access),
        device_(device),
        logical_offset_(logical_offset),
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
    return device_->ReadLogical(logical_offset_ + byte_offset, buffer.subspan(0, to_read),
                                out_bytes_read);
  }

 private:
  const XContentContainerDevice* device_ = nullptr;
  std::uint64_t logical_offset_ = 0U;
  std::uint64_t file_size_ = 0U;
};

class SvodEntry final : public VfsEntry {
 public:
  SvodEntry(XContentContainerDevice* device, VfsEntry* parent, std::string path,
            std::uint64_t logical_offset, std::uint64_t size, VfsAttributes attributes,
            std::uint64_t timestamp)
      : VfsEntry(device, parent, std::move(path)),
        svod_device_(device),
        logical_offset_(logical_offset) {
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
      auto* svod_dev = static_cast<const XContentContainerDevice*>(dev_lock.raw);
      *out_file = std::make_unique<SvodFile>(dev_lock.owner, svod_dev, shared_self(), this,
                                             logical_offset_, size(), access);
    }
    return VfsStatus::kSuccess;
  }

  void PopulateFromNode(const detail::GdfxNode& node) {
    for (const auto& child_node : node.children) {
      std::string child_path = detail::JoinRelativePath(path(), child_node->name);
      auto child_entry = std::make_shared<SvodEntry>(svod_device_, this, std::move(child_path),
                                                     child_node->data_offset, child_node->size,
                                                     child_node->attributes, child_node->timestamp);
      SvodEntry* child_raw = child_entry.get();
      AddChild(std::move(child_entry));
      if (child_node->is_directory()) {
        child_raw->PopulateFromNode(*child_node);
      }
    }
  }

 private:
  XContentContainerDevice* svod_device_ = nullptr;
  std::uint64_t logical_offset_ = 0U;
};

}  // namespace

XContentContainerDevice::XContentContainerDevice(std::string_view mount_path,
                                                 std::filesystem::path header_path)
    : VfsDevice(mount_path), header_path_(std::move(header_path)) {}

XContentContainerDevice::~XContentContainerDevice() {
  CloseAllDataFiles();
}

void XContentContainerDevice::CloseAllDataFiles() noexcept {
  for (auto& df : data_files_) {
    if (df.fd >= 0) {
      ::close(df.fd);
      df.fd = -1;
    }
  }
  data_files_.clear();
  total_logical_bytes_ = 0U;
}

SvodPhysicalLocation XContentContainerDevice::LogicalOffsetToPhysical(
    std::uint64_t logical_offset) noexcept {
  const std::uint64_t global_data_block = logical_offset / kPageSize;
  const std::uint64_t offset_in_block = logical_offset % kPageSize;

  const std::uint64_t file_index = global_data_block / kDataBlocksPerDataFile;
  const std::uint64_t block_in_file = global_data_block % kDataBlocksPerDataFile;

  const std::uint64_t l0_group = block_in_file / kDataBlocksPerL0Group;
  const std::uint64_t block_in_group = block_in_file % kDataBlocksPerL0Group;

  // Layout inside each DataNNNN:
  //   Page 0: L1 hash page
  //   For each L0 group g in [0..202]:
  //     Page (1 + g * 205):           L0 hash page g
  //     Pages (1 + g * 205 + 1..204): 204 data pages
  const std::uint64_t physical_page = 1ULL + (l0_group * kPagesPerL0Group) + 1ULL + block_in_group;
  const std::uint64_t file_offset = (physical_page * kPageSize) + offset_in_block;
  const std::uint64_t contiguous =
      ((kDataBlocksPerL0Group - block_in_group) * kPageSize) - offset_in_block;

  return SvodPhysicalLocation{
      .data_file_index = static_cast<std::uint32_t>(file_index),
      .file_offset = file_offset,
      .contiguous_bytes_available = contiguous,
  };
}

VfsStatus XContentContainerDevice::Mount() {
  CloseAllDataFiles();
  set_mounted(false);
  set_root_entry(nullptr);
  header_info_ = {};
  data_dir_path_.clear();

  detail::UniqueFd hdr_fd(::open(header_path_.c_str(), O_RDONLY | O_CLOEXEC));
  if (!hdr_fd) {
    return VfsStatus::kNotFound;
  }

  struct stat hdr_st{};
  if (::fstat(hdr_fd.get(), &hdr_st) != 0 || !S_ISREG(hdr_st.st_mode) || hdr_st.st_size <= 0) {
    return VfsStatus::kIoError;
  }
  const auto hdr_file_size = static_cast<std::uint64_t>(hdr_st.st_size);
  if (hdr_file_size < k_svod_min_header_bytes) {
    return VfsStatus::kInvalidFormat;
  }

  const std::size_t hdr_read_len =
      static_cast<std::size_t>(std::min<std::uint64_t>(hdr_file_size, 0x500ULL));
  std::vector<std::byte> hdr(hdr_read_len);
  if (!detail::PreadExact(hdr_fd.get(), 0ULL, hdr)) {
    return VfsStatus::kIoError;
  }

  const auto* raw = reinterpret_cast<const std::uint8_t*>(hdr.data());
  const std::uint32_t raw_magic = detail::ReadBE32(raw);
  if (raw_magic == static_cast<std::uint32_t>(StfsMagic::kLive)) {
    header_info_.magic = StfsMagic::kLive;
  } else if (raw_magic == static_cast<std::uint32_t>(StfsMagic::kPirs)) {
    header_info_.magic = StfsMagic::kPirs;
  } else if (raw_magic == static_cast<std::uint32_t>(StfsMagic::kCon)) {
    header_info_.magic = StfsMagic::kCon;
  } else {
    return VfsStatus::kInvalidFormat;
  }

  header_info_.header_size = detail::ReadBE32(raw + 0x340);
  header_info_.content_type = detail::ReadBE32(raw + 0x344);
  header_info_.metadata_version = detail::ReadBE32(raw + 0x348);
  header_info_.title_id = detail::ReadBE32(raw + 0x360);
  header_info_.volume_type = detail::ReadBE32(raw + 0x3A9);
  header_info_.data_file_count = detail::ReadBE32(raw + 0x3AD);
  header_info_.data_file_combined_size = detail::ReadBE64(raw + 0x3B1);

  const std::uint8_t* vd = raw + 0x379;
  header_info_.descriptor_size = vd[0];
  header_info_.features = vd[0x18];
  header_info_.enhanced_gdf_layout = (header_info_.features & 0x40U) != 0U;
  header_info_.data_block_count = detail::ReadLE24(vd + 0x19);
  header_info_.data_block_offset = detail::ReadLE24(vd + 0x1C);

  if (hdr.size() >= (k_svod_display_name_offset + k_svod_display_name_bytes)) {
    header_info_.display_name = detail::DecodeUtf16BE(
        std::span<const std::uint8_t>(raw + k_svod_display_name_offset, k_svod_display_name_bytes));
  }

  if (header_info_.descriptor_size != 0x24U) {
    return VfsStatus::kInvalidFormat;
  }
  if (header_info_.volume_type != 1U && header_info_.content_type != 0x7000U &&
      header_info_.content_type != 0x5000U) {
    return VfsStatus::kInvalidFormat;
  }
  if (header_info_.data_file_count == 0U || header_info_.data_file_count > k_max_svod_data_files) {
    return VfsStatus::kInvalidFormat;
  }

  // Locate sibling "<filename>.data" directory.
  const std::filesystem::path parent_dir =
      header_path_.parent_path().empty() ? std::filesystem::path(".") : header_path_.parent_path();
  const std::string expected_dir_name = header_path_.filename().string() + ".data";
  data_dir_path_ = FindCaseInsensitiveChild(parent_dir, expected_dir_name);
  std::error_code ec;
  if (data_dir_path_.empty() || !std::filesystem::is_directory(data_dir_path_, ec)) {
    return VfsStatus::kNotFound;
  }

  // Open Data0000 .. DataNNNN.
  data_files_.reserve(header_info_.data_file_count);
  std::uint64_t total_logical = 0U;
  for (std::uint32_t i = 0U; i < header_info_.data_file_count; ++i) {
    char name_buf[32];
    std::snprintf(name_buf, sizeof(name_buf), "Data%04u", i);
    const std::filesystem::path data_path = FindCaseInsensitiveChild(data_dir_path_, name_buf);
    if (data_path.empty()) {
      CloseAllDataFiles();
      return VfsStatus::kNotFound;
    }

    const int dfd = ::open(data_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (dfd < 0) {
      CloseAllDataFiles();
      return VfsStatus::kIoError;
    }
    struct stat df_st{};
    if (::fstat(dfd, &df_st) != 0 || !S_ISREG(df_st.st_mode) || df_st.st_size <= 0) {
      ::close(dfd);
      CloseAllDataFiles();
      return VfsStatus::kIoError;
    }
    const auto phys_size = static_cast<std::uint64_t>(df_st.st_size);
    const std::uint64_t log_size = ComputeDataFileLogicalBytes(phys_size);
    data_files_.push_back(DataFileHandle{
        .fd = dfd,
        .physical_size = phys_size,
        .logical_size = log_size,
    });
    total_logical += log_size;
  }
  total_logical_bytes_ = total_logical;

  // Probe GDFX Volume Descriptor in the logical SVOD stream.
  const auto read_exact_logical = [this](std::uint64_t offset, std::span<std::byte> dest) -> bool {
    std::size_t n = 0U;
    return ReadLogical(offset, dest, &n) == VfsStatus::kSuccess && n == dest.size();
  };

  const std::array<std::pair<std::uint64_t, SvodLayoutType>, 2> probe_order =
      header_info_.enhanced_gdf_layout
          ? std::array<std::pair<std::uint64_t, SvodLayoutType>, 2>{{
                {0x0000ULL, SvodLayoutType::kEnhancedGdf},
                {detail::kGdfxVolumeDescriptorOffset, SvodLayoutType::kStandardGdf},
            }}
          : std::array<std::pair<std::uint64_t, SvodLayoutType>, 2>{{
                {detail::kGdfxVolumeDescriptorOffset, SvodLayoutType::kStandardGdf},
                {0x0000ULL, SvodLayoutType::kEnhancedGdf},
            }};

  detail::GdfxVolumeDescriptor descriptor{};
  std::unique_ptr<detail::GdfxNode> root_node;
  bool found_gdfx = false;
  std::array<std::byte, detail::kGdfxSectorSize> sector_buf{};

  for (const auto& [magic_off, layout_type] : probe_order) {
    if (magic_off + sector_buf.size() > total_logical_bytes_) {
      continue;
    }
    if (!read_exact_logical(magic_off, sector_buf)) {
      continue;
    }
    detail::GdfxVolumeDescriptor probe{};
    if (!detail::ParseGdfxVolumeDescriptor(sector_buf, &probe)) {
      continue;
    }

    const auto fits_bias = [&](std::uint64_t bias) -> bool {
      if (probe.root_sector < bias) {
        return false;
      }
      const std::uint64_t root_off =
          (static_cast<std::uint64_t>(probe.root_sector) - bias) * detail::kGdfxSectorSize;
      return root_off <= total_logical_bytes_ &&
             static_cast<std::uint64_t>(probe.root_size) <= (total_logical_bytes_ - root_off);
    };

    std::vector<std::uint64_t> bias_candidates;
    const auto push_unique_bias = [&](std::uint64_t b) {
      if (std::ranges::find(bias_candidates, b) == bias_candidates.end()) {
        bias_candidates.push_back(b);
      }
    };

    if (layout_type == SvodLayoutType::kStandardGdf) {
      push_unique_bias(0ULL);
    } else {
      // Enhanced GDF (GOD/SVOD): data_block_offset is in 4 KiB blocks (2x 2048 B GDFX sectors).
      // Validate candidate biases via GDFX root parsing before accepting fallback bias = 32.
      if (header_info_.data_block_offset > 0U) {
        push_unique_bias(static_cast<std::uint64_t>(header_info_.data_block_offset) * 2ULL);
        push_unique_bias(static_cast<std::uint64_t>(header_info_.data_block_offset));
      }
      push_unique_bias(detail::kGdfxVolumeDescriptorSector);
    }

    std::uint64_t selected_bias = 0ULL;
    std::unique_ptr<detail::GdfxNode> selected_root;
    std::uint64_t fallback_bias = 0ULL;
    std::unique_ptr<detail::GdfxNode> fallback_root;

    for (const std::uint64_t bias : bias_candidates) {
      if (!fits_bias(bias)) {
        continue;
      }
      std::unique_ptr<detail::GdfxNode> parsed_root;
      const VfsStatus parse_status = detail::ParseGdfxTree(read_exact_logical, total_logical_bytes_,
                                                           0ULL, bias, probe, &parsed_root);
      if (parse_status != VfsStatus::kSuccess || parsed_root == nullptr) {
        continue;
      }
      if (!parsed_root->children.empty()) {
        selected_bias = bias;
        selected_root = std::move(parsed_root);
        break;
      }
      if (fallback_root == nullptr) {
        fallback_bias = bias;
        fallback_root = std::move(parsed_root);
      }
    }

    if (selected_root == nullptr && fallback_root != nullptr) {
      selected_bias = fallback_bias;
      selected_root = std::move(fallback_root);
    }
    if (selected_root == nullptr) {
      continue;
    }

    descriptor = probe;
    header_info_.layout_type = layout_type;
    header_info_.magic_logical_offset = magic_off;
    header_info_.sector_bias = selected_bias;
    root_node = std::move(selected_root);
    found_gdfx = true;
    break;
  }

  if (!found_gdfx || root_node == nullptr) {
    CloseAllDataFiles();
    return VfsStatus::kInvalidFormat;
  }

  auto root_entry = std::make_shared<SvodEntry>(
      this, nullptr, "", 0ULL, 0ULL, VfsAttributes::kDirectory | VfsAttributes::kReadOnly,
      descriptor.creation_timestamp);
  root_entry->PopulateFromNode(*root_node);
  set_root_entry(std::move(root_entry));
  set_mounted(true);
  return VfsStatus::kSuccess;
}

std::uint32_t XContentContainerDevice::total_allocation_units() const noexcept {
  const std::uint64_t sectors = total_logical_bytes_ / detail::kGdfxSectorSize;
  return static_cast<std::uint32_t>(
      std::min<std::uint64_t>(sectors, std::numeric_limits<std::uint32_t>::max()));
}

VfsStatus XContentContainerDevice::ReadLogical(std::uint64_t logical_offset,
                                               std::span<std::byte> buffer,
                                               std::size_t* out_bytes_read) const {
  if (out_bytes_read != nullptr) {
    *out_bytes_read = 0U;
  }
  if (data_files_.empty()) {
    return VfsStatus::kNotMounted;
  }
  if (logical_offset >= total_logical_bytes_ || buffer.empty()) {
    return VfsStatus::kSuccess;
  }

  const std::size_t total_to_read = static_cast<std::size_t>(
      std::min<std::uint64_t>(buffer.size(), total_logical_bytes_ - logical_offset));

  std::size_t total_read = 0U;
  while (total_read < total_to_read) {
    const SvodPhysicalLocation loc = LogicalOffsetToPhysical(logical_offset + total_read);
    if (loc.data_file_index >= data_files_.size()) {
      break;
    }
    const DataFileHandle& df = data_files_[loc.data_file_index];
    if (loc.file_offset >= df.physical_size) {
      break;
    }

    const auto step = static_cast<std::size_t>(std::min<std::uint64_t>(
        {static_cast<std::uint64_t>(total_to_read - total_read), loc.contiguous_bytes_available,
         df.physical_size - loc.file_offset}));
    std::size_t chunk_read = 0U;
    if (!detail::PreadLoop(df.fd, loc.file_offset, buffer.subspan(total_read, step), &chunk_read)) {
      if (out_bytes_read != nullptr) {
        *out_bytes_read = total_read;
      }
      return VfsStatus::kIoError;
    }
    total_read += chunk_read;
    if (chunk_read < step) {
      break;
    }
  }

  if (out_bytes_read != nullptr) {
    *out_bytes_read = total_read;
  }
  return VfsStatus::kSuccess;
}

}  // namespace xello::vfs
