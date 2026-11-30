// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/vfs/stfs_container_device.h"
#include "xmetal/vfs/vfs_device.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xmetal::vfs {

enum class SvodLayoutType : std::uint8_t {
  kUnknown = 0,
  kStandardGdf,  // GDFX Volume Descriptor at logical 0x10000 (Data0000 physical 0x12000)
  kEnhancedGdf,  // GDFX Volume Descriptor at logical 0x00000 (Data0000 physical 0x02000)
};

[[nodiscard]] constexpr std::string_view ToString(SvodLayoutType layout) noexcept {
  switch (layout) {
    case SvodLayoutType::kStandardGdf:
      return "GOD/SVOD (Standard GDF)";
    case SvodLayoutType::kEnhancedGdf:
      return "GOD/SVOD (Enhanced GDF)";
    case SvodLayoutType::kUnknown:
      return "GOD/SVOD (Unknown)";
  }
  return "GOD/SVOD (Unknown)";
}

struct SvodHeaderInfo {
  StfsMagic magic = StfsMagic::kUnknown;
  std::uint32_t header_size = 0U;
  std::uint32_t content_type = 0U;
  std::uint32_t metadata_version = 0U;
  std::uint32_t title_id = 0U;
  std::uint32_t volume_type = 0U;
  std::uint32_t data_file_count = 0U;
  std::uint64_t data_file_combined_size = 0U;

  // SvodVolumeDescriptor fields
  std::uint8_t descriptor_size = 0U;
  std::uint8_t features = 0U;
  bool enhanced_gdf_layout = false;
  std::uint32_t data_block_count = 0U;
  std::uint32_t data_block_offset = 0U;

  SvodLayoutType layout_type = SvodLayoutType::kUnknown;
  std::uint64_t magic_logical_offset = 0U;
  std::uint64_t sector_bias = 0U;
  std::string display_name;
};

struct SvodPhysicalLocation {
  std::uint32_t data_file_index = 0U;
  std::uint64_t file_offset = 0U;
  std::uint64_t contiguous_bytes_available = 0U;
};

// Mounts Xbox 360 Games on Demand (GOD / SVOD) multi-file containers.
class XContentContainerDevice final : public VfsDevice {
 public:
  static constexpr std::uint64_t kPageSize = 4096ULL;
  static constexpr std::uint64_t kDataBlocksPerL0Group = 204ULL;
  static constexpr std::uint64_t kPagesPerL0Group = 205ULL;  // 1 L0 hash page + 204 data pages
  static constexpr std::uint64_t kL0GroupsPerDataFile = 203ULL;
  static constexpr std::uint64_t kDataBlocksPerDataFile =
      kL0GroupsPerDataFile * kDataBlocksPerL0Group;  // 41,412 data blocks (0xA1C4)
  static constexpr std::uint64_t kLogicalBytesPerDataFile =
      kDataBlocksPerDataFile * kPageSize;  // 0xA1C4000 bytes
  static constexpr std::uint64_t kFullPhysicalDataFileBytes =
      (1ULL + kL0GroupsPerDataFile * kPagesPerL0Group) * kPageSize;  // 0xA290000 bytes

  XContentContainerDevice(std::string_view mount_path, std::filesystem::path header_path);
  ~XContentContainerDevice() override;

  VfsStatus Mount() override;

  [[nodiscard]] bool IsReadOnly() const noexcept override { return true; }
  [[nodiscard]] std::string_view DeviceName() const noexcept override {
    return "XContentContainer";
  }
  [[nodiscard]] std::string_view FormatName() const noexcept override {
    return ToString(header_info_.layout_type);
  }

  [[nodiscard]] const std::filesystem::path& header_path() const noexcept { return header_path_; }
  [[nodiscard]] const std::filesystem::path& data_dir_path() const noexcept {
    return data_dir_path_;
  }
  [[nodiscard]] const SvodHeaderInfo& header_info() const noexcept { return header_info_; }
  [[nodiscard]] std::uint64_t total_logical_bytes() const noexcept { return total_logical_bytes_; }

  // Maps a logical byte offset in the hash-stripped SVOD data stream to (DataNNNN index, offset).
  [[nodiscard]] static SvodPhysicalLocation LogicalOffsetToPhysical(
      std::uint64_t logical_offset) noexcept;

  [[nodiscard]] std::uint32_t total_allocation_units() const noexcept override;
  [[nodiscard]] std::uint32_t available_allocation_units() const noexcept override { return 0U; }
  [[nodiscard]] std::uint32_t bytes_per_sector() const noexcept override { return 2048U; }

  // Reads from the logical (hash-page-stripped) SVOD stream across hash & DataNNNN boundaries.
  VfsStatus ReadLogical(std::uint64_t logical_offset, std::span<std::byte> buffer,
                        std::size_t* out_bytes_read) const;

 private:
  struct DataFileHandle {
    int fd = -1;
    std::uint64_t physical_size = 0U;
    std::uint64_t logical_size = 0U;
  };

  void CloseAllDataFiles() noexcept;

  std::filesystem::path header_path_;
  std::filesystem::path data_dir_path_;
  SvodHeaderInfo header_info_{};
  std::vector<DataFileHandle> data_files_;
  std::uint64_t total_logical_bytes_ = 0U;
};

}  // namespace xmetal::vfs
