// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/vfs/vfs_device.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace xello::vfs {

// Pluggable read-only byte-range backing source for StfsContainerDevice (host file descriptor,
// nested VfsEntry inside an XISO/ZAR/GOD container, or synthetic in-memory buffer).
class IStfsBackingReader {
 public:
  IStfsBackingReader() = default;
  virtual ~IStfsBackingReader() = default;

  IStfsBackingReader(const IStfsBackingReader&) = delete;
  IStfsBackingReader& operator=(const IStfsBackingReader&) = delete;
  IStfsBackingReader(IStfsBackingReader&&) = delete;
  IStfsBackingReader& operator=(IStfsBackingReader&&) = delete;

  // Optional lifecycle hook invoked by StfsContainerDevice::Mount() before querying SizeBytes().
  [[nodiscard]] virtual VfsStatus Open() { return VfsStatus::kSuccess; }

  [[nodiscard]] virtual std::uint64_t SizeBytes() const noexcept = 0;
  [[nodiscard]] virtual VfsStatus ReadAt(std::uint64_t offset, std::span<std::byte> dst,
                                         std::size_t* bytes_read) = 0;
};

// Creates a thread-safe IStfsBackingReader backed by an existing VfsEntry (e.g. a nested STFS
// CON/LIVE/PIRS package inside a mounted compilation ISO) with zero host-disk extraction.
[[nodiscard]] std::unique_ptr<IStfsBackingReader> MakeVfsEntryStfsBackingReader(
    std::shared_ptr<VfsEntry> source_entry);

enum class StfsMagic : std::uint32_t {
  kUnknown = 0U,
  kCon = 0x434F4E20U,   // "CON "
  kLive = 0x4C495645U,  // "LIVE"
  kPirs = 0x50495253U,  // "PIRS"
};

[[nodiscard]] constexpr std::string_view ToString(StfsMagic magic) noexcept {
  switch (magic) {
    case StfsMagic::kCon:
      return "CON";
    case StfsMagic::kLive:
      return "LIVE";
    case StfsMagic::kPirs:
      return "PIRS";
    case StfsMagic::kUnknown:
      return "Unknown";
  }
  return "Unknown";
}

struct StfsHeaderInfo {
  StfsMagic magic = StfsMagic::kUnknown;
  std::uint32_t header_size = 0U;
  std::uint64_t aligned_header_size = 0U;
  std::uint32_t content_type = 0U;
  std::uint32_t metadata_version = 0U;
  std::uint64_t content_size = 0U;
  std::uint32_t media_id = 0U;
  std::uint32_t version = 0U;
  std::uint32_t base_version = 0U;
  std::uint32_t title_id = 0U;
  std::uint32_t volume_type = 0U;

  // StfsVolumeDescriptor fields
  std::uint8_t descriptor_size = 0U;
  std::uint8_t block_separation = 0U;
  bool read_only_format = false;
  bool root_active_index = false;
  std::uint16_t file_table_block_count = 0U;
  std::uint32_t file_table_block_number = 0U;
  std::uint32_t total_allocated_blocks = 0U;
  std::uint32_t total_unallocated_blocks = 0U;

  std::string display_name;
};

class StfsContainerDevice final : public VfsDevice {
 public:
  static constexpr std::uint64_t kBlockSize = 4096ULL;
  static constexpr std::uint32_t kBlocksPerHashTable = 170U;
  static constexpr std::uint32_t kBlocksPerL1Table = 170U * 170U;  // 28,900
  static constexpr std::uint32_t kEndOfChain = 0xFFFFFFU;

  StfsContainerDevice(std::string_view mount_path, std::filesystem::path host_path);
  StfsContainerDevice(std::string_view mount_path,
                      std::unique_ptr<IStfsBackingReader> backing_reader);
  ~StfsContainerDevice() override;

  VfsStatus Mount() override;

  [[nodiscard]] bool IsReadOnly() const noexcept override { return true; }
  [[nodiscard]] std::string_view DeviceName() const noexcept override { return "StfsContainer"; }
  [[nodiscard]] std::string_view FormatName() const noexcept override;

  [[nodiscard]] const std::filesystem::path& host_path() const noexcept { return host_path_; }
  [[nodiscard]] const StfsHeaderInfo& header_info() const noexcept { return header_info_; }
  [[nodiscard]] std::uint64_t package_size() const noexcept { return package_size_; }

  // Translates an STFS logical data block number to its physical byte offset inside the package.
  [[nodiscard]] std::uint64_t DataBlockToFileOffset(std::uint32_t data_block) const noexcept;

  // Translates an STFS logical data block number to its backing block index (excluding header).
  [[nodiscard]] std::uint32_t DataBlockToBackingBlock(std::uint32_t data_block) const noexcept;

  [[nodiscard]] std::uint32_t total_allocation_units() const noexcept override {
    const std::uint64_t total = static_cast<std::uint64_t>(header_info_.total_allocated_blocks) +
                                static_cast<std::uint64_t>(header_info_.total_unallocated_blocks);
    return (total > 0xFFFFFFFFULL) ? 0xFFFFFFFFU : static_cast<std::uint32_t>(total);
  }
  [[nodiscard]] std::uint32_t available_allocation_units() const noexcept override { return 0U; }
  [[nodiscard]] std::uint32_t bytes_per_sector() const noexcept override { return 4096U; }

  VfsStatus ReadRawBlockSlice(std::uint32_t data_block, std::uint32_t offset_in_block,
                              std::span<std::byte> dest, std::size_t* out_bytes_read) const;

 private:
  std::filesystem::path host_path_;
  std::unique_ptr<IStfsBackingReader> backing_reader_;
  std::uint64_t package_size_ = 0U;
  std::uint32_t table_size_shift_ = 0U;  // 0 = read-only (1 table), 1 = read-write (2 tables)
  StfsHeaderInfo header_info_{};
};

}  // namespace xello::vfs
