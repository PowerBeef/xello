// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/vfs/stfs_container_device.h"

#include "vfs_util.h"

#include <algorithm>
#include <array>
#include <fcntl.h>
#include <mutex>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xello::vfs {

namespace {

constexpr std::uint64_t k_stfs_min_header_bytes = 0x3C0ULL;
constexpr std::uint64_t k_stfs_display_name_offset = 0x411ULL;
constexpr std::size_t k_stfs_display_name_bytes = 0x80U;
constexpr std::size_t k_stfs_hash_entry_size = 24U;
constexpr std::size_t k_stfs_file_entry_size = 64U;
constexpr std::size_t k_stfs_max_name_length = 40U;
constexpr std::uint16_t k_stfs_root_path_indicator = 0xFFFFU;

[[nodiscard]] bool ReadExactFromBacking(IStfsBackingReader& reader, std::uint64_t offset,
                                        std::span<std::byte> dest) {
  std::size_t total = 0U;
  while (total < dest.size()) {
    std::size_t chunk = 0U;
    const VfsStatus st = reader.ReadAt(offset + total, dest.subspan(total), &chunk);
    if (st != VfsStatus::kSuccess || chunk == 0U) {
      return false;
    }
    total += chunk;
  }
  return true;
}

class HostFileStfsBackingReader final : public IStfsBackingReader {
 public:
  explicit HostFileStfsBackingReader(std::filesystem::path host_path)
      : host_path_(std::move(host_path)) {}

  VfsStatus Open() override {
    fd_.Reset();
    size_bytes_ = 0U;

    detail::UniqueFd opened(::open(host_path_.c_str(), O_RDONLY | O_CLOEXEC));
    if (!opened) {
      return VfsStatus::kNotFound;
    }

    struct stat st{};
    if (::fstat(opened.get(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
      return VfsStatus::kIoError;
    }

    size_bytes_ = static_cast<std::uint64_t>(st.st_size);
    fd_ = std::move(opened);
    return VfsStatus::kSuccess;
  }

  [[nodiscard]] std::uint64_t SizeBytes() const noexcept override { return size_bytes_; }

  VfsStatus ReadAt(std::uint64_t offset, std::span<std::byte> dst,
                   std::size_t* bytes_read) override {
    if (bytes_read != nullptr) {
      *bytes_read = 0U;
    }
    if (!fd_) {
      return VfsStatus::kNotMounted;
    }
    if (dst.empty() || offset >= size_bytes_) {
      return VfsStatus::kSuccess;
    }
    const auto clamped =
        static_cast<std::size_t>(std::min<std::uint64_t>(dst.size(), size_bytes_ - offset));
    if (!detail::PreadLoop(fd_.get(), offset, dst.subspan(0U, clamped), bytes_read)) {
      return VfsStatus::kIoError;
    }
    return VfsStatus::kSuccess;
  }

 private:
  std::filesystem::path host_path_;
  detail::UniqueFd fd_{};
  std::uint64_t size_bytes_ = 0U;
};

class VfsEntryStfsBackingReader final : public IStfsBackingReader {
 public:
  explicit VfsEntryStfsBackingReader(std::shared_ptr<VfsEntry> source_entry)
      : source_entry_(std::move(source_entry)) {}

  VfsStatus Open() override {
    std::scoped_lock lock(read_mutex_);
    file_.reset();
    size_bytes_ = 0U;

    if (!source_entry_ || source_entry_->is_directory()) {
      return VfsStatus::kNotFound;
    }
    std::unique_ptr<VfsFile> opened;
    const VfsStatus open_st = source_entry_->Open(VfsFileAccess::kReadOnly, &opened);
    if (open_st != VfsStatus::kSuccess || !opened) {
      return open_st != VfsStatus::kSuccess ? open_st : VfsStatus::kIoError;
    }
    size_bytes_ = source_entry_->size();
    file_ = std::move(opened);
    return VfsStatus::kSuccess;
  }

  [[nodiscard]] std::uint64_t SizeBytes() const noexcept override { return size_bytes_; }

  VfsStatus ReadAt(std::uint64_t offset, std::span<std::byte> dst,
                   std::size_t* bytes_read) override {
    if (bytes_read != nullptr) {
      *bytes_read = 0U;
    }
    std::scoped_lock lock(read_mutex_);
    if (!file_) {
      return VfsStatus::kNotMounted;
    }
    if (dst.empty() || offset >= size_bytes_) {
      return VfsStatus::kSuccess;
    }
    const auto clamped =
        static_cast<std::size_t>(std::min<std::uint64_t>(dst.size(), size_bytes_ - offset));
    return file_->ReadSync(dst.subspan(0U, clamped), offset, bytes_read);
  }

 private:
  std::shared_ptr<VfsEntry> source_entry_;
  std::unique_ptr<VfsFile> file_;
  std::uint64_t size_bytes_ = 0U;
  std::mutex read_mutex_;
};

struct StfsHashEntry {
  std::uint8_t status = 0U;
  std::uint32_t next_block = StfsContainerDevice::kEndOfChain;
};

class StfsHashTableCache {
 public:
  StfsHashTableCache(IStfsBackingReader* reader, std::uint64_t package_size,
                     std::uint64_t base_offset, std::uint32_t table_size_shift,
                     bool root_active_index, std::uint64_t total_allocated_blocks)
      : reader_(reader),
        package_size_(package_size),
        base_offset_(base_offset),
        table_size_shift_(table_size_shift),
        root_active_index_(root_active_index) {
    if (total_allocated_blocks <= StfsContainerDevice::kBlocksPerHashTable) {
      hash_levels_ = 1U;
    } else if (total_allocated_blocks <= StfsContainerDevice::kBlocksPerL1Table) {
      hash_levels_ = 2U;
    } else {
      hash_levels_ = 3U;
    }
  }

  [[nodiscard]] std::uint32_t DataBlockToBackingBlock(std::uint32_t block) const noexcept {
    const auto blk64 = static_cast<std::uint64_t>(block);
    std::uint64_t base = ((blk64 + StfsContainerDevice::kBlocksPerHashTable) /
                          StfsContainerDevice::kBlocksPerHashTable)
                         << table_size_shift_;
    if (blk64 >= StfsContainerDevice::kBlocksPerHashTable) {
      base += ((blk64 + StfsContainerDevice::kBlocksPerL1Table) /
               StfsContainerDevice::kBlocksPerL1Table)
              << table_size_shift_;
      if (blk64 >= StfsContainerDevice::kBlocksPerL1Table) {
        base += (1ULL << table_size_shift_);
      }
    }
    return static_cast<std::uint32_t>(blk64 + base);
  }

  [[nodiscard]] bool ReadL0Entry(std::uint32_t data_block, StfsHashEntry* out_entry) {
    const std::uint32_t l0_index = data_block / StfsContainerDevice::kBlocksPerHashTable;
    const std::uint32_t sub_index = data_block % StfsContainerDevice::kBlocksPerHashTable;

    std::uint32_t active_slot = 0U;
    if (table_size_shift_ > 0U) {
      if (hash_levels_ == 1U) {
        active_slot = root_active_index_ ? 1U : 0U;
      } else {
        StfsHashEntry l1_entry{};
        if (!ReadL1Entry(l0_index, &l1_entry)) {
          return false;
        }
        active_slot = ((l1_entry.status & 0x40U) != 0U) ? 1U : 0U;
      }
    }

    const std::uint32_t table_backing =
        DataBlockToBackingBlock(l0_index * StfsContainerDevice::kBlocksPerHashTable) -
        (1U << table_size_shift_) + active_slot;
    return ReadEntryAtBackingBlock(table_backing, sub_index, out_entry);
  }

 private:
  [[nodiscard]] bool ReadL2Entry(std::uint32_t l1_index, StfsHashEntry* out_entry) {
    if (l1_index >= StfsContainerDevice::kBlocksPerHashTable) {
      return false;
    }
    const std::uint32_t active_slot = (table_size_shift_ > 0U && root_active_index_) ? 1U : 0U;
    const std::uint32_t l2_backing =
        StfsContainerDevice::kBlocksPerL1Table + (171U << table_size_shift_) + active_slot;
    return ReadEntryAtBackingBlock(l2_backing, l1_index, out_entry);
  }

  [[nodiscard]] bool ReadL1Entry(std::uint32_t l0_index, StfsHashEntry* out_entry) {
    const std::uint32_t l1_index = l0_index / StfsContainerDevice::kBlocksPerHashTable;
    const std::uint32_t sub_index = l0_index % StfsContainerDevice::kBlocksPerHashTable;

    std::uint32_t active_slot = 0U;
    if (table_size_shift_ > 0U) {
      if (hash_levels_ == 2U) {
        active_slot = root_active_index_ ? 1U : 0U;
      } else {
        StfsHashEntry l2_entry{};
        if (!ReadL2Entry(l1_index, &l2_entry)) {
          return false;
        }
        active_slot = ((l2_entry.status & 0x40U) != 0U) ? 1U : 0U;
      }
    }

    const std::uint32_t l1_backing =
        (l1_index == 0U)
            ? (StfsContainerDevice::kBlocksPerHashTable + (1U << table_size_shift_) + active_slot)
            : (DataBlockToBackingBlock(l1_index * StfsContainerDevice::kBlocksPerL1Table) -
               (2U << table_size_shift_) + active_slot);
    return ReadEntryAtBackingBlock(l1_backing, sub_index, out_entry);
  }

  [[nodiscard]] bool ReadEntryAtBackingBlock(std::uint32_t backing_block, std::uint32_t sub_index,
                                             StfsHashEntry* out_entry) {
    if (sub_index >= StfsContainerDevice::kBlocksPerHashTable) {
      return false;
    }
    auto it = cache_.find(backing_block);
    if (it == cache_.end()) {
      const std::uint64_t file_offset = base_offset_ + (static_cast<std::uint64_t>(backing_block) *
                                                        StfsContainerDevice::kBlockSize);
      if (reader_ == nullptr || file_offset + StfsContainerDevice::kBlockSize > package_size_) {
        return false;
      }
      std::array<std::byte, StfsContainerDevice::kBlockSize> block_data{};
      if (!ReadExactFromBacking(*reader_, file_offset, block_data)) {
        return false;
      }
      it = cache_.emplace(backing_block, block_data).first;
    }

    const auto* raw = reinterpret_cast<const std::uint8_t*>(it->second.data()) +
                      (static_cast<std::size_t>(sub_index) * k_stfs_hash_entry_size);
    out_entry->status = raw[20];
    out_entry->next_block = detail::ReadBE24(raw + 21);
    return true;
  }

  IStfsBackingReader* reader_ = nullptr;
  std::uint64_t package_size_ = 0U;
  std::uint64_t base_offset_ = 0U;
  std::uint32_t table_size_shift_ = 0U;
  bool root_active_index_ = false;
  std::uint32_t hash_levels_ = 1U;
  std::unordered_map<std::uint32_t, std::array<std::byte, StfsContainerDevice::kBlockSize>> cache_;
};

class StfsEntry;

class StfsFile final : public VfsFile {
 public:
  StfsFile(std::shared_ptr<VfsDevice> device_owner, const StfsContainerDevice* device,
           std::shared_ptr<VfsEntry> entry_owner, VfsEntry* entry,
           const std::vector<std::uint32_t>* block_list, std::uint64_t file_size,
           VfsFileAccess access) noexcept
      : VfsFile(entry, std::move(entry_owner), std::move(device_owner), access),
        device_(device),
        block_list_(block_list),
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
    if (byte_offset >= file_size_ || buffer.empty() || block_list_ == nullptr) {
      return VfsStatus::kSuccess;
    }

    const std::uint64_t max_bytes_available =
        std::min<std::uint64_t>(file_size_, static_cast<std::uint64_t>(block_list_->size()) *
                                                StfsContainerDevice::kBlockSize);
    if (byte_offset >= max_bytes_available) {
      return VfsStatus::kSuccess;
    }

    const std::size_t total_to_read = static_cast<std::size_t>(
        std::min<std::uint64_t>(buffer.size(), max_bytes_available - byte_offset));

    std::size_t total_read = 0U;
    while (total_read < total_to_read) {
      const std::uint64_t cur_pos = byte_offset + total_read;
      const auto block_idx = static_cast<std::size_t>(cur_pos / StfsContainerDevice::kBlockSize);
      const auto in_block_off =
          static_cast<std::uint32_t>(cur_pos % StfsContainerDevice::kBlockSize);
      if (block_idx >= block_list_->size()) {
        break;
      }

      const std::size_t step = std::min<std::size_t>(
          total_to_read - total_read,
          static_cast<std::size_t>(StfsContainerDevice::kBlockSize - in_block_off));
      std::size_t chunk_read = 0U;
      const VfsStatus status = device_->ReadRawBlockSlice(
          (*block_list_)[block_idx], in_block_off, buffer.subspan(total_read, step), &chunk_read);
      if (status != VfsStatus::kSuccess) {
        if (out_bytes_read != nullptr) {
          *out_bytes_read = total_read;
        }
        return status;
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

 private:
  const StfsContainerDevice* device_ = nullptr;
  const std::vector<std::uint32_t>* block_list_ = nullptr;
  std::uint64_t file_size_ = 0U;
};

class StfsEntry final : public VfsEntry {
 public:
  StfsEntry(StfsContainerDevice* device, VfsEntry* parent, std::string path, std::uint64_t size,
            VfsAttributes attributes, VfsTimestamps timestamps,
            std::vector<std::uint32_t> block_list)
      : VfsEntry(device, parent, std::move(path)), block_list_(std::move(block_list)) {
    set_attributes(attributes);
    set_size(size);
    set_allocation_size(static_cast<std::uint64_t>(block_list_.size()) *
                        StfsContainerDevice::kBlockSize);
    set_timestamps(timestamps);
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
      auto* stfs_dev = static_cast<const StfsContainerDevice*>(dev_lock.raw);
      *out_file = std::make_unique<StfsFile>(dev_lock.owner, stfs_dev, shared_self(), this,
                                             &block_list_, size(), access);
    }
    return VfsStatus::kSuccess;
  }

  VfsEntry* AttachChild(std::shared_ptr<StfsEntry> child) { return AddChild(std::move(child)); }

 private:
  std::vector<std::uint32_t> block_list_;
};

struct RawStfsRecord {
  bool valid = false;
  std::string name;
  bool is_directory = false;
  bool contiguous = false;
  std::uint32_t allocated_blocks = 0U;
  std::uint32_t start_block = 0U;
  std::uint16_t path_indicator = k_stfs_root_path_indicator;
  std::uint32_t file_size = 0U;
  VfsTimestamps timestamps{};
  std::vector<std::uint32_t> block_list;
};

[[nodiscard]] bool IsValidStfsName(std::string_view name) noexcept {
  if (name.empty() || name == "." || name == "..") {
    return false;
  }
  for (const char c : name) {
    if (c == '\0' || c == '/' || c == '\\') {
      return false;
    }
  }
  return true;
}

}  // namespace

std::unique_ptr<IStfsBackingReader> MakeVfsEntryStfsBackingReader(
    std::shared_ptr<VfsEntry> source_entry) {
  return std::make_unique<VfsEntryStfsBackingReader>(std::move(source_entry));
}

StfsContainerDevice::StfsContainerDevice(std::string_view mount_path,
                                         std::filesystem::path host_path)
    : VfsDevice(mount_path),
      host_path_(std::move(host_path)),
      backing_reader_(std::make_unique<HostFileStfsBackingReader>(host_path_)) {}

StfsContainerDevice::StfsContainerDevice(std::string_view mount_path,
                                         std::unique_ptr<IStfsBackingReader> backing_reader)
    : VfsDevice(mount_path), backing_reader_(std::move(backing_reader)) {}

StfsContainerDevice::~StfsContainerDevice() = default;

std::string_view StfsContainerDevice::FormatName() const noexcept {
  switch (header_info_.magic) {
    case StfsMagic::kCon:
      return "STFS (CON)";
    case StfsMagic::kLive:
      return "STFS (LIVE)";
    case StfsMagic::kPirs:
      return "STFS (PIRS)";
    case StfsMagic::kUnknown:
      return "STFS";
  }
  return "STFS";
}

std::uint32_t StfsContainerDevice::DataBlockToBackingBlock(
    std::uint32_t data_block) const noexcept {
  const auto blk64 = static_cast<std::uint64_t>(data_block);
  std::uint64_t base = ((blk64 + kBlocksPerHashTable) / kBlocksPerHashTable) << table_size_shift_;
  if (blk64 >= kBlocksPerHashTable) {
    base += ((blk64 + kBlocksPerL1Table) / kBlocksPerL1Table) << table_size_shift_;
    if (blk64 >= kBlocksPerL1Table) {
      base += (1ULL << table_size_shift_);
    }
  }
  return static_cast<std::uint32_t>(blk64 + base);
}

std::uint64_t StfsContainerDevice::DataBlockToFileOffset(std::uint32_t data_block) const noexcept {
  return header_info_.aligned_header_size +
         (static_cast<std::uint64_t>(DataBlockToBackingBlock(data_block)) * kBlockSize);
}

VfsStatus StfsContainerDevice::Mount() {
  set_mounted(false);
  set_root_entry(nullptr);
  header_info_ = {};
  package_size_ = 0U;
  table_size_shift_ = 0U;

  if (!backing_reader_) {
    return VfsStatus::kNotFound;
  }
  const VfsStatus open_status = backing_reader_->Open();
  if (open_status != VfsStatus::kSuccess) {
    return open_status;
  }

  const std::uint64_t file_size = backing_reader_->SizeBytes();
  if (file_size < k_stfs_min_header_bytes) {
    return VfsStatus::kInvalidFormat;
  }

  const std::size_t hdr_read_len =
      static_cast<std::size_t>(std::min<std::uint64_t>(file_size, 0x500ULL));
  std::vector<std::byte> hdr(hdr_read_len);
  if (!ReadExactFromBacking(*backing_reader_, 0ULL, hdr)) {
    return VfsStatus::kIoError;
  }

  const auto* raw = reinterpret_cast<const std::uint8_t*>(hdr.data());
  const std::uint32_t raw_magic = detail::ReadBE32(raw);
  if (raw_magic == static_cast<std::uint32_t>(StfsMagic::kCon)) {
    header_info_.magic = StfsMagic::kCon;
  } else if (raw_magic == static_cast<std::uint32_t>(StfsMagic::kLive)) {
    header_info_.magic = StfsMagic::kLive;
  } else if (raw_magic == static_cast<std::uint32_t>(StfsMagic::kPirs)) {
    header_info_.magic = StfsMagic::kPirs;
  } else {
    return VfsStatus::kInvalidFormat;
  }

  header_info_.header_size = detail::ReadBE32(raw + 0x340);
  header_info_.content_type = detail::ReadBE32(raw + 0x344);
  header_info_.metadata_version = detail::ReadBE32(raw + 0x348);
  header_info_.content_size = detail::ReadBE64(raw + 0x34C);
  header_info_.media_id = detail::ReadBE32(raw + 0x354);
  header_info_.version = detail::ReadBE32(raw + 0x358);
  header_info_.base_version = detail::ReadBE32(raw + 0x35C);
  header_info_.title_id = detail::ReadBE32(raw + 0x360);
  header_info_.volume_type = detail::ReadBE32(raw + 0x3A9);

  if (header_info_.volume_type != 0U) {
    // Volume type 1 is SVOD (handled by XContentContainerDevice), not STFS.
    return VfsStatus::kInvalidFormat;
  }

  const std::uint8_t* vd = raw + 0x379;
  header_info_.descriptor_size = vd[0];
  if (header_info_.descriptor_size != 0x24U) {
    return VfsStatus::kInvalidFormat;
  }
  header_info_.block_separation = vd[2];
  header_info_.read_only_format = (header_info_.block_separation & 0x01U) != 0U;
  header_info_.root_active_index = (header_info_.block_separation & 0x02U) != 0U;
  header_info_.file_table_block_count = detail::ReadLE16(vd + 3);
  header_info_.file_table_block_number = detail::ReadLE24(vd + 5);
  header_info_.total_allocated_blocks = detail::ReadBE32(vd + 28);
  header_info_.total_unallocated_blocks = detail::ReadBE32(vd + 32);

  if (hdr.size() >= (k_stfs_display_name_offset + k_stfs_display_name_bytes)) {
    header_info_.display_name = detail::DecodeUtf16BE(
        std::span<const std::uint8_t>(raw + k_stfs_display_name_offset, k_stfs_display_name_bytes));
  }

  if (header_info_.header_size == 0U) {
    header_info_.aligned_header_size =
        (header_info_.metadata_version >= 2U) ? 0xB000ULL : 0xA000ULL;
  } else {
    header_info_.aligned_header_size =
        (static_cast<std::uint64_t>(header_info_.header_size) + 0xFFFULL) & ~0xFFFULL;
  }
  if (header_info_.aligned_header_size > file_size) {
    return VfsStatus::kInvalidFormat;
  }

  table_size_shift_ = header_info_.read_only_format ? 0U : 1U;
  package_size_ = file_size;

  // Authentic STFS hash-tree depth depends strictly on total_allocated_blocks (64-bit, never
  // inflated by total_unallocated_blocks). When a header omits total_allocated_blocks (0),
  // translate backing block count to logical data blocks (excluding hash table blocks) so a full
  // 170-block 1-level (or 28,900-block 2-level) container never inflates hash_levels_ past EOF.
  const std::uint64_t backing_blocks = (file_size - header_info_.aligned_header_size) / kBlockSize;
  auto allocated_blocks = static_cast<std::uint64_t>(header_info_.total_allocated_blocks);
  if (allocated_blocks == 0ULL) {
    const std::uint64_t l0_table_blocks = 1ULL << table_size_shift_;
    const std::uint64_t max_l1_backing_blocks = kBlocksPerL1Table + (171ULL << table_size_shift_);
    if (backing_blocks <= kBlocksPerHashTable + l0_table_blocks) {
      allocated_blocks =
          (backing_blocks > l0_table_blocks) ? (backing_blocks - l0_table_blocks) : 0ULL;
    } else if (backing_blocks <= max_l1_backing_blocks) {
      allocated_blocks = kBlocksPerL1Table;
    } else {
      allocated_blocks = backing_blocks;
    }
  }
  const std::uint64_t max_data_blocks = backing_blocks;
  const auto max_possible_blocks =
      static_cast<std::uint32_t>(std::min<std::uint64_t>(max_data_blocks, 0xFFFFFFFEULL)) + 1U;

  StfsHashTableCache hash_cache(backing_reader_.get(), file_size, header_info_.aligned_header_size,
                                table_size_shift_, header_info_.root_active_index,
                                allocated_blocks);

  // Read file table blocks (following L0 next_block chain with cycle guard).
  std::vector<std::byte> file_table_bytes;
  if (header_info_.file_table_block_count > 0U) {
    if (static_cast<std::uint64_t>(header_info_.file_table_block_count) > max_data_blocks) {
      return VfsStatus::kInvalidFormat;
    }
    file_table_bytes.reserve(static_cast<std::size_t>(header_info_.file_table_block_count) *
                             kBlockSize);
    std::uint32_t cur_block = header_info_.file_table_block_number;
    std::unordered_set<std::uint32_t> visited_ft_blocks;

    for (std::uint16_t b = 0U; b < header_info_.file_table_block_count; ++b) {
      if (cur_block == kEndOfChain || cur_block >= max_possible_blocks) {
        break;
      }
      if (!visited_ft_blocks.insert(cur_block).second) {
        return VfsStatus::kInvalidFormat;
      }
      const std::uint64_t block_offset = DataBlockToFileOffset(cur_block);
      if (block_offset + kBlockSize > file_size) {
        return VfsStatus::kInvalidFormat;
      }
      const std::size_t prev_size = file_table_bytes.size();
      file_table_bytes.resize(prev_size + kBlockSize);
      if (!ReadExactFromBacking(
              *backing_reader_, block_offset,
              std::span<std::byte>(file_table_bytes.data() + prev_size, kBlockSize))) {
        return VfsStatus::kIoError;
      }

      if (b + 1U < header_info_.file_table_block_count) {
        StfsHashEntry entry{};
        if (!hash_cache.ReadL0Entry(cur_block, &entry)) {
          return VfsStatus::kInvalidFormat;
        }
        cur_block = entry.next_block;
      }
    }
  }

  // Pass 1: parse all 64-byte STFS file table slots and build block lists.
  const std::size_t slot_count = file_table_bytes.size() / k_stfs_file_entry_size;
  std::vector<RawStfsRecord> records(slot_count);

  for (std::size_t slot = 0U; slot < slot_count; ++slot) {
    const auto* e = reinterpret_cast<const std::uint8_t*>(file_table_bytes.data()) +
                    (slot * k_stfs_file_entry_size);
    const std::uint8_t flags = e[0x28];
    const auto name_len = static_cast<std::size_t>(flags & 0x3FU);
    if (name_len == 0U) {
      continue;
    }
    if (name_len > k_stfs_max_name_length) {
      return VfsStatus::kInvalidFormat;
    }

    const std::string_view name_view(reinterpret_cast<const char*>(e), name_len);
    if (!IsValidStfsName(name_view)) {
      return VfsStatus::kInvalidFormat;
    }

    RawStfsRecord& rec = records[slot];
    rec.valid = true;
    rec.name = std::string(name_view);
    rec.is_directory = (flags & 0x80U) != 0U;
    rec.contiguous = (flags & 0x40U) != 0U;
    rec.allocated_blocks = detail::ReadLE24(e + 0x29);
    rec.start_block = detail::ReadLE24(e + 0x2F);
    rec.path_indicator = detail::ReadBE16(e + 0x32);
    rec.file_size = detail::ReadBE32(e + 0x34);

    const std::uint64_t update_ts = detail::DosTimestampToFiletime(detail::ReadBE32(e + 0x38));
    const std::uint64_t access_ts = detail::DosTimestampToFiletime(detail::ReadBE32(e + 0x3C));
    rec.timestamps = VfsTimestamps{
        .create_timestamp = update_ts,
        .access_timestamp = access_ts,
        .write_timestamp = update_ts,
    };

    if (!rec.is_directory && rec.file_size > 0U) {
      const auto blocks_needed = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(rec.file_size) + kBlockSize - 1ULL) / kBlockSize);
      const std::uint32_t block_count =
          (rec.allocated_blocks > 0U) ? rec.allocated_blocks : blocks_needed;
      if (static_cast<std::uint64_t>(block_count) > max_data_blocks) {
        return VfsStatus::kInvalidFormat;
      }
      rec.block_list.reserve(block_count);

      if (rec.contiguous) {
        for (std::uint32_t i = 0U; i < block_count; ++i) {
          const std::uint32_t blk = rec.start_block + i;
          const std::uint64_t off = DataBlockToFileOffset(blk);
          if (off + kBlockSize > file_size) {
            return VfsStatus::kInvalidFormat;
          }
          rec.block_list.push_back(blk);
        }
      } else {
        std::uint32_t cur_blk = rec.start_block;
        std::unordered_set<std::uint32_t> visited;
        for (std::uint32_t i = 0U; i < block_count; ++i) {
          if (cur_blk == kEndOfChain || cur_blk >= max_possible_blocks) {
            break;
          }
          if (!visited.insert(cur_blk).second) {
            return VfsStatus::kInvalidFormat;
          }
          const std::uint64_t off = DataBlockToFileOffset(cur_blk);
          if (off + kBlockSize > file_size) {
            return VfsStatus::kInvalidFormat;
          }
          rec.block_list.push_back(cur_blk);
          if (i + 1U < block_count) {
            StfsHashEntry l0{};
            if (!hash_cache.ReadL0Entry(cur_blk, &l0)) {
              return VfsStatus::kInvalidFormat;
            }
            cur_blk = l0.next_block;
          }
        }
      }
    }
  }

  // Pass 2: validate parent links (cycle-free) and construct the VfsEntry hierarchy.
  std::vector<std::vector<std::size_t>> children_by_slot(slot_count);
  std::vector<std::size_t> root_children;

  for (std::size_t slot = 0U; slot < slot_count; ++slot) {
    if (!records[slot].valid) {
      continue;
    }
    const std::uint16_t parent_ind = records[slot].path_indicator;
    if (parent_ind == k_stfs_root_path_indicator) {
      root_children.push_back(slot);
      continue;
    }
    if (parent_ind >= slot_count || !records[parent_ind].valid ||
        !records[parent_ind].is_directory) {
      return VfsStatus::kInvalidFormat;
    }

    // Verify no cycle in directory ancestor chain.
    std::uint16_t walk = parent_ind;
    std::size_t hops = 0U;
    while (walk != k_stfs_root_path_indicator) {
      if (walk == slot || ++hops > slot_count) {
        return VfsStatus::kInvalidFormat;
      }
      walk = records[walk].path_indicator;
      if (walk != k_stfs_root_path_indicator &&
          (walk >= slot_count || !records[walk].valid || !records[walk].is_directory)) {
        return VfsStatus::kInvalidFormat;
      }
    }
    children_by_slot[parent_ind].push_back(slot);
  }

  auto root = std::make_shared<StfsEntry>(this, nullptr, "", 0ULL,
                                          VfsAttributes::kDirectory | VfsAttributes::kReadOnly,
                                          VfsTimestamps{}, std::vector<std::uint32_t>{});

  const auto attach_subtree = [&](auto& self, StfsEntry* parent_entry,
                                  const std::vector<std::size_t>& child_slots) -> void {
    for (const std::size_t slot : child_slots) {
      RawStfsRecord& rec = records[slot];
      const VfsAttributes attrs = rec.is_directory
                                      ? (VfsAttributes::kDirectory | VfsAttributes::kReadOnly)
                                      : (VfsAttributes::kNormal | VfsAttributes::kReadOnly);
      std::string child_path = detail::JoinRelativePath(parent_entry->path(), rec.name);
      auto child = std::make_shared<StfsEntry>(this, parent_entry, std::move(child_path),
                                               rec.is_directory ? 0ULL : rec.file_size, attrs,
                                               rec.timestamps, std::move(rec.block_list));
      StfsEntry* child_raw = child.get();
      parent_entry->AttachChild(std::move(child));
      if (rec.is_directory && !children_by_slot[slot].empty()) {
        self(self, child_raw, children_by_slot[slot]);
      }
    }
  };

  attach_subtree(attach_subtree, root.get(), root_children);

  set_root_entry(std::move(root));
  set_mounted(true);
  return VfsStatus::kSuccess;
}

VfsStatus StfsContainerDevice::ReadRawBlockSlice(std::uint32_t data_block,
                                                 std::uint32_t offset_in_block,
                                                 std::span<std::byte> dest,
                                                 std::size_t* out_bytes_read) const {
  if (out_bytes_read != nullptr) {
    *out_bytes_read = 0U;
  }
  if (!backing_reader_ || !is_mounted()) {
    return VfsStatus::kNotMounted;
  }
  if (offset_in_block >= kBlockSize || dest.empty()) {
    return VfsStatus::kOutOfRange;
  }

  const std::uint64_t file_offset = DataBlockToFileOffset(data_block) + offset_in_block;
  if (file_offset >= package_size_) {
    return VfsStatus::kOutOfRange;
  }
  const auto clamped = static_cast<std::size_t>(
      std::min<std::uint64_t>({static_cast<std::uint64_t>(dest.size()),
                               kBlockSize - offset_in_block, package_size_ - file_offset}));
  std::size_t total = 0U;
  while (total < clamped) {
    std::size_t chunk = 0U;
    const VfsStatus st =
        backing_reader_->ReadAt(file_offset + total, dest.subspan(total, clamped - total), &chunk);
    if (st != VfsStatus::kSuccess) {
      if (out_bytes_read != nullptr) {
        *out_bytes_read = total;
      }
      return st;
    }
    if (chunk == 0U) {
      break;
    }
    total += chunk;
  }
  if (out_bytes_read != nullptr) {
    *out_bytes_read = total;
  }
  return VfsStatus::kSuccess;
}

}  // namespace xello::vfs
