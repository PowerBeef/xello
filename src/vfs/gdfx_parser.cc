// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "gdfx_parser.h"

#include "vfs_util.h"

#include <cstring>
#include <limits>
#include <unordered_set>

namespace xello::vfs::detail {

namespace {

constexpr std::size_t k_max_directory_depth = 64U;
constexpr std::uint32_t k_max_directory_table_bytes = 64U * 1024U * 1024U;  // 64 MiB safety cap
constexpr std::size_t k_max_entries_per_directory = 262144U;
constexpr std::size_t k_gdfx_entry_header_bytes = 14U;

[[nodiscard]] VfsAttributes DecodeGdfxAttributes(std::uint8_t raw_attr) noexcept {
  VfsAttributes attrs = VfsAttributes::kReadOnly;
  if ((raw_attr & 0x02U) != 0U) {
    attrs |= VfsAttributes::kHidden;
  }
  if ((raw_attr & 0x04U) != 0U) {
    attrs |= VfsAttributes::kSystem;
  }
  if ((raw_attr & 0x10U) != 0U) {
    attrs |= VfsAttributes::kDirectory;
  }
  if ((raw_attr & 0x20U) != 0U) {
    attrs |= VfsAttributes::kArchive;
  }
  if (!HasAttribute(attrs, VfsAttributes::kDirectory) && (raw_attr & 0x80U) != 0U) {
    attrs |= VfsAttributes::kNormal;
  }
  return attrs;
}

[[nodiscard]] bool ComputeExtentOffset(std::uint64_t partition_base, std::uint64_t sector_bias,
                                       std::uint32_t sector, std::uint32_t length,
                                       std::uint64_t backing_total_size,
                                       std::uint64_t* out_offset) noexcept {
  if (length == 0U) {
    *out_offset = partition_base;
    return true;
  }
  if (static_cast<std::uint64_t>(sector) < sector_bias) {
    return false;
  }
  const std::uint64_t rel_sectors = static_cast<std::uint64_t>(sector) - sector_bias;
  if (rel_sectors > (std::numeric_limits<std::uint64_t>::max() / kGdfxSectorSize)) {
    return false;
  }
  const std::uint64_t byte_delta = rel_sectors * kGdfxSectorSize;
  if (byte_delta > (std::numeric_limits<std::uint64_t>::max() - partition_base)) {
    return false;
  }
  const std::uint64_t offset = partition_base + byte_delta;
  if (offset > backing_total_size ||
      static_cast<std::uint64_t>(length) > (backing_total_size - offset)) {
    return false;
  }
  *out_offset = offset;
  return true;
}

[[nodiscard]] bool IsValidGdfxEntryName(std::string_view name) noexcept {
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

VfsStatus WalkDirectory(const GdfxReadExactFn& read_exact, std::uint64_t backing_total_size,
                        std::uint64_t partition_base, std::uint64_t sector_bias,
                        std::uint32_t dir_sector, std::uint32_t dir_size,
                        std::uint64_t volume_timestamp, std::size_t depth,
                        std::unordered_set<std::uint32_t>& visited_dir_sectors,
                        GdfxNode* dir_node) {
  if (depth > k_max_directory_depth) {
    return VfsStatus::kInvalidFormat;
  }
  if (dir_size == 0U) {
    return VfsStatus::kSuccess;
  }
  if (dir_size > k_max_directory_table_bytes) {
    return VfsStatus::kInvalidFormat;
  }
  if (!visited_dir_sectors.insert(dir_sector).second) {
    // Cyclic directory reference detected.
    return VfsStatus::kInvalidFormat;
  }

  std::uint64_t dir_offset = 0U;
  if (!ComputeExtentOffset(partition_base, sector_bias, dir_sector, dir_size, backing_total_size,
                           &dir_offset)) {
    visited_dir_sectors.erase(dir_sector);
    return VfsStatus::kInvalidFormat;
  }

  struct PendingSubdir {
    GdfxNode* node;
    std::uint32_t sector;
    std::uint32_t size;
  };
  std::vector<PendingSubdir> subdirs;

  {
    std::vector<std::byte> dir_buffer(dir_size);
    if (!read_exact(dir_offset, dir_buffer)) {
      visited_dir_sectors.erase(dir_sector);
      return VfsStatus::kIoError;
    }

    // Iterative in-order / pre-order B-tree walk with visited byte-offset cycle guard.
    std::vector<std::uint32_t> stack;
    stack.push_back(0U);
    std::unordered_set<std::uint32_t> visited_offsets;
    std::size_t entry_count = 0U;

    while (!stack.empty()) {
      const std::uint32_t entry_off = stack.back();
      stack.pop_back();

      if (entry_off >= dir_size || (dir_size - entry_off) < k_gdfx_entry_header_bytes) {
        visited_dir_sectors.erase(dir_sector);
        return VfsStatus::kInvalidFormat;
      }
      if (!visited_offsets.insert(entry_off).second) {
        // Cyclic B-tree pointer detected inside directory table.
        visited_dir_sectors.erase(dir_sector);
        return VfsStatus::kInvalidFormat;
      }
      if (++entry_count > k_max_entries_per_directory) {
        visited_dir_sectors.erase(dir_sector);
        return VfsStatus::kInvalidFormat;
      }

      const auto* raw = reinterpret_cast<const std::uint8_t*>(dir_buffer.data() + entry_off);
      const std::uint16_t left_dwords = ReadLE16(raw + 0);
      const std::uint16_t right_dwords = ReadLE16(raw + 2);
      const std::uint32_t child_sector = ReadLE32(raw + 4);
      const std::uint32_t child_length = ReadLE32(raw + 8);
      const std::uint8_t raw_attr = raw[12];
      const std::uint8_t name_length = raw[13];

      // Sentinel empty/padded root entry (all 0xFF or 0x00 on empty directory sector).
      if (entry_off == 0U && name_length == 0U && left_dwords == 0U && right_dwords == 0U &&
          child_sector == 0U && child_length == 0U) {
        break;
      }
      if (entry_off == 0U && left_dwords == 0xFFFFU && right_dwords == 0xFFFFU &&
          name_length == 0xFFU) {
        break;
      }

      if (static_cast<std::size_t>(entry_off) + k_gdfx_entry_header_bytes + name_length >
          dir_size) {
        visited_dir_sectors.erase(dir_sector);
        return VfsStatus::kInvalidFormat;
      }

      const std::string_view name_view(
          reinterpret_cast<const char*>(raw + k_gdfx_entry_header_bytes), name_length);
      if (!IsValidGdfxEntryName(name_view)) {
        visited_dir_sectors.erase(dir_sector);
        return VfsStatus::kInvalidFormat;
      }

      auto child = std::make_unique<GdfxNode>();
      child->name = std::string(name_view);
      child->sector = child_sector;
      child->size = child_length;
      child->attributes = DecodeGdfxAttributes(raw_attr);
      child->timestamp = volume_timestamp;

      std::uint64_t child_offset = 0U;
      if (!ComputeExtentOffset(partition_base, sector_bias, child_sector, child_length,
                               backing_total_size, &child_offset)) {
        visited_dir_sectors.erase(dir_sector);
        return VfsStatus::kInvalidFormat;
      }
      child->data_offset = child_offset;

      GdfxNode* child_raw = child.get();
      dir_node->children.push_back(std::move(child));
      if (child_raw->is_directory() && child_length > 0U) {
        subdirs.push_back(PendingSubdir{
            .node = child_raw,
            .sector = child_sector,
            .size = child_length,
        });
      }

      // Push right then left so left subtree is processed first.
      if (right_dwords != 0U && right_dwords != 0xFFFFU) {
        const std::uint32_t right_off = static_cast<std::uint32_t>(right_dwords) * 4U;
        if (right_off >= dir_size) {
          visited_dir_sectors.erase(dir_sector);
          return VfsStatus::kInvalidFormat;
        }
        if (visited_offsets.contains(right_off)) {
          visited_dir_sectors.erase(dir_sector);
          return VfsStatus::kInvalidFormat;
        }
        stack.push_back(right_off);
      }
      if (left_dwords != 0U && left_dwords != 0xFFFFU) {
        const std::uint32_t left_off = static_cast<std::uint32_t>(left_dwords) * 4U;
        if (left_off >= dir_size) {
          visited_dir_sectors.erase(dir_sector);
          return VfsStatus::kInvalidFormat;
        }
        if (visited_offsets.contains(left_off)) {
          visited_dir_sectors.erase(dir_sector);
          return VfsStatus::kInvalidFormat;
        }
        stack.push_back(left_off);
      }
    }
  }

  for (const PendingSubdir& sub : subdirs) {
    const VfsStatus status =
        WalkDirectory(read_exact, backing_total_size, partition_base, sector_bias, sub.sector,
                      sub.size, volume_timestamp, depth + 1U, visited_dir_sectors, sub.node);
    if (status != VfsStatus::kSuccess) {
      visited_dir_sectors.erase(dir_sector);
      return status;
    }
  }

  visited_dir_sectors.erase(dir_sector);
  return VfsStatus::kSuccess;
}

}  // namespace

bool ParseGdfxVolumeDescriptor(std::span<const std::byte> sector_bytes,
                               GdfxVolumeDescriptor* out_descriptor) noexcept {
  if (out_descriptor == nullptr || sector_bytes.size() < 36U) {
    return false;
  }
  if (std::memcmp(sector_bytes.data(), kGdfxMagic.data(), kGdfxMagic.size()) != 0) {
    return false;
  }

  const auto* raw = reinterpret_cast<const std::uint8_t*>(sector_bytes.data());
  out_descriptor->root_sector = ReadLE32(raw + 20);
  out_descriptor->root_size = ReadLE32(raw + 24);
  out_descriptor->creation_timestamp = ReadLE64(raw + 28);
  out_descriptor->has_trailing_magic =
      (sector_bytes.size() >= kGdfxSectorSize) &&
      (std::memcmp(sector_bytes.data() + (kGdfxSectorSize - kGdfxMagic.size()), kGdfxMagic.data(),
                   kGdfxMagic.size()) == 0);
  return true;
}

VfsStatus ParseGdfxTree(const GdfxReadExactFn& read_exact, std::uint64_t backing_total_size,
                        std::uint64_t partition_base, std::uint64_t sector_bias,
                        const GdfxVolumeDescriptor& descriptor,
                        std::unique_ptr<GdfxNode>* out_root) {
  if (out_root == nullptr) {
    return VfsStatus::kInvalidFormat;
  }

  auto root = std::make_unique<GdfxNode>();
  root->name = "";
  root->sector = descriptor.root_sector;
  root->size = descriptor.root_size;
  root->attributes = VfsAttributes::kDirectory | VfsAttributes::kReadOnly;
  root->timestamp = descriptor.creation_timestamp;

  std::unordered_set<std::uint32_t> visited_dir_sectors;
  const VfsStatus status = WalkDirectory(
      read_exact, backing_total_size, partition_base, sector_bias, descriptor.root_sector,
      descriptor.root_size, descriptor.creation_timestamp, 0U, visited_dir_sectors, root.get());
  if (status != VfsStatus::kSuccess) {
    return status;
  }

  *out_root = std::move(root);
  return VfsStatus::kSuccess;
}

}  // namespace xello::vfs::detail
