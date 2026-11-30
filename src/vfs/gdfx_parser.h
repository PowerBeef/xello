// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/vfs/vfs_entry.h"
#include "xmetal/vfs/vfs_file.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xmetal::vfs::detail {

inline constexpr std::uint64_t kGdfxSectorSize = 2048ULL;
inline constexpr std::uint64_t kGdfxVolumeDescriptorSector = 32ULL;
inline constexpr std::uint64_t kGdfxVolumeDescriptorOffset =
    kGdfxVolumeDescriptorSector * kGdfxSectorSize;  // 0x10000
inline constexpr std::string_view kGdfxMagic = "MICROSOFT*XBOX*MEDIA";

struct GdfxVolumeDescriptor {
  std::uint32_t root_sector = 0U;
  std::uint32_t root_size = 0U;
  std::uint64_t creation_timestamp = 0U;
  bool has_trailing_magic = false;
};

struct GdfxNode {
  std::string name;
  std::uint32_t sector = 0U;
  std::uint64_t data_offset = 0U;  // Absolute byte offset in backing logical stream
  std::uint32_t size = 0U;
  VfsAttributes attributes = VfsAttributes::kNormal;
  std::uint64_t timestamp = 0U;
  std::vector<std::unique_ptr<GdfxNode>> children;

  [[nodiscard]] bool is_directory() const noexcept {
    return HasAttribute(attributes, VfsAttributes::kDirectory);
  }
};

// Callback reading exact bytes from a backing logical stream (disc image or SVOD stream).
// Returns true iff all dest.size() bytes were read.
using GdfxReadExactFn = std::function<bool(std::uint64_t offset, std::span<std::byte> dest)>;

// Parses a 2048-byte GDFX volume descriptor buffer (magic at offset 0).
[[nodiscard]] bool ParseGdfxVolumeDescriptor(std::span<const std::byte> sector_bytes,
                                             GdfxVolumeDescriptor* out_descriptor) noexcept;

// Walks a GDFX filesystem starting at descriptor.root_sector with full cycle & bounds protection.
// Each sector S resolves to:
//   data_offset = partition_base + (uint64_t(S) - sector_bias) * 2048ULL
// where S >= sector_bias is validated for every non-empty file/directory.
[[nodiscard]] VfsStatus ParseGdfxTree(const GdfxReadExactFn& read_exact,
                                      std::uint64_t backing_total_size,
                                      std::uint64_t partition_base, std::uint64_t sector_bias,
                                      const GdfxVolumeDescriptor& descriptor,
                                      std::unique_ptr<GdfxNode>* out_root);

}  // namespace xmetal::vfs::detail
