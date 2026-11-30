// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/vfs/vfs_device.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace xmetal::vfs {

enum class DiscImageFormat : std::uint8_t {
  kUnknown = 0,
  kTrimmedXiso,  // 0x00000000
  kLegacyXisoA,  // 0x0000FB20
  kLegacyXisoB,  // 0x00020600
  kRedumpXgd3,   // 0x02080000
  kRedumpXgd2,   // 0x0FD90000
};

[[nodiscard]] constexpr std::string_view ToString(DiscImageFormat format) noexcept {
  switch (format) {
    case DiscImageFormat::kUnknown:
      return "Unknown";
    case DiscImageFormat::kTrimmedXiso:
      return "Trimmed XISO (0x00000000)";
    case DiscImageFormat::kLegacyXisoA:
      return "Legacy XISO A (0x0000FB20)";
    case DiscImageFormat::kLegacyXisoB:
      return "Legacy XISO B (0x00020600)";
    case DiscImageFormat::kRedumpXgd3:
      return "Redump XGD3 (0x02080000)";
    case DiscImageFormat::kRedumpXgd2:
      return "Redump XGD2 (0x0FD90000)";
  }
  return "Unknown";
}

class DiscImageDevice final : public VfsDevice {
 public:
  DiscImageDevice(std::string_view mount_path, std::filesystem::path host_path);
  ~DiscImageDevice() override;

  VfsStatus Mount() override;

  [[nodiscard]] bool IsReadOnly() const noexcept override { return true; }
  [[nodiscard]] std::string_view DeviceName() const noexcept override { return "DiscImage"; }
  [[nodiscard]] std::string_view FormatName() const noexcept override {
    return ToString(detected_format_);
  }

  [[nodiscard]] const std::filesystem::path& host_path() const noexcept { return host_path_; }
  [[nodiscard]] DiscImageFormat detected_format() const noexcept { return detected_format_; }
  [[nodiscard]] std::uint64_t partition_offset() const noexcept { return partition_offset_; }
  [[nodiscard]] std::uint64_t image_size() const noexcept { return image_size_; }
  [[nodiscard]] std::uint64_t volume_timestamp() const noexcept { return volume_timestamp_; }

  [[nodiscard]] std::uint32_t total_allocation_units() const noexcept override;
  [[nodiscard]] std::uint32_t available_allocation_units() const noexcept override { return 0U; }
  [[nodiscard]] std::uint32_t bytes_per_sector() const noexcept override { return 2048U; }

  // Stateless 64-bit pread helper used by DiscImageFile.
  VfsStatus ReadRaw(std::uint64_t file_offset, std::span<std::byte> buffer,
                    std::size_t* out_bytes_read) const;

 private:
  std::filesystem::path host_path_;
  int fd_ = -1;
  std::uint64_t image_size_ = 0U;
  std::uint64_t partition_offset_ = 0U;
  std::uint64_t volume_timestamp_ = 0U;
  DiscImageFormat detected_format_ = DiscImageFormat::kUnknown;
};

}  // namespace xmetal::vfs
