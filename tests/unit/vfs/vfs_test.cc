// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/vfs/disc_image_device.h"
#include "xello/vfs/host_path_device.h"
#include "xello/vfs/module_info.h"
#include "xello/vfs/overlay_device.h"
#include "xello/vfs/stfs_container_device.h"
#include "xello/vfs/vfs_device.h"
#include "xello/vfs/vfs_entry.h"
#include "xello/vfs/vfs_file.h"
#include "xello/vfs/virtual_file_system.h"
#include "xello/vfs/xcontent_device.h"
#include "xello/vfs/zarchive_device.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>
#include <zarchive/zarchivewriter.h>

namespace xello::vfs::testing {

namespace {

class ScopedTempDir {
 public:
  ScopedTempDir() {
    static std::atomic<std::uint64_t> counter{0U};
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::string dir_name = "xello_vfs_test_" + std::to_string(::getpid()) + "_" +
                                 std::to_string(now) + "_" + std::to_string(counter.fetch_add(1U));
    path_ = std::filesystem::temp_directory_path() / dir_name;
    std::filesystem::create_directories(path_);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  ScopedTempDir(const ScopedTempDir&) = delete;
  ScopedTempDir& operator=(const ScopedTempDir&) = delete;

  [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

 private:
  std::filesystem::path path_;
};

void WriteLE16(std::uint8_t* p, std::uint16_t v) noexcept {
  p[0] = static_cast<std::uint8_t>(v & 0xFFU);
  p[1] = static_cast<std::uint8_t>((v >> 8U) & 0xFFU);
}

void WriteLE24(std::uint8_t* p, std::uint32_t v) noexcept {
  p[0] = static_cast<std::uint8_t>(v & 0xFFU);
  p[1] = static_cast<std::uint8_t>((v >> 8U) & 0xFFU);
  p[2] = static_cast<std::uint8_t>((v >> 16U) & 0xFFU);
}

void WriteLE32(std::uint8_t* p, std::uint32_t v) noexcept {
  p[0] = static_cast<std::uint8_t>(v & 0xFFU);
  p[1] = static_cast<std::uint8_t>((v >> 8U) & 0xFFU);
  p[2] = static_cast<std::uint8_t>((v >> 16U) & 0xFFU);
  p[3] = static_cast<std::uint8_t>((v >> 24U) & 0xFFU);
}

void WriteLE64(std::uint8_t* p, std::uint64_t v) noexcept {
  WriteLE32(p, static_cast<std::uint32_t>(v & 0xFFFFFFFFULL));
  WriteLE32(p + 4, static_cast<std::uint32_t>((v >> 32U) & 0xFFFFFFFFULL));
}

void WriteBE16(std::uint8_t* p, std::uint16_t v) noexcept {
  p[0] = static_cast<std::uint8_t>((v >> 8U) & 0xFFU);
  p[1] = static_cast<std::uint8_t>(v & 0xFFU);
}

void WriteBE24(std::uint8_t* p, std::uint32_t v) noexcept {
  p[0] = static_cast<std::uint8_t>((v >> 16U) & 0xFFU);
  p[1] = static_cast<std::uint8_t>((v >> 8U) & 0xFFU);
  p[2] = static_cast<std::uint8_t>(v & 0xFFU);
}

void WriteBE32(std::uint8_t* p, std::uint32_t v) noexcept {
  p[0] = static_cast<std::uint8_t>((v >> 24U) & 0xFFU);
  p[1] = static_cast<std::uint8_t>((v >> 16U) & 0xFFU);
  p[2] = static_cast<std::uint8_t>((v >> 8U) & 0xFFU);
  p[3] = static_cast<std::uint8_t>(v & 0xFFU);
}

void WriteBE64(std::uint8_t* p, std::uint64_t v) noexcept {
  WriteBE32(p, static_cast<std::uint32_t>((v >> 32U) & 0xFFFFFFFFULL));
  WriteBE32(p + 4, static_cast<std::uint32_t>(v & 0xFFFFFFFFULL));
}

void PwriteAll(int fd, std::uint64_t offset, const void* data, std::size_t len) {
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  std::size_t written = 0U;
  while (written < len) {
    const ssize_t n =
        ::pwrite(fd, bytes + written, len - written, static_cast<off_t>(offset + written));
    REQUIRE(n > 0);
    written += static_cast<std::size_t>(n);
  }
}

std::string BytesToString(const std::vector<std::byte>& bytes) {
  return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

std::vector<std::byte> StringToBytes(std::string_view text) {
  std::vector<std::byte> out(text.size());
  if (!text.empty()) {
    std::memcpy(out.data(), text.data(), text.size());
  }
  return out;
}

// Appends a GDFX entry at dword-aligned offset and returns its byte offset.
std::uint32_t AppendGdfxEntry(std::vector<std::uint8_t>& table, std::uint16_t left_dwords,
                              std::uint16_t right_dwords, std::uint32_t sector,
                              std::uint32_t length, std::uint8_t attr, std::string_view name) {
  while ((table.size() % 4U) != 0U) {
    table.push_back(0xFFU);
  }
  const auto offset = static_cast<std::uint32_t>(table.size());
  table.resize(offset + 14U + name.size(), 0U);
  WriteLE16(&table[offset + 0], left_dwords);
  WriteLE16(&table[offset + 2], right_dwords);
  WriteLE32(&table[offset + 4], sector);
  WriteLE32(&table[offset + 8], length);
  table[offset + 12] = attr;
  table[offset + 13] = static_cast<std::uint8_t>(name.size());
  std::memcpy(&table[offset + 14], name.data(), name.size());
  while ((table.size() % 4U) != 0U) {
    table.push_back(0xFFU);
  }
  return offset;
}

// Writes a sparse synthetic GDFX ISO image at any candidate partition offset.
// Layout (relative to partition_base):
//   Sector 32: GDFX Volume Descriptor ("MICROSOFT*XBOX*MEDIA")
//   Sector 33: Root directory table containing:
//     - "default.xex" (root B-tree node)
//     - "assets"      (left child -> directory at Sector 34)
//     - "readme.txt"  (right child -> file at Sector 37)
//   Sector 34: "assets" directory table containing:
//     - "map01.bin"   (file at Sector 38)
//   Sector 35..36: "default.xex" payload
void WriteSyntheticGdfxIso(const std::filesystem::path& iso_path, std::uint64_t partition_base,
                           std::string_view xex_payload, std::string_view map_payload,
                           std::string_view readme_payload, bool inject_cycle = false) {
  constexpr std::uint64_t kSector = 2048ULL;
  const int fd = ::open(iso_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
  REQUIRE(fd >= 0);

  // Build root directory B-tree:
  //   Entry 0 (offset 0):  "default.xex" (left -> Entry 1, right -> Entry 2)
  //   Entry 1:             "assets" (directory, sector 34)
  //   Entry 2:             "readme.txt" (file, sector 37)
  std::vector<std::uint8_t> root_dir;
  const std::uint32_t off0 = AppendGdfxEntry(
      root_dir, 0U, 0U, 35U, static_cast<std::uint32_t>(xex_payload.size()), 0x80U, "default.xex");
  const std::uint32_t off1 = AppendGdfxEntry(root_dir, 0U, 0U, 34U, 2048U, 0x10U, "assets");
  const std::uint32_t off2 =
      AppendGdfxEntry(root_dir, 0U, 0U, 37U, static_cast<std::uint32_t>(readme_payload.size()),
                      0x80U, "readme.txt");
  WriteLE16(&root_dir[off0 + 0], static_cast<std::uint16_t>(off1 / 4U));
  WriteLE16(&root_dir[off0 + 2], static_cast<std::uint16_t>(off2 / 4U));
  if (inject_cycle) {
    // Point Entry 1's left child back to Entry 2, and Entry 2's right child back to Entry 1.
    WriteLE16(&root_dir[off1 + 0], static_cast<std::uint16_t>(off2 / 4U));
    WriteLE16(&root_dir[off2 + 2], static_cast<std::uint16_t>(off1 / 4U));
  }
  root_dir.resize(kSector, 0xFFU);

  std::vector<std::uint8_t> sub_dir;
  (void)AppendGdfxEntry(sub_dir, 0U, 0U, 38U, static_cast<std::uint32_t>(map_payload.size()), 0x80U,
                        "map01.bin");
  sub_dir.resize(kSector, 0xFFU);

  // Volume descriptor at sector 32.
  std::array<std::uint8_t, kSector> vd{};
  constexpr std::string_view kMagic = "MICROSOFT*XBOX*MEDIA";
  std::memcpy(vd.data(), kMagic.data(), kMagic.size());
  WriteLE32(vd.data() + 20, 33U);
  WriteLE32(vd.data() + 24, static_cast<std::uint32_t>(root_dir.size()));
  WriteLE64(vd.data() + 28, 130000000000000000ULL);
  std::memcpy(vd.data() + (kSector - kMagic.size()), kMagic.data(), kMagic.size());

  const std::uint64_t end_sector = 38ULL + ((map_payload.size() + kSector - 1ULL) / kSector) + 2ULL;
  const std::uint64_t total_size = partition_base + (end_sector * kSector);
  REQUIRE(::ftruncate(fd, static_cast<off_t>(total_size)) == 0);

  PwriteAll(fd, partition_base + (32ULL * kSector), vd.data(), vd.size());
  PwriteAll(fd, partition_base + (33ULL * kSector), root_dir.data(), root_dir.size());
  PwriteAll(fd, partition_base + (34ULL * kSector), sub_dir.data(), sub_dir.size());
  PwriteAll(fd, partition_base + (35ULL * kSector), xex_payload.data(), xex_payload.size());
  PwriteAll(fd, partition_base + (37ULL * kSector), readme_payload.data(), readme_payload.size());
  PwriteAll(fd, partition_base + (38ULL * kSector), map_payload.data(), map_payload.size());

  ::close(fd);
}

// Builds a synthetic STFS/PIRS/CON container supporting >170 blocks (crossing L0->L1 boundary),
// both read-only and read-write (with active secondary hash table selection), nested directories,
// contiguous files, and non-contiguous chained files.
struct StfsBuildOptions {
  StfsMagic magic = StfsMagic::kPirs;
  std::uint32_t header_size = 0xAD0EU;
  std::uint32_t metadata_version = 2U;
  std::uint32_t content_type = 0x8000U;
  std::uint32_t title_id = 0x4D5307E6U;
  bool read_only = true;
  bool root_active_index = false;
  bool l0_secondary_active = false;  // For read-write L1 entry active_index bit 0x40
  bool inject_chain_cycle = false;
  std::string display_name = "Xello STFS Fixture";
};

void WriteSyntheticStfsPackage(const std::filesystem::path& path, const StfsBuildOptions& opts,
                               const std::vector<std::uint8_t>& big_contiguous_payload,
                               const std::vector<std::uint8_t>& chained_payload) {
  constexpr std::uint64_t kBlock = 4096ULL;
  constexpr std::uint32_t kPerTable = 170U;
  const std::uint32_t shift = opts.read_only ? 0U : 1U;
  const std::uint32_t t = 1U << shift;
  const std::uint64_t aligned_hdr =
      (static_cast<std::uint64_t>(opts.header_size) + 0xFFFULL) & ~0xFFFULL;

  const auto data_to_backing = [shift](std::uint32_t b) -> std::uint32_t {
    std::uint32_t base = ((b + kPerTable) / kPerTable) << shift;
    if (b >= kPerTable) {
      base += ((b + 28900U) / 28900U) << shift;
      if (b >= 28900U) {
        base += (1U << shift);
      }
    }
    return b + base;
  };

  // Block allocation plan:
  //   Block 0: File table block 0
  //   Block 1..N: big_contiguous_payload (spans well past block 170!)
  //   Scattered chained blocks after big_contiguous_payload:
  //     Place chained_payload blocks in reverse/interleaved order to strictly test L0 chain
  //     walking!
  const std::uint32_t big_blocks =
      static_cast<std::uint32_t>((big_contiguous_payload.size() + kBlock - 1ULL) / kBlock);
  const std::uint32_t chained_blocks =
      static_cast<std::uint32_t>((chained_payload.size() + kBlock - 1ULL) / kBlock);

  const std::uint32_t big_start = 1U;
  const std::uint32_t chain_base = big_start + big_blocks;
  // Build an intentionally scrambled chain order (e.g., last, 0, last-1, 1, ...).
  std::vector<std::uint32_t> chain_order;
  chain_order.reserve(chained_blocks);
  for (std::uint32_t i = 0U; i < chained_blocks; ++i) {
    // Interleave blocks across the range so sequential reads would fail if chaining were ignored.
    const std::uint32_t idx = (i % 2U == 0U) ? (chained_blocks - 1U - (i / 2U)) : (i / 2U);
    chain_order.push_back(chain_base + idx);
  }

  const std::uint32_t total_alloc = 1U + big_blocks + chained_blocks;
  const std::uint32_t max_backing = data_to_backing(total_alloc - 1U) + 1U;
  const std::uint64_t total_file_bytes =
      aligned_hdr + (static_cast<std::uint64_t>(max_backing) * kBlock);

  std::vector<std::uint8_t> image(static_cast<std::size_t>(total_file_bytes), 0U);

  // Header
  WriteBE32(&image[0x000], static_cast<std::uint32_t>(opts.magic));
  WriteBE32(&image[0x340], opts.header_size);
  WriteBE32(&image[0x344], opts.content_type);
  WriteBE32(&image[0x348], opts.metadata_version);
  WriteBE64(&image[0x34C], total_file_bytes - aligned_hdr);
  WriteBE32(&image[0x360], opts.title_id);
  WriteBE32(&image[0x3A9], 0U);  // STFS volume type

  // StfsVolumeDescriptor at 0x379
  std::uint8_t* vd = &image[0x379];
  vd[0] = 0x24U;
  vd[1] = 0U;
  vd[2] = static_cast<std::uint8_t>((opts.read_only ? 0x01U : 0x00U) |
                                    (opts.root_active_index ? 0x02U : 0x00U));
  WriteLE16(vd + 3, 1U);  // file_table_block_count = 1
  WriteLE24(vd + 5, 0U);  // file_table_block_number = 0
  WriteBE32(vd + 28, total_alloc);
  WriteBE32(vd + 32, 0U);

  // UTF-16BE display name at 0x411
  for (std::size_t i = 0U; i < opts.display_name.size() && i < 63U; ++i) {
    WriteBE16(&image[0x411 + (i * 2U)], static_cast<std::uint16_t>(opts.display_name[i]));
  }

  // Set L1 active_index bits if read-write & total_alloc > 170.
  const bool has_l1 = total_alloc > kPerTable;
  if (!opts.read_only && has_l1) {
    const std::uint32_t l1_slot = opts.root_active_index ? 1U : 0U;
    const std::uint32_t l1_backing = kPerTable + t + l1_slot;
    const std::uint64_t l1_off = aligned_hdr + (static_cast<std::uint64_t>(l1_backing) * kBlock);
    const std::uint32_t l0_count = (total_alloc + kPerTable - 1U) / kPerTable;
    for (std::uint32_t l0_idx = 0U; l0_idx < l0_count; ++l0_idx) {
      image[l1_off + (l0_idx * 24ULL) + 20ULL] = opts.l0_secondary_active ? 0x40U : 0x00U;
    }
  }

  const auto write_l0_next = [&](std::uint32_t data_blk, std::uint32_t next_blk) {
    const std::uint32_t l0_idx = data_blk / kPerTable;
    const std::uint32_t sub = data_blk % kPerTable;
    std::uint32_t active_slot = 0U;
    if (!opts.read_only) {
      active_slot =
          has_l1 ? (opts.l0_secondary_active ? 1U : 0U) : (opts.root_active_index ? 1U : 0U);
    }
    const std::uint32_t l0_backing = data_to_backing(l0_idx * kPerTable) - t + active_slot;
    const std::uint64_t entry_off =
        aligned_hdr + (static_cast<std::uint64_t>(l0_backing) * kBlock) + (sub * 24ULL);
    image[entry_off + 20ULL] = 0x80U;
    WriteBE24(&image[entry_off + 21ULL], next_blk);
  };

  // Write file table in data block 0:
  //   Slot 0: directory "nested" (path_indicator = 0xFFFF)
  //   Slot 1: contiguous file "big_crossing_l0.bin" in root (path_indicator = 0xFFFF)
  //   Slot 2: chained file "chained.dat" inside "nested" (path_indicator = 0)
  const std::uint64_t ft_off =
      aligned_hdr + (static_cast<std::uint64_t>(data_to_backing(0U)) * kBlock);
  const auto write_ft_entry = [&](std::size_t slot, std::string_view name, bool is_dir,
                                  bool contiguous, std::uint32_t alloc_blks,
                                  std::uint32_t start_blk, std::uint16_t path_ind,
                                  std::uint32_t fsize, std::uint32_t dos_ts) {
    std::uint8_t* e = &image[ft_off + (slot * 64ULL)];
    std::memcpy(e, name.data(), name.size());
    e[0x28] = static_cast<std::uint8_t>((name.size() & 0x3FU) | (contiguous ? 0x40U : 0x00U) |
                                        (is_dir ? 0x80U : 0x00U));
    WriteLE24(e + 0x29, alloc_blks);
    WriteLE24(e + 0x2C, alloc_blks);
    WriteLE24(e + 0x2F, start_blk);
    WriteBE16(e + 0x32, path_ind);
    WriteBE32(e + 0x34, fsize);
    WriteBE32(e + 0x38, dos_ts);
    WriteBE32(e + 0x3C, dos_ts);
  };

  // 2026-06-15 12:30:00 in FAT32 DOS timestamp format.
  constexpr std::uint32_t kDosTs =
      ((2026U - 1980U) << 25U) | (6U << 21U) | (15U << 16U) | (12U << 11U) | (30U << 5U);
  write_ft_entry(0U, "nested", true, false, 0U, 0U, 0xFFFFU, 0U, kDosTs);
  write_ft_entry(1U, "big_crossing_l0.bin", false, true, big_blocks, big_start, 0xFFFFU,
                 static_cast<std::uint32_t>(big_contiguous_payload.size()), kDosTs);
  write_ft_entry(2U, "chained.dat", false, false, chained_blocks,
                 chain_order.empty() ? 0U : chain_order.front(), 0U,
                 static_cast<std::uint32_t>(chained_payload.size()), kDosTs);

  write_l0_next(0U, StfsContainerDevice::kEndOfChain);

  // Copy big contiguous payload across blocks (including >170 crossing L1!).
  for (std::uint32_t i = 0U; i < big_blocks; ++i) {
    const std::uint32_t blk = big_start + i;
    const std::uint64_t off =
        aligned_hdr + (static_cast<std::uint64_t>(data_to_backing(blk)) * kBlock);
    const std::size_t src_off = static_cast<std::size_t>(i) * kBlock;
    const std::size_t copy_len =
        std::min<std::size_t>(kBlock, big_contiguous_payload.size() - src_off);
    std::memcpy(&image[off], big_contiguous_payload.data() + src_off, copy_len);
    write_l0_next(blk, (i + 1U < big_blocks) ? (blk + 1U) : StfsContainerDevice::kEndOfChain);
  }

  // Copy non-contiguous chained payload and link via L0 next_block entries.
  for (std::uint32_t i = 0U; i < chained_blocks; ++i) {
    const std::uint32_t blk = chain_order[i];
    const std::uint64_t off =
        aligned_hdr + (static_cast<std::uint64_t>(data_to_backing(blk)) * kBlock);
    const std::size_t src_off = static_cast<std::size_t>(i) * kBlock;
    const std::size_t copy_len = std::min<std::size_t>(kBlock, chained_payload.size() - src_off);
    std::memcpy(&image[off], chained_payload.data() + src_off, copy_len);
    std::uint32_t next_blk =
        (i + 1U < chained_blocks) ? chain_order[i + 1U] : StfsContainerDevice::kEndOfChain;
    if (opts.inject_chain_cycle && i + 1U < chained_blocks && i == 1U) {
      next_blk = chain_order[0];  // Create cycle!
    }
    write_l0_next(blk, next_blk);
  }

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  REQUIRE(out.is_open());
  out.write(reinterpret_cast<const char*>(image.data()),
            static_cast<std::streamsize>(image.size()));
  REQUIRE(out.good());
}

// Writes a synthetic GOD/SVOD package (header + <name>.data/Data0000) with either Standard GDF
// or Enhanced GDF layout and a payload crossing the 204-data-block SVOD hash page boundary!
void WriteSyntheticSvodPackage(const std::filesystem::path& header_path, bool enhanced_gdf,
                               const std::vector<std::uint8_t>& large_payload,
                               std::string_view small_payload) {
  constexpr std::uint64_t kSector = 2048ULL;
  constexpr std::uint64_t kPage = 4096ULL;

  // Build logical GDFX stream first:
  //   Standard GDF: sector 32 at logical 0x10000 (sector_bias = 0)
  //   Enhanced GDF: sector 32 at logical 0x00000 (sector_bias = 32)
  const std::uint64_t sector_bias = enhanced_gdf ? 32ULL : 0ULL;
  const std::uint32_t root_sector = 33U;
  const std::uint32_t small_sector = 34U;
  const std::uint32_t large_sector = 36U;  // Will span past 204*4096 = 835,584 bytes!

  std::vector<std::uint8_t> root_dir;
  const std::uint32_t off0 =
      AppendGdfxEntry(root_dir, 0U, 0U, small_sector,
                      static_cast<std::uint32_t>(small_payload.size()), 0x80U, "default.xex");
  const std::uint32_t off1 = AppendGdfxEntry(root_dir, 0U, 0U, large_sector,
                                             static_cast<std::uint32_t>(large_payload.size()),
                                             0x80U, "stream_crossing_204.bin");
  WriteLE16(&root_dir[off0 + 2], static_cast<std::uint16_t>(off1 / 4U));
  root_dir.resize(kSector, 0xFFU);

  std::array<std::uint8_t, kSector> vd{};
  constexpr std::string_view kMagic = "MICROSOFT*XBOX*MEDIA";
  std::memcpy(vd.data(), kMagic.data(), kMagic.size());
  WriteLE32(vd.data() + 20, root_sector);
  WriteLE32(vd.data() + 24, static_cast<std::uint32_t>(root_dir.size()));
  WriteLE64(vd.data() + 28, 131000000000000000ULL);
  std::memcpy(vd.data() + (kSector - kMagic.size()), kMagic.data(), kMagic.size());

  const std::uint64_t large_logical_off = (large_sector - sector_bias) * kSector;
  const std::uint64_t total_logical =
      ((large_logical_off + large_payload.size() + kPage - 1ULL) / kPage) * kPage;
  std::vector<std::uint8_t> logical_stream(static_cast<std::size_t>(total_logical), 0U);

  const std::uint64_t vd_off = (32ULL - sector_bias) * kSector;
  const std::uint64_t root_off = (root_sector - sector_bias) * kSector;
  const std::uint64_t small_off = (small_sector - sector_bias) * kSector;
  std::memcpy(&logical_stream[vd_off], vd.data(), vd.size());
  std::memcpy(&logical_stream[root_off], root_dir.data(), root_dir.size());
  std::memcpy(&logical_stream[small_off], small_payload.data(), small_payload.size());
  std::memcpy(&logical_stream[large_logical_off], large_payload.data(), large_payload.size());

  // Encode logical_stream into SVOD physical Data0000 (with L1 page + L0 hash page every 204
  // blocks).
  const std::uint64_t num_data_blocks = total_logical / kPage;
  REQUIRE(num_data_blocks <= XContentContainerDevice::kDataBlocksPerDataFile);
  const std::uint64_t l0_groups = (num_data_blocks + 203ULL) / 204ULL;
  const std::uint64_t total_phys_pages = 1ULL + l0_groups + num_data_blocks;
  std::vector<std::uint8_t> data0000(static_cast<std::size_t>(total_phys_pages * kPage), 0xA5U);

  for (std::uint64_t blk = 0U; blk < num_data_blocks; ++blk) {
    const auto loc = XContentContainerDevice::LogicalOffsetToPhysical(blk * kPage);
    REQUIRE(loc.data_file_index == 0U);
    REQUIRE(loc.file_offset + kPage <= data0000.size());
    std::memcpy(&data0000[loc.file_offset], &logical_stream[blk * kPage], kPage);
  }

  const std::filesystem::path data_dir =
      header_path.parent_path() / (header_path.filename().string() + ".data");
  std::filesystem::create_directories(data_dir);
  {
    std::ofstream df(data_dir / "Data0000", std::ios::binary | std::ios::trunc);
    REQUIRE(df.is_open());
    df.write(reinterpret_cast<const char*>(data0000.data()),
             static_cast<std::streamsize>(data0000.size()));
    REQUIRE(df.good());
  }

  // Write LIVE SVOD header file.
  std::vector<std::uint8_t> hdr(0xB000U, 0U);
  WriteBE32(&hdr[0x000], static_cast<std::uint32_t>(StfsMagic::kLive));
  WriteBE32(&hdr[0x340], 0xAD0EU);
  WriteBE32(&hdr[0x344], 0x7000U);  // Games on Demand
  WriteBE32(&hdr[0x348], 2U);
  WriteBE32(&hdr[0x360], 0x4D5307E6U);
  hdr[0x379] = 0x24U;                                // SvodVolumeDescriptor.descriptor_size
  hdr[0x379 + 0x18] = enhanced_gdf ? 0x40U : 0x00U;  // features
  WriteLE24(&hdr[0x379 + 0x19], static_cast<std::uint32_t>(num_data_blocks));
  WriteLE24(&hdr[0x379 + 0x1C], enhanced_gdf ? 32U : 0U);
  WriteBE32(&hdr[0x3A9], 1U);  // volume_type = SVOD
  WriteBE32(&hdr[0x3AD], 1U);  // data_file_count = 1
  WriteBE64(&hdr[0x3B1], data0000.size());

  const std::string title = enhanced_gdf ? "SVOD Enhanced" : "SVOD Standard";
  for (std::size_t i = 0U; i < title.size(); ++i) {
    WriteBE16(&hdr[0x411 + (i * 2U)], static_cast<std::uint16_t>(title[i]));
  }

  std::ofstream hf(header_path, std::ios::binary | std::ios::trunc);
  REQUIRE(hf.is_open());
  hf.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
  REQUIRE(hf.good());
}

}  // namespace

// ============================================================================
// 1. Path Normalization, Mount Table & Symbolic Links
// ============================================================================

TEST_CASE("VirtualFileSystem normalizes paths and resolves symbolic links", "[vfs]") {
  CHECK(VirtualFileSystem::NormalizePath("game:/Assets//Sub\\default.xex") ==
        R"(game:\Assets\Sub\default.xex)");
  CHECK(VirtualFileSystem::NormalizePath("game:default.xex") == R"(game:\default.xex)");
  CHECK(VirtualFileSystem::NormalizePath("d:media/intro.bik") == R"(d:\media\intro.bik)");
  CHECK(VirtualFileSystem::NormalizePath(R"(\??\GAME:\a\b\..\c\.\file.bin\)") ==
        R"(GAME:\a\c\file.bin)");
  CHECK(VirtualFileSystem::NormalizePath("/Device/Cdrom0/") == R"(\Device\Cdrom0)");
  CHECK(VirtualFileSystem::NormalizePath("d:/media/intro.bik") == R"(d:\media\intro.bik)");

  VirtualFileSystem vfs;
  CHECK(vfs.ResolveSymbolicLinks("game:/default.xex") == R"(\Device\Cdrom0\default.xex)");
  CHECK(vfs.ResolveSymbolicLinks("game:default.xex") == R"(\Device\Cdrom0\default.xex)");
  CHECK(vfs.ResolveSymbolicLinks("D:\\DEFAULT.XEX") == R"(\Device\Cdrom0\DEFAULT.XEX)");
  CHECK(vfs.ResolveSymbolicLinks("cache:/shader.bin") == R"(\Device\Harddisk0\Cache0\shader.bin)");
  CHECK(vfs.ResolveSymbolicLinks("content:/0000000000000000") ==
        R"(\Device\Content0\0000000000000000)");
  CHECK(vfs.ResolveSymbolicLinks("update:/tu.xexp") == R"(\Device\Update0\tu.xexp)");

  REQUIRE(vfs.RegisterSymbolicLink("custom:", "game:\\assets"));
  CHECK(vfs.ResolveSymbolicLinks("CUSTOM:/maps/m10.map") ==
        R"(\Device\Cdrom0\assets\maps\m10.map)");
  CHECK(vfs.UnregisterSymbolicLink("custom:"));
  CHECK(vfs.ResolveSymbolicLinks("custom:/maps/m10.map") == R"(custom:\maps\m10.map)");

  // Mount/Unmount/FindDevice/DumpMountTable checks.
  ScopedTempDir tmp;
  auto dev = std::make_unique<HostPathDevice>(std::string(kHarddiskPartition1Path), tmp.path());
  VfsDevice* dev_raw = dev.get();
  REQUIRE(vfs.MountDevice(std::move(dev)) == VfsStatus::kSuccess);
  CHECK(vfs.MountedDevices().size() == 1U);
  CHECK(vfs.FindDevice(R"(\Device\Harddisk0\Partition1\save.bin)") == dev_raw);
  std::ostringstream dump;
  vfs.DumpMountTable(dump);
  CHECK(dump.str().find(R"(\Device\Harddisk0\Partition1)") != std::string::npos);
  REQUIRE(vfs.UnmountDevice(kHarddiskPartition1Path) == VfsStatus::kSuccess);
  CHECK(vfs.MountedDevices().empty());
  CHECK(vfs.UnmountDevice(kHarddiskPartition1Path) == VfsStatus::kNotFound);
}

// ============================================================================
// 2. DiscImageDevice (GDFX ISO/XISO) across ALL 5 candidate offsets + Cycle Guard
// ============================================================================

TEST_CASE("DiscImageDevice probes XGD3, XGD2, Legacy XISO, and Trimmed XISO offsets", "[vfs]") {
  ScopedTempDir tmp;

  struct FormatCase {
    const char* filename;
    std::uint64_t offset;
    DiscImageFormat expected;
  };
  constexpr std::array<FormatCase, 5> kCases = {{
      {"trimmed.xiso", 0x00000000ULL, DiscImageFormat::kTrimmedXiso},
      {"legacy_a.iso", 0x0000FB20ULL, DiscImageFormat::kLegacyXisoA},
      {"legacy_b.iso", 0x00020600ULL, DiscImageFormat::kLegacyXisoB},
      {"redump_xgd3.iso", 0x02080000ULL, DiscImageFormat::kRedumpXgd3},
      {"redump_xgd2.iso", 0x0FD90000ULL, DiscImageFormat::kRedumpXgd2},
  }};

  const std::string xex_payload = std::string("XEX2") + std::string(3000U, 'X');
  const std::string map_payload = "GDFX_SUBDIR_MAP_PAYLOAD_0123456789";
  const std::string readme_payload = "Hello from Xello GDFX";

  for (const auto& tc : kCases) {
    const std::filesystem::path iso_path = tmp.path() / tc.filename;
    WriteSyntheticGdfxIso(iso_path, tc.offset, xex_payload, map_payload, readme_payload);

    CHECK(DetectPackageFormat(iso_path) == PackageFormat::kDiscImage);

    VirtualFileSystem vfs;
    const AutoMountResult mounted = vfs.AutoMountPackage(iso_path);
    REQUIRE(mounted.status == VfsStatus::kSuccess);
    CHECK(mounted.format == PackageFormat::kDiscImage);
    REQUIRE(mounted.device != nullptr);

    auto* disc = dynamic_cast<DiscImageDevice*>(mounted.device);
    REQUIRE(disc != nullptr);
    CHECK(disc->detected_format() == tc.expected);
    CHECK(disc->partition_offset() == tc.offset);
    CHECK(disc->IsReadOnly());

    // Case-insensitive lookup via game:, d:, and \Device\Cdrom0.
    std::vector<std::byte> xex_bytes;
    REQUIRE(vfs.ReadFileAll("GAME:/DEFAULT.XEX", &xex_bytes) == VfsStatus::kSuccess);
    CHECK(BytesToString(xex_bytes) == xex_payload);

    std::vector<std::byte> map_bytes;
    REQUIRE(vfs.ReadFileAll(R"(d:\ASSETS\MAP01.BIN)", &map_bytes) == VfsStatus::kSuccess);
    CHECK(BytesToString(map_bytes) == map_payload);

    // Random-access ReadSync on readme.txt + write rejection.
    std::unique_ptr<VfsFile> file;
    REQUIRE(vfs.OpenFile(R"(\Device\Cdrom0\readme.txt)", VfsFileAccess::kReadOnly, &file) ==
            VfsStatus::kSuccess);
    std::array<std::byte, 5> slice{};
    std::size_t nread = 0U;
    REQUIRE(file->ReadSync(slice, 11U, &nread) == VfsStatus::kSuccess);
    CHECK(nread == 5U);
    CHECK(std::string_view(reinterpret_cast<const char*>(slice.data()), nread) == "Xello");

    std::size_t nwritten = 99U;
    CHECK(file->WriteSync(slice, 0U, &nwritten) == VfsStatus::kReadOnly);
    CHECK(nwritten == 0U);
    file->Close();
    CHECK(file->ReadSync(slice, 0U, &nread) == VfsStatus::kClosed);

    // DumpTree sanity check.
    std::ostringstream tree_out;
    disc->DumpTree(tree_out);
    CHECK(tree_out.str().find("default.xex") != std::string::npos);
    CHECK(tree_out.str().find("map01.bin") != std::string::npos);
  }
}

TEST_CASE("DiscImageDevice rejects cyclic GDFX B-tree safely without hanging", "[vfs]") {
  ScopedTempDir tmp;
  const std::filesystem::path corrupt_iso = tmp.path() / "cyclic.iso";
  WriteSyntheticGdfxIso(corrupt_iso, 0x00000000ULL, "XEX2data", "map", "readme",
                        /*inject_cycle=*/true);

  DiscImageDevice disc(std::string(kCdromDevicePath), corrupt_iso);
  CHECK(disc.Mount() == VfsStatus::kInvalidFormat);
  CHECK(!disc.is_mounted());
}

// ============================================================================
// 3. Multi-Disc Swap
// ============================================================================

TEST_CASE("VirtualFileSystem SwapDisc remounts Cdrom0 and fires disc-change callbacks", "[vfs]") {
  ScopedTempDir tmp;
  const std::filesystem::path disc1_path = tmp.path() / "disc1.iso";
  const std::filesystem::path disc2_path = tmp.path() / "disc2.iso";
  WriteSyntheticGdfxIso(disc1_path, 0x00000000ULL, "XEX2_DISC1", "MAP_DISC1", "DISC_ONE");
  WriteSyntheticGdfxIso(disc2_path, 0x02080000ULL, "XEX2_DISC2", "MAP_DISC2", "DISC_TWO");

  VirtualFileSystem vfs;
  REQUIRE(vfs.AutoMountPackage(disc1_path).status == VfsStatus::kSuccess);

  std::vector<std::byte> buf;
  REQUIRE(vfs.ReadFileAll("game:/readme.txt", &buf) == VfsStatus::kSuccess);
  CHECK(BytesToString(buf) == "DISC_ONE");

  int callback_count = 0;
  std::string callback_mount;
  std::uint64_t callback_gen = 0U;
  VfsDevice* callback_dev = nullptr;

  const std::uint64_t token = vfs.RegisterDiscChangeCallback(
      [&](std::string_view mount_path, VfsDevice* new_dev, std::uint64_t gen) {
        ++callback_count;
        callback_mount = std::string(mount_path);
        callback_dev = new_dev;
        callback_gen = gen;
        // Verify callback can safely query VFS without deadlocking.
        CHECK(vfs.ResolvePath("game:/readme.txt") != nullptr);
      });

  auto disc2 = std::make_unique<DiscImageDevice>(std::string(kCdromDevicePath), disc2_path);
  VfsDevice* expected_ptr = disc2.get();
  REQUIRE(vfs.SwapDisc(std::move(disc2)) == VfsStatus::kSuccess);

  CHECK(callback_count == 1);
  CHECK(callback_mount == kCdromDevicePath);
  CHECK(callback_dev == expected_ptr);
  CHECK(callback_gen == 1U);
  CHECK(vfs.disc_swap_generation() == 1U);

  REQUIRE(vfs.ReadFileAll("d:/readme.txt", &buf) == VfsStatus::kSuccess);
  CHECK(BytesToString(buf) == "DISC_TWO");
  REQUIRE(vfs.ReadFileAll("game:/assets/map01.bin", &buf) == VfsStatus::kSuccess);
  CHECK(BytesToString(buf) == "MAP_DISC2");

  CHECK(vfs.UnregisterDiscChangeCallback(token));
  auto disc1_again = std::make_unique<DiscImageDevice>(std::string(kCdromDevicePath), disc1_path);
  REQUIRE(vfs.SwapDisc(std::move(disc1_again)) == VfsStatus::kSuccess);
  CHECK(callback_count == 1);  // Unregistered callback was not fired again.
  CHECK(vfs.disc_swap_generation() == 2U);
}

// ============================================================================
// 4. DiscZArchiveDevice (.zar)
// ============================================================================

TEST_CASE("DiscZArchiveDevice mounts .zar archives and reads across 64 KiB Zstd blocks", "[vfs]") {
  ScopedTempDir tmp;
  const std::filesystem::path zar_path = tmp.path() / "game_test.zar";

  // Build deterministic >150 KiB payload spanning 3 x 64 KiB ZArchive compressed blocks.
  std::vector<std::uint8_t> big_payload(150000U);
  for (std::size_t i = 0U; i < big_payload.size(); ++i) {
    big_payload[i] = static_cast<std::uint8_t>((i * 31U + 17U) & 0xFFU);
  }
  constexpr std::string_view kXex = "XEX2_ZARCHIVE_TEST";

  {
    std::ofstream out_stream(zar_path, std::ios::binary | std::ios::trunc);
    REQUIRE(out_stream.is_open());
    const auto new_file_cb = [](const std::int32_t, void*) {};
    const auto write_cb = [](const void* data, std::size_t len, void* ctx) {
      auto* s = static_cast<std::ofstream*>(ctx);
      s->write(static_cast<const char*>(data), static_cast<std::streamsize>(len));
    };

    ZArchiveWriter writer(new_file_cb, write_cb, &out_stream);
    REQUIRE(writer.MakeDir("content/levels", true));
    REQUIRE(writer.StartNewFile("default.xex"));
    writer.AppendData(kXex.data(), kXex.size());
    REQUIRE(writer.StartNewFile("content/levels/level0.bin"));
    writer.AppendData(big_payload.data(), big_payload.size());
    writer.Finalize();
    REQUIRE(out_stream.good());
  }

  CHECK(DetectPackageFormat(zar_path) == PackageFormat::kZArchive);

  VirtualFileSystem vfs;
  const AutoMountResult mounted = vfs.AutoMountPackage(zar_path);
  REQUIRE(mounted.status == VfsStatus::kSuccess);
  CHECK(mounted.format == PackageFormat::kZArchive);
  REQUIRE(mounted.device != nullptr);
  CHECK(mounted.device->FormatName() == "ZArchive (.zar)");

  std::vector<std::byte> xex_out;
  REQUIRE(vfs.ReadFileAll("game:/DEFAULT.XEX", &xex_out) == VfsStatus::kSuccess);
  CHECK(BytesToString(xex_out) == kXex);

  // Random-access read straddling the 64 KiB (65536) and 128 KiB (131072) ZArchive block edges.
  std::unique_ptr<VfsFile> level_file;
  REQUIRE(vfs.OpenFile(R"(game:\CONTENT\LEVELS\LEVEL0.BIN)", VfsFileAccess::kReadOnly,
                       &level_file) == VfsStatus::kSuccess);
  std::vector<std::byte> slice(70000U);
  std::size_t nread = 0U;
  constexpr std::uint64_t kOffset = 63000ULL;
  REQUIRE(level_file->ReadSync(slice, kOffset, &nread) == VfsStatus::kSuccess);
  REQUIRE(nread == slice.size());
  CHECK(std::memcmp(slice.data(), big_payload.data() + kOffset, slice.size()) == 0);
}

// ============================================================================
// 5. StfsContainerDevice (STFS / PIRS / CON) — >170 Blocks + Chained Blocks
// ============================================================================

TEST_CASE("StfsContainerDevice parses PIRS (RO) and CON (RW) across L0/L1 and chained blocks",
          "[vfs]") {
  ScopedTempDir tmp;

  // 205 blocks = 839,680 bytes -> crosses the 170-block L0->L1->L0#1 boundary!
  std::vector<std::uint8_t> big_payload(205U * 4096U - 123U);
  for (std::size_t i = 0U; i < big_payload.size(); ++i) {
    big_payload[i] = static_cast<std::uint8_t>(((i >> 8U) ^ (i * 13U)) & 0xFFU);
  }

  // 9 non-contiguous scrambled blocks = 35,000 bytes.
  std::vector<std::uint8_t> chained_payload(35000U);
  for (std::size_t i = 0U; i < chained_payload.size(); ++i) {
    chained_payload[i] = static_cast<std::uint8_t>((0xA0U + (i * 7U)) & 0xFFU);
  }

  // Case A: Retail PIRS read-only format (metadata v2, header_size 0xAD0E, block_sep = 0x01).
  {
    const std::filesystem::path pirs_path = tmp.path() / "synthetic_pirs";
    StfsBuildOptions opts{};
    opts.magic = StfsMagic::kPirs;
    opts.header_size = 0xAD0EU;
    opts.metadata_version = 2U;
    opts.read_only = true;
    opts.display_name = "Retail PIRS Test";
    WriteSyntheticStfsPackage(pirs_path, opts, big_payload, chained_payload);

    CHECK(DetectPackageFormat(pirs_path) == PackageFormat::kStfs);

    VirtualFileSystem vfs;
    const AutoMountResult mounted = vfs.AutoMountPackage(pirs_path, kContentDevicePath);
    REQUIRE(mounted.status == VfsStatus::kSuccess);
    CHECK(mounted.format == PackageFormat::kStfs);

    auto* stfs = dynamic_cast<StfsContainerDevice*>(mounted.device);
    REQUIRE(stfs != nullptr);
    CHECK(stfs->header_info().magic == StfsMagic::kPirs);
    CHECK(stfs->header_info().read_only_format);
    CHECK(stfs->header_info().title_id == 0x4D5307E6U);
    CHECK(stfs->header_info().display_name == "Retail PIRS Test");
    CHECK(stfs->DataBlockToFileOffset(0U) == 0xC000ULL);
    CHECK(stfs->DataBlockToFileOffset(170U) == 0xB8000ULL);

    std::vector<std::byte> read_big;
    REQUIRE(vfs.ReadFileAll("content:/BIG_CROSSING_L0.BIN", &read_big) == VfsStatus::kSuccess);
    REQUIRE(read_big.size() == big_payload.size());
    CHECK(std::memcmp(read_big.data(), big_payload.data(), big_payload.size()) == 0);

    std::vector<std::byte> read_chained;
    REQUIRE(vfs.ReadFileAll(R"(content:\NESTED\CHAINED.DAT)", &read_chained) ==
            VfsStatus::kSuccess);
    REQUIRE(read_chained.size() == chained_payload.size());
    CHECK(std::memcmp(read_chained.data(), chained_payload.data(), chained_payload.size()) == 0);

    const VfsEntry* entry = vfs.ResolvePath("content:/nested/chained.dat");
    REQUIRE(entry != nullptr);
    CHECK(entry->timestamps().write_timestamp > 0U);
  }

  // Case B: CON read-write format (metadata v0, header_size 0x971A, block_sep = 0x02,
  // secondary L1 + secondary L0 tables active!).
  {
    const std::filesystem::path con_path = tmp.path() / "synthetic_con";
    StfsBuildOptions opts{};
    opts.magic = StfsMagic::kCon;
    opts.header_size = 0x971AU;
    opts.metadata_version = 0U;
    opts.content_type = 0x0001U;
    opts.read_only = false;
    opts.root_active_index = true;
    opts.l0_secondary_active = true;
    opts.display_name = "Savegame CON RW";
    WriteSyntheticStfsPackage(con_path, opts, big_payload, chained_payload);

    StfsContainerDevice stfs(std::string(kContentDevicePath), con_path);
    REQUIRE(stfs.Mount() == VfsStatus::kSuccess);
    CHECK(stfs.header_info().magic == StfsMagic::kCon);
    CHECK(!stfs.header_info().read_only_format);
    CHECK(stfs.header_info().root_active_index);
    CHECK(stfs.DataBlockToFileOffset(0U) == 0xC000ULL);
    CHECK(stfs.DataBlockToFileOffset(170U) == 0xBA000ULL);

    VfsEntry* big_entry = stfs.ResolvePath("big_crossing_l0.bin");
    REQUIRE(big_entry != nullptr);
    std::vector<std::byte> out_big;
    REQUIRE(big_entry->ReadAll(&out_big) == VfsStatus::kSuccess);
    REQUIRE(out_big.size() == big_payload.size());
    CHECK(std::memcmp(out_big.data(), big_payload.data(), big_payload.size()) == 0);

    VfsEntry* chain_entry = stfs.ResolvePath("nested/chained.dat");
    REQUIRE(chain_entry != nullptr);
    std::vector<std::byte> out_chain;
    REQUIRE(chain_entry->ReadAll(&out_chain) == VfsStatus::kSuccess);
    REQUIRE(out_chain.size() == chained_payload.size());
    CHECK(std::memcmp(out_chain.data(), chained_payload.data(), chained_payload.size()) == 0);
  }

  // Case C: Cyclic L0 block chain rejected cleanly.
  {
    const std::filesystem::path bad_path = tmp.path() / "cyclic_stfs";
    StfsBuildOptions opts{};
    opts.inject_chain_cycle = true;
    WriteSyntheticStfsPackage(bad_path, opts, std::vector<std::uint8_t>(4096U, 0x11U),
                              chained_payload);
    StfsContainerDevice stfs(std::string(kContentDevicePath), bad_path);
    CHECK(stfs.Mount() == VfsStatus::kInvalidFormat);
  }
}

// ============================================================================
// 6. XContentContainerDevice (GOD / SVOD) — Hash-Page Skipping + Standard/Enhanced GDF
// ============================================================================

TEST_CASE("XContentContainerDevice maps SVOD offsets and skips 204-block hash pages", "[vfs]") {
  // Verify exact SVOD physical mapping math across L0 hash page and Data0000->Data0001 edges.
  {
    const auto p0 = XContentContainerDevice::LogicalOffsetToPhysical(0ULL);
    CHECK(p0.data_file_index == 0U);
    CHECK(p0.file_offset == 0x2000ULL);
    CHECK(p0.contiguous_bytes_available == 204ULL * 4096ULL);

    const auto p203 = XContentContainerDevice::LogicalOffsetToPhysical(203ULL * 4096ULL);
    CHECK(p203.data_file_index == 0U);
    CHECK(p203.file_offset == 0xCD000ULL);
    CHECK(p203.contiguous_bytes_available == 4096ULL);

    // Block 204 skips L0 hash page #1 at 0xCE000 -> lands at 0xCF000!
    const auto p204 = XContentContainerDevice::LogicalOffsetToPhysical(204ULL * 4096ULL);
    CHECK(p204.data_file_index == 0U);
    CHECK(p204.file_offset == 0xCF000ULL);

    // Last block of Data0000 (41411) -> 0xA28F000; first block of Data0001 (41412) -> 0x2000!
    const auto p_last0 = XContentContainerDevice::LogicalOffsetToPhysical(41411ULL * 4096ULL);
    CHECK(p_last0.data_file_index == 0U);
    CHECK(p_last0.file_offset == 0xA28F000ULL);

    const auto p_first1 = XContentContainerDevice::LogicalOffsetToPhysical(41412ULL * 4096ULL);
    CHECK(p_first1.data_file_index == 1U);
    CHECK(p_first1.file_offset == 0x2000ULL);
  }

  ScopedTempDir tmp;

  // Payload > 204 * 4096 bytes (860,000 bytes) crossing L0 hash page boundary inside Data0000!
  std::vector<std::uint8_t> large_payload(860000U);
  for (std::size_t i = 0U; i < large_payload.size(); ++i) {
    large_payload[i] = static_cast<std::uint8_t>(((i * 29U) ^ (i >> 7U)) & 0xFFU);
  }

  for (const bool enhanced : {false, true}) {
    const std::filesystem::path hdr_path =
        tmp.path() / (enhanced ? "4D5307E6_ENH" : "4D5307E6_STD");
    const std::string small_payload = enhanced ? "XEX2_SVOD_ENHANCED" : "XEX2_SVOD_STANDARD";
    WriteSyntheticSvodPackage(hdr_path, enhanced, large_payload, small_payload);

    CHECK(DetectPackageFormat(hdr_path) == PackageFormat::kSvod);

    VirtualFileSystem vfs;
    const AutoMountResult mounted = vfs.AutoMountPackage(hdr_path);
    REQUIRE(mounted.status == VfsStatus::kSuccess);
    CHECK(mounted.format == PackageFormat::kSvod);

    auto* svod = dynamic_cast<XContentContainerDevice*>(mounted.device);
    REQUIRE(svod != nullptr);
    CHECK(svod->header_info().layout_type ==
          (enhanced ? SvodLayoutType::kEnhancedGdf : SvodLayoutType::kStandardGdf));
    CHECK(svod->header_info().data_file_count == 1U);

    std::vector<std::byte> xex_bytes;
    REQUIRE(vfs.ReadFileAll("game:/default.xex", &xex_bytes) == VfsStatus::kSuccess);
    CHECK(BytesToString(xex_bytes) == small_payload);

    std::vector<std::byte> stream_bytes;
    REQUIRE(vfs.ReadFileAll("game:/STREAM_CROSSING_204.BIN", &stream_bytes) == VfsStatus::kSuccess);
    REQUIRE(stream_bytes.size() == large_payload.size());
    CHECK(std::memcmp(stream_bytes.data(), large_payload.data(), large_payload.size()) == 0);
  }

  // Multi-file GOD/SVOD (Data0000 + Data0001) sparse fixture verifying cross-file file reads.
  {
    const std::filesystem::path multi_hdr = tmp.path() / "4D5307E6_MULTI";
    const std::filesystem::path data_dir = tmp.path() / "4D5307E6_MULTI.data";
    std::filesystem::create_directories(data_dir);

    constexpr std::uint64_t kSector = 2048ULL;
    constexpr std::uint64_t kPage = 4096ULL;
    // Place a 12 KiB file straddling the exact Data0000 -> Data0001 boundary:
    // Data0000 holds logical blocks 0..41411 (sectors 0..82823).
    // Start file at sector 82822 (last 4 KiB block of Data0000) spanning 12 KiB into Data0001!
    constexpr std::uint32_t kStraddleSector = 82822U;
    std::vector<std::uint8_t> straddle_payload(12288U);
    for (std::size_t i = 0U; i < straddle_payload.size(); ++i) {
      straddle_payload[i] = static_cast<std::uint8_t>((i * 19U + 5U) & 0xFFU);
    }

    std::vector<std::uint8_t> root_dir;
    (void)AppendGdfxEntry(root_dir, 0U, 0U, kStraddleSector,
                          static_cast<std::uint32_t>(straddle_payload.size()), 0x80U,
                          "cross_volume.bin");
    root_dir.resize(kSector, 0xFFU);

    std::array<std::uint8_t, kSector> vd{};
    constexpr std::string_view kMagic = "MICROSOFT*XBOX*MEDIA";
    std::memcpy(vd.data(), kMagic.data(), kMagic.size());
    WriteLE32(vd.data() + 20, 33U);
    WriteLE32(vd.data() + 24, static_cast<std::uint32_t>(root_dir.size()));
    WriteLE64(vd.data() + 28, 131000000000000000ULL);
    std::memcpy(vd.data() + (kSector - kMagic.size()), kMagic.data(), kMagic.size());

    // Sparse Data0000 of full 0xA290000 physical size.
    const int fd0 = ::open((data_dir / "Data0000").c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    REQUIRE(fd0 >= 0);
    REQUIRE(::ftruncate(
                fd0, static_cast<off_t>(XContentContainerDevice::kFullPhysicalDataFileBytes)) == 0);
    const auto vd_loc = XContentContainerDevice::LogicalOffsetToPhysical(32ULL * kSector);
    const auto root_loc = XContentContainerDevice::LogicalOffsetToPhysical(33ULL * kSector);
    const auto part0_loc =
        XContentContainerDevice::LogicalOffsetToPhysical(kStraddleSector * kSector);
    REQUIRE(part0_loc.data_file_index == 0U);
    PwriteAll(fd0, vd_loc.file_offset, vd.data(), vd.size());
    PwriteAll(fd0, root_loc.file_offset, root_dir.data(), root_dir.size());
    PwriteAll(fd0, part0_loc.file_offset, straddle_payload.data(), kPage);
    ::close(fd0);

    // Data0001 with L1 page + L0 page + 4 data pages.
    const std::uint64_t df1_size = 6ULL * kPage;
    const int fd1 = ::open((data_dir / "Data0001").c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    REQUIRE(fd1 >= 0);
    REQUIRE(::ftruncate(fd1, static_cast<off_t>(df1_size)) == 0);
    const auto part1_loc =
        XContentContainerDevice::LogicalOffsetToPhysical((kStraddleSector * kSector) + kPage);
    REQUIRE(part1_loc.data_file_index == 1U);
    REQUIRE(part1_loc.file_offset == 0x2000ULL);
    PwriteAll(fd1, part1_loc.file_offset, straddle_payload.data() + kPage,
              straddle_payload.size() - kPage);
    ::close(fd1);

    std::vector<std::uint8_t> hdr(0xB000U, 0U);
    WriteBE32(&hdr[0x000], static_cast<std::uint32_t>(StfsMagic::kLive));
    WriteBE32(&hdr[0x340], 0xAD0EU);
    WriteBE32(&hdr[0x344], 0x7000U);
    WriteBE32(&hdr[0x348], 2U);
    WriteBE32(&hdr[0x360], 0x4D5307E6U);
    hdr[0x379] = 0x24U;
    hdr[0x379 + 0x18] = 0x00U;
    WriteLE24(&hdr[0x379 + 0x19], 41416U);
    WriteLE24(&hdr[0x379 + 0x1C], 0U);
    WriteBE32(&hdr[0x3A9], 1U);
    WriteBE32(&hdr[0x3AD], 2U);
    WriteBE64(&hdr[0x3B1], XContentContainerDevice::kFullPhysicalDataFileBytes + df1_size);
    std::ofstream hf(multi_hdr, std::ios::binary | std::ios::trunc);
    REQUIRE(hf.is_open());
    hf.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    REQUIRE(hf.good());
    hf.close();

    VirtualFileSystem vfs;
    const AutoMountResult mounted = vfs.AutoMountPackage(multi_hdr);
    REQUIRE(mounted.status == VfsStatus::kSuccess);
    CHECK(mounted.format == PackageFormat::kSvod);

    std::vector<std::byte> cross_bytes;
    REQUIRE(vfs.ReadFileAll("game:/CROSS_VOLUME.BIN", &cross_bytes) == VfsStatus::kSuccess);
    REQUIRE(cross_bytes.size() == straddle_payload.size());
    CHECK(std::memcmp(cross_bytes.data(), straddle_payload.data(), straddle_payload.size()) == 0);
  }
}

// ============================================================================
// 7. HostPathDevice — Case-Insensitive Resolution, Read/Write & Immediate Size Sync
// ============================================================================

TEST_CASE("HostPathDevice supports case-insensitive R/W and immediate size sync", "[vfs]") {
  ScopedTempDir tmp;
  const std::filesystem::path root_dir = tmp.path() / "host_hdd";
  std::filesystem::create_directories(root_dir / "SaveData");
  {
    std::ofstream f(root_dir / "SaveData" / "Profile.bin", std::ios::binary);
    f << "INITIAL_DATA";
  }

  CHECK(DetectPackageFormat(root_dir) == PackageFormat::kHostDirectory);

  VirtualFileSystem vfs;
  const AutoMountResult mounted =
      vfs.AutoMountPackage(root_dir, kHarddiskPartition1Path, /*host_dir_read_only=*/false);
  REQUIRE(mounted.status == VfsStatus::kSuccess);
  CHECK(mounted.format == PackageFormat::kHostDirectory);
  REQUIRE(vfs.RegisterSymbolicLink("hdd:", kHarddiskPartition1Path));

  // Case-insensitive lookup and read.
  VfsEntry* existing = vfs.ResolvePath("hdd:/savedata/PROFILE.BIN");
  REQUIRE(existing != nullptr);
  CHECK(existing->size() == 12U);

  // Create new subdirectory & file, write data, and confirm IMMEDIATE entry->size() sync!
  VfsEntry* dir_entry = nullptr;
  REQUIRE(vfs.CreateEntry("hdd:/SaveData/Slot0", VfsAttributes::kDirectory, &dir_entry) ==
          VfsStatus::kSuccess);
  REQUIRE(dir_entry != nullptr);
  CHECK(dir_entry->is_directory());

  VfsEntry* save_entry = nullptr;
  REQUIRE(vfs.CreateEntry("hdd:/savedata/slot0/checkpoint.sav", VfsAttributes::kNormal,
                          &save_entry) == VfsStatus::kSuccess);
  REQUIRE(save_entry != nullptr);
  CHECK(save_entry->size() == 0U);

  std::unique_ptr<VfsFile> save_file;
  REQUIRE(save_entry->Open(VfsFileAccess::kReadWrite, &save_file) == VfsStatus::kSuccess);
  const auto payload = StringToBytes("CHECKPOINT_HEADER_PAYLOAD_123456");
  std::size_t nwritten = 0U;
  REQUIRE(save_file->WriteSync(payload, 0U, &nwritten) == VfsStatus::kSuccess);
  CHECK(nwritten == payload.size());
  // Immediate host file-size synchronization WITHOUT closing or remounting!
  CHECK(save_entry->size() == payload.size());

  // Extend at non-zero offset -> size updates immediately.
  const auto tail = StringToBytes("END");
  REQUIRE(save_file->WriteSync(tail, 100U, &nwritten) == VfsStatus::kSuccess);
  CHECK(nwritten == 3U);
  CHECK(save_entry->size() == 103U);

  // Truncate via SetLength -> size updates immediately.
  REQUIRE(save_file->SetLength(16U) == VfsStatus::kSuccess);
  CHECK(save_entry->size() == 16U);
  save_file->Close();

  // Verify bytes on disk match truncated length.
  std::vector<std::byte> roundtrip;
  REQUIRE(vfs.ReadFileAll("hdd:/SAVEDATA/SLOT0/CHECKPOINT.SAV", &roundtrip) == VfsStatus::kSuccess);
  CHECK(BytesToString(roundtrip) == "CHECKPOINT_HEADE");

  // External file created on host after mount is discovered dynamically by case-insensitive
  // GetChild.
  {
    std::ofstream ext(root_dir / "SaveData" / "ExternalDrop.txt", std::ios::binary);
    ext << "EXTERNAL";
  }
  std::vector<std::byte> ext_bytes;
  REQUIRE(vfs.ReadFileAll("hdd:/savedata/externaldrop.txt", &ext_bytes) == VfsStatus::kSuccess);
  CHECK(BytesToString(ext_bytes) == "EXTERNAL");

  // Delete entry.
  REQUIRE(vfs.DeleteEntry("hdd:/savedata/slot0/checkpoint.sav") == VfsStatus::kSuccess);
  CHECK(vfs.ResolvePath("hdd:/savedata/slot0/checkpoint.sav") == nullptr);

  // Read-only HostPathDevice rejects mutations.
  HostPathDevice ro_dev(std::string(kUpdateDevicePath), root_dir, /*read_only=*/true);
  REQUIRE(ro_dev.Mount() == VfsStatus::kSuccess);
  CHECK(ro_dev.CreateEntry("nope.bin", VfsAttributes::kNormal, nullptr) == VfsStatus::kReadOnly);
}

// ============================================================================
// 7B. Comprehensive Coverage of VFS Core, GDFX, STFS, SVOD, ZArchive & Host Edge Paths
// ============================================================================

TEST_CASE("VfsEntry, VfsDevice, and VirtualFileSystem handle edge and error paths", "[vfs]") {
  CHECK(ModuleName() == "xello-vfs");
  CHECK(ZstdVersionNumber() > 0U);

  // Enum string helpers.
  CHECK(ToString(VfsStatus::kSuccess) == "Success");
  CHECK(ToString(VfsStatus::kNotFound) == "NotFound");
  CHECK(ToString(VfsStatus::kInvalidPath) == "InvalidPath");
  CHECK(ToString(VfsStatus::kAccessDenied) == "AccessDenied");
  CHECK(ToString(VfsStatus::kReadOnly) == "ReadOnly");
  CHECK(ToString(VfsStatus::kAlreadyExists) == "AlreadyExists");
  CHECK(ToString(VfsStatus::kNotADirectory) == "NotADirectory");
  CHECK(ToString(VfsStatus::kIsADirectory) == "IsADirectory");
  CHECK(ToString(VfsStatus::kInvalidFormat) == "InvalidFormat");
  CHECK(ToString(VfsStatus::kIoError) == "IoError");
  CHECK(ToString(VfsStatus::kOutOfRange) == "OutOfRange");
  CHECK(ToString(VfsStatus::kNotSupported) == "NotSupported");
  CHECK(ToString(VfsStatus::kNotMounted) == "NotMounted");
  CHECK(ToString(VfsStatus::kClosed) == "Closed");
  CHECK(ToString(PackageFormat::kUnknown) == "Unknown");
  CHECK(ToString(PackageFormat::kHostDirectory) == "HostDirectory");
  CHECK(ToString(PackageFormat::kDiscImage) == "DiscImage");
  CHECK(ToString(PackageFormat::kZArchive) == "ZArchive");
  CHECK(ToString(PackageFormat::kStfs) == "STFS");
  CHECK(ToString(PackageFormat::kSvod) == "SVOD");
  CHECK(ToString(DiscImageFormat::kUnknown) == "Unknown");
  CHECK(ToString(StfsMagic::kCon) == "CON");
  CHECK(ToString(StfsMagic::kLive) == "LIVE");
  CHECK(ToString(StfsMagic::kPirs) == "PIRS");
  CHECK(ToString(StfsMagic::kUnknown) == "Unknown");
  CHECK(ToString(SvodLayoutType::kUnknown) == "GOD/SVOD (Unknown)");

  ScopedTempDir tmp;
  const std::filesystem::path iso_path = tmp.path() / "edge.iso";
  WriteSyntheticGdfxIso(iso_path, 0x00000000ULL, "XEX2edge", "mapdata", "readme");

  // Unmounted device checks (const & non-const).
  DiscImageDevice unmounted(kCdromDevicePath, iso_path);
  const DiscImageDevice& const_unmounted = unmounted;
  CHECK(unmounted.ResolvePath("default.xex") == nullptr);
  CHECK(const_unmounted.ResolvePath("default.xex") == nullptr);
  CHECK(unmounted.CreateEntry("x", VfsAttributes::kNormal, nullptr) == VfsStatus::kNotMounted);
  CHECK(unmounted.DeleteEntry("x") == VfsStatus::kNotMounted);
  std::array<std::byte, 4> raw_buf{};
  std::size_t nread = 0U;
  CHECK(unmounted.ReadRaw(0U, raw_buf, &nread) == VfsStatus::kNotMounted);

  // Mount + re-mount (exercises closing previous fd_) + entry methods.
  REQUIRE(unmounted.Mount() == VfsStatus::kSuccess);
  REQUIRE(unmounted.Mount() == VfsStatus::kSuccess);
  CHECK(unmounted.total_allocation_units() > 0U);
  CHECK(unmounted.ReadRaw(unmounted.image_size() + 16ULL, raw_buf, &nread) == VfsStatus::kSuccess);
  CHECK(nread == 0U);
  CHECK(unmounted.ReadRaw(0ULL, {}, &nread) == VfsStatus::kSuccess);

  const VfsEntry* root = const_unmounted.ResolvePath("");
  REQUIRE(root != nullptr);
  CHECK(root->absolute_path() == kCdromDevicePath);
  const VfsEntry* map_const = root->ResolvePath("./assets/../assets/map01.bin");
  REQUIRE(map_const != nullptr);
  CHECK(map_const->absolute_path() == R"(\Device\Cdrom0\assets\map01.bin)");
  CHECK(root->GetChild("ASSETS") != nullptr);
  CHECK(root->GetChild("missing") == nullptr);
  CHECK(map_const->ResolvePath("child_of_file") == nullptr);
  CHECK(root->ResolvePath("assets/missing.bin") == nullptr);

  // Non-const ResolvePath with '.', '..', and file-as-directory.
  VfsEntry* root_mut = unmounted.ResolvePath("");
  REQUIRE(root_mut != nullptr);
  VfsEntry* map_mut = root_mut->ResolvePath("./assets/../assets/map01.bin");
  REQUIRE(map_mut != nullptr);
  CHECK(map_mut->ResolvePath("nope") == nullptr);
  CHECK(map_mut->CreateEntry("sub", VfsAttributes::kNormal, nullptr) == VfsStatus::kReadOnly);
  CHECK(map_mut->Delete() == VfsStatus::kReadOnly);
  CHECK(root_mut->ReadAll(nullptr) == VfsStatus::kInvalidPath);
  std::vector<std::byte> dir_bytes;
  CHECK(root_mut->ReadAll(&dir_bytes) == VfsStatus::kIsADirectory);
  CHECK(unmounted.CreateEntry("x", VfsAttributes::kNormal, nullptr) == VfsStatus::kReadOnly);
  CHECK(unmounted.DeleteEntry("readme.txt") == VfsStatus::kReadOnly);

  // DiscImageEntry::Open error paths + ReadSync EOF/empty.
  std::unique_ptr<VfsFile> f;
  CHECK(root_mut->Open(VfsFileAccess::kReadOnly, &f) == VfsStatus::kIsADirectory);
  CHECK(map_mut->Open(VfsFileAccess::kWriteOnly, &f) == VfsStatus::kReadOnly);
  REQUIRE(map_mut->Open(VfsFileAccess::kReadOnly, &f) == VfsStatus::kSuccess);
  CHECK(f->ReadSync(raw_buf, map_mut->size() + 10ULL, &nread) == VfsStatus::kSuccess);
  CHECK(nread == 0U);
  CHECK(f->ReadSync({}, 0ULL, &nread) == VfsStatus::kSuccess);
  CHECK(f->SetLength(10U) == VfsStatus::kReadOnly);
  f->Close();

  // DiscImageDevice::Mount error cases: missing file, directory, non-ISO binary.
  DiscImageDevice missing_iso(kCdromDevicePath, tmp.path() / "does_not_exist.iso");
  CHECK(missing_iso.Mount() == VfsStatus::kNotFound);
  DiscImageDevice dir_iso(kCdromDevicePath, tmp.path());
  CHECK(dir_iso.Mount() == VfsStatus::kIoError);
  const std::filesystem::path junk_file = tmp.path() / "junk.bin";
  {
    std::ofstream jf(junk_file, std::ios::binary);
    jf << "NOT_AN_ISO_OR_STFS_OR_ZAR_FILE_CONTENT";
  }
  DiscImageDevice bad_iso(kCdromDevicePath, junk_file);
  CHECK(bad_iso.Mount() == VfsStatus::kInvalidFormat);

  // VirtualFileSystem edge & error paths.
  VirtualFileSystem vfs;
  CHECK(VirtualFileSystem::NormalizePath("").empty());
  CHECK(vfs.MountDevice(nullptr) == VfsStatus::kInvalidPath);
  CHECK(vfs.MountDevice(kCdromDevicePath, nullptr) == VfsStatus::kInvalidPath);
  CHECK(vfs.MountDevice(std::make_unique<DiscImageDevice>("", iso_path)) ==
        VfsStatus::kInvalidPath);
  CHECK(vfs.MountDevice(std::make_unique<DiscImageDevice>(kCdromDevicePath, junk_file)) ==
        VfsStatus::kInvalidFormat);
  CHECK(vfs.UnmountDevice("") == VfsStatus::kInvalidPath);
  CHECK(vfs.FindDevice("game:/default.xex") == nullptr);
  CHECK(vfs.OpenFile("game:/default.xex", VfsFileAccess::kReadOnly, &f) == VfsStatus::kNotFound);
  CHECK(vfs.ReadFileAll("game:/default.xex", &dir_bytes) == VfsStatus::kNotFound);
  CHECK(vfs.CreateEntry("game:/x", VfsAttributes::kNormal, nullptr) == VfsStatus::kNotFound);
  CHECK(vfs.DeleteEntry("game:/x") == VfsStatus::kNotFound);

  // Symlink edge cases: empty, update existing, unregister missing, symlink loop.
  CHECK(!vfs.RegisterSymbolicLink("", kCdromDevicePath));
  CHECK(!vfs.RegisterSymbolicLink("x:", ""));
  CHECK(!vfs.UnregisterSymbolicLink("doesnotexist:"));
  CHECK(vfs.RegisterSymbolicLink("loopA:", "loopB:"));
  CHECK(vfs.RegisterSymbolicLink("loopB:", "loopA:"));
  CHECK(!vfs.ResolveSymbolicLinks("loopA:/file.bin").empty());
  CHECK(vfs.UnregisterSymbolicLink("loopA:"));
  CHECK(vfs.UnregisterSymbolicLink("loopB:"));

  // MountDevice(mount_path, device) + replace at same mount point.
  REQUIRE(vfs.MountDevice(kCdromDevicePath, std::make_unique<DiscImageDevice>("", iso_path)) ==
          VfsStatus::kSuccess);
  REQUIRE(vfs.MountDevice(kCdromDevicePath, std::make_unique<DiscImageDevice>("", iso_path)) ==
          VfsStatus::kSuccess);
  CHECK(vfs.MountedDevices().size() == 1U);

  // SwapDisc edge paths: nullptr, failed mount, unmounted Cdrom0 + missing game:/d: symlinks.
  CHECK(vfs.SwapDisc(nullptr) == VfsStatus::kInvalidPath);
  CHECK(vfs.SwapDisc(std::make_unique<DiscImageDevice>(kCdromDevicePath, junk_file)) ==
        VfsStatus::kInvalidFormat);
  CHECK(!vfs.UnregisterDiscChangeCallback(999999U));
  REQUIRE(vfs.UnmountDevice(kCdromDevicePath) == VfsStatus::kSuccess);
  CHECK(vfs.UnregisterSymbolicLink("game:"));
  CHECK(vfs.UnregisterSymbolicLink("d:"));
  REQUIRE(vfs.SwapDisc(std::make_unique<DiscImageDevice>("", iso_path)) == VfsStatus::kSuccess);
  CHECK(vfs.ResolvePath("game:/readme.txt") != nullptr);
  CHECK(vfs.ResolvePath("d:/readme.txt") != nullptr);

  // DetectPackageFormat / AutoMountPackage negative paths.
  CHECK(DetectPackageFormat(tmp.path() / "nope") == PackageFormat::kUnknown);
  CHECK(DetectPackageFormat(junk_file) == PackageFormat::kUnknown);
  const AutoMountResult missing_res = vfs.AutoMountPackage(tmp.path() / "nope");
  CHECK(missing_res.status == VfsStatus::kNotFound);
  const AutoMountResult bad_res = vfs.AutoMountPackage(junk_file);
  CHECK(bad_res.status == VfsStatus::kInvalidFormat);
}

TEST_CASE("GDFX parser handles exotic attributes, empty dirs, and malformed trees safely",
          "[vfs]") {
  ScopedTempDir tmp;
  constexpr std::uint64_t kSector = 2048ULL;

  // Helper to write a custom GDFX image with arbitrary root_dir / sub_dir buffers.
  const auto write_custom_gdfx =
      [&](const std::filesystem::path& p, const std::vector<std::uint8_t>& root_dir,
          std::uint32_t root_size_override, const std::vector<std::uint8_t>& sub_dir) {
        const int fd = ::open(p.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
        REQUIRE(fd >= 0);
        REQUIRE(::ftruncate(fd, static_cast<off_t>(40ULL * kSector)) == 0);
        std::array<std::uint8_t, kSector> vd{};
        constexpr std::string_view kMagic = "MICROSOFT*XBOX*MEDIA";
        std::memcpy(vd.data(), kMagic.data(), kMagic.size());
        WriteLE32(vd.data() + 20, 33U);
        WriteLE32(vd.data() + 24, root_size_override);
        WriteLE64(vd.data() + 28, 130000000000000000ULL);
        PwriteAll(fd, 32ULL * kSector, vd.data(), vd.size());
        if (!root_dir.empty()) {
          PwriteAll(fd, 33ULL * kSector, root_dir.data(), root_dir.size());
        }
        if (!sub_dir.empty()) {
          PwriteAll(fd, 34ULL * kSector, sub_dir.data(), sub_dir.size());
        }
        ::close(fd);
      };

  // 1. Hidden + System + Archive + zero-length file + empty subdirectory (size 0).
  {
    const std::filesystem::path p = tmp.path() / "attrs_empty.iso";
    std::vector<std::uint8_t> root_dir;
    const std::uint32_t off0 =
        AppendGdfxEntry(root_dir, 0U, 0U, 35U, 0U, 0x02U | 0x04U | 0x20U | 0x80U, "zero.bin");
    const std::uint32_t off1 = AppendGdfxEntry(root_dir, 0U, 0U, 34U, 0U, 0x10U, "empty_dir");
    WriteLE16(&root_dir[off0 + 2], static_cast<std::uint16_t>(off1 / 4U));
    root_dir.resize(kSector, 0xFFU);
    write_custom_gdfx(p, root_dir, kSector, {});

    DiscImageDevice dev(kCdromDevicePath, p);
    REQUIRE(dev.Mount() == VfsStatus::kSuccess);
    const VfsEntry* z = dev.ResolvePath("zero.bin");
    REQUIRE(z != nullptr);
    CHECK(z->size() == 0U);
    CHECK(HasAttribute(z->attributes(), VfsAttributes::kHidden));
    CHECK(HasAttribute(z->attributes(), VfsAttributes::kSystem));
    CHECK(HasAttribute(z->attributes(), VfsAttributes::kArchive));
    const VfsEntry* ed = dev.ResolvePath("empty_dir");
    REQUIRE(ed != nullptr);
    CHECK(ed->is_directory());
    CHECK(ed->children().empty());
  }

  // 2. Empty root directory: all-0x00 sentinel, all-0xFF sentinel, and root_size == 0.
  {
    const std::filesystem::path p0 = tmp.path() / "empty_zero.iso";
    write_custom_gdfx(p0, std::vector<std::uint8_t>(kSector, 0x00U), kSector, {});
    DiscImageDevice d0(kCdromDevicePath, p0);
    REQUIRE(d0.Mount() == VfsStatus::kSuccess);
    CHECK(d0.root_entry()->children().empty());

    const std::filesystem::path pff = tmp.path() / "empty_ff.iso";
    write_custom_gdfx(pff, std::vector<std::uint8_t>(kSector, 0xFFU), kSector, {});
    DiscImageDevice dff(kCdromDevicePath, pff);
    REQUIRE(dff.Mount() == VfsStatus::kSuccess);
    CHECK(dff.root_entry()->children().empty());

    const std::filesystem::path psz0 = tmp.path() / "empty_sz0.iso";
    write_custom_gdfx(psz0, {}, 0U, {});
    DiscImageDevice dsz0(kCdromDevicePath, psz0);
    REQUIRE(dsz0.Mount() == VfsStatus::kSuccess);
    CHECK(dsz0.root_entry()->children().empty());
  }

  // 3. Cyclic directory sector (subdir sector points back to root sector 33).
  {
    const std::filesystem::path p = tmp.path() / "dir_cycle.iso";
    std::vector<std::uint8_t> root_dir;
    (void)AppendGdfxEntry(root_dir, 0U, 0U, 33U, kSector, 0x10U, "loop_dir");
    root_dir.resize(kSector, 0xFFU);
    write_custom_gdfx(p, root_dir, kSector, {});
    DiscImageDevice dev(kCdromDevicePath, p);
    CHECK(dev.Mount() == VfsStatus::kInvalidFormat);
  }

  // 4. Invalid entry name ("bad/name"), out-of-bounds left/right child, and out-of-image extent.
  {
    const std::filesystem::path p_name = tmp.path() / "bad_name.iso";
    std::vector<std::uint8_t> rd1;
    (void)AppendGdfxEntry(rd1, 0U, 0U, 35U, 10U, 0x80U, "bad/name");
    rd1.resize(kSector, 0xFFU);
    write_custom_gdfx(p_name, rd1, kSector, {});
    CHECK(DiscImageDevice(kCdromDevicePath, p_name).Mount() == VfsStatus::kInvalidFormat);

    const std::filesystem::path p_oob_child = tmp.path() / "oob_child.iso";
    std::vector<std::uint8_t> rd2;
    (void)AppendGdfxEntry(rd2, 1000U, 0U, 35U, 10U, 0x80U, "ok.bin");
    rd2.resize(kSector, 0xFFU);
    write_custom_gdfx(p_oob_child, rd2, kSector, {});
    CHECK(DiscImageDevice(kCdromDevicePath, p_oob_child).Mount() == VfsStatus::kInvalidFormat);

    const std::filesystem::path p_oob_right = tmp.path() / "oob_right.iso";
    std::vector<std::uint8_t> rd3;
    (void)AppendGdfxEntry(rd3, 0U, 1000U, 35U, 10U, 0x80U, "ok.bin");
    rd3.resize(kSector, 0xFFU);
    write_custom_gdfx(p_oob_right, rd3, kSector, {});
    CHECK(DiscImageDevice(kCdromDevicePath, p_oob_right).Mount() == VfsStatus::kInvalidFormat);

    const std::filesystem::path p_oob_ext = tmp.path() / "oob_ext.iso";
    std::vector<std::uint8_t> rd4;
    (void)AppendGdfxEntry(rd4, 0U, 0U, 99999U, 100U, 0x80U, "huge.bin");
    rd4.resize(kSector, 0xFFU);
    write_custom_gdfx(p_oob_ext, rd4, kSector, {});
    CHECK(DiscImageDevice(kCdromDevicePath, p_oob_ext).Mount() == VfsStatus::kInvalidFormat);

    const std::filesystem::path p_trunc_name = tmp.path() / "trunc_name.iso";
    std::vector<std::uint8_t> rd5(20U, 0U);
    WriteLE32(&rd5[4], 35U);
    WriteLE32(&rd5[8], 4U);
    rd5[12] = 0x80U;
    rd5[13] = 200U;  // Name overflows 20-byte root_dir!
    write_custom_gdfx(p_trunc_name, rd5, 20U, {});
    CHECK(DiscImageDevice(kCdromDevicePath, p_trunc_name).Mount() == VfsStatus::kInvalidFormat);
  }
}

TEST_CASE("HostPathDevice covers allocation queries, permissions, external dirs, and error paths",
          "[vfs]") {
  ScopedTempDir tmp;
  const std::filesystem::path root_dir = tmp.path() / "host_edge";
  std::filesystem::create_directories(root_dir);
  {
    std::ofstream f(root_dir / "seed.bin", std::ios::binary);
    f << "0123456789";
  }

  // Missing dir & regular file as root.
  CHECK(HostPathDevice(kHarddiskPartition1Path, tmp.path() / "missing_dir").Mount() ==
        VfsStatus::kNotFound);
  CHECK(HostPathDevice(kHarddiskPartition1Path, root_dir / "seed.bin").Mount() ==
        VfsStatus::kNotFound);

  HostPathDevice rw_dev(kHarddiskPartition1Path, root_dir, /*read_only=*/false);
  REQUIRE(rw_dev.Mount() == VfsStatus::kSuccess);
  CHECK(rw_dev.total_allocation_units() > 0U);
  CHECK(rw_dev.available_allocation_units() > 0U);

  VfsEntry* root = rw_dev.ResolvePath("");
  VfsEntry* seed = rw_dev.ResolvePath("seed.bin");
  REQUIRE(root != nullptr);
  REQUIRE(seed != nullptr);
  CHECK(seed->GetChild("anything") == nullptr);

  // Open directory, open with nullptr out_file, open write-only, open read-only error paths.
  std::unique_ptr<VfsFile> f;
  CHECK(root->Open(VfsFileAccess::kReadOnly, &f) == VfsStatus::kIsADirectory);
  CHECK(seed->Open(VfsFileAccess::kReadOnly, nullptr) == VfsStatus::kSuccess);

  REQUIRE(seed->Open(VfsFileAccess::kReadOnly, &f) == VfsStatus::kSuccess);
  std::array<std::byte, 4> buf{};
  std::size_t n = 0U;
  CHECK(f->ReadSync({}, 0U, &n) == VfsStatus::kSuccess);
  CHECK(f->WriteSync(buf, 0U, &n) == VfsStatus::kReadOnly);
  CHECK(f->SetLength(4U) == VfsStatus::kReadOnly);
  f->Close();
  CHECK(f->ReadSync(buf, 0U, &n) == VfsStatus::kClosed);
  CHECK(f->WriteSync(buf, 0U, &n) == VfsStatus::kClosed);
  CHECK(f->SetLength(4U) == VfsStatus::kClosed);

  REQUIRE(seed->Open(VfsFileAccess::kWriteOnly, &f) == VfsStatus::kSuccess);
  CHECK(f->ReadSync(buf, 0U, &n) == VfsStatus::kAccessDenied);
  CHECK(f->WriteSync({}, 0U, &n) == VfsStatus::kSuccess);
  f->Close();

  // CreateEntry & DeleteEntry error paths.
  CHECK(rw_dev.CreateEntry("", VfsAttributes::kNormal, nullptr) == VfsStatus::kInvalidPath);
  CHECK(rw_dev.CreateEntry("no_such_parent/file.bin", VfsAttributes::kNormal, nullptr) ==
        VfsStatus::kNotFound);
  CHECK(rw_dev.CreateEntry("seed.bin/child.bin", VfsAttributes::kNormal, nullptr) ==
        VfsStatus::kNotADirectory);
  CHECK(seed->CreateEntry("child.bin", VfsAttributes::kNormal, nullptr) ==
        VfsStatus::kNotADirectory);
  CHECK(root->CreateEntry("..", VfsAttributes::kNormal, nullptr) == VfsStatus::kInvalidPath);
  CHECK(root->CreateEntry("bad/name", VfsAttributes::kNormal, nullptr) == VfsStatus::kInvalidPath);
  CHECK(root->CreateEntry("SEED.BIN", VfsAttributes::kNormal, nullptr) ==
        VfsStatus::kAlreadyExists);
  CHECK(rw_dev.DeleteEntry("") == VfsStatus::kAccessDenied);
  CHECK(rw_dev.DeleteEntry("nonexistent") == VfsStatus::kNotFound);
  CHECK(root->Delete() == VfsStatus::kAccessDenied);

  // External subdirectory created on host after mount is discovered dynamically.
  std::filesystem::create_directories(root_dir / "ExtSub");
  {
    std::ofstream ef(root_dir / "ExtSub" / "inner.txt", std::ios::binary);
    ef << "INNER_VAL";
  }
  VfsEntry* inner = rw_dev.ResolvePath("extsub/INNER.TXT");
  REQUIRE(inner != nullptr);
  std::vector<std::byte> inner_bytes;
  REQUIRE(inner->ReadAll(&inner_bytes) == VfsStatus::kSuccess);
  CHECK(BytesToString(inner_bytes) == "INNER_VAL");
  // Deleting non-empty directory returns kIoError.
  CHECK(rw_dev.DeleteEntry("extsub") == VfsStatus::kIoError);

  // Read-only HostPathDevice checks.
  HostPathDevice ro_dev(kUpdateDevicePath, root_dir, /*read_only=*/true);
  REQUIRE(ro_dev.Mount() == VfsStatus::kSuccess);
  CHECK(ro_dev.available_allocation_units() == 0U);
  VfsEntry* ro_seed = ro_dev.ResolvePath("seed.bin");
  REQUIRE(ro_seed != nullptr);
  CHECK(ro_seed->Open(VfsFileAccess::kWriteOnly, &f) == VfsStatus::kReadOnly);
  CHECK(ro_seed->Delete() == VfsStatus::kReadOnly);
  CHECK(ro_dev.root_entry()->CreateEntry("x.bin", VfsAttributes::kNormal, nullptr) ==
        VfsStatus::kReadOnly);
}

TEST_CASE("DiscZArchiveDevice covers allocation units, errors, and closed/EOF reads", "[vfs]") {
  ScopedTempDir tmp;

  // Missing and invalid .zar files + unmounted ReadNode.
  DiscZArchiveDevice missing(kCdromDevicePath, tmp.path() / "missing.zar");
  CHECK(missing.Mount() == VfsStatus::kNotFound);
  std::array<std::byte, 8> buf{};
  std::size_t n = 0U;
  CHECK(missing.ReadNode(0U, 0U, buf, &n) == VfsStatus::kNotMounted);

  const std::filesystem::path bad_zar = tmp.path() / "corrupt.zar";
  {
    std::ofstream bf(bad_zar, std::ios::binary);
    bf << "NOT_A_VALID_ZARCHIVE";
  }
  DiscZArchiveDevice corrupt(kCdromDevicePath, bad_zar);
  CHECK(corrupt.Mount() == VfsStatus::kInvalidFormat);

  // Valid minimal .zar for Open/ReadSync/Close/allocation_units coverage.
  const std::filesystem::path ok_zar = tmp.path() / "mini.zar";
  {
    std::ofstream out_stream(ok_zar, std::ios::binary | std::ios::trunc);
    const auto new_cb = [](const std::int32_t, void*) {};
    const auto write_cb = [](const void* data, std::size_t len, void* ctx) {
      static_cast<std::ofstream*>(ctx)->write(static_cast<const char*>(data),
                                              static_cast<std::streamsize>(len));
    };
    ZArchiveWriter writer(new_cb, write_cb, &out_stream);
    REQUIRE(writer.MakeDir("dir", false));
    REQUIRE(writer.StartNewFile("dir/a.txt"));
    writer.AppendData("ABCD", 4U);
    writer.Finalize();
  }

  DiscZArchiveDevice dev(kCdromDevicePath, ok_zar);
  REQUIRE(dev.Mount() == VfsStatus::kSuccess);
  CHECK(dev.archive_file_size() > 0U);
  CHECK(dev.total_allocation_units() == dev.archive_file_size() / dev.bytes_per_sector());
  CHECK(dev.ReadNode(0U, 0U, {}, &n) == VfsStatus::kSuccess);

  VfsEntry* dir = dev.ResolvePath("dir");
  VfsEntry* file_entry = dev.ResolvePath("dir/a.txt");
  REQUIRE(dir != nullptr);
  REQUIRE(file_entry != nullptr);
  std::unique_ptr<VfsFile> f;
  CHECK(dir->Open(VfsFileAccess::kReadOnly, &f) == VfsStatus::kIsADirectory);
  CHECK(file_entry->Open(VfsFileAccess::kWriteOnly, &f) == VfsStatus::kReadOnly);
  REQUIRE(file_entry->Open(VfsFileAccess::kReadOnly, &f) == VfsStatus::kSuccess);
  CHECK(f->ReadSync(buf, 100U, &n) == VfsStatus::kSuccess);
  CHECK(n == 0U);
  CHECK(f->ReadSync({}, 0U, &n) == VfsStatus::kSuccess);
  f->Close();
  CHECK(f->ReadSync(buf, 0U, &n) == VfsStatus::kClosed);
}

TEST_CASE("StfsContainerDevice covers LIVE, 1-level RW, 3-level L2 RW, UTF-16BE, and error paths",
          "[vfs]") {
  ScopedTempDir tmp;

  // 1. LIVE small 1-level RW package (<= 170 blocks, root_active_index = true, header_size = 0,
  //    UTF-16BE display name covering 1B/2B/3B/4B UTF-8 encoding + Open/ReadSync/Close/re-Mount).
  {
    const std::filesystem::path live_path = tmp.path() / "live_1level_rw";
    StfsBuildOptions opts{};
    opts.magic = StfsMagic::kLive;
    opts.header_size = 0xAD0EU;
    opts.metadata_version = 2U;
    opts.read_only = false;
    opts.root_active_index = true;
    WriteSyntheticStfsPackage(live_path, opts, std::vector<std::uint8_t>(4096U, 0x5AU),
                              std::vector<std::uint8_t>(9000U, 0x3CU));
    // Patch header_size = 0 (exercises metadata_version >= 2 -> 0xB000 fallback) and UTF-16BE
    // display_name with ASCII + U+00E9 (2B) + U+4E2D (3B) + U+1F3AE (4B surrogate).
    {
      const int fd = ::open(live_path.c_str(), O_RDWR);
      REQUIRE(fd >= 0);
      std::array<std::uint8_t, 4> zero_hdr{};
      PwriteAll(fd, 0x340ULL, zero_hdr.data(), zero_hdr.size());  // header_size = 0 -> 0xB000
      std::array<std::uint8_t, 12> utf16{};
      WriteBE16(&utf16[0], 0x0041U);   // 'A'
      WriteBE16(&utf16[2], 0x00E9U);   // U+00E9 (2-byte UTF-8)
      WriteBE16(&utf16[4], 0x4E2DU);   // U+4E2D (3-byte UTF-8)
      WriteBE16(&utf16[6], 0xD83CU);   // U+1F3AE high surrogate
      WriteBE16(&utf16[8], 0xDFAEU);   // U+1F3AE low surrogate (4-byte UTF-8)
      WriteBE16(&utf16[10], 0x0000U);  // NUL
      PwriteAll(fd, 0x411ULL, utf16.data(), utf16.size());
      ::close(fd);
    }

    StfsContainerDevice stfs(kContentDevicePath, live_path);
    CHECK(stfs.FormatName() == "STFS");
    std::array<std::byte, 4> raw_buf{};
    std::size_t n = 0U;
    CHECK(stfs.ReadRawBlockSlice(0U, 0U, raw_buf, &n) == VfsStatus::kNotMounted);

    REQUIRE(stfs.Mount() == VfsStatus::kSuccess);
    REQUIRE(stfs.Mount() == VfsStatus::kSuccess);  // Re-mount closes old fd cleanly.
    CHECK(stfs.FormatName() == "STFS (LIVE)");
    CHECK(stfs.header_info().display_name == "A\xC3\xA9\xE4\xB8\xAD\xF0\x9F\x8E\xAE");
    CHECK(stfs.total_allocation_units() > 0U);
    CHECK(stfs.ReadRawBlockSlice(0U, 4096U, raw_buf, &n) == VfsStatus::kOutOfRange);
    CHECK(stfs.ReadRawBlockSlice(999999U, 0U, raw_buf, &n) == VfsStatus::kOutOfRange);

    VfsEntry* dir = stfs.ResolvePath("nested");
    VfsEntry* chained = stfs.ResolvePath("nested/chained.dat");
    REQUIRE(dir != nullptr);
    REQUIRE(chained != nullptr);
    std::unique_ptr<VfsFile> f;
    CHECK(dir->Open(VfsFileAccess::kReadOnly, &f) == VfsStatus::kIsADirectory);
    CHECK(chained->Open(VfsFileAccess::kWriteOnly, &f) == VfsStatus::kReadOnly);
    REQUIRE(chained->Open(VfsFileAccess::kReadOnly, &f) == VfsStatus::kSuccess);
    CHECK(f->ReadSync(raw_buf, 100000U, &n) == VfsStatus::kSuccess);
    CHECK(n == 0U);
    CHECK(f->ReadSync({}, 0U, &n) == VfsStatus::kSuccess);
    std::vector<std::byte> chained_out(9000U);
    REQUIRE(f->ReadSync(chained_out, 0U, &n) == VfsStatus::kSuccess);
    CHECK(n == 9000U);
    f->Close();
    CHECK(f->ReadSync(raw_buf, 0U, &n) == VfsStatus::kClosed);
  }

  // 2. Sparse 3-level hash table (L2) CON read-write package (> 28,900 blocks) verifying
  //    hash_levels_ == 3, ReadL2Entry, L1 index > 0, and chained file crossing block 28,900!
  {
    const std::filesystem::path l2_path = tmp.path() / "sparse_l2_con";
    constexpr std::uint64_t kBlock = 4096ULL;
    constexpr std::uint64_t kBaseOff = 0xA000ULL;
    constexpr std::uint32_t kShift = 1U;  // RW: 2 tables per level
    constexpr std::uint32_t kT = 1U << kShift;

    const auto data_to_backing = [](std::uint32_t b) -> std::uint32_t {
      std::uint32_t base = ((b + 170U) / 170U) << kShift;
      if (b >= 170U) {
        base += ((b + 28900U) / 28900U) << kShift;
        if (b >= 28900U) {
          base += (1U << kShift);
        }
      }
      return b + base;
    };

    constexpr std::uint32_t kTotalAlloc = 28905U;  // > 28,900 -> 3-level L2 tree!
    const std::uint64_t file_bytes =
        kBaseOff + (static_cast<std::uint64_t>(data_to_backing(kTotalAlloc) + 1U) * kBlock);
    const int fd = ::open(l2_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    REQUIRE(fd >= 0);
    REQUIRE(::ftruncate(fd, static_cast<off_t>(file_bytes)) == 0);

    std::vector<std::uint8_t> hdr(0x500U, 0U);
    WriteBE32(&hdr[0x000], static_cast<std::uint32_t>(StfsMagic::kCon));
    WriteBE32(&hdr[0x340], 0x971AU);
    WriteBE32(&hdr[0x344], 0x0001U);
    WriteBE32(&hdr[0x348], 0U);
    WriteBE32(&hdr[0x360], 0x4D5307E6U);
    WriteBE32(&hdr[0x3A9], 0U);
    hdr[0x379] = 0x24U;
    hdr[0x379 + 2] = 0x02U;          // read_only=0, root_active_index=1 (L2 slot 1!)
    WriteLE16(&hdr[0x379 + 3], 2U);  // 2-block chained file table!
    WriteLE24(&hdr[0x379 + 5], 0U);
    WriteBE32(&hdr[0x379 + 28], kTotalAlloc);
    PwriteAll(fd, 0ULL, hdr.data(), hdr.size());

    // L2 table (slot 1 because root_active_index = 1):
    //   Entry 0 (L1 #0): active_index = 1 (0x40)
    //   Entry 1 (L1 #1): active_index = 1 (0x40)
    const std::uint32_t l2_backing = 28900U + (171U << kShift) + 1U;
    std::array<std::uint8_t, 48> l2_entries{};
    l2_entries[20] = 0x40U;
    l2_entries[24 + 20] = 0x40U;
    PwriteAll(fd, kBaseOff + (static_cast<std::uint64_t>(l2_backing) * kBlock), l2_entries.data(),
              l2_entries.size());

    // L1 #0 (slot 1): Entry 0 (L0 #0) has active_index = 0.
    // L1 #1 (slot 1): Entry 0 (L0 #170, covering block 28900+) has active_index = 1 (0x40).
    const std::uint32_t l1_1_backing = data_to_backing(28900U) - (2U << kShift) + 1U;
    std::array<std::uint8_t, 24> l1_1_entry{};
    l1_1_entry[20] = 0x40U;
    PwriteAll(fd, kBaseOff + (static_cast<std::uint64_t>(l1_1_backing) * kBlock), l1_1_entry.data(),
              l1_1_entry.size());

    // L0 #0 (slot 0): block 0 (file table blk 0) -> next = block 1 (file table blk 1) -> EOF.
    const std::uint32_t l0_0_backing = data_to_backing(0U) - kT;
    std::array<std::uint8_t, 48> l0_0_entries{};
    l0_0_entries[20] = 0x80U;
    WriteBE24(&l0_0_entries[21], 1U);
    l0_0_entries[24 + 20] = 0x80U;
    WriteBE24(&l0_0_entries[24 + 21], StfsContainerDevice::kEndOfChain);
    PwriteAll(fd, kBaseOff + (static_cast<std::uint64_t>(l0_0_backing) * kBlock),
              l0_0_entries.data(), l0_0_entries.size());

    // L0 #170 (slot 1): block 28900 -> next = 28902 -> EOF!
    const std::uint32_t l0_170_backing = data_to_backing(28900U) - kT + 1U;
    std::array<std::uint8_t, 72> l0_170_entries{};
    l0_170_entries[20] = 0x80U;
    WriteBE24(&l0_170_entries[21], 28902U);
    l0_170_entries[48 + 20] = 0x80U;
    WriteBE24(&l0_170_entries[48 + 21], StfsContainerDevice::kEndOfChain);
    PwriteAll(fd, kBaseOff + (static_cast<std::uint64_t>(l0_170_backing) * kBlock),
              l0_170_entries.data(), l0_170_entries.size());

    // File table block 1 (slot 64): chained file "l2_file.bin" starting at block 28900 (2 blocks).
    std::array<std::uint8_t, 64> ft_entry{};
    constexpr std::string_view kName = "l2_file.bin";
    std::memcpy(ft_entry.data(), kName.data(), kName.size());
    ft_entry[0x28] = static_cast<std::uint8_t>(kName.size());  // non-contiguous file
    WriteLE24(&ft_entry[0x29], 2U);
    WriteLE24(&ft_entry[0x2C], 2U);
    WriteLE24(&ft_entry[0x2F], 28900U);
    WriteBE16(&ft_entry[0x32], 0xFFFFU);
    WriteBE32(&ft_entry[0x34], 5000U);
    PwriteAll(fd, kBaseOff + (static_cast<std::uint64_t>(data_to_backing(1U)) * kBlock),
              ft_entry.data(), ft_entry.size());

    // Write payload across blocks 28900 and 28902.
    std::array<std::uint8_t, 4096> b0{};
    b0.fill(0xABU);
    std::array<std::uint8_t, 4096> b2{};
    b2.fill(0xCDU);
    PwriteAll(fd, kBaseOff + (static_cast<std::uint64_t>(data_to_backing(28900U)) * kBlock),
              b0.data(), b0.size());
    PwriteAll(fd, kBaseOff + (static_cast<std::uint64_t>(data_to_backing(28902U)) * kBlock),
              b2.data(), b2.size());
    ::close(fd);

    StfsContainerDevice stfs(kContentDevicePath, l2_path);
    REQUIRE(stfs.Mount() == VfsStatus::kSuccess);
    CHECK(stfs.FormatName() == "STFS (CON)");
    VfsEntry* l2_file = stfs.ResolvePath("l2_file.bin");
    REQUIRE(l2_file != nullptr);
    std::vector<std::byte> out;
    REQUIRE(l2_file->ReadAll(&out) == VfsStatus::kSuccess);
    REQUIRE(out.size() == 5000U);
    CHECK(out[0] == std::byte{0xAB});
    CHECK(out[4095] == std::byte{0xAB});
    CHECK(out[4096] == std::byte{0xCD});
    CHECK(out[4999] == std::byte{0xCD});
  }

  // 3. STFS error/corrupt header & tree validation cases.
  {
    CHECK(StfsContainerDevice(kContentDevicePath, tmp.path() / "missing").Mount() ==
          VfsStatus::kNotFound);
    CHECK(StfsContainerDevice(kContentDevicePath, tmp.path()).Mount() == VfsStatus::kIoError);

    const auto write_raw = [&](const std::string& name, const std::vector<std::uint8_t>& data) {
      const std::filesystem::path p = tmp.path() / name;
      std::ofstream f(p, std::ios::binary | std::ios::trunc);
      f.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size()));
      return p;
    };

    // Too small (< 0x3C0).
    CHECK(StfsContainerDevice(kContentDevicePath,
                              write_raw("tiny", std::vector<std::uint8_t>(128U, 0U)))
              .Mount() == VfsStatus::kInvalidFormat);

    // Bad magic.
    std::vector<std::uint8_t> buf(0xD000U, 0U);
    CHECK(StfsContainerDevice(kContentDevicePath, write_raw("badmagic", buf)).Mount() ==
          VfsStatus::kInvalidFormat);

    // Valid PIRS magic, but volume_type == 1 (SVOD, not STFS).
    WriteBE32(&buf[0], static_cast<std::uint32_t>(StfsMagic::kPirs));
    WriteBE32(&buf[0x3A9], 1U);
    CHECK(StfsContainerDevice(kContentDevicePath, write_raw("svod_as_stfs", buf)).Mount() ==
          VfsStatus::kInvalidFormat);

    // Bad descriptor_size != 0x24.
    WriteBE32(&buf[0x3A9], 0U);
    buf[0x379] = 0x10U;
    CHECK(StfsContainerDevice(kContentDevicePath, write_raw("baddesc", buf)).Mount() ==
          VfsStatus::kInvalidFormat);

    // aligned_header_size > file_size.
    buf[0x379] = 0x24U;
    WriteBE32(&buf[0x340], 0x90000U);
    CHECK(StfsContainerDevice(kContentDevicePath, write_raw("bighdr", buf)).Mount() ==
          VfsStatus::kInvalidFormat);

    // Cyclic directory path_indicator (slot 0 parent = 1, slot 1 parent = 0).
    WriteBE32(&buf[0x340], 0xAD0EU);
    buf[0x379 + 2] = 0x01U;  // read-only
    WriteLE16(&buf[0x379 + 3], 1U);
    WriteLE24(&buf[0x379 + 5], 0U);
    WriteBE32(&buf[0x379 + 28], 1U);
    buf[0xC000] = 'a';
    buf[0xC000 + 0x28] = 0x81U;  // dir, len=1
    WriteBE16(&buf[0xC000 + 0x32], 1U);
    buf[0xC040] = 'b';
    buf[0xC040 + 0x28] = 0x81U;  // dir, len=1
    WriteBE16(&buf[0xC040 + 0x32], 0U);
    CHECK(StfsContainerDevice(kContentDevicePath, write_raw("cyclic_path", buf)).Mount() ==
          VfsStatus::kInvalidFormat);

    // Invalid parent pointing to out-of-range slot.
    WriteBE16(&buf[0xC000 + 0x32], 999U);
    CHECK(StfsContainerDevice(kContentDevicePath, write_raw("bad_parent", buf)).Mount() ==
          VfsStatus::kInvalidFormat);

    // Invalid file name ("..").
    buf[0xC000] = '.';
    buf[0xC001] = '.';
    buf[0xC000 + 0x28] = 0x02U;
    WriteBE16(&buf[0xC000 + 0x32], 0xFFFFU);
    CHECK(StfsContainerDevice(kContentDevicePath, write_raw("bad_entry_name", buf)).Mount() ==
          VfsStatus::kInvalidFormat);
  }
}

TEST_CASE(
    "XContentContainerDevice covers PIRS/CON magics, subdirs, case-insensitive .DATA, and errors",
    "[vfs]") {
  ScopedTempDir tmp;

  // 1. Unmounted checks + missing/invalid header error paths.
  XContentContainerDevice unmounted(kCdromDevicePath, tmp.path() / "missing_svod");
  CHECK(unmounted.FormatName() == "GOD/SVOD (Unknown)");
  std::array<std::byte, 4> buf{};
  std::size_t n = 0U;
  CHECK(unmounted.ReadLogical(0U, buf, &n) == VfsStatus::kNotMounted);
  CHECK(unmounted.Mount() == VfsStatus::kNotFound);
  CHECK(XContentContainerDevice(kCdromDevicePath, tmp.path()).Mount() == VfsStatus::kIoError);

  const auto write_hdr = [&](const std::string& name, const std::vector<std::uint8_t>& data) {
    const std::filesystem::path p = tmp.path() / name;
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    return p;
  };

  CHECK(XContentContainerDevice(kCdromDevicePath,
                                write_hdr("tiny_svod", std::vector<std::uint8_t>(64U, 0U)))
            .Mount() == VfsStatus::kInvalidFormat);

  std::vector<std::uint8_t> bad_hdr(0x500U, 0U);
  CHECK(XContentContainerDevice(kCdromDevicePath, write_hdr("bad_magic", bad_hdr)).Mount() ==
        VfsStatus::kInvalidFormat);

  WriteBE32(&bad_hdr[0], static_cast<std::uint32_t>(StfsMagic::kPirs));
  CHECK(XContentContainerDevice(kCdromDevicePath, write_hdr("bad_desc", bad_hdr)).Mount() ==
        VfsStatus::kInvalidFormat);

  bad_hdr[0x379] = 0x24U;
  CHECK(XContentContainerDevice(kCdromDevicePath, write_hdr("bad_voltype", bad_hdr)).Mount() ==
        VfsStatus::kInvalidFormat);

  WriteBE32(&bad_hdr[0x3A9], 1U);  // SVOD, but data_file_count == 0
  CHECK(XContentContainerDevice(kCdromDevicePath, write_hdr("zero_files", bad_hdr)).Mount() ==
        VfsStatus::kInvalidFormat);

  WriteBE32(&bad_hdr[0x3AD], 1U);  // data_file_count == 1, but no .data dir
  CHECK(XContentContainerDevice(kCdromDevicePath, write_hdr("no_datadir", bad_hdr)).Mount() ==
        VfsStatus::kNotFound);

  // Empty .data dir -> missing Data0000.
  const std::filesystem::path missing_d0 = write_hdr("no_d0", bad_hdr);
  std::filesystem::create_directories(tmp.path() / "no_d0.data");
  CHECK(XContentContainerDevice(kCdromDevicePath, missing_d0).Mount() == VfsStatus::kNotFound);

  // Tiny Data0000 (<= 8 KiB -> 0 logical bytes -> no GDFX magic).
  const std::filesystem::path tiny_d0 = write_hdr("tiny_d0", bad_hdr);
  std::filesystem::create_directories(tmp.path() / "tiny_d0.data");
  {
    std::ofstream df(tmp.path() / "tiny_d0.data" / "Data0000", std::ios::binary);
    std::vector<char> small(4096U, 0);
    df.write(small.data(), static_cast<std::streamsize>(small.size()));
  }
  CHECK(XContentContainerDevice(kCdromDevicePath, tiny_d0).Mount() == VfsStatus::kInvalidFormat);

  // 2. PIRS magic + uppercase ".DATA" + lowercase "data0000" + nested subdirectory +
  //    shifted Enhanced GDF (data_block_offset = 64) + file Open/ReadSync/Close/allocation_units!
  {
    const std::filesystem::path pirs_svod = tmp.path() / "PIRS_SVOD";
    const std::filesystem::path data_dir = tmp.path() / "pirs_svod.DATA";
    std::filesystem::create_directories(data_dir);

    constexpr std::uint64_t kSector = 2048ULL;
    constexpr std::uint64_t kPage = 4096ULL;
    constexpr std::uint32_t kShiftBias = 64U;

    std::vector<std::uint8_t> root_dir;
    (void)AppendGdfxEntry(root_dir, 0U, 0U, kShiftBias + 2U, kSector, 0x10U, "media");
    root_dir.resize(kSector, 0xFFU);

    std::vector<std::uint8_t> sub_dir;
    constexpr std::string_view kClip = "SVOD_NESTED_CLIP";
    (void)AppendGdfxEntry(sub_dir, 0U, 0U, kShiftBias + 3U,
                          static_cast<std::uint32_t>(kClip.size()), 0x80U, "clip.bik");
    sub_dir.resize(kSector, 0xFFU);

    std::array<std::uint8_t, kSector> vd{};
    constexpr std::string_view kMagic = "MICROSOFT*XBOX*MEDIA";
    std::memcpy(vd.data(), kMagic.data(), kMagic.size());
    WriteLE32(vd.data() + 20, kShiftBias + 1U);  // root_sector = 65 -> shifted offset 1 sector!
    WriteLE32(vd.data() + 24, kSector);
    WriteLE64(vd.data() + 28, 131000000000000000ULL);

    // 4 logical pages (16 KiB) -> physical = 1 L1 + 1 L0 + 4 data = 6 pages (24 KiB).
    std::vector<std::uint8_t> logical(4ULL * kPage, 0U);
    std::memcpy(&logical[0], vd.data(), vd.size());
    std::memcpy(&logical[1ULL * kSector], root_dir.data(), root_dir.size());
    std::memcpy(&logical[2ULL * kSector], sub_dir.data(), sub_dir.size());
    std::memcpy(&logical[3ULL * kSector], kClip.data(), kClip.size());

    std::vector<std::uint8_t> phys(6ULL * kPage, 0U);
    for (std::uint64_t blk = 0U; blk < 4ULL; ++blk) {
      const auto loc = XContentContainerDevice::LogicalOffsetToPhysical(blk * kPage);
      std::memcpy(&phys[loc.file_offset], &logical[blk * kPage], kPage);
    }
    {
      std::ofstream df(data_dir / "data0000", std::ios::binary | std::ios::trunc);
      df.write(reinterpret_cast<const char*>(phys.data()),
               static_cast<std::streamsize>(phys.size()));
    }

    std::vector<std::uint8_t> hdr(0x500U, 0U);
    WriteBE32(&hdr[0], static_cast<std::uint32_t>(StfsMagic::kCon));
    WriteBE32(&hdr[0x344], 0x7000U);
    hdr[0x379] = 0x24U;
    hdr[0x379 + 0x18] = 0x40U;  // enhanced_gdf_layout
    WriteLE24(&hdr[0x379 + 0x19], 4U);
    WriteLE24(&hdr[0x379 + 0x1C], kShiftBias);
    WriteBE32(&hdr[0x3A9], 1U);
    WriteBE32(&hdr[0x3AD], 1U);
    WriteBE64(&hdr[0x3B1], phys.size());
    (void)write_hdr("PIRS_SVOD", hdr);

    CHECK(DetectPackageFormat(pirs_svod) == PackageFormat::kSvod);

    XContentContainerDevice svod(kCdromDevicePath, pirs_svod);
    REQUIRE(svod.Mount() == VfsStatus::kSuccess);
    CHECK(svod.header_info().magic == StfsMagic::kCon);
    CHECK(svod.header_info().sector_bias == kShiftBias);
    CHECK(svod.total_allocation_units() > 0U);
    CHECK(svod.ReadLogical(svod.total_logical_bytes() + 16ULL, buf, &n) == VfsStatus::kSuccess);
    CHECK(n == 0U);
    CHECK(svod.ReadLogical(0ULL, {}, &n) == VfsStatus::kSuccess);

    VfsEntry* media_dir = svod.ResolvePath("media");
    VfsEntry* clip = svod.ResolvePath("media/clip.bik");
    REQUIRE(media_dir != nullptr);
    REQUIRE(clip != nullptr);
    std::unique_ptr<VfsFile> f;
    CHECK(media_dir->Open(VfsFileAccess::kReadOnly, &f) == VfsStatus::kIsADirectory);
    CHECK(clip->Open(VfsFileAccess::kWriteOnly, &f) == VfsStatus::kReadOnly);
    REQUIRE(clip->Open(VfsFileAccess::kReadOnly, &f) == VfsStatus::kSuccess);
    CHECK(f->ReadSync(buf, 1000U, &n) == VfsStatus::kSuccess);
    CHECK(n == 0U);
    CHECK(f->ReadSync({}, 0U, &n) == VfsStatus::kSuccess);
    f->Close();
    CHECK(f->ReadSync(buf, 0U, &n) == VfsStatus::kClosed);

    std::vector<std::byte> clip_bytes;
    REQUIRE(clip->ReadAll(&clip_bytes) == VfsStatus::kSuccess);
    CHECK(BytesToString(clip_bytes) == kClip);
  }
}

// ============================================================================
// 8. Optional Env-Var-Gated Live Read-Only Corpus Verification (Never Hardcoded)
// ============================================================================

TEST_CASE("Live read-only verification against user-supplied games and SystemUpdate corpus",
          "[vfs][live]") {
  const char* games_dir_env = std::getenv("XELLO_LIVE_GAMES_DIR");
  const char* sys_dir_env = std::getenv("XELLO_LIVE_SYSTEM_UPDATE_DIR");
  if (games_dir_env == nullptr && sys_dir_env == nullptr) {
    // Hermetic default test run: skip when live env vars are not provided.
    SUCCEED("Live env vars unset; hermetic VFS suite passed.");
    return;
  }

  if (games_dir_env != nullptr && std::strlen(games_dir_env) > 0U) {
    const std::filesystem::path games_dir(games_dir_env);
    REQUIRE(std::filesystem::is_directory(games_dir));
    std::size_t iso_count = 0U;
    for (const auto& entry : std::filesystem::directory_iterator(games_dir)) {
      if (!entry.is_regular_file()) {
        continue;
      }
      if (entry.path().extension() != ".iso" && entry.path().extension() != ".ISO") {
        continue;
      }
      ++iso_count;
      VirtualFileSystem vfs;
      const AutoMountResult res = vfs.AutoMountPackage(entry.path());
      INFO("ISO: " << entry.path().filename().string() << " -> " << res.format_name);
      REQUIRE(res.status == VfsStatus::kSuccess);
      CHECK(res.format == PackageFormat::kDiscImage);

      auto* disc = dynamic_cast<DiscImageDevice*>(res.device);
      REQUIRE(disc != nullptr);

      // Count total entries in the disc tree.
      std::size_t disc_files = 0U;
      std::size_t disc_dirs = 0U;
      const auto count_tree = [&](auto& self, const VfsEntry* node) -> void {
        for (const auto& ch : node->children()) {
          if (ch->is_directory()) {
            ++disc_dirs;
            self(self, ch.get());
          } else {
            ++disc_files;
          }
        }
      };
      count_tree(count_tree, disc->root_entry());

      // Verify default.xex exists and starts with "XEX2" magic.
      const VfsEntry* xex_entry = vfs.ResolvePath("game:/default.xex");
      REQUIRE(xex_entry != nullptr);
      std::unique_ptr<VfsFile> xex_file;
      REQUIRE(vfs.OpenFile("game:/default.xex", VfsFileAccess::kReadOnly, &xex_file) ==
              VfsStatus::kSuccess);
      std::array<std::byte, 4> magic{};
      std::size_t nread = 0U;
      REQUIRE(xex_file->ReadSync(magic, 0U, &nread) == VfsStatus::kSuccess);
      REQUIRE(nread == 4U);
      CHECK(std::string_view(reinterpret_cast<const char*>(magic.data()), 4U) == "XEX2");

      std::cout << "[LIVE ISO] " << entry.path().filename().string()
                << " | format=" << disc->FormatName() << " | partition_offset=0x" << std::hex
                << disc->partition_offset() << std::dec << " | dirs=" << disc_dirs
                << " | files=" << disc_files << " | default.xex=" << xex_entry->size()
                << " B (magic=XEX2)\n";
    }
    CHECK(iso_count >= 1U);
  }

  if (sys_dir_env != nullptr && std::strlen(sys_dir_env) > 0U) {
    const std::filesystem::path sys_dir(sys_dir_env);
    REQUIRE(std::filesystem::is_directory(sys_dir));
    constexpr std::array<const char*, 5> kPirsNames = {{
        "su20076000_00000000",
        "FFFE07DF00000001",
        "FFFE07DF00000002",
        "FFFE07DF00000006",
        "FFFE07DF00000008",
    }};

    for (const char* name : kPirsNames) {
      const std::filesystem::path pkg_path = sys_dir / name;
      REQUIRE(std::filesystem::is_regular_file(pkg_path));
      CHECK(DetectPackageFormat(pkg_path) == PackageFormat::kStfs);

      VirtualFileSystem vfs;
      const AutoMountResult res = vfs.AutoMountPackage(pkg_path, kUpdateDevicePath);
      INFO("PIRS: " << name);
      REQUIRE(res.status == VfsStatus::kSuccess);
      CHECK(res.format == PackageFormat::kStfs);

      auto* stfs = dynamic_cast<StfsContainerDevice*>(res.device);
      REQUIRE(stfs != nullptr);
      CHECK(stfs->header_info().magic == StfsMagic::kPirs);
      CHECK(stfs->header_info().read_only_format);

      // Recursively enumerate and read first & last bytes of every file in the package!
      std::size_t file_count = 0U;
      std::size_t dir_count = 0U;
      std::uint64_t total_file_bytes = 0U;
      const auto walk = [&](auto& self, VfsEntry* node) -> void {
        for (const auto& child : node->children()) {
          if (child->is_directory()) {
            ++dir_count;
            self(self, child.get());
          } else {
            ++file_count;
            total_file_bytes += child->size();
            if (child->size() > 0U) {
              std::unique_ptr<VfsFile> f;
              REQUIRE(child->Open(VfsFileAccess::kReadOnly, &f) == VfsStatus::kSuccess);
              std::array<std::byte, 4> head{};
              std::size_t n = 0U;
              const std::size_t want =
                  static_cast<std::size_t>(std::min<std::uint64_t>(4ULL, child->size()));
              REQUIRE(f->ReadSync(std::span<std::byte>(head.data(), want), 0U, &n) ==
                      VfsStatus::kSuccess);
              CHECK(n == want);

              std::byte tail_byte{};
              REQUIRE(f->ReadSync(std::span<std::byte>(&tail_byte, 1U), child->size() - 1ULL, &n) ==
                      VfsStatus::kSuccess);
              CHECK(n == 1U);
            }
          }
        }
      };
      walk(walk, stfs->root_entry());
      CHECK(file_count >= 1U);

      std::cout << "[LIVE PIRS] " << name << " | display=\"" << stfs->header_info().display_name
                << "\" | title_id=0x" << std::hex << stfs->header_info().title_id << std::dec
                << " | alloc_blocks=" << stfs->header_info().total_allocated_blocks
                << " | dirs=" << dir_count << " | files=" << file_count
                << " | payload_bytes=" << total_file_bytes << "\n";
    }

    // Spot-check $flash_dash.xex inside su20076000_00000000 starts with "XEX2" magic and reads
    // fully!
    VirtualFileSystem vfs;
    REQUIRE(vfs.AutoMountPackage(sys_dir / "su20076000_00000000", kUpdateDevicePath).status ==
            VfsStatus::kSuccess);
    std::vector<std::byte> dash_bytes;
    REQUIRE(vfs.ReadFileAll(R"(update:\$flash_dash.xex)", &dash_bytes) == VfsStatus::kSuccess);
    REQUIRE(dash_bytes.size() > 4U);
    CHECK(std::string_view(reinterpret_cast<const char*>(dash_bytes.data()), 4U) == "XEX2");

    // Spot-check nested directory resolution inside FFFE07DF00000008 (crossing >40 L0 tables).
    VirtualFileSystem vfs8;
    REQUIRE(vfs8.AutoMountPackage(sys_dir / "FFFE07DF00000008", kUpdateDevicePath).status ==
            VfsStatus::kSuccess);
    std::vector<std::byte> nested_am;
    REQUIRE(vfs8.ReadFileAll("update:/SPEECH/DE-AT/AI033079.AM", &nested_am) ==
            VfsStatus::kSuccess);
    CHECK(nested_am.size() == 365266U);
  }
}

TEST_CASE("HostPathDevice P0-9 atomic fsync save commits preserve intact target until commit",
          "[vfs][atomic]") {
  ScopedTempDir tmp;
  const std::filesystem::path save_dir = tmp.path() / "save_pkg";
  std::filesystem::create_directories(save_dir);

  // 1. Direct WriteHostFileAtomic + FsyncHostDirectory round-trip.
  const std::filesystem::path direct_file = save_dir / "direct.dat";
  const std::string direct_v1 = "ATOMIC_DIRECT_V1";
  REQUIRE(WriteHostFileAtomic(direct_file, std::as_bytes(std::span<const char>(
                                               direct_v1.data(), direct_v1.size()))) ==
          VfsStatus::kSuccess);
  CHECK(FsyncHostDirectory(save_dir) == VfsStatus::kSuccess);
  {
    std::ifstream in(direct_file, std::ios::binary);
    const std::string got((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(got == direct_v1);
  }

  // 2. HostPathDevice with atomic_writes = true keeps previous on-disk target intact until
  // CommitAtomic() / Flush() / Close() and hides .xello_tmp.* staging siblings.
  VirtualFileSystem vfs;
  auto atomic_dev = std::make_unique<HostPathDevice>(R"(\Device\AtomicSave)", save_dir,
                                                     /*read_only=*/false, /*atomic_writes=*/true);
  REQUIRE(atomic_dev->atomic_writes());
  REQUIRE(vfs.MountDevice(std::move(atomic_dev)) == VfsStatus::kSuccess);
  REQUIRE(vfs.RegisterSymbolicLink("asave:", R"(\Device\AtomicSave)"));

  const std::filesystem::path account_host = save_dir / "account.dat";
  {
    VfsEntry* root = vfs.ResolvePath(R"(asave:\)");
    REQUIRE(root != nullptr);
    VfsEntry* entry = nullptr;
    REQUIRE(root->CreateEntry("account.dat", VfsAttributes::kNormal, &entry) ==
            VfsStatus::kSuccess);
    REQUIRE(entry != nullptr);
    std::unique_ptr<VfsFile> f;
    REQUIRE(entry->Open(VfsFileAccess::kReadWrite, &f) == VfsStatus::kSuccess);
    const std::string v1 = "DIABLO3_ACCOUNT_V1_INTACT";
    std::size_t written = 0U;
    REQUIRE(f->WriteSync(std::as_bytes(std::span<const char>(v1.data(), v1.size())), 0U,
                         &written) == VfsStatus::kSuccess);
    CHECK(written == v1.size());
    f->Close();
  }

  // Re-open for atomic modification: stage V2, verify on-disk file STILL has exact V1!
  {
    VfsEntry* entry = vfs.ResolvePath(R"(asave:\account.dat)");
    REQUIRE(entry != nullptr);
    std::unique_ptr<VfsFile> f;
    REQUIRE(entry->Open(VfsFileAccess::kReadWrite, &f) == VfsStatus::kSuccess);
    const std::string v2 = "DIABLO3_ACCOUNT_V2_COMMITTED_SAFELY";
    std::size_t written = 0U;
    REQUIRE(f->WriteSync(std::as_bytes(std::span<const char>(v2.data(), v2.size())), 0U,
                         &written) == VfsStatus::kSuccess);
    CHECK(written == v2.size());

    // Simulate inspecting disk before commit (as if power were lost mid-save).
    {
      std::ifstream in(account_host, std::ios::binary);
      const std::string on_disk((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
      CHECK(on_disk == "DIABLO3_ACCOUNT_V1_INTACT");
    }

    // Directory enumeration must not expose internal .xello_tmp.* staging siblings.
    VfsEntry* root = vfs.ResolvePath(R"(asave:\)");
    REQUIRE(root != nullptr);
    for (const auto& child : root->children()) {
      CHECK(child->name().find(".xello_tmp.") == std::string::npos);
    }

    // Explicit CommitAtomic atomically fsyncs + renames + fsyncs parent dir.
    REQUIRE(f->CommitAtomic() == VfsStatus::kSuccess);
    {
      std::ifstream in(account_host, std::ios::binary);
      const std::string on_disk((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
      CHECK(on_disk == v2);
    }
    f->Close();
  }

  // Verify zero leftover .xello_tmp.* sibling files remain in save_dir.
  for (const auto& dir_ent : std::filesystem::directory_iterator(save_dir)) {
    CHECK(dir_ent.path().filename().string().find(".xello_tmp.") == std::string::npos);
  }

  // 3. Non-atomic HostPathDevice also supports explicit CommitAtomic() cleanly.
  const std::filesystem::path plain_dir = tmp.path() / "plain_save";
  std::filesystem::create_directories(plain_dir);
  auto plain_dev = std::make_unique<HostPathDevice>(R"(\Device\PlainSave)", plain_dir,
                                                    /*read_only=*/false, /*atomic_writes=*/false);
  REQUIRE(vfs.MountDevice(std::move(plain_dev)) == VfsStatus::kSuccess);
  REQUIRE(vfs.RegisterSymbolicLink("psave:", R"(\Device\PlainSave)"));
  {
    VfsEntry* root = vfs.ResolvePath(R"(psave:\)");
    REQUIRE(root != nullptr);
    VfsEntry* entry = nullptr;
    REQUIRE(root->CreateEntry("snapshot.bin", VfsAttributes::kNormal, &entry) ==
            VfsStatus::kSuccess);
    REQUIRE(entry != nullptr);
    std::unique_ptr<VfsFile> f;
    REQUIRE(entry->Open(VfsFileAccess::kReadWrite, &f) == VfsStatus::kSuccess);
    const std::string payload = "SNAPSHOT_OK";
    std::size_t written = 0U;
    REQUIRE(f->WriteSync(std::as_bytes(std::span<const char>(payload.data(), payload.size())), 0U,
                         &written) == VfsStatus::kSuccess);
    CHECK(f->CommitAtomic() == VfsStatus::kSuccess);
    f->Close();
  }
}

TEST_CASE("StfsContainerDevice IStfsBackingReader and MakeVfsEntryStfsBackingReader parity",
          "[vfs][stfs][sprint5]") {
  ScopedTempDir tmp;
  const std::filesystem::path host_dir = tmp.path() / "disc_content";
  std::filesystem::create_directories(host_dir);
  const std::filesystem::path pkg_path = host_dir / "nested_xbla.con";

  std::vector<std::uint8_t> big_payload(200U * 4096U + 1234U);
  for (std::size_t i = 0U; i < big_payload.size(); ++i) {
    big_payload[i] = static_cast<std::uint8_t>((i * 131U + 17U) & 0xFFU);
  }
  std::vector<std::uint8_t> chained_payload(12U * 4096U + 777U);
  for (std::size_t i = 0U; i < chained_payload.size(); ++i) {
    chained_payload[i] = static_cast<std::uint8_t>((i * 73U + 91U) & 0xFFU);
  }

  StfsBuildOptions opts{};
  opts.magic = StfsMagic::kCon;
  opts.read_only = false;
  opts.root_active_index = true;
  opts.l0_secondary_active = true;
  opts.title_id = 0x58410A1EU;
  opts.display_name = "Nested STFS Backing Test";
  WriteSyntheticStfsPackage(pkg_path, opts, big_payload, chained_payload);

  // 1. Null reader guard.
  {
    StfsContainerDevice null_dev(R"(\Device\NullStfs)", std::unique_ptr<IStfsBackingReader>{});
    CHECK(null_dev.Mount() == VfsStatus::kNotFound);
  }

  // 2. Custom in-memory IStfsBackingReader intentionally returning 511-byte short reads to verify
  //    ReadExactFromBacking & ReadRawBlockSlice loop across arbitrary chunk boundaries.
  std::vector<std::byte> raw_pkg_bytes;
  {
    std::ifstream in(pkg_path, std::ios::binary);
    REQUIRE(in.is_open());
    const std::string str((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    raw_pkg_bytes.resize(str.size());
    std::memcpy(raw_pkg_bytes.data(), str.data(), str.size());
  }

  class ChunkedMemoryBackingReader final : public IStfsBackingReader {
   public:
    explicit ChunkedMemoryBackingReader(std::span<const std::byte> data) : data_(data) {}
    [[nodiscard]] std::uint64_t SizeBytes() const noexcept override { return data_.size(); }
    VfsStatus ReadAt(std::uint64_t offset, std::span<std::byte> dst,
                     std::size_t* bytes_read) override {
      if (bytes_read != nullptr) {
        *bytes_read = 0U;
      }
      if (dst.empty() || offset >= data_.size()) {
        return VfsStatus::kSuccess;
      }
      const std::size_t avail = static_cast<std::size_t>(
          std::min<std::uint64_t>({dst.size(), 511ULL, data_.size() - offset}));
      std::memcpy(dst.data(), data_.data() + static_cast<std::size_t>(offset), avail);
      if (bytes_read != nullptr) {
        *bytes_read = avail;
      }
      return VfsStatus::kSuccess;
    }

   private:
    std::span<const std::byte> data_;
  };

  VirtualFileSystem vfs;
  auto mem_stfs = std::make_unique<StfsContainerDevice>(
      R"(\Device\MemStfs)", std::make_unique<ChunkedMemoryBackingReader>(raw_pkg_bytes));
  REQUIRE(vfs.MountDevice(std::move(mem_stfs)) == VfsStatus::kSuccess);
  REQUIRE(vfs.RegisterSymbolicLink("memstfs:", R"(\Device\MemStfs)"));

  std::vector<std::byte> got_big;
  REQUIRE(vfs.ReadFileAll(R"(memstfs:\big_crossing_l0.bin)", &got_big) == VfsStatus::kSuccess);
  REQUIRE(got_big.size() == big_payload.size());
  CHECK(std::memcmp(got_big.data(), big_payload.data(), big_payload.size()) == 0);

  std::vector<std::byte> got_chained;
  REQUIRE(vfs.ReadFileAll(R"(memstfs:\nested\chained.dat)", &got_chained) == VfsStatus::kSuccess);
  REQUIRE(got_chained.size() == chained_payload.size());
  CHECK(std::memcmp(got_chained.data(), chained_payload.data(), chained_payload.size()) == 0);

  // 3. MakeVfsEntryStfsBackingReader mounting a VfsEntry inside another mounted VfsDevice
  //    (mirrors XamContentLaunchImageFromFileInternal in Emulator).
  REQUIRE(vfs.MountDevice(std::make_unique<HostPathDevice>(R"(\Device\OuterDisc)", host_dir,
                                                           /*read_only=*/true)) ==
          VfsStatus::kSuccess);
  REQUIRE(vfs.RegisterSymbolicLink("outer:", R"(\Device\OuterDisc)"));
  std::shared_ptr<VfsEntry> nested_entry = vfs.ResolvePathShared(R"(outer:\nested_xbla.con)");
  REQUIRE(nested_entry != nullptr);

  auto vfs_stfs = std::make_unique<StfsContainerDevice>(
      R"(\Device\ContentLaunch1)", MakeVfsEntryStfsBackingReader(std::move(nested_entry)));
  const StfsContainerDevice* vfs_stfs_raw = vfs_stfs.get();
  REQUIRE(vfs.MountDevice(std::move(vfs_stfs)) == VfsStatus::kSuccess);
  REQUIRE(vfs.RegisterSymbolicLink("content1:", R"(\Device\ContentLaunch1)"));
  CHECK(vfs_stfs_raw->FormatName() == "STFS (CON)");
  CHECK(vfs_stfs_raw->header_info().title_id == 0x58410A1EU);
  CHECK(vfs_stfs_raw->header_info().display_name == "Nested STFS Backing Test");

  std::vector<std::byte> got_vfs_chained;
  REQUIRE(vfs.ReadFileAll(R"(content1:\nested\chained.dat)", &got_vfs_chained) ==
          VfsStatus::kSuccess);
  REQUIRE(got_vfs_chained.size() == chained_payload.size());
  CHECK(std::memcmp(got_vfs_chained.data(), chained_payload.data(), chained_payload.size()) == 0);
}

TEST_CASE("Sprint 8: HostPathDevice & VirtualFileSystem RenameEntry and >2 GiB sparse reads",
          "[vfs]") {
  ScopedTempDir tmp;
  const std::filesystem::path root_rw = tmp.path() / "rw";
  const std::filesystem::path root_other = tmp.path() / "other";
  const std::filesystem::path root_ro = tmp.path() / "ro";
  const std::filesystem::path outside_dir = tmp.path() / "outside";
  std::filesystem::create_directories(root_rw / "dirA");
  std::filesystem::create_directories(root_rw / "dirB");
  std::filesystem::create_directories(root_other);
  std::filesystem::create_directories(root_ro);
  std::filesystem::create_directories(outside_dir);

  {
    std::ofstream f(root_rw / "save.tmp", std::ios::binary);
    f << "FRESH_SAVE_V1";
  }
  {
    std::ofstream f(root_rw / "existing.sav", std::ios::binary);
    f << "OLD_SAVE_V0";
  }
  {
    std::ofstream f(root_rw / "dirA" / "slot.bin", std::ios::binary);
    f << "DIR_A_PAYLOAD";
  }
  {
    std::ofstream f(root_ro / "readonly.bin", std::ios::binary);
    f << "RO_DATA";
  }
  {
    std::ofstream f(outside_dir / "secret.txt", std::ios::binary);
    f << "SECRET";
  }

  std::error_code ec;
  std::filesystem::create_symlink(outside_dir / "secret.txt", root_rw / "link_src.txt", ec);
  std::filesystem::create_symlink(outside_dir / "secret.txt", root_rw / "link_dst.txt", ec);
  std::filesystem::create_directory_symlink(outside_dir, root_rw / "link_dir", ec);

  VirtualFileSystem vfs;
  REQUIRE(vfs.MountDevice(std::make_unique<HostPathDevice>(R"(\Device\Rw0)", root_rw,
                                                           /*read_only=*/false,
                                                           /*atomic_writes=*/true)) ==
          VfsStatus::kSuccess);
  REQUIRE(vfs.MountDevice(std::make_unique<HostPathDevice>(R"(\Device\Rw1)", root_other,
                                                           /*read_only=*/false)) ==
          VfsStatus::kSuccess);
  REQUIRE(vfs.MountDevice(std::make_unique<HostPathDevice>(R"(\Device\Ro0)", root_ro,
                                                           /*read_only=*/true)) ==
          VfsStatus::kSuccess);
  REQUIRE(vfs.RegisterSymbolicLink("rw0:", R"(\Device\Rw0)"));
  REQUIRE(vfs.RegisterSymbolicLink("rw1:", R"(\Device\Rw1)"));
  REQUIRE(vfs.RegisterSymbolicLink("ro0:", R"(\Device\Ro0)"));

  // 1. Collision when replace_if_exists == false preserves destination.
  CHECK(vfs.RenameEntry(R"(rw0:\save.tmp)", R"(rw0:\existing.sav)",
                        /*replace_if_exists=*/false) == VfsStatus::kAlreadyExists);
  std::vector<std::byte> bytes;
  REQUIRE(vfs.ReadFileAll(R"(rw0:\existing.sav)", &bytes) == VfsStatus::kSuccess);
  CHECK(BytesToString(bytes) == "OLD_SAVE_V0");

  // 2. Atomic replace when replace_if_exists == true overwrites destination and removes source.
  REQUIRE(vfs.RenameEntry(R"(rw0:\save.tmp)", R"(rw0:\existing.sav)",
                          /*replace_if_exists=*/true) == VfsStatus::kSuccess);
  CHECK(vfs.ResolvePath(R"(rw0:\save.tmp)") == nullptr);
  REQUIRE(vfs.ReadFileAll(R"(rw0:\existing.sav)", &bytes) == VfsStatus::kSuccess);
  CHECK(BytesToString(bytes) == "FRESH_SAVE_V1");

  // 3. Exact no-op & case-only rename succeed cleanly.
  CHECK(vfs.RenameEntry(R"(rw0:\existing.sav)", R"(rw0:\existing.sav)", false) ==
        VfsStatus::kSuccess);
  CHECK(vfs.RenameEntry(R"(rw0:\existing.sav)", R"(rw0:\EXISTING.SAV)", false) ==
        VfsStatus::kSuccess);
  REQUIRE(vfs.ReadFileAll(R"(rw0:\existing.sav)", &bytes) == VfsStatus::kSuccess);
  CHECK(BytesToString(bytes) == "FRESH_SAVE_V1");

  // 4. Staged atomic write on an open file is committed before rename.
  {
    std::unique_ptr<VfsFile> f;
    REQUIRE(vfs.OpenFile(R"(rw0:\EXISTING.SAV)", VfsFileAccess::kReadWrite, &f) ==
            VfsStatus::kSuccess);
    const std::string updated = "STAGED_COMMIT_V2";
    std::size_t nwritten = 0U;
    REQUIRE(f->WriteSync(std::as_bytes(std::span<const char>(updated.data(), updated.size())), 0U,
                         &nwritten) == VfsStatus::kSuccess);
    REQUIRE(vfs.RenameEntry(R"(rw0:\EXISTING.SAV)", R"(rw0:\committed.sav)", false) ==
            VfsStatus::kSuccess);
    f->Close();
  }
  REQUIRE(vfs.ReadFileAll(R"(rw0:\committed.sav)", &bytes) == VfsStatus::kSuccess);
  CHECK(BytesToString(bytes) == "STAGED_COMMIT_V2");

  // 5. Cross-directory file rename and directory subtree rename + descendant rejection.
  REQUIRE(vfs.RenameEntry(R"(rw0:\dirA\slot.bin)", R"(rw0:\dirB\moved.bin)", false) ==
          VfsStatus::kSuccess);
  CHECK(vfs.ResolvePath(R"(rw0:\dirA\slot.bin)") == nullptr);
  REQUIRE(vfs.ReadFileAll(R"(rw0:\dirB\moved.bin)", &bytes) == VfsStatus::kSuccess);
  CHECK(BytesToString(bytes) == "DIR_A_PAYLOAD");

  CHECK(vfs.RenameEntry(R"(rw0:\dirB)", R"(rw0:\dirB\nested)", false) == VfsStatus::kInvalidPath);
  REQUIRE(vfs.RenameEntry(R"(rw0:\dirB)", R"(rw0:\dirC)", false) == VfsStatus::kSuccess);
  CHECK(vfs.ResolvePath(R"(rw0:\dirB)") == nullptr);
  REQUIRE(vfs.ReadFileAll(R"(rw0:\dirC\moved.bin)", &bytes) == VfsStatus::kSuccess);
  CHECK(BytesToString(bytes) == "DIR_A_PAYLOAD");

  // 6. Security & error paths: symlinks, type mismatch, read-only, cross-device, missing.
  CHECK(vfs.RenameEntry(R"(rw0:\link_src.txt)", R"(rw0:\escaped.txt)", false) ==
        VfsStatus::kAccessDenied);
  CHECK(vfs.RenameEntry(R"(rw0:\committed.sav)", R"(rw0:\link_dst.txt)", true) ==
        VfsStatus::kAccessDenied);
  CHECK(vfs.RenameEntry(R"(rw0:\committed.sav)", R"(rw0:\link_dir\escape.sav)", true) ==
        VfsStatus::kAccessDenied);
  CHECK(vfs.RenameEntry(R"(rw0:\committed.sav)", R"(rw0:\dirC)", true) == VfsStatus::kAccessDenied);
  CHECK(vfs.RenameEntry(R"(ro0:\readonly.bin)", R"(ro0:\moved.bin)", true) == VfsStatus::kReadOnly);
  CHECK(vfs.RenameEntry(R"(rw0:\committed.sav)", R"(rw1:\cross.sav)", true) ==
        VfsStatus::kNotSupported);
  CHECK(vfs.RenameEntry(R"(rw0:\does_not_exist)", R"(rw0:\x.bin)", true) == VfsStatus::kNotFound);

  // 7. Large >2 GiB sparse-file read verifies 64-bit offset integrity without 32-bit truncation.
  constexpr std::uint64_t k_large_offset = 0x80010000ULL;  // 2 GiB + 64 KiB
  const std::string marker = "SPARSE_64BIT_OFFSET_OK";
  const std::filesystem::path sparse_path = root_rw / "sparse_2gib.bin";
  {
    const int fd = ::open(sparse_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    REQUIRE(fd >= 0);
    REQUIRE(::ftruncate(fd, static_cast<off_t>(k_large_offset + marker.size())) == 0);
    PwriteAll(fd, k_large_offset, reinterpret_cast<const std::uint8_t*>(marker.data()),
              marker.size());
    ::close(fd);
  }
  std::unique_ptr<VfsFile> large_file;
  REQUIRE(vfs.OpenFile(R"(rw0:\sparse_2gib.bin)", VfsFileAccess::kReadOnly, &large_file) ==
          VfsStatus::kSuccess);
  REQUIRE(large_file->entry() != nullptr);
  CHECK(large_file->entry()->size() == k_large_offset + marker.size());
  std::vector<std::byte> read_back(marker.size());
  std::size_t nread = 0U;
  REQUIRE(large_file->ReadSync(read_back, k_large_offset, &nread) == VfsStatus::kSuccess);
  CHECK(nread == marker.size());
  CHECK(BytesToString(read_back) == marker);
  large_file->Close();
}

TEST_CASE(
    "Sprint 13 [P0-VFS-01]: HostPathDevice::RenameEntry in-place mutation preserves duplicate "
    "handles and open child handles under renamed directories",
    "[vfs][host_path][rename][sprint13]") {
  const auto write_text_file = [](const std::filesystem::path& p, std::string_view s) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    REQUIRE(f.is_open());
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
  };
  ScopedTempDir tmp;
  const std::filesystem::path dir_direct = tmp.path() / "direct";
  const std::filesystem::path dir_atomic = tmp.path() / "atomic";
  std::filesystem::create_directories(dir_direct / "sub");
  std::filesystem::create_directories(dir_atomic / "sub");
  write_text_file(dir_direct / "a.sav", "INIT_A");
  write_text_file(dir_direct / "sub" / "child.sav", "INIT_C");
  write_text_file(dir_atomic / "a.sav", "ATOM_A");
  write_text_file(dir_atomic / "sub" / "child.sav", "ATOM_C");

  VirtualFileSystem vfs;
  REQUIRE(vfs.MountDevice(std::make_unique<HostPathDevice>(R"(\Device\Direct)", dir_direct, false,
                                                           false)) == VfsStatus::kSuccess);
  REQUIRE(vfs.MountDevice(std::make_unique<HostPathDevice>(R"(\Device\Atomic)", dir_atomic, false,
                                                           true)) == VfsStatus::kSuccess);
  REQUIRE(vfs.RegisterSymbolicLink("d:", R"(\Device\Direct)"));
  REQUIRE(vfs.RegisterSymbolicLink("a:", R"(\Device\Atomic)"));

  // 1. Direct mode: two open handles h1, h2 on `a.sav`; rename `a.sav` -> `b.sav`; writes through
  //    BOTH handles land on `b.sav` (never an orphan inode), and `a.sav` stays gone!
  {
    std::unique_ptr<VfsFile> h1;
    std::unique_ptr<VfsFile> h2;
    REQUIRE(vfs.OpenFile(R"(d:\a.sav)", VfsFileAccess::kReadWrite, &h1) == VfsStatus::kSuccess);
    REQUIRE(vfs.OpenFile(R"(d:\a.sav)", VfsFileAccess::kReadWrite, &h2) == VfsStatus::kSuccess);
    REQUIRE(vfs.RenameEntry(R"(d:\a.sav)", R"(d:\b.sav)", true) == VfsStatus::kSuccess);

    const std::string p1 = "PART1_";
    const std::string p2 = "PART2!";
    std::size_t w1 = 0U;
    std::size_t w2 = 0U;
    REQUIRE(h1->WriteSync(std::as_bytes(std::span<const char>(p1.data(), p1.size())), 0U, &w1) ==
            VfsStatus::kSuccess);
    REQUIRE(h2->WriteSync(std::as_bytes(std::span<const char>(p2.data(), p2.size())), 6U, &w2) ==
            VfsStatus::kSuccess);
    CHECK(h1->Flush() == VfsStatus::kSuccess);
    CHECK(h2->Flush() == VfsStatus::kSuccess);
    h1->Close();
    h2->Close();

    CHECK(vfs.ResolvePath(R"(d:\a.sav)") == nullptr);
    std::vector<std::byte> out;
    REQUIRE(vfs.ReadFileAll(R"(d:\b.sav)", &out) == VfsStatus::kSuccess);
    CHECK(BytesToString(out) == "PART1_PART2!");
  }

  // 2. Direct mode: open child handle inside `sub`, rename `sub` -> `sub_moved`, write child!
  {
    std::unique_ptr<VfsFile> ch;
    REQUIRE(vfs.OpenFile(R"(d:\sub\child.sav)", VfsFileAccess::kReadWrite, &ch) ==
            VfsStatus::kSuccess);
    REQUIRE(vfs.RenameEntry(R"(d:\sub)", R"(d:\sub_moved)", true) == VfsStatus::kSuccess);
    const std::string upd = "CHILD_AFTER_DIR_RENAME";
    std::size_t nw = 0U;
    REQUIRE(ch->WriteSync(std::as_bytes(std::span<const char>(upd.data(), upd.size())), 0U, &nw) ==
            VfsStatus::kSuccess);
    ch->Close();

    std::vector<std::byte> out;
    REQUIRE(vfs.ReadFileAll(R"(d:\sub_moved\child.sav)", &out) == VfsStatus::kSuccess);
    CHECK(BytesToString(out) == upd);
  }

  // 3. Atomic-writes mode: duplicate handles + dirty staging before rename + post-rename write
  //    + renamed directory child handle -> zero orphan temp files and all writes land on target!
  {
    std::unique_ptr<VfsFile> h1;
    std::unique_ptr<VfsFile> h2;
    REQUIRE(vfs.OpenFile(R"(a:\a.sav)", VfsFileAccess::kReadWrite, &h1) == VfsStatus::kSuccess);
    REQUIRE(vfs.OpenFile(R"(a:\a.sav)", VfsFileAccess::kReadWrite, &h2) == VfsStatus::kSuccess);
    const std::string pre = "PRE___";
    std::size_t nw = 0U;
    REQUIRE(h1->WriteSync(std::as_bytes(std::span<const char>(pre.data(), pre.size())), 0U, &nw) ==
            VfsStatus::kSuccess);
    REQUIRE(vfs.RenameEntry(R"(a:\a.sav)", R"(a:\b.sav)", true) == VfsStatus::kSuccess);
    const std::string post = "POST!!";
    REQUIRE(h2->WriteSync(std::as_bytes(std::span<const char>(post.data(), post.size())), 6U,
                          &nw) == VfsStatus::kSuccess);
    h1->Close();
    h2->Close();

    std::vector<std::byte> out;
    REQUIRE(vfs.ReadFileAll(R"(a:\b.sav)", &out) == VfsStatus::kSuccess);
    CHECK(BytesToString(out) == "PRE___POST!!");

    std::unique_ptr<VfsFile> ch;
    REQUIRE(vfs.OpenFile(R"(a:\sub\child.sav)", VfsFileAccess::kReadWrite, &ch) ==
            VfsStatus::kSuccess);
    const std::string c1 = "DIR1_";
    REQUIRE(ch->WriteSync(std::as_bytes(std::span<const char>(c1.data(), c1.size())), 0U, &nw) ==
            VfsStatus::kSuccess);
    REQUIRE(vfs.RenameEntry(R"(a:\sub)", R"(a:\sub2)", true) == VfsStatus::kSuccess);
    const std::string c2 = "DIR2!";
    REQUIRE(ch->WriteSync(std::as_bytes(std::span<const char>(c2.data(), c2.size())), 5U, &nw) ==
            VfsStatus::kSuccess);
    ch->Close();

    REQUIRE(vfs.ReadFileAll(R"(a:\sub2\child.sav)", &out) == VfsStatus::kSuccess);
    CHECK(BytesToString(out) == "DIR1_DIR2!");

    for (const auto& ent : std::filesystem::recursive_directory_iterator(dir_atomic)) {
      CHECK(ent.path().filename().string().find(".xello_tmp.") == std::string::npos);
    }
  }

  // 4. [P2-VFS-06] off_t overflow guard on SetLength / ReadSync / WriteSync.
  {
    std::unique_ptr<VfsFile> f;
    REQUIRE(vfs.OpenFile(R"(d:\b.sav)", VfsFileAccess::kReadWrite, &f) == VfsStatus::kSuccess);
    CHECK(f->SetLength(std::numeric_limits<std::uint64_t>::max()) == VfsStatus::kOutOfRange);
    std::array<std::byte, 4> buf{};
    std::size_t n = 0U;
    CHECK(f->ReadSync(buf, std::numeric_limits<std::uint64_t>::max(), &n) ==
          VfsStatus::kOutOfRange);
    CHECK(f->WriteSync(buf, std::numeric_limits<std::uint64_t>::max(), &n) ==
          VfsStatus::kOutOfRange);
    f->Close();
  }
}

TEST_CASE(
    "Sprint 13 [P1-VFS-02..04]: SVOD 2*data_block_offset validation, STFS unallocated blocks "
    "hash_levels, and OverlayDevice 2048 B sector geometry + dynamic metadata",
    "[vfs][svod][stfs][overlay][sprint13]") {
  const auto write_bin_file = [](const std::filesystem::path& p,
                                 const std::vector<std::uint8_t>& data) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    REQUIRE(f.is_open());
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
  };
  const auto write_text_file = [](const std::filesystem::path& p, std::string_view s) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    REQUIRE(f.is_open());
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
  };
  ScopedTempDir tmp;

  // 1. [P1-VFS-02] Enhanced GDF SVOD with data_block_offset = 0x40 (64 4 KiB blocks = 128 GDFX
  //    sectors) and root_sector = 129: sector 129-32=97 is empty zeros while sector 129-128=1
  //    holds the real GDFX root! Mount() MUST pick sector_bias == 128U via GDFX root parsing.
  {
    const std::filesystem::path svod_hdr = tmp.path() / "god_2x_bias";
    const std::filesystem::path svod_data_dir = tmp.path() / "god_2x_bias.data";
    std::filesystem::create_directories(svod_data_dir);

    std::vector<std::uint8_t> hdr(0x500U, 0U);
    WriteBE32(hdr.data() + 0x000U, static_cast<std::uint32_t>(StfsMagic::kLive));
    WriteBE32(hdr.data() + 0x344U, 0x7000U);  // Games on Demand
    hdr[0x379U] = 0x24U;
    hdr[0x379U + 0x18U] = 0x40U;  // enhanced GDF layout flag
    constexpr std::uint64_t k_page = 4096ULL;
    constexpr std::uint32_t k_num_pages = 80U;  // 160 GDFX sectors (0x50000 logical bytes)
    WriteLE24(hdr.data() + 0x379U + 0x19U, k_num_pages);
    WriteLE24(hdr.data() + 0x379U + 0x1CU, 0x40U);  // data_block_offset = 64 -> 2*64 = 128 sectors!
    WriteBE32(hdr.data() + 0x3A9U, 1U);             // volume_type = SVOD
    WriteBE32(hdr.data() + 0x3ADU, 1U);             // data_file_count = 1

    constexpr std::size_t k_logical_bytes = k_num_pages * k_page;
    std::vector<std::uint8_t> logical(k_logical_bytes, 0U);
    constexpr std::string_view k_gdfx_magic = "MICROSOFT*XBOX*MEDIA";
    std::memcpy(logical.data() + 0x0000U, k_gdfx_magic.data(), k_gdfx_magic.size());
    WriteLE32(logical.data() + 20U, 129U);
    WriteLE32(logical.data() + 24U, 2048U);
    std::memcpy(logical.data() + 0x7ECU, k_gdfx_magic.data(), k_gdfx_magic.size());

    const std::string fname = "tu_ok.txt";
    const std::string fdata = "SVOD_2X_BIAS_OK";
    std::vector<std::uint8_t> root_dir;
    (void)AppendGdfxEntry(root_dir, 0U, 0U, 130U, static_cast<std::uint32_t>(fdata.size()), 0x80U,
                          fname);
    root_dir.resize(2048U, 0xFFU);
    std::memcpy(logical.data() + (1U * 2048U), root_dir.data(), root_dir.size());
    std::memcpy(logical.data() + (2U * 2048U), fdata.data(), fdata.size());

    const auto last_loc =
        XContentContainerDevice::LogicalOffsetToPhysical((k_num_pages - 1ULL) * k_page);
    std::vector<std::uint8_t> phys(last_loc.file_offset + k_page, 0U);
    for (std::uint64_t blk = 0U; blk < k_num_pages; ++blk) {
      const auto loc = XContentContainerDevice::LogicalOffsetToPhysical(blk * k_page);
      std::memcpy(phys.data() + loc.file_offset, logical.data() + (blk * k_page), k_page);
    }
    WriteBE64(hdr.data() + 0x3B1U, phys.size());
    write_bin_file(svod_hdr, hdr);
    write_bin_file(svod_data_dir / "Data0000", phys);

    XContentContainerDevice svod("svod2x:", svod_hdr);
    REQUIRE(svod.Mount() == VfsStatus::kSuccess);
    CHECK(svod.header_info().sector_bias == 128U);
    VfsEntry* entry = svod.ResolvePath("tu_ok.txt");
    REQUIRE(entry != nullptr);
    std::vector<std::byte> payload;
    REQUIRE(entry->ReadAll(&payload) == VfsStatus::kSuccess);
    CHECK(BytesToString(payload) == fdata);
  }

  // 2. [P1-VFS-03] STFS container with total_allocated_blocks=10 (<=170, 1 hash level) AND
  //    total_unallocated_blocks=500 (sum=510 > 170!), read_only_format=false (shift=1),
  //    root_active_index=true (active L0 hash table at backing block 1!).
  {
    const std::filesystem::path stfs_path = tmp.path() / "unalloc_con.bin";
    constexpr std::uint64_t k_base_off = 0xA000ULL;
    std::vector<std::uint8_t> pkg(k_base_off + (4U * 0x1000U), 0U);
    WriteBE32(pkg.data() + 0x000U, 0x434F4E20U);  // "CON "
    WriteBE32(pkg.data() + 0x340U, 0xA000U);
    WriteBE32(pkg.data() + 0x344U, 0x00000001U);
    WriteBE32(pkg.data() + 0x3A9U, 0U);
    pkg[0x379U + 0U] = 0x24U;
    pkg[0x379U + 2U] = 0x02U;  // read_only=0 (shift=1), root_active_index=1
    WriteLE16(pkg.data() + 0x379U + 3U, 1U);
    pkg[0x379U + 5U] = 0U;
    WriteBE32(pkg.data() + 0x379U + 28U, 10U);
    WriteBE32(pkg.data() + 0x379U + 32U, 500U);

    const std::size_t l0_active_off = k_base_off + 0x1000U;
    pkg[l0_active_off + (0U * 24U) + 20U] = 0x80U;
    pkg[l0_active_off + (0U * 24U) + 21U] = 0xFFU;
    pkg[l0_active_off + (0U * 24U) + 22U] = 0xFFU;
    pkg[l0_active_off + (0U * 24U) + 23U] = 0xFFU;
    pkg[l0_active_off + (1U * 24U) + 20U] = 0x80U;
    pkg[l0_active_off + (1U * 24U) + 21U] = 0xFFU;
    pkg[l0_active_off + (1U * 24U) + 22U] = 0xFFU;
    pkg[l0_active_off + (1U * 24U) + 23U] = 0xFFU;

    const std::size_t ft_off = k_base_off + 0x2000U;
    const std::string name = "save.bin";
    const std::string body = "STFS_1LEVEL_WITH_UNALLOCATED_OK";
    std::memcpy(pkg.data() + ft_off, name.data(), name.size());
    pkg[ft_off + 0x28U] = static_cast<std::uint8_t>(name.size());
    pkg[ft_off + 0x29U] = 1U;
    pkg[ft_off + 0x2CU] = 1U;
    pkg[ft_off + 0x2FU] = 1U;
    WriteBE16(pkg.data() + ft_off + 0x32U, 0xFFFFU);
    WriteBE32(pkg.data() + ft_off + 0x34U, static_cast<std::uint32_t>(body.size()));

    std::memcpy(pkg.data() + k_base_off + 0x3000U, body.data(), body.size());
    write_bin_file(stfs_path, pkg);

    StfsContainerDevice stfs("stfs_unalloc:", stfs_path);
    REQUIRE(stfs.Mount() == VfsStatus::kSuccess);
    VfsEntry* ent = stfs.ResolvePath("save.bin");
    REQUIRE(ent != nullptr);
    std::vector<std::byte> out;
    REQUIRE(ent->ReadAll(&out) == VfsStatus::kSuccess);
    CHECK(BytesToString(out) == body);
  }

  // 3. [P1-VFS-04] OverlayDevice forwards 2048 B DVD sector geometry from base layer AND
  //    OverlayEntry::size() / timestamps() dynamically track backing HostPathEntry updates.
  {
    const std::filesystem::path iso_path = tmp.path() / "base_disc.iso";
    const std::filesystem::path tu_dir = tmp.path() / "tu_upper";
    std::filesystem::create_directories(tu_dir);
    write_text_file(tu_dir / "patch.cfg", "V1");

    std::vector<std::uint8_t> iso(40U * 2048U, 0U);
    constexpr std::string_view k_magic = "MICROSOFT*XBOX*MEDIA";
    std::memcpy(iso.data() + (32U * 2048U), k_magic.data(), k_magic.size());
    WriteLE32(iso.data() + (32U * 2048U) + 20U, 33U);
    WriteLE32(iso.data() + (32U * 2048U) + 24U, 2048U);
    std::memcpy(iso.data() + (32U * 2048U) + 0x7ECU, k_magic.data(), k_magic.size());
    const std::string disc_file = "disc.bin";
    const std::size_t r_off = 33U * 2048U;
    WriteLE32(iso.data() + r_off + 4U, 34U);
    WriteLE32(iso.data() + r_off + 8U, 4U);
    iso[r_off + 12U] = 0x80U;
    iso[r_off + 13U] = static_cast<std::uint8_t>(disc_file.size());
    std::memcpy(iso.data() + r_off + 14U, disc_file.data(), disc_file.size());
    std::memcpy(iso.data() + (34U * 2048U), "DISC", 4U);
    write_bin_file(iso_path, iso);

    auto base_disc = std::make_shared<DiscImageDevice>("disc:", iso_path);
    auto upper_tu = std::make_shared<HostPathDevice>("tu:", tu_dir, /*read_only=*/false);
    REQUIRE(base_disc->Mount() == VfsStatus::kSuccess);
    REQUIRE(upper_tu->Mount() == VfsStatus::kSuccess);
    CHECK(base_disc->bytes_per_sector() == 2048U);
    CHECK(upper_tu->bytes_per_sector() == 4096U);

    OverlayDevice overlay("game:", {upper_tu, base_disc});
    REQUIRE(overlay.Mount() == VfsStatus::kSuccess);
    CHECK(overlay.bytes_per_sector() == 2048U);
    CHECK(overlay.sectors_per_allocation_unit() == base_disc->sectors_per_allocation_unit());
    CHECK(overlay.total_allocation_units() == base_disc->total_allocation_units());
    CHECK(overlay.available_allocation_units() == base_disc->available_allocation_units());

    VfsEntry* ov_ent = overlay.ResolvePath("patch.cfg");
    REQUIRE(ov_ent != nullptr);
    CHECK(ov_ent->size() == 2U);

    std::unique_ptr<VfsFile> wf;
    VfsEntry* backing_ent = upper_tu->ResolvePath("patch.cfg");
    REQUIRE(backing_ent != nullptr);
    REQUIRE(backing_ent->Open(VfsFileAccess::kReadWrite, &wf) == VfsStatus::kSuccess);
    const std::string grown = "UPDATED_OVERLAY_PAYLOAD_12345";
    std::size_t nw = 0U;
    REQUIRE(wf->WriteSync(std::as_bytes(std::span<const char>(grown.data(), grown.size())), 0U,
                          &nw) == VfsStatus::kSuccess);
    wf->Close();
    CHECK(ov_ent->size() == grown.size());
    CHECK(ov_ent->timestamps().write_timestamp == backing_ent->timestamps().write_timestamp);
  }
}

TEST_CASE(
    "Sprint 16 [P1-VFS-03]: STFS ReadL0Entry hash_levels_ resists unallocated & 170-block EOF",
    "[vfs][stfs][p1-vfs-03][sprint16]") {
  ScopedTempDir tmp;
  const auto write_bin_file = [](const std::filesystem::path& path,
                                 const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    REQUIRE(out.is_open());
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    REQUIRE(out.good());
  };

  auto build_noncontig_con = [](std::uint32_t total_allocated, std::uint32_t total_unallocated,
                                std::uint32_t backing_blocks, std::uint32_t second_data_block,
                                std::string_view part1, std::string_view part2) {
    constexpr std::uint64_t k_base_off = 0xA000ULL;
    std::vector<std::uint8_t> pkg(k_base_off + (static_cast<std::size_t>(backing_blocks) * 0x1000U),
                                  0U);
    WriteBE32(pkg.data() + 0x000U, 0x434F4E20U);  // "CON "
    WriteBE32(pkg.data() + 0x340U, 0xA000U);
    WriteBE32(pkg.data() + 0x344U, 0x00000001U);
    WriteBE32(pkg.data() + 0x3A9U, 0U);       // STFS volume_type = 0
    pkg[0x379U + 0U] = 0x24U;                 // descriptor_size
    pkg[0x379U + 2U] = 0x02U;                 // read_only=0 (shift=1), root_active_index=1
    WriteLE16(pkg.data() + 0x379U + 3U, 1U);  // file_table_block_count = 1
    pkg[0x379U + 5U] = 0U;                    // file_table_block_number = 0
    WriteBE32(pkg.data() + 0x379U + 28U, total_allocated);
    WriteBE32(pkg.data() + 0x379U + 32U, total_unallocated);

    // Poison inactive L0 hash table (backing block 0) with self-cycle to prove active slot 1 is
    // strictly honored under hash_levels_ == 1!
    const std::size_t l0_inactive_off = k_base_off;
    pkg[l0_inactive_off + (1U * 24U) + 20U] = 0x80U;
    pkg[l0_inactive_off + (1U * 24U) + 21U] = 0x00U;
    pkg[l0_inactive_off + (1U * 24U) + 22U] = 0x00U;
    pkg[l0_inactive_off + (1U * 24U) + 23U] = 0x01U;  // cycle if misread!

    // Active L0 hash table (backing block 1): data block 1 -> second_data_block -> EOF (0xFFFFFF).
    const std::size_t l0_active_off = k_base_off + 0x1000U;
    pkg[l0_active_off + (0U * 24U) + 20U] = 0x80U;
    pkg[l0_active_off + (0U * 24U) + 21U] = 0xFFU;
    pkg[l0_active_off + (0U * 24U) + 22U] = 0xFFU;
    pkg[l0_active_off + (0U * 24U) + 23U] = 0xFFU;
    pkg[l0_active_off + (1U * 24U) + 20U] = 0x80U;
    pkg[l0_active_off + (1U * 24U) + 21U] =
        static_cast<std::uint8_t>((second_data_block >> 16U) & 0xFFU);
    pkg[l0_active_off + (1U * 24U) + 22U] =
        static_cast<std::uint8_t>((second_data_block >> 8U) & 0xFFU);
    pkg[l0_active_off + (1U * 24U) + 23U] = static_cast<std::uint8_t>(second_data_block & 0xFFU);
    pkg[l0_active_off + (static_cast<std::size_t>(second_data_block) * 24U) + 20U] = 0x80U;
    pkg[l0_active_off + (static_cast<std::size_t>(second_data_block) * 24U) + 21U] = 0xFFU;
    pkg[l0_active_off + (static_cast<std::size_t>(second_data_block) * 24U) + 22U] = 0xFFU;
    pkg[l0_active_off + (static_cast<std::size_t>(second_data_block) * 24U) + 23U] = 0xFFU;

    // File table at data block 0 (backing block 2 = k_base_off + 0x2000): 2-block non-contiguous
    // file (flags bit 6 = 0) so Mount() MUST call hash_cache.ReadL0Entry(1)!
    const std::size_t ft_off = k_base_off + 0x2000U;
    constexpr std::string_view k_name = "chained.sav";
    std::memcpy(pkg.data() + ft_off, k_name.data(), k_name.size());
    pkg[ft_off + 0x28U] = static_cast<std::uint8_t>(k_name.size());  // non-contiguous!
    pkg[ft_off + 0x29U] = 2U;                                        // allocated_blocks = 2
    pkg[ft_off + 0x2CU] = 2U;
    pkg[ft_off + 0x2FU] = 1U;  // start_block = 1
    WriteBE16(pkg.data() + ft_off + 0x32U, 0xFFFFU);
    WriteBE32(pkg.data() + ft_off + 0x34U, static_cast<std::uint32_t>(4096U + part2.size()));

    // Payload in data block 1 (backing block 3) and second_data_block (backing block 2 + idx).
    std::memcpy(pkg.data() + k_base_off + (3U * 0x1000U), part1.data(), part1.size());
    std::memcpy(
        pkg.data() + k_base_off + ((2U + static_cast<std::size_t>(second_data_block)) * 0x1000U),
        part2.data(), part2.size());
    return pkg;
  };

  // 1. total_allocated_blocks=10 (<=170) + total_unallocated_blocks=500 (sum=510 > 170) with a
  //    2-block non-contiguous file actively invoking ReadL0Entry().
  {
    const std::filesystem::path p = tmp.path() / "p1_vfs03_unalloc_chain.con";
    const auto pkg = build_noncontig_con(/*total_allocated=*/10U, /*total_unallocated=*/500U,
                                         /*backing_blocks=*/6U, /*second_data_block=*/3U,
                                         "BLOCK_ONE_HEAD", "BLOCK_TWO_TAIL_UNALLOC");
    write_bin_file(p, pkg);

    StfsContainerDevice dev("stfs_chain1:", p);
    REQUIRE(dev.Mount() == VfsStatus::kSuccess);
    CHECK(dev.total_allocation_units() == 510U);
    VfsEntry* ent = dev.ResolvePath("chained.sav");
    REQUIRE(ent != nullptr);
    std::vector<std::byte> out;
    REQUIRE(ent->ReadAll(&out) == VfsStatus::kSuccess);
    REQUIRE(out.size() == 4096U + std::strlen("BLOCK_TWO_TAIL_UNALLOC"));
    CHECK(std::string_view(reinterpret_cast<const char*>(out.data()), 14U) == "BLOCK_ONE_HEAD");
    CHECK(std::string_view(reinterpret_cast<const char*>(out.data() + 4096U),
                           std::strlen("BLOCK_TWO_TAIL_UNALLOC")) == "BLOCK_TWO_TAIL_UNALLOC");
  }

  // 2. Full 170-data-block RW container (172 backing blocks!) with total_allocated_blocks == 0
  //    (omitted count): subtracting the 2 L0 hash table blocks keeps hash_levels_ == 1U instead
  //    of inflating 172 > 170 -> hash_levels_ == 2U and reading L1 past EOF!
  {
    const std::filesystem::path p = tmp.path() / "p1_vfs03_170blocks_zero_hdr.con";
    const auto pkg = build_noncontig_con(/*total_allocated=*/0U, /*total_unallocated=*/0U,
                                         /*backing_blocks=*/172U, /*second_data_block=*/169U,
                                         "FULL170_FIRST", "FULL170_LAST_BLOCK");
    write_bin_file(p, pkg);

    StfsContainerDevice dev("stfs_170:", p);
    REQUIRE(dev.Mount() == VfsStatus::kSuccess);
    VfsEntry* ent = dev.ResolvePath("chained.sav");
    REQUIRE(ent != nullptr);
    std::vector<std::byte> out;
    REQUIRE(ent->ReadAll(&out) == VfsStatus::kSuccess);
    REQUIRE(out.size() == 4096U + std::strlen("FULL170_LAST_BLOCK"));
    CHECK(std::string_view(reinterpret_cast<const char*>(out.data()), 13U) == "FULL170_FIRST");
    CHECK(std::string_view(reinterpret_cast<const char*>(out.data() + 4096U),
                           std::strlen("FULL170_LAST_BLOCK")) == "FULL170_LAST_BLOCK");
  }

  // 3. total_allocated_blocks=170 + huge total_unallocated_blocks=0xFFFFFFF0U: hash_levels_
  //    remains 1U AND total_allocation_units() saturates to UINT32_MAX without 32-bit wraparound!
  {
    const std::filesystem::path p = tmp.path() / "p1_vfs03_u32_saturate.con";
    const auto pkg = build_noncontig_con(/*total_allocated=*/170U,
                                         /*total_unallocated=*/0xFFFFFFF0U,
                                         /*backing_blocks=*/6U, /*second_data_block=*/2U,
                                         "SAT_HEAD", "SAT_TAIL");
    write_bin_file(p, pkg);

    StfsContainerDevice dev("stfs_sat:", p);
    REQUIRE(dev.Mount() == VfsStatus::kSuccess);
    CHECK(dev.total_allocation_units() == 0xFFFFFFFFU);
    VfsEntry* ent = dev.ResolvePath("chained.sav");
    REQUIRE(ent != nullptr);
    std::vector<std::byte> out;
    REQUIRE(ent->ReadAll(&out) == VfsStatus::kSuccess);
    REQUIRE(out.size() == 4096U + std::strlen("SAT_TAIL"));
    CHECK(std::string_view(reinterpret_cast<const char*>(out.data()), 8U) == "SAT_HEAD");
    CHECK(std::string_view(reinterpret_cast<const char*>(out.data() + 4096U), 8U) == "SAT_TAIL");
  }
}

}  // namespace xello::vfs::testing
