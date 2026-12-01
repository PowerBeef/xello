// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/runtime/emulator.h"

#include "xello/apu/audio_system.h"
#include "xello/apu/auhal_audio_system.h"
#include "xello/base/cvar.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/base/version.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/module_info.h"
#include "xello/cpu/aot/aot_cache_manager.h"
#include "xello/cpu/aot/aot_format.h"
#include "xello/cpu/aot/module_info.h"
#include "xello/cpu/hir/module_info.h"
#include "xello/cpu/ppc/module_info.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/gpu/metal4/display_link.h"
#include "xello/gpu/metal4/edram_rov.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/gpu/metal4/metalfx_presenter.h"
#include "xello/gpu/metal4/pipeline_cache.h"
#include "xello/gpu/ucode/module_info.h"
#include "xello/hid/gamepad_mapping.h"
#include "xello/hid/input_system.h"
#include "xello/hid/mac_input_system.h"
#include "xello/kernel/content_manager.h"
#include "xello/kernel/export_resolver.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/module_info.h"
#include "xello/kernel/xam.h"
#include "xello/kernel/xbdm.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xex_headers.h"
#include "xello/kernel/xex_module.h"
#include "xello/kernel/xthread.h"
#include "xello/memory/module_info.h"
#include "xello/vfs/module_info.h"
#include "xello/vfs/stfs_container_device.h"
#include "xello/vfs/virtual_file_system.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xello::runtime {

namespace {

namespace fs = std::filesystem;

[[nodiscard]] std::string ToLowerAscii(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  for (const unsigned char ch : input) {
    out.push_back(static_cast<char>(std::tolower(ch)));
  }
  return out;
}

[[nodiscard]] std::string FormatHex32(std::uint32_t value) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%08X", value);
  return {buf};
}

[[nodiscard]] bool ParseSha256Hex(std::string_view hex,
                                  std::array<std::uint8_t, 32>* out) noexcept {
  if (out == nullptr || hex.size() != 64U) {
    return false;
  }
  const auto hex_nibble = [](char ch) noexcept -> int {
    if (ch >= '0' && ch <= '9') {
      return ch - '0';
    }
    if (ch >= 'a' && ch <= 'f') {
      return 10 + (ch - 'a');
    }
    if (ch >= 'A' && ch <= 'F') {
      return 10 + (ch - 'A');
    }
    return -1;
  };
  for (std::size_t i = 0U; i < 32U; ++i) {
    const int hi = hex_nibble(hex[i * 2U]);
    const int lo = hex_nibble(hex[(i * 2U) + 1U]);
    if (hi < 0 || lo < 0) {
      return false;
    }
    const auto hi_u = static_cast<unsigned int>(hi);
    const auto lo_u = static_cast<unsigned int>(lo);
    (*out)[i] = static_cast<std::uint8_t>((hi_u << 4U) | lo_u);
  }
  return true;
}

[[nodiscard]] std::array<std::uint8_t, 32> DeriveModuleSha256(
    const kernel::XexModule& mod) noexcept {
  std::array<std::uint8_t, 32> digest{};
  if (ParseSha256Hex(mod.headers().sha256_hex, &digest)) {
    return digest;
  }
  const std::array<std::uint32_t, 5U> fallback_words = {
      mod.title_id(), mod.media_id(), mod.entry_point(), mod.base_address(), mod.mapped_size(),
  };
  return cpu::aot::ComputeSha256(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(fallback_words.data()), sizeof(fallback_words)));
}

[[nodiscard]] std::string FindPrimaryXexVfsPath(const vfs::VirtualFileSystem& vfs,
                                                const vfs::VfsDevice* device) {
  if (vfs.ResolvePath(R"(game:\default.xex)") != nullptr) {
    return R"(game:\default.xex)";
  }
  if (device == nullptr || device->root_entry() == nullptr) {
    return {};
  }
  for (const auto& child : device->root_entry()->children()) {
    if (!child->is_directory()) {
      const std::string lower = ToLowerAscii(child->name());
      if (lower.ends_with(".xex")) {
        return "game:\\" + child->name();
      }
    }
  }
  return {};
}

// Terminates, joins, cleans up guest resources, and unregisters every guest thread in a loop
// until KernelState::GetAllThreads() is empty (catching any threads spawned during teardown).
void DrainAndJoinGuestThreads(kernel::KernelState& ks, std::uint32_t exit_code) {
  while (true) {
    std::vector<kernel::ObjectRef<kernel::XThread>> batch = ks.GetAllThreads();
    if (batch.empty()) {
      break;
    }
    for (const auto& thread : batch) {
      if (thread && !thread->is_terminated()) {
        thread->Terminate(exit_code);
      }
    }
    ks.wait_coordinator().NotifyAll();
    for (const auto& thread : batch) {
      if (!thread) {
        continue;
      }
      const std::uint32_t tid = thread->thread_id();
      thread->Join();
      thread->CleanupGuestResources();
      ks.UnregisterThread(tid);
    }
  }
}

// ============================================================================
// Clean-Room VFS-Backed STFS Container Device (for XamContentLaunchImageFromFileInternal)
// ============================================================================
// Mounts an STFS (CON/LIVE/PIRS) package stored inside another VfsDevice (e.g. a retail XGD3
// compilation/XBLA disc ISO) directly via VfsFile::ReadSync with zero disk extraction/copying.

constexpr std::uint64_t k_vfs_stfs_block_size = vfs::StfsContainerDevice::kBlockSize;
constexpr std::uint32_t k_vfs_stfs_blocks_per_table = vfs::StfsContainerDevice::kBlocksPerHashTable;
constexpr std::uint32_t k_vfs_stfs_blocks_per_l1 = vfs::StfsContainerDevice::kBlocksPerL1Table;
constexpr std::uint32_t k_vfs_stfs_end_of_chain = vfs::StfsContainerDevice::kEndOfChain;
constexpr std::uint64_t k_vfs_stfs_min_header = 0x3C0ULL;
constexpr std::size_t k_vfs_stfs_hash_entry_size = 24U;
constexpr std::size_t k_vfs_stfs_file_entry_size = 64U;
constexpr std::size_t k_vfs_stfs_max_name_len = 40U;
constexpr std::uint16_t k_vfs_stfs_root_parent = 0xFFFFU;

[[nodiscard]] std::uint16_t ReadBe16(const std::uint8_t* p) noexcept {
  return static_cast<std::uint16_t>((static_cast<std::uint32_t>(p[0]) << 8U) |
                                    static_cast<std::uint32_t>(p[1]));
}

[[nodiscard]] std::uint32_t ReadBe24(const std::uint8_t* p) noexcept {
  return (static_cast<std::uint32_t>(p[0]) << 16U) | (static_cast<std::uint32_t>(p[1]) << 8U) |
         static_cast<std::uint32_t>(p[2]);
}

[[nodiscard]] std::uint32_t ReadBe32(const std::uint8_t* p) noexcept {
  return (static_cast<std::uint32_t>(p[0]) << 24U) | (static_cast<std::uint32_t>(p[1]) << 16U) |
         (static_cast<std::uint32_t>(p[2]) << 8U) | static_cast<std::uint32_t>(p[3]);
}

[[nodiscard]] std::uint16_t ReadLe16(const std::uint8_t* p) noexcept {
  return static_cast<std::uint16_t>(static_cast<std::uint32_t>(p[0]) |
                                    (static_cast<std::uint32_t>(p[1]) << 8U));
}

[[nodiscard]] std::uint32_t ReadLe24(const std::uint8_t* p) noexcept {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8U) |
         (static_cast<std::uint32_t>(p[2]) << 16U);
}

[[nodiscard]] bool IsValidStfsEntryName(std::string_view name) noexcept {
  if (name.empty() || name == "." || name == "..") {
    return false;
  }
  for (const char ch : name) {
    if (ch == '\0' || ch == '/' || ch == '\\') {
      return false;
    }
  }
  return true;
}

class VfsFileStfsDevice final : public vfs::VfsDevice {
 public:
  VfsFileStfsDevice(std::string_view mount_path, std::shared_ptr<vfs::VfsEntry> source_entry)
      : VfsDevice(mount_path), source_entry_(std::move(source_entry)) {}

  ~VfsFileStfsDevice() override = default;

  [[nodiscard]] bool IsReadOnly() const noexcept override { return true; }
  [[nodiscard]] std::string_view DeviceName() const noexcept override { return "VfsFileStfs"; }
  [[nodiscard]] std::string_view FormatName() const noexcept override {
    switch (magic_) {
      case vfs::StfsMagic::kCon:
        return "STFS (CON)";
      case vfs::StfsMagic::kLive:
        return "STFS (LIVE)";
      case vfs::StfsMagic::kPirs:
        return "STFS (PIRS)";
      case vfs::StfsMagic::kUnknown:
        return "STFS";
    }
    return "STFS";
  }

  [[nodiscard]] std::uint32_t bytes_per_sector() const noexcept override { return 4096U; }

  [[nodiscard]] std::uint32_t DataBlockToBackingBlock(std::uint32_t block) const noexcept {
    std::uint32_t base = ((block + k_vfs_stfs_blocks_per_table) / k_vfs_stfs_blocks_per_table)
                         << table_size_shift_;
    if (block >= k_vfs_stfs_blocks_per_table) {
      base += ((block + k_vfs_stfs_blocks_per_l1) / k_vfs_stfs_blocks_per_l1) << table_size_shift_;
      if (block >= k_vfs_stfs_blocks_per_l1) {
        base += (1U << table_size_shift_);
      }
    }
    return block + base;
  }

  [[nodiscard]] std::uint64_t DataBlockToFileOffset(std::uint32_t block) const noexcept {
    return aligned_header_size_ +
           (static_cast<std::uint64_t>(DataBlockToBackingBlock(block)) * k_vfs_stfs_block_size);
  }

  vfs::VfsStatus ReadRawBlockSlice(std::uint32_t data_block, std::uint32_t offset_in_block,
                                   std::span<std::byte> dest, std::size_t* out_bytes_read) const {
    if (out_bytes_read != nullptr) {
      *out_bytes_read = 0U;
    }
    if (!is_mounted() || backing_file_ == nullptr || offset_in_block >= k_vfs_stfs_block_size) {
      return vfs::VfsStatus::kNotMounted;
    }
    if (dest.empty()) {
      return vfs::VfsStatus::kSuccess;
    }
    const std::uint64_t file_offset = DataBlockToFileOffset(data_block) + offset_in_block;
    if (file_offset >= package_size_) {
      return vfs::VfsStatus::kSuccess;
    }
    const auto to_read = static_cast<std::size_t>(std::min<std::uint64_t>(
        {dest.size(), k_vfs_stfs_block_size - offset_in_block, package_size_ - file_offset}));
    std::scoped_lock lock(read_mutex_);
    return backing_file_->ReadSync(dest.subspan(0U, to_read), file_offset, out_bytes_read);
  }

  vfs::VfsStatus Mount() override {
    set_mounted(false);
    set_root_entry(nullptr);
    backing_file_.reset();
    magic_ = vfs::StfsMagic::kUnknown;
    aligned_header_size_ = 0U;
    package_size_ = 0U;
    table_size_shift_ = 0U;

    if (!source_entry_ || source_entry_->is_directory()) {
      return vfs::VfsStatus::kNotFound;
    }
    std::unique_ptr<vfs::VfsFile> file;
    const vfs::VfsStatus open_st = source_entry_->Open(vfs::VfsFileAccess::kReadOnly, &file);
    if (open_st != vfs::VfsStatus::kSuccess || !file) {
      return open_st != vfs::VfsStatus::kSuccess ? open_st : vfs::VfsStatus::kIoError;
    }
    const std::uint64_t file_size = source_entry_->size();
    if (file_size < k_vfs_stfs_min_header) {
      return vfs::VfsStatus::kInvalidFormat;
    }

    const auto read_exact = [&](std::uint64_t offset, std::span<std::byte> out) -> bool {
      std::size_t done = 0U;
      while (done < out.size()) {
        std::size_t chunk = 0U;
        if (file->ReadSync(out.subspan(done), offset + done, &chunk) != vfs::VfsStatus::kSuccess ||
            chunk == 0U) {
          return false;
        }
        done += chunk;
      }
      return true;
    };

    const std::size_t hdr_len = static_cast<std::size_t>(std::min<std::uint64_t>(file_size, 0x500));
    std::vector<std::byte> hdr(hdr_len);
    if (!read_exact(0ULL, hdr)) {
      return vfs::VfsStatus::kIoError;
    }

    const auto* raw = reinterpret_cast<const std::uint8_t*>(hdr.data());
    const std::uint32_t raw_magic = ReadBe32(raw);
    if (raw_magic == static_cast<std::uint32_t>(vfs::StfsMagic::kCon)) {
      magic_ = vfs::StfsMagic::kCon;
    } else if (raw_magic == static_cast<std::uint32_t>(vfs::StfsMagic::kLive)) {
      magic_ = vfs::StfsMagic::kLive;
    } else if (raw_magic == static_cast<std::uint32_t>(vfs::StfsMagic::kPirs)) {
      magic_ = vfs::StfsMagic::kPirs;
    } else {
      return vfs::VfsStatus::kInvalidFormat;
    }

    const std::uint32_t header_size = ReadBe32(raw + 0x340);
    const std::uint32_t metadata_version = ReadBe32(raw + 0x348);
    const std::uint32_t volume_type = ReadBe32(raw + 0x3A9);
    if (volume_type != 0U) {
      return vfs::VfsStatus::kInvalidFormat;
    }

    const std::uint8_t* vd = raw + 0x379;
    if (vd[0] != 0x24U) {
      return vfs::VfsStatus::kInvalidFormat;
    }
    const std::uint8_t block_sep = vd[2];
    const bool read_only_fmt = (block_sep & 0x01U) != 0U;
    const bool root_active_idx = (block_sep & 0x02U) != 0U;
    const std::uint16_t ft_block_count = ReadLe16(vd + 3);
    const std::uint32_t ft_block_num = ReadLe24(vd + 5);
    const std::uint32_t alloc_blocks = ReadBe32(vd + 28);
    const std::uint32_t unalloc_blocks = ReadBe32(vd + 32);

    if (header_size == 0U) {
      aligned_header_size_ = (metadata_version >= 2U) ? 0xB000ULL : 0xA000ULL;
    } else {
      aligned_header_size_ = (static_cast<std::uint64_t>(header_size) + 0xFFFULL) & ~0xFFFULL;
    }
    if (aligned_header_size_ > file_size) {
      return vfs::VfsStatus::kInvalidFormat;
    }

    table_size_shift_ = read_only_fmt ? 0U : 1U;
    package_size_ = file_size;

    std::uint32_t total_blocks = alloc_blocks + unalloc_blocks;
    if (total_blocks == 0U) {
      total_blocks =
          static_cast<std::uint32_t>((file_size - aligned_header_size_) / k_vfs_stfs_block_size);
    }
    const std::uint64_t max_data_blocks =
        (file_size - aligned_header_size_) / k_vfs_stfs_block_size;
    const std::uint32_t max_possible_blocks = static_cast<std::uint32_t>(max_data_blocks) + 1U;
    const std::uint32_t hash_levels = (total_blocks <= k_vfs_stfs_blocks_per_table) ? 1U
                                      : (total_blocks <= k_vfs_stfs_blocks_per_l1)  ? 2U
                                                                                    : 3U;

    struct HashEntry {
      std::uint8_t status = 0U;
      std::uint32_t next_block = k_vfs_stfs_end_of_chain;
    };
    std::unordered_map<std::uint32_t, std::array<std::byte, k_vfs_stfs_block_size>> hash_cache;

    const auto read_hash_at = [&](std::uint32_t backing_block, std::uint32_t sub_idx,
                                  HashEntry* out) -> bool {
      if (sub_idx >= k_vfs_stfs_blocks_per_table) {
        return false;
      }
      auto it = hash_cache.find(backing_block);
      if (it == hash_cache.end()) {
        const std::uint64_t off =
            aligned_header_size_ +
            (static_cast<std::uint64_t>(backing_block) * k_vfs_stfs_block_size);
        if (off + k_vfs_stfs_block_size > file_size) {
          return false;
        }
        std::array<std::byte, k_vfs_stfs_block_size> blk{};
        if (!read_exact(off, blk)) {
          return false;
        }
        it = hash_cache.emplace(backing_block, blk).first;
      }
      const auto* p = reinterpret_cast<const std::uint8_t*>(it->second.data()) +
                      (static_cast<std::size_t>(sub_idx) * k_vfs_stfs_hash_entry_size);
      out->status = p[20];
      out->next_block = ReadBe24(p + 21);
      return true;
    };

    const auto read_l2 = [&](std::uint32_t l1_idx, HashEntry* out) -> bool {
      if (l1_idx >= k_vfs_stfs_blocks_per_table) {
        return false;
      }
      const std::uint32_t slot = (table_size_shift_ > 0U && root_active_idx) ? 1U : 0U;
      const std::uint32_t backing = k_vfs_stfs_blocks_per_l1 + (171U << table_size_shift_) + slot;
      return read_hash_at(backing, l1_idx, out);
    };

    const auto read_l1 = [&](std::uint32_t l0_idx, HashEntry* out) -> bool {
      const std::uint32_t l1_idx = l0_idx / k_vfs_stfs_blocks_per_table;
      const std::uint32_t sub_idx = l0_idx % k_vfs_stfs_blocks_per_table;
      std::uint32_t slot = 0U;
      if (table_size_shift_ > 0U) {
        if (hash_levels == 2U) {
          slot = root_active_idx ? 1U : 0U;
        } else {
          HashEntry l2{};
          if (!read_l2(l1_idx, &l2)) {
            return false;
          }
          slot = ((l2.status & 0x40U) != 0U) ? 1U : 0U;
        }
      }
      const std::uint32_t backing =
          (l1_idx == 0U) ? (k_vfs_stfs_blocks_per_table + (1U << table_size_shift_) + slot)
                         : (DataBlockToBackingBlock(l1_idx * k_vfs_stfs_blocks_per_l1) -
                            (2U << table_size_shift_) + slot);
      return read_hash_at(backing, sub_idx, out);
    };

    const auto read_l0 = [&](std::uint32_t data_block, HashEntry* out) -> bool {
      const std::uint32_t l0_idx = data_block / k_vfs_stfs_blocks_per_table;
      const std::uint32_t sub_idx = data_block % k_vfs_stfs_blocks_per_table;
      std::uint32_t slot = 0U;
      if (table_size_shift_ > 0U) {
        if (hash_levels == 1U) {
          slot = root_active_idx ? 1U : 0U;
        } else {
          HashEntry l1{};
          if (!read_l1(l0_idx, &l1)) {
            return false;
          }
          slot = ((l1.status & 0x40U) != 0U) ? 1U : 0U;
        }
      }
      const std::uint32_t backing = DataBlockToBackingBlock(l0_idx * k_vfs_stfs_blocks_per_table) -
                                    (1U << table_size_shift_) + slot;
      return read_hash_at(backing, sub_idx, out);
    };

    std::vector<std::byte> ft_bytes;
    if (ft_block_count > 0U) {
      if (static_cast<std::uint64_t>(ft_block_count) > max_data_blocks) {
        return vfs::VfsStatus::kInvalidFormat;
      }
      ft_bytes.reserve(static_cast<std::size_t>(ft_block_count) * k_vfs_stfs_block_size);
      std::uint32_t cur = ft_block_num;
      std::unordered_set<std::uint32_t> visited;
      for (std::uint16_t b = 0U; b < ft_block_count; ++b) {
        if (cur == k_vfs_stfs_end_of_chain || cur >= max_possible_blocks) {
          break;
        }
        if (!visited.insert(cur).second) {
          return vfs::VfsStatus::kInvalidFormat;
        }
        const std::uint64_t off = DataBlockToFileOffset(cur);
        if (off + k_vfs_stfs_block_size > file_size) {
          return vfs::VfsStatus::kInvalidFormat;
        }
        const std::size_t prev = ft_bytes.size();
        ft_bytes.resize(prev + k_vfs_stfs_block_size);
        if (!read_exact(off, std::span<std::byte>(ft_bytes.data() + prev, k_vfs_stfs_block_size))) {
          return vfs::VfsStatus::kIoError;
        }
        if (b + 1U < ft_block_count) {
          HashEntry l0{};
          if (!read_l0(cur, &l0)) {
            return vfs::VfsStatus::kInvalidFormat;
          }
          cur = l0.next_block;
        }
      }
    }

    struct RawRec {
      bool valid = false;
      std::string name;
      bool is_dir = false;
      bool contiguous = false;
      std::uint32_t alloc_blocks = 0U;
      std::uint32_t start_block = 0U;
      std::uint16_t parent_idx = k_vfs_stfs_root_parent;
      std::uint32_t file_size = 0U;
      std::vector<std::uint32_t> blocks;
    };

    const std::size_t slot_count = ft_bytes.size() / k_vfs_stfs_file_entry_size;
    std::vector<RawRec> recs(slot_count);
    for (std::size_t slot = 0U; slot < slot_count; ++slot) {
      const auto* e = reinterpret_cast<const std::uint8_t*>(ft_bytes.data()) +
                      (slot * k_vfs_stfs_file_entry_size);
      const std::uint8_t flags = e[0x28];
      const auto name_len = static_cast<std::size_t>(flags & 0x3FU);
      if (name_len == 0U) {
        continue;
      }
      if (name_len > k_vfs_stfs_max_name_len) {
        return vfs::VfsStatus::kInvalidFormat;
      }
      const std::string_view name_sv(reinterpret_cast<const char*>(e), name_len);
      if (!IsValidStfsEntryName(name_sv)) {
        return vfs::VfsStatus::kInvalidFormat;
      }

      RawRec& rec = recs[slot];
      rec.valid = true;
      rec.name = std::string(name_sv);
      rec.is_dir = (flags & 0x80U) != 0U;
      rec.contiguous = (flags & 0x40U) != 0U;
      rec.alloc_blocks = ReadLe24(e + 0x29);
      rec.start_block = ReadLe24(e + 0x2F);
      rec.parent_idx = ReadBe16(e + 0x32);
      rec.file_size = ReadBe32(e + 0x34);

      if (!rec.is_dir && rec.file_size > 0U) {
        const auto needed = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(rec.file_size) + k_vfs_stfs_block_size - 1ULL) /
            k_vfs_stfs_block_size);
        const std::uint32_t count = (rec.alloc_blocks > 0U) ? rec.alloc_blocks : needed;
        if (static_cast<std::uint64_t>(count) > max_data_blocks) {
          return vfs::VfsStatus::kInvalidFormat;
        }
        rec.blocks.reserve(count);
        if (rec.contiguous) {
          for (std::uint32_t i = 0U; i < count; ++i) {
            const std::uint32_t blk = rec.start_block + i;
            if (DataBlockToFileOffset(blk) + k_vfs_stfs_block_size > file_size) {
              return vfs::VfsStatus::kInvalidFormat;
            }
            rec.blocks.push_back(blk);
          }
        } else {
          std::uint32_t cur = rec.start_block;
          std::unordered_set<std::uint32_t> visited;
          for (std::uint32_t i = 0U; i < count; ++i) {
            if (cur == k_vfs_stfs_end_of_chain || cur >= max_possible_blocks) {
              break;
            }
            if (!visited.insert(cur).second) {
              return vfs::VfsStatus::kInvalidFormat;
            }
            if (DataBlockToFileOffset(cur) + k_vfs_stfs_block_size > file_size) {
              return vfs::VfsStatus::kInvalidFormat;
            }
            rec.blocks.push_back(cur);
            if (i + 1U < count) {
              HashEntry l0{};
              if (!read_l0(cur, &l0)) {
                return vfs::VfsStatus::kInvalidFormat;
              }
              cur = l0.next_block;
            }
          }
        }
      }
    }

    std::vector<std::vector<std::size_t>> children_by_slot(slot_count);
    std::vector<std::size_t> root_children;
    for (std::size_t slot = 0U; slot < slot_count; ++slot) {
      if (!recs[slot].valid) {
        continue;
      }
      const std::uint16_t parent = recs[slot].parent_idx;
      if (parent == k_vfs_stfs_root_parent) {
        root_children.push_back(slot);
        continue;
      }
      if (parent >= slot_count || !recs[parent].valid || !recs[parent].is_dir) {
        return vfs::VfsStatus::kInvalidFormat;
      }
      std::uint16_t walk = parent;
      std::size_t hops = 0U;
      while (walk != k_vfs_stfs_root_parent) {
        if (walk == slot || ++hops > slot_count) {
          return vfs::VfsStatus::kInvalidFormat;
        }
        walk = recs[walk].parent_idx;
        if (walk != k_vfs_stfs_root_parent &&
            (walk >= slot_count || !recs[walk].valid || !recs[walk].is_dir)) {
          return vfs::VfsStatus::kInvalidFormat;
        }
      }
      children_by_slot[parent].push_back(slot);
    }

    auto root = std::make_shared<Entry>(
        this, nullptr, "", 0ULL, vfs::VfsAttributes::kDirectory | vfs::VfsAttributes::kReadOnly,
        std::vector<std::uint32_t>{});

    const auto attach = [&](auto& self, Entry* parent_entry,
                            const std::vector<std::size_t>& slots) -> void {
      for (const std::size_t slot : slots) {
        RawRec& rec = recs[slot];
        const vfs::VfsAttributes attrs =
            rec.is_dir ? (vfs::VfsAttributes::kDirectory | vfs::VfsAttributes::kReadOnly)
                       : (vfs::VfsAttributes::kNormal | vfs::VfsAttributes::kReadOnly);
        std::string child_path =
            parent_entry->path().empty() ? rec.name : (parent_entry->path() + "\\" + rec.name);
        auto child = std::make_shared<Entry>(this, parent_entry, std::move(child_path),
                                             rec.is_dir ? 0ULL : rec.file_size, attrs,
                                             std::move(rec.blocks));
        Entry* child_raw = child.get();
        parent_entry->AttachChild(std::move(child));
        if (rec.is_dir && !children_by_slot[slot].empty()) {
          self(self, child_raw, children_by_slot[slot]);
        }
      }
    };
    attach(attach, root.get(), root_children);

    backing_file_ = std::move(file);
    set_root_entry(std::move(root));
    set_mounted(true);
    return vfs::VfsStatus::kSuccess;
  }

 private:
  class File final : public vfs::VfsFile {
   public:
    File(std::shared_ptr<vfs::VfsDevice> dev_owner, const VfsFileStfsDevice* dev,
         std::shared_ptr<vfs::VfsEntry> entry_owner, vfs::VfsEntry* entry,
         const std::vector<std::uint32_t>* blocks, std::uint64_t size,
         vfs::VfsFileAccess access) noexcept
        : VfsFile(entry, std::move(entry_owner), std::move(dev_owner), access),
          dev_(dev),
          blocks_(blocks),
          size_(size) {}

    vfs::VfsStatus ReadSync(std::span<std::byte> buffer, std::uint64_t byte_offset,
                            std::size_t* out_bytes_read) override {
      if (out_bytes_read != nullptr) {
        *out_bytes_read = 0U;
      }
      if (!is_open()) {
        return vfs::VfsStatus::kClosed;
      }
      if (!vfs::HasReadAccess(access())) {
        return vfs::VfsStatus::kAccessDenied;
      }
      if (byte_offset >= size_ || buffer.empty() || blocks_ == nullptr) {
        return vfs::VfsStatus::kSuccess;
      }
      const std::uint64_t max_avail = std::min<std::uint64_t>(
          size_, static_cast<std::uint64_t>(blocks_->size()) * k_vfs_stfs_block_size);
      if (byte_offset >= max_avail) {
        return vfs::VfsStatus::kSuccess;
      }
      const std::size_t total_to_read =
          static_cast<std::size_t>(std::min<std::uint64_t>(buffer.size(), max_avail - byte_offset));
      std::size_t total_read = 0U;
      while (total_read < total_to_read) {
        const std::uint64_t cur_pos = byte_offset + total_read;
        const auto blk_idx = static_cast<std::size_t>(cur_pos / k_vfs_stfs_block_size);
        const auto in_blk = static_cast<std::uint32_t>(cur_pos % k_vfs_stfs_block_size);
        if (blk_idx >= blocks_->size()) {
          break;
        }
        const std::size_t step = std::min<std::size_t>(
            total_to_read - total_read, static_cast<std::size_t>(k_vfs_stfs_block_size - in_blk));
        std::size_t chunk_read = 0U;
        const vfs::VfsStatus st = dev_->ReadRawBlockSlice(
            (*blocks_)[blk_idx], in_blk, buffer.subspan(total_read, step), &chunk_read);
        if (st != vfs::VfsStatus::kSuccess) {
          if (out_bytes_read != nullptr) {
            *out_bytes_read = total_read;
          }
          return st;
        }
        total_read += chunk_read;
        if (chunk_read < step) {
          break;
        }
      }
      if (out_bytes_read != nullptr) {
        *out_bytes_read = total_read;
      }
      return vfs::VfsStatus::kSuccess;
    }

   private:
    const VfsFileStfsDevice* dev_ = nullptr;
    const std::vector<std::uint32_t>* blocks_ = nullptr;
    std::uint64_t size_ = 0U;
  };

  class Entry final : public vfs::VfsEntry {
   public:
    Entry(VfsFileStfsDevice* dev, vfs::VfsEntry* parent, std::string path, std::uint64_t size,
          vfs::VfsAttributes attrs, std::vector<std::uint32_t> blocks)
        : VfsEntry(dev, parent, std::move(path)), blocks_(std::move(blocks)) {
      set_attributes(attrs);
      set_size(size);
      set_allocation_size(static_cast<std::uint64_t>(blocks_.size()) * k_vfs_stfs_block_size);
    }

    vfs::VfsStatus Open(vfs::VfsFileAccess access,
                        std::unique_ptr<vfs::VfsFile>* out_file) override {
      if (out_file != nullptr) {
        out_file->reset();
      }
      if (is_directory()) {
        return vfs::VfsStatus::kIsADirectory;
      }
      if (vfs::HasWriteAccess(access)) {
        return vfs::VfsStatus::kReadOnly;
      }
      const vfs::LockedVfsDevice dev_lock = LockDevice();
      if (!dev_lock) {
        return vfs::VfsStatus::kNotMounted;
      }
      if (out_file != nullptr) {
        auto* stfs_dev = static_cast<const VfsFileStfsDevice*>(dev_lock.raw);
        *out_file = std::make_unique<File>(dev_lock.owner, stfs_dev, shared_self(), this, &blocks_,
                                           size(), access);
      }
      return vfs::VfsStatus::kSuccess;
    }

    void AttachChild(std::shared_ptr<Entry> child) { (void)AddChild(std::move(child)); }

   private:
    std::vector<std::uint32_t> blocks_;
  };

  std::shared_ptr<vfs::VfsEntry> source_entry_;
  std::unique_ptr<vfs::VfsFile> backing_file_;
  mutable std::mutex read_mutex_;
  vfs::StfsMagic magic_ = vfs::StfsMagic::kUnknown;
  std::uint64_t aligned_header_size_ = 0U;
  std::uint64_t package_size_ = 0U;
  std::uint32_t table_size_shift_ = 0U;
};

}  // namespace

class Emulator::ExclusiveLifecycleLock {
 public:
  explicit ExclusiveLifecycleLock(const Emulator& emu) : emu_(emu), lock_(emu.lifecycle_mutex_) {
    emu_.lifecycle_owner_thread_.store(std::this_thread::get_id(), std::memory_order_release);
  }
  ~ExclusiveLifecycleLock() {
    emu_.lifecycle_owner_thread_.store(std::thread::id{}, std::memory_order_release);
  }
  ExclusiveLifecycleLock(const ExclusiveLifecycleLock&) = delete;
  ExclusiveLifecycleLock& operator=(const ExclusiveLifecycleLock&) = delete;

 private:
  const Emulator& emu_;
  std::unique_lock<std::shared_mutex> lock_;
};

class Emulator::SharedLifecycleLock {
 public:
  explicit SharedLifecycleLock(const Emulator& emu) {
    if (emu.lifecycle_owner_thread_.load(std::memory_order_acquire) != std::this_thread::get_id()) {
      lock_ = std::shared_lock<std::shared_mutex>(emu.lifecycle_mutex_);
    }
  }
  ~SharedLifecycleLock() = default;
  SharedLifecycleLock(const SharedLifecycleLock&) = delete;
  SharedLifecycleLock& operator=(const SharedLifecycleLock&) = delete;

 private:
  std::shared_lock<std::shared_mutex> lock_;
};

Emulator::Emulator() noexcept : host_telemetry_(base::QueryHostTelemetry()) {}

Emulator::~Emulator() {
  try {
    Shutdown();
  } catch (...) {
    std::fputs("Emulator::~Emulator caught unexpected exception during Shutdown()\n", stderr);
  }
}

bool Emulator::Initialize(const EmulatorConfig& config) {
  ExclusiveLifecycleLock lifecycle_lock(*this);
  return InitializeLocked(config);
}

bool Emulator::InitializeLocked(const EmulatorConfig& config) {
  XELLO_SIGNPOST_SCOPE(base::LogCategory::kRuntime, "emulator_initialize");

  if (initialized_.load(std::memory_order_acquire)) {
    ShutdownLocked();
  }

  shutdown_requested_.store(false, std::memory_order_release);
  config_ = config;
  title_launched_.store(false, std::memory_order_release);
  dlc_packages_found_.store(0U, std::memory_order_release);
  resolve_calls_since_enqueue_.store(0U, std::memory_order_relaxed);
  patcher_.Clear();
  telemetry_.Reset();

  // Register Phase 8 Tier-2 AOT, Persistent Shader Archive, eDRAM/Readback, MetalFX/VRR/EDR,
  // and XAM license CVars so per-TitleID profiles can apply cleanly at launch time.
  cpu::aot::RegisterAotCVars();
  gpu::metal4::RegisterShaderCacheCVars();
  gpu::metal4::RegisterMetalFxCVars();
  gpu::metal4::RegisterEdramModeCVar();
  gpu::metal4::RegisterReadbackModeCVar();
  kernel::xam::RegisterXamLicenseMaskCVar();

  {
    const gpu::metal4::MetalFxCVarSettings fx_cvars = gpu::metal4::GetMetalFxCVarSettings();
    std::scoped_lock lock(presentation_mutex_);
    upscaler_mode_ = gpu::metal4::ParseUpscalerMode(fx_cvars.upscaler);
    frame_interpolation_enabled_ = fx_cvars.frame_interpolation;
    hdr_edr_enabled_ = fx_cvars.hdr_edr;
    target_fps_ = (fx_cvars.target_fps <= 0) ? 0U : static_cast<std::uint32_t>(fx_cvars.target_fps);
    hdr_edr_active_ = false;
    layer_attached_ = false;
    max_edr_headroom_ = gpu::metal4::QuerySystemMaxEdrHeadroom();
    attached_metal_layer_ = nullptr;
  }

  // 1. Initialize 512 MiB UMA guest memory + 4 GiB VA layout.
  memory_ = std::make_unique<memory::Memory>();
  if (!memory_->Initialize(config_.memory_config)) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator failed to initialize Memory");
    ShutdownLocked();
    return false;
  }

  // 2. Initialize VirtualFileSystem.
  vfs_ = std::make_unique<vfs::VirtualFileSystem>();

  // 3. Initialize Tier-1 ARM64 Dynamic JIT backend with active A64ExceptionHandler.
  a64_backend_ = std::make_unique<cpu::a64::A64Backend>();
  cpu::a64::A64BackendConfig a64_cfg{};
  a64_cfg.install_exception_handler = true;
  a64_cfg.run_hir_passes_if_needed = true;
  a64_cfg.use_hardware_trap_instruction = false;
  if (!a64_backend_->Initialize(memory_.get(), a64_cfg)) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator failed to initialize A64Backend");
    ShutdownLocked();
    return false;
  }

  // 3b. Initialize Tier-2 Persistent Background AOT Cache (QOS_CLASS_UTILITY Efficiency cores).
  cpu::aot::AotCacheConfig aot_cfg = cpu::aot::AotCacheConfig::FromCVars();
  if (!config_.enable_aot_cache) {
    aot_cfg.enabled = false;
  }
  if (!config_.aot_cache_dir.empty()) {
    aot_cfg.cache_dir = config_.aot_cache_dir;
  }
  if (!aot_cache_.Initialize(a64_backend_.get(), aot_cfg)) {
    XELLO_LOG_WARN(base::LogCategory::kRuntime,
                   "Emulator failed to initialize AotCacheManager; continuing with Tier-1 JIT");
  }

  a64_backend_->SetTrapHandler([](cpu::ppc::PPCContext* /*ctx*/, std::uint32_t trap_code) {
    XELLO_LOG_WARN(base::LogCategory::kKernel,
                   "Guest PPC trap instruction executed (word=0x{:08X})", trap_code);
    if (kernel::XThread* cur = kernel::XThread::GetCurrentThread(); cur != nullptr) {
      cur->Terminate(kernel::x_status_unsuccessful);
    }
  });

  // 4. Initialize GPU, Audio, and Input backends (pure abstract interfaces).
  if (config_.graphics_factory) {
    graphics_system_ = config_.graphics_factory();
  } else if (config_.gpu_backend == GpuBackendKind::kMetal4) {
    const auto caps = gpu::metal4::ProbeMetal4Capabilities();
    if (!caps.has_device) {
      XELLO_LOG_WARN(base::LogCategory::kRuntime,
                     "No Metal GPU device available in current environment; falling back to "
                     "NullGraphicsSystem");
      gpu::NullGraphicsConfig gpu_cfg{};
      gpu_cfg.enable_vblank_thread = config_.enable_vblank_thread;
      graphics_system_ = std::make_unique<gpu::NullGraphicsSystem>(gpu_cfg);
    } else {
      gpu::metal4::Metal4GraphicsConfig metal4_cfg{};
      metal4_cfg.enable_vblank_thread = config_.enable_vblank_thread;
      metal4_cfg.shader_cache_dir = config_.shader_cache_dir;
      auto& cvars = base::CVarRegistry::Instance();
      if (const auto cap_frame = cvars.Get<std::int64_t>("gpu.capture_frame");
          cap_frame.has_value() && *cap_frame >= 0) {
        metal4_cfg.capture_frame = static_cast<std::uint64_t>(*cap_frame);
      }
      if (const auto cap_out = cvars.Get<std::string>("gpu.capture_output");
          cap_out.has_value() && !cap_out->empty()) {
        metal4_cfg.capture_output_path = *cap_out;
      }
      graphics_system_ = std::make_unique<gpu::metal4::Metal4GraphicsSystem>(metal4_cfg);
    }
  } else {
    gpu::NullGraphicsConfig gpu_cfg{};
    gpu_cfg.enable_vblank_thread = config_.enable_vblank_thread;
    graphics_system_ = std::make_unique<gpu::NullGraphicsSystem>(gpu_cfg);
  }
  if (graphics_system_ == nullptr || !graphics_system_->Initialize(memory_.get())) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator failed to initialize IGraphicsSystem");
    ShutdownLocked();
    return false;
  }

  if (config_.audio_factory) {
    audio_system_ = config_.audio_factory();
  } else if (config_.audio_backend == AudioBackendKind::kAuhal) {
    (void)apu::RegisterApuCVars();
    apu::AuhalAudioConfig auhal_cfg{};
    auhal_cfg.enable_pump_thread = config_.enable_audio_pump;
    audio_system_ = std::make_unique<apu::AuhalAudioSystem>(auhal_cfg);
  } else {
    apu::NullAudioConfig audio_cfg{};
    audio_cfg.enable_pump_thread = config_.enable_audio_pump;
    audio_system_ = std::make_unique<apu::NullAudioSystem>(audio_cfg);
  }
  if (audio_system_ == nullptr || !audio_system_->Initialize(memory_.get())) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator failed to initialize IAudioSystem");
    ShutdownLocked();
    return false;
  }

  if (config_.input_factory) {
    input_system_ = config_.input_factory();
  } else if (config_.input_backend == InputBackendKind::kGameController) {
    hid::EnsureHidCVarsRegistered();
    hid::MacInputConfig mac_input_cfg{};
    input_system_ = std::make_unique<hid::MacInputSystem>(mac_input_cfg);
  } else {
    input_system_ = std::make_unique<hid::NullInputSystem>();
  }
  if (input_system_ == nullptr || !input_system_->Initialize()) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator failed to initialize IInputSystem");
    ShutdownLocked();
    return false;
  }

  // 5. Initialize KernelState (attaches HleThunkDispatcher + lazy ResolveAndCompileGuestFunction).
  kernel_state_ = std::make_unique<kernel::KernelState>();
  kernel::KernelConfig kcfg{};
  kcfg.memory = memory_.get();
  kcfg.vfs = vfs_.get();
  kcfg.a64_backend = a64_backend_.get();
  kcfg.graphics_system = graphics_system_.get();
  kcfg.audio_system = audio_system_.get();
  kcfg.input_system = input_system_.get();
  kcfg.register_default_metadata = true;
  kcfg.install_default_resolve_callback = true;
  if (!kernel_state_->Initialize(kcfg)) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator failed to initialize KernelState");
    ShutdownLocked();
    return false;
  }

  // Wrap lazy JIT resolution to feed Tier-2 AOT CFG profiling (zero lock contention on hot path).
  if (aot_cache_.IsInitialized()) {
    a64_backend_->SetResolveCallback([this](std::uint32_t guest_addr) -> void* {
      if (kernel_state_ == nullptr) {
        return nullptr;
      }
      void* host_code = kernel_state_->ResolveAndCompileGuestFunction(guest_addr);
      if (host_code != nullptr && !kernel_state_->hle_dispatcher().IsThunkAddress(guest_addr)) {
        (void)aot_cache_.RecordFunctionEntry(guest_addr);
        if ((resolve_calls_since_enqueue_.fetch_add(1U, std::memory_order_relaxed) & 15U) == 15U) {
          (void)aot_cache_.EnqueueHotFunctions(16U);
        }
      }
      return host_code;
    });
  }

  // 6. Register complete HLE export suites (xboxkrnl.exe, xam.xex, xbdm.xex).
  kernel::xboxkrnl::RegisterXboxkrnlExports(*kernel_state_);

  kernel::xam::XamConfig xam_cfg{};
  xam_cfg.content_root = config_.content_root;
  if (!config_.dlc_dir.empty()) {
    std::error_code ec;
    if (fs::is_directory(config_.dlc_dir, ec)) {
      xam_cfg.dlc_search_dirs.push_back(config_.dlc_dir);
    }
  }
  if (!config_.system_update_dir.empty()) {
    std::error_code ec;
    if (fs::is_directory(config_.system_update_dir, ec)) {
      xam_cfg.optional_system_update_dir = config_.system_update_dir;
    }
  }
  (void)kernel::xam::RegisterXamExports(*kernel_state_, xam_cfg);
  (void)kernel::xbdm::RegisterXbdmExports(*kernel_state_);

  if (const kernel::xam::XamState* xam_state = kernel::xam::FindXamState(*kernel_state_);
      xam_state != nullptr) {
    dlc_packages_found_.store(
        static_cast<std::uint32_t>(xam_state->content_manager().DiscoveredDlcCount()),
        std::memory_order_release);
  }

  // 7. Load optional load-time binary patches directory (*.patch.toml).
  if (!config_.patches_dir.empty()) {
    std::error_code ec;
    if (fs::is_directory(config_.patches_dir, ec)) {
      const PatchDirectoryLoadResult patch_load = patcher_.LoadDirectory(config_.patches_dir);
      XELLO_LOG_INFO(base::LogCategory::kRuntime, "Loaded {} patch(es) from {} file(s) in '{}'",
                     patch_load.patches_loaded, patch_load.files_loaded,
                     config_.patches_dir.string());
    }
  }

  initialized_.store(true, std::memory_order_release);
  return true;
}

bool Emulator::ResetForTitleRelaunchLocked(std::vector<std::uint8_t> preserved_launch_data) {
  XELLO_SIGNPOST_SCOPE(base::LogCategory::kRuntime, "emulator_relaunch_reset");

  // Tear down guest threads, JIT/AOT, kernel, and guest RAM while keeping VFS mounts,
  // IInputSystem, and the owning IGraphicsSystem / IAudioSystem instances alive in-place.
  if (kernel_state_ != nullptr) {
    const std::uint32_t exit_code =
        kernel_state_->IsTitleTerminationRequested() ? kernel_state_->title_exit_code() : 0U;
    kernel_state_->RequestTitleTermination(exit_code);
    kernel_state_->timer_wheel().Shutdown();
    DrainAndJoinGuestThreads(*kernel_state_, exit_code);
    kernel_state_->dpc_dispatcher().Shutdown();
    kernel::xam::StopXamTasks(*kernel_state_);
    DrainAndJoinGuestThreads(*kernel_state_, exit_code);
  }

  if (audio_system_ != nullptr) {
    audio_system_->Shutdown();
    if (kernel_state_ != nullptr) {
      kernel_state_->SetAudioSystem(nullptr);
    }
  }

  if (graphics_system_ != nullptr) {
    (void)graphics_system_->FlushShaderArchiveSync();
    graphics_system_->SetActiveTitleId(0U);
    graphics_system_->Shutdown();
    if (kernel_state_ != nullptr) {
      kernel_state_->SetGraphicsSystem(nullptr);
    }
  }

  if (kernel_state_ != nullptr) {
    kernel_state_->AttachA64Backend(nullptr, /*install_resolve_callback=*/false);
    kernel_state_->SetInputSystem(nullptr);
  }
  if (a64_backend_ != nullptr && a64_backend_->IsInitialized()) {
    a64_backend_->SetResolveCallback({});
    a64_backend_->SetExternCallHandler({});
    a64_backend_->SetTrapHandler({});
  }
  if (aot_cache_.IsInitialized()) {
    aot_cache_.Shutdown();
  }
  if (a64_backend_ != nullptr) {
    a64_backend_->Shutdown();
    a64_backend_.reset();
  }

  if (kernel_state_ != nullptr) {
    kernel::xam::ShutdownXam(*kernel_state_);
    kernel_state_->Shutdown();
    kernel::xboxkrnl::ShutdownXboxkrnlExports(*kernel_state_);
    kernel_state_.reset();
  }

  if (memory_ != nullptr) {
    memory_->Shutdown();
    memory_.reset();
  }

  resolve_calls_since_enqueue_.store(0U, std::memory_order_relaxed);
  telemetry_.Reset();

  // Re-initialize guest RAM, Tier-1 JIT, Tier-2 AOT, GPU/Audio on new UMA backing, and KernelState.
  memory_ = std::make_unique<memory::Memory>();
  if (!memory_->Initialize(config_.memory_config)) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator relaunch failed to re-init Memory");
    return false;
  }

  a64_backend_ = std::make_unique<cpu::a64::A64Backend>();
  cpu::a64::A64BackendConfig a64_cfg{};
  a64_cfg.install_exception_handler = true;
  a64_cfg.run_hir_passes_if_needed = true;
  a64_cfg.use_hardware_trap_instruction = false;
  if (!a64_backend_->Initialize(memory_.get(), a64_cfg)) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator relaunch failed to re-init A64Backend");
    return false;
  }

  cpu::aot::AotCacheConfig aot_cfg = cpu::aot::AotCacheConfig::FromCVars();
  if (!config_.enable_aot_cache) {
    aot_cfg.enabled = false;
  }
  if (!config_.aot_cache_dir.empty()) {
    aot_cfg.cache_dir = config_.aot_cache_dir;
  }
  if (!aot_cache_.Initialize(a64_backend_.get(), aot_cfg)) {
    XELLO_LOG_WARN(base::LogCategory::kRuntime,
                   "Emulator relaunch failed to re-init AotCacheManager; continuing with JIT");
  }

  a64_backend_->SetTrapHandler([](cpu::ppc::PPCContext* /*ctx*/, std::uint32_t trap_code) {
    XELLO_LOG_WARN(base::LogCategory::kKernel,
                   "Guest PPC trap instruction executed (word=0x{:08X})", trap_code);
    if (kernel::XThread* cur = kernel::XThread::GetCurrentThread(); cur != nullptr) {
      cur->Terminate(kernel::x_status_unsuccessful);
    }
  });

  if (graphics_system_ == nullptr || !graphics_system_->Initialize(memory_.get())) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime,
                    "Emulator relaunch failed to re-init IGraphicsSystem");
    return false;
  }
  void* saved_layer = nullptr;
  {
    std::scoped_lock lock(presentation_mutex_);
    saved_layer = attached_metal_layer_;
  }
  if (saved_layer != nullptr) {
    if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
        metal4 != nullptr) {
      (void)metal4->AttachPresentationLayer(saved_layer);
    }
  }

  if (audio_system_ == nullptr || !audio_system_->Initialize(memory_.get())) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime,
                    "Emulator relaunch failed to re-init IAudioSystem");
    return false;
  }

  kernel_state_ = std::make_unique<kernel::KernelState>();
  kernel::KernelConfig kcfg{};
  kcfg.memory = memory_.get();
  kcfg.vfs = vfs_.get();
  kcfg.a64_backend = a64_backend_.get();
  kcfg.graphics_system = graphics_system_.get();
  kcfg.audio_system = audio_system_.get();
  kcfg.input_system = input_system_.get();
  kcfg.register_default_metadata = true;
  kcfg.install_default_resolve_callback = true;
  if (!kernel_state_->Initialize(kcfg)) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator relaunch failed to re-init KernelState");
    return false;
  }

  if (aot_cache_.IsInitialized()) {
    a64_backend_->SetResolveCallback([this](std::uint32_t guest_addr) -> void* {
      if (kernel_state_ == nullptr) {
        return nullptr;
      }
      void* host_code = kernel_state_->ResolveAndCompileGuestFunction(guest_addr);
      if (host_code != nullptr && !kernel_state_->hle_dispatcher().IsThunkAddress(guest_addr)) {
        (void)aot_cache_.RecordFunctionEntry(guest_addr);
        if ((resolve_calls_since_enqueue_.fetch_add(1U, std::memory_order_relaxed) & 15U) == 15U) {
          (void)aot_cache_.EnqueueHotFunctions(16U);
        }
      }
      return host_code;
    });
  }

  kernel::xboxkrnl::RegisterXboxkrnlExports(*kernel_state_);
  kernel::xam::XamConfig xam_cfg{};
  xam_cfg.content_root = config_.content_root;
  if (!config_.dlc_dir.empty()) {
    std::error_code ec;
    if (fs::is_directory(config_.dlc_dir, ec)) {
      xam_cfg.dlc_search_dirs.push_back(config_.dlc_dir);
    }
  }
  if (!config_.system_update_dir.empty()) {
    std::error_code ec;
    if (fs::is_directory(config_.system_update_dir, ec)) {
      xam_cfg.optional_system_update_dir = config_.system_update_dir;
    }
  }
  (void)kernel::xam::RegisterXamExports(*kernel_state_, xam_cfg);
  (void)kernel::xbdm::RegisterXbdmExports(*kernel_state_);

  if (!preserved_launch_data.empty()) {
    kernel::xam::GetXamState(*kernel_state_).SetLaunchData(std::move(preserved_launch_data));
  }
  if (const kernel::xam::XamState* xam_state = kernel::xam::FindXamState(*kernel_state_);
      xam_state != nullptr) {
    dlc_packages_found_.store(
        static_cast<std::uint32_t>(xam_state->content_manager().DiscoveredDlcCount()),
        std::memory_order_release);
  }
  return true;
}

BootReport Emulator::ContinueTitleRelaunchLoop(BootReport report,
                                               std::chrono::steady_clock::time_point t_start,
                                               std::uint32_t total_timeout_ms) {
  constexpr std::uint32_t k_max_title_relaunches = 4U;

  for (std::uint32_t relaunch = 0U; relaunch < k_max_title_relaunches; ++relaunch) {
    if (shutdown_requested_.load(std::memory_order_acquire) || report.crashed ||
        report.stop_reason != "title_terminated") {
      break;
    }

    kernel::xam::LaunchTitleRequest launch_req{};
    std::vector<std::uint8_t> preserved_launch_data;
    {
      SharedLifecycleLock check_lock(*this);
      if (!initialized_.load(std::memory_order_acquire) || kernel_state_ == nullptr) {
        break;
      }
      if (kernel::xam::XamState* xam = kernel::xam::FindXamState(*kernel_state_); xam != nullptr) {
        launch_req = xam->GetLaunchTitleRequest();
        if (!launch_req.requested) {
          break;
        }
        preserved_launch_data = xam->GetLaunchData();
        xam->ClearLaunchTitleRequest();
      } else {
        break;
      }
    }

    std::uint32_t remaining_timeout_ms = 0U;
    if (total_timeout_ms > 0U) {
      const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now() - t_start)
                                  .count();
      if (std::cmp_greater_equal(elapsed_ms, total_timeout_ms)) {
        break;
      }
      remaining_timeout_ms =
          static_cast<std::uint32_t>(static_cast<std::int64_t>(total_timeout_ms) - elapsed_ms);
    }

    std::string next_xex_vfs_path;
    std::string next_package_format = report.package_format;
    {
      ExclusiveLifecycleLock excl_lock(*this);
      if (!initialized_.load(std::memory_order_acquire) ||
          shutdown_requested_.load(std::memory_order_acquire) || vfs_ == nullptr) {
        break;
      }

      if (launch_req.is_content_package) {
        std::shared_ptr<vfs::VfsEntry> pkg_entry = vfs_->ResolvePathShared(launch_req.mount_path);
        if (!pkg_entry || pkg_entry->is_directory()) {
          XELLO_LOG_WARN(base::LogCategory::kRuntime,
                         "Title relaunch content package '{}' not found in VFS",
                         launch_req.mount_path);
          break;
        }

        const std::string dev_mount = R"(\Device\ContentLaunch)" + std::to_string(relaunch + 1U);
        auto stfs_dev = std::make_unique<VfsFileStfsDevice>(dev_mount, std::move(pkg_entry));
        const vfs::VfsStatus mount_st = vfs_->MountDevice(std::move(stfs_dev));
        if (mount_st != vfs::VfsStatus::kSuccess) {
          XELLO_LOG_WARN(base::LogCategory::kRuntime,
                         "Failed to mount relaunch STFS package '{}' ({})", launch_req.mount_path,
                         vfs::ToString(mount_st));
          break;
        }

        const vfs::VfsDevice* mounted_dev = vfs_->FindDevice(dev_mount);
        if (mounted_dev != nullptr) {
          next_package_format = std::string(mounted_dev->FormatName());
        }
        (void)vfs_->RegisterSymbolicLink("game:", dev_mount);
        (void)vfs_->RegisterSymbolicLink("d:", dev_mount);

        std::string candidate = launch_req.target_path;
        if (!candidate.empty()) {
          if (candidate.find(':') == std::string::npos && candidate[0] != '\\' &&
              candidate[0] != '/') {
            candidate.insert(0U, "game:\\");
          }
          if (vfs_->ResolvePath(candidate) != nullptr) {
            next_xex_vfs_path = std::move(candidate);
          }
        }
        if (next_xex_vfs_path.empty()) {
          next_xex_vfs_path = FindPrimaryXexVfsPath(*vfs_, mounted_dev);
        }
      } else {
        if (launch_req.target_path.empty()) {
          // Empty target path signals clean return to dashboard.
          break;
        }
        std::string candidate = launch_req.target_path;
        if (vfs_->ResolvePath(candidate) == nullptr && candidate.find(':') == std::string::npos &&
            candidate[0] != '\\' && candidate[0] != '/') {
          candidate.insert(0U, "game:\\");
        }
        if (vfs_->ResolvePath(candidate) == nullptr) {
          break;
        }
        next_xex_vfs_path = std::move(candidate);
      }

      if (next_xex_vfs_path.empty()) {
        XELLO_LOG_WARN(
            base::LogCategory::kRuntime, "Title relaunch found no launchable XEX inside '{}'",
            launch_req.mount_path.empty() ? launch_req.target_path : launch_req.mount_path);
        break;
      }

      if (!ResetForTitleRelaunchLocked(std::move(preserved_launch_data))) {
        report.stop_reason = "relaunch_reset_failed";
        break;
      }
    }

    SharedLifecycleLock run_lock(*this);
    if (!initialized_.load(std::memory_order_acquire) ||
        shutdown_requested_.load(std::memory_order_acquire)) {
      break;
    }

    kernel::XexKeyRing key_ring;
    (void)key_ring.LoadFromDefaultLocations(config_.retail_key_hex);
    kernel::XexLoadResult load_res{};
    kernel::XexModule* next_mod = kernel_state_->module_manager().LoadModuleFromVfs(
        next_xex_vfs_path, *vfs_, key_ring, &load_res);
    if (next_mod == nullptr || !load_res.ok() || !next_mod->is_loaded()) {
      XELLO_LOG_WARN(base::LogCategory::kRuntime, "Title relaunch failed to load '{}': {} ({})",
                     next_xex_vfs_path, kernel::ToString(load_res.status), load_res.error_detail);
      report.stop_reason =
          "relaunch_xex_load_failed:" + std::string(kernel::ToString(load_res.status));
      break;
    }

    XELLO_LOG_INFO(base::LogCategory::kRuntime,
                   "Relaunched title '{}' (TitleID={:08X}, MediaID={:08X}, Entry=0x{:08X})",
                   next_xex_vfs_path, next_mod->title_id(), next_mod->media_id(),
                   next_mod->entry_point());
    report = ExecuteLoadedTitle(next_mod, report.title_path, std::move(next_package_format),
                                remaining_timeout_ms);
  }

  report.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
  return report;
}

void Emulator::Shutdown() {
  // Signal any in-flight ExecuteLoadedTitle() poll loop before acquiring the exclusive lifecycle
  // lock so concurrent Shutdown() during LaunchTitle() wakes and drains promptly without deadlock.
  shutdown_requested_.store(true, std::memory_order_release);
  ExclusiveLifecycleLock lifecycle_lock(*this);
  ShutdownLocked();
}

void Emulator::ShutdownLocked() {
  XELLO_SIGNPOST_SCOPE(base::LogCategory::kRuntime, "emulator_shutdown");

  const bool has_any_subsystem = initialized_.load(std::memory_order_acquire) ||
                                 kernel_state_ != nullptr || audio_system_ != nullptr ||
                                 graphics_system_ != nullptr || input_system_ != nullptr ||
                                 aot_cache_.IsInitialized() || a64_backend_ != nullptr ||
                                 vfs_ != nullptr || memory_ != nullptr;
  if (!has_any_subsystem) {
    return;
  }

  initialized_.store(false, std::memory_order_release);

  // Deterministic strict reverse-dependency teardown guaranteeing 0 UAFs and 0 leaked threads:
  // (1) Request title termination, stop timers, drain/join ALL guest threads (loop until
  //     GetAllThreads() is empty), and stop DPC delivery while all subsystems remain live.
  if (kernel_state_ != nullptr) {
    const std::uint32_t exit_code =
        kernel_state_->IsTitleTerminationRequested() ? kernel_state_->title_exit_code() : 0U;
    kernel_state_->RequestTitleTermination(exit_code);
    kernel_state_->timer_wheel().Shutdown();
    DrainAndJoinGuestThreads(*kernel_state_, exit_code);
    kernel_state_->dpc_dispatcher().Shutdown();
    kernel::xam::StopXamTasks(*kernel_state_);
    // Re-drain in case a final in-flight DPC/task spawned a guest thread before shutdown completed.
    DrainAndJoinGuestThreads(*kernel_state_, exit_code);
  }

  // (2) Shut down Audio and Graphics (draining AUHAL/XAudio2 pump & VBlank/DisplayLink/present
  //     callbacks) BEFORE KernelState and Memory are destroyed.
  if (audio_system_ != nullptr) {
    audio_system_->Shutdown();
    if (kernel_state_ != nullptr) {
      kernel_state_->SetAudioSystem(nullptr);
    }
    audio_system_.reset();
  }

  if (graphics_system_ != nullptr) {
    (void)graphics_system_->FlushShaderArchiveSync();
    graphics_system_->SetActiveTitleId(0U);
    graphics_system_->Shutdown();
    if (kernel_state_ != nullptr) {
      kernel_state_->SetGraphicsSystem(nullptr);
    }
    graphics_system_.reset();
  }

  // (3) Shut down Tier-2 AOT cache (joins Efficiency-core worker & flushes .xlaot) and Tier-1
  //     A64Backend before KernelState and Memory are destroyed.
  if (kernel_state_ != nullptr) {
    kernel_state_->AttachA64Backend(nullptr, /*install_resolve_callback=*/false);
  }
  if (a64_backend_ != nullptr && a64_backend_->IsInitialized()) {
    a64_backend_->SetResolveCallback({});
    a64_backend_->SetExternCallHandler({});
    a64_backend_->SetTrapHandler({});
  }
  if (aot_cache_.IsInitialized()) {
    aot_cache_.Shutdown();
  }
  if (a64_backend_ != nullptr) {
    a64_backend_->Shutdown();
    a64_backend_.reset();
  }

  // (4) Shut down Input backend before KernelState and Memory.
  if (input_system_ != nullptr) {
    input_system_->Shutdown();
    if (kernel_state_ != nullptr) {
      kernel_state_->SetInputSystem(nullptr);
    }
    input_system_.reset();
  }

  // (5) Tear down XAM -> KernelState -> xboxkrnl -> VFS -> Memory last.
  if (kernel_state_ != nullptr) {
    kernel::xam::ShutdownXam(*kernel_state_);
    kernel_state_->Shutdown();
    kernel::xboxkrnl::ShutdownXboxkrnlExports(*kernel_state_);
    kernel_state_.reset();
  }

  vfs_.reset();

  if (memory_ != nullptr) {
    memory_->Shutdown();
    memory_.reset();
  }

  {
    std::scoped_lock lock(presentation_mutex_);
    layer_attached_ = false;
    hdr_edr_active_ = false;
    attached_metal_layer_ = nullptr;
  }

  patcher_.Clear();
  dlc_packages_found_.store(0U, std::memory_order_release);
  title_launched_.store(false, std::memory_order_release);
}

void Emulator::RegisterUnresolvedImportStubs() {
  if (kernel_state_ == nullptr) {
    return;
  }

  bool added_stub = false;
  kernel::ModuleManager& mod_mgr = kernel_state_->module_manager();
  kernel::HleThunkDispatcher& disp = kernel_state_->hle_dispatcher();

  for (const auto& mod : mod_mgr.modules()) {
    for (const kernel::XexImportEntry& imp : mod->imports()) {
      if (imp.resolved && (!imp.is_variable || imp.resolved_target_addr != 0U)) {
        continue;
      }
      if (!imp.is_variable) {
        (void)disp.RegisterHandler(imp.library_name, imp.ordinal, {}, nullptr);
        added_stub = true;
      } else {
        const std::uint32_t dummy_addr = kernel_state_->AllocateKernelMemory(64U, 16U);
        if (dummy_addr != 0U) {
          (void)disp.RegisterVariable(imp.library_name, imp.ordinal,
                                      "unimpl_var_" + std::to_string(imp.ordinal), dummy_addr);
          added_stub = true;
        }
      }
    }
  }

  if (added_stub) {
    kernel::XexKeyRing key_ring;
    (void)key_ring.LoadFromDefaultLocations(config_.retail_key_hex);
    for (const auto& mod : mod_mgr.modules()) {
      (void)mod_mgr.ResolveImports(*mod, vfs_.get(), &key_ring);
    }
  }
}

void Emulator::UpdateLoadedImageKernelVariables(const kernel::XexModule& mod) {
  if (kernel_state_ == nullptr || memory_ == nullptr || !memory_->IsInitialized()) {
    return;
  }

  const kernel::ExportResolver& resolver = kernel_state_->export_resolver();
  const std::string image_name = mod.name().empty() ? std::string("default.xex") : mod.name();
  std::string device_root = std::string(vfs::kCdromDevicePath);
  if (vfs_ != nullptr) {
    const std::string resolved_game = vfs_->ResolveSymbolicLinks("game:");
    if (!resolved_game.empty() && resolved_game[0] == '\\') {
      device_root = resolved_game;
    }
  }
  const std::string full_device_path = device_root + "\\" + image_name;

  if (const kernel::ExportEntry* entry = resolver.FindExport("xboxkrnl.exe", 0x01AFU);
      entry != nullptr && entry->guest_address != 0U) {
    (void)kernel::WriteGuestString(*memory_, entry->guest_address, full_device_path, 256U);
  }
  if (const kernel::ExportEntry* entry = resolver.FindExport("xboxkrnl.exe", 0x01AEU);
      entry != nullptr && entry->guest_address != 0U) {
    (void)kernel::WriteGuestString(*memory_, entry->guest_address, image_name, 512U);
  }
}

BootReport Emulator::LaunchTitle(const std::filesystem::path& path, std::uint32_t run_timeout_ms) {
  XELLO_SIGNPOST_SCOPE(base::LogCategory::kRuntime, "emulator_launch_title");

  BootReport report{};
  report.title_path = path.string();

  bool expected_running = false;
  if (!launch_in_progress_.compare_exchange_strong(expected_running, true,
                                                   std::memory_order_acq_rel)) {
    report.stop_reason = "launch_already_in_progress";
    return report;
  }
  struct LaunchInProgressGuard {
    std::atomic<bool>& flag;
    ~LaunchInProgressGuard() { flag.store(false, std::memory_order_release); }
  } launch_guard{launch_in_progress_};

  // Lifecycle transition: acquire exclusive lock to check initialization and, if a prior title
  // ran on this Emulator instance, cleanly reinitialize all subsystems without self-deadlocking.
  {
    ExclusiveLifecycleLock excl_lock(*this);
    report.dlc_packages_found = dlc_packages_found_.load(std::memory_order_acquire);
    if (!initialized_.load(std::memory_order_acquire) ||
        shutdown_requested_.load(std::memory_order_acquire)) {
      report.stop_reason = "emulator_not_initialized";
      return report;
    }

    if (title_launched_.load(std::memory_order_acquire)) {
      const EmulatorConfig saved_cfg = config_;
      if (!InitializeLocked(saved_cfg)) {
        report.stop_reason = "reinitialize_failed";
        return report;
      }
      report.dlc_packages_found = dlc_packages_found_.load(std::memory_order_acquire);
    }
  }

  const auto launch_start = std::chrono::steady_clock::now();

  // Hold shared lifecycle lock across loading & execution so HUD/telemetry/config accessors can
  // poll concurrently while Shutdown() waits for ExecuteLoadedTitle() to exit promptly.
  {
    SharedLifecycleLock lifecycle_lock(*this);
    if (!initialized_.load(std::memory_order_acquire) ||
        shutdown_requested_.load(std::memory_order_acquire)) {
      report.stop_reason = "emulator_not_initialized";
      return report;
    }

    std::error_code ec;
    if (!fs::exists(path, ec)) {
      report.stop_reason = "path_not_found";
      return report;
    }

    kernel::XexKeyRing key_ring;
    (void)key_ring.LoadFromDefaultLocations(config_.retail_key_hex);

    kernel::XexLoadResult load_res{};
    kernel::XexModule* primary_mod = nullptr;
    std::string package_format;

    const bool is_direct_xex =
        fs::is_regular_file(path, ec) && ToLowerAscii(path.extension().string()) == ".xex";

    if (is_direct_xex) {
      package_format = "xex2";
      if (path.has_parent_path() && vfs_->ResolvePath(R"(game:\)") == nullptr) {
        (void)vfs_->AutoMountPackage(path.parent_path(), vfs::kCdromDevicePath,
                                     /*host_dir_read_only=*/true);
      }
      primary_mod =
          kernel_state_->module_manager().LoadModuleFromHostFile(path, key_ring, &load_res);
    } else {
      const vfs::AutoMountResult mount =
          vfs_->AutoMountPackage(path, vfs::kCdromDevicePath, /*host_dir_read_only=*/true);
      if (mount.status != vfs::VfsStatus::kSuccess || mount.device == nullptr) {
        report.stop_reason = "mount_failed:" + std::string(vfs::ToString(mount.status));
        return report;
      }
      package_format = mount.format_name;
      const std::string xex_vfs_path = FindPrimaryXexVfsPath(*vfs_, mount.device);
      if (xex_vfs_path.empty()) {
        report.package_format = package_format;
        report.stop_reason = "no_primary_xex_found";
        return report;
      }
      primary_mod = kernel_state_->module_manager().LoadModuleFromVfs(xex_vfs_path, *vfs_, key_ring,
                                                                      &load_res);
    }

    if (primary_mod == nullptr || !load_res.ok() || !primary_mod->is_loaded()) {
      report.package_format = package_format;
      report.stop_reason = "xex_load_failed:" + std::string(kernel::ToString(load_res.status));
      if (!load_res.error_detail.empty()) {
        report.stop_reason += " (" + load_res.error_detail + ")";
      }
      return report;
    }

    report =
        ExecuteLoadedTitle(primary_mod, path.string(), std::move(package_format), run_timeout_ms);
  }

  return ContinueTitleRelaunchLoop(std::move(report), launch_start, run_timeout_ms);
}

BootReport Emulator::LaunchXexBuffer(std::string_view module_name,
                                     std::span<const std::byte> xex_bytes,
                                     std::uint32_t run_timeout_ms) {
  XELLO_SIGNPOST_SCOPE(base::LogCategory::kRuntime, "emulator_launch_xex_buffer");

  BootReport report{};
  report.title_path = std::string(module_name);
  report.package_format = "xex2-memory";

  bool expected_running = false;
  if (!launch_in_progress_.compare_exchange_strong(expected_running, true,
                                                   std::memory_order_acq_rel)) {
    report.stop_reason = "launch_already_in_progress";
    return report;
  }
  struct LaunchInProgressGuard {
    std::atomic<bool>& flag;
    ~LaunchInProgressGuard() { flag.store(false, std::memory_order_release); }
  } launch_guard{launch_in_progress_};

  const auto launch_start = std::chrono::steady_clock::now();
  {
    SharedLifecycleLock lifecycle_lock(*this);
    report.dlc_packages_found = dlc_packages_found_.load(std::memory_order_acquire);

    if (!initialized_.load(std::memory_order_acquire) ||
        shutdown_requested_.load(std::memory_order_acquire)) {
      report.stop_reason = "emulator_not_initialized";
      return report;
    }

    kernel::XexKeyRing key_ring;
    (void)key_ring.LoadFromDefaultLocations(config_.retail_key_hex);

    kernel::XexLoadResult load_res{};
    kernel::XexModule* primary_mod = kernel_state_->module_manager().LoadModuleFromBuffer(
        module_name, xex_bytes, key_ring, &load_res);
    if (primary_mod == nullptr || !load_res.ok() || !primary_mod->is_loaded()) {
      report.stop_reason = "xex_load_failed:" + std::string(kernel::ToString(load_res.status));
      if (!load_res.error_detail.empty()) {
        report.stop_reason += " (" + load_res.error_detail + ")";
      }
      return report;
    }

    report =
        ExecuteLoadedTitle(primary_mod, std::string(module_name), "xex2-memory", run_timeout_ms);
  }

  return ContinueTitleRelaunchLoop(std::move(report), launch_start, run_timeout_ms);
}

BootReport Emulator::ExecuteLoadedTitle(kernel::XexModule* primary_module, std::string title_path,
                                        std::string package_format, std::uint32_t run_timeout_ms) {
  const auto t_start = std::chrono::steady_clock::now();
  title_launched_.store(true, std::memory_order_release);

  BootReport report{};
  report.title_path = std::move(title_path);
  report.package_format = std::move(package_format);
  report.title_id = primary_module->title_id();
  report.media_id = primary_module->media_id();
  report.entry_point = primary_module->entry_point();
  report.dlc_packages_found = dlc_packages_found_.load(std::memory_order_acquire);

  kernel_state_->set_executable_module(primary_module);
  kernel_state_->set_title_id(primary_module->title_id());
  kernel_state_->set_media_id(primary_module->media_id());
  UpdateLoadedImageKernelVariables(*primary_module);

  // 1. Resolve all imports (including dependent guest DLLs) & patch thunks/variables cleanly.
  kernel::XexKeyRing key_ring;
  (void)key_ring.LoadFromDefaultLocations(config_.retail_key_hex);
  (void)kernel_state_->module_manager().ResolveImports(*primary_module, vfs_.get(), &key_ring);

  // Count authentic implemented HLE imports vs unimplemented/unresolved before installing safe
  // unimplemented tracking thunks for any remaining unresolved imports.
  for (const auto& mod : kernel_state_->module_manager().modules()) {
    for (const kernel::XexImportEntry& imp : mod->imports()) {
      const kernel::ExportEntry* entry =
          kernel_state_->export_resolver().FindExport(imp.library_name, imp.ordinal);
      if (entry != nullptr && entry->implemented) {
        ++report.resolved_hle_imports;
      } else {
        ++report.unresolved_imports;
      }
    }
  }
  RegisterUnresolvedImportStubs();

  // 2. Load optional per-TitleID profile (profiles/<TITLE_ID>.toml) and apply matching binary
  //    patches (*.patch.toml) before entering guest code, then re-sync live subsystem settings
  //    so profile-overridden CVars (`gpu.upscaler`, `gpu.hdr_edr`, `gpu.target_fps`,
  //    `gpu.frame_interpolation`, `gpu.readback_mode`, `gpu.edram_mode`, `xam.license_mask`,
  //    `apu.mute`, `hid.rumble`) take effect immediately.
  if (!config_.profiles_dir.empty() && primary_module->title_id() != 0U) {
    const TitleProfileLoadResult prof =
        TitleProfile::LoadForTitle(config_.profiles_dir, primary_module->title_id());
    if (prof.ok) {
      (void)prof.profile.ApplyTo(base::CVarRegistry::Instance());
      SyncRuntimeCVarsToSubsystems(
          /*sync_explicit_readback=*/prof.profile.FindCVar("gpu.readback_mode") != nullptr);
      if (prof.profile.FindCVar("xam.license_mask") != nullptr && kernel_state_ != nullptr) {
        kernel::xam::GetXamState(*kernel_state_).content_manager().ResetLicenseMaskToCVar();
      }
      XELLO_LOG_INFO(base::LogCategory::kRuntime, "Applied TitleProfile '{}' ({:08X})",
                     prof.profile.title_name, primary_module->title_id());
    }
  }

  const PatchApplyResult patch_res = patcher_.ApplyPatchesForTitle(
      *memory_, primary_module->title_id(), primary_module->headers().sha256_hex);
  report.applied_patches = static_cast<std::uint32_t>(patch_res.patches_applied);

  telemetry_.Reset(primary_module->title_id(), primary_module->media_id());
  telemetry_.SetAppliedPatches(patch_res.patches_applied, patch_res.bytes_written);

  // 2b. Phase 8 Tier-2 AOT Cache (.pdata registration + single-shot MAP_JIT warm-boot load) &
  //     Persistent Metal 4.1 Shader Archive open.
  if (aot_cache_.IsInitialized()) {
    std::vector<cpu::aot::PdataFunctionRange> pdata_ranges;
    for (const auto& mod : kernel_state_->module_manager().modules()) {
      pdata_ranges.reserve(pdata_ranges.size() + mod->pdata_functions().size());
      for (const kernel::PdataFunction& fn : mod->pdata_functions()) {
        if (fn.begin_address != 0U && fn.end_address > fn.begin_address) {
          pdata_ranges.push_back(cpu::aot::PdataFunctionRange{
              .start_addr = fn.begin_address,
              .end_addr = fn.end_address,
          });
        }
      }
    }
    if (!pdata_ranges.empty()) {
      aot_cache_.RegisterPdataFunctions(pdata_ranges);
    }

    const std::array<std::uint8_t, 32> xex_sha256 = DeriveModuleSha256(*primary_module);
    const cpu::aot::AotLoadResult warm_res = aot_cache_.TryLoadWarmCache(xex_sha256);
    report.aot_warm_cache_loaded = warm_res.ok;
    report.aot_warm_loaded_functions = warm_res.loaded_function_count;
    report.aot_warm_load_ms = warm_res.warm_load_ms;
  }

  if (graphics_system_ != nullptr && primary_module->title_id() != 0U) {
    graphics_system_->SetActiveTitleId(primary_module->title_id());
  }
  auto* metal4_gfx = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
  if (metal4_gfx != nullptr && primary_module->title_id() != 0U) {
    (void)metal4_gfx->OpenTitleShaderArchive(primary_module->title_id(), config_.shader_cache_dir);
    if (const gpu::metal4::PipelineCache* pcache = metal4_gfx->pipeline_cache();
        pcache != nullptr) {
      const gpu::metal4::PipelineCacheStats pstats = pcache->Stats();
      report.shader_archive_loaded = pstats.archive_loaded;
      report.shader_archive_load_ms = pstats.archive_load_ms;
    }
  }

  if (primary_module->entry_point() == 0U) {
    report.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start)
            .count();
    report.stop_reason = "no_entry_point";
    return report;
  }

  if (aot_cache_.IsInitialized()) {
    (void)aot_cache_.RecordFunctionEntry(primary_module->entry_point());
  }

  // Snapshot pre-launch compiled function count (excludes pre-compiled HLE stubs).
  const std::uint64_t pre_launch_compiled = a64_backend_->stats().functions_compiled;

  // 3. Spawn primary guest XThread at entry_point on Xenon hardware thread 0.
  kernel::XThreadCreateParams main_params{};
  main_params.stack_size = (primary_module->headers().default_stack_size != 0U)
                               ? primary_module->headers().default_stack_size
                               : kernel::default_thread_stack_size;
  main_params.creation_flags = 0U;
  main_params.start_address = primary_module->entry_point();
  main_params.start_param = 0U;
  main_params.hardware_thread = 0U;
  main_params.name = "xello-main";

  auto main_thread =
      kernel::MakeObject<kernel::XThread>(kernel_state_.get(), std::move(main_params));
  if (!main_thread->Create(/*register_in_kernel=*/true)) {
    report.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start)
            .count();
    report.stop_reason = "main_thread_create_failed";
    return report;
  }

  // 4. Wait until clean title termination, main+worker exit, guarded guest fault, or timeout.
  const auto run_start = std::chrono::steady_clock::now();
  const bool has_timeout = (run_timeout_ms > 0U);
  const auto deadline = run_start + std::chrono::milliseconds(run_timeout_ms);
  std::uint32_t observed_peak_threads = 1U;

  while (true) {
    const auto active = static_cast<std::uint32_t>(kernel_state_->ActiveThreadCount());
    observed_peak_threads = std::max(observed_peak_threads, active);
    telemetry_.SetGuestThreadsActive(active);

    if (shutdown_requested_.load(std::memory_order_acquire)) {
      report.stop_reason = "shutdown_requested";
      kernel_state_->RequestTitleTermination(0U);
      break;
    }

    // Check fatal guest faults on EVERY poll tick so a worker-thread fault aborts promptly
    // instead of spinning until run_timeout_ms expires.
    if (kernel_state_->has_guest_fault()) {
      report.stop_reason = "guest_fault";
      kernel_state_->RequestTitleTermination(kernel::x_status_unsuccessful);
      break;
    }

    if (kernel_state_->IsTitleTerminationRequested()) {
      report.stop_reason = "title_terminated";
      break;
    }

    if (main_thread->is_terminated() && active == 0U) {
      report.stop_reason = "main_thread_exit";
      break;
    }

    if (has_timeout && std::chrono::steady_clock::now() >= deadline) {
      report.stop_reason = "timeout";
      kernel_state_->RequestTitleTermination(0U);
      break;
    }

    std::chrono::nanoseconds slice = std::chrono::milliseconds(5);
    if (has_timeout) {
      const auto remaining = deadline - std::chrono::steady_clock::now();
      if (remaining <= std::chrono::nanoseconds::zero()) {
        continue;
      }
      slice = std::min<std::chrono::nanoseconds>(slice, remaining);
    }
    if (!main_thread->is_terminated()) {
      (void)main_thread->Wait(static_cast<std::uint64_t>(slice.count()), /*alertable=*/false);
    } else {
      std::this_thread::sleep_for(
          std::min<std::chrono::nanoseconds>(slice, std::chrono::milliseconds(1)));
    }
  }

  // 5. Deterministically stop & join all guest threads in a loop until GetAllThreads() is empty
  //    before snapshotting final telemetry.
  const std::uint32_t final_exit_code = kernel_state_->IsTitleTerminationRequested()
                                            ? kernel_state_->title_exit_code()
                                            : main_thread->exit_code();

  if (kernel_state_->ActiveThreadCount() > 0U || !kernel_state_->GetAllThreads().empty()) {
    kernel_state_->RequestTitleTermination(final_exit_code);
  }

  DrainAndJoinGuestThreads(*kernel_state_, final_exit_code);
  main_thread->Join();
  main_thread->CleanupGuestResources();
  main_thread.Reset();

  if (aot_cache_.IsInitialized()) {
    (void)aot_cache_.EnqueueHotFunctions(32U);
  }
  if (metal4_gfx != nullptr) {
    (void)metal4_gfx->FlushTitleShaderArchiveAsync();
  }

  // 6. Populate BootReport & TelemetryCollector.
  const auto t_end = std::chrono::steady_clock::now();
  report.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
  report.exit_code = final_exit_code;

  const std::uint64_t post_launch_compiled = a64_backend_->stats().functions_compiled;
  report.compiled_functions = (post_launch_compiled >= pre_launch_compiled)
                                  ? (post_launch_compiled - pre_launch_compiled)
                                  : post_launch_compiled;
  report.hle_calls_total = kernel_state_->hle_dispatcher().TotalDispatchedCalls();
  report.swaps = graphics_system_->swap_count();
  report.vblanks = graphics_system_->vblank_count();
  report.audio_frames = audio_system_->frames_submitted();

  report.threads_created =
      std::max<std::uint32_t>(kernel_state_->total_threads_created(),
                              static_cast<std::uint32_t>(kernel_state_->RegisteredThreadCount()));
  report.max_concurrent_threads =
      std::max<std::uint32_t>(observed_peak_threads, kernel_state_->max_concurrent_threads());

  const std::vector<kernel::UnimplementedOrdinalHit> raw_unimpl =
      kernel_state_->hle_dispatcher().UnimplementedOrdinals();
  report.unimplemented_ordinals.reserve(raw_unimpl.size());
  for (const kernel::UnimplementedOrdinalHit& hit : raw_unimpl) {
    report.unimplemented_ordinals.push_back(UnimplementedOrdinalStat{
        .library = hit.library,
        .ordinal = hit.ordinal,
        .name = hit.name,
        .hit_count = hit.hit_count,
    });
  }
  // Sort unimplemented ordinals by frequency descending (tie-break by library, then ordinal).
  std::ranges::sort(report.unimplemented_ordinals,
                    [](const UnimplementedOrdinalStat& a, const UnimplementedOrdinalStat& b) {
                      if (a.hit_count != b.hit_count) {
                        return a.hit_count > b.hit_count;
                      }
                      if (a.library != b.library) {
                        return a.library < b.library;
                      }
                      return a.ordinal < b.ordinal;
                    });

  if (kernel_state_->has_guest_fault()) {
    const kernel::GuestFaultSummary fault = kernel_state_->guest_fault();
    report.crashed = true;
    const auto sym = a64_backend_->symbol_table().LookupHostPc(fault.host_pc);
    report.stop_reason = "guest_fault(sig=" + std::to_string(fault.signal_number) +
                         ",guest=" + FormatHex32(fault.guest_addr) +
                         ",tid=" + std::to_string(fault.thread_id);
    if (sym.has_value()) {
      report.stop_reason += ",fn=" + FormatHex32(sym->guest_addr);
    }
    report.stop_reason.push_back(')');
  }

  telemetry_.SetGuestThreadsActive(0U);
  telemetry_.SetCompiledFunctions(report.compiled_functions);
  telemetry_.SetSwapCount(report.swaps);
  telemetry_.SetVBlankCount(report.vblanks);
  telemetry_.SetAudioFrames(report.audio_frames);
  telemetry_.SetUnimplementedOrdinals(report.unimplemented_ordinals.size());

  report.ok = true;
  return report;
}

xello::memory::Memory* Emulator::memory() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  return memory_.get();
}

xello::vfs::VirtualFileSystem* Emulator::vfs() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  return vfs_.get();
}

xello::cpu::a64::A64Backend* Emulator::a64_backend() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  return a64_backend_.get();
}

xello::kernel::KernelState* Emulator::kernel_state() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  return kernel_state_.get();
}

xello::gpu::IGraphicsSystem* Emulator::graphics_system() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  return graphics_system_.get();
}

xello::apu::IAudioSystem* Emulator::audio_system() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  return audio_system_.get();
}

xello::hid::IInputSystem* Emulator::input_system() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  return input_system_.get();
}

std::size_t Emulator::InvalidateGuestCodeRange(std::uint32_t guest_addr, std::uint32_t size) {
  if (size == 0U) {
    return 0U;
  }
  SharedLifecycleLock lifecycle_lock(*this);
  std::size_t invalidated = 0U;
  if (aot_cache_.IsInitialized()) {
    invalidated += aot_cache_.InvalidateGuestRange(guest_addr, size);
  }
  if (a64_backend_ != nullptr && a64_backend_->IsInitialized()) {
    invalidated += a64_backend_->InvalidateGuestRange(guest_addr, size);
  }
  return invalidated;
}

void Emulator::SyncRuntimeCVarsToSubsystems(bool sync_explicit_readback) {
  auto& cvars = base::CVarRegistry::Instance();
  const gpu::metal4::MetalFxCVarSettings fx_cvars = gpu::metal4::GetMetalFxCVarSettings();
  const gpu::metal4::UpscalerMode upscaler = gpu::metal4::ParseUpscalerMode(fx_cvars.upscaler);
  const bool frame_interp = fx_cvars.frame_interpolation;
  const bool hdr_edr = fx_cvars.hdr_edr;
  const std::uint32_t target_fps =
      (fx_cvars.target_fps <= 0) ? 0U : static_cast<std::uint32_t>(fx_cvars.target_fps);

  void* attached_layer = nullptr;
  {
    std::scoped_lock lock(presentation_mutex_);
    upscaler_mode_ = upscaler;
    frame_interpolation_enabled_ = frame_interp;
    hdr_edr_enabled_ = hdr_edr;
    target_fps_ = target_fps;
    attached_layer = attached_metal_layer_;
  }

  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    metal4->SetUpscalerMode(upscaler);
    metal4->SetFrameInterpolationEnabled(frame_interp);
    metal4->SetHdrEdrEnabled(hdr_edr);
    metal4->SetTargetFps(target_fps);
    if (sync_explicit_readback) {
      if (const auto rb = cvars.Get<std::string>("gpu.readback_mode"); rb.has_value()) {
        metal4->SetReadbackMode(gpu::metal4::ParseReadbackMode(*rb));
      }
    }
  } else {
    gpu::metal4::DisplayLayerConfig cfg{};
    cfg.request_hdr_edr = hdr_edr;
    cfg.display_max_edr_headroom = gpu::metal4::QuerySystemMaxEdrHeadroom();
    const gpu::metal4::ResolvedDisplayLayerConfig resolved =
        (attached_layer != nullptr)
            ? gpu::metal4::ConfigureMetalLayerForPresentation(attached_layer, nullptr, cfg)
            : gpu::metal4::ResolveDisplayLayerConfig(cfg);
    std::scoped_lock lock(presentation_mutex_);
    hdr_edr_active_ = resolved.edr_active;
    max_edr_headroom_ = resolved.effective_max_edr_headroom;
  }

  if (audio_system_ != nullptr) {
    if (const auto muted = cvars.Get<bool>("apu.mute"); muted.has_value()) {
      audio_system_->SetMuted(*muted);
    }
  }

  if (auto* mac_hid = dynamic_cast<hid::MacInputSystem*>(input_system_.get()); mac_hid != nullptr) {
    if (const auto rumble = cvars.Get<bool>("hid.rumble"); rumble.has_value()) {
      mac_hid->SetRumbleEnabled(*rumble);
    }
  }
}

void Emulator::SetUpscalerMode(gpu::metal4::UpscalerMode mode) {
  SharedLifecycleLock lifecycle_lock(*this);
  {
    std::scoped_lock lock(presentation_mutex_);
    upscaler_mode_ = mode;
  }
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    metal4->SetUpscalerMode(mode);
  }
}

gpu::metal4::UpscalerMode Emulator::GetUpscalerMode() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  if (const auto* metal4 =
          dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    return metal4->GetUpscalerMode();
  }
  std::scoped_lock lock(presentation_mutex_);
  return upscaler_mode_;
}

void Emulator::SetFrameInterpolationEnabled(bool enabled) {
  SharedLifecycleLock lifecycle_lock(*this);
  {
    std::scoped_lock lock(presentation_mutex_);
    frame_interpolation_enabled_ = enabled;
  }
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    metal4->SetFrameInterpolationEnabled(enabled);
  }
}

bool Emulator::IsFrameInterpolationEnabled() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  if (const auto* metal4 =
          dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    return metal4->IsFrameInterpolationEnabled();
  }
  std::scoped_lock lock(presentation_mutex_);
  return frame_interpolation_enabled_;
}

void Emulator::SetHdrEdrEnabled(bool enabled) {
  SharedLifecycleLock lifecycle_lock(*this);
  void* attached_layer = nullptr;
  {
    std::scoped_lock lock(presentation_mutex_);
    hdr_edr_enabled_ = enabled;
    attached_layer = attached_metal_layer_;
  }
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    metal4->SetHdrEdrEnabled(enabled);
    return;
  }
  gpu::metal4::DisplayLayerConfig cfg{};
  cfg.request_hdr_edr = enabled;
  cfg.display_max_edr_headroom = gpu::metal4::QuerySystemMaxEdrHeadroom();
  const gpu::metal4::ResolvedDisplayLayerConfig resolved =
      (attached_layer != nullptr)
          ? gpu::metal4::ConfigureMetalLayerForPresentation(attached_layer, nullptr, cfg)
          : gpu::metal4::ResolveDisplayLayerConfig(cfg);
  std::scoped_lock lock(presentation_mutex_);
  hdr_edr_active_ = resolved.edr_active;
  max_edr_headroom_ = resolved.effective_max_edr_headroom;
}

bool Emulator::IsHdrEdrEnabled() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  if (const auto* metal4 =
          dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    return metal4->IsHdrEdrEnabled();
  }
  std::scoped_lock lock(presentation_mutex_);
  return hdr_edr_enabled_;
}

void Emulator::SetTargetFps(std::uint32_t target_fps) {
  SharedLifecycleLock lifecycle_lock(*this);
  {
    std::scoped_lock lock(presentation_mutex_);
    target_fps_ = target_fps;
  }
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    metal4->SetTargetFps(target_fps);
  }
}

std::uint32_t Emulator::GetTargetFps() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  if (const auto* metal4 =
          dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    return metal4->GetTargetFps();
  }
  std::scoped_lock lock(presentation_mutex_);
  return target_fps_;
}

bool Emulator::AttachPresentationLayer(void* ca_metal_layer) {
  SharedLifecycleLock lifecycle_lock(*this);
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    const bool ok = metal4->AttachPresentationLayer(ca_metal_layer);
    std::scoped_lock lock(presentation_mutex_);
    attached_metal_layer_ = (ok && ca_metal_layer != nullptr) ? ca_metal_layer : nullptr;
    layer_attached_ = metal4->HasAttachedPresentationLayer();
    return ok;
  }

  gpu::metal4::DisplayLayerConfig cfg{};
  {
    std::scoped_lock lock(presentation_mutex_);
    cfg.request_hdr_edr = hdr_edr_enabled_;
  }
  cfg.display_max_edr_headroom = gpu::metal4::QuerySystemMaxEdrHeadroom();
  const gpu::metal4::ResolvedDisplayLayerConfig resolved =
      gpu::metal4::ConfigureMetalLayerForPresentation(ca_metal_layer, nullptr, cfg);
  {
    std::scoped_lock lock(presentation_mutex_);
    attached_metal_layer_ = ca_metal_layer;
    layer_attached_ = (ca_metal_layer != nullptr);
    hdr_edr_active_ = resolved.edr_active;
    max_edr_headroom_ = resolved.effective_max_edr_headroom;
  }
  return true;
}

void Emulator::DetachPresentationLayer() {
  SharedLifecycleLock lifecycle_lock(*this);
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    metal4->DetachPresentationLayer();
  }
  std::scoped_lock lock(presentation_mutex_);
  attached_metal_layer_ = nullptr;
  layer_attached_ = false;
  hdr_edr_active_ = false;
}

bool Emulator::HasAttachedPresentationLayer() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  if (const auto* metal4 =
          dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    return metal4->HasAttachedPresentationLayer();
  }
  std::scoped_lock lock(presentation_mutex_);
  return layer_attached_;
}

TelemetrySnapshot Emulator::CaptureTelemetry() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  TelemetrySnapshot snap =
      telemetry_.Capture(graphics_system_.get(), audio_system_.get(), input_system_.get(),
                         aot_cache_.IsInitialized() ? &aot_cache_ : nullptr);
  if (dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get()) == nullptr) {
    std::scoped_lock lock(presentation_mutex_);
    snap.upscaler_mode = static_cast<std::uint8_t>(upscaler_mode_);
    snap.frame_interpolation_enabled = frame_interpolation_enabled_;
    snap.hdr_edr_enabled = hdr_edr_enabled_;
    snap.hdr_edr_active = hdr_edr_active_;
    snap.layer_attached = layer_attached_;
    snap.target_fps = target_fps_;
    snap.max_edr_headroom = max_edr_headroom_;
    snap.shader_archive_enabled = gpu::metal4::IsShaderCacheEnabled();
  }
  return snap;
}

std::span<const std::string_view> Emulator::LinkedModules() noexcept {
  static const std::array<std::string_view, 14> modules = {
      base::ModuleName(),        memory::ModuleName(),   cpu::hir::ModuleName(),
      cpu::ppc::ModuleName(),    cpu::a64::ModuleName(), cpu::aot::ModuleName(),
      vfs::ModuleName(),         gpu::ModuleName(),      gpu::ucode::ModuleName(),
      gpu::metal4::ModuleName(), apu::ModuleName(),      hid::ModuleName(),
      kernel::ModuleName(),      ModuleName(),
  };
  return modules;
}

std::size_t Emulator::LinkedModuleCount() noexcept {
  return LinkedModules().size();
}

std::string_view ModuleName() noexcept {
  return "xello-runtime";
}

}  // namespace xello::runtime
