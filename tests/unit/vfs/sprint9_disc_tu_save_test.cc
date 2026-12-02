// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/endian.h"
#include "xello/kernel/content_manager.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xam.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xfile.h"
#include "xello/kernel/xnotify_listener.h"
#include "xello/memory/memory.h"
#include "xello/vfs/disc_image_device.h"
#include "xello/vfs/host_path_device.h"
#include "xello/vfs/overlay_device.h"
#include "xello/vfs/stfs_container_device.h"
#include "xello/vfs/virtual_file_system.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace xello::vfs::testing {

namespace {

using namespace xello::kernel;
using namespace xello::kernel::xam;
using namespace xello::kernel::xboxkrnl;

constexpr std::uint32_t k_file_share_read = 0x00000001U;

class ScopedTempDir {
 public:
  ScopedTempDir() {
    static std::atomic<std::uint64_t> counter{0U};
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::string name = "xello_s9_vfs_" + std::to_string(static_cast<long long>(::getpid())) +
                             "_" + std::to_string(now) + "_" +
                             std::to_string(counter.fetch_add(1U, std::memory_order_relaxed));
    path_ = std::filesystem::path("/tmp") / name;
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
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

[[nodiscard]] std::string BytesToString(std::span<const std::byte> bytes) {
  return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

[[nodiscard]] std::span<const std::byte> StringToBytes(std::string_view text) {
  return {reinterpret_cast<const std::byte*>(text.data()), text.size()};
}

void WriteHostBytes(const std::filesystem::path& p, std::span<const std::byte> data) {
  std::filesystem::create_directories(p.parent_path());
  std::ofstream os(p, std::ios::binary | std::ios::trunc);
  REQUIRE(os.is_open());
  if (!data.empty()) {
    os.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
  }
  REQUIRE(os.good());
}

void WriteHostText(const std::filesystem::path& p, std::string_view text) {
  WriteHostBytes(p, StringToBytes(text));
}

void WriteLE16(std::uint8_t* p, std::uint16_t v) noexcept {
  const std::uint32_t uv = v;
  p[0] = static_cast<std::uint8_t>(uv & 0xFFU);
  p[1] = static_cast<std::uint8_t>((uv >> 8U) & 0xFFU);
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
  WriteLE32(p + 4U, static_cast<std::uint32_t>((v >> 32U) & 0xFFFFFFFFULL));
}

void WriteBE16(std::uint8_t* p, std::uint16_t v) noexcept {
  base::StoreBigEndian<std::uint16_t>(p, v);
}

void WriteBE24(std::uint8_t* p, std::uint32_t v) noexcept {
  p[0] = static_cast<std::uint8_t>((v >> 16U) & 0xFFU);
  p[1] = static_cast<std::uint8_t>((v >> 8U) & 0xFFU);
  p[2] = static_cast<std::uint8_t>(v & 0xFFU);
}

void WriteBE32(std::uint8_t* p, std::uint32_t v) noexcept {
  base::StoreBigEndian<std::uint32_t>(p, v);
}

void WriteBE64(std::uint8_t* p, std::uint64_t v) noexcept {
  base::StoreBigEndian<std::uint64_t>(p, v);
}

void PwriteExact(int fd, std::uint64_t offset, const void* src, std::size_t len) {
  const auto* bytes = static_cast<const std::uint8_t*>(src);
  std::size_t done = 0U;
  while (done < len) {
    const ssize_t n = ::pwrite(fd, bytes + done, len - done, static_cast<off_t>(offset + done));
    REQUIRE(n > 0);
    done += static_cast<std::size_t>(n);
  }
}

std::uint32_t AppendGdfxNode(std::vector<std::uint8_t>& table, std::uint16_t left_dwords,
                             std::uint16_t right_dwords, std::uint32_t sector, std::uint32_t length,
                             std::uint8_t attr, std::string_view name) {
  while ((table.size() % 4U) != 0U) {
    table.push_back(0xFFU);
  }
  const auto off = static_cast<std::uint32_t>(table.size());
  table.resize(off + 14U + name.size(), 0U);
  WriteLE16(&table[off + 0U], left_dwords);
  WriteLE16(&table[off + 2U], right_dwords);
  WriteLE32(&table[off + 4U], sector);
  WriteLE32(&table[off + 8U], length);
  table[off + 12U] = attr;
  table[off + 13U] = static_cast<std::uint8_t>(name.size());
  std::memcpy(&table[off + 14U], name.data(), name.size());
  while ((table.size() % 4U) != 0U) {
    table.push_back(0xFFU);
  }
  return off;
}

// Writes a clean synthetic GDFX XISO image containing:
//   - \disc_marker.bin
//   - \base_only.bin
//   - \patched_asset.bin
//   - \assets\shared.map
void WriteSyntheticDiscIso(const std::filesystem::path& iso_path, std::string_view marker_payload,
                           std::string_view base_only_payload, std::string_view base_asset_payload,
                           std::string_view sub_map_payload) {
  constexpr std::uint64_t k_sector = 2048ULL;
  const int fd = ::open(iso_path.c_str(), O_CREAT | O_TRUNC | O_RDWR | O_CLOEXEC, 0644);
  REQUIRE(fd >= 0);

  // Root B-tree:
  //   0: "disc_marker.bin" (left -> "assets", right -> "patched_asset.bin")
  //   1: "assets" (directory -> sector 34, right -> "base_only.bin")
  //   2: "base_only.bin" (sector 36)
  //   3: "patched_asset.bin" (sector 37)
  std::vector<std::uint8_t> root_dir;
  const std::uint32_t n0 =
      AppendGdfxNode(root_dir, 0U, 0U, 35U, static_cast<std::uint32_t>(marker_payload.size()),
                     0x80U, "disc_marker.bin");
  const std::uint32_t n1 = AppendGdfxNode(root_dir, 0U, 0U, 34U, 2048U, 0x10U, "assets");
  const std::uint32_t n2 =
      AppendGdfxNode(root_dir, 0U, 0U, 36U, static_cast<std::uint32_t>(base_only_payload.size()),
                     0x80U, "base_only.bin");
  const std::uint32_t n3 =
      AppendGdfxNode(root_dir, 0U, 0U, 37U, static_cast<std::uint32_t>(base_asset_payload.size()),
                     0x80U, "patched_asset.bin");
  WriteLE16(&root_dir[n0 + 0U], static_cast<std::uint16_t>(n1 / 4U));
  WriteLE16(&root_dir[n0 + 2U], static_cast<std::uint16_t>(n3 / 4U));
  WriteLE16(&root_dir[n1 + 2U], static_cast<std::uint16_t>(n2 / 4U));
  root_dir.resize(k_sector, 0xFFU);

  std::vector<std::uint8_t> assets_dir;
  (void)AppendGdfxNode(assets_dir, 0U, 0U, 38U, static_cast<std::uint32_t>(sub_map_payload.size()),
                       0x80U, "shared.map");
  assets_dir.resize(k_sector, 0xFFU);

  std::array<std::uint8_t, k_sector> vd{};
  constexpr std::string_view k_magic = "MICROSOFT*XBOX*MEDIA";
  std::memcpy(vd.data(), k_magic.data(), k_magic.size());
  WriteLE32(vd.data() + 20U, 33U);
  WriteLE32(vd.data() + 24U, static_cast<std::uint32_t>(root_dir.size()));
  WriteLE64(vd.data() + 28U, 130000000000000000ULL);
  std::memcpy(vd.data() + (k_sector - k_magic.size()), k_magic.data(), k_magic.size());

  REQUIRE(::ftruncate(fd, static_cast<off_t>(42ULL * k_sector)) == 0);
  PwriteExact(fd, 32ULL * k_sector, vd.data(), vd.size());
  PwriteExact(fd, 33ULL * k_sector, root_dir.data(), root_dir.size());
  PwriteExact(fd, 34ULL * k_sector, assets_dir.data(), assets_dir.size());
  PwriteExact(fd, 35ULL * k_sector, marker_payload.data(), marker_payload.size());
  PwriteExact(fd, 36ULL * k_sector, base_only_payload.data(), base_only_payload.size());
  PwriteExact(fd, 37ULL * k_sector, base_asset_payload.data(), base_asset_payload.size());
  PwriteExact(fd, 38ULL * k_sector, sub_map_payload.data(), sub_map_payload.size());
  ::close(fd);
}

struct StfsTuFileSpec {
  std::string name;
  std::string payload;
  std::uint16_t parent_dir_slot = 0xFFFFU;
  bool is_dir = false;
};

// Writes a read-only STFS Title Update (CON/LIVE/PIRS) package with configurable `version` and
// multiple root/subdirectory entries.
void WriteSyntheticTitleUpdateStfs(const std::filesystem::path& out_path, StfsMagic magic,
                                   std::uint32_t title_id, std::uint32_t content_type,
                                   std::uint32_t version, std::string_view display_name,
                                   const std::vector<StfsTuFileSpec>& entries) {
  constexpr std::uint64_t k_block = 4096ULL;
  constexpr std::uint32_t k_header_size = 0xAD0EU;
  constexpr std::uint64_t k_aligned_hdr = 0xB000ULL;

  // Data block 0 holds the file table (up to 64 entries); each file gets 1 data block (<= 4096 B).
  std::uint32_t file_blocks = 0U;
  for (const StfsTuFileSpec& e : entries) {
    if (!e.is_dir) {
      ++file_blocks;
    }
  }
  const std::uint32_t total_data_blocks = 1U + file_blocks;
  // Backing layout (read-only shift=0, < 170 blocks):
  //   backing 0: L0 hash table
  //   backing 1 + b: data block b
  const std::uint64_t total_bytes =
      k_aligned_hdr + (static_cast<std::uint64_t>(1U + total_data_blocks) * k_block);
  std::vector<std::uint8_t> image(static_cast<std::size_t>(total_bytes), 0U);

  WriteBE32(&image[0x000U], static_cast<std::uint32_t>(magic));
  WriteBE32(&image[0x340U], k_header_size);
  WriteBE32(&image[0x344U], content_type);
  WriteBE32(&image[0x348U], 2U);
  WriteBE64(&image[0x34CU], static_cast<std::uint64_t>(1U + total_data_blocks) * k_block);
  WriteBE32(&image[0x358U], version);
  WriteBE32(&image[0x360U], title_id);
  WriteBE32(&image[0x3A9U], 0U);

  std::uint8_t* vd = &image[0x379U];
  vd[0U] = 0x24U;
  vd[2U] = 0x01U;  // read-only STFS format
  WriteLE16(vd + 3U, 1U);
  WriteLE24(vd + 5U, 0U);
  WriteBE32(vd + 28U, total_data_blocks);

  for (std::size_t i = 0U; i < display_name.size() && i < 63U; ++i) {
    WriteBE16(&image[0x411U + (i * 2U)], static_cast<std::uint16_t>(display_name[i]));
  }

  for (std::uint32_t b = 0U; b < total_data_blocks; ++b) {
    image[k_aligned_hdr + (b * 24U) + 20U] = 0x80U;
    WriteBE24(&image[k_aligned_hdr + (b * 24U) + 21U], StfsContainerDevice::kEndOfChain);
  }

  const std::uint64_t ft_off = k_aligned_hdr + k_block;
  std::uint32_t next_data_block = 1U;
  for (std::size_t slot = 0U; slot < entries.size(); ++slot) {
    const StfsTuFileSpec& spec = entries[slot];
    std::uint8_t* ft = &image[ft_off + (slot * 64ULL)];
    const std::size_t nlen = std::min<std::size_t>(spec.name.size(), 40U);
    std::copy_n(reinterpret_cast<const std::uint8_t*>(spec.name.data()), nlen, ft);
    if (spec.is_dir) {
      ft[0x28U] = static_cast<std::uint8_t>((nlen & 0x3FU) | 0x80U);
      WriteBE16(ft + 0x32U, spec.parent_dir_slot);
    } else {
      const std::uint32_t blk = next_data_block++;
      ft[0x28U] = static_cast<std::uint8_t>((nlen & 0x3FU) | 0x40U);
      WriteLE24(ft + 0x29U, 1U);
      WriteLE24(ft + 0x2CU, 1U);
      WriteLE24(ft + 0x2FU, blk);
      WriteBE16(ft + 0x32U, spec.parent_dir_slot);
      WriteBE32(ft + 0x34U, static_cast<std::uint32_t>(spec.payload.size()));
      const std::uint64_t data_off =
          k_aligned_hdr + (static_cast<std::uint64_t>(1U + blk) * k_block);
      const std::size_t copy_len = std::min<std::size_t>(spec.payload.size(), k_block);
      std::memcpy(&image[data_off], spec.payload.data(), copy_len);
    }
  }

  WriteHostBytes(out_path, std::span<const std::byte>(
                               reinterpret_cast<const std::byte*>(image.data()), image.size()));
}

}  // namespace

// ============================================================================
// Test 1: Multi-Disc Runtime Swap (`Disc 1 -> Disc 2 -> Disc 1` via AutoSwapDiscPackage)
// ============================================================================

TEST_CASE("Multi-disc AutoSwapDiscPackage preserves open Disc 1 handles and delivers XNotify",
          "[vfs][xam][sprint9]") {
  ScopedTempDir tmp;
  const std::filesystem::path disc1_iso = tmp.path() / "forza_disc1.iso";
  const std::filesystem::path disc2_iso = tmp.path() / "forza_disc2.iso";

  constexpr std::string_view k_disc1_marker = "DISC_1_ACTIVE_MARKER_4D530910";
  constexpr std::string_view k_disc2_marker = "DISC_2_CAR_PACKS_MARKER_4D530910";
  constexpr std::string_view k_disc1_stream =
      "DISC_1_PINNED_AUDIO_BANK_PAYLOAD_KEEP_ALIVE_ACROSS_SWAPS";
  constexpr std::string_view k_disc2_stream = "DISC_2_AUTOVISTA_ASSET_PAYLOAD";

  WriteSyntheticDiscIso(disc1_iso, k_disc1_marker, k_disc1_stream, "BASE_ASSET_D1", "MAP_D1");
  WriteSyntheticDiscIso(disc2_iso, k_disc2_marker, k_disc2_stream, "BASE_ASSET_D2", "MAP_D2");

  VirtualFileSystem vfs;
  KernelState ks;
  KernelConfig kcfg{};
  kcfg.vfs = &vfs;
  REQUIRE(ks.Initialize(kcfg));

  ContentManager cm(&ks, &vfs, tmp.path() / "content_root");

  // Register both a system XNotify listener (matches XN_SYS_*) and a Live-only listener (filtered).
  auto sys_listener = MakeObject<XNotifyListener>(&ks);
  REQUIRE(sys_listener->Initialize(x_notify_area_system));
  std::uint32_t sys_listener_handle = x_invalid_handle_value;
  REQUIRE(ks.object_table().AddHandle(sys_listener, &sys_listener_handle) == x_status_success);

  auto live_only_listener = MakeObject<XNotifyListener>(&ks);
  REQUIRE(live_only_listener->Initialize(x_notify_area_live));
  std::uint32_t live_listener_handle = x_invalid_handle_value;
  REQUIRE(ks.object_table().AddHandle(live_only_listener, &live_listener_handle) ==
          x_status_success);

  // Mount Disc 1 initially via AutoMountPackage.
  const AutoMountResult init_mount =
      vfs.AutoMountPackage(disc1_iso, kCdromDevicePath, /*host_dir_read_only=*/true);
  REQUIRE(init_mount.status == VfsStatus::kSuccess);
  CHECK(init_mount.format == PackageFormat::kDiscImage);
  CHECK(vfs.disc_swap_generation() == 0U);

  // Open both a raw VfsFile AND a kernel XFile handle to Disc 1's streaming file BEFORE swapping.
  std::unique_ptr<VfsFile> open_disc1_vfs_file;
  REQUIRE(vfs.OpenFile(R"(game:\base_only.bin)", VfsFileAccess::kReadOnly, &open_disc1_vfs_file) ==
          VfsStatus::kSuccess);
  REQUIRE(open_disc1_vfs_file != nullptr);

  std::unique_ptr<VfsFile> xfile_backing;
  REQUIRE(vfs.OpenFile(R"(d:\base_only.bin)", VfsFileAccess::kReadOnly, &xfile_backing) ==
          VfsStatus::kSuccess);
  auto open_disc1_xfile = MakeObject<XFile>(&ks);
  REQUIRE(open_disc1_xfile->Initialize(std::move(xfile_backing), x_generic_read, k_file_share_read,
                                       /*is_sync=*/true));
  std::uint32_t disc1_xfile_handle = x_invalid_handle_value;
  REQUIRE(ks.object_table().AddHandle(open_disc1_xfile, &disc1_xfile_handle) == x_status_success);

  // Concurrent guest-like poller continuously reading the open Disc 1 XFile and polling
  // XNotifyListener while Disc 1 -> Disc 2 -> Disc 1 swaps execute on the main thread.
  std::atomic<bool> stop_poller{false};
  std::atomic<bool> poller_corrupted{false};
  std::atomic<std::uint32_t> observed_disc_events{0U};
  std::atomic<std::uint32_t> observed_storage_events{0U};
  std::vector<std::uint32_t> disc_generations;
  std::mutex gen_mutex;

  std::thread poller([&]() {
    std::array<std::byte, 128> read_buf{};
    while (!stop_poller.load(std::memory_order_acquire) || sys_listener->PendingCount() > 0U) {
      std::size_t nread = 0U;
      if (open_disc1_xfile->ReadAtOffset(
              std::span<std::byte>(read_buf.data(), k_disc1_stream.size()), 0ULL,
              /*update_position=*/false, &nread) != x_status_success ||
          nread != k_disc1_stream.size() ||
          BytesToString(std::span<const std::byte>(read_buf.data(), nread)) != k_disc1_stream) {
        poller_corrupted.store(true, std::memory_order_release);
      }

      std::uint32_t nid = 0U;
      std::uint32_t nparam = 0U;
      while (sys_listener->DequeueNotification(&nid, &nparam)) {
        if (nid == x_notify_sys_disc_changed) {
          {
            std::scoped_lock lock(gen_mutex);
            disc_generations.push_back(nparam);
          }
          observed_disc_events.fetch_add(1U, std::memory_order_acq_rel);
        } else if (nid == x_notify_sys_storage_devices_changed) {
          observed_storage_events.fetch_add(1U, std::memory_order_acq_rel);
        }
      }
      std::this_thread::yield();
    }
  });

  // Swap 1: Disc 1 -> Disc 2 via AutoSwapDiscPackage.
  const AutoMountResult swap_to_disc2 = vfs.AutoSwapDiscPackage(disc2_iso);
  REQUIRE(swap_to_disc2.status == VfsStatus::kSuccess);
  CHECK(swap_to_disc2.format == PackageFormat::kDiscImage);
  CHECK(vfs.disc_swap_generation() == 1U);

  // Open VfsFile on Disc 1 still reads intact Disc 1 bytes!
  {
    std::array<std::byte, 128> d1_buf{};
    std::size_t nread = 0U;
    REQUIRE(open_disc1_vfs_file->ReadSync(d1_buf, 0ULL, &nread) == VfsStatus::kSuccess);
    CHECK(BytesToString(std::span<const std::byte>(d1_buf.data(), nread)) == k_disc1_stream);
  }

  // New OpenFile("game:\\disc_marker.bin") and "d:\\disc_marker.bin" read Disc 2 bytes!
  {
    std::unique_ptr<VfsFile> marker_file;
    REQUIRE(vfs.OpenFile("game:\\disc_marker.bin", VfsFileAccess::kReadOnly, &marker_file) ==
            VfsStatus::kSuccess);
    std::array<std::byte, 64> mbuf{};
    std::size_t nread = 0U;
    REQUIRE(marker_file->ReadSync(mbuf, 0ULL, &nread) == VfsStatus::kSuccess);
    CHECK(BytesToString(std::span<const std::byte>(mbuf.data(), nread)) == k_disc2_marker);
    marker_file->Close();

    std::vector<std::byte> d_marker;
    REQUIRE(vfs.ReadFileAll(R"(d:\disc_marker.bin)", &d_marker) == VfsStatus::kSuccess);
    CHECK(BytesToString(d_marker) == k_disc2_marker);
  }

  // Swap 2: Disc 2 -> Disc 1 via AutoSwapDiscPackage.
  const AutoMountResult swap_back_disc1 = vfs.AutoSwapDiscPackage(disc1_iso);
  REQUIRE(swap_back_disc1.status == VfsStatus::kSuccess);
  CHECK(vfs.disc_swap_generation() == 2U);

  // Invalid / missing path in AutoSwapDiscPackage fails cleanly without clobbering active Disc 1.
  const AutoMountResult missing_swap =
      vfs.AutoSwapDiscPackage(tmp.path() / "nonexistent_disc3.iso");
  CHECK(missing_swap.status == VfsStatus::kNotFound);
  CHECK(vfs.disc_swap_generation() == 2U);

  {
    std::vector<std::byte> marker_after_back;
    REQUIRE(vfs.ReadFileAll("game:\\disc_marker.bin", &marker_after_back) == VfsStatus::kSuccess);
    CHECK(BytesToString(marker_after_back) == k_disc1_marker);

    std::array<std::byte, 128> d1_buf{};
    std::size_t nread = 0U;
    REQUIRE(open_disc1_vfs_file->ReadSync(d1_buf, 0ULL, &nread) == VfsStatus::kSuccess);
    CHECK(BytesToString(std::span<const std::byte>(d1_buf.data(), nread)) == k_disc1_stream);
  }

  stop_poller.store(true, std::memory_order_release);
  poller.join();

  CHECK_FALSE(poller_corrupted.load());
  CHECK(cm.disc_swap_notifications_sent() == 2U);
  CHECK(observed_disc_events.load() == 2U);
  CHECK(observed_storage_events.load() == 2U);
  CHECK(disc_generations == std::vector<std::uint32_t>{1U, 2U});
  CHECK(live_only_listener->PendingCount() == 0U);

  open_disc1_vfs_file->Close();
  open_disc1_vfs_file.reset();
  open_disc1_xfile.Reset();
  sys_listener.Reset();
  live_only_listener.Reset();

  REQUIRE(ks.object_table().RemoveHandle(disc1_xfile_handle) == x_status_success);
  REQUIRE(ks.object_table().RemoveHandle(sys_listener_handle) == x_status_success);
  REQUIRE(ks.object_table().RemoveHandle(live_listener_handle) == x_status_success);
  CHECK(ks.object_table().ActiveHandleCount() == 0U);

  cm.Shutdown();
  ks.Shutdown();
}

// ============================================================================
// Test 2: Title Update (`000B0000`) Overlay over `\Device\Cdrom0` + Survival Across `SwapDisc`
// ============================================================================

TEST_CASE(
    "MountInstalledTitleUpdates overlays STFS and directory TUs over game: and survives SwapDisc",
    "[vfs][xam][sprint9]") {
  ScopedTempDir tmp;
  constexpr std::uint32_t k_title_id = 0x4D530919U;

  const std::filesystem::path disc1_iso = tmp.path() / "disc1.iso";
  const std::filesystem::path disc2_iso = tmp.path() / "disc2.iso";
  WriteSyntheticDiscIso(disc1_iso, "DISC_ONE_MARKER", "UNPATCHED_BASE_ONLY_DATA",
                        "BASE_UNPATCHED_ASSET_V0", "BASE_SHARED_MAP_V0");
  WriteSyntheticDiscIso(disc2_iso, "DISC_TWO_MARKER", "DISC2_BASE_ONLY_DATA",
                        "DISC2_UNPATCHED_ASSET_V0", "DISC2_SHARED_MAP_V0");

  const std::filesystem::path content_root = tmp.path() / "content";
  const std::filesystem::path tu_root = content_root / "0000000000000000" / "4D530919" / "000B0000";

  // 1. Install TU v1 STFS LIVE package (`version = 1`) and TU v2 STFS PIRS package (`version = 2`)
  //    to verify multi-TU version priority, subdirectory merging, and read-only enforcement.
  WriteSyntheticTitleUpdateStfs(
      tu_root / "tu00000001_00000000", StfsMagic::kLive, k_title_id, content_type_installer,
      /*version=*/1U, "Title Update 1",
      {
          StfsTuFileSpec{.name = "patched_asset.bin", .payload = "TU_V1_STFS_ASSET"},
          StfsTuFileSpec{.name = "tu_v1_notes.txt", .payload = "TU1_NOTES"},
      });

  WriteSyntheticTitleUpdateStfs(
      tu_root / "tu00000002_00000000", StfsMagic::kPirs, k_title_id, content_type_installer,
      /*version=*/2U, "Title Update 2",
      {
          StfsTuFileSpec{.name = "assets", .payload = {}, .is_dir = true},
          StfsTuFileSpec{.name = "patched_asset.bin", .payload = "TU_V2_STFS_ASSET_OVERRIDDEN"},
          StfsTuFileSpec{
              .name = "shared.map", .payload = "TU_V2_PATCHED_MAP", .parent_dir_slot = 0U},
          StfsTuFileSpec{
              .name = "tu_extra.map", .payload = "TU_V2_NEW_SUBFILE", .parent_dir_slot = 0U},
      });

  VirtualFileSystem vfs;
  KernelState ks;
  KernelConfig kcfg{};
  kcfg.vfs = &vfs;
  REQUIRE(ks.Initialize(kcfg));

  ContentManager cm(&ks, &vfs, content_root);

  REQUIRE(vfs.AutoMountPackage(disc1_iso, kCdromDevicePath, /*host_dir_read_only=*/true).status ==
          VfsStatus::kSuccess);

  // Before mounting TU: `game:\patched_asset.bin` returns base Disc 1 content.
  {
    std::vector<std::byte> raw_before;
    REQUIRE(vfs.ReadFileAll(R"(game:\patched_asset.bin)", &raw_before) == VfsStatus::kSuccess);
    CHECK(BytesToString(raw_before) == "BASE_UNPATCHED_ASSET_V0");
  }

  // Mount installed Title Updates (`000B0000`) -> mounts both TU1 and TU2 (TU2 highest priority).
  REQUIRE(cm.MountInstalledTitleUpdates(k_title_id) == 2U);
  CHECK(vfs.TitleUpdateOverlayCount() == 2U);

  // `game:\`, `d:\`, `\Device\Cdrom0\`, and `update:\` all serve TU v2's `patched_asset.bin`!
  for (const std::string_view p :
       {std::string_view{R"(game:\patched_asset.bin)"}, std::string_view{R"(d:\patched_asset.bin)"},
        std::string_view{R"(\Device\Cdrom0\patched_asset.bin)"},
        std::string_view{R"(update:\patched_asset.bin)"}}) {
    std::vector<std::byte> data;
    REQUIRE(vfs.ReadFileAll(p, &data) == VfsStatus::kSuccess);
    CHECK(BytesToString(data) == "TU_V2_STFS_ASSET_OVERRIDDEN");
  }

  // `tu_v1_notes.txt` from TU v1 AND `base_only.bin` from Disc 1 both resolve seamlessly!
  {
    std::vector<std::byte> notes;
    REQUIRE(vfs.ReadFileAll(R"(game:\tu_v1_notes.txt)", &notes) == VfsStatus::kSuccess);
    CHECK(BytesToString(notes) == "TU1_NOTES");

    std::vector<std::byte> base_only;
    REQUIRE(vfs.ReadFileAll(R"(game:\base_only.bin)", &base_only) == VfsStatus::kSuccess);
    CHECK(BytesToString(base_only) == "UNPATCHED_BASE_ONLY_DATA");

    std::vector<std::byte> marker;
    REQUIRE(vfs.ReadFileAll(R"(game:\disc_marker.bin)", &marker) == VfsStatus::kSuccess);
    CHECK(BytesToString(marker) == "DISC_ONE_MARKER");
  }

  // Merged directory enumeration on `game:\` and `game:\assets` has zero duplicates and merges
  // base + TU1 + TU2 entries cleanly.
  {
    const std::shared_ptr<VfsEntry> game_root = vfs.ResolvePathShared(R"(game:\)");
    REQUIRE(game_root != nullptr);
    std::unordered_set<std::string> root_names;
    for (const auto& child : game_root->children()) {
      REQUIRE(child != nullptr);
      CHECK(root_names.insert(child->name()).second);
    }
    CHECK(root_names.contains("disc_marker.bin"));
    CHECK(root_names.contains("base_only.bin"));
    CHECK(root_names.contains("patched_asset.bin"));
    CHECK(root_names.contains("tu_v1_notes.txt"));
    CHECK(root_names.contains("assets"));

    const std::shared_ptr<VfsEntry> assets_dir = vfs.ResolvePathShared(R"(game:\assets)");
    REQUIRE(assets_dir != nullptr);
    std::unordered_set<std::string> asset_names;
    for (const auto& child : assets_dir->children()) {
      REQUIRE(child != nullptr);
      CHECK(asset_names.insert(child->name()).second);
    }
    CHECK(asset_names.contains("shared.map"));
    CHECK(asset_names.contains("tu_extra.map"));

    std::vector<std::byte> shared_map;
    REQUIRE(vfs.ReadFileAll(R"(game:\assets\shared.map)", &shared_map) == VfsStatus::kSuccess);
    CHECK(BytesToString(shared_map) == "TU_V2_PATCHED_MAP");

    std::vector<std::byte> extra_map;
    REQUIRE(vfs.ReadFileAll(R"(game:\assets\tu_extra.map)", &extra_map) == VfsStatus::kSuccess);
    CHECK(BytesToString(extra_map) == "TU_V2_NEW_SUBFILE");
  }

  // Write attempts onto the merged `game:\` overlay are strictly rejected as read-only.
  {
    std::unique_ptr<VfsFile> rw_attempt;
    CHECK(vfs.OpenFile(R"(game:\patched_asset.bin)", VfsFileAccess::kReadWrite, &rw_attempt) ==
          VfsStatus::kReadOnly);
    CHECK(vfs.CreateEntry(R"(game:\illegal.bin)", VfsAttributes::kNormal, nullptr) ==
          VfsStatus::kReadOnly);
  }

  // Swap to Disc 2 (`SwapDisc` + `AutoSwapDiscPackage`) — Title Update overlay MUST survive!
  REQUIRE(vfs.SwapDisc(std::make_unique<DiscImageDevice>(kCdromDevicePath, disc2_iso)) ==
          VfsStatus::kSuccess);
  {
    std::vector<std::byte> patched_after_swap;
    REQUIRE(vfs.ReadFileAll(R"(game:\patched_asset.bin)", &patched_after_swap) ==
            VfsStatus::kSuccess);
    CHECK(BytesToString(patched_after_swap) == "TU_V2_STFS_ASSET_OVERRIDDEN");

    std::vector<std::byte> d2_marker;
    REQUIRE(vfs.ReadFileAll(R"(game:\disc_marker.bin)", &d2_marker) == VfsStatus::kSuccess);
    CHECK(BytesToString(d2_marker) == "DISC_TWO_MARKER");

    std::vector<std::byte> d2_base_only;
    REQUIRE(vfs.ReadFileAll(R"(game:\base_only.bin)", &d2_base_only) == VfsStatus::kSuccess);
    CHECK(BytesToString(d2_base_only) == "DISC2_BASE_ONLY_DATA");
  }

  // 2. Also verify extracted host directory Title Update layout under `000B0000/tu_hotfix_dir/`.
  WriteHostText(tu_root / "tu_hotfix_dir" / "patched_asset.bin", "EXTRACTED_DIR_HOTFIX_V3");
  WriteHostText(tu_root / "tu_hotfix_dir" / "hotfix_only.cfg", "HOTFIX_CFG=1");
  REQUIRE(cm.MountInstalledTitleUpdates(k_title_id) == 3U);

  {
    std::vector<std::byte> hotfix_asset;
    REQUIRE(vfs.ReadFileAll(R"(game:\patched_asset.bin)", &hotfix_asset) == VfsStatus::kSuccess);
    CHECK(BytesToString(hotfix_asset) == "EXTRACTED_DIR_HOTFIX_V3");

    std::vector<std::byte> hotfix_cfg;
    REQUIRE(vfs.ReadFileAll(R"(game:\hotfix_only.cfg)", &hotfix_cfg) == VfsStatus::kSuccess);
    CHECK(BytesToString(hotfix_cfg) == "HOTFIX_CFG=1");

    // Swap back to Disc 1 via AutoSwapDiscPackage: extracted + STFS TU layers still active!
    REQUIRE(vfs.AutoSwapDiscPackage(disc1_iso).status == VfsStatus::kSuccess);
    std::vector<std::byte> still_hotfixed;
    REQUIRE(vfs.ReadFileAll(R"(game:\patched_asset.bin)", &still_hotfixed) == VfsStatus::kSuccess);
    CHECK(BytesToString(still_hotfixed) == "EXTRACTED_DIR_HOTFIX_V3");
    std::vector<std::byte> d1_base_again;
    REQUIRE(vfs.ReadFileAll(R"(game:\base_only.bin)", &d1_base_again) == VfsStatus::kSuccess);
    CHECK(BytesToString(d1_base_again) == "UNPATCHED_BASE_ONLY_DATA");
  }

  CHECK(ks.object_table().ActiveHandleCount() == 0U);
  cm.Shutdown();
  CHECK(vfs.TitleUpdateOverlayCount() == 0U);
  ks.Shutdown();
}

// ============================================================================
// Test 3: Full Cross-Reboot Persistent Save Round-Trip (`account.dat` + Atomic Rename)
// ============================================================================

TEST_CASE(
    "Persistent save round-trip preserves account.dat, atomic rename, and metadata across reboot",
    "[vfs][xam][sprint9]") {
  ScopedTempDir tmp;
  const std::filesystem::path shared_content_root = tmp.path() / "persistent_content";

  constexpr std::uint32_t k_diablo3_title_id = 0x394F07D4U;
  constexpr std::uint64_t k_player_xuid = 0xE0000000CAFEBEEFULL;

  // Deterministic binary `account.dat` payload (initial v1, then atomically replaced by v2) plus
  // nested hero save & uncommitted-at-shutdown settings file wrapped in an open kernel XFile.
  std::vector<std::byte> account_v1_bytes(512U);
  for (std::size_t i = 0U; i < account_v1_bytes.size(); ++i) {
    account_v1_bytes[i] = static_cast<std::byte>((i * 7U + 0x13U) & 0xFFU);
  }
  std::vector<std::byte> account_v2_bytes(4321U);
  for (std::size_t i = 0U; i < account_v2_bytes.size(); ++i) {
    account_v2_bytes[i] = static_cast<std::byte>(((i * 131U) ^ 0xA5U) & 0xFFU);
  }
  std::vector<std::byte> hero_bytes(1024U);
  for (std::size_t i = 0U; i < hero_bytes.size(); ++i) {
    hero_bytes[i] = static_cast<std::byte>(((i * 37U) + 0x5AU) & 0xFFU);
  }
  constexpr std::string_view k_prefs_payload = "ACT=1\nTOWN=NEW_TRISTRAM\nHARDCORE=0\n";
  const std::vector<std::uint8_t> expected_thumb = {0x89U, 0x50U, 0x4EU, 0x47U,
                                                    0x0DU, 0x0AU, 0x1AU, 0x0AU};

  // ---------------- BOOT 1: Create save, atomic temp->rename overwrite, Shutdown ----------------
  {
    memory::Memory mem1;
    REQUIRE(mem1.Initialize());
    VirtualFileSystem vfs1;
    KernelState ks1;
    KernelConfig kcfg1{};
    kcfg1.memory = &mem1;
    kcfg1.vfs = &vfs1;
    REQUIRE(ks1.Initialize(kcfg1));
    ks1.set_title_id(k_diablo3_title_id);

    ContentManager cm1(&ks1, &vfs1, shared_content_root);

    ContentPackageInfo create_info{};
    create_info.device_id = storage_device_id_hdd;
    create_info.content_type = content_type_saved_game;
    create_info.display_name = "Diablo III Hero Roster";
    create_info.file_name = "account_save";

    std::uint32_t disp1 = 0U;
    REQUIRE(cm1.CreateContent(0U, k_player_xuid, k_diablo3_title_id, "save", create_info,
                              content_flag_create_always, &disp1) == x_error_success);
    CHECK(disp1 == content_disposition_new);
    REQUIRE(cm1.SetThumbnail(k_player_xuid, k_diablo3_title_id, create_info, expected_thumb) ==
            x_error_success);

    // 1a. Write initial `save:\account.dat` (v1).
    REQUIRE(vfs1.CreateEntry(R"(save:\account.dat)", VfsAttributes::kNormal, nullptr) ==
            VfsStatus::kSuccess);
    {
      std::unique_ptr<VfsFile> f;
      REQUIRE(vfs1.OpenFile(R"(save:\account.dat)", VfsFileAccess::kReadWrite, &f) ==
              VfsStatus::kSuccess);
      std::size_t nwritten = 0U;
      REQUIRE(f->WriteSync(account_v1_bytes, 0ULL, &nwritten) == VfsStatus::kSuccess);
      CHECK(nwritten == account_v1_bytes.size());
      REQUIRE(f->Flush() == VfsStatus::kSuccess);
      f->Close();
    }

    // 1b. Write nested subdirectory `save:\heroes\barbarian_01.sav`.
    REQUIRE(vfs1.CreateEntry(R"(save:\heroes)", VfsAttributes::kDirectory, nullptr) ==
            VfsStatus::kSuccess);
    REQUIRE(vfs1.CreateEntry(R"(save:\heroes\barbarian_01.sav)", VfsAttributes::kNormal, nullptr) ==
            VfsStatus::kSuccess);
    {
      std::unique_ptr<VfsFile> f;
      REQUIRE(vfs1.OpenFile(R"(save:\heroes\barbarian_01.sav)", VfsFileAccess::kReadWrite, &f) ==
              VfsStatus::kSuccess);
      std::size_t nwritten = 0U;
      REQUIRE(f->WriteSync(hero_bytes, 0ULL, &nwritten) == VfsStatus::kSuccess);
      CHECK(nwritten == hero_bytes.size());
      f->Close();
    }

    // 1c. Retail temp-file atomic save transaction: write `save:\account.dat.tmp` (v2), flush,
    //     and atomically replace `save:\account.dat` via RenameEntry(..., replace_if_exists=true).
    REQUIRE(vfs1.CreateEntry(R"(save:\account.dat.tmp)", VfsAttributes::kNormal, nullptr) ==
            VfsStatus::kSuccess);
    {
      std::unique_ptr<VfsFile> tmp_f;
      REQUIRE(vfs1.OpenFile(R"(save:\account.dat.tmp)", VfsFileAccess::kReadWrite, &tmp_f) ==
              VfsStatus::kSuccess);
      std::size_t nwritten = 0U;
      REQUIRE(tmp_f->WriteSync(account_v2_bytes, 0ULL, &nwritten) == VfsStatus::kSuccess);
      CHECK(nwritten == account_v2_bytes.size());
      REQUIRE(tmp_f->Flush() == VfsStatus::kSuccess);
      tmp_f->Close();
    }
    REQUIRE(vfs1.RenameEntry(R"(save:\account.dat.tmp)", R"(save:\account.dat)",
                             /*replace_if_exists=*/true) == VfsStatus::kSuccess);
    CHECK(vfs1.ResolvePath(R"(save:\account.dat.tmp)") == nullptr);
    REQUIRE(cm1.FlushContent("save") == x_error_success);

    // 1d. Also test writing to an open kernel XFile (`save:\prefs.txt`) and shutting down
    //     ContentManager WITHOUT an explicit FlushContent/CloseContent — Shutdown() must commit
    //     open XFiles atomically before unmounting!
    REQUIRE(vfs1.CreateEntry(R"(save:\prefs.txt)", VfsAttributes::kNormal, nullptr) ==
            VfsStatus::kSuccess);
    std::unique_ptr<VfsFile> prefs_vfs_file;
    REQUIRE(vfs1.OpenFile(R"(save:\prefs.txt)", VfsFileAccess::kReadWrite, &prefs_vfs_file) ==
            VfsStatus::kSuccess);
    auto prefs_xfile = MakeObject<XFile>(&ks1);
    REQUIRE(prefs_xfile->Initialize(std::move(prefs_vfs_file), x_generic_read | x_generic_write,
                                    k_file_share_read, /*is_sync=*/true));
    std::uint32_t prefs_handle = x_invalid_handle_value;
    REQUIRE(ks1.object_table().AddHandle(prefs_xfile, &prefs_handle) == x_status_success);
    std::size_t prefs_written = 0U;
    REQUIRE(prefs_xfile->Write(StringToBytes(k_prefs_payload), 0ULL, &prefs_written) ==
            x_status_success);
    CHECK(prefs_written == k_prefs_payload.size());

    // Shutdown ContentManager while `save` package and `prefs_xfile` are still open!
    cm1.Shutdown();

    prefs_xfile.Reset();
    REQUIRE(ks1.object_table().RemoveHandle(prefs_handle) == x_status_success);
    CHECK(ks1.object_table().ActiveHandleCount() == 0U);

    ks1.Shutdown();
    mem1.Shutdown();
  }

  // ---------------- BOOT 2: Fresh KernelState + VFS + ContentManager -> Verify ----------------
  {
    memory::Memory mem2;
    REQUIRE(mem2.Initialize());
    VirtualFileSystem vfs2;
    KernelState ks2;
    KernelConfig kcfg2{};
    kcfg2.memory = &mem2;
    kcfg2.vfs = &vfs2;
    REQUIRE(ks2.Initialize(kcfg2));
    ks2.set_title_id(k_diablo3_title_id);

    ContentManager cm2(&ks2, &vfs2, shared_content_root);

    // 2a. EnumerateContent discovers the persisted package with intact `.meta` sidecar fields.
    const std::vector<ContentPackageInfo> enumerated = cm2.EnumerateContent(
        k_player_xuid, k_diablo3_title_id, content_type_saved_game, storage_device_id_hdd);
    REQUIRE(enumerated.size() == 1U);
    CHECK(enumerated[0].file_name == "account_save");
    CHECK(enumerated[0].display_name == "Diablo III Hero Roster");
    CHECK(enumerated[0].content_type == content_type_saved_game);
    CHECK(enumerated[0].title_id == k_diablo3_title_id);
    CHECK(enumerated[0].creator_xuid == k_player_xuid);
    CHECK_FALSE(enumerated[0].is_stfs_package);

    // 2b. Open via OpenContent(OPEN_EXISTING) passing an EMPTY `display_name` (just as retail
    //     titles do on load!) — must succeed AND preserve the `.meta` sidecar on disk!
    ContentPackageInfo open_req{};
    open_req.device_id = storage_device_id_hdd;
    open_req.content_type = content_type_saved_game;
    open_req.file_name = "account_save";  // intentionally omit display_name & creator_xuid

    std::uint32_t disp2 = 0U;
    REQUIRE(cm2.OpenContent(0U, k_player_xuid, k_diablo3_title_id, "save", open_req,
                            content_flag_open_existing, &disp2) == x_error_success);
    CHECK(disp2 == content_disposition_existing);
    CHECK(cm2.IsPackageOpen("save"));

    // 2c. Byte-for-byte verification of `account.dat` (v2), nested hero save, and `prefs.txt`.
    std::vector<std::byte> read_account;
    REQUIRE(vfs2.ReadFileAll(R"(save:\account.dat)", &read_account) == VfsStatus::kSuccess);
    CHECK(read_account == account_v2_bytes);

    std::vector<std::byte> read_hero;
    REQUIRE(vfs2.ReadFileAll(R"(save:\heroes\barbarian_01.sav)", &read_hero) ==
            VfsStatus::kSuccess);
    CHECK(read_hero == hero_bytes);

    std::vector<std::byte> read_prefs;
    REQUIRE(vfs2.ReadFileAll(R"(save:\prefs.txt)", &read_prefs) == VfsStatus::kSuccess);
    CHECK(BytesToString(read_prefs) == k_prefs_payload);

    // 2d. Thumbnail & Creator metadata survived reboot and were NOT clobbered by OPEN_EXISTING.
    std::vector<std::uint8_t> read_thumb;
    REQUIRE(cm2.GetThumbnail(k_player_xuid, k_diablo3_title_id, open_req, &read_thumb) ==
            x_error_success);
    CHECK(read_thumb == expected_thumb);

    bool is_creator = false;
    std::uint64_t creator_xuid = 0ULL;
    REQUIRE(cm2.GetCreator(k_player_xuid, k_diablo3_title_id, open_req, &is_creator,
                           &creator_xuid) == x_error_success);
    CHECK(is_creator);
    CHECK(creator_xuid == k_player_xuid);

    const std::vector<ContentPackageInfo> re_enumerated =
        cm2.EnumerateContent(k_player_xuid, k_diablo3_title_id, content_type_saved_game);
    REQUIRE(re_enumerated.size() == 1U);
    CHECK(re_enumerated[0].display_name == "Diablo III Hero Roster");

    REQUIRE(cm2.CloseContent("save") == x_error_success);
    CHECK_FALSE(cm2.IsPackageOpen("save"));
    CHECK(cm2.OpenPackageCount() == 0U);
    CHECK(ks2.object_table().ActiveHandleCount() == 0U);

    cm2.Shutdown();
    ks2.Shutdown();
    mem2.Shutdown();
  }
}

}  // namespace xello::vfs::testing
