// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Foundation Hardening Track 2 regression tests (vfs + content manager).

#include "xello/kernel/content_manager.h"
#include "xello/vfs/host_path_device.h"
#include "xello/vfs/stfs_container_device.h"
#include "xello/vfs/virtual_file_system.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <vector>

namespace xello::vfs {

namespace {

class ScopedTempDir {
 public:
  ScopedTempDir() {
    static std::atomic<std::uint64_t> counter{0U};
    const std::uint64_t id = counter.fetch_add(1U, std::memory_order_relaxed);
    path_ = std::filesystem::path("/tmp") /
            ("xello_vfs_harden_" + std::to_string(static_cast<long long>(::getpid())) + "_" +
             std::to_string(id));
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

void WriteTextFile(const std::filesystem::path& p, std::string_view text) {
  std::filesystem::create_directories(p.parent_path());
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  REQUIRE(f.is_open());
  f.write(text.data(), static_cast<std::streamsize>(text.size()));
  REQUIRE(f.good());
}

[[nodiscard]] std::string ReadTextFile(const std::filesystem::path& p) {
  std::ifstream f(p, std::ios::binary);
  REQUIRE(f.is_open());
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

[[nodiscard]] std::string BytesToString(std::span<const std::byte> data) {
  return {reinterpret_cast<const char*>(data.data()), data.size()};
}

[[nodiscard]] std::span<const std::byte> StringToBytes(std::string_view text) {
  return {reinterpret_cast<const std::byte*>(text.data()), text.size()};
}

void WriteBE16(std::uint8_t* dst, std::uint16_t val) {
  const auto u = static_cast<std::uint32_t>(val);
  dst[0] = static_cast<std::uint8_t>((u >> 8U) & 0xFFU);
  dst[1] = static_cast<std::uint8_t>(u & 0xFFU);
}

void WriteBE32(std::uint8_t* dst, std::uint32_t val) {
  dst[0] = static_cast<std::uint8_t>((val >> 24U) & 0xFFU);
  dst[1] = static_cast<std::uint8_t>((val >> 16U) & 0xFFU);
  dst[2] = static_cast<std::uint8_t>((val >> 8U) & 0xFFU);
  dst[3] = static_cast<std::uint8_t>(val & 0xFFU);
}

void WriteLE16(std::uint8_t* dst, std::uint16_t val) {
  const auto u = static_cast<std::uint32_t>(val);
  dst[0] = static_cast<std::uint8_t>(u & 0xFFU);
  dst[1] = static_cast<std::uint8_t>((u >> 8U) & 0xFFU);
}

void WriteLE24(std::uint8_t* dst, std::uint32_t val) {
  dst[0] = static_cast<std::uint8_t>(val & 0xFFU);
  dst[1] = static_cast<std::uint8_t>((val >> 8U) & 0xFFU);
  dst[2] = static_cast<std::uint8_t>((val >> 16U) & 0xFFU);
}

}  // namespace

// ============================================================================
// CRIT-15: HostPathDevice Symlink Escape & Canonical Containment
// ============================================================================

TEST_CASE("HostPathDevice rejects symlinks and enforces canonical root containment",
          "[vfs][hardening]") {
  ScopedTempDir tmp;
  const std::filesystem::path outside_dir = tmp.path() / "outside";
  const std::filesystem::path outside_file = outside_dir / "secret.txt";
  const std::filesystem::path root_dir = tmp.path() / "mounted_root";
  std::filesystem::create_directories(outside_dir);
  std::filesystem::create_directories(root_dir);

  WriteTextFile(outside_file, "TOP_SECRET_OUTSIDE_DATA");
  WriteTextFile(root_dir / "legit.txt", "SAFE_INSIDE_DATA");
  WriteTextFile(root_dir / "swap_target.txt", "ORIGINAL_INSIDE_DATA");

  // Pre-mount symlinks pointing outside the mounted root.
  std::filesystem::create_symlink(outside_file, root_dir / "escape_file.txt");
  std::filesystem::create_symlink(outside_dir, root_dir / "escape_dir");

  // Mounting a symlink directly as root must be rejected.
  const std::filesystem::path root_symlink = tmp.path() / "root_symlink";
  std::filesystem::create_symlink(outside_dir, root_symlink);
  {
    HostPathDevice sym_root_dev(kHarddiskPartition1Path, root_symlink);
    CHECK(sym_root_dev.Mount() == VfsStatus::kAccessDenied);
  }

  VirtualFileSystem vfs;
  auto dev = std::make_unique<HostPathDevice>(kHarddiskPartition1Path, root_dir,
                                              /*read_only=*/false);
  REQUIRE(vfs.MountDevice(std::move(dev)) == VfsStatus::kSuccess);

  // Legitimate inside file is accessible.
  std::vector<std::byte> legit_data;
  REQUIRE(vfs.ReadFileAll(R"(\Device\Harddisk0\Partition1\legit.txt)", &legit_data) ==
          VfsStatus::kSuccess);
  CHECK(BytesToString(legit_data) == "SAFE_INSIDE_DATA");

  // Pre-mount symlinks must be excluded from enumeration, resolution, open, create, and delete.
  CHECK(vfs.ResolvePath(R"(\Device\Harddisk0\Partition1\escape_file.txt)") == nullptr);
  CHECK(vfs.ResolvePath(R"(\Device\Harddisk0\Partition1\escape_dir)") == nullptr);
  CHECK(vfs.ResolvePath(R"(\Device\Harddisk0\Partition1\escape_dir\secret.txt)") == nullptr);

  std::unique_ptr<VfsFile> escaped_file;
  CHECK(vfs.OpenFile(R"(\Device\Harddisk0\Partition1\escape_file.txt)", VfsFileAccess::kReadOnly,
                     &escaped_file) == VfsStatus::kNotFound);
  CHECK(escaped_file == nullptr);
  CHECK(vfs.OpenFile(R"(\Device\Harddisk0\Partition1\escape_dir\secret.txt)",
                     VfsFileAccess::kReadOnly, &escaped_file) == VfsStatus::kNotFound);

  // Attempting to create a file with the same name as an existing symlink must fail cleanly.
  VfsEntry* created = nullptr;
  CHECK(vfs.CreateEntry(R"(\Device\Harddisk0\Partition1\escape_file.txt)", VfsAttributes::kNormal,
                        &created) == VfsStatus::kAccessDenied);
  CHECK(created == nullptr);

  // Post-mount symlink added externally must also be rejected on dynamic GetChild / OpenFile.
  std::filesystem::create_symlink(outside_file, root_dir / "late_escape.txt");
  CHECK(vfs.ResolvePath(R"(\Device\Harddisk0\Partition1\late_escape.txt)") == nullptr);
  CHECK(vfs.OpenFile(R"(\Device\Harddisk0\Partition1\late_escape.txt)", VfsFileAccess::kReadOnly,
                     &escaped_file) == VfsStatus::kNotFound);

  // TOCTOU symlink-swap attack on an already-cached VfsEntry: replace regular file on host with a
  // symlink to outside_file after resolution, then attempt Open() and Delete().
  VfsEntry* swap_entry = vfs.ResolvePath(R"(\Device\Harddisk0\Partition1\swap_target.txt)");
  REQUIRE(swap_entry != nullptr);
  std::filesystem::remove(root_dir / "swap_target.txt");
  std::filesystem::create_symlink(outside_file, root_dir / "swap_target.txt");

  CHECK(swap_entry->Open(VfsFileAccess::kReadOnly, &escaped_file) == VfsStatus::kAccessDenied);
  CHECK(escaped_file == nullptr);
  CHECK(swap_entry->Delete() == VfsStatus::kAccessDenied);

  // Outside secret file must remain completely untouched.
  CHECK(std::filesystem::exists(outside_file));
  CHECK(ReadTextFile(outside_file) == "TOP_SECRET_OUTSIDE_DATA");
}

// ============================================================================
// CRIT-15: ContentManager::SanitizeFilenameComponent Rejects "." / ".." / ""
// ============================================================================

TEST_CASE("ContentManager rejects dot and parent-traversal filenames without wiping sibling saves",
          "[vfs][content][hardening]") {
  using namespace xello::kernel::xam;

  ScopedTempDir tmp;
  const std::filesystem::path content_root = tmp.path() / "content_root";

  VirtualFileSystem vfs;
  ContentManager cm(/*kernel_state=*/nullptr, &vfs, content_root);

  constexpr std::uint64_t k_xuid = 0xE0000123456789ABULL;
  constexpr std::uint32_t k_title_id = 0x4D53085BU;

  // Create a legitimate save package and write a sentinel file inside it.
  ContentPackageInfo legit{};
  legit.device_id = storage_device_id_hdd;
  legit.content_type = content_type_saved_game;
  legit.file_name = "legit_slot";
  legit.display_name = "Legit Save";

  std::uint32_t disp = 0U;
  REQUIRE(cm.CreateContent(0U, k_xuid, k_title_id, "legit", legit, content_flag_create_always,
                           &disp) == x_error_success);
  VfsEntry* save_entry = nullptr;
  REQUIRE(vfs.CreateEntry(R"(legit:\sentinel.dat)", VfsAttributes::kNormal, &save_entry) ==
          VfsStatus::kSuccess);
  {
    std::unique_ptr<VfsFile> f;
    REQUIRE(vfs.OpenFile(R"(legit:\sentinel.dat)", VfsFileAccess::kReadWrite, &f) ==
            VfsStatus::kSuccess);
    std::size_t written = 0U;
    REQUIRE(f->WriteSync(StringToBytes("DO_NOT_WIPE"), 0U, &written) == VfsStatus::kSuccess);
    f->Close();
  }
  REQUIRE(cm.CloseContent("legit") == x_error_success);

  const std::filesystem::path sentinel_host =
      content_root / "E0000123456789AB" / "4D53085B" / "00000001" / "legit_slot" / "sentinel.dat";
  REQUIRE(std::filesystem::exists(sentinel_host));

  // Malicious file names ("", ".", "..", "/..", "..:", ".\\.") must fail cleanly on CreateContent,
  // DeleteContent, and GetCreator without deleting sibling saves.
  const std::array<std::string_view, 6> bad_names = {"", ".", "..", "/..", "..:", R"(.\.)"};
  for (const std::string_view bad : bad_names) {
    ContentPackageInfo evil = legit;
    evil.file_name = std::string(bad);

    CHECK(cm.CreateContent(0U, k_xuid, k_title_id, "evil", evil, content_flag_create_always,
                           &disp) == x_error_invalid_parameter);
    CHECK(cm.CreateContent(0U, k_xuid, k_title_id, "evil", evil, content_flag_truncate_existing,
                           &disp) == x_error_invalid_parameter);
    CHECK(cm.DeleteContent(k_xuid, k_title_id, evil) == x_error_invalid_parameter);

    bool is_creator = false;
    std::uint64_t creator_xuid = 0U;
    CHECK(cm.GetCreator(k_xuid, k_title_id, evil, &is_creator, &creator_xuid) ==
          x_error_invalid_parameter);
  }

  // Bad root names must also be rejected.
  CHECK(cm.CreateContent(0U, k_xuid, k_title_id, "..", legit, content_flag_open_always, &disp) ==
        x_error_invalid_parameter);
  CHECK(cm.CreateContent(0U, k_xuid, k_title_id, ".", legit, content_flag_open_always, &disp) ==
        x_error_invalid_parameter);

  // Legitimate save sentinel must still exist and remain intact.
  REQUIRE(std::filesystem::exists(sentinel_host));
  CHECK(ReadTextFile(sentinel_host) == "DO_NOT_WIPE");
}

// ============================================================================
// CRIT-14: VfsFile Stays Readable After UnmountDevice / SwapDisc / CloseContent
// ============================================================================

TEST_CASE("Open VfsFile stays safely readable after UnmountDevice, SwapDisc, and CloseContent",
          "[vfs][content][hardening]") {
  ScopedTempDir tmp;
  const std::filesystem::path disc1_dir = tmp.path() / "disc1";
  const std::filesystem::path disc2_dir = tmp.path() / "disc2";
  WriteTextFile(disc1_dir / "payload.bin", "DISC_ONE_PAYLOAD_BYTES");
  WriteTextFile(disc2_dir / "payload.bin", "DISC_TWO_PAYLOAD_BYTES");

  VirtualFileSystem vfs;
  REQUIRE(vfs.MountDevice(std::make_unique<HostPathDevice>(kCdromDevicePath, disc1_dir,
                                                           /*read_only=*/true)) ==
          VfsStatus::kSuccess);

  // Open file on disc 1, then immediately swap to disc 2.
  std::unique_ptr<VfsFile> disc1_file;
  REQUIRE(vfs.OpenFile(R"(game:\payload.bin)", VfsFileAccess::kReadOnly, &disc1_file) ==
          VfsStatus::kSuccess);
  REQUIRE(disc1_file != nullptr);

  REQUIRE(vfs.SwapDisc(std::make_unique<HostPathDevice>(kCdromDevicePath, disc2_dir,
                                                        /*read_only=*/true)) ==
          VfsStatus::kSuccess);

  // Reading from disc1_file after SwapDisc must NOT UAF and must still return disc 1's payload.
  std::array<std::byte, 64> buf{};
  std::size_t nread = 0U;
  REQUIRE(disc1_file->ReadSync(buf, 0U, &nread) == VfsStatus::kSuccess);
  CHECK(BytesToString(std::span<const std::byte>(buf.data(), nread)) == "DISC_ONE_PAYLOAD_BYTES");
  REQUIRE(disc1_file->entry() != nullptr);
  CHECK(disc1_file->entry()->device() != nullptr);

  // Opening the path now returns disc 2's payload.
  std::unique_ptr<VfsFile> disc2_file;
  REQUIRE(vfs.OpenFile(R"(game:\payload.bin)", VfsFileAccess::kReadOnly, &disc2_file) ==
          VfsStatus::kSuccess);
  REQUIRE(disc2_file != nullptr);

  // Unmount Cdrom0 completely while BOTH files are still open.
  REQUIRE(vfs.UnmountDevice(kCdromDevicePath) == VfsStatus::kSuccess);
  CHECK(vfs.FindDevice(kCdromDevicePath) == nullptr);

  // Both previously opened files must remain safely readable.
  REQUIRE(disc1_file->ReadSync(buf, 0U, &nread) == VfsStatus::kSuccess);
  CHECK(BytesToString(std::span<const std::byte>(buf.data(), nread)) == "DISC_ONE_PAYLOAD_BYTES");
  REQUIRE(disc2_file->ReadSync(buf, 0U, &nread) == VfsStatus::kSuccess);
  CHECK(BytesToString(std::span<const std::byte>(buf.data(), nread)) == "DISC_TWO_PAYLOAD_BYTES");

  disc1_file->Close();
  disc2_file->Close();

  // Also test ContentManager::CloseContent while an open VfsFile exists on the mounted package.
  using namespace xello::kernel::xam;
  const std::filesystem::path content_root = tmp.path() / "cm_root";
  ContentManager cm(/*kernel_state=*/nullptr, &vfs, content_root);
  ContentPackageInfo pkg{};
  pkg.content_type = content_type_saved_game;
  pkg.file_name = "open_file_save";
  std::uint32_t disp = 0U;
  REQUIRE(cm.CreateContent(0U, 1ULL, 0x12345678U, "save", pkg, content_flag_create_always, &disp) ==
          x_error_success);
  REQUIRE(vfs.CreateEntry(R"(save:\slot.bin)", VfsAttributes::kNormal, nullptr) ==
          VfsStatus::kSuccess);
  std::unique_ptr<VfsFile> save_file;
  REQUIRE(vfs.OpenFile(R"(save:\slot.bin)", VfsFileAccess::kReadWrite, &save_file) ==
          VfsStatus::kSuccess);
  std::size_t nwritten = 0U;
  REQUIRE(save_file->WriteSync(StringToBytes("SAVE_DATA_ALIVE"), 0U, &nwritten) ==
          VfsStatus::kSuccess);
  REQUIRE(save_file->CommitAtomic() == VfsStatus::kSuccess);

  // Close the content package (unmounts its VfsDevice) while save_file is still open!
  REQUIRE(cm.CloseContent("save") == x_error_success);

  REQUIRE(save_file->ReadSync(buf, 0U, &nread) == VfsStatus::kSuccess);
  CHECK(BytesToString(std::span<const std::byte>(buf.data(), nread)) == "SAVE_DATA_ALIVE");
  save_file->Close();
}

// ============================================================================
// HIGH-09: HostPathEntry::Delete() Lifetime + HostPathFile Locking + GetChild Race
// ============================================================================

TEST_CASE("HostPathEntry Delete keeps open HostPathFile alive and HostPathFile is thread-safe",
          "[vfs][hardening]") {
  ScopedTempDir tmp;
  const std::filesystem::path root_dir = tmp.path() / "high09_root";
  std::filesystem::create_directories(root_dir);

  VirtualFileSystem vfs;
  REQUIRE(vfs.MountDevice(std::make_unique<HostPathDevice>(kHarddiskPartition1Path, root_dir,
                                                           /*read_only=*/false,
                                                           /*atomic_writes=*/true)) ==
          VfsStatus::kSuccess);

  // 1. Delete entry while HostPathFile is still open; subsequent I/O & Close must not UAF.
  REQUIRE(vfs.CreateEntry(R"(\Device\Harddisk0\Partition1\ephemeral.bin)", VfsAttributes::kNormal,
                          nullptr) == VfsStatus::kSuccess);
  std::unique_ptr<VfsFile> open_file;
  REQUIRE(vfs.OpenFile(R"(\Device\Harddisk0\Partition1\ephemeral.bin)", VfsFileAccess::kReadWrite,
                       &open_file) == VfsStatus::kSuccess);
  std::size_t nwritten = 0U;
  REQUIRE(open_file->WriteSync(StringToBytes("BEFORE_DELETE"), 0U, &nwritten) ==
          VfsStatus::kSuccess);
  REQUIRE(open_file->Flush() == VfsStatus::kSuccess);

  REQUIRE(vfs.DeleteEntry(R"(\Device\Harddisk0\Partition1\ephemeral.bin)") == VfsStatus::kSuccess);
  CHECK(vfs.ResolvePath(R"(\Device\Harddisk0\Partition1\ephemeral.bin)") == nullptr);

  // Open handle must still work safely (entry is kept alive by shared_ptr).
  std::array<std::byte, 32> rbuf{};
  std::size_t nread = 0U;
  REQUIRE(open_file->ReadSync(rbuf, 0U, &nread) == VfsStatus::kSuccess);
  CHECK(BytesToString(std::span<const std::byte>(rbuf.data(), nread)) == "BEFORE_DELETE");
  REQUIRE(open_file->WriteSync(StringToBytes("AFTER_DELETE!"), 0U, &nwritten) ==
          VfsStatus::kSuccess);
  REQUIRE(open_file->SetLength(13U) == VfsStatus::kSuccess);
  open_file->Close();

  // 2. Concurrent ReadSync / WriteSync / Flush on a single atomic HostPathFile.
  REQUIRE(vfs.CreateEntry(R"(\Device\Harddisk0\Partition1\shared.bin)", VfsAttributes::kNormal,
                          nullptr) == VfsStatus::kSuccess);
  std::unique_ptr<VfsFile> shared_file;
  REQUIRE(vfs.OpenFile(R"(\Device\Harddisk0\Partition1\shared.bin)", VfsFileAccess::kReadWrite,
                       &shared_file) == VfsStatus::kSuccess);
  REQUIRE(shared_file->WriteSync(StringToBytes("0123456789ABCDEF"), 0U, &nwritten) ==
          VfsStatus::kSuccess);
  REQUIRE(shared_file->Flush() == VfsStatus::kSuccess);

  std::atomic<bool> stop{false};
  std::atomic<int> reader_failures{0};
  std::thread writer([&]() {
    for (int i = 0; i < 40; ++i) {
      std::size_t w = 0U;
      (void)shared_file->WriteSync(StringToBytes("ABCDEFGHIJKLMNOP"), 0U, &w);
      if ((i % 5) == 0) {
        (void)shared_file->Flush();
      }
    }
    stop.store(true, std::memory_order_release);
  });
  std::thread reader([&]() {
    std::array<std::byte, 16> local_buf{};
    while (!stop.load(std::memory_order_acquire)) {
      std::size_t r = 0U;
      const VfsStatus st = shared_file->ReadSync(local_buf, 0U, &r);
      if (st != VfsStatus::kSuccess && st != VfsStatus::kClosed) {
        reader_failures.fetch_add(1, std::memory_order_relaxed);
      }
    }
  });
  writer.join();
  reader.join();
  CHECK(reader_failures.load() == 0);
  shared_file->Close();

  // 3. Concurrent children() enumeration + GetChild() disk discovery.
  VfsEntry* root = vfs.ResolvePath(kHarddiskPartition1Path);
  REQUIRE(root != nullptr);
  std::atomic<bool> enum_stop{false};
  std::atomic<int> enum_failures{0};
  std::thread enumerator([&]() {
    while (!enum_stop.load(std::memory_order_acquire)) {
      const auto snapshot = root->children();
      for (const auto& ch : snapshot) {
        if (ch->name().empty()) {
          enum_failures.fetch_add(1, std::memory_order_relaxed);
        }
      }
    }
  });
  for (int i = 0; i < 20; ++i) {
    const std::string fname = "dyn_" + std::to_string(i) + ".bin";
    WriteTextFile(root_dir / fname, "DYN");
    CHECK(root->GetChild(fname) != nullptr);
  }
  enum_stop.store(true, std::memory_order_release);
  enumerator.join();
  CHECK(enum_failures.load() == 0);
}

// ============================================================================
// HIGH-08(3): ContentManager CreateContent TOCTOU & Disc-Swap Callback Lifetime
// ============================================================================

TEST_CASE("ContentManager CreateContent serializes concurrent mounts and detaches disc callbacks",
          "[vfs][content][hardening]") {
  using namespace xello::kernel::xam;

  ScopedTempDir tmp;
  const std::filesystem::path content_root = tmp.path() / "cm_race";
  const std::filesystem::path disc_dir = tmp.path() / "disc_dir";
  WriteTextFile(disc_dir / "a.txt", "A");

  VirtualFileSystem vfs;
  ContentManager cm(/*kernel_state=*/nullptr, &vfs, content_root);

  ContentPackageInfo info{};
  info.content_type = content_type_saved_game;
  info.file_name = "race_save";

  constexpr int k_threads = 6;
  std::atomic<int> successes{0};
  std::atomic<int> already_exists{0};
  std::atomic<bool> go{false};
  std::vector<std::thread> workers;
  workers.reserve(k_threads);
  for (int i = 0; i < k_threads; ++i) {
    workers.emplace_back([&]() {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      std::uint32_t disp = 0U;
      const std::uint32_t res = cm.CreateContent(0U, 0x100ULL, 0x4D530001U, "same_root", info,
                                                 content_flag_open_always, &disp);
      if (res == x_error_success) {
        successes.fetch_add(1, std::memory_order_relaxed);
      } else if (res == x_error_already_exists) {
        already_exists.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  go.store(true, std::memory_order_release);
  for (auto& t : workers) {
    t.join();
  }
  CHECK(successes.load() == 1);
  CHECK(already_exists.load() == k_threads - 1);
  CHECK(cm.CloseContent("same_root") == x_error_success);

  // SwapDisc racing ContentManager destruction must not UAF.
  std::atomic<bool> stop_swaps{false};
  std::thread swapper([&]() {
    while (!stop_swaps.load(std::memory_order_acquire)) {
      (void)vfs.SwapDisc(
          std::make_unique<HostPathDevice>(kCdromDevicePath, disc_dir, /*read_only=*/true));
    }
  });
  for (int i = 0; i < 10; ++i) {
    ContentManager transient(/*kernel_state=*/nullptr, &vfs);
    std::this_thread::yield();
    transient.Shutdown();
  }
  stop_swaps.store(true, std::memory_order_release);
  swapper.join();
}

// ============================================================================
// MED-04: Malformed STFS Huge allocated_blocks Rejected Without Amplification
// ============================================================================

TEST_CASE("StfsContainerDevice rejects malformed allocated_blocks exceeding container size",
          "[vfs][hardening]") {
  ScopedTempDir tmp;
  const std::filesystem::path evil_stfs = tmp.path() / "evil_huge_alloc.stfs";

  // Small 0xE000-byte STFS package with a single file entry claiming 0xFFFFFF allocated blocks.
  std::vector<std::uint8_t> buf(0xE000U, 0U);
  WriteBE32(&buf[0x000], static_cast<std::uint32_t>(StfsMagic::kPirs));
  WriteBE32(&buf[0x340], 0xAD0EU);  // aligned_header_size = 0xB000
  WriteBE32(&buf[0x3A9], 0U);       // STFS volume_type = 0
  buf[0x379] = 0x24U;               // descriptor_size
  buf[0x379 + 2] = 0x01U;           // read-only format
  WriteLE16(&buf[0x379 + 3], 1U);   // file_table_block_count = 1
  WriteLE24(&buf[0x379 + 5], 0U);   // file_table_block_number = 0
  WriteBE32(&buf[0x379 + 28], 2U);  // total_allocated_blocks = 2

  // Data block 0 (file table) is at backing block 1 -> offset 0xB000 + 0x1000 = 0xC000.
  std::uint8_t* entry = &buf[0xC000];
  constexpr std::string_view k_evil_name = "huge.bin";
  std::ranges::copy(k_evil_name, reinterpret_cast<char*>(entry));
  entry[0x28] = 0x48U;                 // contiguous (0x40) + name_len = 8
  WriteLE24(entry + 0x29, 0xFFFFFFU);  // adversarial 24-bit max allocated_blocks (~16.7M)
  WriteLE24(entry + 0x2F, 1U);         // start_block = 1
  WriteBE16(entry + 0x32, 0xFFFFU);    // root parent
  WriteBE32(entry + 0x34, 4096U);      // file_size

  {
    std::ofstream f(evil_stfs, std::ios::binary | std::ios::trunc);
    REQUIRE(f.is_open());
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    REQUIRE(f.good());
  }

  StfsContainerDevice dev(kContentDevicePath, evil_stfs);
  CHECK(dev.Mount() == VfsStatus::kInvalidFormat);
}

// ============================================================================
// BUG-14(1): Concurrent ResolvePathShared / CreateEntryShared vs Unmount / Delete
// ============================================================================

TEST_CASE("Concurrent ResolvePathShared and CreateEntryShared race safely vs Unmount and Delete",
          "[vfs][hardening]") {
  ScopedTempDir tmp;
  const std::filesystem::path hdd_dir = tmp.path() / "hdd_race";
  const std::filesystem::path disc_a = tmp.path() / "disc_a";
  const std::filesystem::path disc_b = tmp.path() / "disc_b";
  std::filesystem::create_directories(hdd_dir / "sub");
  WriteTextFile(hdd_dir / "seed.bin", "SEED_CONTENT_123456");
  WriteTextFile(hdd_dir / "sub" / "nested.bin", "NESTED_CONTENT");
  WriteTextFile(disc_a / "disc.txt", "DISC_A_DATA");
  WriteTextFile(disc_b / "disc.txt", "DISC_B_DATA");

  VirtualFileSystem vfs;
  REQUIRE(vfs.MountDevice(std::make_unique<HostPathDevice>(kHarddiskPartition1Path, hdd_dir,
                                                           /*read_only=*/false,
                                                           /*atomic_writes=*/true)) ==
          VfsStatus::kSuccess);
  REQUIRE(vfs.MountDevice(std::make_unique<HostPathDevice>(kCdromDevicePath, disc_a,
                                                           /*read_only=*/true)) ==
          VfsStatus::kSuccess);

  // Deterministic post-unmount check: shared_ptr<VfsEntry> obtained before UnmountDevice must
  // never UAF when accessed or opened after the owning device is destroyed.
  {
    const std::shared_ptr<VfsEntry> nested =
        vfs.ResolvePathShared(R"(\Device\Harddisk0\Partition1\sub\nested.bin)");
    const std::shared_ptr<VfsEntry> sub_dir =
        vfs.ResolvePathShared(R"(\Device\Harddisk0\Partition1\sub)");
    REQUIRE(nested != nullptr);
    REQUIRE(sub_dir != nullptr);
    REQUIRE(nested->device_shared() != nullptr);
    REQUIRE(nested->parent_shared() == sub_dir);

    REQUIRE(vfs.UnmountDevice(kHarddiskPartition1Path) == VfsStatus::kSuccess);
    CHECK(nested->device() == nullptr);
    CHECK(nested->device_shared() == nullptr);
    CHECK(!nested->absolute_path().empty());

    std::unique_ptr<VfsFile> stale_file;
    CHECK(nested->Open(VfsFileAccess::kReadOnly, &stale_file) == VfsStatus::kNotMounted);
    CHECK(stale_file == nullptr);
    CHECK(nested->Delete() == VfsStatus::kNotMounted);

    std::shared_ptr<VfsEntry> created_after_unmount;
    CHECK(sub_dir->CreateEntryShared("after_unmount.bin", VfsAttributes::kNormal,
                                     &created_after_unmount) == VfsStatus::kNotMounted);
    CHECK(created_after_unmount == nullptr);
    CHECK(sub_dir->GetChildShared("new_missing.bin") == nullptr);

    // Re-mount for concurrent stress phase.
    REQUIRE(vfs.MountDevice(std::make_unique<HostPathDevice>(kHarddiskPartition1Path, hdd_dir,
                                                             /*read_only=*/false,
                                                             /*atomic_writes=*/true)) ==
            VfsStatus::kSuccess);
  }

  std::atomic<bool> stop{false};
  std::atomic<int> worker_failures{0};

  // Thread 1: repeatedly unmount/remount HDD and swap Cdrom0 discs.
  std::thread mounter([&]() {
    for (int i = 0; i < 40; ++i) {
      (void)vfs.UnmountDevice(kHarddiskPartition1Path);
      (void)vfs.MountDevice(std::make_unique<HostPathDevice>(kHarddiskPartition1Path, hdd_dir,
                                                             /*read_only=*/false,
                                                             /*atomic_writes=*/true));
      const auto& target_disc = ((i % 2) == 0) ? disc_b : disc_a;
      (void)vfs.SwapDisc(
          std::make_unique<HostPathDevice>(kCdromDevicePath, target_disc, /*read_only=*/true));
    }
    stop.store(true, std::memory_order_release);
  });

  // Thread 2: continuous ResolvePathShared / FindDeviceShared / MountedDevicesShared / Open.
  std::thread resolver([&]() {
    std::array<std::byte, 32> buf{};
    while (!stop.load(std::memory_order_acquire)) {
      const auto devices = vfs.MountedDevicesShared();
      for (const auto& dev : devices) {
        if (dev->MountPath().empty()) {
          worker_failures.fetch_add(1, std::memory_order_relaxed);
        }
      }
      if (const std::shared_ptr<VfsDevice> dev = vfs.FindDeviceShared(kHarddiskPartition1Path)) {
        (void)dev->ResolvePathShared("sub/nested.bin");
      }
      if (const std::shared_ptr<VfsEntry> entry =
              vfs.ResolvePathShared(R"(\Device\Harddisk0\Partition1\sub\nested.bin)")) {
        (void)entry->absolute_path();
        (void)entry->ResolvePathShared("..");
        std::unique_ptr<VfsFile> f;
        if (entry->Open(VfsFileAccess::kReadOnly, &f) == VfsStatus::kSuccess && f != nullptr) {
          std::size_t n = 0U;
          if (f->ReadSync(buf, 0U, &n) != VfsStatus::kSuccess ||
              BytesToString(std::span<const std::byte>(buf.data(), n)) != "NESTED_CONTENT") {
            worker_failures.fetch_add(1, std::memory_order_relaxed);
          }
          f->Close();
        }
      }
      if (const std::shared_ptr<VfsEntry> disc_entry = vfs.ResolvePathShared(R"(game:\disc.txt)")) {
        std::unique_ptr<VfsFile> f;
        if (disc_entry->Open(VfsFileAccess::kReadOnly, &f) == VfsStatus::kSuccess && f != nullptr) {
          std::size_t n = 0U;
          if (f->ReadSync(buf, 0U, &n) != VfsStatus::kSuccess) {
            worker_failures.fetch_add(1, std::memory_order_relaxed);
          }
          f->Close();
        }
      }
    }
  });

  // Thread 3: CreateEntryShared + Open + Write racing UnmountDevice & Delete.
  std::thread creator([&]() {
    int seq = 0;
    while (!stop.load(std::memory_order_acquire)) {
      const std::string path =
          R"(\Device\Harddisk0\Partition1\race_)" + std::to_string(seq % 12) + ".bin";
      std::shared_ptr<VfsEntry> created;
      const VfsStatus st = vfs.CreateEntryShared(path, VfsAttributes::kNormal, &created);
      if (st == VfsStatus::kSuccess) {
        if (created == nullptr) {
          worker_failures.fetch_add(1, std::memory_order_relaxed);
        } else {
          (void)created->absolute_path();
          std::unique_ptr<VfsFile> f;
          if (created->Open(VfsFileAccess::kReadWrite, &f) == VfsStatus::kSuccess && f != nullptr) {
            std::size_t written = 0U;
            (void)f->WriteSync(StringToBytes("RACE_DATA"), 0U, &written);
            f->Close();
          }
        }
      }
      ++seq;
    }
  });

  // Thread 4: DeleteEntry racing CreateEntryShared, ResolvePathShared, and UnmountDevice.
  std::thread deleter([&]() {
    int seq = 0;
    while (!stop.load(std::memory_order_acquire)) {
      const std::string path =
          R"(\Device\Harddisk0\Partition1\race_)" + std::to_string(seq % 12) + ".bin";
      (void)vfs.DeleteEntry(path);
      ++seq;
    }
  });

  mounter.join();
  resolver.join();
  creator.join();
  deleter.join();
  CHECK(worker_failures.load() == 0);
}

// ============================================================================
// BUG-14(2): Per-Entry HostPathEntry Staging Prevents Multi-Handle Clobbering
// ============================================================================

TEST_CASE("Simultaneous writable HostPathFile handles share per-entry staging without clobbering",
          "[vfs][hardening]") {
  ScopedTempDir tmp;
  const std::filesystem::path atomic_root = tmp.path() / "atomic_multi";
  std::filesystem::create_directories(atomic_root);

  VirtualFileSystem vfs;
  REQUIRE(vfs.MountDevice(std::make_unique<HostPathDevice>(kHarddiskPartition1Path, atomic_root,
                                                           /*read_only=*/false,
                                                           /*atomic_writes=*/true)) ==
          VfsStatus::kSuccess);

  // 1. Two open writable handles writing disjoint offsets in atomic mode -> Flush & Close.
  const std::string vfs_path = R"(\Device\Harddisk0\Partition1\multi_handle.sav)";
  const std::filesystem::path host_path = atomic_root / "multi_handle.sav";
  std::shared_ptr<VfsEntry> entry;
  REQUIRE(vfs.CreateEntryShared(vfs_path, VfsAttributes::kNormal, &entry) == VfsStatus::kSuccess);
  REQUIRE(entry != nullptr);

  {
    std::unique_ptr<VfsFile> init_f;
    REQUIRE(entry->Open(VfsFileAccess::kReadWrite, &init_f) == VfsStatus::kSuccess);
    std::size_t n = 0U;
    REQUIRE(init_f->WriteSync(StringToBytes("................................"), 0U, &n) ==
            VfsStatus::kSuccess);
    REQUIRE(init_f->CommitAtomic() == VfsStatus::kSuccess);
    init_f->Close();
  }
  REQUIRE(ReadTextFile(host_path) == "................................");

  {
    std::unique_ptr<VfsFile> h1;
    std::unique_ptr<VfsFile> h2;
    REQUIRE(vfs.OpenFile(vfs_path, VfsFileAccess::kReadWrite, &h1) == VfsStatus::kSuccess);
    REQUIRE(vfs.OpenFile(vfs_path, VfsFileAccess::kReadWrite, &h2) == VfsStatus::kSuccess);

    std::size_t w1 = 0U;
    std::size_t w2 = 0U;
    REQUIRE(h1->WriteSync(StringToBytes("HANDLE1_OFFSET00"), 0U, &w1) == VfsStatus::kSuccess);
    REQUIRE(h2->WriteSync(StringToBytes("HANDLE2_OFFSET16"), 16U, &w2) == VfsStatus::kSuccess);
    CHECK(w1 == 16U);
    CHECK(w2 == 16U);

    // On-disk target remains untouched until commit, while both handles observe merged staged data.
    CHECK(ReadTextFile(host_path) == "................................");
    std::array<std::byte, 32> view1{};
    std::array<std::byte, 32> view2{};
    std::size_t r1 = 0U;
    std::size_t r2 = 0U;
    REQUIRE(h1->ReadSync(view1, 0U, &r1) == VfsStatus::kSuccess);
    REQUIRE(h2->ReadSync(view2, 0U, &r2) == VfsStatus::kSuccess);
    CHECK(BytesToString(std::span<const std::byte>(view1.data(), r1)) ==
          "HANDLE1_OFFSET00HANDLE2_OFFSET16");
    CHECK(BytesToString(std::span<const std::byte>(view2.data(), r2)) ==
          "HANDLE1_OFFSET00HANDLE2_OFFSET16");

    // Flushing h1 commits both handles' staged writes; flushing h2 must NOT clobber h1.
    REQUIRE(h1->Flush() == VfsStatus::kSuccess);
    CHECK(ReadTextFile(host_path) == "HANDLE1_OFFSET00HANDLE2_OFFSET16");
    REQUIRE(h2->Flush() == VfsStatus::kSuccess);
    CHECK(ReadTextFile(host_path) == "HANDLE1_OFFSET00HANDLE2_OFFSET16");

    // Subsequent disjoint writes on both handles followed by Close() also merge without clobbering.
    REQUIRE(h2->WriteSync(StringToBytes("PATCH_H2"), 0U, &w2) == VfsStatus::kSuccess);
    REQUIRE(h1->WriteSync(StringToBytes("PATCH_H1"), 24U, &w1) == VfsStatus::kSuccess);
    h1->Close();
    h2->Close();
  }
  CHECK(ReadTextFile(host_path) == "PATCH_H2OFFSET00HANDLE2_PATCH_H1");

  // 2. Non-atomic device with two handles where handle 1 runs CommitAtomic() (inode replacement):
  //    handle 2 must refresh onto the new inode instead of writing into the old unlinked inode.
  const std::filesystem::path plain_root = tmp.path() / "plain_multi";
  std::filesystem::create_directories(plain_root);
  REQUIRE(vfs.MountDevice(std::make_unique<HostPathDevice>(kCacheDevicePath, plain_root,
                                                           /*read_only=*/false,
                                                           /*atomic_writes=*/false)) ==
          VfsStatus::kSuccess);
  const std::string plain_vfs = R"(\Device\Harddisk0\Cache0\two_handles.bin)";
  REQUIRE(vfs.CreateEntryShared(plain_vfs, VfsAttributes::kNormal, nullptr) == VfsStatus::kSuccess);
  {
    std::unique_ptr<VfsFile> h1;
    std::unique_ptr<VfsFile> h2;
    REQUIRE(vfs.OpenFile(plain_vfs, VfsFileAccess::kReadWrite, &h1) == VfsStatus::kSuccess);
    REQUIRE(vfs.OpenFile(plain_vfs, VfsFileAccess::kReadWrite, &h2) == VfsStatus::kSuccess);
    std::size_t n = 0U;
    REQUIRE(h1->WriteSync(StringToBytes("AAAA"), 0U, &n) == VfsStatus::kSuccess);
    REQUIRE(h2->WriteSync(StringToBytes("BBBB"), 4U, &n) == VfsStatus::kSuccess);
    REQUIRE(h1->CommitAtomic() == VfsStatus::kSuccess);
    REQUIRE(h2->WriteSync(StringToBytes("CCCC"), 8U, &n) == VfsStatus::kSuccess);
    h1->Close();
    h2->Close();
  }
  CHECK(ReadTextFile(plain_root / "two_handles.bin") == "AAAABBBBCCCC");

  // 3. Multi-threaded 4-handle concurrent disjoint-offset writes + flushes in atomic mode.
  const std::string mt_vfs = R"(\Device\Harddisk0\Partition1\mt_disjoint.sav)";
  const std::filesystem::path mt_host = atomic_root / "mt_disjoint.sav";
  REQUIRE(vfs.CreateEntryShared(mt_vfs, VfsAttributes::kNormal, nullptr) == VfsStatus::kSuccess);
  {
    constexpr std::size_t k_num_handles = 4U;
    constexpr std::size_t k_slice_bytes = 64U;
    std::vector<std::unique_ptr<VfsFile>> handles(k_num_handles);
    for (std::size_t i = 0U; i < k_num_handles; ++i) {
      REQUIRE(vfs.OpenFile(mt_vfs, VfsFileAccess::kReadWrite, &handles[i]) == VfsStatus::kSuccess);
    }

    std::atomic<bool> go{false};
    std::atomic<int> writer_failures{0};
    std::vector<std::thread> writers;
    writers.reserve(k_num_handles);
    for (std::size_t idx = 0U; idx < k_num_handles; ++idx) {
      writers.emplace_back([&, idx]() {
        while (!go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        std::array<std::byte, k_slice_bytes> slice{};
        slice.fill(static_cast<std::byte>(0x20U + idx));
        const std::uint64_t offset = static_cast<std::uint64_t>(idx) * k_slice_bytes;
        for (int iter = 0; iter < 25; ++iter) {
          std::size_t written = 0U;
          if (handles[idx]->WriteSync(slice, offset, &written) != VfsStatus::kSuccess ||
              written != k_slice_bytes) {
            writer_failures.fetch_add(1, std::memory_order_relaxed);
          }
          if ((iter % 5) == 0 && handles[idx]->Flush() != VfsStatus::kSuccess) {
            writer_failures.fetch_add(1, std::memory_order_relaxed);
          }
        }
        handles[idx]->Close();
      });
    }
    go.store(true, std::memory_order_release);
    for (auto& t : writers) {
      t.join();
    }
    CHECK(writer_failures.load() == 0);

    const std::string final_bytes = ReadTextFile(mt_host);
    REQUIRE(final_bytes.size() == k_num_handles * k_slice_bytes);
    for (std::size_t idx = 0U; idx < k_num_handles; ++idx) {
      const char expected = static_cast<char>(0x20U + idx);
      for (std::size_t j = 0U; j < k_slice_bytes; ++j) {
        CHECK(final_bytes[(idx * k_slice_bytes) + j] == expected);
      }
    }
  }

  // Verify zero leftover .xello_tmp.* staging siblings remain on disk.
  for (const auto& dir_ent : std::filesystem::directory_iterator(atomic_root)) {
    CHECK(dir_ent.path().filename().string().find(".xello_tmp.") == std::string::npos);
  }
}

// ============================================================================
// BUG-14(3): FsyncHostDirectory & WriteHostFileAtomic O_NOFOLLOW Symlink Rejection
// ============================================================================

TEST_CASE("FsyncHostDirectory and WriteHostFileAtomic reject symlink directory components",
          "[vfs][hardening]") {
  ScopedTempDir tmp;
  const std::filesystem::path outside_dir = tmp.path() / "outside";
  const std::filesystem::path outside_nested = outside_dir / "nested";
  const std::filesystem::path outside_victim = outside_dir / "victim.txt";
  const std::filesystem::path root_dir = tmp.path() / "fsync_root";
  const std::filesystem::path real_sub = root_dir / "real_sub";
  std::filesystem::create_directories(outside_nested);
  std::filesystem::create_directories(real_sub);
  WriteTextFile(outside_victim, "UNTOUCHED_VICTIM");

  // Symlink directory components (both final and intermediate).
  const std::filesystem::path link_dir = root_dir / "link_to_outside";
  const std::filesystem::path nested_link_dir = real_sub / "link_leaf";
  const std::filesystem::path link_file = root_dir / "link_victim.txt";
  std::filesystem::create_symlink(outside_dir, link_dir);
  std::filesystem::create_symlink(outside_nested, nested_link_dir);
  std::filesystem::create_symlink(outside_victim, link_file);

  // 1. Standalone FsyncHostDirectory(path): real directories succeed; symlinks fail with
  //    kAccessDenied (final symlink, trailing-slash symlink, intermediate symlink, "..").
  CHECK(FsyncHostDirectory(root_dir) == VfsStatus::kSuccess);
  CHECK(FsyncHostDirectory(real_sub) == VfsStatus::kSuccess);
  CHECK(FsyncHostDirectory(link_dir) == VfsStatus::kAccessDenied);
  CHECK(FsyncHostDirectory(std::filesystem::path(link_dir.string() + "/")) ==
        VfsStatus::kAccessDenied);
  CHECK(FsyncHostDirectory(link_dir / "nested") == VfsStatus::kAccessDenied);
  CHECK(FsyncHostDirectory(nested_link_dir) == VfsStatus::kAccessDenied);
  CHECK(FsyncHostDirectory(root_dir / ".." / "outside") == VfsStatus::kAccessDenied);
  CHECK(FsyncHostDirectory(link_file) == VfsStatus::kAccessDenied);

  // 2. Pinned root_fd_ FsyncDirectory / FsyncHostDirectory(root_fd, rel): strictly O_NOFOLLOW.
  HostPathDevice dev(kHarddiskPartition1Path, root_dir, /*read_only=*/false);
  REQUIRE(dev.Mount() == VfsStatus::kSuccess);
  CHECK(dev.FsyncDirectory("") == VfsStatus::kSuccess);
  CHECK(dev.FsyncDirectory("real_sub") == VfsStatus::kSuccess);
  CHECK(dev.FsyncDirectory("link_to_outside") == VfsStatus::kAccessDenied);
  CHECK(dev.FsyncDirectory("link_to_outside/nested") == VfsStatus::kAccessDenied);
  CHECK(dev.FsyncDirectory("real_sub/link_leaf") == VfsStatus::kAccessDenied);
  CHECK(dev.FsyncDirectory("../outside") == VfsStatus::kInvalidPath);

  CHECK(FsyncHostDirectory(dev.root_fd(), "") == VfsStatus::kSuccess);
  CHECK(FsyncHostDirectory(dev.root_fd(), "real_sub") == VfsStatus::kSuccess);
  CHECK(FsyncHostDirectory(dev.root_fd(), "link_to_outside") == VfsStatus::kAccessDenied);
  CHECK(FsyncHostDirectory(dev.root_fd(), "link_to_outside/nested") == VfsStatus::kAccessDenied);
  CHECK(FsyncHostDirectory(dev.root_fd(), "../outside") == VfsStatus::kInvalidPath);

  // 3. WriteHostFileAtomic must also reject symlink parent components and symlink targets.
  CHECK(WriteHostFileAtomic(link_dir / "escaped.bin", StringToBytes("BAD")) ==
        VfsStatus::kAccessDenied);
  CHECK(WriteHostFileAtomic(link_dir / "nested" / "escaped2.bin", StringToBytes("BAD")) ==
        VfsStatus::kAccessDenied);
  CHECK(WriteHostFileAtomic(link_file, StringToBytes("CLOBBER")) == VfsStatus::kAccessDenied);
  CHECK(!std::filesystem::exists(outside_dir / "escaped.bin"));
  CHECK(!std::filesystem::exists(outside_nested / "escaped2.bin"));
  CHECK(ReadTextFile(outside_victim) == "UNTOUCHED_VICTIM");
}

}  // namespace xello::vfs
