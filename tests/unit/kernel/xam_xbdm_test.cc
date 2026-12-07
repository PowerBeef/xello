// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/cvar.h"
#include "xello/base/endian.h"
#include "xello/base/logging.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/hid/input_system.h"
#include "xello/hid/xinput_state.h"
#include "xello/kernel/content_manager.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/profile_manager.h"
#include "xello/kernel/xam.h"
#include "xello/kernel/xbdm.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xevent.h"
#include "xello/kernel/xex_headers.h"
#include "xello/kernel/xex_module.h"
#include "xello/kernel/xfile.h"
#include "xello/kernel/xnotify_listener.h"
#include "xello/kernel/xthread.h"
#include "xello/memory/memory.h"
#include "xello/net/mac_network_system.h"
#include "xello/net/network_system.h"
#include "xello/vfs/host_path_device.h"
#include "xello/vfs/stfs_container_device.h"
#include "xello/vfs/virtual_file_system.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <span>
#include <spdlog/sinks/base_sink.h>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace xello::kernel;
using namespace xello::kernel::xam;
using namespace xello::kernel::xbdm;

class TempDirGuard {
 public:
  explicit TempDirGuard(std::string_view prefix) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    static std::atomic<std::uint64_t> counter{0U};
    const std::uint64_t seq = counter.fetch_add(1U, std::memory_order_relaxed);
    path_ = std::filesystem::temp_directory_path() /
            (std::string(prefix) + "_" + std::to_string(now) + "_" + std::to_string(seq));
    std::filesystem::create_directories(path_);
  }

  ~TempDirGuard() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  TempDirGuard(const TempDirGuard&) = delete;
  TempDirGuard& operator=(const TempDirGuard&) = delete;

  [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

 private:
  std::filesystem::path path_;
};

class CapturingLogSink final : public spdlog::sinks::base_sink<std::mutex> {
 public:
  [[nodiscard]] std::vector<std::string> Messages() const {
    std::scoped_lock lock(msgs_mutex_);
    return messages_;
  }

 protected:
  void sink_it_(const spdlog::details::log_msg& msg) override {
    std::scoped_lock lock(msgs_mutex_);
    messages_.emplace_back(msg.payload.data(), msg.payload.size());
  }
  void flush_() override {}

 private:
  mutable std::mutex msgs_mutex_;
  std::vector<std::string> messages_;
};

// Minimal single-file synthetic STFS/PIRS container builder compatible with StfsContainerDevice.
void WriteMinimalSyntheticStfs(const std::filesystem::path& out_path, xello::vfs::StfsMagic magic,
                               std::uint32_t title_id, std::uint32_t content_type,
                               std::string_view display_name, std::string_view inner_filename,
                               std::string_view payload) {
  constexpr std::uint64_t k_block = 4096ULL;
  constexpr std::uint32_t k_header_size = 0xAD0EU;
  constexpr std::uint64_t k_aligned_hdr = 0xB000ULL;
  // Backing layout (read-only shift=0):
  //   backing 0: L0 hash table
  //   backing 1: data block 0 (file table)
  //   backing 2: data block 1 (file payload, <= 4096 B)
  std::vector<std::uint8_t> image(static_cast<std::size_t>(k_aligned_hdr + (3ULL * k_block)), 0U);

  const auto write_be16 = [](std::uint8_t* p, std::uint16_t v) {
    xello::base::StoreBigEndian<std::uint16_t>(p, v);
  };
  const auto write_be24 = [](std::uint8_t* p, std::uint32_t v) {
    p[0] = static_cast<std::uint8_t>((v >> 16U) & 0xFFU);
    p[1] = static_cast<std::uint8_t>((v >> 8U) & 0xFFU);
    p[2] = static_cast<std::uint8_t>(v & 0xFFU);
  };
  const auto write_be32 = [](std::uint8_t* p, std::uint32_t v) {
    xello::base::StoreBigEndian<std::uint32_t>(p, v);
  };
  const auto write_be64 = [](std::uint8_t* p, std::uint64_t v) {
    xello::base::StoreBigEndian<std::uint64_t>(p, v);
  };
  const auto write_le16 = [](std::uint8_t* p, std::uint16_t v) {
    const std::uint32_t uv = v;
    p[0] = static_cast<std::uint8_t>(uv & 0xFFU);
    p[1] = static_cast<std::uint8_t>((uv >> 8U) & 0xFFU);
  };
  const auto write_le24 = [](std::uint8_t* p, std::uint32_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xFFU);
    p[1] = static_cast<std::uint8_t>((v >> 8U) & 0xFFU);
    p[2] = static_cast<std::uint8_t>((v >> 16U) & 0xFFU);
  };

  write_be32(&image[0x000], static_cast<std::uint32_t>(magic));
  write_be32(&image[0x340], k_header_size);
  write_be32(&image[0x344], content_type);
  write_be32(&image[0x348], 2U);  // metadata version 2
  write_be64(&image[0x34C], 3ULL * k_block);
  write_be32(&image[0x360], title_id);
  write_be32(&image[0x3A9], 0U);  // STFS volume type

  std::uint8_t* vd = &image[0x379];
  vd[0] = 0x24U;
  vd[2] = 0x01U;  // read-only format
  write_le16(vd + 3, 1U);
  write_le24(vd + 5, 0U);
  write_be32(vd + 28, 2U);

  for (std::size_t i = 0U; i < display_name.size() && i < 63U; ++i) {
    write_be16(&image[0x411 + (i * 2U)], static_cast<std::uint16_t>(display_name[i]));
  }

  // L0 hash table at backing 0 (k_aligned_hdr).
  image[k_aligned_hdr + (0U * 24U) + 20U] = 0x80U;
  write_be24(&image[k_aligned_hdr + (0U * 24U) + 21U],
             xello::vfs::StfsContainerDevice::kEndOfChain);
  image[k_aligned_hdr + (1U * 24U) + 20U] = 0x80U;
  write_be24(&image[k_aligned_hdr + (1U * 24U) + 21U],
             xello::vfs::StfsContainerDevice::kEndOfChain);

  // File table in backing 1 (data block 0).
  std::uint8_t* entry = &image[k_aligned_hdr + k_block];
  const std::size_t name_len = std::min<std::size_t>(inner_filename.size(), 40U);
  std::memcpy(entry, inner_filename.data(), name_len);
  entry[0x28] = static_cast<std::uint8_t>((name_len & 0x3FU) | 0x40U);  // contiguous file
  write_le24(entry + 0x29, 1U);
  write_le24(entry + 0x2C, 1U);
  write_le24(entry + 0x2F, 1U);  // start data block = 1
  write_be16(entry + 0x32, 0xFFFFU);
  write_be32(entry + 0x34, static_cast<std::uint32_t>(payload.size()));

  // Payload in backing 2 (data block 1).
  const std::size_t copy_len = std::min<std::size_t>(payload.size(), k_block);
  std::memcpy(&image[k_aligned_hdr + (2ULL * k_block)], payload.data(), copy_len);

  std::filesystem::create_directories(out_path.parent_path());
  std::ofstream os(out_path, std::ios::binary | std::ios::trunc);
  REQUIRE(os.good());
  os.write(reinterpret_cast<const char*>(image.data()), static_cast<std::streamsize>(image.size()));
  REQUIRE(os.good());
}

struct XamTestHarness {
  xello::memory::Memory memory;
  xello::vfs::VirtualFileSystem vfs;
  xello::hid::NullInputSystem hid;
  KernelState ks;
  std::uint32_t stack_top = 0U;
  std::uint32_t scratch_base = 0U;

  void Init(const XamConfig& xam_cfg = {}, std::uint32_t title_id = 0x4D530910U) {
    REQUIRE(memory.Initialize());
    REQUIRE(hid.Initialize());

    KernelConfig kcfg{};
    kcfg.memory = &memory;
    kcfg.vfs = &vfs;
    kcfg.input_system = &hid;
    REQUIRE(ks.Initialize(kcfg));
    ks.set_title_id(title_id);
    ks.set_media_id(0x11223344U);

    const std::size_t xam_count = RegisterXamExports(ks, xam_cfg);
    const std::size_t xbdm_count = RegisterXbdmExports(ks);
    REQUIRE(xam_count >= 90U);
    REQUIRE(xbdm_count == 7U);

    // Guest stack and scratch buffers for HLE ABI dispatch tests.
    const std::uint32_t stack_base =
        memory.AllocateVirtual(0x10000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
    REQUIRE(stack_base != 0U);
    stack_top = stack_base + 0xF000U;

    scratch_base = memory.AllocateVirtual(0x20000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
    REQUIRE(scratch_base != 0U);
  }

  ~XamTestHarness() {
    ks.Shutdown();
    hid.Shutdown();
    memory.Shutdown();
  }

  [[nodiscard]] xello::cpu::ppc::PPCContext MakeContext() const {
    xello::cpu::ppc::PPCContext ctx{};
    ctx.virtual_membase = memory.virtual_membase();
    ctx.r[1] = stack_top;
    return ctx;
  }

  std::uint64_t CallByOrdinal(std::string_view lib, std::uint16_t ordinal,
                              xello::cpu::ppc::PPCContext& ctx) {
    const ExportEntry* entry = ks.export_resolver().FindExport(lib, ordinal);
    REQUIRE(entry != nullptr);
    REQUIRE(entry->implemented);
    REQUIRE(entry->hle_id != 0U);
    ks.hle_dispatcher().DispatchExternCall(
        &ctx, HleThunkDispatcher::hle_extern_id_base | static_cast<std::uint64_t>(entry->hle_id));
    return ctx.r[3];
  }

  std::uint64_t CallByName(std::string_view lib, std::string_view name,
                           xello::cpu::ppc::PPCContext& ctx) {
    const ExportEntry* entry = ks.export_resolver().FindExportByName(lib, name);
    REQUIRE(entry != nullptr);
    REQUIRE(entry->implemented);
    return CallByOrdinal(lib, entry->ordinal, ctx);
  }

  void WriteStackArg32(const xello::cpu::ppc::PPCContext& ctx, std::uint32_t arg_index,
                       std::uint32_t value) {
    REQUIRE(arg_index >= 8U);
    const auto sp = static_cast<std::uint32_t>(ctx.r[1]);
    const std::uint32_t addr =
        sp + ppc_stack_arg32_offset + ((arg_index - 8U) * ppc_stack_arg_stride);
    memory.Write<std::uint32_t>(addr, value);
  }

  void WriteUtf16Guest(std::uint32_t guest_addr, std::string_view ascii) {
    for (std::size_t i = 0U; i < ascii.size(); ++i) {
      memory.Write<std::uint16_t>(guest_addr + static_cast<std::uint32_t>(i * 2U),
                                  static_cast<std::uint16_t>(static_cast<std::uint8_t>(ascii[i])));
    }
    memory.Write<std::uint16_t>(guest_addr + static_cast<std::uint32_t>(ascii.size() * 2U), 0U);
  }

  [[nodiscard]] std::string ReadUtf16Guest(std::uint32_t guest_addr,
                                           std::size_t max_chars = 256U) const {
    std::string out;
    for (std::size_t i = 0U; i < max_chars; ++i) {
      const auto cu = memory.Read<std::uint16_t>(guest_addr + static_cast<std::uint32_t>(i * 2U));
      if (cu == 0U) {
        break;
      }
      out.push_back(static_cast<char>(cu & 0xFFU));
    }
    return out;
  }
};

}  // namespace

// ============================================================================
// 1. ProfileManager: Sign-In, Settings, Achievements, Persistence & XNotify
// ============================================================================

TEST_CASE("ProfileManager manages 4 local slots, GPD persistence, achievements, and XNotify",
          "[kernel][xam][profile]") {
  TempDirGuard tmp("xello_profile_test");

  KernelState ks;
  KernelConfig kcfg{};
  REQUIRE(ks.Initialize(kcfg));

  auto listener = MakeObject<XNotifyListener>(&ks);
  REQUIRE(listener->Initialize(x_notify_area_all));

  ProfileManager pm(&ks, tmp.path());
  CHECK(pm.profile_root() == tmp.path());

  // Slot 0 signed in locally by default.
  CHECK(pm.IsSignedIn(0U));
  CHECK(pm.GetSignInState(0U) == SignInState::kSignedInLocally);
  CHECK_FALSE(pm.IsSignedIn(1U));
  CHECK(pm.GetSignInState(1U) == SignInState::kNotSignedIn);
  CHECK(pm.GetSignInState(99U) == SignInState::kNotSignedIn);
  CHECK(pm.GetSignedInMask() == 0x1U);

  const auto p0 = pm.GetProfile(0U);
  REQUIRE(p0.has_value());
  if (p0.has_value()) {
    CHECK(p0->xuid == default_offline_xuid_base);
    CHECK(p0->gamertag == "XelloPlayer");
  }
  CHECK(pm.FindUserIndexByXuid(default_offline_xuid_base) == 0U);
  const auto p0_by_xuid = pm.GetProfileByXuid(default_offline_xuid_base);
  REQUIRE(p0_by_xuid.has_value());
  if (p0_by_xuid.has_value()) {
    CHECK(p0_by_xuid->gamertag == "XelloPlayer");
  }
  CHECK_FALSE(pm.FindUserIndexByXuid(0ULL).has_value());

  // Sign in slot 1 -> broadcasts XN_SYS_SIGNINCHANGED with mask 0x3.
  UserProfile p1 = ProfileManager::MakeDefaultProfile(1U);
  p1.gamertag = "SecondPlayerLongNameTruncated";
  REQUIRE(pm.SignIn(1U, p1));
  CHECK(pm.GetSignedInMask() == 0x3U);
  const auto p1_read = pm.GetProfile(1U);
  REQUIRE(p1_read.has_value());
  if (p1_read.has_value()) {
    CHECK(p1_read->gamertag.size() == max_gamertag_chars);
  }
  CHECK_FALSE(pm.SignIn(max_user_slots, p1));

  std::uint32_t notify_id = 0U;
  std::uint32_t notify_data = 0U;
  REQUIRE(listener->DequeueNotification(&notify_id, &notify_data));
  CHECK(notify_id == x_notify_sys_signin_changed);
  CHECK(notify_data == 0x3U);

  // Settings: default read, write all types, title-specific scoping, and XNotify.
  ProfileSetting s{};
  REQUIRE(pm.ReadSetting(0U, 0x4D530910U, setting_id_option_controller_vibration, &s));
  CHECK(s.source == SettingSource::kDefault);
  CHECK(s.int32_value == 1);

  REQUIRE(pm.WriteSetting(0U, 0x4D530910U, ProfileSetting::MakeInt32(0x10040099U, 42)));
  REQUIRE(
      pm.WriteSetting(0U, 0x4D530910U, ProfileSetting::MakeInt64(0x20080001U, 1234567890123LL)));
  REQUIRE(pm.WriteSetting(0U, 0x4D530910U, ProfileSetting::MakeFloat(0x50040001U, 3.25F)));
  REQUIRE(pm.WriteSetting(0U, 0x4D530910U, ProfileSetting::MakeDouble(0x30080001U, 6.5)));
  REQUIRE(pm.WriteSetting(0U, 0x4D530910U, ProfileSetting::MakeUnicode(0x40200001U, "Hello360")));
  REQUIRE(pm.WriteSetting(
      0U, 0x4D530910U,
      ProfileSetting::MakeBinary(setting_id_title_specific1, {0xDEU, 0xADU, 0xBEU, 0xEFU})));
  // Different title gets isolated title-specific setting.
  REQUIRE(pm.WriteSetting(0U, 0x55550001U,
                          ProfileSetting::MakeBinary(setting_id_title_specific1, {0x11U, 0x22U})));

  REQUIRE(pm.ReadSetting(0U, 0x4D530910U, setting_id_title_specific1, &s));
  CHECK(s.binary_value == std::vector<std::uint8_t>{0xDEU, 0xADU, 0xBEU, 0xEFU});
  REQUIRE(pm.ReadSetting(0U, 0x55550001U, setting_id_title_specific1, &s));
  CHECK(s.binary_value == std::vector<std::uint8_t>{0x11U, 0x22U});

  // Unset setting reports kNoValue with inferred type.
  REQUIRE(pm.ReadSetting(0U, 0x4D530910U, 0x40200099U, &s));
  CHECK(s.source == SettingSource::kNoValue);
  CHECK(s.type == SettingDataType::kUnicode);
  CHECK(DataTypeFromSettingId(0x00000001U) == SettingDataType::kContext);
  CHECK(DataTypeFromSettingId(0x70000001U) == SettingDataType::kDateTime);
  CHECK(DataTypeFromSettingId(0xF0000001U) == SettingDataType::kNull);

  // Achievements + unlock callback + gamerscore accumulation.
  int unlock_cb_hits = 0;
  pm.SetAchievementUnlockCallback([&](std::uint32_t user, const AchievementRecord& ach) {
    CHECK(user == 0U);
    CHECK(ach.unlocked);
    ++unlock_cb_hits;
  });

  AchievementRecord pre_ach{};
  pre_ach.id = 10U;
  pre_ach.title_id = 0x4D530910U;
  pre_ach.gamerscore = 25U;
  pre_ach.label = "First Lap";
  pre_ach.description = "Complete your first lap";
  pre_ach.unachieved_description = "Finish a lap to unlock";
  REQUIRE(pm.RegisterAchievement(0U, pre_ach));
  REQUIRE(pm.UnlockAchievement(0U, 0x4D530910U, 10U));
  // Duplicate unlock is idempotent (no duplicate gamerscore or callback).
  REQUIRE(pm.UnlockAchievement(0U, 0x4D530910U, 10U));
  REQUIRE(pm.UnlockAchievement(0U, 0x4D530910U, 20U, "Champion", 50U, "Win the championship"));

  CHECK(unlock_cb_hits == 2);
  const auto p0_after_ach = pm.GetProfile(0U);
  REQUIRE(p0_after_ach.has_value());
  if (p0_after_ach.has_value()) {
    CHECK(p0_after_ach->gamerscore == 75U);
  }

  REQUIRE(pm.ReadSetting(0U, 0x4D530910U, setting_id_gamercard_cred, &s));
  CHECK(s.int32_value == 75);
  REQUIRE(pm.ReadSetting(0U, 0x4D530910U, setting_id_gamercard_achievements_earned, &s));
  CHECK(s.int32_value == 2);

  const auto achs = pm.GetAchievements(0U, 0x4D530910U);
  REQUIRE(achs.size() == 2U);
  CHECK(achs[0].id == 10U);
  CHECK(achs[0].unlocked);
  CHECK(achs[1].id == 20U);
  CHECK(achs[1].gamerscore == 50U);

  // Verify GPD persistence round-trip on a fresh ProfileManager instance.
  REQUIRE(pm.SaveProfileToDisk(0U));
  ProfileManager pm_reloaded(&ks);
  pm_reloaded.SetProfileRoot(tmp.path());
  const auto p0_reloaded = pm_reloaded.GetProfile(0U);
  REQUIRE(p0_reloaded.has_value());
  if (p0_reloaded.has_value()) {
    CHECK(p0_reloaded->gamerscore == 75U);
  }
  REQUIRE(pm_reloaded.ReadSetting(0U, 0x4D530910U, 0x40200001U, &s));
  CHECK(s.unicode_value == "Hello360");
  REQUIRE(pm_reloaded.ReadSetting(0U, 0x4D530910U, setting_id_title_specific1, &s));
  CHECK(s.binary_value == std::vector<std::uint8_t>{0xDEU, 0xADU, 0xBEU, 0xEFU});
  CHECK(pm_reloaded.GetAchievements(0U, 0x4D530910U).size() == 2U);

  // SignOut slot 1 broadcasts mask 0x1.
  REQUIRE(pm.SignOut(1U));
  CHECK_FALSE(pm.SignOut(1U));
  CHECK(pm.GetSignedInMask() == 0x1U);
  REQUIRE(listener->DequeueNotificationById(x_notify_sys_signin_changed, &notify_data));
  CHECK(notify_data == 0x1U);

  ks.Shutdown();
}

// ============================================================================
// 2. ContentManager: Saves, STFS DLC Discovery/Mount, Multi-Disc, SysAssets
// ============================================================================

TEST_CASE(
    "ContentManager mounts saves, discovers/mounts STFS DLC, swaps discs, and mounts "
    "optional sysassets",
    "[kernel][xam][content]") {
  TempDirGuard tmp("xello_content_test");
  const std::filesystem::path content_dir = tmp.path() / "content";
  const std::filesystem::path dlc_dir = tmp.path() / "dlc";
  const std::filesystem::path sys_dir = tmp.path() / "SystemUpdate";

  // Build synthetic read-only STFS DLC pack nested like Forza Motorsport 4 DLC in games/dlc/.
  const std::string dlc_filename = "94C659329A894CFA993A7812251D576B679DA1894D";
  const std::filesystem::path dlc_stfs_path =
      dlc_dir / "TestRacer" / "Launch Track Pack" / "4D530910" / "00000002" / dlc_filename;
  WriteMinimalSyntheticStfs(dlc_stfs_path, xello::vfs::StfsMagic::kLive, 0x4D530910U,
                            content_type_marketplace_content, "Launch Track Pack", "track.dat",
                            "XELLO_DLC_TRACK_DATA_V1");

  // Also add a hidden dotfile and non-STFS file to verify the scanner ignores them cleanly.
  {
    std::ofstream dot(dlc_dir / ".DS_Store", std::ios::binary);
    dot << "ignored";
    std::ofstream junk(dlc_dir / "readme.txt", std::ios::binary);
    junk << "not an stfs package";
  }

  // Build synthetic optional read-only SystemUpdate directory (font + FFFE07DF PIRS pack).
  std::filesystem::create_directories(sys_dir);
  {
    std::ofstream font(sys_dir / "XenonSCLatin.xtt", std::ios::binary);
    font << "SYNTHETIC_XTT_FONT_HEADER";
  }
  WriteMinimalSyntheticStfs(sys_dir / "FFFE07DF00000001", xello::vfs::StfsMagic::kPirs, 0xFFFE07DFU,
                            0x00008000U, "ParityPack", "parity.bin", "SYNTHETIC_PIRS_PAYLOAD");

  xello::vfs::VirtualFileSystem vfs;
  KernelState ks;
  KernelConfig kcfg{};
  kcfg.vfs = &vfs;
  REQUIRE(ks.Initialize(kcfg));

  auto listener = MakeObject<XNotifyListener>(&ks);
  REQUIRE(listener->Initialize(x_notify_area_all));

  ContentManager cm(&ks, &vfs, content_dir);
  CHECK(cm.content_root() == content_dir);
  CHECK(cm.license_mask() == default_offline_license_mask);
  cm.SetLicenseMask(0x00000001U);
  CHECK(cm.license_mask() == 0x00000001U);

  // 1. Save-game create / write / read / flush / close / reopen / delete lifecycle.
  ContentPackageInfo save_info{};
  save_info.device_id = storage_device_id_hdd;
  save_info.content_type = content_type_saved_game;
  save_info.display_name = "Career Slot 1";
  save_info.file_name = "career01";

  std::uint32_t disp = 0U;
  REQUIRE(cm.CreateContent(0U, default_offline_xuid_base, 0x4D530910U, "save:", save_info,
                           content_flag_create_new, &disp) == x_error_success);
  CHECK(disp == content_disposition_new);
  CHECK(cm.IsPackageOpen("save"));
  CHECK(cm.OpenPackageCount() == 1U);

  // Duplicate open on same root name fails cleanly.
  CHECK(cm.CreateContent(0U, default_offline_xuid_base, 0x4D530910U, "save", save_info,
                         content_flag_open_always, &disp) == x_error_already_exists);

  // Write and read back a file inside `save:` via VFS.
  xello::vfs::VfsEntry* created = nullptr;
  REQUIRE(vfs.CreateEntry("save:\\progress.bin", xello::vfs::VfsAttributes::kNormal, &created) ==
          xello::vfs::VfsStatus::kSuccess);
  std::unique_ptr<xello::vfs::VfsFile> file;
  REQUIRE(vfs.OpenFile("save:\\progress.bin", xello::vfs::VfsFileAccess::kReadWrite, &file) ==
          xello::vfs::VfsStatus::kSuccess);
  const std::string save_bytes = "LAP_RECORD=59.123";
  std::size_t written = 0U;
  REQUIRE(file->WriteSync(std::as_bytes(std::span{save_bytes}), 0U, &written) ==
          xello::vfs::VfsStatus::kSuccess);
  CHECK(written == save_bytes.size());
  file->Close();

  std::vector<std::byte> read_back;
  REQUIRE(vfs.ReadFileAll("save:\\progress.bin", &read_back) == xello::vfs::VfsStatus::kSuccess);
  CHECK(std::string(reinterpret_cast<const char*>(read_back.data()), read_back.size()) ==
        save_bytes);

  CHECK(cm.FlushContent("save:") == x_error_success);
  CHECK(cm.FlushContent("missing:") == x_error_invalid_handle);

  // Deleting an open package returns sharing violation.
  CHECK(cm.DeleteContent(default_offline_xuid_base, 0x4D530910U, save_info) ==
        x_error_sharing_violation);

  bool is_creator = false;
  std::uint64_t creator_xuid = 0ULL;
  CHECK(cm.GetCreator(default_offline_xuid_base, 0x4D530910U, save_info, &is_creator,
                      &creator_xuid) == x_error_success);
  CHECK(is_creator);
  CHECK(creator_xuid == default_offline_xuid_base);

  REQUIRE(cm.CloseContent("save:") == x_error_success);
  CHECK_FALSE(cm.IsPackageOpen("save"));
  CHECK(cm.CloseContent("save:") == x_error_invalid_handle);

  // CreateNew now fails with file_exists; OpenExisting succeeds with disposition_existing.
  CHECK(cm.CreateContent(0U, default_offline_xuid_base, 0x4D530910U, "save", save_info,
                         content_flag_create_new, &disp) == x_error_file_exists);
  REQUIRE(cm.CreateContent(0U, default_offline_xuid_base, 0x4D530910U, "save", save_info,
                           content_flag_open_existing, &disp) == x_error_success);
  CHECK(disp == content_disposition_existing);
  REQUIRE(cm.CloseContent("save") == x_error_success);

  // TruncateExisting clears old file inside the save dir.
  REQUIRE(cm.CreateContent(0U, default_offline_xuid_base, 0x4D530910U, "save", save_info,
                           content_flag_truncate_existing, &disp) == x_error_success);
  CHECK(vfs.ResolvePath("save:\\progress.bin") == nullptr);
  REQUIRE(cm.CloseContent("save") == x_error_success);

  // 2. Read-only STFS DLC discovery, enumeration, and VFS mounting.
  CHECK(cm.RegisterDlcSearchDirectory(dlc_dir) == 1U);
  CHECK(cm.RegisterDlcSearchDirectory(dlc_dir) == 0U);  // Deduplicated
  CHECK(cm.DiscoveredDlcCount() == 1U);

  const auto dlc_list = cm.ListContent(default_offline_xuid_base, 0x4D530910U,
                                       content_type_marketplace_content, storage_device_id_hdd);
  REQUIRE(dlc_list.size() == 1U);
  CHECK(dlc_list[0].file_name == dlc_filename);
  CHECK(dlc_list[0].display_name == "Launch Track Pack");
  CHECK(dlc_list[0].is_stfs_package);

  REQUIRE(cm.CreateContent(0U, default_offline_xuid_base, 0x4D530910U, "dlc0:", dlc_list[0],
                           content_flag_open_existing, &disp) == x_error_success);
  CHECK(disp == content_disposition_existing);

  std::vector<std::byte> dlc_data;
  REQUIRE(vfs.ReadFileAll("dlc0:\\track.dat", &dlc_data) == xello::vfs::VfsStatus::kSuccess);
  CHECK(std::string(reinterpret_cast<const char*>(dlc_data.data()), dlc_data.size()) ==
        "XELLO_DLC_TRACK_DATA_V1");

  // External read-only STFS DLC packs cannot be deleted.
  CHECK(cm.DeleteContent(default_offline_xuid_base, 0x4D530910U, dlc_list[0]) ==
        x_error_access_denied);
  REQUIRE(cm.CloseContent("dlc0") == x_error_success);

  // Deleting closed local save succeeds.
  REQUIRE(cm.DeleteContent(default_offline_xuid_base, 0x4D530910U, save_info) == x_error_success);
  CHECK(cm.DeleteContent(default_offline_xuid_base, 0x4D530910U, save_info) ==
        x_error_file_not_found);

  // 3. Multi-disc swap callback fires XNotify events.
  const std::filesystem::path disc2_dir = tmp.path() / "disc2";
  std::filesystem::create_directories(disc2_dir);
  auto disc2 = std::make_unique<xello::vfs::HostPathDevice>(xello::vfs::kCdromDevicePath, disc2_dir,
                                                            /*read_only=*/true);
  REQUIRE(vfs.SwapDisc(std::move(disc2)) == xello::vfs::VfsStatus::kSuccess);
  CHECK(cm.disc_swap_notifications_sent() == 1U);

  std::uint32_t disc_param = 99U;
  REQUIRE(listener->DequeueNotificationById(x_notify_sys_disc_changed, &disc_param));
  CHECK(disc_param == 1U);
  std::uint32_t storage_param = 99U;
  REQUIRE(listener->DequeueNotificationById(x_notify_sys_storage_devices_changed, &storage_param));
  CHECK(storage_param == 0U);

  // 4. Optional read-only system assets mount (`sysassets:`).
  const auto missing_assets = MountOptionalSystemAssets(vfs, tmp.path() / "does_not_exist");
  CHECK_FALSE(missing_assets.mounted);

  const auto assets = MountOptionalSystemAssets(vfs, sys_dir);
  CHECK(assets.mounted);
  CHECK(assets.has_latin_font);
  CHECK(assets.mounted_pirs_packs == 1U);
  REQUIRE(assets.mounted_pack_names.size() == 1U);
  CHECK(assets.mounted_pack_names[0] == "FFFE07DF00000001");

  std::vector<std::byte> font_bytes;
  REQUIRE(vfs.ReadFileAll("sysassets:\\XenonSCLatin.xtt", &font_bytes) ==
          xello::vfs::VfsStatus::kSuccess);
  CHECK(std::string(reinterpret_cast<const char*>(font_bytes.data()), font_bytes.size()) ==
        "SYNTHETIC_XTT_FONT_HEADER");

  std::vector<std::byte> pirs_bytes;
  REQUIRE(vfs.ReadFileAll(R"(\Device\SysAssets\FFFE07DF00000001\parity.bin)", &pirs_bytes) ==
          xello::vfs::VfsStatus::kSuccess);
  CHECK(std::string(reinterpret_cast<const char*>(pirs_bytes.data()), pirs_bytes.size()) ==
        "SYNTHETIC_PIRS_PAYLOAD");

  cm.Shutdown();
  ks.Shutdown();
}

// ============================================================================
// 3. xam.xex Input Ordinals via NullInputSystem
// ============================================================================

TEST_CASE("xam.xex input ordinals round-trip virtual gamepad, rumble, and keystrokes",
          "[kernel][xam][input]") {
  XamTestHarness h;
  h.Init();

  const std::uint32_t caps_addr = h.scratch_base + 0x000U;
  const std::uint32_t state_addr = h.scratch_base + 0x100U;
  const std::uint32_t vib_addr = h.scratch_base + 0x200U;
  const std::uint32_t ks_addr = h.scratch_base + 0x300U;
  const std::uint32_t uid_ptr = h.scratch_base + 0x400U;
  const std::uint32_t ov_addr = h.scratch_base + 0x500U;

  // XamInputGetCapabilities (0x0190) & XamInputGetCapabilitiesEx (0x02AD).
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = xello::hid::xinput_flag_gamepad;
    ctx.r[5] = caps_addr;
    CHECK(h.CallByOrdinal("xam.xex", 0x0190U, ctx) == x_error_success);

    GuestXInputCapabilities caps{};
    h.memory.CopyFromGuest(&caps, caps_addr, sizeof(caps));
    CHECK(caps.type == xello::hid::xinput_devtype_gamepad);
    CHECK(caps.sub_type == xello::hid::xinput_devsubtype_gamepad);
    CHECK(caps.flags.Value() == xello::hid::xinput_caps_ffb_supported);
    CHECK(caps.gamepad.buttons.Value() == xello::hid::xinput_button_standard_mask);

    auto ctx_ex = h.MakeContext();
    ctx_ex.r[3] = 1U;
    ctx_ex.r[4] = xello::hid::user_index_any;
    ctx_ex.r[5] = 0U;
    ctx_ex.r[6] = caps_addr;
    CHECK(h.CallByOrdinal("xam.xex", 0x02ADU, ctx_ex) == x_error_success);
  }

  // Inject virtual gamepad input -> XamInputGetState (0x0191) & XamInputRawState (0x0195).
  xello::hid::XInputGamepad pad{};
  pad.buttons = static_cast<std::uint16_t>(xello::hid::xinput_button_a |
                                           xello::hid::xinput_button_right_shoulder);
  pad.left_trigger = 64U;
  pad.right_trigger = 200U;
  pad.thumb_lx = -12000;
  pad.thumb_ly = 18000;
  pad.thumb_rx = 4000;
  pad.thumb_ry = -9000;
  h.hid.SetVirtualState(0U, pad);

  {
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = state_addr;
    CHECK(h.CallByOrdinal("xam.xex", 0x0191U, ctx) == x_error_success);

    GuestXInputState gs{};
    h.memory.CopyFromGuest(&gs, state_addr, sizeof(gs));
    CHECK(gs.packet_number.Value() == 1U);
    CHECK(gs.gamepad.buttons.Value() == pad.buttons);
    CHECK(gs.gamepad.left_trigger == 64U);
    CHECK(gs.gamepad.right_trigger == 200U);
    CHECK(gs.gamepad.thumb_lx.Value() == -12000);
    CHECK(gs.gamepad.thumb_ry.Value() == -9000);

    // Disconnected slot 2 reports ERROR_DEVICE_NOT_CONNECTED.
    auto ctx_disc = h.MakeContext();
    ctx_disc.r[3] = 2U;
    ctx_disc.r[4] = 0U;
    ctx_disc.r[5] = state_addr;
    CHECK(h.CallByOrdinal("xam.xex", 0x0191U, ctx_disc) == x_error_device_not_connected);

    // Raw state.
    auto ctx_raw = h.MakeContext();
    ctx_raw.r[3] = 0U;
    ctx_raw.r[4] = state_addr;
    CHECK(h.CallByOrdinal("xam.xex", 0x0195U, ctx_raw) == x_error_success);
  }

  // XamInputSetState (0x0192) sync & overlapped rumble.
  {
    GuestXInputVibration vib{};
    vib.left_motor_speed = 0x55AAU;
    vib.right_motor_speed = 0xCC33U;
    h.memory.CopyToGuest(vib_addr, &vib, sizeof(vib));

    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = vib_addr;
    ctx.r[6] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x0192U, ctx) == x_error_success);
    CHECK(h.hid.GetLastVibration(0U).left_motor_speed == 0x55AAU);
    CHECK(h.hid.GetLastVibration(0U).right_motor_speed == 0xCC33U);

    // Overlapped SetState.
    h.memory.ZeroGuest(ov_addr, sizeof(GuestXamOverlapped));
    auto ctx_ov = h.MakeContext();
    ctx_ov.r[3] = 0U;
    ctx_ov.r[4] = 0U;
    ctx_ov.r[5] = vib_addr;
    ctx_ov.r[6] = ov_addr;
    CHECK(h.CallByOrdinal("xam.xex", 0x0192U, ctx_ov) == x_error_io_pending);
    GuestXamOverlapped ov{};
    h.memory.CopyFromGuest(&ov, ov_addr, sizeof(ov));
    CHECK(ov.result.Value() == x_error_success);
  }

  // XamInputGetKeystroke (0x0193) & XamInputGetKeystrokeEx (0x0198).
  {
    xello::hid::XInputKeystroke k1{
        .virtual_key = 0x5800U,
        .unicode = 0U,
        .flags = xello::hid::xinput_keystroke_keydown,
        .user_index = 0U,
        .hid_code = 0x1EU,
    };
    xello::hid::XInputKeystroke k2{
        .virtual_key = 0x5801U,
        .unicode = 'A',
        .flags = xello::hid::xinput_keystroke_keyup,
        .user_index = 0U,
        .hid_code = 0x1FU,
    };
    h.hid.PushVirtualKeystroke(k1);
    h.hid.PushVirtualKeystroke(k2);

    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = ks_addr;
    CHECK(h.CallByOrdinal("xam.xex", 0x0193U, ctx) == x_error_success);
    GuestXInputKeystroke gk{};
    h.memory.CopyFromGuest(&gk, ks_addr, sizeof(gk));
    CHECK(gk.virtual_key.Value() == 0x5800U);
    CHECK(gk.hid_code == 0x1EU);

    // KeystrokeEx writes back matched user index to *uid_ptr.
    h.memory.Write<std::uint32_t>(uid_ptr, xello::hid::user_index_any);
    auto ctx_ex = h.MakeContext();
    ctx_ex.r[3] = uid_ptr;
    ctx_ex.r[4] = 0U;
    ctx_ex.r[5] = ks_addr;
    CHECK(h.CallByOrdinal("xam.xex", 0x0198U, ctx_ex) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(uid_ptr) == 0U);
    h.memory.CopyFromGuest(&gk, ks_addr, sizeof(gk));
    CHECK(gk.virtual_key.Value() == 0x5801U);
    CHECK(gk.unicode.Value() == 'A');

    // Empty queue returns kEmpty (0x10D2).
    auto ctx_empty = h.MakeContext();
    ctx_empty.r[3] = 0U;
    ctx_empty.r[4] = 0U;
    ctx_empty.r[5] = ks_addr;
    CHECK(h.CallByOrdinal("xam.xex", 0x0193U, ctx_empty) ==
          static_cast<std::uint32_t>(xello::hid::InputResult::kEmpty));
  }

  // Autobind + inactivity processing + reset inactivity.
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x0194U, ctx) == x_error_success);
    CHECK_FALSE(GetXamState(h.ks).input_autobind_enabled());

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x01A0U, ctx) == x_error_success);
    CHECK_FALSE(GetXamState(h.ks).inactivity_processing_enabled());

    ctx = h.MakeContext();
    CHECK(h.CallByOrdinal("xam.xex", 0x01A1U, ctx) == x_error_success);
    CHECK(GetXamState(h.ks).inactivity_reset_count() == 1U);
    CHECK(GetXamState(h.ks).last_activity_timestamp_ns() > 0U);
  }

  // Null input system fails gracefully with ERROR_DEVICE_NOT_CONNECTED.
  h.ks.SetInputSystem(nullptr);
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = state_addr;
    CHECK(h.CallByOrdinal("xam.xex", 0x0191U, ctx) == x_error_device_not_connected);
  }
}

// ============================================================================
// 4. xam.xex User, Profile Settings & Achievement/Stats Enumerator Ordinals
// ============================================================================

TEST_CASE("xam.xex user ordinals handle XUID, signin info, profile settings, and enumerators",
          "[kernel][xam][user]") {
  XamTestHarness h;
  h.Init();

  const std::uint32_t xuid_addr = h.scratch_base + 0x000U;
  const std::uint32_t name_addr = h.scratch_base + 0x020U;
  const std::uint32_t info_addr = h.scratch_base + 0x080U;
  const std::uint32_t out_u32_addr = h.scratch_base + 0x100U;

  // XamUserGetXUID, XamUserGetSigninState, XamUserGetName, XamUserGetSigninInfo,
  // XamUserGetIndexFromXUID, XamUserCheckPrivilege, XamUserAreUsersFriends, MembershipTier.
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0x7U;
    ctx.r[5] = xuid_addr;
    CHECK(h.CallByName("xam.xex", "XamUserGetXUID", ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint64_t>(xuid_addr) == default_offline_xuid_base);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    CHECK(h.CallByName("xam.xex", "XamUserGetSigninState", ctx) ==
          static_cast<std::uint32_t>(SignInState::kSignedInLocally));

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = name_addr;
    ctx.r[5] = 32U;
    CHECK(h.CallByName("xam.xex", "XamUserGetName", ctx) == x_error_success);
    CHECK(ReadGuestString(h.memory, name_addr, 32U) == "XelloPlayer");

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = info_addr;
    CHECK(h.CallByName("xam.xex", "XamUserGetSigninInfo", ctx) == x_error_success);
    GuestXUserSigninInfo info{};
    h.memory.CopyFromGuest(&info, info_addr, sizeof(info));
    CHECK(info.xuid.Value() == default_offline_xuid_base);
    CHECK(info.signin_state.Value() == static_cast<std::uint32_t>(SignInState::kSignedInLocally));
    CHECK(std::string(info.name) == "XelloPlayer");

    ctx = h.MakeContext();
    ctx.r[3] = default_offline_xuid_base;
    ctx.r[4] = 0U;
    ctx.r[5] = out_u32_addr;
    CHECK(h.CallByName("xam.xex", "XamUserGetIndexFromXUID", ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(out_u32_addr) == 0U);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0xFEU;
    ctx.r[5] = out_u32_addr;
    CHECK(h.CallByName("xam.xex", "XamUserCheckPrivilege", ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(out_u32_addr) == 1U);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    ctx.r[6] = out_u32_addr;
    ctx.r[7] = 0U;
    CHECK(h.CallByName("xam.xex", "XamUserAreUsersFriends", ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(out_u32_addr) == 0U);

    ctx = h.MakeContext();
    ctx.r[3] = default_offline_xuid_base;
    CHECK(h.CallByName("xam.xex", "XamUserGetMembershipTierFromXUID", ctx) ==
          static_cast<std::uint32_t>(MembershipTier::kSilver));

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    CHECK(h.CallByName("xam.xex", "XamUserGetMembershipTier", ctx) ==
          static_cast<std::uint32_t>(MembershipTier::kSilver));
  }

  // XamUserWriteProfileSettings + XamUserReadProfileSettings (including Unicode & Binary blobs).
  {
    const std::uint32_t write_arr_addr = h.scratch_base + 0x1000U;
    const std::uint32_t str_payload_addr = h.scratch_base + 0x1400U;
    const std::uint32_t bin_payload_addr = h.scratch_base + 0x1500U;
    h.WriteUtf16Guest(str_payload_addr, "RacerOne");
    const std::array<std::uint8_t, 4> bin_bytes = {0xAAU, 0xBBU, 0xCCU, 0xDDU};
    h.memory.CopyToGuest(bin_payload_addr, bin_bytes.data(), bin_bytes.size());

    std::array<GuestXUserProfileSetting, 3> write_settings{};
    write_settings[0].setting_id = setting_id_gamer_difficulty;
    write_settings[0].data.type = static_cast<std::uint8_t>(SettingDataType::kInt32);
    write_settings[0].data.value.s32 = 3;

    write_settings[1].setting_id = 0x40200010U;
    write_settings[1].data.type = static_cast<std::uint8_t>(SettingDataType::kUnicode);
    write_settings[1].data.value.unicode.size = 18U;
    write_settings[1].data.value.unicode.ptr = str_payload_addr;

    write_settings[2].setting_id = setting_id_title_specific1;
    write_settings[2].data.type = static_cast<std::uint8_t>(SettingDataType::kBinary);
    write_settings[2].data.value.binary.size = 4U;
    write_settings[2].data.value.binary.ptr = bin_payload_addr;

    h.memory.CopyToGuest(write_arr_addr, write_settings.data(), sizeof(write_settings));

    auto wctx = h.MakeContext();
    wctx.r[3] = 0x4D530910U;
    wctx.r[4] = 0U;
    wctx.r[5] = 3U;
    wctx.r[6] = write_arr_addr;
    wctx.r[7] = 0U;
    CHECK(h.CallByName("xam.xex", "XamUserWriteProfileSettings", wctx) == x_error_success);

    // Query required size first (buffer_ptr = 0 -> ERROR_INSUFFICIENT_BUFFER).
    const std::uint32_t ids_addr = h.scratch_base + 0x1800U;
    const std::uint32_t sz_addr = h.scratch_base + 0x1840U;
    const std::uint32_t read_buf_addr = h.scratch_base + 0x2000U;
    h.memory.Write<std::uint32_t>(ids_addr + 0U, setting_id_gamer_difficulty);
    h.memory.Write<std::uint32_t>(ids_addr + 4U, 0x40200010U);
    h.memory.Write<std::uint32_t>(ids_addr + 8U, setting_id_title_specific1);
    h.memory.Write<std::uint32_t>(sz_addr, 0U);

    auto rctx = h.MakeContext();
    rctx.r[3] = 0x4D530910U;
    rctx.r[4] = 0U;
    rctx.r[5] = 0U;
    rctx.r[6] = 0U;
    rctx.r[7] = 3U;
    rctx.r[8] = ids_addr;
    rctx.r[9] = sz_addr;
    rctx.r[10] = 0U;
    h.WriteStackArg32(rctx, 8U, 0U);
    CHECK(h.CallByName("xam.xex", "XamUserReadProfileSettings", rctx) ==
          x_error_insufficient_buffer);
    const auto needed = h.memory.Read<std::uint32_t>(sz_addr);
    REQUIRE(needed >
            sizeof(GuestXUserReadProfileSettingsResult) + (3U * sizeof(GuestXUserProfileSetting)));

    // Read full settings payload with sufficient buffer.
    rctx = h.MakeContext();
    rctx.r[3] = 0x4D530910U;
    rctx.r[4] = 0U;
    rctx.r[5] = 0U;
    rctx.r[6] = 0U;
    rctx.r[7] = 3U;
    rctx.r[8] = ids_addr;
    rctx.r[9] = sz_addr;
    rctx.r[10] = read_buf_addr;
    h.WriteStackArg32(rctx, 8U, 0U);
    CHECK(h.CallByName("xam.xex", "XamUserReadProfileSettings", rctx) == x_error_success);

    GuestXUserReadProfileSettingsResult res_hdr{};
    h.memory.CopyFromGuest(&res_hdr, read_buf_addr, sizeof(res_hdr));
    CHECK(res_hdr.settings_count.Value() == 3U);

    std::array<GuestXUserProfileSetting, 3> out_settings{};
    h.memory.CopyFromGuest(out_settings.data(), res_hdr.settings_ptr.Value(), sizeof(out_settings));
    CHECK(out_settings[0].data.value.s32.Value() == 3);
    CHECK(h.ReadUtf16Guest(out_settings[1].data.value.unicode.ptr.Value()) == "RacerOne");
    std::array<std::uint8_t, 4> out_bin{};
    h.memory.CopyFromGuest(out_bin.data(), out_settings[2].data.value.binary.ptr.Value(), 4U);
    CHECK(out_bin == bin_bytes);
  }

  // Achievement & Stats enumerators via XamEnumerate.
  {
    auto& pm = GetXamState(h.ks).profile_manager();
    REQUIRE(pm.UnlockAchievement(0U, 0x4D530910U, 7U, "Apex Hunter", 30U, "Hit every apex"));

    const std::uint32_t buf_sz_ptr = h.scratch_base + 0x3000U;
    const std::uint32_t handle_ptr = h.scratch_base + 0x3004U;
    const std::uint32_t enum_buf = h.scratch_base + 0x3100U;
    const std::uint32_t items_ret_ptr = h.scratch_base + 0x3008U;

    auto ctx = h.MakeContext();
    ctx.r[3] = 0x4D530910U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0ULL;
    ctx.r[6] = 0x7U;
    ctx.r[7] = 0U;
    ctx.r[8] = 4U;
    ctx.r[9] = buf_sz_ptr;
    ctx.r[10] = handle_ptr;
    CHECK(h.CallByName("xam.xex", "XamUserCreateAchievementEnumerator", ctx) == x_error_success);
    const auto ach_handle = h.memory.Read<std::uint32_t>(handle_ptr);
    const auto ach_buf_size = h.memory.Read<std::uint32_t>(buf_sz_ptr);
    REQUIRE(ach_handle != x_invalid_handle_value);
    REQUIRE(ach_buf_size >= sizeof(GuestXAchievementDetails));

    auto ectx = h.MakeContext();
    ectx.r[3] = ach_handle;
    ectx.r[4] = 0U;
    ectx.r[5] = enum_buf;
    ectx.r[6] = ach_buf_size;
    ectx.r[7] = items_ret_ptr;
    ectx.r[8] = 0U;
    CHECK(h.CallByName("xam.xex", "XamEnumerate", ectx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(items_ret_ptr) == 1U);

    GuestXAchievementDetails det{};
    h.memory.CopyFromGuest(&det, enum_buf, sizeof(det));
    CHECK(det.id.Value() == 7U);
    CHECK(det.gamerscore.Value() == 30U);
    CHECK(h.ReadUtf16Guest(det.label_ptr.Value()) == "Apex Hunter");
    CHECK(h.ReadUtf16Guest(det.description_ptr.Value()) == "Hit every apex");

    // Second enumerate reaches end.
    ectx = h.MakeContext();
    ectx.r[3] = ach_handle;
    ectx.r[4] = 0U;
    ectx.r[5] = enum_buf;
    ectx.r[6] = ach_buf_size;
    ectx.r[7] = items_ret_ptr;
    ectx.r[8] = 0U;
    CHECK(h.CallByName("xam.xex", "XamEnumerate", ectx) == x_error_no_more_files);
    CHECK(h.ks.object_table().RemoveHandle(ach_handle) == x_status_success);

    // Stats enumerator returns empty offline enumeration cleanly.
    auto sctx = h.MakeContext();
    sctx.r[3] = 0x4D530910U;
    sctx.r[4] = 0U;
    sctx.r[5] = 4U;
    sctx.r[8] = buf_sz_ptr;
    sctx.r[9] = handle_ptr;
    CHECK(h.CallByName("xam.xex", "XamUserCreateStatsEnumerator", sctx) == x_error_success);
    const auto stats_handle = h.memory.Read<std::uint32_t>(handle_ptr);
    REQUIRE(stats_handle != x_invalid_handle_value);

    ectx = h.MakeContext();
    ectx.r[3] = stats_handle;
    ectx.r[4] = 0U;
    ectx.r[5] = enum_buf;
    ectx.r[6] = 256U;
    ectx.r[7] = items_ret_ptr;
    ectx.r[8] = 0U;
    CHECK(h.CallByName("xam.xex", "XamEnumerate", ectx) == x_error_no_more_files);
    CHECK(h.ks.object_table().RemoveHandle(stats_handle) == x_status_success);
  }
}

// ============================================================================
// 5. xam.xex Content & Enumerator Ordinals
// ============================================================================

TEST_CASE("xam.xex content ordinals create, enumerate, mount, flush, close, and query devices",
          "[kernel][xam][content]") {
  TempDirGuard tmp("xello_xam_content_test");
  XamConfig cfg{};
  cfg.content_root = tmp.path() / "saves";
  cfg.license_mask = 0xFACEB00CU;

  XamTestHarness h;
  h.Init(cfg, 0x4D530910U);

  const std::uint32_t root_str = h.scratch_base + 0x000U;
  const std::uint32_t cdata_addr = h.scratch_base + 0x040U;
  const std::uint32_t disp_ptr = h.scratch_base + 0x200U;
  const std::uint32_t lic_ptr = h.scratch_base + 0x204U;
  const std::uint32_t ov_addr = h.scratch_base + 0x220U;
  const std::uint32_t dev_data_addr = h.scratch_base + 0x300U;
  const std::uint32_t dev_name_addr = h.scratch_base + 0x500U;

  (void)WriteGuestString(h.memory, root_str, "save", 32U);
  GuestXContentData cdata{};
  cdata.device_id = storage_device_id_hdd;
  cdata.content_type = content_type_saved_game;
  h.memory.CopyToGuest(cdata_addr, &cdata, sizeof(cdata));
  h.WriteUtf16Guest(
      cdata_addr + static_cast<std::uint32_t>(offsetof(GuestXContentData, display_name)),
      "Main Save");
  (void)WriteGuestString(
      h.memory, cdata_addr + static_cast<std::uint32_t>(offsetof(GuestXContentData, file_name)),
      "main_save", content_max_file_name_chars);

  // XamContentCreateEx with stack overlapped arg.
  h.memory.ZeroGuest(ov_addr, sizeof(GuestXamOverlapped));
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = root_str;
    ctx.r[5] = cdata_addr;
    ctx.r[6] = content_flag_create_always;
    ctx.r[7] = disp_ptr;
    ctx.r[8] = lic_ptr;
    ctx.r[9] = 0U;
    ctx.r[10] = 0ULL;
    h.WriteStackArg32(ctx, 8U, ov_addr);
    CHECK(h.CallByName("xam.xex", "XamContentCreateEx", ctx) == x_error_io_pending);
    CHECK(h.memory.Read<std::uint32_t>(disp_ptr) == content_disposition_new);
    CHECK(h.memory.Read<std::uint32_t>(lic_ptr) == 0xFACEB00CU);

    auto ov_ctx = h.MakeContext();
    ov_ctx.r[3] = ov_addr;
    ov_ctx.r[4] = 0U;
    ov_ctx.r[5] = 0U;
    CHECK(h.CallByName("xam.xex", "XamGetOverlappedResult", ov_ctx) == x_error_success);
  }

  // XamContentFlush, XamContentGetCreator, XamContentClose.
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = root_str;
    ctx.r[4] = 0U;
    CHECK(h.CallByName("xam.xex", "XamContentFlush", ctx) == x_error_success);

    const std::uint32_t is_creator_ptr = h.scratch_base + 0x260U;
    const std::uint32_t creator_xuid_ptr = h.scratch_base + 0x268U;
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = cdata_addr;
    ctx.r[5] = is_creator_ptr;
    ctx.r[6] = creator_xuid_ptr;
    ctx.r[7] = 0U;
    CHECK(h.CallByName("xam.xex", "XamContentGetCreator", ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(is_creator_ptr) == 1U);
    CHECK(h.memory.Read<std::uint64_t>(creator_xuid_ptr) == default_offline_xuid_base);

    ctx = h.MakeContext();
    ctx.r[3] = root_str;
    ctx.r[4] = 0U;
    CHECK(h.CallByName("xam.xex", "XamContentClose", ctx) == x_error_success);
  }

  // XamContentCreateEnumerator + XamEnumerate + XamContentDelete.
  {
    const std::uint32_t sz_ptr = h.scratch_base + 0x600U;
    const std::uint32_t h_ptr = h.scratch_base + 0x604U;
    const std::uint32_t cnt_ptr = h.scratch_base + 0x608U;
    const std::uint32_t enum_buf = h.scratch_base + 0x1000U;

    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = storage_device_id_hdd;
    ctx.r[5] = content_type_saved_game;
    ctx.r[6] = 0U;
    ctx.r[7] = 4U;
    ctx.r[8] = sz_ptr;
    ctx.r[9] = h_ptr;
    CHECK(h.CallByName("xam.xex", "XamContentCreateEnumerator", ctx) == x_error_success);
    const auto enum_h = h.memory.Read<std::uint32_t>(h_ptr);
    const auto buf_sz = h.memory.Read<std::uint32_t>(sz_ptr);

    auto ectx = h.MakeContext();
    ectx.r[3] = enum_h;
    ectx.r[4] = 0U;
    ectx.r[5] = enum_buf;
    ectx.r[6] = buf_sz;
    ectx.r[7] = cnt_ptr;
    ectx.r[8] = 0U;
    CHECK(h.CallByName("xam.xex", "XamEnumerate", ectx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(cnt_ptr) == 1U);

    GuestXContentData out_item{};
    h.memory.CopyFromGuest(&out_item, enum_buf, sizeof(out_item));
    CHECK(std::string(out_item.file_name) == "main_save");
    CHECK(h.ks.object_table().RemoveHandle(enum_h) == x_status_success);

    // Delete save via ordinal.
    auto dctx = h.MakeContext();
    dctx.r[3] = 0U;
    dctx.r[4] = cdata_addr;
    dctx.r[5] = 0U;
    CHECK(h.CallByName("xam.xex", "XamContentDelete", dctx) == x_error_success);
  }

  // Device state / data / name / license mask / device enumerator / generic enumerator handle.
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = storage_device_id_hdd;
    ctx.r[4] = 0U;
    CHECK(h.CallByName("xam.xex", "XamContentGetDeviceState", ctx) == x_error_success);

    ctx = h.MakeContext();
    ctx.r[3] = storage_device_id_hdd;
    ctx.r[4] = dev_data_addr;
    CHECK(h.CallByName("xam.xex", "XamContentGetDeviceData", ctx) == x_error_success);
    GuestXDeviceData dd{};
    h.memory.CopyFromGuest(&dd, dev_data_addr, sizeof(dd));
    CHECK(dd.device_id.Value() == storage_device_id_hdd);
    CHECK(dd.device_type.Value() == storage_device_type_hdd);
    CHECK(dd.total_bytes.Value() > 0U);

    ctx = h.MakeContext();
    ctx.r[3] = storage_device_id_hdd;
    ctx.r[4] = dev_name_addr;
    ctx.r[5] = 64U;
    CHECK(h.CallByName("xam.xex", "XamContentGetDeviceName", ctx) == x_error_success);
    CHECK(h.ReadUtf16Guest(dev_name_addr) == "Hard Drive");

    ctx = h.MakeContext();
    ctx.r[3] = lic_ptr;
    ctx.r[4] = 0U;
    CHECK(h.CallByName("xam.xex", "XamContentGetLicenseMask", ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(lic_ptr) == 0xFACEB00CU);

    // Generic XamCreateEnumeratorHandle + XamGetPrivateEnumStructureFromHandle.
    const std::uint32_t gen_h_ptr = h.scratch_base + 0x700U;
    const std::uint32_t priv_ptr = h.scratch_base + 0x704U;
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0xFEU;
    ctx.r[5] = 1U;
    ctx.r[6] = 2U;
    ctx.r[7] = 64U;  // extra_size
    ctx.r[8] = 4U;
    ctx.r[9] = 0U;
    ctx.r[10] = gen_h_ptr;
    CHECK(h.CallByName("xam.xex", "XamCreateEnumeratorHandle", ctx) == x_error_success);
    const auto gen_h = h.memory.Read<std::uint32_t>(gen_h_ptr);
    REQUIRE(gen_h != x_invalid_handle_value);

    ctx = h.MakeContext();
    ctx.r[3] = gen_h;
    ctx.r[4] = priv_ptr;
    CHECK(h.CallByName("xam.xex", "XamGetPrivateEnumStructureFromHandle", ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(priv_ptr) != 0U);
    CHECK(h.ks.object_table().RemoveHandle(gen_h) == x_status_success);
  }
}

// ============================================================================
// 6. xam.xex Notify, UI, Overlapped, Memory, Loader & Task Ordinals
// ============================================================================

TEST_CASE("xam.xex notify, UI dialogs, overlapped, alloc, loader, and tasks work end-to-end",
          "[kernel][xam][misc]") {
  XamTestHarness h;
  h.Init();

  // 1. XamNotifyCreateListener + XNotifyGetNext + Position/Delay UI.
  std::uint32_t listener_handle = 0U;
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = x_notify_area_all;
    listener_handle =
        static_cast<std::uint32_t>(h.CallByName("xam.xex", "XamNotifyCreateListener", ctx));
    REQUIRE(listener_handle != 0U);

    ctx = h.MakeContext();
    ctx.r[3] = 2U;
    CHECK(h.CallByName("xam.xex", "XNotifyPositionUI", ctx) == x_error_success);
    CHECK(GetXamState(h.ks).notify_ui_position() == 2U);

    ctx = h.MakeContext();
    ctx.r[3] = 500U;
    CHECK(h.CallByName("xam.xex", "XNotifyDelayUI", ctx) == x_error_success);
    CHECK(GetXamState(h.ks).notify_ui_delay_ms() == 500U);
  }

  // 2. XamShowMessageBoxUI + XEvent + XamGetOverlappedResult + XGetOverlappedExtendedError.
  {
    auto ev = MakeObject<XEvent>(&h.ks);
    REQUIRE(ev->Initialize(EventType::kNotificationEvent, false));
    std::uint32_t ev_handle = 0U;
    REQUIRE(h.ks.object_table().AddHandle(ev, &ev_handle) == x_status_success);

    const std::uint32_t title_addr = h.scratch_base + 0x000U;
    const std::uint32_t text_addr = h.scratch_base + 0x080U;
    const std::uint32_t btn0_addr = h.scratch_base + 0x100U;
    const std::uint32_t btn1_addr = h.scratch_base + 0x140U;
    const std::uint32_t btn_arr_addr = h.scratch_base + 0x180U;
    const std::uint32_t res_addr = h.scratch_base + 0x1C0U;
    const std::uint32_t ov_addr = h.scratch_base + 0x200U;
    const std::uint32_t out_len_addr = h.scratch_base + 0x240U;

    h.WriteUtf16Guest(title_addr, "Confirm");
    h.WriteUtf16Guest(text_addr, "Save progress?");
    h.WriteUtf16Guest(btn0_addr, "No");
    h.WriteUtf16Guest(btn1_addr, "Yes");
    h.memory.Write<std::uint32_t>(btn_arr_addr + 0U, btn0_addr);
    h.memory.Write<std::uint32_t>(btn_arr_addr + 4U, btn1_addr);

    GuestXamOverlapped ov_init{};
    ov_init.result = x_status_pending;
    ov_init.event = ev_handle;
    h.memory.CopyToGuest(ov_addr, &ov_init, sizeof(ov_init));

    // Pending overlapped returns ERROR_IO_INCOMPLETE before completion.
    {
      auto check_pending = h.MakeContext();
      check_pending.r[3] = ov_addr;
      check_pending.r[4] = out_len_addr;
      check_pending.r[5] = 0U;
      CHECK(h.CallByName("xam.xex", "XamGetOverlappedResult", check_pending) ==
            x_error_io_incomplete);
    }

    // Headless auto-dismiss selects focus_button (1 = "Yes") and signals KEVENT!
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = title_addr;
    ctx.r[5] = text_addr;
    ctx.r[6] = 2U;
    ctx.r[7] = btn_arr_addr;
    ctx.r[8] = 1U;  // focus_button
    ctx.r[9] = 0U;
    ctx.r[10] = res_addr;
    h.WriteStackArg32(ctx, 8U, ov_addr);
    CHECK(h.CallByName("xam.xex", "XamShowMessageBoxUI", ctx) == x_error_io_pending);
    CHECK(ev->QueryState() != 0);

    GuestMessageBoxResult mb_res{};
    h.memory.CopyFromGuest(&mb_res, res_addr, sizeof(mb_res));
    CHECK(mb_res.button_pressed.Value() == 1U);

    auto ov_ctx = h.MakeContext();
    ov_ctx.r[3] = ov_addr;
    ov_ctx.r[4] = out_len_addr;
    ov_ctx.r[5] = 1U;
    CHECK(h.CallByName("xam.xex", "XamGetOverlappedResult", ov_ctx) == x_error_success);

    auto ext_ctx = h.MakeContext();
    ext_ctx.r[3] = ov_addr;
    CHECK(h.CallByName("xam.xex", "XGetOverlappedExtendedError", ext_ctx) == x_error_success);

    // Listener receives initial XN_SYS_SIGNINCHANGED(signed_in_mask=1) from
    // XamNotifyCreateListener, followed by XN_SYS_UI(1) and XN_SYS_UI(0) from XamShowMessageBoxUI.
    const std::uint32_t out_id_addr = h.scratch_base + 0x260U;
    const std::uint32_t out_param_addr = h.scratch_base + 0x264U;
    auto nctx = h.MakeContext();
    nctx.r[3] = listener_handle;
    nctx.r[4] = 0U;
    nctx.r[5] = out_id_addr;
    nctx.r[6] = out_param_addr;
    CHECK(h.CallByName("xam.xex", "XNotifyGetNext", nctx) == 1ULL);
    CHECK(h.memory.Read<std::uint32_t>(out_id_addr) == x_notify_sys_signin_changed);
    CHECK(h.memory.Read<std::uint32_t>(out_param_addr) == 1U);

    nctx = h.MakeContext();
    nctx.r[3] = listener_handle;
    nctx.r[4] = 0U;
    nctx.r[5] = out_id_addr;
    nctx.r[6] = out_param_addr;
    CHECK(h.CallByName("xam.xex", "XNotifyGetNext", nctx) == 1ULL);
    CHECK(h.memory.Read<std::uint32_t>(out_id_addr) == x_notify_sys_ui);
    CHECK(h.memory.Read<std::uint32_t>(out_param_addr) == 1U);

    nctx = h.MakeContext();
    nctx.r[3] = listener_handle;
    nctx.r[4] = x_notify_sys_ui;
    nctx.r[5] = out_id_addr;
    nctx.r[6] = out_param_addr;
    CHECK(h.CallByName("xam.xex", "XNotifyGetNext", nctx) == 1ULL);
    CHECK(h.memory.Read<std::uint32_t>(out_param_addr) == 0U);

    CHECK(h.ks.object_table().RemoveHandle(ev_handle) == x_status_success);
  }

  // 3. Pluggable UI callback + Keyboard, DeviceSelector, Signin, GamerCard, Achievements,
  // DirtyDisc.
  {
    int callback_calls = 0;
    GetXamState(h.ks).SetUiCallback([&](const UiDialogRequest& req) {
      ++callback_calls;
      UiDialogResponse r{};
      r.selected_device_id = storage_device_id_mu;
      r.text_result = "CustomName";
      if (req.kind == UiDialogKind::kKeyboard) {
        CHECK(req.title == "Enter Name");
      }
      return r;
    });

    const std::uint32_t k_title = h.scratch_base + 0x400U;
    const std::uint32_t k_out = h.scratch_base + 0x480U;
    h.WriteUtf16Guest(k_title, "Enter Name");

    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    ctx.r[6] = k_title;
    ctx.r[7] = 0U;
    ctx.r[8] = k_out;
    ctx.r[9] = 32U;
    ctx.r[10] = 0U;
    CHECK(h.CallByName("xam.xex", "XamShowKeyboardUI", ctx) == x_error_success);
    CHECK(h.ReadUtf16Guest(k_out) == "CustomName");

    const std::uint32_t dev_out = h.scratch_base + 0x520U;
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = content_type_saved_game;
    ctx.r[5] = 0U;
    ctx.r[6] = 4096ULL;
    ctx.r[7] = dev_out;
    ctx.r[8] = 0U;
    CHECK(h.CallByName("xam.xex", "XamShowDeviceSelectorUI", ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(dev_out) == storage_device_id_mu);

    ctx = h.MakeContext();
    ctx.r[3] = 1U;
    ctx.r[4] = 0U;
    CHECK(h.CallByName("xam.xex", "XamShowSigninUI", ctx) == x_error_success);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = default_offline_xuid_base;
    CHECK(h.CallByName("xam.xex", "XamShowGamerCardUIForXUID", ctx) == x_error_success);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    CHECK(h.CallByName("xam.xex", "XamShowAchievementsUI", ctx) == x_error_success);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    CHECK(h.CallByName("xam.xex", "XamShowDirtyDiscErrorUI", ctx) == x_error_success);
    CHECK(callback_calls == 6);
  }

  // 4. XamAlloc/Free, SystemVersion, ExecutionId, Locale/Language, CurrentTitleId.
  {
    const std::uint32_t out_ptr = h.scratch_base + 0x600U;
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 256U;
    ctx.r[5] = out_ptr;
    CHECK(h.CallByName("xam.xex", "XamAlloc", ctx) == x_error_success);
    const auto allocated = h.memory.Read<std::uint32_t>(out_ptr);
    REQUIRE(allocated != 0U);

    ctx = h.MakeContext();
    ctx.r[3] = allocated;
    CHECK(h.CallByName("xam.xex", "XamFree", ctx) == x_error_success);

    ctx = h.MakeContext();
    CHECK(h.CallByName("xam.xex", "XamGetSystemVersion", ctx) != 0U);

    ctx = h.MakeContext();
    ctx.r[3] = out_ptr;
    CHECK(h.CallByName("xam.xex", "XamGetExecutionId", ctx) == x_error_success);
    const auto exec_ptr = h.memory.Read<std::uint32_t>(out_ptr);
    REQUIRE(exec_ptr != 0U);
    Xex2RawExecutionInfo exec{};
    h.memory.CopyFromGuest(&exec, exec_ptr, sizeof(exec));
    CHECK(exec.title_id.Value() == 0x4D530910U);
    CHECK(exec.media_id.Value() == 0x11223344U);

    ctx = h.MakeContext();
    CHECK(h.CallByName("xam.xex", "XamGetLocale", ctx) == default_country_us);
    ctx = h.MakeContext();
    CHECK(h.CallByName("xam.xex", "XamGetLanguage", ctx) == default_language_english);
    ctx = h.MakeContext();
    CHECK(h.CallByName("xam.xex", "XamGetCurrentTitleId", ctx) == 0x4D530910U);
  }

  // 5. Launch data & Task lifecycle & Title launch/termination.
  {
    const std::uint32_t ld_src = h.scratch_base + 0x700U;
    const std::uint32_t ld_dst = h.scratch_base + 0x740U;
    const std::uint32_t ld_sz = h.scratch_base + 0x780U;
    const std::string payload = "LAUNCH_PAYLOAD_42";
    h.memory.CopyToGuest(ld_src, payload.data(), payload.size());

    auto ctx = h.MakeContext();
    ctx.r[3] = ld_sz;
    CHECK(h.CallByName("xam.xex", "XamLoaderGetLaunchDataSize", ctx) == x_error_not_found);

    ctx = h.MakeContext();
    ctx.r[3] = ld_src;
    ctx.r[4] = static_cast<std::uint32_t>(payload.size());
    CHECK(h.CallByName("xam.xex", "XamLoaderSetLaunchData", ctx) == x_error_success);

    ctx = h.MakeContext();
    ctx.r[3] = ld_sz;
    CHECK(h.CallByName("xam.xex", "XamLoaderGetLaunchDataSize", ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(ld_sz) == payload.size());

    ctx = h.MakeContext();
    ctx.r[3] = ld_dst;
    ctx.r[4] = 64U;
    CHECK(h.CallByName("xam.xex", "XamLoaderGetLaunchData", ctx) == x_error_success);
    std::string got(payload.size(), '\0');
    h.memory.CopyFromGuest(got.data(), ld_dst, got.size());
    CHECK(got == payload);

    // XamTaskSchedule / XamTaskShouldExit / XamTaskCancel / XamTaskCloseHandle.
    const std::uint32_t task_h_ptr = h.scratch_base + 0x790U;
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    ctx.r[6] = task_h_ptr;
    CHECK(h.CallByName("xam.xex", "XamTaskSchedule", ctx) == x_error_success);
    const auto task_h = h.memory.Read<std::uint32_t>(task_h_ptr);
    REQUIRE(task_h != x_invalid_handle_value);

    ctx = h.MakeContext();
    ctx.r[3] = task_h;
    CHECK(h.CallByName("xam.xex", "XamTaskShouldExit", ctx) == 0ULL);

    ctx = h.MakeContext();
    ctx.r[3] = task_h;
    CHECK(h.CallByName("xam.xex", "XamTaskCancel", ctx) == x_error_success);

    ctx = h.MakeContext();
    ctx.r[3] = task_h;
    CHECK(h.CallByName("xam.xex", "XamTaskShouldExit", ctx) == 1ULL);

    ctx = h.MakeContext();
    ctx.r[3] = task_h;
    CHECK(h.CallByName("xam.xex", "XamTaskCloseHandle", ctx) == x_error_success);

    // LaunchTitle records target path and requests termination.
    const std::uint32_t path_addr = h.scratch_base + 0x800U;
    (void)WriteGuestString(h.memory, path_addr, "game:\\multiplayer.xex", 64U);
    ctx = h.MakeContext();
    ctx.r[3] = path_addr;
    ctx.r[4] = 0U;
    CHECK(h.CallByName("xam.xex", "XamLoaderLaunchTitle", ctx) == x_error_success);
    CHECK(GetXamState(h.ks).GetLaunchTitleRequest().target_path == "game:\\multiplayer.xex");
    CHECK(h.ks.IsTitleTerminationRequested());
  }
}

// ============================================================================
// 7. xam.xex Offline XNet & Winsock Stubs
// ============================================================================

TEST_CASE("xam.xex offline XNet and Winsock stubs behave deterministically without network",
          "[kernel][xam][net]") {
  XamTestHarness h;
  h.Init();

  const std::uint32_t wsa_addr = h.scratch_base + 0x000U;
  const std::uint32_t xnaddr_addr = h.scratch_base + 0x200U;
  const std::uint32_t rand_addr = h.scratch_base + 0x300U;
  const std::uint32_t qos_out_ptr = h.scratch_base + 0x400U;

  // Startup / Cleanup.
  auto ctx = h.MakeContext();
  ctx.r[3] = 1U;
  ctx.r[4] = 0U;
  CHECK(h.CallByName("xam.xex", "NetDll_XNetStartup", ctx) == x_error_success);
  CHECK(GetXamState(h.ks).xnet_ref_count() == 1U);

  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  ctx.r[4] = 0x0202U;
  ctx.r[5] = wsa_addr;
  CHECK(h.CallByName("xam.xex", "NetDll_WSAStartup", ctx) == x_error_success);
  GuestWsaData wsa{};
  h.memory.CopyFromGuest(&wsa, wsa_addr, sizeof(wsa));
  CHECK(wsa.version.Value() == 0x0202U);
  CHECK(GetXamState(h.ks).wsa_ref_count() == 1U);

  // Offline link status MUST be 0.
  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  CHECK(h.CallByName("xam.xex", "NetDll_XNetGetEthernetLinkStatus", ctx) == 0ULL);

  // Title XNADDR populates loopback and returns STATIC.
  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  ctx.r[4] = xnaddr_addr;
  CHECK(h.CallByName("xam.xex", "NetDll_XNetGetTitleXnAddr", ctx) == 0x00000004ULL);
  GuestXnAddr addr{};
  h.memory.CopyFromGuest(&addr, xnaddr_addr, sizeof(addr));
  CHECK(addr.ina.Value() == 0x7F000001U);

  // InAddrToXnAddr resolves local loopback and fails for remote IPs.
  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  ctx.r[4] = 0x7F000001U;
  ctx.r[5] = xnaddr_addr;
  ctx.r[6] = 0U;
  CHECK(h.CallByName("xam.xex", "NetDll_XNetInAddrToXnAddr", ctx) == x_error_success);

  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  ctx.r[4] = 0x08080808U;
  ctx.r[5] = xnaddr_addr;
  ctx.r[6] = 0U;
  CHECK(h.CallByName("xam.xex", "NetDll_XNetInAddrToXnAddr", ctx) == 11001ULL);

  // Connect status reports LOST (3).
  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  ctx.r[4] = 0x08080808U;
  CHECK(h.CallByName("xam.xex", "NetDll_XNetGetConnectStatus", ctx) == 3ULL);

  // XNetRandom writes random bytes.
  h.memory.ZeroGuest(rand_addr, 32U);
  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  ctx.r[4] = rand_addr;
  ctx.r[5] = 32U;
  CHECK(h.CallByName("xam.xex", "NetDll_XNetRandom", ctx) == x_error_success);
  std::array<std::uint8_t, 32> rnd{};
  h.memory.CopyFromGuest(rnd.data(), rand_addr, rnd.size());
  bool any_nonzero = false;
  for (const std::uint8_t b : rnd) {
    if (b != 0U) {
      any_nonzero = true;
      break;
    }
  }
  CHECK(any_nonzero);

  // QoS Listen / Lookup (signals event & allocates XNQOS) / Release.
  auto qos_ev = MakeObject<XEvent>(&h.ks);
  REQUIRE(qos_ev->Initialize(EventType::kNotificationEvent, false));
  std::uint32_t qos_ev_h = 0U;
  REQUIRE(h.ks.object_table().AddHandle(qos_ev, &qos_ev_h) == x_status_success);

  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  CHECK(h.CallByName("xam.xex", "NetDll_XNetQosListen", ctx) == x_error_success);

  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  h.WriteStackArg32(ctx, 10U, qos_ev_h);
  h.WriteStackArg32(ctx, 11U, qos_out_ptr);
  CHECK(h.CallByName("xam.xex", "NetDll_XNetQosLookup", ctx) == x_error_success);
  CHECK(qos_ev->IsSignaled());
  const auto qos_guest_ptr = h.memory.Read<std::uint32_t>(qos_out_ptr);
  REQUIRE(qos_guest_ptr != 0U);

  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  ctx.r[4] = qos_guest_ptr;
  CHECK(h.CallByName("xam.xex", "NetDll_XNetQosRelease", ctx) == x_error_success);

  // NetDll_XNetQosServiceLookup (ordinal 0x0047 / 71): completes with 1 XNQOSINFO entry,
  // signals hEvent (even when low bit is set), and frees cleanly via NetDll_XNetQosRelease.
  CHECK(qos_ev->Reset() == 1);
  CHECK(!qos_ev->IsSignaled());
  h.memory.Write<std::uint32_t>(qos_out_ptr, 0U);
  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  ctx.r[4] = 0U;
  ctx.r[5] = qos_ev_h | 1U;
  ctx.r[6] = qos_out_ptr;
  CHECK(h.CallByOrdinal("xam.xex", 0x0047U, ctx) == x_error_success);
  CHECK(qos_ev->IsSignaled());
  const auto svc_qos_ptr = h.memory.Read<std::uint32_t>(qos_out_ptr);
  REQUIRE(svc_qos_ptr != 0U);
  CHECK(h.memory.Read<std::uint32_t>(svc_qos_ptr + 0U) == 1U);  // probes_count
  CHECK(h.memory.Read<std::uint32_t>(svc_qos_ptr + 4U) == 0U);  // probes_pending
  CHECK((h.memory.Read<std::uint8_t>(svc_qos_ptr + 8U) & xello::net::xnet_qos_flag_valid) != 0U);

  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  ctx.r[4] = svc_qos_ptr;
  CHECK(h.CallByName("xam.xex", "NetDll_XNetQosRelease", ctx) == x_error_success);

  // Null ppxnqos returns WSAEINVAL cleanly.
  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  ctx.r[4] = 0U;
  ctx.r[5] = 0U;
  ctx.r[6] = 0U;
  CHECK(h.CallByName("xam.xex", "NetDll_XNetQosServiceLookup", ctx) ==
        static_cast<std::uint32_t>(xello::net::wsa_einval));

  CHECK(h.ks.object_table().RemoveHandle(qos_ev_h) == x_status_success);

  // Socket stubs fail cleanly and populate WSAGetLastError.
  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  CHECK(h.CallByName("xam.xex", "NetDll_socket", ctx) == 0xFFFFFFFFULL);
  ctx = h.MakeContext();
  CHECK(h.CallByName("xam.xex", "NetDll_WSAGetLastError", ctx) == 10050ULL);

  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  ctx.r[4] = 0xFFFFFFFFU;
  CHECK(static_cast<std::int32_t>(h.CallByName("xam.xex", "NetDll_closesocket", ctx)) == -1);
  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  ctx.r[4] = 1U;
  CHECK(h.CallByName("xam.xex", "NetDll_closesocket", ctx) == x_error_success);

  for (const std::string_view fn : {"NetDll_setsockopt", "NetDll_ioctlsocket", "NetDll_bind",
                                    "NetDll_connect", "NetDll_send", "NetDll_recv"}) {
    ctx = h.MakeContext();
    ctx.r[3] = 1U;
    CHECK(static_cast<std::int32_t>(h.CallByName("xam.xex", fn, ctx)) == -1);
  }

  const std::uint32_t fd_set_addr = h.scratch_base + 0x450U;
  h.memory.Write<std::uint32_t>(fd_set_addr, 3U);
  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  ctx.r[4] = 1U;
  ctx.r[5] = fd_set_addr;
  ctx.r[6] = 0U;
  ctx.r[7] = 0U;
  ctx.r[8] = 0U;
  CHECK(h.CallByName("xam.xex", "NetDll_select", ctx) == 0ULL);
  CHECK(h.memory.Read<std::uint32_t>(fd_set_addr) == 0U);

  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  CHECK(h.CallByName("xam.xex", "NetDll_WSACleanup", ctx) == x_error_success);
  CHECK(GetXamState(h.ks).wsa_ref_count() == 0U);

  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  CHECK(h.CallByName("xam.xex", "NetDll_XNetCleanup", ctx) == x_error_success);
  CHECK(GetXamState(h.ks).xnet_ref_count() == 0U);
}

// ============================================================================
// 8. xbdm.xex Devkit Stubs & Zero-Leak Repeated Boot/Shutdown Lifecycle
// ============================================================================

TEST_CASE("xbdm.xex devkit stubs and clean KernelState shutdown lifecycle", "[kernel][xbdm]") {
  xello::base::InitLogging({});
  auto sink = std::make_shared<CapturingLogSink>();
  xello::base::AddLogSink(sink);

  {
    XamTestHarness h;
    h.Init();

    // DmIsDebuggerPresent -> 0.
    auto ctx = h.MakeContext();
    CHECK(h.CallByOrdinal("xbdm.xex", 0x0015U, ctx) == 0ULL);

    // DmSendNotificationString -> logs to kernel os_log/spdlog.
    const std::uint32_t msg_addr = h.scratch_base + 0x000U;
    (void)WriteGuestString(h.memory, msg_addr, "XBDM_TELEMETRY_PING", 64U);
    ctx = h.MakeContext();
    ctx.r[3] = msg_addr;
    CHECK(h.CallByOrdinal("xbdm.xex", 0x0024U, ctx) == xbdm_noerr);

    bool found_log = false;
    for (const std::string& m : sink->Messages()) {
      if (m.find("XBDM_TELEMETRY_PING") != std::string::npos) {
        found_log = true;
        break;
      }
    }
    CHECK(found_log);

    // DmMapDevkitDrive -> maps devkit: symlink in VFS.
    ctx = h.MakeContext();
    CHECK(h.CallByOrdinal("xbdm.xex", 0x008DU, ctx) == xbdm_noerr);
    CHECK(h.vfs.ResolveSymbolicLinks("devkit:\\test.bin") ==
          R"(\Device\Harddisk0\Partition1\test.bin)");

    // DmGetXbeInfo -> fills GuestDmXbeInfo.
    const std::uint32_t xbe_info_addr = h.scratch_base + 0x100U;
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = xbe_info_addr;
    CHECK(h.CallByOrdinal("xbdm.xex", 0x0010U, ctx) == xbdm_noerr);
    GuestDmXbeInfo info{};
    h.memory.CopyFromGuest(&info, xbe_info_addr, sizeof(info));
    CHECK(std::string(info.launch_path) == "game:\\default.xex");
    CHECK(info.stack_size.Value() == default_thread_stack_size);

    // DmRegisterCommandProcessor & DmSetProfilingOptions.
    const std::uint32_t prefix_addr = h.scratch_base + 0x240U;
    (void)WriteGuestString(h.memory, prefix_addr, "XELLO", 16U);
    ctx = h.MakeContext();
    ctx.r[3] = prefix_addr;
    ctx.r[4] = 0x82001000U;
    CHECK(h.CallByOrdinal("xbdm.xex", 0x001EU, ctx) == xbdm_noerr);

    ctx = h.MakeContext();
    ctx.r[3] = 0x1U;
    CHECK(h.CallByOrdinal("xbdm.xex", 0x005AU, ctx) == xbdm_noerr);

    // DmCaptureStackBackTrace -> captures ctx.lr in slot 0 and zeroes remaining slots.
    const std::uint32_t bt_addr = h.scratch_base + 0x300U;
    h.memory.Write<std::uint32_t>(bt_addr + 0U, 0xDEAD0000U);
    h.memory.Write<std::uint32_t>(bt_addr + 4U, 0xDEAD0004U);
    ctx = h.MakeContext();
    ctx.lr = 0x82004444ULL;
    ctx.r[3] = 2U;
    ctx.r[4] = bt_addr;
    CHECK(h.CallByOrdinal("xbdm.xex", 0x0052U, ctx) == xbdm_noerr);
    CHECK(h.memory.Read<std::uint32_t>(bt_addr + 0U) == 0x82004444U);
    CHECK(h.memory.Read<std::uint32_t>(bt_addr + 4U) == 0U);

    // Clean KernelState::Shutdown() automatically unbinds XamState with zero handle/object leaks.
    REQUIRE(FindXamState(h.ks) != nullptr);
    h.ks.Shutdown();
    CHECK(FindXamState(h.ks) == nullptr);
    CHECK(h.ks.object_table().ActiveHandleCount() == 0U);
    CHECK(h.ks.object_table().ActiveObjectCount() == 0U);
  }

  xello::base::ClearExtraLogSinks();
}

// ============================================================================
// 9. Extended Ordinals, Async Overlapped, UTF-16BE & Error-Path Coverage
// ============================================================================

TEST_CASE("xam.xex extended ordinals, async overlapped paths, UTF-16BE, and error handling",
          "[kernel][xam]") {
  TempDirGuard tmp("xello_extended_test");
  XamTestHarness h;
  XamConfig xcfg{};
  xcfg.content_root = tmp.path() / "content";
  xcfg.profile_root = tmp.path() / "profiles";
  xcfg.dlc_search_dirs.push_back(tmp.path() / "dlc");
  h.Init(xcfg);

  const std::uint32_t ov_addr = h.scratch_base + 0x0000U;
  const std::uint32_t res_ptr = h.scratch_base + 0x0040U;
  const std::uint32_t buf_addr = h.scratch_base + 0x0100U;
  const std::uint32_t aux_addr = h.scratch_base + 0x1000U;

  // --- A. Input error paths & overlapped XamInputSetState + null HID ---
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;  // null capabilities out
    CHECK(h.CallByName("xam.xex", "XamInputGetCapabilities", ctx) == x_error_invalid_parameter);

    ctx = h.MakeContext();
    ctx.r[3] = 2U;  // disconnected slot
    ctx.r[4] = 0U;
    ctx.r[5] = buf_addr;
    CHECK(h.CallByName("xam.xex", "XamInputGetCapabilities", ctx) == x_error_device_not_connected);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    CHECK(h.CallByName("xam.xex", "XamInputGetState", ctx) == x_error_invalid_parameter);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;  // null vibration
    ctx.r[6] = 0U;
    CHECK(h.CallByName("xam.xex", "XamInputSetState", ctx) == x_error_invalid_parameter);

    // XamInputSetState with overlapped + null vibration -> pending with error.
    h.memory.ZeroGuest(ov_addr, sizeof(GuestXamOverlapped));
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    ctx.r[6] = ov_addr;
    CHECK(h.CallByName("xam.xex", "XamInputSetState", ctx) == x_error_io_pending);
    auto octx = h.MakeContext();
    octx.r[3] = ov_addr;
    octx.r[4] = res_ptr;
    octx.r[5] = 0U;
    CHECK(h.CallByName("xam.xex", "XamGetOverlappedResult", octx) == x_error_invalid_parameter);

    // XamInputSetState on disconnected slot with overlapped.
    GuestXInputVibration vib{};
    vib.left_motor_speed = 1000U;
    h.memory.CopyToGuest(buf_addr, &vib, sizeof(vib));
    h.memory.ZeroGuest(ov_addr, sizeof(GuestXamOverlapped));
    ctx = h.MakeContext();
    ctx.r[3] = 2U;
    ctx.r[4] = 0U;
    ctx.r[5] = buf_addr;
    ctx.r[6] = ov_addr;
    CHECK(h.CallByName("xam.xex", "XamInputSetState", ctx) == x_error_io_pending);

    // Keystroke empty + invalid params.
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    CHECK(h.CallByName("xam.xex", "XamInputGetKeystroke", ctx) == x_error_invalid_parameter);
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = buf_addr;
    CHECK(h.CallByName("xam.xex", "XamInputGetKeystroke", ctx) ==
          static_cast<std::uint32_t>(xello::hid::InputResult::kEmpty));
    ctx = h.MakeContext();
    ctx.r[3] = 0U;  // null user_index_ptr
    ctx.r[4] = 0U;
    ctx.r[5] = buf_addr;
    CHECK(h.CallByName("xam.xex", "XamInputGetKeystrokeEx", ctx) == x_error_invalid_parameter);
    h.memory.Write<std::uint32_t>(aux_addr, 0U);
    ctx = h.MakeContext();
    ctx.r[3] = aux_addr;
    ctx.r[4] = 0U;
    ctx.r[5] = buf_addr;
    CHECK(h.CallByName("xam.xex", "XamInputGetKeystrokeEx", ctx) ==
          static_cast<std::uint32_t>(xello::hid::InputResult::kEmpty));

    // Raw state with null output pointer.
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    CHECK(h.CallByName("xam.xex", "XamInputRawState", ctx) == x_error_invalid_parameter);
  }

  // --- B. User ordinals: all setting types, XamUserReadProfileSettingsEx, TitlesPlayed, errors ---
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = 2U;  // unsigned-in
    ctx.r[4] = 0U;
    ctx.r[5] = aux_addr;
    CHECK(h.CallByName("xam.xex", "XamUserGetXUID", ctx) ==
          SignExtendStatus(0x80070000U | x_error_no_such_user));
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    CHECK(h.CallByName("xam.xex", "XamUserGetXUID", ctx) ==
          SignExtendStatus(0x80070000U | x_error_invalid_parameter));

    ctx = h.MakeContext();
    ctx.r[3] = 2U;
    ctx.r[4] = buf_addr;
    ctx.r[5] = 16U;
    CHECK(h.CallByName("xam.xex", "XamUserGetName", ctx) == x_error_no_such_user);
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    CHECK(h.CallByName("xam.xex", "XamUserGetName", ctx) == x_error_invalid_parameter);

    ctx = h.MakeContext();
    ctx.r[3] = 2U;
    ctx.r[4] = 0U;
    ctx.r[5] = buf_addr;
    CHECK(h.CallByName("xam.xex", "XamUserGetSigninInfo", ctx) ==
          SignExtendStatus(0x80070000U | x_error_no_such_user));
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    CHECK(h.CallByName("xam.xex", "XamUserGetSigninInfo", ctx) ==
          SignExtendStatus(0x80070000U | x_error_invalid_parameter));

    ctx = h.MakeContext();
    ctx.r[3] = 0x12345ULL;  // unknown XUID
    ctx.r[4] = 0U;
    ctx.r[5] = aux_addr;
    CHECK(h.CallByName("xam.xex", "XamUserGetIndexFromXUID", ctx) == x_error_no_such_user);
    ctx = h.MakeContext();
    ctx.r[3] = default_offline_xuid_base;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    CHECK(h.CallByName("xam.xex", "XamUserGetIndexFromXUID", ctx) == x_error_invalid_parameter);

    // CheckPrivilege with user_index_any (0xFF), unsigned-in, and invalid ptr.
    ctx = h.MakeContext();
    ctx.r[3] = user_index_any;
    ctx.r[4] = 252U;
    ctx.r[5] = aux_addr;
    CHECK(h.CallByName("xam.xex", "XamUserCheckPrivilege", ctx) == x_error_success);
    ctx = h.MakeContext();
    ctx.r[3] = 2U;
    ctx.r[4] = 252U;
    ctx.r[5] = aux_addr;
    CHECK(h.CallByName("xam.xex", "XamUserCheckPrivilege", ctx) == x_error_no_such_user);
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 252U;
    ctx.r[5] = 0U;
    CHECK(h.CallByName("xam.xex", "XamUserCheckPrivilege", ctx) == x_error_invalid_parameter);

    // AreUsersFriends with overlapped + invalid ptr.
    h.memory.ZeroGuest(ov_addr, sizeof(GuestXamOverlapped));
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    ctx.r[6] = aux_addr;
    ctx.r[7] = ov_addr;
    CHECK(h.CallByName("xam.xex", "XamUserAreUsersFriends", ctx) == x_error_io_pending);

    // Membership tier on unsigned-in slot & unknown XUID.
    ctx = h.MakeContext();
    ctx.r[3] = 2U;
    CHECK(h.CallByName("xam.xex", "XamUserGetMembershipTier", ctx) ==
          static_cast<std::uint32_t>(MembershipTier::kNone));
    ctx = h.MakeContext();
    ctx.r[3] = 0x999999ULL;
    CHECK(h.CallByName("xam.xex", "XamUserGetMembershipTierFromXUID", ctx) ==
          static_cast<std::uint32_t>(MembershipTier::kNone));

    // Write & Read ALL profile setting data types (Int64, Float, Double, DateTime, Context,
    // multi-byte UTF-8 Unicode) via XamUserWriteProfileSettings + XamUserReadProfileSettingsEx
    // with overlapped & XUID lookup!
    const std::uint32_t ids_addr = h.scratch_base + 0x2000U;
    const std::uint32_t settings_in_addr = h.scratch_base + 0x2100U;
    const std::uint32_t u16_str_addr = h.scratch_base + 0x2400U;
    const std::uint32_t xuid_list_addr = h.scratch_base + 0x2500U;
    const std::uint32_t read_sz_addr = h.scratch_base + 0x2520U;
    const std::uint32_t read_buf_addr = h.scratch_base + 0x2600U;

    // Write a UTF-16BE string containing ASCII + 2-byte UTF-8 (U+00E9 'é') + 3-byte (U+20AC '€').
    h.memory.Write<std::uint16_t>(u16_str_addr + 0U, 'A');
    h.memory.Write<std::uint16_t>(u16_str_addr + 2U, 0x00E9U);
    h.memory.Write<std::uint16_t>(u16_str_addr + 4U, 0x20ACU);
    h.memory.Write<std::uint16_t>(u16_str_addr + 6U, 0U);

    std::array<GuestXUserProfileSetting, 6> in_s{};
    in_s[0].setting_id = 0x20080010U;  // Int64
    in_s[0].data.type = static_cast<std::uint8_t>(SettingDataType::kInt64);
    in_s[0].data.value.s64 = 0x0102030405060708LL;
    in_s[1].setting_id = 0x50040010U;  // Float
    in_s[1].data.type = static_cast<std::uint8_t>(SettingDataType::kFloat);
    in_s[1].data.value.f32 = 2.5F;
    in_s[2].setting_id = 0x30080010U;  // Double
    in_s[2].data.type = static_cast<std::uint8_t>(SettingDataType::kDouble);
    in_s[2].data.value.f64 = 9.75;
    in_s[3].setting_id = 0x70080010U;  // DateTime
    in_s[3].data.type = static_cast<std::uint8_t>(SettingDataType::kDateTime);
    in_s[3].data.value.filetime = 132000000000000000ULL;
    in_s[4].setting_id = 0x00040010U;  // Context
    in_s[4].data.type = static_cast<std::uint8_t>(SettingDataType::kContext);
    in_s[4].data.value.s32 = 77;
    in_s[5].setting_id = 0x40200010U;  // Unicode (multi-byte UTF-8 round-trip)
    in_s[5].data.type = static_cast<std::uint8_t>(SettingDataType::kUnicode);
    in_s[5].data.value.unicode.size = 8U;
    in_s[5].data.value.unicode.ptr = u16_str_addr;
    h.memory.CopyToGuest(settings_in_addr, in_s.data(), sizeof(in_s));

    // Async write with overlapped: (title_id, user_index, count, settings_ptr, overlapped_ptr).
    h.memory.ZeroGuest(ov_addr, sizeof(GuestXamOverlapped));
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 6U;
    ctx.r[6] = settings_in_addr;
    ctx.r[7] = ov_addr;
    CHECK(h.CallByName("xam.xex", "XamUserWriteProfileSettings", ctx) == x_error_io_pending);

    // Write invalid params (null ptr / unsigned-in).
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 2U;
    ctx.r[5] = 1U;
    ctx.r[6] = settings_in_addr;
    ctx.r[7] = 0U;
    CHECK(h.CallByName("xam.xex", "XamUserWriteProfileSettings", ctx) == x_error_no_such_user);
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 1U;
    ctx.r[6] = 0U;
    ctx.r[7] = 0U;
    CHECK(h.CallByName("xam.xex", "XamUserWriteProfileSettings", ctx) == x_error_invalid_parameter);

    // Read back via XamUserReadProfileSettingsEx using XUID array + overlapped.
    // Ex signature adds extra unk arg at index 7 (r10), placing buffer_ptr at stack arg 8 and
    // overlapped_ptr at stack arg 9.
    h.memory.Write<std::uint64_t>(xuid_list_addr, default_offline_xuid_base);
    for (std::uint32_t i = 0U; i < 6U; ++i) {
      h.memory.Write<std::uint32_t>(ids_addr + (i * 4U), in_s[i].setting_id.Value());
    }
    h.memory.Write<std::uint32_t>(read_sz_addr, 2048U);
    h.memory.ZeroGuest(ov_addr, sizeof(GuestXamOverlapped));

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 1U;  // xuid_count = 1
    ctx.r[6] = xuid_list_addr;
    ctx.r[7] = 6U;
    ctx.r[8] = ids_addr;
    ctx.r[9] = read_sz_addr;
    ctx.r[10] = 0U;  // extra Ex unk arg
    h.WriteStackArg32(ctx, 8U, read_buf_addr);
    h.WriteStackArg32(ctx, 9U, ov_addr);
    CHECK(h.CallByName("xam.xex", "XamUserReadProfileSettingsEx", ctx) == x_error_io_pending);

    GuestXUserReadProfileSettingsResult res_hdr{};
    h.memory.CopyFromGuest(&res_hdr, read_buf_addr, sizeof(res_hdr));
    CHECK(res_hdr.settings_count.Value() == 6U);
    std::array<GuestXUserProfileSetting, 6> out_s{};
    h.memory.CopyFromGuest(out_s.data(), res_hdr.settings_ptr.Value(), sizeof(out_s));
    CHECK(out_s[0].data.value.s64.Value() == 0x0102030405060708LL);
    CHECK(out_s[1].data.value.f32.Value() == Catch::Approx(2.5F));
    CHECK(out_s[2].data.value.f64.Value() == Catch::Approx(9.75));
    CHECK(out_s[3].data.value.filetime.Value() == 132000000000000000ULL);
    CHECK(out_s[4].data.value.s32.Value() == 77);
    const std::uint32_t out_u16_ptr = out_s[5].data.value.unicode.ptr.Value();
    CHECK(h.memory.Read<std::uint16_t>(out_u16_ptr + 0U) == 'A');
    CHECK(h.memory.Read<std::uint16_t>(out_u16_ptr + 2U) == 0x00E9U);
    CHECK(h.memory.Read<std::uint16_t>(out_u16_ptr + 4U) == 0x20ACU);

    // TitlesPlayedEnumerator + empty enumerate + invalid params on achievement/stats enumerators.
    const std::uint32_t tp_sz_ptr = h.scratch_base + 0x2F00U;
    const std::uint32_t tp_h_ptr = h.scratch_base + 0x2F04U;
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    ctx.r[6] = 0U;
    ctx.r[7] = 4U;
    ctx.r[8] = tp_sz_ptr;
    ctx.r[9] = tp_h_ptr;
    CHECK(h.CallByName("xam.xex", "XamUserCreateTitlesPlayedEnumerator", ctx) == x_error_success);
    const auto tp_h = h.memory.Read<std::uint32_t>(tp_h_ptr);
    REQUIRE(tp_h != x_invalid_handle_value);

    // Enumerate via overlapped!
    h.memory.ZeroGuest(ov_addr, sizeof(GuestXamOverlapped));
    auto ectx = h.MakeContext();
    ectx.r[3] = tp_h;
    ectx.r[4] = 0U;
    ectx.r[5] = buf_addr;
    ectx.r[6] = 256U;
    ectx.r[7] = 0U;
    ectx.r[8] = ov_addr;
    CHECK(h.CallByName("xam.xex", "XamEnumerate", ectx) == x_error_io_pending);
    CHECK(h.ks.object_table().RemoveHandle(tp_h) == x_status_success);

    // Achievement enumerator with XUID + starting_index past end + invalid handle_ptr.
    ctx = h.MakeContext();
    ctx.r[10] = 0U;
    CHECK(h.CallByName("xam.xex", "XamUserCreateAchievementEnumerator", ctx) ==
          x_error_invalid_parameter);
    ctx = h.MakeContext();
    ctx.r[3] = 0x4D530910U;
    ctx.r[4] = 0U;
    ctx.r[5] = default_offline_xuid_base;
    ctx.r[6] = 0x1U;
    ctx.r[7] = 99U;  // starting_index beyond count
    ctx.r[8] = 2U;
    ctx.r[9] = tp_sz_ptr;
    ctx.r[10] = tp_h_ptr;
    CHECK(h.CallByName("xam.xex", "XamUserCreateAchievementEnumerator", ctx) == x_error_success);
    const auto ach_h2 = h.memory.Read<std::uint32_t>(tp_h_ptr);
    CHECK(h.ks.object_table().RemoveHandle(ach_h2) == x_status_success);

    ctx = h.MakeContext();
    ctx.r[9] = 0U;
    CHECK(h.CallByName("xam.xex", "XamUserCreateStatsEnumerator", ctx) ==
          x_error_invalid_parameter);
    ctx = h.MakeContext();
    ctx.r[9] = 0U;
    CHECK(h.CallByName("xam.xex", "XamUserCreateTitlesPlayedEnumerator", ctx) ==
          x_error_invalid_parameter);
  }

  // --- C. Content ordinals: XamContentCreate, DeviceEnumerator, overlapped & error paths ---
  {
    const std::uint32_t root_addr = h.scratch_base + 0x3000U;
    const std::uint32_t cdata_addr = h.scratch_base + 0x3040U;
    const std::uint32_t disp_addr = h.scratch_base + 0x3200U;
    const std::uint32_t dev_sz_ptr = h.scratch_base + 0x3210U;
    const std::uint32_t dev_h_ptr = h.scratch_base + 0x3214U;
    const std::uint32_t dev_cnt_ptr = h.scratch_base + 0x3218U;
    const std::uint32_t dev_buf_addr = h.scratch_base + 0x3300U;

    (void)WriteGuestString(h.memory, root_addr, "save2", 32U);
    GuestXContentData cdata{};
    cdata.device_id = storage_device_id_hdd;
    cdata.content_type = content_type_saved_game;
    std::memcpy(cdata.file_name, "async_save", 10U);
    h.memory.CopyToGuest(cdata_addr, &cdata, sizeof(cdata));
    h.WriteUtf16Guest(
        cdata_addr + static_cast<std::uint32_t>(offsetof(GuestXContentData, display_name)),
        "Async Save");

    // XamContentCreate (0x0258) with overlapped + user_index = user_index_any.
    h.memory.ZeroGuest(ov_addr, sizeof(GuestXamOverlapped));
    auto ctx = h.MakeContext();
    ctx.r[3] = user_index_any;
    ctx.r[4] = root_addr;
    ctx.r[5] = cdata_addr;
    ctx.r[6] = content_flag_open_always;
    ctx.r[7] = disp_addr;
    ctx.r[8] = 0U;
    ctx.r[9] = ov_addr;
    CHECK(h.CallByName("xam.xex", "XamContentCreate", ctx) == x_error_io_pending);
    CHECK(GetXamState(h.ks).content_manager().IsPackageOpen("save2"));

    // XamContentFlush & XamContentClose & XamContentDelete with overlapped.
    h.memory.ZeroGuest(ov_addr, sizeof(GuestXamOverlapped));
    ctx = h.MakeContext();
    ctx.r[3] = root_addr;
    ctx.r[4] = ov_addr;
    CHECK(h.CallByName("xam.xex", "XamContentFlush", ctx) == x_error_io_pending);

    h.memory.ZeroGuest(ov_addr, sizeof(GuestXamOverlapped));
    ctx = h.MakeContext();
    ctx.r[3] = root_addr;
    ctx.r[4] = ov_addr;
    CHECK(h.CallByName("xam.xex", "XamContentClose", ctx) == x_error_io_pending);

    h.memory.ZeroGuest(ov_addr, sizeof(GuestXamOverlapped));
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = cdata_addr;
    ctx.r[5] = ov_addr;
    CHECK(h.CallByName("xam.xex", "XamContentDelete", ctx) == x_error_io_pending);

    // XamContentCreateDeviceEnumerator + XamEnumerate (HDD -> no more files + small buffer error).
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 4U;
    ctx.r[6] = dev_sz_ptr;
    ctx.r[7] = dev_h_ptr;
    CHECK(h.CallByName("xam.xex", "XamContentCreateDeviceEnumerator", ctx) == x_error_success);
    const auto dev_h = h.memory.Read<std::uint32_t>(dev_h_ptr);
    const auto dev_sz = h.memory.Read<std::uint32_t>(dev_sz_ptr);
    REQUIRE(dev_h != x_invalid_handle_value);

    // Buffer too small -> x_error_insufficient_buffer.
    auto ectx = h.MakeContext();
    ectx.r[3] = dev_h;
    ectx.r[4] = 0U;
    ectx.r[5] = dev_buf_addr;
    ectx.r[6] = 16U;
    ectx.r[7] = dev_cnt_ptr;
    ectx.r[8] = 0U;
    CHECK(h.CallByName("xam.xex", "XamEnumerate", ectx) == x_error_insufficient_buffer);

    // Proper size -> 1 HDD device, then no more files.
    ectx = h.MakeContext();
    ectx.r[3] = dev_h;
    ectx.r[4] = 0U;
    ectx.r[5] = dev_buf_addr;
    ectx.r[6] = dev_sz;
    ectx.r[7] = dev_cnt_ptr;
    ectx.r[8] = 0U;
    CHECK(h.CallByName("xam.xex", "XamEnumerate", ectx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(dev_cnt_ptr) == 1U);
    GuestXDeviceData dd{};
    h.memory.CopyFromGuest(&dd, dev_buf_addr, sizeof(dd));
    CHECK(dd.device_id.Value() == storage_device_id_hdd);

    ectx = h.MakeContext();
    ectx.r[3] = dev_h;
    ectx.r[4] = 0U;
    ectx.r[5] = dev_buf_addr;
    ectx.r[6] = dev_sz;
    ectx.r[7] = dev_cnt_ptr;
    ectx.r[8] = 0U;
    CHECK(h.CallByName("xam.xex", "XamEnumerate", ectx) == x_error_no_more_files);
    CHECK(h.ks.object_table().RemoveHandle(dev_h) == x_status_success);

    // Invalid handles / device IDs / overlapped license mask & device state.
    ctx = h.MakeContext();
    ctx.r[3] = 0xDEADBEEFU;
    ctx.r[4] = 0U;
    ctx.r[5] = dev_buf_addr;
    ctx.r[6] = 64U;
    ctx.r[7] = dev_cnt_ptr;
    ctx.r[8] = 0U;
    CHECK(h.CallByName("xam.xex", "XamEnumerate", ctx) == x_error_invalid_handle);

    ctx = h.MakeContext();
    ctx.r[3] = 99U;  // unknown device
    ctx.r[4] = ov_addr;
    CHECK(h.CallByName("xam.xex", "XamContentGetDeviceState", ctx) == x_error_io_pending);
    ctx = h.MakeContext();
    ctx.r[3] = 99U;
    ctx.r[4] = dev_buf_addr;
    CHECK(h.CallByName("xam.xex", "XamContentGetDeviceData", ctx) == x_error_device_not_connected);
    ctx = h.MakeContext();
    ctx.r[3] = 99U;
    ctx.r[4] = dev_buf_addr;
    ctx.r[5] = 64U;
    CHECK(h.CallByName("xam.xex", "XamContentGetDeviceName", ctx) == x_error_device_not_connected);
    ctx = h.MakeContext();
    ctx.r[3] = storage_device_id_hdd;
    ctx.r[4] = dev_buf_addr;
    ctx.r[5] = 2U;  // buffer too small
    CHECK(h.CallByName("xam.xex", "XamContentGetDeviceName", ctx) == x_error_insufficient_buffer);
    ctx = h.MakeContext();
    ctx.r[3] = aux_addr;
    ctx.r[4] = ov_addr;
    CHECK(h.CallByName("xam.xex", "XamContentGetLicenseMask", ctx) == x_error_io_pending);
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    CHECK(h.CallByName("xam.xex", "XamContentGetLicenseMask", ctx) == x_error_invalid_parameter);
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    CHECK(h.CallByName("xam.xex", "XamGetPrivateEnumStructureFromHandle", ctx) ==
          x_error_invalid_parameter);
    ctx = h.MakeContext();
    ctx.r[3] = 0xDEADBEEFU;
    ctx.r[4] = aux_addr;
    CHECK(h.CallByName("xam.xex", "XamGetPrivateEnumStructureFromHandle", ctx) ==
          x_error_invalid_handle);
    ctx = h.MakeContext();
    ctx.r[10] = 0U;
    CHECK(h.CallByName("xam.xex", "XamCreateEnumeratorHandle", ctx) == x_error_invalid_parameter);
    ctx = h.MakeContext();
    ctx.r[9] = 0U;
    CHECK(h.CallByName("xam.xex", "XamContentCreateEnumerator", ctx) == x_error_invalid_parameter);
    ctx = h.MakeContext();
    ctx.r[7] = 0U;
    CHECK(h.CallByName("xam.xex", "XamContentCreateDeviceEnumerator", ctx) ==
          x_error_invalid_parameter);
  }

  // --- D. Misc extended ordinals: NotifyInternal, UI defaults/cancel, LoaderEx, Terminate,
  //        Overlapped event & incomplete, XGetLanguage/XapipGetLocale, NetDll_WSASetLastError ---
  {
    // XamNotifyCreateListenerInternal + XNotifyGetNext invalid handle.
    auto ctx = h.MakeContext();
    ctx.r[3] = x_notify_area_all;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    const auto ih =
        static_cast<std::uint32_t>(h.CallByName("xam.xex", "XamNotifyCreateListenerInternal", ctx));
    REQUIRE(ih != 0U);
    CHECK(h.ks.object_table().RemoveHandle(ih) == x_status_success);

    ctx = h.MakeContext();
    ctx.r[3] = 0xDEADBEEFU;
    ctx.r[4] = 0U;
    ctx.r[5] = aux_addr;
    ctx.r[6] = aux_addr + 4U;
    CHECK(h.CallByName("xam.xex", "XNotifyGetNext", ctx) == 0ULL);

    // CompleteOverlapped signaling an XEvent + XGetOverlappedResult pending/incomplete & null ptr.
    auto ev = MakeObject<XEvent>(&h.ks);
    ev->Initialize(false, false);
    std::uint32_t ev_handle = x_invalid_handle_value;
    REQUIRE(h.ks.object_table().AddHandle(ev, &ev_handle) == x_status_success);
    GuestXamOverlapped pending_ov{};
    pending_ov.result = x_error_io_pending;
    pending_ov.event = ev_handle;
    h.memory.CopyToGuest(ov_addr, &pending_ov, sizeof(pending_ov));

    ctx = h.MakeContext();
    ctx.r[3] = ov_addr;
    ctx.r[4] = res_ptr;
    ctx.r[5] = 0U;  // wait = false -> x_error_io_incomplete
    CHECK(h.CallByName("xam.xex", "XGetOverlappedResult", ctx) == x_error_io_incomplete);

    CompleteOverlapped(h.ks, ov_addr, x_error_success, x_error_success, 77U);
    CHECK(ev->QueryState() != 0);
    ctx = h.MakeContext();
    ctx.r[3] = ov_addr;
    ctx.r[4] = res_ptr;
    ctx.r[5] = 1U;
    CHECK(h.CallByName("xam.xex", "XGetOverlappedResult", ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(res_ptr) == 77U);
    CHECK(h.ks.object_table().RemoveHandle(ev_handle) == x_status_success);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    CHECK(h.CallByName("xam.xex", "XamGetOverlappedResult", ctx) == x_error_invalid_parameter);
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    CHECK(h.CallByName("xam.xex", "XGetOverlappedExtendedError", ctx) == x_error_success);

    // XamShowMessageBoxUIEx + default headless DeviceSelector & Keyboard + cancelled callback.
    GetXamState(h.ks).SetUiCallback({});
    const std::uint32_t kb_out = h.scratch_base + 0x4000U;
    const std::uint32_t dev_sel_out = h.scratch_base + 0x4100U;
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    ctx.r[6] = 0U;
    ctx.r[7] = 0U;
    ctx.r[8] = kb_out;
    ctx.r[9] = 32U;
    ctx.r[10] = ov_addr;
    CHECK(h.CallByName("xam.xex", "XamShowKeyboardUI", ctx) == x_error_io_pending);
    CHECK(h.ReadUtf16Guest(kb_out) == "XelloPlayer");

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    ctx.r[6] = 0U;
    ctx.r[7] = dev_sel_out;
    ctx.r[8] = ov_addr;
    CHECK(h.CallByName("xam.xex", "XamShowDeviceSelectorUI", ctx) == x_error_io_pending);
    CHECK(h.memory.Read<std::uint32_t>(dev_sel_out) == storage_device_id_hdd);

    // Cancelled callback path for MessageBoxUIEx, KeyboardUI, DeviceSelectorUI.
    GetXamState(h.ks).SetUiCallback([](const UiDialogRequest& /*req*/) {
      UiDialogResponse r{};
      r.result_code = x_error_cancelled;
      return r;
    });
    h.memory.ZeroGuest(ov_addr, sizeof(GuestXamOverlapped));
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    ctx.r[6] = 0U;
    ctx.r[7] = 0U;
    ctx.r[8] = 0U;
    ctx.r[9] = 0U;
    ctx.r[10] = 0U;  // arg 7: unk_arg (10-arg XamShowMessageBoxUIEx ABI)
    h.WriteStackArg32(ctx, 8U, 0U);
    h.WriteStackArg32(ctx, 9U, ov_addr);
    CHECK(h.CallByName("xam.xex", "XamShowMessageBoxUIEx", ctx) == x_error_io_pending);
    auto octx = h.MakeContext();
    octx.r[3] = ov_addr;
    octx.r[4] = 0U;
    octx.r[5] = 0U;
    CHECK(h.CallByName("xam.xex", "XamGetOverlappedResult", octx) == x_error_cancelled);

    // Locale/Language aliases + XamAlloc/Loader/Task error branches.
    ctx = h.MakeContext();
    CHECK(h.CallByName("xam.xex", "XGetLanguage", ctx) == default_language_english);
    ctx = h.MakeContext();
    CHECK(h.CallByName("xam.xex", "XapipGetLocale", ctx) == default_country_us);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 64U;
    ctx.r[5] = 0U;  // null out ptr
    CHECK(h.CallByName("xam.xex", "XamAlloc", ctx) == x_error_invalid_parameter);

    // Clear launch data + invalid launch data calls.
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    CHECK(h.CallByName("xam.xex", "XamLoaderSetLaunchData", ctx) == x_error_success);
    ctx = h.MakeContext();
    ctx.r[3] = buf_addr;
    ctx.r[4] = 32U;
    CHECK(h.CallByName("xam.xex", "XamLoaderGetLaunchData", ctx) == x_error_not_found);
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    CHECK(h.CallByName("xam.xex", "XamLoaderGetLaunchDataSize", ctx) == x_error_invalid_parameter);

    // XamLoaderLaunchTitleEx & XamLoaderTerminateTitle.
    const std::uint32_t path_addr = h.scratch_base + 0x4200U;
    const std::uint32_t mnt_addr = h.scratch_base + 0x4240U;
    const std::uint32_t cmd_addr = h.scratch_base + 0x4280U;
    (void)WriteGuestString(h.memory, path_addr, "game:\\disc2.xex", 32U);
    (void)WriteGuestString(h.memory, mnt_addr, "\\Device\\Cdrom0", 32U);
    (void)WriteGuestString(h.memory, cmd_addr, "-fastboot", 32U);
    ctx = h.MakeContext();
    ctx.r[3] = path_addr;
    ctx.r[4] = mnt_addr;
    ctx.r[5] = cmd_addr;
    ctx.r[6] = 0x5U;
    CHECK(h.CallByName("xam.xex", "XamLoaderLaunchTitleEx", ctx) == x_error_success);
    const LaunchTitleRequest lreq = GetXamState(h.ks).GetLaunchTitleRequest();
    CHECK(lreq.requested);
    CHECK(lreq.target_path == "game:\\disc2.xex");
    CHECK(lreq.mount_path == "\\Device\\Cdrom0");
    CHECK(lreq.command_line == "-fastboot");
    CHECK(lreq.flags == 0x5U);

    ctx = h.MakeContext();
    CHECK(h.CallByName("xam.xex", "XamLoaderTerminateTitle", ctx) == x_error_success);

    // Invalid task handle paths.
    ctx = h.MakeContext();
    ctx.r[3] = 0xDEADBEEFU;
    CHECK(h.CallByName("xam.xex", "XamTaskCancel", ctx) == x_error_invalid_handle);
    ctx = h.MakeContext();
    ctx.r[3] = 0xDEADBEEFU;
    CHECK(h.CallByName("xam.xex", "XamTaskShouldExit", ctx) == 1ULL);

    // NetDll_WSASetLastError(error_code) + NetDll_XNetRandom edge cases.
    ctx = h.MakeContext();
    ctx.r[3] = 10051U;
    CHECK(h.CallByName("xam.xex", "NetDll_WSASetLastError", ctx) == 0ULL);
    ctx = h.MakeContext();
    CHECK(h.CallByName("xam.xex", "NetDll_WSAGetLastError", ctx) == 10051ULL);

    ctx = h.MakeContext();
    ctx.r[3] = 1U;
    ctx.r[4] = 0U;  // null buffer
    ctx.r[5] = 8U;
    CHECK(h.CallByName("xam.xex", "NetDll_XNetRandom", ctx) == x_error_invalid_parameter);

    // Explicit ShutdownXam idempotency check.
    ShutdownXam(h.ks);
    CHECK(FindXamState(h.ks) == nullptr);
    ShutdownXam(h.ks);
  }
}

TEST_CASE("ProfileManager, ContentManager, and xbdm edge cases and error branches",
          "[kernel][xam][xbdm]") {
  TempDirGuard tmp("xello_edge_test");

  // 1. ProfileManager edge cases: invalid slot, unsigned-in ops, LoadProfileFromDisk, corrupt GPD.
  {
    KernelState ks;
    KernelConfig kcfg{};
    REQUIRE(ks.Initialize(kcfg));

    ProfileManager pm(&ks, tmp.path() / "profiles");
    CHECK(pm.LoadProfileFromDisk(0U) == false);  // not saved yet
    CHECK(pm.SaveProfileToDisk(0U));
    CHECK(pm.LoadProfileFromDisk(0U));
    CHECK_FALSE(pm.SaveProfileToDisk(2U));
    CHECK_FALSE(pm.LoadProfileFromDisk(2U));
    CHECK_FALSE(pm.SaveProfileToDisk(99U));
    CHECK_FALSE(pm.LoadProfileFromDisk(99U));
    CHECK_FALSE(pm.GetProfile(99U).has_value());
    CHECK_FALSE(pm.GetProfileByXuid(0xCAFEBABEULL).has_value());
    CHECK_FALSE(pm.IsSignedIn(99U));

    ProfileSetting dummy{};
    CHECK_FALSE(pm.ReadSetting(2U, 0x1U, 0x10040001U, &dummy));
    CHECK_FALSE(pm.ReadSetting(0U, 0x1U, 0x10040001U, nullptr));
    CHECK_FALSE(pm.WriteSetting(2U, 0x1U, ProfileSetting::MakeInt32(0x10040001U, 1)));
    CHECK_FALSE(pm.RegisterAchievement(2U, AchievementRecord{}));
    CHECK_FALSE(pm.UnlockAchievement(2U, 0x1U, 1U));
    CHECK(pm.GetAchievements(2U, 0x1U).empty());

    // Multi-title achievements + sorting.
    REQUIRE(pm.UnlockAchievement(0U, 0x4D530910U, 5U, "B", 10U, ""));
    REQUIRE(pm.UnlockAchievement(0U, 0x4D530910U, 2U, "A", 15U, ""));
    REQUIRE(pm.UnlockAchievement(0U, 0x55550002U, 1U, "Other", 20U, ""));
    const auto all_achs = pm.GetAchievements(0U, 0U);
    REQUIRE(all_achs.size() == 3U);
    CHECK(all_achs[0].title_id == 0x4D530910U);
    CHECK(all_achs[0].id == 2U);
    CHECK(all_achs[1].id == 5U);
    CHECK(all_achs[2].title_id == 0x55550002U);

    // Corrupt GPD file is ignored cleanly without crashing.
    const std::filesystem::path bad_gpd =
        tmp.path() / "profiles" / "0009000000000001" / "profile.xmgpd";
    {
      std::ofstream bad(bad_gpd, std::ios::binary | std::ios::trunc);
      bad << "NOT_A_VALID_XMGPD_HEADER";
    }
    CHECK_FALSE(pm.LoadProfileFromDisk(0U));
  }

  // 2. ContentManager edge cases: dispositions, STFS header fallbacks/rejections, errors.
  {
    xello::vfs::VirtualFileSystem vfs;
    KernelState ks;
    KernelConfig kcfg{};
    kcfg.vfs = &vfs;
    REQUIRE(ks.Initialize(kcfg));

    ContentManager cm(&ks, &vfs, tmp.path() / "content");
    CHECK_FALSE(cm.GetDeviceInfo(99U).has_value());

    // Missing optional sysassets directory returns mounted=false; empty directory mounts empty.
    CHECK_FALSE(MountOptionalSystemAssets(vfs, tmp.path() / "does_not_exist").mounted);
    std::filesystem::create_directories(tmp.path() / "empty_sys");
    const auto empty_sys = MountOptionalSystemAssets(vfs, tmp.path() / "empty_sys");
    CHECK(empty_sys.mounted);
    CHECK_FALSE(empty_sys.has_latin_font);
    CHECK(empty_sys.mounted_pirs_packs == 0U);

    // ProbeStfsPackageHeader edge cases: bad magic, SVOD volume_type, dir-inferred title/type.
    const std::filesystem::path dlc_dir = tmp.path() / "dlc_edges";
    std::filesystem::create_directories(dlc_dir / "4D530910" / "00000002");
    {
      std::ofstream bad_magic(dlc_dir / "4D530910" / "00000002" / "bad_magic", std::ios::binary);
      std::string junk(0x500U, 'Z');
      bad_magic.write(junk.data(), static_cast<std::streamsize>(junk.size()));
    }
    {
      // Non-STFS (SVOD volume_type = 1 at 0x3A9).
      std::vector<std::uint8_t> svod(0x500U, 0U);
      xello::base::StoreBigEndian<std::uint32_t>(&svod[0U], 0x4C495645U);
      svod[0x379U] = 0x24U;
      xello::base::StoreBigEndian<std::uint32_t>(&svod[0x3A9U], 1U);
      std::ofstream f(dlc_dir / "4D530910" / "00000002" / "svod_pack", std::ios::binary);
      f.write(reinterpret_cast<const char*>(svod.data()),
              static_cast<std::streamsize>(svod.size()));
    }
    // Synthetic STFS with title_id=0 and content_type=0 in header -> inferred from path dirs!
    const std::filesystem::path inferred_pack = dlc_dir / "4D530910" / "00000002" / "INFERRED01";
    WriteMinimalSyntheticStfs(inferred_pack, xello::vfs::StfsMagic::kLive, 0U, 0U, "", "data.bin",
                              "INFERRED");

    CHECK(cm.RegisterDlcSearchDirectory(tmp.path() / "missing_dlc_dir") == 0U);
    CHECK(cm.RegisterDlcSearchDirectory(dlc_dir) == 1U);
    const auto all_dlc = cm.GetDiscoveredDlcPackages(0U);
    REQUIRE(all_dlc.size() == 1U);
    CHECK(all_dlc[0].title_id == 0x4D530910U);
    CHECK(all_dlc[0].content_type == content_type_marketplace_content);
    CHECK(cm.GetDiscoveredDlcPackages(0x4D530910U).size() == 1U);
    CHECK(cm.GetDiscoveredDlcPackages(0x99999999U).empty());

    // Read-only DLC open with kCreateNew -> file_exists; open with kOpenExisting -> succeeds.
    std::uint32_t disp = 0U;
    CHECK(cm.CreateContent(0U, default_offline_xuid_base, 0x4D530910U, "dlc_ro", all_dlc[0],
                           content_flag_create_new, &disp) == x_error_file_exists);
    CHECK(cm.CreateContent(0U, default_offline_xuid_base, 0x4D530910U, "dlc_ro", all_dlc[0],
                           content_flag_open_existing, &disp) == x_error_success);
    bool user_created = true;
    std::uint64_t creator = 1ULL;
    CHECK(cm.GetCreator(default_offline_xuid_base, 0x4D530910U, all_dlc[0], &user_created,
                        &creator) == x_error_success);
    CHECK_FALSE(user_created);
    CHECK(cm.CloseContent("dlc_ro") == x_error_success);

    // Save dispositions: kOpenExisting missing -> file_not_found; kCreateNew -> created;
    // duplicate root -> already_exists; kCreateNew on existing -> file_exists;
    // kCreateAlways -> overwrites; 2 saves -> sorted listing; unknown close/flush/delete.
    ContentPackageInfo s1{};
    s1.device_id = storage_device_id_hdd;
    s1.content_type = content_type_saved_game;
    s1.file_name = "zeta_save";
    s1.display_name = "Zeta";
    ContentPackageInfo s2 = s1;
    s2.file_name = "alpha_save";
    s2.display_name = "Alpha";

    CHECK(cm.CreateContent(0U, default_offline_xuid_base, 0x4D530910U, "s1", s1,
                           content_flag_open_existing, &disp) == x_error_file_not_found);
    CHECK(cm.CreateContent(0U, default_offline_xuid_base, 0x4D530910U, "s1", s1,
                           content_flag_create_new, &disp) == x_error_success);
    CHECK(cm.CreateContent(0U, default_offline_xuid_base, 0x4D530910U, "s1", s1,
                           content_flag_open_always, &disp) == x_error_already_exists);
    CHECK(cm.CloseContent("s1") == x_error_success);
    CHECK(cm.CreateContent(0U, default_offline_xuid_base, 0x4D530910U, "s1", s1,
                           content_flag_create_new, &disp) == x_error_file_exists);
    CHECK(cm.CreateContent(0U, default_offline_xuid_base, 0x4D530910U, "s1", s1,
                           content_flag_create_always, &disp) == x_error_success);
    CHECK(cm.CreateContent(0U, default_offline_xuid_base, 0x4D530910U, "s2", s2,
                           content_flag_create_new, &disp) == x_error_success);
    const auto sorted =
        cm.ListContent(default_offline_xuid_base, 0x4D530910U, content_type_saved_game, 0U);
    REQUIRE(sorted.size() == 2U);
    CHECK(sorted[0].file_name == "alpha_save");
    CHECK(sorted[1].file_name == "zeta_save");

    // Delete while still open returns sharing_violation; after close, delete succeeds!
    CHECK(cm.DeleteContent(default_offline_xuid_base, 0x4D530910U, s1) ==
          x_error_sharing_violation);
    CHECK(cm.CloseContent("s1") == x_error_success);
    CHECK(cm.DeleteContent(default_offline_xuid_base, 0x4D530910U, s1) == x_error_success);
    CHECK(cm.DeleteContent(default_offline_xuid_base, 0x4D530910U, s1) == x_error_file_not_found);
    CHECK(cm.CloseContent("does_not_exist") == x_error_invalid_handle);
    CHECK(cm.FlushContent("does_not_exist") == x_error_invalid_handle);

    // Switching content root cleanly remounts.
    cm.SetContentRoot(tmp.path() / "content_v2");
    CHECK(cm.content_root() == tmp.path() / "content_v2");
  }

  // 3. xbdm error paths + explicit launch_path & null input system XamInput paths.
  {
    xello::memory::Memory mem;
    REQUIRE(mem.Initialize());
    KernelState ks;
    KernelConfig kcfg{};
    kcfg.memory = &mem;
    kcfg.input_system = nullptr;  // explicitly no HID attached
    REQUIRE(ks.Initialize(kcfg));
    RegisterXamExports(ks);
    RegisterXbdmExports(ks);

    const std::uint32_t scratch = ks.AllocateKernelMemory(0x1000U, 16U);
    const std::uint32_t stack_top = ks.AllocateKernelMemory(0x4000U, 16U) + 0x3F00U;
    auto make_ctx = [&]() {
      xello::cpu::ppc::PPCContext ctx{};
      ctx.virtual_membase = mem.virtual_membase();
      ctx.r[1] = stack_top;
      return ctx;
    };
    auto call_ord = [&](std::string_view lib, std::uint16_t ord,
                        xello::cpu::ppc::PPCContext& ctx) -> std::uint32_t {
      const ExportEntry* entry = ks.export_resolver().FindExport(lib, ord);
      REQUIRE(entry != nullptr);
      REQUIRE(entry->implemented);
      ks.hle_dispatcher().DispatchExternCall(
          &ctx, HleThunkDispatcher::hle_extern_id_base | static_cast<std::uint64_t>(entry->hle_id));
      return static_cast<std::uint32_t>(ctx.r[3]);
    };

    // XamInput* with null input_system -> x_error_device_not_connected.
    {
      auto ctx = make_ctx();
      ctx.r[3] = 0U;
      ctx.r[4] = 0U;
      ctx.r[5] = scratch;
      CHECK(call_ord("xam.xex", 0x0190U, ctx) == x_error_device_not_connected);

      ctx = make_ctx();
      ctx.r[3] = 0U;
      ctx.r[4] = 0U;
      ctx.r[5] = scratch;
      CHECK(call_ord("xam.xex", 0x0191U, ctx) == x_error_device_not_connected);

      ctx = make_ctx();
      ctx.r[3] = 0U;
      ctx.r[4] = 0U;
      ctx.r[5] = scratch;
      ctx.r[6] = 0U;
      CHECK(call_ord("xam.xex", 0x0192U, ctx) == x_error_device_not_connected);

      ctx = make_ctx();
      ctx.r[3] = 0U;
      ctx.r[4] = 0U;
      ctx.r[5] = scratch;
      CHECK(call_ord("xam.xex", 0x0193U, ctx) == x_error_device_not_connected);

      ctx = make_ctx();
      ctx.r[3] = 0U;
      ctx.r[4] = scratch;
      CHECK(call_ord("xam.xex", 0x0195U, ctx) == x_error_device_not_connected);

      mem.Write<std::uint32_t>(scratch + 0x100U, 0U);
      ctx = make_ctx();
      ctx.r[3] = scratch + 0x100U;
      ctx.r[4] = 0U;
      ctx.r[5] = scratch;
      CHECK(call_ord("xam.xex", 0x0198U, ctx) == x_error_device_not_connected);
    }

    // DmGetXbeInfo with explicit name_ptr + null out_info_ptr; DmCaptureStackBackTrace null ptr.
    {
      const std::uint32_t name_addr = scratch + 0x200U;
      const std::uint32_t info_addr = scratch + 0x300U;
      (void)WriteGuestString(mem, name_addr, "game:\\custom.xex", 64U);

      auto ctx = make_ctx();
      ctx.r[3] = name_addr;
      ctx.r[4] = info_addr;
      CHECK(call_ord("xbdm.xex", 0x0010U, ctx) == xbdm_noerr);
      GuestDmXbeInfo info{};
      mem.CopyFromGuest(&info, info_addr, sizeof(info));
      CHECK(std::string(info.launch_path) == "game:\\custom.xex");

      ctx = make_ctx();
      ctx.r[3] = 0U;
      ctx.r[4] = 0U;
      CHECK(call_ord("xbdm.xex", 0x0010U, ctx) == xbdm_invalid_arg);

      ctx = make_ctx();
      ctx.r[3] = 4U;
      ctx.r[4] = 0U;
      CHECK(call_ord("xbdm.xex", 0x0052U, ctx) == xbdm_invalid_arg);
    }

    ks.Shutdown();
  }
}

TEST_CASE("P0-10 xam.license_mask CVar, offline Live XUID, atomic content flush, and @970..@977",
          "[kernel][xam][p0]") {
  // Restore xam.license_mask CVar cleanly even if assertions fail.
  struct LicenseMaskGuard {
    ~LicenseMaskGuard() {
      (void)xello::base::CVarRegistry::Instance().Set("xam.license_mask", std::int64_t{-1},
                                                      xello::base::CVarSource::kDefault);
    }
  } license_guard;

  TempDirGuard tmp("xello_p0_10_xam_test");
  XamConfig cfg{};
  cfg.content_root = tmp.path() / "saves";

  XamTestHarness h;
  h.Init(cfg, 0x394F07D4U);

  // 1. P0-10: xam.license_mask CVar defaults to -1 (0xFFFFFFFFU full retail/DLC license mask)
  // and dynamically reflects runtime/profile overrides via XamContentGetLicenseMask.
  const std::uint32_t mask_ptr = h.scratch_base + 0x000U;
  auto query_mask = [&]() -> std::uint32_t {
    auto ctx = h.MakeContext();
    ctx.r[3] = mask_ptr;
    ctx.r[4] = 0U;
    CHECK(h.CallByName("xam.xex", "XamContentGetLicenseMask", ctx) == x_error_success);
    return h.memory.Read<std::uint32_t>(mask_ptr);
  };
  CHECK(query_mask() == 0xFFFFFFFFU);

  REQUIRE(xello::base::CVarRegistry::Instance().SetFromString("xam.license_mask", "0"));
  CHECK(query_mask() == 0U);

  REQUIRE(xello::base::CVarRegistry::Instance().SetFromString("xam.license_mask", "1"));
  CHECK(query_mask() == 1U);

  REQUIRE(xello::base::CVarRegistry::Instance().SetFromString("xam.license_mask", "-1"));
  CHECK(query_mask() == 0xFFFFFFFFU);

  // 2. P0-10: Default offline local profile carries an offline Live-capable XUID
  // (0x0009000000000001ULL) and XamUserGetSigninInfo reports live-enabled flags.
  const std::optional<UserProfile> prof = GetXamState(h.ks).profile_manager().GetProfile(0U);
  REQUIRE(prof.has_value());
  if (prof.has_value()) {
    CHECK(prof->xuid == 0x0009000000000001ULL);
    CHECK(IsOnlineCapableXuid(prof->xuid));
  }

  const std::uint32_t signin_ptr = h.scratch_base + 0x040U;
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = signin_ptr;
    CHECK(h.CallByName("xam.xex", "XamUserGetSigninInfo", ctx) == x_error_success);
    GuestXUserSigninInfo info{};
    h.memory.CopyFromGuest(&info, signin_ptr, sizeof(info));
    CHECK(info.xuid.Value() == 0x0009000000000001ULL);
    CHECK((info.unk08.Value() & x_user_info_flag_live_enabled) != 0U);
  }

  // 3. P0-9: ContentManager mounts writable cache: and scratch: under content_root and
  // XamContentFlush atomically commits staged writes on open XFiles inside a save package.
  CHECK(h.vfs.ResolvePath("cache:") != nullptr);
  CHECK(h.vfs.ResolvePath("scratch:") != nullptr);
  {
    const std::uint32_t root_name = h.scratch_base + 0x100U;
    const std::uint32_t cdata_addr = h.scratch_base + 0x140U;
    (void)WriteGuestString(h.memory, root_name, "atmsave", 32U);

    GuestXContentData cdata{};
    cdata.device_id = storage_device_id_hdd;
    cdata.content_type = content_type_saved_game;
    std::memcpy(cdata.file_name, "atomic_slot", 12U);
    h.memory.CopyToGuest(cdata_addr, &cdata, sizeof(cdata));

    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = root_name;
    ctx.r[5] = cdata_addr;
    ctx.r[6] = content_flag_create_always;
    ctx.r[7] = 0U;
    ctx.r[8] = 0U;
    ctx.r[9] = 0U;
    CHECK(h.CallByName("xam.xex", "XamContentCreate", ctx) == x_error_success);

    // Open an XFile inside the save package, write staged bytes, then invoke XamContentFlush.
    xello::vfs::VfsEntry* pkg_root = h.vfs.ResolvePath(R"(atmsave:\)");
    REQUIRE(pkg_root != nullptr);
    xello::vfs::VfsEntry* entry = nullptr;
    REQUIRE(pkg_root->CreateEntry("account.dat", xello::vfs::VfsAttributes::kNormal, &entry) ==
            xello::vfs::VfsStatus::kSuccess);
    REQUIRE(entry != nullptr);
    std::unique_ptr<xello::vfs::VfsFile> vf;
    REQUIRE(entry->Open(xello::vfs::VfsFileAccess::kReadWrite, &vf) ==
            xello::vfs::VfsStatus::kSuccess);
    auto xf = MakeObject<XFile>(&h.ks);
    REQUIRE(xf->Initialize(std::move(vf), xboxkrnl::x_generic_read | xboxkrnl::x_generic_write, 3U,
                           /*is_sync=*/true));
    std::uint32_t fh = 0U;
    REQUIRE(h.ks.object_table().AddHandle(xf, &fh) == x_status_success);
    const std::string save_bytes = "CRASH_SAFE_ACCOUNT_DATA";
    std::size_t nwritten = 0U;
    REQUIRE(xf->Write(std::as_bytes(std::span<const char>(save_bytes.data(), save_bytes.size())),
                      0U, &nwritten) == x_status_success);

    ctx = h.MakeContext();
    ctx.r[3] = root_name;
    ctx.r[4] = 0U;
    CHECK(h.CallByName("xam.xex", "XamContentFlush", ctx) == x_error_success);
    CHECK(h.ks.object_table().RemoveHandle(fh) == x_status_success);

    ctx = h.MakeContext();
    ctx.r[3] = root_name;
    ctx.r[4] = 0U;
    CHECK(h.CallByName("xam.xex", "XamContentClose", ctx) == x_error_success);
  }

  // 4. Retail AV/video/region xam.xex ordinals @970..@977.
  {
    auto ctx = h.MakeContext();
    CHECK(h.CallByOrdinal("xam.xex", 970U, ctx) == 0x00010001ULL);  // XGetAudioFlags

    ctx = h.MakeContext();
    CHECK(h.CallByOrdinal("xam.xex", 971U, ctx) == 0x00030000ULL);  // XGetAVPack (HDMI)

    ctx = h.MakeContext();
    CHECK(h.CallByOrdinal("xam.xex", 972U, ctx) == 0x000000FFULL);  // XGetGameRegion (NTSC-U)

    ctx = h.MakeContext();
    CHECK(h.CallByOrdinal("xam.xex", 975U, ctx) == 0x00050000ULL);  // XGetVideoFlags

    ctx = h.MakeContext();
    CHECK(h.CallByOrdinal("xam.xex", 976U, ctx) == 1ULL);  // XGetVideoStandard (NTSC)

    const std::uint32_t vmode_ptr = h.scratch_base + 0x300U;
    h.memory.ZeroGuest(vmode_ptr, sizeof(xboxkrnl::GuestVideoMode));
    ctx = h.MakeContext();
    ctx.r[3] = vmode_ptr;
    CHECK(h.CallByOrdinal("xam.xex", 977U, ctx) == 0ULL);  // XGetVideoMode
    xboxkrnl::GuestVideoMode vm{};
    h.memory.CopyFromGuest(&vm, vmode_ptr, sizeof(vm));
    CHECK(vm.display_width.Value() == 1280U);
    CHECK(vm.display_height.Value() == 720U);

    // XMsgStartIORequest (ordinal 0x01F7 / 503): sync & async overlapped completion.
    ctx = h.MakeContext();
    ctx.r[3] = 0xFEU;
    ctx.r[4] = 0x100U;
    ctx.r[5] = 0U;
    ctx.r[6] = 0U;
    ctx.r[7] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 503U, ctx) == x_error_success);

    // XamVoiceCreate (0x030C / 780), XamVoiceHeadsetPresent (0x030D / 781),
    // XamVoiceSubmitPacket (0x030E / 782), and XamVoiceClose (0x030F / 783).
    const auto* exp_vc = h.ks.export_resolver().FindExport("xam.xex", 0x030CU);
    const auto* exp_vh = h.ks.export_resolver().FindExport("xam.xex", 0x030DU);
    const auto* exp_vs = h.ks.export_resolver().FindExport("xam.xex", 0x030EU);
    const auto* exp_vx = h.ks.export_resolver().FindExport("xam.xex", 0x030FU);
    REQUIRE(exp_vc != nullptr);
    REQUIRE(exp_vh != nullptr);
    REQUIRE(exp_vs != nullptr);
    REQUIRE(exp_vx != nullptr);
    CHECK(exp_vc->name == "XamVoiceCreate");
    CHECK(exp_vh->name == "XamVoiceHeadsetPresent");
    CHECK(exp_vs->name == "XamVoiceSubmitPacket");
    CHECK(exp_vx->name == "XamVoiceClose");
    CHECK(exp_vc->implemented);
    CHECK(exp_vh->implemented);
    CHECK(exp_vs->implemented);
    CHECK(exp_vx->implemented);

    const std::uint32_t out_voice_va = h.scratch_base + 0x380U;
    h.memory.Write<std::uint32_t>(out_voice_va, 0U);
    ctx = h.MakeContext();
    ctx.r[3] = 0U;            // user_index = 0
    ctx.r[4] = 15U;           // max_attached_packets
    ctx.r[5] = out_voice_va;  // out_voice_ptr
    CHECK(h.CallByOrdinal("xam.xex", 780U, ctx) == x_error_success);
    const auto voice_ctx = h.memory.Read<std::uint32_t>(out_voice_va);
    REQUIRE(voice_ctx != 0U);
    CHECK(GetXamState(h.ks).HasVoiceContext(voice_ctx));

    // No chat headset connected on host -> FALSE (0).
    ctx = h.MakeContext();
    ctx.r[3] = voice_ctx;
    CHECK(h.CallByOrdinal("xam.xex", 781U, ctx) == 0ULL);

    // Submitting a voice packet returns S_OK for a valid context, E_INVALIDARG for null.
    ctx = h.MakeContext();
    ctx.r[3] = voice_ctx;
    ctx.r[4] = 0U;
    ctx.r[5] = h.scratch_base + 0x3C0U;
    CHECK(h.CallByOrdinal("xam.xex", 782U, ctx) == x_error_success);
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    CHECK(static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", 782U, ctx)) == 0x80070057U);

    // Closing releases the tracked context.
    ctx = h.MakeContext();
    ctx.r[3] = voice_ctx;
    CHECK(h.CallByOrdinal("xam.xex", 783U, ctx) == x_error_success);
    CHECK_FALSE(GetXamState(h.ks).HasVoiceContext(voice_ctx));

    // Invalid user_index and null out_voice_ptr return sign-extended E_INVALIDARG.
    ctx = h.MakeContext();
    ctx.r[3] = 9U;
    ctx.r[4] = 4U;
    ctx.r[5] = out_voice_va;
    CHECK(h.CallByOrdinal("xam.xex", 780U, ctx) == 0xFFFFFFFF80070057ULL);
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 4U;
    ctx.r[5] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 780U, ctx) == 0xFFFFFFFF80070057ULL);
  }
}

TEST_CASE(
    "Sprint 3 Wave 2 XAM bring-up: XGetLocale (@1495) and XamContentLaunchImageFromFileInternal "
    "(@0x0257)",
    "[kernel][xam]") {
  XamTestHarness h;
  h.Init();

  // 1. xam.xex!@1495 (0x05D7) XGetLocale returns XC_LOCALE_UNITED_STATES (36) by default
  //    and reflects runtime system_locale overrides.
  const ExportEntry* locale_exp = h.ks.export_resolver().FindExport("xam.xex", 1495U);
  REQUIRE(locale_exp != nullptr);
  CHECK(locale_exp->name == "XGetLocale");
  CHECK(locale_exp->implemented);

  auto ctx = h.MakeContext();
  CHECK(h.CallByOrdinal("xam.xex", 1495U, ctx) == xam::default_system_locale_us);
  CHECK(xam::default_system_locale_us == 36U);

  GetXamState(h.ks).set_system_locale(12U);  // XC_LOCALE_FRANCE
  ctx = h.MakeContext();
  CHECK(h.CallByOrdinal("xam.xex", 1495U, ctx) == 12ULL);

  // 2. xam.xex!@0x0257 (599) XamContentLaunchImageFromFileInternal validates VFS container path,
  //    records LaunchTitleRequest (is_content_package = true), and triggers clean title exit.
  const ExportEntry* launch_exp = h.ks.export_resolver().FindExport("xam.xex", 0x0257U);
  REQUIRE(launch_exp != nullptr);
  CHECK(launch_exp->name == "XamContentLaunchImageFromFileInternal");
  CHECK(launch_exp->implemented);

  // Null/empty path -> ERROR_INVALID_PARAMETER.
  ctx = h.MakeContext();
  ctx.r[3] = 0U;
  ctx.r[4] = 0U;
  CHECK(h.CallByOrdinal("xam.xex", 0x0257U, ctx) == x_error_invalid_parameter);

  // Missing package in VFS -> ERROR_FILE_NOT_FOUND without terminating title.
  const std::uint32_t missing_path_va = h.scratch_base + 0x400U;
  (void)WriteGuestString(h.memory, missing_path_va, R"(game:\Content\missing.pirs)", 128U);
  ctx = h.MakeContext();
  ctx.r[3] = missing_path_va;
  ctx.r[4] = 0U;
  CHECK(h.CallByOrdinal("xam.xex", 0x0257U, ctx) == x_error_file_not_found);
  CHECK_FALSE(h.ks.IsTitleTerminationRequested());

  // Mount a temporary host directory with a dummy container file and invoke @0x0257.
  const std::filesystem::path pkg_dir =
      std::filesystem::temp_directory_path() / "xello_xam_launch_pkg_test";
  std::error_code ec;
  std::filesystem::remove_all(pkg_dir, ec);
  std::filesystem::create_directories(pkg_dir / "Content", ec);
  {
    std::ofstream out(pkg_dir / "Content" / "game.pirs", std::ios::binary | std::ios::trunc);
    out << "PIRS";
  }
  auto dev = std::make_unique<xello::vfs::HostPathDevice>(R"(\Device\LaunchPkgTest)", pkg_dir,
                                                          /*read_only=*/true);
  REQUIRE(h.vfs.MountDevice(std::move(dev)) == xello::vfs::VfsStatus::kSuccess);
  REQUIRE(h.vfs.RegisterSymbolicLink("game:", R"(\Device\LaunchPkgTest)"));

  const std::uint32_t valid_path_va = h.scratch_base + 0x480U;
  const std::uint32_t xex_name_va = h.scratch_base + 0x500U;
  (void)WriteGuestString(h.memory, valid_path_va, R"(game:\Content\game.pirs)", 128U);
  (void)WriteGuestString(h.memory, xex_name_va, "episode.xex", 64U);

  ctx = h.MakeContext();
  ctx.r[3] = valid_path_va;
  ctx.r[4] = xex_name_va;
  CHECK(h.CallByOrdinal("xam.xex", 0x0257U, ctx) == x_error_success);
  CHECK(h.ks.IsTitleTerminationRequested());

  const LaunchTitleRequest req = GetXamState(h.ks).GetLaunchTitleRequest();
  CHECK(req.requested);
  CHECK(req.is_content_package);
  CHECK(req.mount_path == R"(game:\Content\game.pirs)");
  CHECK(req.target_path == "episode.xex");

  GetXamState(h.ks).ClearLaunchTitleRequest();
  CHECK_FALSE(GetXamState(h.ks).GetLaunchTitleRequest().requested);

  // Passing r4 = 0 defaults target_path to "default.xex".
  ctx = h.MakeContext();
  ctx.r[3] = valid_path_va;
  ctx.r[4] = 0U;
  CHECK(h.CallByOrdinal("xam.xex", 0x0257U, ctx) == x_error_success);
  CHECK(GetXamState(h.ks).GetLaunchTitleRequest().target_path == "default.xex");

  (void)h.vfs.UnmountDevice(R"(\Device\LaunchPkgTest)");
  std::filesystem::remove_all(pkg_dir, ec);
}

TEST_CASE(
    "Sprint 3 Wave 3 XAM bring-up: XamUserGetDeviceContext (@520), XamVoiceIsActiveProcess "
    "(@1175), XMsgInProcessCall (@500), and NetDll_XHttpStartup/Shutdown (@201/@202)",
    "[kernel][xam]") {
  XamTestHarness h;
  h.Init();

  // 1. ExportResolver metadata verification for all 5 Wave-3 ordinals.
  struct ExpectedExport {
    std::uint16_t ordinal;
    const char* name;
  };
  const std::array<ExpectedExport, 5U> expected = {{
      {.ordinal = 0x00C9U, .name = "NetDll_XHttpStartup"},
      {.ordinal = 0x00CAU, .name = "NetDll_XHttpShutdown"},
      {.ordinal = 0x01F4U, .name = "XMsgInProcessCall"},
      {.ordinal = 0x0208U, .name = "XamUserGetDeviceContext"},
      {.ordinal = 0x0497U, .name = "XamVoiceIsActiveProcess"},
  }};
  for (const auto& entry : expected) {
    const ExportEntry* exp = h.ks.export_resolver().FindExport("xam.xex", entry.ordinal);
    REQUIRE(exp != nullptr);
    CHECK(exp->name == entry.name);
    CHECK(exp->implemented);
  }

  // 2. xam.xex!@520 (0x0208) XamUserGetDeviceContext.
  const std::uint32_t out_ctx_va = h.scratch_base + 0x100U;
  h.memory.Write<std::uint32_t>(out_ctx_va, 0xDEADBEEFU);

  // Null out pointer -> E_INVALIDARG.
  auto ctx = h.MakeContext();
  ctx.r[3] = 0U;
  ctx.r[4] = 1U;
  ctx.r[5] = 0U;
  CHECK(h.CallByOrdinal("xam.xex", 520U, ctx) == 0xFFFFFFFF80070057ULL);

  // Signed-in user 0 -> S_OK, writes 0 (no voice/Kinect device).
  ctx = h.MakeContext();
  ctx.r[3] = 0U;
  ctx.r[4] = 1U;
  ctx.r[5] = out_ctx_va;
  CHECK(h.CallByOrdinal("xam.xex", 520U, ctx) == 0ULL);
  CHECK(h.memory.Read<std::uint32_t>(out_ctx_va) == 0U);

  // Signed-out user 2 -> HRESULT_FROM_WIN32(ERROR_NO_SUCH_USER), zeroes output.
  h.memory.Write<std::uint32_t>(out_ctx_va, 0xCAFEBABEU);
  ctx = h.MakeContext();
  ctx.r[3] = 2U;
  ctx.r[4] = 1U;
  ctx.r[5] = out_ctx_va;
  CHECK(h.CallByOrdinal("xam.xex", 520U, ctx) == 0xFFFFFFFF80070525ULL);
  CHECK(h.memory.Read<std::uint32_t>(out_ctx_va) == 0U);

  // Out-of-range user slot -> ERROR_NO_SUCH_USER.
  ctx = h.MakeContext();
  ctx.r[3] = 5U;
  ctx.r[4] = 1U;
  ctx.r[5] = out_ctx_va;
  CHECK(h.CallByOrdinal("xam.xex", 520U, ctx) == 0xFFFFFFFF80070525ULL);

  // 3. xam.xex!@1175 (0x0497) XamVoiceIsActiveProcess -> FALSE (0).
  ctx = h.MakeContext();
  CHECK(h.CallByOrdinal("xam.xex", 1175U, ctx) == 0ULL);

  // 4. xam.xex!@500 (0x01F4) XMsgInProcessCall -> XMP (app 0xFA) messages.
  const std::uint32_t xmp_args_va = h.scratch_base + 0x200U;
  const std::uint32_t out_ctrl_va = h.scratch_base + 0x240U;
  const std::uint32_t out_locked_va = h.scratch_base + 0x244U;
  h.memory.Write<std::uint32_t>(out_ctrl_va, 0x11111111U);
  h.memory.Write<std::uint32_t>(out_locked_va, 0x22222222U);
  h.memory.Write<std::uint32_t>(xmp_args_va + 0U, 2U);  // client = title
  h.memory.Write<std::uint32_t>(xmp_args_va + 4U, out_ctrl_va);
  h.memory.Write<std::uint32_t>(xmp_args_va + 8U, out_locked_va);

  // XMPGetPlaybackController (0x0007001B): title owns control (0), unlocked (0).
  ctx = h.MakeContext();
  ctx.r[3] = 0xFAU;
  ctx.r[4] = 0x0007001BU;
  ctx.r[5] = xmp_args_va;
  ctx.r[6] = 0U;
  CHECK(h.CallByOrdinal("xam.xex", 500U, ctx) == 0ULL);
  CHECK(h.memory.Read<std::uint32_t>(out_ctrl_va) == 0U);
  CHECK(h.memory.Read<std::uint32_t>(out_locked_va) == 0U);

  // XMPGetStatus (0x00070009): idle (0).
  h.memory.Write<std::uint32_t>(out_ctrl_va, 0x99999999U);
  ctx = h.MakeContext();
  ctx.r[3] = 0xFAU;
  ctx.r[4] = 0x00070009U;
  ctx.r[5] = xmp_args_va;
  ctx.r[6] = 0U;
  CHECK(h.CallByOrdinal("xam.xex", 500U, ctx) == 0ULL);
  CHECK(h.memory.Read<std::uint32_t>(out_ctrl_va) == 0U);

  // XMPGetVolume (0x0007000A): 1.0f (0x3F800000).
  h.memory.Write<std::uint32_t>(out_ctrl_va, 0U);
  ctx = h.MakeContext();
  ctx.r[3] = 0xFAU;
  ctx.r[4] = 0x0007000AU;
  ctx.r[5] = xmp_args_va;
  ctx.r[6] = 0U;
  CHECK(h.CallByOrdinal("xam.xex", 500U, ctx) == 0ULL);
  CHECK(h.memory.Read<std::uint32_t>(out_ctrl_va) == 0x3F800000U);

  // XMPSetPlaybackController (0x0007001A) -> S_OK.
  ctx = h.MakeContext();
  ctx.r[3] = 0xFAU;
  ctx.r[4] = 0x0007001AU;
  ctx.r[5] = xmp_args_va;
  ctx.r[6] = 0U;
  CHECK(h.CallByOrdinal("xam.xex", 500U, ctx) == 0ULL);

  // Unknown app -> E_NOTIMPL (0x80004001).
  ctx = h.MakeContext();
  ctx.r[3] = 0x99U;
  ctx.r[4] = 0x00010001U;
  ctx.r[5] = 0U;
  ctx.r[6] = 0U;
  CHECK(h.CallByOrdinal("xam.xex", 500U, ctx) == 0xFFFFFFFF80004001ULL);

  // 5. xam.xex!@201 (0x00C9) NetDll_XHttpStartup -> TRUE (1), @202 NetDll_XHttpShutdown -> 0.
  ctx = h.MakeContext();
  ctx.r[3] = 1U;  // XNCALLER_TITLE
  ctx.r[4] = 0U;
  ctx.r[5] = 0U;
  CHECK(h.CallByOrdinal("xam.xex", 201U, ctx) == 1ULL);

  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  CHECK(h.CallByOrdinal("xam.xex", 202U, ctx) == 0ULL);
}

TEST_CASE(
    "P2-4: Deferred XN_SYS_UI(1)->(0), async XOVERLAPPED + tagged hEvent, and content thumbnails",
    "[kernel][xam][p2-4]") {
  TempDirGuard tmp("xello_p24_content");
  XamConfig xam_cfg{};
  xam_cfg.content_root = tmp.path() / "content";
  xam_cfg.profile_root = tmp.path() / "profiles";

  XamTestHarness h;
  h.Init(xam_cfg);
  GetXamState(h.ks).set_force_async_ui_completion(true);

  // Create notification listener covering SYSTEM notifications.
  auto lctx = h.MakeContext();
  lctx.r[3] = 0xFFFFFFFFFFFFFFFFULL;
  const auto listener_h =
      static_cast<std::uint32_t>(h.CallByName("xam.xex", "XamNotifyCreateListener", lctx));
  REQUIRE(listener_h != 0U);

  auto ev = MakeObject<XEvent>(&h.ks);
  REQUIRE(ev->Initialize(EventType::kNotificationEvent, /*initial_state=*/true));
  std::uint32_t ev_handle = x_invalid_handle_value;
  REQUIRE(h.ks.object_table().AddHandle(ev, &ev_handle) == x_status_success);

  const std::uint32_t ov_va = h.scratch_base + 0x100U;
  const std::uint32_t dev_out_va = h.scratch_base + 0x140U;
  const std::uint32_t nid_va = h.scratch_base + 0x144U;
  const std::uint32_t nparam_va = h.scratch_base + 0x148U;
  const std::uint32_t out_len_va = h.scratch_base + 0x14CU;

  // 1. Async XamShowDeviceSelectorUI with low-bit-tagged hEvent (ev_handle | 1U):
  //    Must reset event, mark XOVERLAPPED pending, emit ONLY XN_SYS_UI(1) on frame N, and complete
  //    after ~2 VBlanks with XN_SYS_STORAGEDEVICESCHANGED -> XN_SYS_UI(0) + signaled hEvent!
  GuestXamOverlapped ov_init{};
  ov_init.event = ev_handle | 1U;
  h.memory.CopyToGuest(ov_va, &ov_init, sizeof(ov_init));
  h.memory.Write<std::uint32_t>(dev_out_va, 0U);

  auto dctx = h.MakeContext();
  dctx.r[3] = 0U;
  dctx.r[4] = content_type_saved_game;
  dctx.r[5] = 0U;
  dctx.r[6] = 4096ULL;
  dctx.r[7] = dev_out_va;
  dctx.r[8] = ov_va;
  CHECK(h.CallByName("xam.xex", "XamShowDeviceSelectorUI", dctx) == x_error_io_pending);

  // Immediately after return: XOVERLAPPED is pending, event was reset, and ONLY XN_SYS_UI(1) is
  // queued (XN_SYS_UI(0) is NOT queued in the same frame!).
  CHECK_FALSE(ev->IsSignaled());
  auto poll_ov = h.MakeContext();
  poll_ov.r[3] = ov_va;
  poll_ov.r[4] = out_len_va;
  poll_ov.r[5] = 0U;
  CHECK(h.CallByName("xam.xex", "XamGetOverlappedResult", poll_ov) == x_error_io_incomplete);

  const auto dequeue_notify = [&]() -> std::uint64_t {
    auto nctx = h.MakeContext();
    nctx.r[3] = listener_h;
    nctx.r[4] = 0U;
    nctx.r[5] = nid_va;
    nctx.r[6] = nparam_va;
    return h.CallByName("xam.xex", "XNotifyGetNext", nctx);
  };

  // Initial XN_SYS_SIGNINCHANGED(signed_in_mask=1) from listener creation precedes XN_SYS_UI(1).
  REQUIRE(dequeue_notify() == 1ULL);
  CHECK(h.memory.Read<std::uint32_t>(nid_va) == x_notify_sys_signin_changed);
  CHECK(h.memory.Read<std::uint32_t>(nparam_va) == 1U);

  REQUIRE(dequeue_notify() == 1ULL);
  CHECK(h.memory.Read<std::uint32_t>(nid_va) == x_notify_sys_ui);
  CHECK(h.memory.Read<std::uint32_t>(nparam_va) == 1U);
  CHECK(dequeue_notify() == 0ULL);

  // Blocking XamGetOverlappedResult(wait=TRUE) waits on tagged hEvent until ~2-VBlank completion.
  const auto wait_overlapped = [&]() -> std::uint64_t {
    auto wait_ov = h.MakeContext();
    wait_ov.r[3] = ov_va;
    wait_ov.r[4] = out_len_va;
    wait_ov.r[5] = 1U;
    return h.CallByName("xam.xex", "XGetOverlappedResult", wait_ov);
  };
  CHECK(wait_overlapped() == x_error_success);
  CHECK(ev->IsSignaled());
  CHECK(h.memory.Read<std::uint32_t>(dev_out_va) == storage_device_id_hdd);

  // Subsequent frame pump observes XN_SYS_STORAGEDEVICESCHANGED BEFORE XN_SYS_UI(0).
  REQUIRE(dequeue_notify() == 1ULL);
  CHECK(h.memory.Read<std::uint32_t>(nid_va) == x_notify_sys_storage_devices_changed);

  REQUIRE(dequeue_notify() == 1ULL);
  CHECK(h.memory.Read<std::uint32_t>(nid_va) == x_notify_sys_ui);
  CHECK(h.memory.Read<std::uint32_t>(nparam_va) == 0U);

  // 2. Synchronous XamShowSigninUI + XamShowSigninUIEx (0x02BD) + XamShowGamerCardUI (0x02C8):
  //    First pump sees XN_SYS_UI(1); deferred timer posts XN_SYS_SIGNINCHANGED once + XN_SYS_UI(0).
  auto sctx = h.MakeContext();
  sctx.r[3] = 1U;
  sctx.r[4] = 0U;
  CHECK(h.CallByName("xam.xex", "XamShowSigninUI", sctx) == x_error_success);

  REQUIRE(dequeue_notify() == 1ULL);
  CHECK(h.memory.Read<std::uint32_t>(nid_va) == x_notify_sys_ui);
  CHECK(h.memory.Read<std::uint32_t>(nparam_va) == 1U);
  CHECK(dequeue_notify() == 0ULL);

  std::this_thread::sleep_for(std::chrono::milliseconds(45));
  REQUIRE(dequeue_notify() == 1ULL);
  CHECK(h.memory.Read<std::uint32_t>(nid_va) == x_notify_sys_signin_changed);
  REQUIRE(dequeue_notify() == 1ULL);
  CHECK(h.memory.Read<std::uint32_t>(nid_va) == x_notify_sys_ui);
  CHECK(h.memory.Read<std::uint32_t>(nparam_va) == 0U);

  // Second XamShowSigninUIEx with unchanged signed-in mask does NOT spam XN_SYS_SIGNINCHANGED!
  const std::uint32_t panes_out_va = h.scratch_base + 0x160U;
  h.memory.CopyToGuest(ov_va, &ov_init, sizeof(ov_init));
  auto sxctx = h.MakeContext();
  sxctx.r[3] = 1U;
  sxctx.r[4] = 0U;
  sxctx.r[5] = 0U;
  sxctx.r[6] = panes_out_va;
  sxctx.r[7] = 0U;
  sxctx.r[8] = ov_va;
  CHECK(h.CallByOrdinal("xam.xex", 0x02BDU, sxctx) == x_error_io_pending);
  REQUIRE(dequeue_notify() == 1ULL);
  CHECK(h.memory.Read<std::uint32_t>(nid_va) == x_notify_sys_ui);
  CHECK(h.memory.Read<std::uint32_t>(nparam_va) == 1U);

  CHECK(wait_overlapped() == x_error_success);
  CHECK(h.memory.Read<std::uint32_t>(panes_out_va) == 1U);
  REQUIRE(dequeue_notify() == 1ULL);
  CHECK(h.memory.Read<std::uint32_t>(nid_va) == x_notify_sys_ui);
  CHECK(h.memory.Read<std::uint32_t>(nparam_va) == 0U);

  // XamShowGamerCardUI (0x02C8) & XMsgCancelIORequest on in-flight MessageBoxUI.
  auto gc_ctx = h.MakeContext();
  gc_ctx.r[3] = 0U;
  gc_ctx.r[4] = default_offline_xuid_base;
  CHECK(h.CallByOrdinal("xam.xex", 0x02C8U, gc_ctx) == x_error_success);
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  while (dequeue_notify() == 1ULL) {
  }

  h.memory.CopyToGuest(ov_va, &ov_init, sizeof(ov_init));
  auto mb_ctx = h.MakeContext();
  h.WriteStackArg32(mb_ctx, 8U, ov_va);
  CHECK(h.CallByName("xam.xex", "XamShowMessageBoxUI", mb_ctx) == x_error_io_pending);
  auto cancel_ctx = h.MakeContext();
  cancel_ctx.r[3] = ov_va;
  cancel_ctx.r[4] = 1U;
  CHECK(h.CallByName("xam.xex", "XMsgCancelIORequest", cancel_ctx) == x_error_success);
  poll_ov = h.MakeContext();
  poll_ov.r[3] = ov_va;
  poll_ov.r[4] = 0U;
  poll_ov.r[5] = 0U;
  CHECK(h.CallByName("xam.xex", "XamGetOverlappedResult", poll_ov) == x_error_cancelled);

  // 3. XamContentCreateEx disposition in overlapped result + SetThumbnail/GetThumbnail (0x0260/261)
  //    + XamInputGetCapabilities non-gamepad peripheral probe.
  const std::uint32_t root_va = h.scratch_base + 0x200U;
  const std::uint32_t cdata_va = h.scratch_base + 0x240U;
  const std::uint32_t thumb_in_va = h.scratch_base + 0x400U;
  const std::uint32_t thumb_out_va = h.scratch_base + 0x500U;
  const std::uint32_t thumb_sz_va = h.scratch_base + 0x600U;

  (void)WriteGuestString(h.memory, root_va, "p24save", 32U);
  GuestXContentData cdata{};
  cdata.device_id = storage_device_id_hdd;
  cdata.content_type = content_type_saved_game;
  std::memcpy(cdata.file_name, "p24_slot0", 9U);
  h.memory.CopyToGuest(cdata_va, &cdata, sizeof(cdata));

  h.memory.CopyToGuest(ov_va, &ov_init, sizeof(ov_init));
  auto cctx = h.MakeContext();
  cctx.r[3] = 0U;
  cctx.r[4] = root_va;
  cctx.r[5] = cdata_va;
  cctx.r[6] = content_flag_create_always;
  cctx.r[7] = 0U;  // pdwDisposition = NULL -> read via XGetOverlappedResult!
  cctx.r[8] = 0U;
  cctx.r[9] = 0U;
  cctx.r[10] = 0U;
  h.WriteStackArg32(cctx, 8U, ov_va);
  CHECK(h.CallByName("xam.xex", "XamContentCreateEx", cctx) == x_error_io_pending);
  CHECK(wait_overlapped() == x_error_success);
  CHECK(h.memory.Read<std::uint32_t>(out_len_va) == content_disposition_new);

  const std::array<std::uint8_t, 8> thumb_png = {0x89U, 'P', 'N', 'G', 0x0DU, 0x0AU, 0x1AU, 0x0AU};
  h.memory.CopyToGuest(thumb_in_va, thumb_png.data(), thumb_png.size());
  h.memory.CopyToGuest(ov_va, &ov_init, sizeof(ov_init));
  auto st_ctx = h.MakeContext();
  st_ctx.r[3] = 0U;
  st_ctx.r[4] = cdata_va;
  st_ctx.r[5] = thumb_in_va;
  st_ctx.r[6] = static_cast<std::uint32_t>(thumb_png.size());
  st_ctx.r[7] = ov_va;
  CHECK(h.CallByOrdinal("xam.xex", 0x0260U, st_ctx) == x_error_io_pending);
  CHECK(wait_overlapped() == x_error_success);
  CHECK(h.memory.Read<std::uint32_t>(out_len_va) == thumb_png.size());

  // Size probe (pbThumbnail = NULL), then insufficient buffer, then full readback!
  h.memory.Write<std::uint32_t>(thumb_sz_va, 0U);
  auto gt_ctx = h.MakeContext();
  gt_ctx.r[3] = 0U;
  gt_ctx.r[4] = cdata_va;
  gt_ctx.r[5] = 0U;
  gt_ctx.r[6] = thumb_sz_va;
  gt_ctx.r[7] = 0U;
  CHECK(h.CallByOrdinal("xam.xex", 0x0261U, gt_ctx) == x_error_success);
  CHECK(h.memory.Read<std::uint32_t>(thumb_sz_va) == thumb_png.size());

  h.memory.Write<std::uint32_t>(thumb_sz_va, 4U);
  gt_ctx = h.MakeContext();
  gt_ctx.r[3] = 0U;
  gt_ctx.r[4] = cdata_va;
  gt_ctx.r[5] = thumb_out_va;
  gt_ctx.r[6] = thumb_sz_va;
  gt_ctx.r[7] = 0U;
  CHECK(h.CallByOrdinal("xam.xex", 0x0261U, gt_ctx) == x_error_insufficient_buffer);
  CHECK(h.memory.Read<std::uint32_t>(thumb_sz_va) == thumb_png.size());

  h.memory.CopyToGuest(ov_va, &ov_init, sizeof(ov_init));
  gt_ctx = h.MakeContext();
  gt_ctx.r[3] = 0U;
  gt_ctx.r[4] = cdata_va;
  gt_ctx.r[5] = thumb_out_va;
  gt_ctx.r[6] = thumb_sz_va;
  gt_ctx.r[7] = ov_va;
  CHECK(h.CallByOrdinal("xam.xex", 0x0261U, gt_ctx) == x_error_io_pending);
  CHECK(wait_overlapped() == x_error_success);
  std::array<std::uint8_t, 8> read_thumb{};
  h.memory.CopyFromGuest(read_thumb.data(), thumb_out_va, read_thumb.size());
  CHECK(read_thumb == thumb_png);

  auto close_ctx = h.MakeContext();
  close_ctx.r[3] = root_va;
  close_ctx.r[4] = 0U;
  CHECK(h.CallByName("xam.xex", "XamContentClose", close_ctx) == x_error_success);

  // XamInputGetCapabilities: keyboard flag (0x02) -> device_not_connected; ANY_USER (0x01000000) ->
  // success!
  auto ic_ctx = h.MakeContext();
  ic_ctx.r[3] = 0U;
  ic_ctx.r[4] = 0x02U;  // XINPUT_FLAG_KEYBOARD
  ic_ctx.r[5] = h.scratch_base + 0x700U;
  CHECK(h.CallByName("xam.xex", "XamInputGetCapabilities", ic_ctx) == x_error_device_not_connected);

  ic_ctx = h.MakeContext();
  ic_ctx.r[3] = 3U;           // disconnected slot, overridden by XINPUT_FLAG_ANY_USER!
  ic_ctx.r[4] = 0x01000000U;  // XINPUT_FLAG_ANY_USER
  ic_ctx.r[5] = h.scratch_base + 0x700U;
  CHECK(h.CallByName("xam.xex", "XamInputGetCapabilities", ic_ctx) == x_error_success);

  CHECK(h.ks.object_table().RemoveHandle(ev_handle) == x_status_success);
  CHECK(h.ks.object_table().RemoveHandle(listener_h) == x_status_success);
}

// ============================================================================
// 11. P2-5 Complete xam_net Retail Ordinals, NetDll_inet_addr (@26) & System Link
// ============================================================================

TEST_CASE(
    "xam_net registers all retail ordinals incl. NetDll_inet_addr (@26) and runs 2-instance "
    "System Link LAN",
    "[kernel][xam][net]") {
  // 1. Verify NetDll_inet_addr (0x001A / @26) edge cases & WSAEvent handles on offline harness.
  {
    XamTestHarness h;
    h.Init();

    const ExportEntry* inet_exp = h.ks.export_resolver().FindExport("xam.xex", 0x001AU);
    REQUIRE(inet_exp != nullptr);
    CHECK(inet_exp->name == "NetDll_inet_addr");
    CHECK(inet_exp->implemented);

    const std::uint32_t str_va = h.scratch_base + 0x000U;
    auto call_inet_addr = [&](std::string_view text) -> std::uint32_t {
      (void)WriteGuestString(h.memory, str_va, text, 64U);
      auto ctx = h.MakeContext();
      ctx.r[3] = str_va;  // NO caller argument on NetDll_inet_addr!
      return static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", 26U, ctx));
    };

    CHECK(call_inet_addr("127.0.0.1") == 0x7F000001U);
    CHECK(call_inet_addr("0.0.0.0") == 0x00000000U);
    CHECK(call_inet_addr("255.255.255.255") == 0xFFFFFFFFU);
    CHECK(call_inet_addr("10.36.0.17") == 0x0A240011U);
    CHECK(call_inet_addr("invalid.ip") == 0xFFFFFFFFU);
    CHECK(call_inet_addr("127.0.0.256") == 0xFFFFFFFFU);
    CHECK(call_inet_addr("127.0.0") == 0xFFFFFFFFU);
    CHECK(call_inet_addr("") == 0xFFFFFFFFU);

    // Null pointer returns INADDR_NONE (0xFFFFFFFFU).
    auto null_ctx = h.MakeContext();
    null_ctx.r[3] = 0U;
    CHECK(static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", 26U, null_ctx)) == 0xFFFFFFFFU);

    // Verify all newly added retail ordinals are present & implemented in ExportResolver.
    for (const std::pair<std::uint16_t, std::string_view> expected : {
             std::pair<std::uint16_t, std::string_view>{0x0005U, "NetDll_shutdown"},
             std::pair<std::uint16_t, std::string_view>{0x0008U, "NetDll_getsockopt"},
             std::pair<std::uint16_t, std::string_view>{0x0009U, "NetDll_getsockname"},
             std::pair<std::uint16_t, std::string_view>{0x000DU, "NetDll_listen"},
             std::pair<std::uint16_t, std::string_view>{0x000EU, "NetDll_accept"},
             std::pair<std::uint16_t, std::string_view>{0x0014U, "NetDll_recvfrom"},
             std::pair<std::uint16_t, std::string_view>{0x0018U, "NetDll_sendto"},
             std::pair<std::uint16_t, std::string_view>{0x001AU, "NetDll_inet_addr"},
             std::pair<std::uint16_t, std::string_view>{0x001DU, "NetDll_WSACreateEvent"},
             std::pair<std::uint16_t, std::string_view>{0x001EU, "NetDll_WSACloseEvent"},
             std::pair<std::uint16_t, std::string_view>{0x001FU, "NetDll_WSASetEvent"},
             std::pair<std::uint16_t, std::string_view>{0x0020U, "NetDll_WSAResetEvent"},
             std::pair<std::uint16_t, std::string_view>{0x0036U, "NetDll_XNetCreateKey"},
             std::pair<std::uint16_t, std::string_view>{0x0037U, "NetDll_XNetRegisterKey"},
             std::pair<std::uint16_t, std::string_view>{0x0038U, "NetDll_XNetUnregisterKey"},
             std::pair<std::uint16_t, std::string_view>{0x0039U, "NetDll_XNetXnAddrToInAddr"},
             std::pair<std::uint16_t, std::string_view>{0x003FU, "NetDll_XNetUnregisterInAddr"},
         }) {
      const ExportEntry* exp = h.ks.export_resolver().FindExport("xam.xex", expected.first);
      REQUIRE(exp != nullptr);
      CHECK(exp->name == expected.second);
      CHECK(exp->implemented);
    }

    // WSACreateEvent / WSASetEvent / WSAResetEvent / WSACloseEvent round-trip.
    auto ctx = h.MakeContext();
    const auto wsa_ev = static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", 0x001DU, ctx));
    REQUIRE(wsa_ev != 0U);
    {
      const ObjectRef<XEvent> ev_obj = h.ks.object_table().LookupObject<XEvent>(wsa_ev);
      REQUIRE(ev_obj);
      CHECK_FALSE(ev_obj->IsSignaled());

      ctx = h.MakeContext();
      ctx.r[3] = wsa_ev;
      CHECK(h.CallByOrdinal("xam.xex", 0x001FU, ctx) == 1ULL);
      CHECK(ev_obj->IsSignaled());

      ctx = h.MakeContext();
      ctx.r[3] = wsa_ev;
      CHECK(h.CallByOrdinal("xam.xex", 0x0020U, ctx) == 1ULL);
      CHECK_FALSE(ev_obj->IsSignaled());
    }
    ctx = h.MakeContext();
    ctx.r[3] = wsa_ev;
    CHECK(h.CallByOrdinal("xam.xex", 0x001EU, ctx) == 1ULL);

    ctx = h.MakeContext();
    ctx.r[3] = 0xDEADBEEFU;
    CHECK(h.CallByOrdinal("xam.xex", 0x001EU, ctx) == 0ULL);
  }

  // 2. Full 2-instance System Link guest-ABI flow across two independent KernelState instances.
  {
    auto [net_a, net_b] = xello::net::MacNetworkSystem::CreateLocalLoopbackPair(3074U);
    REQUIRE(net_a->PublishSystemLinkService("Gears2-Host", 0x4D53082DU, 3074U));
    REQUIRE(net_b->PublishSystemLinkService("Gears2-Client", 0x4D53082DU, 3074U));

    XamTestHarness ha;
    XamTestHarness hb;
    ha.Init({}, 0x4D53082DU);
    hb.Init({}, 0x4D53082DU);
    ha.ks.SetNetworkSystem(net_a.get());
    hb.ks.SetNetworkSystem(net_b.get());

    // Link status active on both instances.
    auto ctx_a = ha.MakeContext();
    ctx_a.r[3] = 1U;
    CHECK((ha.CallByName("xam.xex", "NetDll_XNetGetEthernetLinkStatus", ctx_a) &
           xello::net::xnet_ethernet_link_active) != 0U);

    // Query title XNADDRs.
    const std::uint32_t xna_a_va = ha.scratch_base + 0x100U;
    const std::uint32_t xna_b_va = hb.scratch_base + 0x100U;
    ctx_a = ha.MakeContext();
    ctx_a.r[3] = 1U;
    ctx_a.r[4] = xna_a_va;
    CHECK((ha.CallByName("xam.xex", "NetDll_XNetGetTitleXnAddr", ctx_a) &
           xello::net::xnet_get_xnaddr_ethernet) != 0U);

    auto ctx_b = hb.MakeContext();
    ctx_b.r[3] = 1U;
    ctx_b.r[4] = xna_b_va;
    CHECK((hb.CallByName("xam.xex", "NetDll_XNetGetTitleXnAddr", ctx_b) &
           xello::net::xnet_get_xnaddr_ethernet) != 0U);

    GuestXnAddr guest_xna_a{};
    GuestXnAddr guest_xna_b{};
    ha.memory.CopyFromGuest(&guest_xna_a, xna_a_va, sizeof(guest_xna_a));
    hb.memory.CopyFromGuest(&guest_xna_b, xna_b_va, sizeof(guest_xna_b));
    CHECK(guest_xna_a.ina.Value() != guest_xna_b.ina.Value());

    // CreateKey + RegisterKey on A, replicate key to B, translate XNADDR <-> IN_ADDR.
    const std::uint32_t kid_va = ha.scratch_base + 0x200U;
    const std::uint32_t key_va = ha.scratch_base + 0x220U;
    ctx_a = ha.MakeContext();
    ctx_a.r[3] = 1U;
    ctx_a.r[4] = kid_va;
    ctx_a.r[5] = key_va;
    REQUIRE(ha.CallByOrdinal("xam.xex", 0x0036U, ctx_a) == x_error_success);

    std::array<std::uint8_t, 8> kid_bytes{};
    std::array<std::uint8_t, 16> key_bytes{};
    ha.memory.CopyFromGuest(kid_bytes.data(), kid_va, kid_bytes.size());
    ha.memory.CopyFromGuest(key_bytes.data(), key_va, key_bytes.size());
    hb.memory.CopyToGuest(hb.scratch_base + 0x200U, kid_bytes.data(), kid_bytes.size());
    hb.memory.CopyToGuest(hb.scratch_base + 0x220U, key_bytes.data(), key_bytes.size());

    ctx_a = ha.MakeContext();
    ctx_a.r[3] = 1U;
    ctx_a.r[4] = kid_va;
    ctx_a.r[5] = key_va;
    REQUIRE(ha.CallByOrdinal("xam.xex", 0x0037U, ctx_a) == x_error_success);

    ctx_b = hb.MakeContext();
    ctx_b.r[3] = 1U;
    ctx_b.r[4] = hb.scratch_base + 0x200U;
    ctx_b.r[5] = hb.scratch_base + 0x220U;
    REQUIRE(hb.CallByOrdinal("xam.xex", 0x0037U, ctx_b) == x_error_success);

    // Copy A's XNADDR into B's guest RAM and resolve via NetDll_XNetXnAddrToInAddr (@0x0039).
    const std::uint32_t remote_xna_va = hb.scratch_base + 0x300U;
    const std::uint32_t out_ina_va = hb.scratch_base + 0x340U;
    hb.memory.CopyToGuest(remote_xna_va, &guest_xna_a, sizeof(guest_xna_a));

    ctx_b = hb.MakeContext();
    ctx_b.r[3] = 1U;
    ctx_b.r[4] = remote_xna_va;
    ctx_b.r[5] = hb.scratch_base + 0x200U;
    ctx_b.r[6] = out_ina_va;
    REQUIRE(hb.CallByOrdinal("xam.xex", 0x0039U, ctx_b) == x_error_success);
    const auto a_in_addr = hb.memory.Read<std::uint32_t>(out_ina_va);
    CHECK(a_in_addr == guest_xna_a.ina.Value());

    // Open UDP sockets on both peers, bind port 3074, sendto/select/recvfrom across peers!
    ctx_a = ha.MakeContext();
    ctx_a.r[3] = 1U;
    ctx_a.r[4] = xello::net::af_inet;
    ctx_a.r[5] = xello::net::sock_dgram;
    ctx_a.r[6] = xello::net::ipproto_udp;
    const auto sock_a =
        static_cast<std::uint32_t>(ha.CallByName("xam.xex", "NetDll_socket", ctx_a));
    REQUIRE(sock_a != xello::net::invalid_socket);

    ctx_b = hb.MakeContext();
    ctx_b.r[3] = 1U;
    ctx_b.r[4] = xello::net::af_inet;
    ctx_b.r[5] = xello::net::sock_dgram;
    ctx_b.r[6] = xello::net::ipproto_udp;
    const auto sock_b =
        static_cast<std::uint32_t>(hb.CallByName("xam.xex", "NetDll_socket", ctx_b));
    REQUIRE(sock_b != xello::net::invalid_socket);

    // Big-endian SOCKADDR_IN for bind(0.0.0.0:3074).
    const auto write_sockaddr = [](xello::memory::Memory& mem, std::uint32_t va, std::uint16_t port,
                                   std::uint32_t ip) {
      mem.ZeroGuest(va, 16U);
      mem.Write<std::uint16_t>(va + 0U, static_cast<std::uint16_t>(xello::net::af_inet));
      mem.Write<std::uint16_t>(va + 2U, port);
      mem.Write<std::uint32_t>(va + 4U, ip);
    };
    const std::uint32_t sa_a_va = ha.scratch_base + 0x400U;
    const std::uint32_t sa_b_va = hb.scratch_base + 0x400U;
    write_sockaddr(ha.memory, sa_a_va, 3074U, xello::net::inaddr_any);
    write_sockaddr(hb.memory, sa_b_va, 3074U, xello::net::inaddr_any);

    ctx_a = ha.MakeContext();
    ctx_a.r[3] = 1U;
    ctx_a.r[4] = sock_a;
    ctx_a.r[5] = sa_a_va;
    ctx_a.r[6] = 16U;
    REQUIRE(ha.CallByName("xam.xex", "NetDll_bind", ctx_a) == 0ULL);

    ctx_b = hb.MakeContext();
    ctx_b.r[3] = 1U;
    ctx_b.r[4] = sock_b;
    ctx_b.r[5] = sa_b_va;
    ctx_b.r[6] = 16U;
    REQUIRE(hb.CallByName("xam.xex", "NetDll_bind", ctx_b) == 0ULL);

    // NetDll_getsockname verifies bound port 3074.
    const std::uint32_t gn_va = ha.scratch_base + 0x440U;
    const std::uint32_t gn_len_va = ha.scratch_base + 0x460U;
    ha.memory.Write<std::uint32_t>(gn_len_va, 16U);
    ctx_a = ha.MakeContext();
    ctx_a.r[3] = 1U;
    ctx_a.r[4] = sock_a;
    ctx_a.r[5] = gn_va;
    ctx_a.r[6] = gn_len_va;
    REQUIRE(ha.CallByOrdinal("xam.xex", 0x0009U, ctx_a) == 0ULL);
    CHECK(ha.memory.Read<std::uint16_t>(gn_va + 2U) == 3074U);

    // Peer B sends a System Link packet directly to Peer A via NetDll_sendto (@0x0018).
    const std::uint32_t tx_va = hb.scratch_base + 0x500U;
    const std::uint32_t to_va = hb.scratch_base + 0x540U;
    const std::string payload = "GEARS2_LAN_PING";
    hb.memory.CopyToGuest(tx_va, payload.data(), payload.size());
    write_sockaddr(hb.memory, to_va, 3074U, a_in_addr);

    ctx_b = hb.MakeContext();
    ctx_b.r[3] = 1U;
    ctx_b.r[4] = sock_b;
    ctx_b.r[5] = tx_va;
    ctx_b.r[6] = payload.size();
    ctx_b.r[7] = 0U;
    ctx_b.r[8] = to_va;
    ctx_b.r[9] = 16U;
    REQUIRE(hb.CallByOrdinal("xam.xex", 0x0018U, ctx_b) == payload.size());

    // Peer A polls NetDll_select and receives via NetDll_recvfrom (@0x0014).
    const std::uint32_t fd_set_va = ha.scratch_base + 0x500U;
    const std::uint32_t tv_va = ha.scratch_base + 0x540U;
    ha.memory.Write<std::uint32_t>(fd_set_va + 0U, 1U);
    ha.memory.Write<std::uint32_t>(fd_set_va + 4U, sock_a);
    ha.memory.Write<std::int32_t>(tv_va + 0U, 0);
    ha.memory.Write<std::int32_t>(tv_va + 4U, 50000);
    ctx_a = ha.MakeContext();
    ctx_a.r[3] = 1U;
    ctx_a.r[4] = 1U;
    ctx_a.r[5] = fd_set_va;
    ctx_a.r[6] = 0U;
    ctx_a.r[7] = 0U;
    ctx_a.r[8] = tv_va;
    REQUIRE(ha.CallByName("xam.xex", "NetDll_select", ctx_a) == 1ULL);
    CHECK(ha.memory.Read<std::uint32_t>(fd_set_va + 0U) == 1U);

    const std::uint32_t rx_va = ha.scratch_base + 0x600U;
    const std::uint32_t from_va = ha.scratch_base + 0x640U;
    const std::uint32_t from_len_va = ha.scratch_base + 0x660U;
    ha.memory.Write<std::uint32_t>(from_len_va, 16U);
    ctx_a = ha.MakeContext();
    ctx_a.r[3] = 1U;
    ctx_a.r[4] = sock_a;
    ctx_a.r[5] = rx_va;
    ctx_a.r[6] = 64U;
    ctx_a.r[7] = 0U;
    ctx_a.r[8] = from_va;
    ctx_a.r[9] = from_len_va;
    REQUIRE(ha.CallByOrdinal("xam.xex", 0x0014U, ctx_a) == payload.size());
    std::string received(payload.size(), '\0');
    ha.memory.CopyFromGuest(received.data(), rx_va, received.size());
    CHECK(received == payload);
    CHECK(ha.memory.Read<std::uint32_t>(from_va + 4U) == guest_xna_b.ina.Value());

    // QoS Listen on A -> QoS Lookup on B -> verify payload & free via QosRelease!
    const std::string qos_blob = "HOST=MARCUS";
    const std::uint32_t qos_data_va = ha.scratch_base + 0x700U;
    ha.memory.CopyToGuest(qos_data_va, qos_blob.data(), qos_blob.size());
    ctx_a = ha.MakeContext();
    ctx_a.r[3] = 1U;
    ctx_a.r[4] = kid_va;
    ctx_a.r[5] = qos_data_va;
    ctx_a.r[6] = qos_blob.size();
    ctx_a.r[7] = 500000U;
    ctx_a.r[8] = xello::net::xnet_qos_listen_enable | xello::net::xnet_qos_listen_set_data |
                 xello::net::xnet_qos_listen_set_bits_per_sec;
    REQUIRE(ha.CallByName("xam.xex", "NetDll_XNetQosListen", ctx_a) == x_error_success);

    const std::uint32_t apxna_va = hb.scratch_base + 0x700U;
    const std::uint32_t apxnkid_va = hb.scratch_base + 0x710U;
    const std::uint32_t apxnkey_va = hb.scratch_base + 0x720U;
    const std::uint32_t qos_out_va = hb.scratch_base + 0x730U;
    hb.memory.Write<std::uint32_t>(apxna_va, remote_xna_va);
    hb.memory.Write<std::uint32_t>(apxnkid_va, hb.scratch_base + 0x200U);
    hb.memory.Write<std::uint32_t>(apxnkey_va, hb.scratch_base + 0x220U);

    ctx_b = hb.MakeContext();
    ctx_b.r[3] = 1U;
    ctx_b.r[4] = 1U;  // cXa = 1
    ctx_b.r[5] = apxna_va;
    ctx_b.r[6] = apxnkid_va;
    ctx_b.r[7] = apxnkey_va;
    ctx_b.r[8] = 0U;
    ctx_b.r[9] = 0U;
    ctx_b.r[10] = 0U;
    hb.WriteStackArg32(ctx_b, 8U, 0U);
    hb.WriteStackArg32(ctx_b, 9U, 0U);
    hb.WriteStackArg32(ctx_b, 10U, 0U);
    hb.WriteStackArg32(ctx_b, 11U, qos_out_va);
    REQUIRE(hb.CallByName("xam.xex", "NetDll_XNetQosLookup", ctx_b) == x_error_success);

    const auto qos_struct_va = hb.memory.Read<std::uint32_t>(qos_out_va);
    REQUIRE(qos_struct_va != 0U);
    CHECK(hb.memory.Read<std::uint32_t>(qos_struct_va + 0U) == 1U);  // cxnqos
    CHECK(hb.memory.Read<std::uint32_t>(qos_struct_va + 4U) == 0U);  // cxnqosPending
    const auto cb_data = hb.memory.Read<std::uint16_t>(qos_struct_va + 8U + 6U);
    const auto pb_data = hb.memory.Read<std::uint32_t>(qos_struct_va + 8U + 8U);
    REQUIRE(cb_data == qos_blob.size());
    REQUIRE(pb_data != 0U);
    std::string qos_rx(cb_data, '\0');
    hb.memory.CopyFromGuest(qos_rx.data(), pb_data, qos_rx.size());
    CHECK(qos_rx == qos_blob);

    ctx_b = hb.MakeContext();
    ctx_b.r[3] = 1U;
    ctx_b.r[4] = qos_struct_va;
    REQUIRE(hb.CallByName("xam.xex", "NetDll_XNetQosRelease", ctx_b) == x_error_success);

    // UnregisterInAddr & UnregisterKey & closesocket cleanup.
    ctx_b = hb.MakeContext();
    ctx_b.r[3] = 1U;
    ctx_b.r[4] = a_in_addr;
    CHECK(hb.CallByOrdinal("xam.xex", 0x003FU, ctx_b) == x_error_success);

    ctx_a = ha.MakeContext();
    ctx_a.r[3] = 1U;
    ctx_a.r[4] = kid_va;
    CHECK(ha.CallByOrdinal("xam.xex", 0x0038U, ctx_a) == x_error_success);

    ctx_a = ha.MakeContext();
    ctx_a.r[3] = 1U;
    ctx_a.r[4] = sock_a;
    CHECK(ha.CallByName("xam.xex", "NetDll_closesocket", ctx_a) == 0ULL);
    ctx_b = hb.MakeContext();
    ctx_b.r[3] = 1U;
    ctx_b.r[4] = sock_b;
    CHECK(hb.CallByName("xam.xex", "NetDll_closesocket", ctx_b) == 0ULL);

    ha.ks.SetNetworkSystem(nullptr);
    hb.ks.SetNetworkSystem(nullptr);
    net_a->Shutdown();
    net_b->Shutdown();
  }
}

// ============================================================================
// 12. Sprint 7 XAM ABI Fixes, [S6-KRN-03] Overlapped APC & Storage/Profile Hardening
// ============================================================================

TEST_CASE(
    "Sprint 7 XAM ABI fixes: GuestXDeviceData 80B canary, XamGetSystemVersion, "
    "XamShowMessageBoxUIEx 10-arg, XMsgCompleteIORequest, XCustom*, and ANY_USER input",
    "[kernel][xam]") {
  static_assert(sizeof(GuestXDeviceData) == 0x50U);

  XamTestHarness h;
  h.Init();

  // 1. GuestXDeviceData must write strictly 0x50 (80) bytes — zero bytes overwritten past +0x50!
  //    Guards against Diablo III 0x82538C40 (r29 smash -> 0x00000624 fault) and Forza 4 callers.
  constexpr std::size_t k_canary_region = 0x120U;
  const std::uint32_t dev_va = h.scratch_base + 0x100U;
  std::vector<std::uint8_t> canary(k_canary_region, 0xCCU);
  h.memory.CopyToGuest(dev_va, canary.data(), canary.size());

  auto ctx = h.MakeContext();
  ctx.r[3] = storage_device_id_hdd;
  ctx.r[4] = dev_va;
  REQUIRE(h.CallByName("xam.xex", "XamContentGetDeviceData", ctx) == x_error_success);

  GuestXDeviceData dev_data{};
  h.memory.CopyFromGuest(&dev_data, dev_va, sizeof(dev_data));
  CHECK(dev_data.device_id.Value() == storage_device_id_hdd);
  CHECK(dev_data.device_type.Value() == 1U);
  CHECK(dev_data.total_bytes.Value() > 0ULL);
  CHECK(dev_data.free_bytes.Value() > 0ULL);
  CHECK(h.ReadUtf16Guest(dev_va + static_cast<std::uint32_t>(
                                      offsetof(GuestXDeviceData, friendly_name))) == "Hard Drive");

  std::vector<std::uint8_t> after_bytes(k_canary_region, 0U);
  h.memory.CopyFromGuest(after_bytes.data(), dev_va, after_bytes.size());
  for (std::size_t i = sizeof(GuestXDeviceData); i < k_canary_region; ++i) {
    REQUIRE(after_bytes[i] == 0xCCU);
  }

  // Same 80-byte canary check via XamContentCreateDeviceEnumerator + XamEnumerate.
  const std::uint32_t dev_buf_sz_va = h.scratch_base + 0x300U;
  const std::uint32_t dev_enum_h_va = h.scratch_base + 0x304U;
  const std::uint32_t dev_ov_va = h.scratch_base + 0x320U;
  h.memory.CopyToGuest(dev_va, canary.data(), canary.size());

  ctx = h.MakeContext();
  ctx.r[3] = 0U;
  ctx.r[4] = 0U;
  ctx.r[5] = 1U;
  ctx.r[6] = dev_buf_sz_va;
  ctx.r[7] = dev_enum_h_va;
  REQUIRE(h.CallByName("xam.xex", "XamContentCreateDeviceEnumerator", ctx) == x_error_success);
  CHECK(h.memory.Read<std::uint32_t>(dev_buf_sz_va) == sizeof(GuestXDeviceData));
  const auto dev_enum_h = h.memory.Read<std::uint32_t>(dev_enum_h_va);

  h.memory.ZeroGuest(dev_ov_va, sizeof(GuestXamOverlapped));
  ctx = h.MakeContext();
  ctx.r[3] = dev_enum_h;
  ctx.r[4] = 0U;
  ctx.r[5] = dev_va;
  ctx.r[6] = sizeof(GuestXDeviceData);
  ctx.r[7] = 0U;
  ctx.r[8] = dev_ov_va;
  REQUIRE(h.CallByName("xam.xex", "XamEnumerate", ctx) == x_error_io_pending);
  GuestXamOverlapped ov_out{};
  h.memory.CopyFromGuest(&ov_out, dev_ov_va, sizeof(ov_out));
  CHECK(ov_out.result.Value() == x_error_success);
  CHECK(ov_out.length.Value() == 1U);

  h.memory.CopyFromGuest(after_bytes.data(), dev_va, after_bytes.size());
  for (std::size_t i = sizeof(GuestXDeviceData); i < k_canary_region; ++i) {
    REQUIRE(after_bytes[i] == 0xCCU);
  }
  CHECK(h.ks.object_table().RemoveHandle(dev_enum_h) == x_status_success);

  // Unmapped guest destination pointer in XamContentGetDeviceData returns INVALID_PARAMETER.
  ctx = h.MakeContext();
  ctx.r[3] = storage_device_id_hdd;
  ctx.r[4] = 0x00001000U;
  CHECK(h.CallByName("xam.xex", "XamContentGetDeviceData", ctx) == x_error_invalid_parameter);

  // 2. XamGetSystemVersion (0x0282) returns packed retail dashboard version 2.0.17559.0
  //    (0x20449700), passing Diablo III & Forza 4 >= 0x20096B00 / >= 0x200CE900 checks.
  ctx = h.MakeContext();
  const auto sys_ver =
      static_cast<std::uint32_t>(h.CallByName("xam.xex", "XamGetSystemVersion", ctx));
  CHECK(sys_ver == 0x20449700U);
  CHECK(sys_ver >= 0x20096B00U);
  CHECK(sys_ver >= 0x200CE900U);

  // 3. XamShowMessageBoxUIEx (0x02DC) authentic 10-arg ABI:
  //    arg 7 (r10) is unk_arg (must NOT be written!), arg 8 (SP+0x54) = result_ptr,
  //    arg 9 (SP+0x5C) = overlapped_ptr.
  GetXamState(h.ks).SetUiCallback([](const UiDialogRequest& /*req*/) {
    UiDialogResponse resp{};
    resp.result_code = x_error_success;
    resp.selected_button = 2U;
    return resp;
  });
  const std::uint32_t unk_canary_va = h.scratch_base + 0x400U;
  const std::uint32_t msg_res_va = h.scratch_base + 0x440U;
  const std::uint32_t msg_ov_va = h.scratch_base + 0x480U;
  h.memory.Write<std::uint32_t>(unk_canary_va, 0xAAAAAAAAU);
  h.memory.Write<std::uint32_t>(msg_res_va, 0xDEADBEEFU);
  h.memory.ZeroGuest(msg_ov_va, sizeof(GuestXamOverlapped));

  ctx = h.MakeContext();
  ctx.r[3] = 0U;
  ctx.r[4] = 0U;
  ctx.r[5] = 0U;
  ctx.r[6] = 0U;
  ctx.r[7] = 0U;
  ctx.r[8] = 0U;
  ctx.r[9] = 0U;
  ctx.r[10] = unk_canary_va;  // arg 7: unk_arg
  h.WriteStackArg32(ctx, 8U, msg_res_va);
  h.WriteStackArg32(ctx, 9U, msg_ov_va);
  CHECK(h.CallByName("xam.xex", "XamShowMessageBoxUIEx", ctx) == x_error_io_pending);
  CHECK(h.memory.Read<std::uint32_t>(unk_canary_va) == 0xAAAAAAAAU);
  CHECK(h.memory.Read<std::uint32_t>(msg_res_va) == 2U);
  h.memory.CopyFromGuest(&ov_out, msg_ov_va, sizeof(ov_out));
  CHECK(ov_out.result.Value() == x_error_success);
  GetXamState(h.ks).SetUiCallback({});

  // 4. XMsgCompleteIORequest (0x01F5) completes XOVERLAPPED and signals tagged hEvent.
  const ExportEntry* msg_complete_exp = h.ks.export_resolver().FindExport("xam.xex", 0x01F5U);
  REQUIRE(msg_complete_exp != nullptr);
  CHECK(msg_complete_exp->name == "XMsgCompleteIORequest");
  CHECK(msg_complete_exp->implemented);

  auto ev = MakeObject<XEvent>(&h.ks);
  REQUIRE(ev->Initialize(EventType::kNotificationEvent, /*initial_state=*/false));
  std::uint32_t ev_handle = x_invalid_handle_value;
  REQUIRE(h.ks.object_table().AddHandle(ev, &ev_handle) == x_status_success);

  GuestXamOverlapped msg_ov{};
  msg_ov.result = x_error_io_pending;
  msg_ov.event = ev_handle | 1U;
  h.memory.CopyToGuest(msg_ov_va, &msg_ov, sizeof(msg_ov));

  ctx = h.MakeContext();
  ctx.r[3] = msg_ov_va;
  ctx.r[4] = x_error_success;
  ctx.r[5] = 0U;
  ctx.r[6] = 0x123U;
  CHECK(h.CallByOrdinal("xam.xex", 0x01F5U, ctx) == x_error_success);
  CHECK(ev->IsSignaled());

  const std::uint32_t ov_len_va = h.scratch_base + 0x4C0U;
  auto octx = h.MakeContext();
  octx.r[3] = msg_ov_va;
  octx.r[4] = ov_len_va;
  octx.r[5] = 0U;
  CHECK(h.CallByName("xam.xex", "XamGetOverlappedResult", octx) == x_error_success);
  CHECK(h.memory.Read<std::uint32_t>(ov_len_va) == 0x123U);

  // Null overlapped pointer returns ERROR_INVALID_PARAMETER.
  ctx = h.MakeContext();
  ctx.r[3] = 0U;
  CHECK(h.CallByOrdinal("xam.xex", 0x01F5U, ctx) == x_error_invalid_parameter);
  CHECK(h.ks.object_table().RemoveHandle(ev_handle) == x_status_success);

  // 5. XCustom* dynamic action family (0x01DA..0x01DF, incl. Halo 4 @477 / 0x01DD).
  for (const std::pair<std::uint16_t, std::string_view> exp_entry : {
           std::pair<std::uint16_t, std::string_view>{0x01DAU, "XCustomSetDynamicActions"},
           std::pair<std::uint16_t, std::string_view>{0x01DBU, "XCustomGetLastActionPress"},
           std::pair<std::uint16_t, std::string_view>{0x01DCU, "XCustomGetLastActionPressEx"},
           std::pair<std::uint16_t, std::string_view>{0x01DDU, "XCustomRegisterDynamicActions"},
           std::pair<std::uint16_t, std::string_view>{0x01DEU, "XCustomUnregisterDynamicActions"},
           std::pair<std::uint16_t, std::string_view>{0x01DFU, "XCustomGetCurrentGamercard"},
       }) {
    const ExportEntry* e = h.ks.export_resolver().FindExport("xam.xex", exp_entry.first);
    REQUIRE(e != nullptr);
    CHECK(e->name == exp_entry.second);
    CHECK(e->implemented);
  }

  ctx = h.MakeContext();
  CHECK(h.CallByOrdinal("xam.xex", 0x01DDU, ctx) == x_error_success);
  ctx = h.MakeContext();
  CHECK(h.CallByOrdinal("xam.xex", 0x01DEU, ctx) == x_error_success);
  ctx = h.MakeContext();
  ctx.r[3] = 0U;
  ctx.r[4] = default_offline_xuid_base;
  ctx.r[5] = 0U;
  ctx.r[6] = 0U;
  CHECK(h.CallByOrdinal("xam.xex", 0x01DAU, ctx) == x_error_success);

  const std::uint32_t out_a_va = h.scratch_base + 0x500U;
  const std::uint32_t out_b_va = h.scratch_base + 0x508U;
  const std::uint32_t out_c_va = h.scratch_base + 0x510U;
  h.memory.Write<std::uint32_t>(out_a_va, 0xDEADBEEFU);
  h.memory.Write<std::uint32_t>(out_b_va, 0xCAFEBABEU);
  h.memory.Write<std::uint64_t>(out_c_va, 0x1122334455667788ULL);

  ctx = h.MakeContext();
  ctx.r[3] = out_a_va;
  ctx.r[4] = out_b_va;
  CHECK(h.CallByOrdinal("xam.xex", 0x01DBU, ctx) == x_error_not_found);
  CHECK(h.memory.Read<std::uint32_t>(out_a_va) == 0U);
  CHECK(h.memory.Read<std::uint32_t>(out_b_va) == 0U);

  h.memory.Write<std::uint32_t>(out_a_va, 0x1234U);
  h.memory.Write<std::uint32_t>(out_b_va, 0x5678U);
  ctx = h.MakeContext();
  ctx.r[3] = out_a_va;
  ctx.r[4] = out_b_va;
  ctx.r[5] = out_c_va;
  CHECK(h.CallByOrdinal("xam.xex", 0x01DCU, ctx) == x_error_not_found);
  CHECK(h.memory.Read<std::uint32_t>(out_a_va) == 0U);
  CHECK(h.memory.Read<std::uint32_t>(out_b_va) == 0U);
  CHECK(h.memory.Read<std::uint64_t>(out_c_va) == 0ULL);

  h.memory.Write<std::uint32_t>(out_a_va, 0x99U);
  h.memory.Write<std::uint64_t>(out_c_va, 0xFFEEDDCCBBAA9988ULL);
  ctx = h.MakeContext();
  ctx.r[3] = out_a_va;
  ctx.r[4] = out_c_va;
  CHECK(h.CallByOrdinal("xam.xex", 0x01DFU, ctx) == 0ULL);
  CHECK(h.memory.Read<std::uint32_t>(out_a_va) == 0U);
  CHECK(h.memory.Read<std::uint64_t>(out_c_va) == 0ULL);

  // 6. XamInputGetState / XamInputSetState honor XINPUT_FLAG_ANY_USER (0x01000000).
  const std::uint32_t pad_state_va = h.scratch_base + 0x540U;
  const std::uint32_t pad_vib_va = h.scratch_base + 0x580U;
  h.memory.ZeroGuest(pad_vib_va, 8U);

  ctx = h.MakeContext();
  ctx.r[3] = 3U;  // disconnected slot without ANY_USER
  ctx.r[4] = 0U;
  ctx.r[5] = pad_state_va;
  CHECK(h.CallByName("xam.xex", "XamInputGetState", ctx) == x_error_device_not_connected);

  ctx = h.MakeContext();
  ctx.r[3] = 3U;
  ctx.r[4] = 0x01000000U;  // XINPUT_FLAG_ANY_USER resolves slot 0!
  ctx.r[5] = pad_state_va;
  CHECK(h.CallByName("xam.xex", "XamInputGetState", ctx) == x_error_success);

  ctx = h.MakeContext();
  ctx.r[3] = 3U;
  ctx.r[4] = 0x01000000U;
  ctx.r[5] = pad_vib_va;
  CHECK(h.CallByName("xam.xex", "XamInputSetState", ctx) == x_error_success);
}

TEST_CASE(
    "Sprint 7 [S6-KRN-03]: CompleteOverlapped passes pCompletionContext (r5) to APC and worker",
    "[kernel][xam]") {
  xello::memory::Memory mem;
  xello::vfs::VirtualFileSystem vfs;
  KernelState ks;
  xello::cpu::a64::A64Backend backend;

  REQUIRE(mem.Initialize());
  xello::cpu::a64::A64BackendConfig bcfg{};
  bcfg.code_cache_size = 8U * 1024U * 1024U;
  REQUIRE(backend.Initialize(&mem, bcfg));

  KernelConfig kcfg{};
  kcfg.memory = &mem;
  kcfg.vfs = &vfs;
  kcfg.a64_backend = &backend;
  REQUIRE(ks.Initialize(kcfg));
  xello::kernel::xboxkrnl::RegisterXboxkrnlExports(ks);
  REQUIRE(RegisterXamExports(ks) > 0U);

  const std::uint32_t code_va =
      mem.AllocateVirtual(0x10000U, 0x1000U, xello::memory::PageAccess::kExecuteReadWrite);
  const std::uint32_t scratch_va =
      mem.AllocateVirtual(0x10000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(code_va != 0U);
  REQUIRE(scratch_va != 0U);

  const std::uint32_t ov_va = scratch_va + 0x100U;
  const std::uint32_t out_va = scratch_va + 0x200U;
  mem.ZeroGuest(out_va, 16U);

  // PPC completion routine(r3=result, r4=length, r5=pCompletionContext):
  //   lis r7, hi(out_va); ori r7, r7, lo(out_va)
  //   stw r3, 0(r7); stw r4, 4(r7); stw r5, 8(r7); blr
  constexpr auto ppc_addis = [](std::uint32_t rd, std::uint32_t ra, std::int16_t simm) noexcept {
    return (15U << 26U) | (rd << 21U) | (ra << 16U) | static_cast<std::uint16_t>(simm);
  };
  constexpr auto ppc_ori = [](std::uint32_t ra, std::uint32_t rs, std::uint16_t uimm) noexcept {
    return (24U << 26U) | (rs << 21U) | (ra << 16U) | uimm;
  };
  constexpr auto ppc_stw = [](std::uint32_t rs, std::uint32_t ra, std::int16_t d) noexcept {
    return (36U << 26U) | (rs << 21U) | (ra << 16U) | static_cast<std::uint16_t>(d);
  };
  const std::array<std::uint32_t, 6U> comp_prog = {{
      ppc_addis(7U, 0U, static_cast<std::int16_t>(out_va >> 16U)),
      ppc_ori(7U, 7U, static_cast<std::uint16_t>(out_va & 0xFFFFU)),
      ppc_stw(3U, 7U, 0),
      ppc_stw(4U, 7U, 4),
      ppc_stw(5U, 7U, 8),
      0x4E800020U,  // blr
  }};
  for (std::size_t i = 0U; i < comp_prog.size(); ++i) {
    mem.Write<std::uint32_t>(code_va + static_cast<std::uint32_t>(i * 4U), comp_prog[i]);
  }

  // Path A: Active XThread -> EnqueueApc passes ov.completion_context (NOT ov_va) as r5!
  constexpr std::uint32_t k_apc_context = 0xCAFE1234U;
  GuestXamOverlapped ov{};
  ov.completion_routine = code_va;
  ov.completion_context = k_apc_context;
  mem.CopyToGuest(ov_va, &ov, sizeof(ov));

  std::atomic<std::uint32_t> delay_status{0xDEADU};
  auto submitter =
      MakeObject<XHostThread>(&ks, "test-ov-ctx-apc", [&](XHostThread& self) -> std::uint32_t {
        CompleteOverlapped(ks, ov_va, x_error_success, 0U, 0x555U);
        CHECK(mem.Read<std::uint32_t>(out_va + 8U) == 0U);
        delay_status.store(self.DelayExecution(/*alertable=*/true, 0), std::memory_order_release);
        return 0U;
      });
  REQUIRE(submitter->Create(/*register_in_kernel=*/true));
  submitter->Join();
  CHECK(delay_status.load() == x_status_user_apc);
  CHECK(mem.Read<std::uint32_t>(out_va + 0U) == x_error_success);
  CHECK(mem.Read<std::uint32_t>(out_va + 4U) == 0x555U);
  CHECK(mem.Read<std::uint32_t>(out_va + 8U) == k_apc_context);
  CHECK(mem.Read<std::uint32_t>(out_va + 8U) != ov_va);

  // Path B: Non-XThread host call -> XamTaskWorkerPool fallback ALSO passes ov.completion_context!
  constexpr std::uint32_t k_worker_context = 0xBEEF5678U;
  mem.ZeroGuest(out_va, 16U);
  ov.completion_context = k_worker_context;
  mem.CopyToGuest(ov_va, &ov, sizeof(ov));

  CompleteOverlapped(ks, ov_va, x_error_cancelled, x_error_cancelled, 0x99U);
  for (int i = 0; i < 200 && mem.Read<std::uint32_t>(out_va + 8U) == 0U; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  CHECK(mem.Read<std::uint32_t>(out_va + 0U) == x_error_cancelled);
  CHECK(mem.Read<std::uint32_t>(out_va + 4U) == 0x99U);
  CHECK(mem.Read<std::uint32_t>(out_va + 8U) == k_worker_context);
  CHECK(mem.Read<std::uint32_t>(out_va + 8U) != ov_va);

  ks.Shutdown();
  backend.Shutdown();
  mem.Shutdown();
}

TEST_CASE(
    "Sprint 7 XAM UI & Overlapped hardening: hEvent==0 wait, DeviceSelector fields, headless "
    "auto-signin",
    "[kernel][xam]") {
  TempDirGuard tmp("xello_s7_ui_ov");
  XamConfig xam_cfg{};
  xam_cfg.content_root = tmp.path() / "content";
  xam_cfg.profile_root = tmp.path() / "profiles";

  XamTestHarness h;
  h.Init(xam_cfg);
  GetXamState(h.ks).set_force_async_ui_completion(true);

  const std::uint32_t ov_va = h.scratch_base + 0x100U;
  const std::uint32_t dev_out_va = h.scratch_base + 0x140U;
  const std::uint32_t out_len_va = h.scratch_base + 0x144U;
  const std::uint32_t nid_va = h.scratch_base + 0x148U;
  const std::uint32_t nparam_va = h.scratch_base + 0x14CU;

  // 1. Blocking XamGetOverlappedResult(wait=TRUE) with hEvent == 0 waits cleanly on deferred UI!
  h.memory.ZeroGuest(ov_va, sizeof(GuestXamOverlapped));
  h.memory.Write<std::uint32_t>(dev_out_va, 0U);
  auto ctx = h.MakeContext();
  ctx.r[3] = 0U;
  ctx.r[4] = content_type_saved_game;
  ctx.r[5] = 0U;
  ctx.r[6] = 8192ULL;
  ctx.r[7] = dev_out_va;
  ctx.r[8] = ov_va;
  REQUIRE(h.CallByName("xam.xex", "XamShowDeviceSelectorUI", ctx) == x_error_io_pending);

  auto poll = h.MakeContext();
  poll.r[3] = ov_va;
  poll.r[4] = out_len_va;
  poll.r[5] = 0U;
  CHECK(h.CallByName("xam.xex", "XamGetOverlappedResult", poll) == x_error_io_incomplete);

  auto wait_ctx = h.MakeContext();
  wait_ctx.r[3] = ov_va;
  wait_ctx.r[4] = out_len_va;
  wait_ctx.r[5] = 1U;  // bWait = TRUE with hEvent == 0!
  CHECK(h.CallByName("xam.xex", "XamGetOverlappedResult", wait_ctx) == x_error_success);
  CHECK(h.memory.Read<std::uint32_t>(dev_out_va) == storage_device_id_hdd);

  // 2. XamShowDeviceSelectorUI populates content_type & total_requested and rejects null out ptr.
  std::uint32_t captured_type = 0U;
  std::uint64_t captured_bytes = 0ULL;
  GetXamState(h.ks).SetUiCallback([&](const UiDialogRequest& req) {
    captured_type = req.content_type;
    captured_bytes = req.total_requested;
    UiDialogResponse resp{};
    resp.result_code = x_error_success;
    resp.selected_device_id = 0U;  // should default to storage_device_id_hdd
    return resp;
  });

  h.memory.ZeroGuest(ov_va, sizeof(GuestXamOverlapped));
  h.memory.Write<std::uint32_t>(dev_out_va, 0U);
  ctx = h.MakeContext();
  ctx.r[3] = 0U;
  ctx.r[4] = content_type_saved_game;
  ctx.r[5] = 0U;
  ctx.r[6] = 0x123456ULL;
  ctx.r[7] = dev_out_va;
  ctx.r[8] = ov_va;
  REQUIRE(h.CallByName("xam.xex", "XamShowDeviceSelectorUI", ctx) == x_error_io_pending);
  wait_ctx = h.MakeContext();
  wait_ctx.r[3] = ov_va;
  wait_ctx.r[4] = out_len_va;
  wait_ctx.r[5] = 1U;
  CHECK(h.CallByName("xam.xex", "XamGetOverlappedResult", wait_ctx) == x_error_success);
  CHECK(captured_type == content_type_saved_game);
  CHECK(captured_bytes == 0x123456ULL);
  CHECK(h.memory.Read<std::uint32_t>(dev_out_va) == storage_device_id_hdd);
  GetXamState(h.ks).SetUiCallback({});

  // Reject null output buffer in DeviceSelectorUI and KeyboardUI.
  ctx = h.MakeContext();
  ctx.r[7] = 0U;
  CHECK(h.CallByName("xam.xex", "XamShowDeviceSelectorUI", ctx) == x_error_invalid_parameter);

  ctx = h.MakeContext();
  ctx.r[8] = 0U;
  ctx.r[9] = 32U;
  CHECK(h.CallByName("xam.xex", "XamShowKeyboardUI", ctx) == x_error_invalid_parameter);

  // 3. Headless XamShowSigninUI auto-signs-in slot 0 when signed_in_mask == 0 with clean
  //    deferred ordering: XN_SYS_UI(1) -> XN_SYS_SIGNINCHANGED(1) (once) -> XN_SYS_UI(0).
  auto lctx = h.MakeContext();
  lctx.r[3] = 0xFFFFFFFFFFFFFFFFULL;
  const auto listener_h =
      static_cast<std::uint32_t>(h.CallByName("xam.xex", "XamNotifyCreateListener", lctx));
  REQUIRE(listener_h != 0U);
  const auto dequeue_notify = [&]() -> std::uint64_t {
    auto nctx = h.MakeContext();
    nctx.r[3] = listener_h;
    nctx.r[4] = 0U;
    nctx.r[5] = nid_va;
    nctx.r[6] = nparam_va;
    return h.CallByName("xam.xex", "XNotifyGetNext", nctx);
  };

  CHECK(GetXamState(h.ks).profile_manager().SignOut(0U));
  REQUIRE(GetXamState(h.ks).profile_manager().GetSignedInMask() == 0U);
  while (dequeue_notify() == 1ULL) {
  }

  ctx = h.MakeContext();
  ctx.r[3] = 1U;
  ctx.r[4] = 0U;
  CHECK(h.CallByName("xam.xex", "XamShowSigninUI", ctx) == x_error_success);

  REQUIRE(dequeue_notify() == 1ULL);
  CHECK(h.memory.Read<std::uint32_t>(nid_va) == x_notify_sys_ui);
  CHECK(h.memory.Read<std::uint32_t>(nparam_va) == 1U);
  CHECK(dequeue_notify() == 0ULL);

  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  CHECK(GetXamState(h.ks).profile_manager().GetSignedInMask() == 1U);
  REQUIRE(dequeue_notify() == 1ULL);
  CHECK(h.memory.Read<std::uint32_t>(nid_va) == x_notify_sys_signin_changed);
  CHECK(h.memory.Read<std::uint32_t>(nparam_va) == 1U);
  REQUIRE(dequeue_notify() == 1ULL);
  CHECK(h.memory.Read<std::uint32_t>(nid_va) == x_notify_sys_ui);
  CHECK(h.memory.Read<std::uint32_t>(nparam_va) == 0U);
  CHECK(dequeue_notify() == 0ULL);

  CHECK(h.ks.object_table().RemoveHandle(listener_h) == x_status_success);
}

TEST_CASE(
    "Sprint 7 XAM profile settings & content storage hardening: multi-XUID, UTF-16BE bytes, "
    "persistence, wildcard enum, private buffer & atomic close",
    "[kernel][xam]") {
  TempDirGuard tmp("xello_s7_storage_profile");
  XamConfig xam_cfg{};
  xam_cfg.content_root = tmp.path() / "content";
  xam_cfg.profile_root = tmp.path() / "profiles";

  // 1. Multi-XUID profile settings read, multi-byte UTF-8 -> exact UTF-16BE byte size,
  //    user_index_any size query when signed out, and cross-session disk persistence.
  constexpr std::uint32_t k_unicode_setting_id = 0x40400001U;  // type=4 (kUnicode), size=0x40
  const std::string utf8_val = "A\xC3\xA9\xE2\x82\xAC";        // "Aé€": 3 UTF-16 units + NUL = 8 B
  const std::array<std::uint8_t, 6U> bin_val = {0xDEU, 0xADU, 0xBEU, 0xEFU, 0x42U, 0x99U};

  {
    XamTestHarness h;
    h.Init(xam_cfg, 0x394F07D4U);

    // Write unicode + binary settings via XamUserWriteProfileSettings (with XOVERLAPPED).
    const std::uint32_t write_arr_va = h.scratch_base + 0x100U;
    const std::uint32_t str_payload_va = h.scratch_base + 0x200U;
    const std::uint32_t bin_payload_va = h.scratch_base + 0x280U;
    const std::uint32_t ov_va = h.scratch_base + 0x300U;

    // Encode "Aé€\0" as UTF-16BE directly in guest RAM.
    h.memory.Write<std::uint16_t>(str_payload_va + 0U, 0x0041U);
    h.memory.Write<std::uint16_t>(str_payload_va + 2U, 0x00E9U);
    h.memory.Write<std::uint16_t>(str_payload_va + 4U, 0x20ACU);
    h.memory.Write<std::uint16_t>(str_payload_va + 6U, 0x0000U);
    h.memory.CopyToGuest(bin_payload_va, bin_val.data(), bin_val.size());

    std::array<GuestXUserProfileSetting, 2U> to_write{};
    to_write[0].source = 2U;
    to_write[0].setting_id = k_unicode_setting_id;
    to_write[0].data.type = static_cast<std::uint8_t>(SettingDataType::kUnicode);
    to_write[0].data.value.unicode.size = 8U;  // cbData = 8 bytes (3 units + NUL)
    to_write[0].data.value.unicode.ptr = str_payload_va;

    to_write[1].source = 2U;
    to_write[1].setting_id = setting_id_title_specific1;
    to_write[1].data.type = static_cast<std::uint8_t>(SettingDataType::kBinary);
    to_write[1].data.value.binary.size = static_cast<std::uint32_t>(bin_val.size());
    to_write[1].data.value.binary.ptr = bin_payload_va;

    h.memory.CopyToGuest(write_arr_va, to_write.data(), sizeof(to_write));
    h.memory.ZeroGuest(ov_va, sizeof(GuestXamOverlapped));

    auto wctx = h.MakeContext();
    wctx.r[3] = 0U;  // title_id (0 = current title)
    wctx.r[4] = 0U;  // user_index
    wctx.r[5] = 2U;  // count
    wctx.r[6] = write_arr_va;
    wctx.r[7] = ov_va;
    REQUIRE(h.CallByName("xam.xex", "XamUserWriteProfileSettings", wctx) == x_error_io_pending);
    GuestXamOverlapped ov_res{};
    h.memory.CopyFromGuest(&ov_res, ov_va, sizeof(ov_res));
    CHECK(ov_res.result.Value() == x_error_success);

    // Multi-XUID read: [signed_in_xuid, unknown_remote_xuid] x 2 settings = 4 returned settings!
    const std::uint32_t xuids_va = h.scratch_base + 0x400U;
    const std::uint32_t ids_va = h.scratch_base + 0x420U;
    const std::uint32_t size_va = h.scratch_base + 0x440U;
    const std::uint32_t result_va = h.scratch_base + 0x500U;

    const auto local_prof = GetXamState(h.ks).profile_manager().GetProfile(0U);
    REQUIRE(local_prof.has_value());
    const std::uint64_t local_xuid = local_prof.has_value() ? local_prof->xuid : 0ULL;
    h.memory.Write<std::uint64_t>(xuids_va + 0U, local_xuid);
    h.memory.Write<std::uint64_t>(xuids_va + 8U, 0xE000999988887777ULL);
    h.memory.Write<std::uint32_t>(ids_va + 0U, k_unicode_setting_id);
    h.memory.Write<std::uint32_t>(ids_va + 4U, setting_id_title_specific1);
    h.memory.Write<std::uint32_t>(size_va, 0U);

    // Size query (buffer_ptr == 0) returns ERROR_INSUFFICIENT_BUFFER synchronously.
    auto rctx = h.MakeContext();
    rctx.r[3] = 0U;
    rctx.r[4] = 0U;
    rctx.r[5] = 2U;
    rctx.r[6] = xuids_va;
    rctx.r[7] = 2U;
    rctx.r[8] = ids_va;
    rctx.r[9] = size_va;
    rctx.r[10] = 0U;
    h.WriteStackArg32(rctx, 8U, 0U);
    CHECK(h.CallByName("xam.xex", "XamUserReadProfileSettings", rctx) ==
          x_error_insufficient_buffer);
    const auto req_bytes = h.memory.Read<std::uint32_t>(size_va);
    REQUIRE(req_bytes >= sizeof(GuestXUserReadProfileSettingsResult) +
                             (4U * sizeof(GuestXUserProfileSetting)) + 8U + bin_val.size());

    // Full read populates 4 entries: first 2 with values, next 2 for unknown XUID as kNoValue.
    h.memory.ZeroGuest(ov_va, sizeof(GuestXamOverlapped));
    rctx = h.MakeContext();
    rctx.r[3] = 0U;
    rctx.r[4] = 0U;
    rctx.r[5] = 2U;
    rctx.r[6] = xuids_va;
    rctx.r[7] = 2U;
    rctx.r[8] = ids_va;
    rctx.r[9] = size_va;
    rctx.r[10] = result_va;
    h.WriteStackArg32(rctx, 8U, ov_va);
    REQUIRE(h.CallByName("xam.xex", "XamUserReadProfileSettings", rctx) == x_error_io_pending);
    h.memory.CopyFromGuest(&ov_res, ov_va, sizeof(ov_res));
    CHECK(ov_res.result.Value() == x_error_success);

    GuestXUserReadProfileSettingsResult hdr{};
    h.memory.CopyFromGuest(&hdr, result_va, sizeof(hdr));
    REQUIRE(hdr.settings_count.Value() == 4U);
    REQUIRE(hdr.settings_ptr.Value() != 0U);

    std::array<GuestXUserProfileSetting, 4U> out_settings{};
    h.memory.CopyFromGuest(out_settings.data(), hdr.settings_ptr.Value(), sizeof(out_settings));

    CHECK(out_settings[0].setting_id.Value() == k_unicode_setting_id);
    CHECK(out_settings[0].data.type == static_cast<std::uint8_t>(SettingDataType::kUnicode));
    CHECK(out_settings[0].data.value.unicode.size.Value() == 8U);
    const auto out_str_va = out_settings[0].data.value.unicode.ptr.Value();
    REQUIRE(out_str_va != 0U);
    CHECK(h.memory.Read<std::uint16_t>(out_str_va + 0U) == 0x0041U);
    CHECK(h.memory.Read<std::uint16_t>(out_str_va + 2U) == 0x00E9U);
    CHECK(h.memory.Read<std::uint16_t>(out_str_va + 4U) == 0x20ACU);
    CHECK(h.memory.Read<std::uint16_t>(out_str_va + 6U) == 0x0000U);

    CHECK(out_settings[1].setting_id.Value() == setting_id_title_specific1);
    CHECK(out_settings[1].data.type == static_cast<std::uint8_t>(SettingDataType::kBinary));
    CHECK(out_settings[1].data.value.binary.size.Value() == bin_val.size());
    std::array<std::uint8_t, 6U> read_bin{};
    h.memory.CopyFromGuest(read_bin.data(), out_settings[1].data.value.binary.ptr.Value(),
                           read_bin.size());
    CHECK(read_bin == bin_val);

    CHECK(out_settings[2].source.Value() == static_cast<std::uint32_t>(SettingSource::kNoValue));
    CHECK(out_settings[2].data.value.unicode.size.Value() == 0U);
    CHECK(out_settings[2].data.value.unicode.ptr.Value() == 0U);
    CHECK(out_settings[3].source.Value() == static_cast<std::uint32_t>(SettingSource::kNoValue));
    CHECK(out_settings[3].data.value.binary.size.Value() == 0U);
    CHECK(out_settings[3].data.value.binary.ptr.Value() == 0U);

    // Size query with user_index_any (0xFF) while ALL slots are signed out still succeeds and
    // reserves max payload size (0x3E8 = 1000 B) for title_specific1!
    CHECK(GetXamState(h.ks).profile_manager().SignOut(0U));
    h.memory.Write<std::uint32_t>(ids_va, setting_id_title_specific1);
    h.memory.Write<std::uint32_t>(size_va, 0U);
    rctx = h.MakeContext();
    rctx.r[3] = 0U;
    rctx.r[4] = user_index_any;
    rctx.r[5] = 0U;
    rctx.r[6] = 0U;
    rctx.r[7] = 1U;
    rctx.r[8] = ids_va;
    rctx.r[9] = size_va;
    rctx.r[10] = 0U;
    h.WriteStackArg32(rctx, 8U, 0U);
    CHECK(h.CallByName("xam.xex", "XamUserReadProfileSettings", rctx) ==
          x_error_insufficient_buffer);
    CHECK(h.memory.Read<std::uint32_t>(size_va) >=
          sizeof(GuestXUserReadProfileSettingsResult) + sizeof(GuestXUserProfileSetting) + 1000U);
  }

  // Re-open fresh harness on same profile_root and verify disk persistence of both settings!
  {
    XamTestHarness h2;
    h2.Init(xam_cfg, 0x394F07D4U);
    ProfileSetting u_setting{};
    REQUIRE(GetXamState(h2.ks).profile_manager().ReadSetting(0U, 0x394F07D4U, k_unicode_setting_id,
                                                             &u_setting));
    CHECK(u_setting.type == SettingDataType::kUnicode);
    CHECK(u_setting.unicode_value == utf8_val);

    ProfileSetting b_setting{};
    REQUIRE(GetXamState(h2.ks).profile_manager().ReadSetting(
        0U, 0x394F07D4U, setting_id_title_specific1, &b_setting));
    CHECK(b_setting.type == SettingDataType::kBinary);
    CHECK(b_setting.binary_value == std::vector<std::uint8_t>(bin_val.begin(), bin_val.end()));
  }

  // 2. Content storage hardening: atomic commit on XamContentClose, wildcard content_type == 0
  //    enumeration (saved_game + publisher + STFS DLC), private buffer fallback, invalid device_id.
  {
    XamTestHarness h;
    h.Init(xam_cfg, 0x4D530910U);

    // Reject unknown non-zero device_id on XamContentCreateEx.
    const std::uint32_t root_va = h.scratch_base + 0x100U;
    const std::uint32_t cdata_va = h.scratch_base + 0x140U;
    (void)WriteGuestString(h.memory, root_va, "baddev", 32U);
    GuestXContentData bad_cd{};
    bad_cd.device_id = 0x99U;
    bad_cd.content_type = content_type_saved_game;
    std::memcpy(bad_cd.file_name, "bad_slot", 8U);
    h.memory.CopyToGuest(cdata_va, &bad_cd, sizeof(bad_cd));

    auto cctx = h.MakeContext();
    cctx.r[3] = 0U;
    cctx.r[4] = root_va;
    cctx.r[5] = cdata_va;
    cctx.r[6] = content_flag_create_always;
    cctx.r[7] = 0U;
    cctx.r[8] = 0U;
    cctx.r[9] = 0U;
    cctx.r[10] = 0U;
    h.WriteStackArg32(cctx, 8U, 0U);
    CHECK(h.CallByName("xam.xex", "XamContentCreateEx", cctx) == x_error_device_not_connected);

    // Create saved_game package, open an XFile inside it, write WITHOUT closing/flushing, then
    // call XamContentClose -> must commit staged atomic write to host disk!
    (void)WriteGuestString(h.memory, root_va, "s7save", 32U);
    GuestXContentData save_cd{};
    save_cd.device_id = storage_device_id_hdd;
    save_cd.content_type = content_type_saved_game;
    std::memcpy(save_cd.file_name, "hero_slot", 9U);
    h.memory.CopyToGuest(cdata_va, &save_cd, sizeof(save_cd));

    cctx = h.MakeContext();
    cctx.r[3] = 0U;
    cctx.r[4] = root_va;
    cctx.r[5] = cdata_va;
    cctx.r[6] = content_flag_create_always;
    cctx.r[7] = 0U;
    cctx.r[8] = 0U;
    cctx.r[9] = 0U;
    cctx.r[10] = 0U;
    h.WriteStackArg32(cctx, 8U, 0U);
    REQUIRE(h.CallByName("xam.xex", "XamContentCreateEx", cctx) == x_error_success);

    xello::vfs::VfsEntry* created_entry = nullptr;
    REQUIRE(h.vfs.CreateEntry("s7save:\\hero.dat", xello::vfs::VfsAttributes::kNormal,
                              &created_entry) == xello::vfs::VfsStatus::kSuccess);
    std::unique_ptr<xello::vfs::VfsFile> vfs_file;
    REQUIRE(h.vfs.OpenFile("s7save:\\hero.dat", xello::vfs::VfsFileAccess::kReadWrite, &vfs_file) ==
            xello::vfs::VfsStatus::kSuccess);
    auto xf = MakeObject<XFile>(&h.ks);
    REQUIRE(xf->Initialize(std::move(vfs_file), /*access=*/0xC0000000U, /*share_access=*/3U));
    std::uint32_t xfile_h = x_invalid_handle_value;
    REQUIRE(h.ks.object_table().AddHandle(xf, &xfile_h) == x_status_success);
    const std::string save_payload = "DIABLO_HERO_ATOMIC_V1";
    std::size_t written = 0U;
    REQUIRE(xf->Write(std::as_bytes(std::span(save_payload.data(), save_payload.size())),
                      std::nullopt, &written) == x_status_success);
    REQUIRE(written == save_payload.size());

    // Deliberately close content BEFORE closing xf or flushing!
    auto close_ctx = h.MakeContext();
    close_ctx.r[3] = root_va;
    close_ctx.r[4] = 0U;
    REQUIRE(h.CallByName("xam.xex", "XamContentClose", close_ctx) == x_error_success);
    CHECK(h.ks.object_table().RemoveHandle(xfile_h) == x_status_success);

    const std::filesystem::path committed_path = xam_cfg.content_root / "0009000000000001" /
                                                 "4D530910" / "00000001" / "hero_slot" / "hero.dat";
    REQUIRE(std::filesystem::exists(committed_path));
    {
      std::ifstream in(committed_path, std::ios::binary);
      const std::string on_disk((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
      CHECK(on_disk == save_payload);
    }

    // Create a second package with content_type_publisher (3) + drop an STFS marketplace DLC (2).
    (void)WriteGuestString(h.memory, root_va, "s7pub", 32U);
    GuestXContentData pub_cd{};
    pub_cd.device_id = storage_device_id_hdd;
    pub_cd.content_type = content_type_publisher;
    std::memcpy(pub_cd.file_name, "pub_cfg", 7U);
    h.memory.CopyToGuest(cdata_va, &pub_cd, sizeof(pub_cd));
    cctx = h.MakeContext();
    cctx.r[3] = 0U;
    cctx.r[4] = root_va;
    cctx.r[5] = cdata_va;
    cctx.r[6] = content_flag_create_always;
    cctx.r[7] = 0U;
    cctx.r[8] = 0U;
    cctx.r[9] = 0U;
    cctx.r[10] = 0U;
    h.WriteStackArg32(cctx, 8U, 0U);
    REQUIRE(h.CallByName("xam.xex", "XamContentCreateEx", cctx) == x_error_success);
    close_ctx = h.MakeContext();
    close_ctx.r[3] = root_va;
    close_ctx.r[4] = 0U;
    REQUIRE(h.CallByName("xam.xex", "XamContentClose", close_ctx) == x_error_success);

    const std::filesystem::path dlc_path =
        xam_cfg.content_root / "0000000000000000" / "4D530910" / "00000002" / "forza_carpack.con";
    WriteMinimalSyntheticStfs(dlc_path, xello::vfs::StfsMagic::kCon, 0x4D530910U,
                              content_type_marketplace_content, "Forza Car Pack", "cars.bin",
                              "CAR1");
    REQUIRE(GetXamState(h.ks).content_manager().RegisterDlcSearchDirectory(
                xam_cfg.content_root / "0000000000000000") == 1U);

    // Wildcard content_type == 0 enumerates ALL 3 items (saved_game + publisher + marketplace DLC)!
    const std::uint32_t buf_sz_va = h.scratch_base + 0x300U;
    const std::uint32_t enum_h_va = h.scratch_base + 0x304U;
    const std::uint32_t ov_va = h.scratch_base + 0x320U;
    const std::uint32_t items_buf_va = h.scratch_base + 0x400U;

    auto ectx = h.MakeContext();
    ectx.r[3] = 0U;
    ectx.r[4] = storage_device_id_hdd;
    ectx.r[5] = 0U;  // content_type == 0 wildcard!
    ectx.r[6] = 0U;
    ectx.r[7] = 8U;
    ectx.r[8] = buf_sz_va;
    ectx.r[9] = enum_h_va;
    REQUIRE(h.CallByName("xam.xex", "XamContentCreateEnumerator", ectx) == x_error_success);
    const auto enum_h = h.memory.Read<std::uint32_t>(enum_h_va);

    h.memory.ZeroGuest(ov_va, sizeof(GuestXamOverlapped));
    ectx = h.MakeContext();
    ectx.r[3] = enum_h;
    ectx.r[4] = 0U;
    ectx.r[5] = items_buf_va;
    ectx.r[6] = static_cast<std::uint32_t>(8U * sizeof(GuestXContentData));
    ectx.r[7] = 0U;
    ectx.r[8] = ov_va;
    REQUIRE(h.CallByName("xam.xex", "XamEnumerate", ectx) == x_error_io_pending);
    GuestXamOverlapped ov_out{};
    h.memory.CopyFromGuest(&ov_out, ov_va, sizeof(ov_out));
    CHECK(ov_out.result.Value() == x_error_success);
    CHECK(ov_out.length.Value() == 3U);

    // Exhausted second XamEnumerate returns ERROR_NO_MORE_FILES with InternalHigh == 0.
    h.memory.ZeroGuest(ov_va, sizeof(GuestXamOverlapped));
    ectx = h.MakeContext();
    ectx.r[3] = enum_h;
    ectx.r[4] = 0U;
    ectx.r[5] = items_buf_va;
    ectx.r[6] = static_cast<std::uint32_t>(8U * sizeof(GuestXContentData));
    ectx.r[7] = 0U;
    ectx.r[8] = ov_va;
    REQUIRE(h.CallByName("xam.xex", "XamEnumerate", ectx) == x_error_io_pending);
    h.memory.CopyFromGuest(&ov_out, ov_va, sizeof(ov_out));
    CHECK(ov_out.result.Value() == x_error_no_more_files);
    CHECK(ov_out.length.Value() == 0U);
    CHECK(h.ks.object_table().RemoveHandle(enum_h) == x_status_success);

    // XamCreateEnumeratorHandle with extra_size > 0 supports buffer_ptr == 0 private fallback.
    auto pctx = h.MakeContext();
    pctx.r[3] = 0U;
    pctx.r[4] = 0xFEU;
    pctx.r[5] = 0x100U;
    pctx.r[6] = 0x101U;
    pctx.r[7] = 4U;
    pctx.r[8] = 128U;  // extra_size
    pctx.r[9] = 0U;
    pctx.r[10] = enum_h_va;
    REQUIRE(h.CallByName("xam.xex", "XamCreateEnumeratorHandle", pctx) == x_error_success);
    const auto priv_h = h.memory.Read<std::uint32_t>(enum_h_va);

    const std::uint32_t items_ret_va = h.scratch_base + 0x310U;
    h.memory.Write<std::uint32_t>(items_ret_va, 99U);
    pctx = h.MakeContext();
    pctx.r[3] = priv_h;
    pctx.r[4] = 0U;
    pctx.r[5] = 0U;  // buffer_ptr == 0 -> private buffer fallback!
    pctx.r[6] = 0U;  // buffer_size == 0 -> uses extra_size!
    pctx.r[7] = items_ret_va;
    pctx.r[8] = 0U;
    CHECK(h.CallByName("xam.xex", "XamEnumerate", pctx) == x_error_no_more_files);
    CHECK(h.memory.Read<std::uint32_t>(items_ret_va) == 0U);
    CHECK(h.ks.object_table().RemoveHandle(priv_h) == x_status_success);
  }
}

TEST_CASE(
    "Sprint 8: Disc-resident STFS discovery, EXCLUDECOMMON, MU parity, thumbnails, and disc swap",
    "[kernel][xam]") {
  XamTestHarness h;
  h.Init();

  constexpr std::uint32_t k_title_id = 0x5841144CU;
  h.ks.set_title_id(k_title_id);
  ContentManager& cm = GetXamState(h.ks).content_manager();
  TempDirGuard content_root_dir("xello_s8_content");
  REQUIRE(cm.SetContentRoot(content_root_dir.path()));
  const std::optional<UserProfile> user0 = GetXamState(h.ks).profile_manager().GetProfile(0U);
  REQUIRE(user0.has_value());
  const std::uint64_t user0_xuid = user0.value_or(UserProfile{}).xuid;

  // Build synthetic disc 1 with a 42-char Marketplace DLC (00000002) containing a PNG thumbnail,
  // plus a separate 000D0000 XBLA container under \Content\0000000000000000\<TITLE_ID>\.
  TempDirGuard disc1_dir("xello_s8_disc1");
  TempDirGuard disc2_dir("xello_s8_disc2");
  const std::string dlc1_file = "0123456789ABCDEF0123456789ABCDEF0123456789";
  REQUIRE(dlc1_file.size() == content_max_file_name_chars);
  const std::string dlc2_file = "FEDCBA9876543210FEDCBA9876543210FEDCBA9876";
  REQUIRE(dlc2_file.size() == content_max_file_name_chars);
  const std::string xbla_file = "AABBCCDDEEFF00112233445566778899AABBCCDDEE";
  REQUIRE(xbla_file.size() == content_max_file_name_chars);

  const std::filesystem::path dlc1_path =
      disc1_dir.path() / "Content" / "0000000000000000" / "5841144C" / "00000002" / dlc1_file;
  const std::filesystem::path xbla_path =
      disc1_dir.path() / "Content" / "0000000000000000" / "5841144C" / "000D0000" / xbla_file;
  const std::filesystem::path dlc2_path =
      disc2_dir.path() / "Content" / "0000000000000000" / "5841144C" / "00000002" / dlc2_file;

  WriteMinimalSyntheticStfs(dlc1_path, xello::vfs::StfsMagic::kPirs, k_title_id,
                            content_type_marketplace_content, "Episode Pack One", "ep1.bin",
                            "DISC_STFS_EP1_DATA");
  WriteMinimalSyntheticStfs(xbla_path, xello::vfs::StfsMagic::kPirs, k_title_id, 0x000D0000U,
                            "Main XBLA Title", "default.xex", "XEX2_STUB");
  WriteMinimalSyntheticStfs(dlc2_path, xello::vfs::StfsMagic::kPirs, k_title_id,
                            content_type_marketplace_content, "Disc Two Pack", "ep2.bin",
                            "DISC_STFS_EP2_DATA");

  // Patch an embedded synthetic PNG thumbnail at STFS header 0x1712 (size) + 0x171A (bytes).
  const std::array<std::uint8_t, 12> fake_png = {0x89U, 0x50U, 0x4EU, 0x47U, 0x0DU, 0x0AU,
                                                 0x1AU, 0x0AU, 0xDEU, 0xADU, 0xBEU, 0xEFU};
  {
    std::fstream f(dlc1_path, std::ios::binary | std::ios::in | std::ios::out);
    REQUIRE(f.is_open());
    std::array<std::uint8_t, 4> sz_be{};
    xello::base::StoreBigEndian<std::uint32_t>(sz_be.data(),
                                               static_cast<std::uint32_t>(fake_png.size()));
    f.seekp(0x1712);
    f.write(reinterpret_cast<const char*>(sz_be.data()),
            static_cast<std::streamsize>(sz_be.size()));
    f.seekp(0x171A);
    f.write(reinterpret_cast<const char*>(fake_png.data()),
            static_cast<std::streamsize>(fake_png.size()));
  }

  REQUIRE(h.vfs.MountDevice(std::make_unique<xello::vfs::HostPathDevice>(
              xello::vfs::kCdromDevicePath, disc1_dir.path(), /*read_only=*/true)) ==
          xello::vfs::VfsStatus::kSuccess);

  // Also create a user-owned saved game + a common saved game to test EXCLUDECOMMON & MU parity.
  ContentPackageInfo user_save{};
  user_save.device_id = storage_device_id_hdd;
  user_save.content_type = content_type_saved_game;
  user_save.file_name = "user_slot0";
  user_save.display_name = "User Save";
  REQUIRE(cm.CreateContent(0U, user0_xuid, k_title_id, "usav", user_save,
                           content_flag_create_always, nullptr) == x_error_success);
  REQUIRE(cm.CloseContent("usav") == x_error_success);

  const std::filesystem::path common_save_dir =
      cm.content_root() / "0000000000000000" / "5841144C" / "00000001" / "common_slot";
  std::filesystem::create_directories(common_save_dir);
  {
    std::ofstream cf(common_save_dir / "shared.dat", std::ios::binary);
    cf << "COMMON_SAVE_DATA";
  }

  // 1. XamContentCreateEnumerator + XamEnumerate discovers the disc-resident 00000002 DLC.
  const auto enumerate_content = [&](std::uint32_t device_id, std::uint32_t ctype,
                                     std::uint32_t flags) -> std::vector<GuestXContentData> {
    const std::uint32_t buf_sz_va = h.scratch_base + 0x000U;
    const std::uint32_t enum_h_va = h.scratch_base + 0x004U;
    const std::uint32_t items_va = h.scratch_base + 0x008U;
    const std::uint32_t out_buf_va = h.scratch_base + 0x100U;
    h.memory.Write<std::uint32_t>(buf_sz_va, 0U);
    h.memory.Write<std::uint32_t>(enum_h_va, 0U);

    auto ectx = h.MakeContext();
    ectx.r[3] = 0U;         // user_index
    ectx.r[4] = device_id;  // device_id
    ectx.r[5] = ctype;      // content_type
    ectx.r[6] = flags;      // content_flags
    ectx.r[7] = 8U;         // items_per_enumerate
    ectx.r[8] = buf_sz_va;  // out_buffer_size
    ectx.r[9] = enum_h_va;  // out_handle
    REQUIRE(h.CallByName("xam.xex", "XamContentCreateEnumerator", ectx) == x_error_success);
    const auto enum_h = h.memory.Read<std::uint32_t>(enum_h_va);
    const auto buf_sz = h.memory.Read<std::uint32_t>(buf_sz_va);

    std::vector<GuestXContentData> out;
    h.memory.ZeroGuest(out_buf_va, buf_sz);
    h.memory.Write<std::uint32_t>(items_va, 0U);
    auto rctx = h.MakeContext();
    rctx.r[3] = enum_h;
    rctx.r[4] = 0U;
    rctx.r[5] = out_buf_va;
    rctx.r[6] = buf_sz;
    rctx.r[7] = items_va;
    rctx.r[8] = 0U;
    const std::uint64_t rc = h.CallByName("xam.xex", "XamEnumerate", rctx);
    if (rc == x_error_success) {
      const auto count = h.memory.Read<std::uint32_t>(items_va);
      for (std::uint32_t i = 0U; i < count; ++i) {
        GuestXContentData item{};
        h.memory.CopyFromGuest(
            &item, out_buf_va + (i * static_cast<std::uint32_t>(sizeof(GuestXContentData))),
            sizeof(item));
        out.push_back(item);
      }
    } else {
      CHECK(rc == x_error_no_more_files);
    }
    CHECK(h.ks.object_table().RemoveHandle(enum_h) == x_status_success);
    return out;
  };

  const std::vector<GuestXContentData> dlc_items =
      enumerate_content(storage_device_id_any, content_type_marketplace_content, 0U);
  REQUIRE(dlc_items.size() == 1U);
  CHECK(dlc_items[0].content_type.Value() == content_type_marketplace_content);
  CHECK(std::string_view(dlc_items[0].file_name, content_max_file_name_chars) == dlc1_file);

  // XCONTENTFLAG_ENUM_EXCLUDECOMMON (0x1000) excludes disc/common DLC & common saves.
  CHECK(enumerate_content(storage_device_id_any, content_type_marketplace_content,
                          content_flag_enum_exclude_common)
            .empty());
  const std::vector<GuestXContentData> all_saves =
      enumerate_content(storage_device_id_hdd, content_type_saved_game, 0U);
  CHECK(all_saves.size() == 2U);
  const std::vector<GuestXContentData> user_only_saves = enumerate_content(
      storage_device_id_hdd, content_type_saved_game, content_flag_enum_exclude_common);
  REQUIRE(user_only_saves.size() == 1U);
  CHECK(std::string_view(user_only_saves[0].file_name) == "user_slot0");

  // MU device ID (2) enumerates local saves (with device_id == MU) without duplicating HDD DLCs.
  const std::vector<GuestXContentData> mu_saves =
      enumerate_content(storage_device_id_mu, content_type_saved_game, 0U);
  REQUIRE(mu_saves.size() == 2U);
  CHECK(mu_saves[0].device_id.Value() == storage_device_id_mu);
  CHECK(enumerate_content(storage_device_id_mu, content_type_marketplace_content, 0U).empty());

  // XMsgInProcessCall(app=0xFE, msg=0x00021012) (inactivity/screensaver control) returns S_OK.
  {
    const std::uint32_t flag_va = h.scratch_base + 0xA80U;
    h.memory.Write<std::uint32_t>(flag_va, 0U);
    auto mctx = h.MakeContext();
    mctx.r[3] = 0x000000FEU;
    mctx.r[4] = 0x00021012U;
    mctx.r[5] = flag_va;
    mctx.r[6] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 500U, mctx) == 0ULL);
  }

  // 2. Mounting the disc-resident STFS package via XamContentCreateEx reads its inner payload.
  const std::uint32_t root_va = h.scratch_base + 0xB00U;
  const std::uint32_t cdata_va = h.scratch_base + 0xB40U;
  (void)WriteGuestString(h.memory, root_va, "discdlc", 32U);
  h.memory.CopyToGuest(cdata_va, &dlc_items[0], sizeof(GuestXContentData));
  {
    auto mctx = h.MakeContext();
    mctx.r[3] = 0U;
    mctx.r[4] = root_va;
    mctx.r[5] = cdata_va;
    mctx.r[6] = content_flag_open_existing;
    mctx.r[7] = 0U;
    mctx.r[8] = 0U;
    mctx.r[9] = 0U;
    CHECK(h.CallByName("xam.xex", "XamContentCreate", mctx) == x_error_success);
  }
  std::vector<std::byte> ep1_bytes;
  REQUIRE(h.vfs.ReadFileAll(R"(discdlc:\ep1.bin)", &ep1_bytes) == xello::vfs::VfsStatus::kSuccess);
  CHECK(std::string(reinterpret_cast<const char*>(ep1_bytes.data()), ep1_bytes.size()) ==
        "DISC_STFS_EP1_DATA");
  REQUIRE(cm.CloseContent("discdlc") == x_error_success);

  // Common save package opens via OPEN_EXISTING fallback under user 0.
  ContentPackageInfo common_open{};
  common_open.device_id = storage_device_id_hdd;
  common_open.content_type = content_type_saved_game;
  common_open.file_name = "common_slot";
  CHECK(cm.CreateContent(0U, user0_xuid, k_title_id, "csav", common_open,
                         content_flag_open_existing, nullptr) == x_error_success);
  std::vector<std::byte> common_bytes;
  REQUIRE(h.vfs.ReadFileAll(R"(csav:\shared.dat)", &common_bytes) ==
          xello::vfs::VfsStatus::kSuccess);
  CHECK(std::string(reinterpret_cast<const char*>(common_bytes.data()), common_bytes.size()) ==
        "COMMON_SAVE_DATA");
  REQUIRE(cm.CloseContent("csav") == x_error_success);

  // 3. Thumbnail extraction from disc STFS + read-only delete/set-thumbnail rejection.
  ContentPackageInfo disc_dlc_data{};
  disc_dlc_data.device_id = storage_device_id_hdd;
  disc_dlc_data.content_type = content_type_marketplace_content;
  disc_dlc_data.file_name = dlc1_file;
  std::vector<std::uint8_t> thumb_out;
  REQUIRE(cm.GetThumbnail(user0_xuid, k_title_id, disc_dlc_data, &thumb_out) == x_error_success);
  REQUIRE(thumb_out.size() == fake_png.size());
  CHECK(std::memcmp(thumb_out.data(), fake_png.data(), fake_png.size()) == 0);
  CHECK(cm.DeleteContent(user0_xuid, k_title_id, disc_dlc_data) == x_error_access_denied);
  CHECK(cm.SetThumbnail(user0_xuid, k_title_id, disc_dlc_data, thumb_out) == x_error_access_denied);

  // 4. Multi-disc swap invalidates disc content cache and discovers Disc 2's STFS pack.
  REQUIRE(h.vfs.SwapDisc(std::make_unique<xello::vfs::HostPathDevice>(
              xello::vfs::kCdromDevicePath, disc2_dir.path(), /*read_only=*/true)) ==
          xello::vfs::VfsStatus::kSuccess);
  const std::vector<GuestXContentData> disc2_items =
      enumerate_content(storage_device_id_any, content_type_marketplace_content, 0U);
  REQUIRE(disc2_items.size() == 1U);
  CHECK(std::string_view(disc2_items[0].file_name, content_max_file_name_chars) == dlc2_file);
}

TEST_CASE(
    "Sprint 8 Track C: S7-KRN-06 ProfileManager title-specific bitfield and XOVERLAPPED / "
    "XamInput guest writability guards",
    "[kernel][xam][sprint8][audit]") {
  // 1. IsTitleSpecificSetting matches low IDs 0x3FFD..0x3FFF across ANY XDK data-type nibble and
  //    title-flag bit 14, isolating per-title settings while keeping global settings shared!
  CHECK(IsTitleSpecificSetting(setting_id_title_specific1));  // 0x63E83FFF (binary)
  CHECK(IsTitleSpecificSetting(setting_id_title_specific2));  // 0x63E83FFE (binary)
  CHECK(IsTitleSpecificSetting(setting_id_title_specific3));  // 0x63E83FFD (binary)
  CHECK(IsTitleSpecificSetting(0x10043FFFU));                 // INT32 title-specific 1
  CHECK(IsTitleSpecificSetting(0x40403FFEU));                 // UNICODE title-specific 2
  CHECK(IsTitleSpecificSetting(0x20083FFDU));                 // INT64 title-specific 3
  CHECK(IsTitleSpecificSetting(0x10044001U));                 // Title-specific flag bit 14
  CHECK_FALSE(IsTitleSpecificSetting(setting_id_gamercard_zone));
  CHECK_FALSE(IsTitleSpecificSetting(setting_id_gamercard_rep));

  TempDirGuard tmp("s7_krn_06_xam");
  XamConfig xam_cfg{};
  xam_cfg.profile_root = tmp.path() / "profiles";
  xam_cfg.content_root = tmp.path() / "content";
  XamTestHarness h;
  h.Init(xam_cfg);
  ProfileManager& pm = GetXamState(h.ks).profile_manager();
  constexpr std::uint32_t k_title_a = 0x41560855U;
  constexpr std::uint32_t k_title_b = 0x4D530910U;
  REQUIRE(pm.WriteSetting(0U, k_title_a, ProfileSetting::MakeInt32(0x10043FFFU, 111)));
  REQUIRE(pm.WriteSetting(0U, k_title_b, ProfileSetting::MakeInt32(0x10043FFFU, 222)));
  ProfileSetting out_a{};
  ProfileSetting out_b{};
  REQUIRE(pm.ReadSetting(0U, k_title_a, 0x10043FFFU, &out_a));
  REQUIRE(pm.ReadSetting(0U, k_title_b, 0x10043FFFU, &out_b));
  CHECK(out_a.int32_value == 111);
  CHECK(out_b.int32_value == 222);

  // 2. Read-only & unmapped XOVERLAPPED must return ERROR_INVALID_PARAMETER synchronously (NEVER
  //    ERROR_IO_PENDING!) across XamContent*, XamUser*, XamInputSetState, and UI dialogs.
  const std::uint32_t ro_va =
      h.memory.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(ro_va != 0U);
  h.memory.FillGuest(ro_va, 0x5AU, 0x1000U);
  REQUIRE(h.memory.Protect(ro_va, 0x1000U, xello::memory::PageAccess::kReadOnly));

  const std::uint32_t cdata_va = h.scratch_base + 0x100U;
  const std::uint32_t thumb_va = h.scratch_base + 0x300U;
  const std::uint32_t sz_va = h.scratch_base + 0x340U;
  const std::uint32_t root_va = h.scratch_base + 0x380U;
  (void)WriteGuestString(h.memory, root_va, "badov", 16U);
  GuestXContentData cdata{};
  cdata.device_id = storage_device_id_hdd;
  cdata.content_type = content_type_saved_game;
  std::memcpy(cdata.file_name, "ro_ov_save", 10U);
  h.memory.CopyToGuest(cdata_va, &cdata, sizeof(cdata));
  h.memory.Write<std::uint32_t>(sz_va, 32U);

  for (const std::uint32_t bad_ov : {ro_va, std::uint32_t{0x00000018U}}) {
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = root_va;
    ctx.r[5] = cdata_va;
    ctx.r[6] = content_flag_create_always;
    ctx.r[7] = 0U;
    ctx.r[8] = 0U;
    ctx.r[9] = bad_ov;
    CHECK(h.CallByName("xam.xex", "XamContentCreate", ctx) == x_error_invalid_parameter);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = cdata_va;
    ctx.r[5] = thumb_va;
    ctx.r[6] = 16U;
    ctx.r[7] = bad_ov;
    CHECK(h.CallByName("xam.xex", "XamContentSetThumbnail", ctx) == x_error_invalid_parameter);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = cdata_va;
    ctx.r[5] = thumb_va;
    ctx.r[6] = sz_va;
    ctx.r[7] = bad_ov;
    CHECK(h.CallByName("xam.xex", "XamContentGetThumbnail", ctx) == x_error_invalid_parameter);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    ctx.r[6] = sz_va;
    ctx.r[7] = bad_ov;
    CHECK(h.CallByName("xam.xex", "XamUserAreUsersFriends", ctx) == x_error_invalid_parameter);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = thumb_va;
    ctx.r[6] = bad_ov;
    CHECK(h.CallByName("xam.xex", "XamInputSetState", ctx) == x_error_invalid_parameter);
  }

  // 3. XamInputGetState, XamInputGetKeystroke, XamInputRawState, XamInputGetKeystrokeEx, and
  //    XamUserAreUsersFriends reject read-only/unmapped output buffers without mutating RO memory.
  h.hid.SetUserConnected(0U, true);
  h.hid.PushVirtualKeystroke(
      xello::hid::XInputKeystroke{.virtual_key = 0x5800U, .flags = 1U, .user_index = 0U});
  const std::uint32_t valid_u32_va = h.scratch_base + 0x3C0U;
  h.memory.Write<std::uint32_t>(valid_u32_va, 0U);

  for (const std::uint32_t bad_out : {ro_va, std::uint32_t{0x00000018U}}) {
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 1U;
    ctx.r[5] = bad_out;
    CHECK(h.CallByName("xam.xex", "XamInputGetState", ctx) == x_error_invalid_parameter);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = bad_out;
    CHECK(h.CallByName("xam.xex", "XamInputGetKeystroke", ctx) == x_error_invalid_parameter);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = bad_out;
    CHECK(h.CallByName("xam.xex", "XamInputRawState", ctx) == x_error_invalid_parameter);

    ctx = h.MakeContext();
    ctx.r[3] = valid_u32_va;
    ctx.r[4] = 0U;
    ctx.r[5] = bad_out;
    CHECK(h.CallByName("xam.xex", "XamInputGetKeystrokeEx", ctx) == x_error_invalid_parameter);

    ctx = h.MakeContext();
    ctx.r[3] = bad_out;
    ctx.r[4] = 0U;
    ctx.r[5] = thumb_va;
    CHECK(h.CallByName("xam.xex", "XamInputGetKeystrokeEx", ctx) == x_error_invalid_parameter);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    ctx.r[6] = bad_out;
    ctx.r[7] = 0U;
    CHECK(h.CallByName("xam.xex", "XamUserAreUsersFriends", ctx) == x_error_invalid_parameter);
  }
  CHECK(h.memory.Read<std::uint8_t>(ro_va) == 0x5AU);
  REQUIRE(h.memory.Deallocate(ro_va));
}

TEST_CASE(
    "XamIsUIActive (0x02EC) and XNet ordinals (0x0024/0x0040/0x0041/0x0043/0x0044/0x004A/"
    "0x0050)",
    "[kernel][xam][net]") {
  XamTestHarness h;
  h.Init();

  // 1. XamIsUIActive (0x02EC) is false when no system UI dialog is pending, and returns cleanly
  //    through both ordinal and name dispatch.
  {
    auto ctx = h.MakeContext();
    CHECK(h.CallByOrdinal("xam.xex", 0x02ECU, ctx) == 0U);
    ctx = h.MakeContext();
    CHECK(h.CallByName("xam.xex", "XamIsUIActive", ctx) == 0U);

    // Dismissing a dialog via XamShowSigninUI returns XamIsUIActive to false before completion.
    ctx = h.MakeContext();
    ctx.r[3] = 1U;
    ctx.r[4] = 0U;
    CHECK(h.CallByName("xam.xex", "XamShowSigninUI", ctx) == x_error_success);
    ctx = h.MakeContext();
    CHECK(h.CallByOrdinal("xam.xex", 0x02ECU, ctx) == 0U);
  }

  // 2. NetDll_WSAStartupEx (0x0024) and NetDll_XNetStartupEx (0x0050).
  {
    const std::uint32_t wsadata_va = h.scratch_base + 0x0100U;
    h.memory.ZeroGuest(wsadata_va, 0x200U);
    auto ctx = h.MakeContext();
    ctx.r[3] = 1U;       // caller
    ctx.r[4] = 0x0202U;  // version 2.2
    ctx.r[5] = wsadata_va;
    ctx.r[6] = 0U;  // version_req
    CHECK(h.CallByOrdinal("xam.xex", 0x0024U, ctx) == x_error_success);

    ctx = h.MakeContext();
    ctx.r[3] = 1U;  // caller
    ctx.r[4] = 0U;  // params ptr
    ctx.r[5] = 0U;  // version
    CHECK(h.CallByOrdinal("xam.xex", 0x0050U, ctx) == x_error_success);
  }

  // 3. NetDll_XNetGetDebugXnAddr (0x004A) & NetDll_XNetXnAddrToMachineId (0x0040).
  {
    const std::uint32_t xna_va = h.scratch_base + 0x0400U;
    const std::uint32_t mid_va = h.scratch_base + 0x0440U;
    h.memory.ZeroGuest(xna_va, 64U);
    h.memory.ZeroGuest(mid_va, 16U);

    auto ctx = h.MakeContext();
    ctx.r[3] = 1U;
    ctx.r[4] = xna_va;
    const std::uint64_t addr_flags = h.CallByOrdinal("xam.xex", 0x004AU, ctx);
    CHECK(addr_flags != 0U);

    // Write a known 6-byte Ethernet MAC into XNADDR.abEnet (+0x0A..+0x0F).
    const std::array<std::uint8_t, 6> mac = {0x00U, 0x50U, 0xF2U, 0x11U, 0x22U, 0x33U};
    h.memory.CopyToGuest(xna_va + 0x0AU, mac.data(), mac.size());

    ctx = h.MakeContext();
    ctx.r[3] = 1U;
    ctx.r[4] = xna_va;
    ctx.r[5] = mid_va;
    CHECK(h.CallByOrdinal("xam.xex", 0x0040U, ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint64_t>(mid_va) == 0xFA000050F2112233ULL);

    // Zero MAC falls back to IPv4 or deterministic local console ID (never zero).
    h.memory.ZeroGuest(xna_va, 36U);
    h.memory.Write<std::uint32_t>(xna_va, 0xC0A80105U);
    ctx = h.MakeContext();
    ctx.r[3] = 1U;
    ctx.r[4] = xna_va;
    ctx.r[5] = mid_va;
    CHECK(h.CallByName("xam.xex", "NetDll_XNetXnAddrToMachineId", ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint64_t>(mid_va) == 0xFA000000C0A80105ULL);

    // Invalid output pointer returns WSAEFAULT.
    ctx = h.MakeContext();
    ctx.r[3] = 1U;
    ctx.r[4] = xna_va;
    ctx.r[5] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x0040U, ctx) ==
          static_cast<std::uint64_t>(xello::net::wsa_efault));
  }

  // 4. NetDll_XNetConnect (0x0041).
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = 1U;
    ctx.r[4] = 0x7F000001U;
    CHECK(h.CallByOrdinal("xam.xex", 0x0041U, ctx) == x_error_success);

    ctx = h.MakeContext();
    ctx.r[3] = 1U;
    ctx.r[4] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x0041U, ctx) ==
          static_cast<std::uint64_t>(xello::net::wsa_einval));
  }

  // 5. NetDll_XNetDnsLookup (0x0043) & NetDll_XNetDnsRelease (0x0044).
  {
    auto ev = MakeObject<XEvent>(&h.ks);
    REQUIRE(ev->Initialize(/*manual_reset=*/true, /*initial_state=*/false));
    std::uint32_t ev_handle = 0U;
    REQUIRE(h.ks.object_table().AddHandle(ev, &ev_handle) == x_status_success);
    REQUIRE(ev_handle != x_invalid_handle_value);

    const std::uint32_t host_va = h.scratch_base + 0x0500U;
    const std::uint32_t out_dns_va = h.scratch_base + 0x0580U;
    const std::string ip_literal = "127.0.0.1";
    h.memory.CopyToGuest(host_va, ip_literal.c_str(), ip_literal.size() + 1U);
    h.memory.Write<std::uint32_t>(out_dns_va, 0U);

    auto ctx = h.MakeContext();
    ctx.r[3] = 1U;
    ctx.r[4] = host_va;
    ctx.r[5] = ev_handle;
    ctx.r[6] = out_dns_va;
    CHECK(h.CallByOrdinal("xam.xex", 0x0043U, ctx) == x_error_success);
    CHECK(ev->QueryState() != 0);

    const auto dns_va = h.memory.Read<std::uint32_t>(out_dns_va);
    REQUIRE(dns_va != 0U);
    CHECK(h.memory.Read<std::int32_t>(dns_va + 0U) == 0);
    CHECK(h.memory.Read<std::uint32_t>(dns_va + 4U) == 1U);
    CHECK(h.memory.Read<std::uint32_t>(dns_va + 8U) == 0x7F000001U);

    ctx = h.MakeContext();
    ctx.r[3] = 1U;
    ctx.r[4] = dns_va;
    CHECK(h.CallByOrdinal("xam.xex", 0x0044U, ctx) == x_error_success);

    // Unresolvable offline hostname returns WSAHOST_NOT_FOUND inside XNDNS and releases cleanly.
    (void)ev->Reset();
    const std::string host_name = "offline.example.invalid";
    h.memory.CopyToGuest(host_va, host_name.c_str(), host_name.size() + 1U);
    ctx = h.MakeContext();
    ctx.r[3] = 1U;
    ctx.r[4] = host_va;
    ctx.r[5] = ev_handle;
    ctx.r[6] = out_dns_va;
    CHECK(h.CallByOrdinal("xam.xex", 0x0043U, ctx) == x_error_success);
    CHECK(ev->QueryState() != 0);
    const auto dns_va2 = h.memory.Read<std::uint32_t>(out_dns_va);
    REQUIRE(dns_va2 != 0U);
    CHECK(h.memory.Read<std::int32_t>(dns_va2 + 0U) == xello::net::wsa_host_not_found);
    CHECK(h.memory.Read<std::uint32_t>(dns_va2 + 4U) == 0U);

    ctx = h.MakeContext();
    ctx.r[3] = 1U;
    ctx.r[4] = dns_va2;
    CHECK(h.CallByOrdinal("xam.xex", 0x0044U, ctx) == x_error_success);

    REQUIRE(h.ks.object_table().RemoveHandle(ev_handle) == x_status_success);
  }

  CHECK(h.ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE(
    "Sprint 9 Wave 3 XAM ordinals: NetDll_XNetLogonGetTitleID, XamUserGetOnlineCountryFromXUID, "
    "XamContentAggregateCreateEnumerator, and >2048 ordinal seeding",
    "[kernel][xam][sprint9]") {
  TempDirGuard temp_dir("s9_w3_xam_ordinals");

  // 1. Verify SeedMetadataFromResolver assigns guest thunks to ordinals > 2048 (0x09C4 = 2500).
  {
    xello::memory::Memory raw_mem;
    REQUIRE(raw_mem.Initialize());
    KernelState raw_ks;
    KernelConfig kcfg{};
    kcfg.memory = &raw_mem;
    REQUIRE(raw_ks.Initialize(kcfg));
    const ExportEntry* seeded = raw_ks.export_resolver().FindExport("xam.xex", 0x09C4U);
    REQUIRE(seeded != nullptr);
    CHECK(seeded->name == "XamBackgroundDownloadSetMode");
    CHECK(seeded->guest_address != 0U);
    raw_ks.Shutdown();
    raw_mem.Shutdown();
  }

  XamConfig xam_cfg{};
  xam_cfg.content_root = temp_dir.path() / "content";
  xam_cfg.profile_root = temp_dir.path() / "profiles";
  XamTestHarness h;
  h.Init(xam_cfg, 0x4D53085FU);

  // 2. NetDll_XNetLogonGetTitleID (0x0136 / 310).
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = 2U;
    CHECK(h.CallByOrdinal("xam.xex", 0x0136U, ctx) == 0x4D53085FU);
  }

  // 3. XamUserGetOnlineCountryFromXUID (0x0218 / 536).
  {
    const auto prof0 = GetXamState(h.ks).profile_manager().GetProfile(0U);
    REQUIRE(prof0.has_value());
    const std::uint64_t prof0_xuid = prof0.value_or(UserProfile{}).xuid;

    auto ctx = h.MakeContext();
    ctx.r[3] = prof0_xuid;
    CHECK(h.CallByOrdinal("xam.xex", 0x0218U, ctx) == default_country_us);

    GetXamState(h.ks).set_locale(39U);
    ctx = h.MakeContext();
    ctx.r[3] = prof0_xuid;
    CHECK(h.CallByOrdinal("xam.xex", 0x0218U, ctx) == 39U);
    GetXamState(h.ks).set_locale(default_country_us);

    // Unknown or zero XUID returns 0 without faulting or dereferencing r4.
    ctx = h.MakeContext();
    ctx.r[3] = 0xE000999988887777ULL;
    ctx.r[4] = 0xDEADBEEFU;
    CHECK(h.CallByOrdinal("xam.xex", 0x0218U, ctx) == 0U);

    ctx = h.MakeContext();
    ctx.r[3] = 0ULL;
    CHECK(h.CallByOrdinal("xam.xex", 0x0218U, ctx) == 0U);
  }

  // 4. XamBackgroundDownloadSetMode (0x09C4 / 2500).
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = 2U;  // XBACKGROUND_DOWNLOAD_MODE_AUTO
    CHECK(h.CallByOrdinal("xam.xex", 0x09C4U, ctx) == x_error_success);
    CHECK(GetXamState(h.ks).background_download_mode() == 2U);
  }

  // 5. XamContentAggregateCreateEnumerator (0x0279 / 633) & XamContentCreateInternal (0x0271 /
  // 625).
  {
    const std::uint32_t handle_va = h.scratch_base + 0x0100U;
    const std::uint32_t items_va = h.scratch_base + 0x0104U;
    const std::uint32_t disp_va = h.scratch_base + 0x0108U;
    const std::uint32_t lic_va = h.scratch_base + 0x010CU;
    const std::uint32_t root_va = h.scratch_base + 0x0120U;
    const std::uint32_t root2_va = h.scratch_base + 0x0140U;
    const std::uint32_t cdata_va = h.scratch_base + 0x0200U;
    const std::uint32_t enum_buf_va = h.scratch_base + 0x0400U;

    // 5a. Empty cross-title marketplace query (Halo 4 0xFFFE07DF flow).
    h.memory.Write<std::uint32_t>(handle_va, 0U);
    auto ctx = h.MakeContext();
    ctx.r[3] = 0ULL;
    ctx.r[4] = storage_device_id_any;
    ctx.r[5] = content_type_marketplace_content;
    ctx.r[6] = 0xFFFE07DFU;
    ctx.r[7] = handle_va;
    CHECK(h.CallByOrdinal("xam.xex", 0x0279U, ctx) == x_error_success);
    const auto empty_h = h.memory.Read<std::uint32_t>(handle_va);
    REQUIRE(empty_h != 0U);

    ctx = h.MakeContext();
    ctx.r[3] = empty_h;
    ctx.r[4] = 0U;
    ctx.r[5] = enum_buf_va;
    ctx.r[6] = 0x200U;
    ctx.r[7] = items_va;
    ctx.r[8] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x0250U, ctx) == x_error_no_more_files);
    CHECK(h.memory.Read<std::uint32_t>(items_va) == 0U);
    REQUIRE(h.ks.object_table().RemoveHandle(empty_h) == x_status_success);

    // 5b. Create a package, enumerate via 0x0279, and reopen via 0x0271 (XamContentCreateInternal).
    (void)WriteGuestString(h.memory, root_va, "agg_save", 16U);
    (void)WriteGuestString(h.memory, root2_va, "agg_reopen", 16U);
    GuestXContentData cdata{};
    cdata.device_id = storage_device_id_hdd;
    cdata.content_type = content_type_saved_game;
    const std::string fname = "agg_slot.sav";
    std::memcpy(cdata.file_name, fname.data(), fname.size());
    h.memory.CopyToGuest(cdata_va, &cdata, sizeof(cdata));

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = root_va;
    ctx.r[5] = cdata_va;
    ctx.r[6] = content_flag_create_always;
    ctx.r[7] = disp_va;
    ctx.r[8] = lic_va;
    ctx.r[9] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x0258U, ctx) == x_error_success);

    ctx = h.MakeContext();
    ctx.r[3] = root_va;
    ctx.r[4] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x025AU, ctx) == x_error_success);

    // Enumerate saved game via XamContentAggregateCreateEnumerator.
    const auto prof0 = GetXamState(h.ks).profile_manager().GetProfile(0U);
    REQUIRE(prof0.has_value());
    h.memory.Write<std::uint32_t>(handle_va, 0U);
    ctx = h.MakeContext();
    ctx.r[3] = prof0.value_or(UserProfile{}).xuid;
    ctx.r[4] = storage_device_id_hdd;
    ctx.r[5] = content_type_saved_game;
    ctx.r[6] = 0x4D53085FU;
    ctx.r[7] = handle_va;
    CHECK(h.CallByOrdinal("xam.xex", 0x0279U, ctx) == x_error_success);
    const auto agg_h = h.memory.Read<std::uint32_t>(handle_va);
    REQUIRE(agg_h != 0U);

    h.memory.ZeroGuest(enum_buf_va, 0x200U);
    ctx = h.MakeContext();
    ctx.r[3] = agg_h;
    ctx.r[4] = 0U;
    ctx.r[5] = enum_buf_va;
    ctx.r[6] = 0x200U;
    ctx.r[7] = items_va;
    ctx.r[8] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x0250U, ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(items_va) == 1U);

    GuestXContentAggregateData enumerated{};
    h.memory.CopyFromGuest(&enumerated, enum_buf_va, sizeof(enumerated));
    CHECK(enumerated.title_id.Value() == 0x4D53085FU);
    CHECK(std::string_view(enumerated.content_data.file_name) == "agg_slot.sav");

    // Reopen directly from the enumerated GuestXContentAggregateData via XamContentCreateInternal.
    h.memory.Write<std::uint32_t>(disp_va, 0U);
    h.memory.Write<std::uint32_t>(lic_va, 0U);
    ctx = h.MakeContext();
    ctx.r[3] = root2_va;
    ctx.r[4] = enum_buf_va;
    ctx.r[5] = content_flag_open_existing;
    ctx.r[6] = disp_va;
    ctx.r[7] = lic_va;
    ctx.r[8] = 0U;
    ctx.r[9] = 0ULL;
    ctx.r[10] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x0271U, ctx) == x_error_success);
    CHECK(GetXamState(h.ks).content_manager().IsPackageOpen("agg_reopen"));
    CHECK(h.memory.Read<std::uint32_t>(disp_va) == content_disposition_existing);
    CHECK(h.memory.Read<std::uint32_t>(lic_va) == default_offline_license_mask);

    ctx = h.MakeContext();
    ctx.r[3] = root2_va;
    ctx.r[4] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x025AU, ctx) == x_error_success);
    REQUIRE(h.ks.object_table().RemoveHandle(agg_h) == x_status_success);

    // 5c. Retail XDK XContentAggregateEnumerate path: XamContentAggregateCreateEnumerator ->
    // XamGetPrivateEnumStructureFromHandle (`+0x00 app_id=0xFE`, `+0x04 open_msg=0x0002000E`,
    // `+0x18 handle`) -> XMsgInProcessCall(0xFE, 0x0002000E, &req) -> ObDereferenceObject -> Close.
    h.memory.Write<std::uint32_t>(handle_va, 0U);
    ctx = h.MakeContext();
    ctx.r[3] = 0xFFFFFFFFFFFFFFFFULL;  // XUID_ANY (Halo 4 pattern)
    ctx.r[4] = 0U;                     // Any device
    ctx.r[5] = content_type_saved_game;
    ctx.r[6] = 0x4D53085FU;
    ctx.r[7] = handle_va;
    REQUIRE(h.CallByOrdinal("xam.xex", 0x0279U, ctx) == x_error_success);
    const auto msg_h = h.memory.Read<std::uint32_t>(handle_va);
    REQUIRE(msg_h != 0U);

    const std::uint32_t priv_out_va = h.scratch_base + 0x580U;
    const std::uint32_t msg_req_va = h.scratch_base + 0x5A0U;
    const std::uint32_t msg_buf_va = h.scratch_base + 0x600U;
    h.memory.Write<std::uint32_t>(priv_out_va, 0U);
    ctx = h.MakeContext();
    ctx.r[3] = msg_h;
    ctx.r[4] = priv_out_va;
    REQUIRE(h.CallByOrdinal("xam.xex", 0x024FU, ctx) == x_error_success);
    const auto priv_va = h.memory.Read<std::uint32_t>(priv_out_va);
    REQUIRE(priv_va != 0U);
    CHECK(h.memory.Read<std::uint32_t>(priv_va + 0x00U) == 0x000000FEU);
    CHECK(h.memory.Read<std::uint32_t>(priv_va + 0x04U) == 0x0002000EU);
    CHECK(h.memory.Read<std::uint32_t>(priv_va + 0x10U) == 1U);
    CHECK(h.memory.Read<std::uint32_t>(priv_va + 0x18U) == msg_h);

    h.memory.ZeroGuest(msg_req_va, 0x20U);
    h.memory.ZeroGuest(msg_buf_va, 0x200U);
    h.memory.Write<std::uint32_t>(msg_req_va + 0x08U, priv_va + 0x18U);
    h.memory.Write<std::uint32_t>(msg_req_va + 0x0CU, msg_buf_va);
    h.memory.Write<std::uint32_t>(msg_req_va + 0x10U, 0x200U);
    h.memory.Write<std::uint32_t>(msg_req_va + 0x14U, 1U);
    h.memory.Write<std::uint32_t>(msg_req_va + 0x18U, items_va);

    ctx = h.MakeContext();
    ctx.r[3] = 0x000000FEU;
    ctx.r[4] = 0x0002000EU;
    ctx.r[5] = msg_req_va;
    ctx.r[6] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x01F4U, ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(items_va) == 1U);
    CHECK(h.memory.Read<std::uint32_t>(msg_buf_va + 0x140U) == 0x4D53085FU);
    GuestXContentData msg_content{};
    h.memory.CopyFromGuest(&msg_content, msg_buf_va, sizeof(msg_content));
    CHECK(std::string_view(msg_content.file_name) == "agg_slot.sav");

    // Exhausted second call returns sign-extended HRESULT_FROM_WIN32(ERROR_NO_MORE_FILES).
    ctx = h.MakeContext();
    ctx.r[3] = 0x000000FEU;
    ctx.r[4] = 0x0002000EU;
    ctx.r[5] = msg_req_va;
    ctx.r[6] = 0U;
    CHECK(static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", 0x01F4U, ctx)) == 0x80070012U);
    CHECK(h.memory.Read<std::uint32_t>(items_va) == 0U);

    // Release pointer reference (mirrors ObDereferenceObject(priv_va)) and close handle cleanly.
    ObjectRef<XObject> priv_obj = h.ks.object_table().LookupByGuestPtr(priv_va);
    REQUIRE(priv_obj);
    CHECK(priv_obj->ReleasePointerReference());
    priv_obj.Reset();
    REQUIRE(h.ks.object_table().RemoveHandle(msg_h) == x_status_success);
    CHECK_FALSE(h.ks.object_table().LookupByGuestPtr(priv_va));
  }

  CHECK(h.ks.hle_dispatcher().UniqueUnimplementedCount() == 0U);
  CHECK(h.ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE("Sprint 10: XNA / .NET CF Xbox LIVE Party & Community UI Exports",
          "[kernel][xam][sprint10]") {
  TempDirGuard tmp("xello_s10_party_xam");
  XamConfig xam_cfg{};
  xam_cfg.profile_root = tmp.path() / "profiles";
  xam_cfg.content_root = tmp.path() / "content";

  XamTestHarness h;
  h.Init(xam_cfg);
  xello::kernel::xboxkrnl::RegisterXboxkrnlExports(h.ks);

  // 1. Dynamic resolution via XexGetModuleHandle("xam.xex") + XexGetProcedureAddress must succeed
  //    for every Xbox LIVE Party & Community UI ordinal that XNA RuntimeHost.xex resolves into its
  //    all-or-nothing import table.
  const std::uint32_t mod_name_va = h.scratch_base + 0x000U;
  const std::uint32_t mod_handle_va = h.scratch_base + 0x040U;
  const std::uint32_t proc_out_va = h.scratch_base + 0x044U;
  (void)WriteGuestString(h.memory, mod_name_va, "xam.xex", 32U);
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = mod_name_va;
    ctx.r[4] = mod_handle_va;
    REQUIRE(h.CallByName("xboxkrnl.exe", "XexGetModuleHandle", ctx) == x_status_success);
  }
  const auto xam_handle = h.memory.Read<std::uint32_t>(mod_handle_va);
  REQUIRE(xam_handle != 0U);

  constexpr std::array<std::uint32_t, 6> k_party_ordinals = {0x0AFFU, 0x0B00U, 0x0B0BU,
                                                             0x0B10U, 0x0305U, 0x030BU};
  for (const std::uint32_t ord : k_party_ordinals) {
    h.memory.Write<std::uint32_t>(proc_out_va, 0U);
    auto ctx = h.MakeContext();
    ctx.r[3] = xam_handle;
    ctx.r[4] = ord;
    ctx.r[5] = proc_out_va;
    REQUIRE(h.CallByName("xboxkrnl.exe", "XexGetProcedureAddress", ctx) == x_status_success);
    const auto resolved = h.memory.Read<std::uint32_t>(proc_out_va);
    CHECK(resolved != 0U);
    CHECK(resolved == h.ks.hle_dispatcher().FindThunkAddress("xam.xex", ord));
  }

  constexpr std::uint32_t k_xparty_e_not_in_party = 0x807D0003U;
  constexpr std::uint32_t k_e_invalidarg = 0x80070057U;

  const std::uint32_t ro_va =
      h.memory.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(ro_va != 0U);
  h.memory.FillGuest(ro_va, 0xAAU, 0x1000U);
  REQUIRE(h.memory.Protect(ro_va, 0x1000U, xello::memory::PageAccess::kReadOnly));

  // 2. XamPartyGetUserList (0x0AFF): validates output pointer, zeroes dwUserCount, returns
  //    XPARTY_E_NOT_IN_PARTY (which XNA GamerServices treats as an empty party without throwing).
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    CHECK(static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", 0x0AFFU, ctx)) == k_e_invalidarg);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = ro_va;
    CHECK(static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", 0x0AFFU, ctx)) == k_e_invalidarg);

    const std::uint32_t list_va = h.scratch_base + 0x100U;
    h.memory.Write<std::uint32_t>(list_va, 0xDEADBEEFU);
    ctx = h.MakeContext();
    ctx.r[3] = 1U;
    ctx.r[4] = list_va;
    CHECK(static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", 0x0AFFU, ctx)) ==
          k_xparty_e_not_in_party);
    CHECK(h.memory.Read<std::uint32_t>(list_va) == 0U);
  }

  // 3. XamPartySendGameInvites (0x0B00): sync, async overlapped, and read-only overlapped guard.
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    ctx.r[6] = 0U;
    CHECK(static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", 0x0B00U, ctx)) ==
          k_xparty_e_not_in_party);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    ctx.r[6] = ro_va;
    CHECK(h.CallByOrdinal("xam.xex", 0x0B00U, ctx) == x_error_invalid_parameter);

    const std::uint32_t ov_va = h.scratch_base + 0x140U;
    h.memory.ZeroGuest(ov_va, sizeof(GuestXamOverlapped));
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    ctx.r[6] = ov_va;
    CHECK(h.CallByOrdinal("xam.xex", 0x0B00U, ctx) == x_error_io_pending);

    auto ext_ctx = h.MakeContext();
    ext_ctx.r[3] = ov_va;
    CHECK(static_cast<std::uint32_t>(h.CallByName("xam.xex", "XGetOverlappedExtendedError",
                                                  ext_ctx)) == k_xparty_e_not_in_party);
  }

  // 4. XamPartySetCustomData (0x0B0B) and XamPartyGetBandwidth (0x0B10).
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    ctx.r[5] = 0U;
    CHECK(static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", 0x0B0BU, ctx)) ==
          k_xparty_e_not_in_party);

    const std::uint32_t bw_va = h.scratch_base + 0x180U;
    h.memory.Write<std::uint32_t>(bw_va, 0x12345678U);
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = bw_va;
    CHECK(static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", 0x0B10U, ctx)) ==
          k_xparty_e_not_in_party);
    CHECK(h.memory.Read<std::uint32_t>(bw_va) == 0U);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    CHECK(static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", 0x0B10U, ctx)) ==
          k_xparty_e_not_in_party);
  }

  // 5. XamShowPartyUI (0x0305) & XamShowCommunitySessionsUI (0x030B) dispatch cleanly through
  //    the system UI dialog pipeline without crashing or leaking handles.
  {
    int ui_calls = 0;
    GetXamState(h.ks).SetUiCallback([&ui_calls](const UiDialogRequest& req) {
      ++ui_calls;
      CHECK(req.kind == (ui_calls == 1 ? UiDialogKind::kParty : UiDialogKind::kCommunitySessions));
      UiDialogResponse resp{};
      resp.result_code = x_error_success;
      return resp;
    });

    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x0305U, ctx) == x_error_success);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x030BU, ctx) == x_error_success);
    CHECK(ui_calls == 2);
    GetXamState(h.ks).SetUiCallback({});
  }

  CHECK(h.ks.hle_dispatcher().UniqueUnimplementedCount() == 0U);
  CHECK(h.ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE(
    "Sprint 10: Generic Disc-Embedded STFS Auto-Mount Across @0x0257 PIRS Relaunch, TU Overlay, "
    "XContentQueryVolumeDeviceType & Overlapped HRESULT",
    "[kernel][xam][sprint10]") {
  TempDirGuard tmp("xello_s10_disc_stfs");
  TempDirGuard disc_dir("xello_s10_comp_disc");
  TempDirGuard host_dlc_dir("xello_s10_host_dlc");

  XamConfig xam_cfg{};
  xam_cfg.profile_root = tmp.path() / "profiles";
  xam_cfg.content_root = tmp.path() / "content";

  constexpr std::uint32_t k_title_id = 0x5841144CU;
  XamTestHarness h;
  h.Init(xam_cfg, k_title_id);
  ContentManager& cm = GetXamState(h.ks).content_manager();

  // Build a generic compilation-disc layout containing 00000002/ DLCs, 000B0000/ TU, 00000000/
  // common pack, 00007000/ GOD pack, and an embedded 000D0000/ XBLA PIRS container.
  const std::string dlc_ep1_file = "111111111111111111111111111111111111111111";
  const std::string dlc_ep2_file = "222222222222222222222222222222222222222222";
  const std::string host_ep3_file = "333333333333333333333333333333333333333333";
  const std::string tu_file = "TU_00000001_00000000";
  const std::string common_file = "444444444444444444444444444444444444444444";
  const std::string god_file = "666666666666666666666666666666666666666666";
  const std::string main_pirs_file = "555555555555555555555555555555555555555555";

  const std::filesystem::path content_base =
      disc_dir.path() / "Content" / "0000000000000000" / "5841144C";
  WriteMinimalSyntheticStfs(content_base / "00000002" / dlc_ep1_file, xello::vfs::StfsMagic::kPirs,
                            k_title_id, content_type_marketplace_content, "Episode One Pack",
                            "ep1_stage.bin", "DISC_EPISODE_1_PAYLOAD");
  WriteMinimalSyntheticStfs(content_base / "00000002" / dlc_ep2_file, xello::vfs::StfsMagic::kPirs,
                            k_title_id, content_type_marketplace_content, "Episode Two Pack",
                            "ep2_stage.bin", "DISC_EPISODE_2_PAYLOAD");
  WriteMinimalSyntheticStfs(content_base / "000B0000" / tu_file, xello::vfs::StfsMagic::kPirs,
                            k_title_id, content_type_installer, "Disc Title Update 1", "patch.bin",
                            "DISC_TU_PATCH_BYTES");
  WriteMinimalSyntheticStfs(content_base / "00000000" / common_file, xello::vfs::StfsMagic::kPirs,
                            k_title_id, 0x00000000U, "Common Pack", "common.bin",
                            "DISC_COMMON_BYTES");
  WriteMinimalSyntheticStfs(content_base / "00007000" / god_file, xello::vfs::StfsMagic::kPirs,
                            k_title_id, 0x00007000U, "GOD Pack", "god.bin", "DISC_GOD_BYTES");
  WriteMinimalSyntheticStfs(content_base / "000D0000" / main_pirs_file,
                            xello::vfs::StfsMagic::kPirs, k_title_id, 0x000D0000U, "Main XBLA App",
                            "default.xex", "INNER_PIRS_XEX_PAYLOAD");

  // Host DLC directory contains one duplicate (dlc_ep1_file) + one distinct pack (host_ep3_file).
  WriteMinimalSyntheticStfs(host_dlc_dir.path() / "5841144C" / "00000002" / dlc_ep1_file,
                            xello::vfs::StfsMagic::kPirs, k_title_id,
                            content_type_marketplace_content, "Episode One Pack", "ep1_stage.bin",
                            "HOST_EPISODE_1_PAYLOAD");
  WriteMinimalSyntheticStfs(host_dlc_dir.path() / "5841144C" / "00000002" / host_ep3_file,
                            xello::vfs::StfsMagic::kPirs, k_title_id,
                            content_type_marketplace_content, "Episode Three Host", "ep3_stage.bin",
                            "HOST_EPISODE_3_PAYLOAD");
  REQUIRE(cm.RegisterDlcSearchDirectory(host_dlc_dir.path()) == 2U);

  // Mount compilation disc at \Device\Cdrom0 with persistent `disc:` symlink.
  REQUIRE(h.vfs.MountDevice(std::make_unique<xello::vfs::HostPathDevice>(
              xello::vfs::kCdromDevicePath, disc_dir.path(), /*read_only=*/true)) ==
          xello::vfs::VfsStatus::kSuccess);
  REQUIRE(h.vfs.RegisterSymbolicLink("disc:", xello::vfs::kCdromDevicePath));

  // Simulate @0x0257 PIRS relaunch: mount inner 000D0000 PIRS zero-copy at \Device\ContentLaunch1
  // and rebind `game:` / `d:` to the inner PIRS while \Device\Cdrom0 + `disc:` remain mounted.
  std::shared_ptr<xello::vfs::VfsEntry> inner_pirs_entry = h.vfs.ResolvePathShared(
      R"(disc:\Content\0000000000000000\5841144C\000D0000\)" + main_pirs_file);
  REQUIRE(inner_pirs_entry != nullptr);
  auto inner_pirs_dev = std::make_unique<xello::vfs::StfsContainerDevice>(
      R"(\Device\ContentLaunch1)", xello::vfs::MakeVfsEntryStfsBackingReader(inner_pirs_entry));
  REQUIRE(h.vfs.MountDevice(R"(\Device\ContentLaunch1)", std::move(inner_pirs_dev)) ==
          xello::vfs::VfsStatus::kSuccess);
  REQUIRE(h.vfs.RegisterSymbolicLink("game:", R"(\Device\ContentLaunch1)"));
  REQUIRE(h.vfs.RegisterSymbolicLink("d:", R"(\Device\ContentLaunch1)"));

  // 1. ScanDiscEmbeddedContent / DiscoveredDlcCount / GetDiscoveredDlcPackages discover & dedup.
  CHECK(cm.ScanDiscEmbeddedContent() == 6U);
  CHECK(cm.DiscoveredDlcCount() == 7U);  // 6 disc + 1 unique host (ep1 deduplicated)
  const std::vector<ContentPackageInfo> discovered = cm.GetDiscoveredDlcPackages(k_title_id);
  CHECK(discovered.size() == 7U);

  // 2. XamContentCreateEnumerator + async overlapped XamEnumerate enumerates all 4 marketplace
  //    packs (ep1 deduped + ep2 + host ep3 + 00000000 fallback, excluding
  //    00007000/000B0000/000D0000) and reports HRESULT_FROM_WIN32(ERROR_NO_MORE_FILES) (0x80070012)
  //    on exhaustion.
  const std::uint32_t buf_sz_va = h.scratch_base + 0x000U;
  const std::uint32_t handle_va = h.scratch_base + 0x004U;
  const std::uint32_t items_va = h.scratch_base + 0x008U;
  const std::uint32_t ov_va = h.scratch_base + 0x020U;
  const std::uint32_t enum_buf_va = h.scratch_base + 0x100U;
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = storage_device_id_any;
    ctx.r[5] = content_type_marketplace_content;
    ctx.r[6] = 0U;
    ctx.r[7] = 8U;
    ctx.r[8] = buf_sz_va;
    ctx.r[9] = handle_va;
    REQUIRE(h.CallByName("xam.xex", "XamContentCreateEnumerator", ctx) == x_error_success);
    const auto enum_h = h.memory.Read<std::uint32_t>(handle_va);
    const auto buf_sz = h.memory.Read<std::uint32_t>(buf_sz_va);
    REQUIRE(enum_h != 0U);
    CHECK(buf_sz == 8U * static_cast<std::uint32_t>(sizeof(GuestXContentData)));

    // First overlapped batch returns all 3 DLC packs with extended error == 0.
    h.memory.ZeroGuest(ov_va, sizeof(GuestXamOverlapped));
    h.memory.ZeroGuest(enum_buf_va, buf_sz);
    ctx = h.MakeContext();
    ctx.r[3] = enum_h;
    ctx.r[4] = 0U;
    ctx.r[5] = enum_buf_va;
    ctx.r[6] = buf_sz;
    ctx.r[7] = 0U;
    ctx.r[8] = ov_va;
    CHECK(h.CallByName("xam.xex", "XamEnumerate", ctx) == x_error_io_pending);
    auto ext_ctx = h.MakeContext();
    ext_ctx.r[3] = ov_va;
    CHECK(h.CallByName("xam.xex", "XGetOverlappedExtendedError", ext_ctx) == x_error_success);
    const std::uint32_t ov_res_va = h.scratch_base + 0x060U;
    auto res_ctx = h.MakeContext();
    res_ctx.r[3] = ov_va;
    res_ctx.r[4] = ov_res_va;
    res_ctx.r[5] = 0U;
    CHECK(h.CallByName("xam.xex", "XamGetOverlappedResult", res_ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(ov_res_va) == 4U);

    // Second overlapped batch reaches exhaustion -> extended error MUST be 0x80070012.
    h.memory.ZeroGuest(ov_va, sizeof(GuestXamOverlapped));
    ctx = h.MakeContext();
    ctx.r[3] = enum_h;
    ctx.r[4] = 0U;
    ctx.r[5] = enum_buf_va;
    ctx.r[6] = buf_sz;
    ctx.r[7] = 0U;
    ctx.r[8] = ov_va;
    CHECK(h.CallByName("xam.xex", "XamEnumerate", ctx) == x_error_io_pending);
    ext_ctx = h.MakeContext();
    ext_ctx.r[3] = ov_va;
    CHECK(static_cast<std::uint32_t>(
              h.CallByName("xam.xex", "XGetOverlappedExtendedError", ext_ctx)) == 0x80070012U);
    REQUIRE(h.ks.object_table().RemoveHandle(enum_h) == x_status_success);
  }

  // 3. XamContentAggregateCreateEnumerator + XamContentCreateInternal mounts disc-only Episode 2
  //    zero-copy while `game:\default.xex` simultaneously reads from the inner PIRS!
  {
    const std::uint32_t agg_h_va = h.scratch_base + 0x070U;
    const std::uint32_t agg_buf_va = h.scratch_base + 0xB00U;
    const std::uint32_t root_va = h.scratch_base + 0xD80U;
    const std::uint32_t disp_va = h.scratch_base + 0xDC0U;
    h.memory.Write<std::uint32_t>(agg_h_va, 0U);
    auto ctx = h.MakeContext();
    ctx.r[3] = 0xFFFFFFFFFFFFFFFFULL;
    ctx.r[4] = storage_device_id_hdd;
    ctx.r[5] = content_type_marketplace_content;
    ctx.r[6] = k_title_id;
    ctx.r[7] = agg_h_va;
    REQUIRE(h.CallByOrdinal("xam.xex", 0x0279U, ctx) == x_error_success);
    const auto agg_h = h.memory.Read<std::uint32_t>(agg_h_va);
    REQUIRE(agg_h != 0U);

    bool found_ep2 = false;
    for (int i = 0; i < 6; ++i) {
      h.memory.ZeroGuest(agg_buf_va, sizeof(GuestXContentAggregateData));
      h.memory.Write<std::uint32_t>(items_va, 0U);
      ctx = h.MakeContext();
      ctx.r[3] = agg_h;
      ctx.r[4] = 0U;
      ctx.r[5] = agg_buf_va;
      ctx.r[6] = static_cast<std::uint32_t>(sizeof(GuestXContentAggregateData));
      ctx.r[7] = items_va;
      ctx.r[8] = 0U;
      const std::uint64_t rc = h.CallByOrdinal("xam.xex", 0x0250U, ctx);
      if (rc == x_error_no_more_files) {
        break;
      }
      REQUIRE(rc == x_error_success);
      GuestXContentAggregateData agg{};
      h.memory.CopyFromGuest(&agg, agg_buf_va, sizeof(agg));
      if (std::string_view(agg.content_data.file_name, content_max_file_name_chars) ==
          dlc_ep2_file) {
        found_ep2 = true;
        (void)WriteGuestString(h.memory, root_va, "ep2_disc", 32U);
        h.memory.Write<std::uint32_t>(disp_va, 0U);
        auto mctx = h.MakeContext();
        mctx.r[3] = root_va;
        mctx.r[4] = agg_buf_va;
        mctx.r[5] = content_flag_open_existing;
        mctx.r[6] = disp_va;
        mctx.r[7] = 0U;
        mctx.r[8] = 0U;
        mctx.r[9] = 0ULL;
        mctx.r[10] = 0U;
        REQUIRE(h.CallByOrdinal("xam.xex", 0x0271U, mctx) == x_error_success);
        CHECK(h.memory.Read<std::uint32_t>(disp_va) == content_disposition_existing);
      }
    }
    REQUIRE(found_ep2);
    REQUIRE(h.ks.object_table().RemoveHandle(agg_h) == x_status_success);

    std::vector<std::byte> ep2_bytes;
    REQUIRE(h.vfs.ReadFileAll(R"(ep2_disc:\ep2_stage.bin)", &ep2_bytes) ==
            xello::vfs::VfsStatus::kSuccess);
    CHECK(std::string(reinterpret_cast<const char*>(ep2_bytes.data()), ep2_bytes.size()) ==
          "DISC_EPISODE_2_PAYLOAD");
    std::vector<std::byte> game_bytes;
    REQUIRE(h.vfs.ReadFileAll(R"(game:\default.xex)", &game_bytes) ==
            xello::vfs::VfsStatus::kSuccess);
    CHECK(std::string(reinterpret_cast<const char*>(game_bytes.data()), game_bytes.size()) ==
          "INNER_PIRS_XEX_PAYLOAD");
    REQUIRE(cm.CloseContent("ep2_disc") == x_error_success);
  }

  // 4. MountInstalledTitleUpdates discovers & mounts disc-embedded 000B0000 STFS TU zero-copy.
  {
    CHECK(cm.MountInstalledTitleUpdates(k_title_id) == 1U);
    std::vector<std::byte> tu_bytes;
    REQUIRE(h.vfs.ReadFileAll(R"(update:\patch.bin)", &tu_bytes) ==
            xello::vfs::VfsStatus::kSuccess);
    CHECK(std::string(reinterpret_cast<const char*>(tu_bytes.data()), tu_bytes.size()) ==
          "DISC_TU_PATCH_BYTES");
  }

  // 5. XContentQueryVolumeDeviceType (XMsgStartIORequest app=0xFE, msg=0x00020021).
  {
    const std::uint32_t req_va = h.scratch_base + 0xE00U;
    const std::uint32_t dev_type_va = h.scratch_base + 0xE80U;

    // Sync query for "GAME" -> storage_device_type_hdd (1).
    h.memory.ZeroGuest(req_va, 0x4CU);
    (void)WriteGuestString(h.memory, req_va, "GAME", 64U);
    h.memory.Write<std::uint32_t>(req_va + 0x44U, dev_type_va);
    h.memory.Write<std::uint32_t>(dev_type_va, 0U);
    auto ctx = h.MakeContext();
    ctx.r[3] = 0x000000FEU;
    ctx.r[4] = 0x00020021U;
    ctx.r[5] = 0U;
    ctx.r[6] = req_va;
    ctx.r[7] = 0x4CU;
    CHECK(h.CallByName("xam.xex", "XMsgStartIORequest", ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(dev_type_va) == storage_device_type_hdd);

    // Async overlapped query for "mu0" -> storage_device_type_mu (2).
    h.memory.ZeroGuest(req_va, 0x4CU);
    (void)WriteGuestString(h.memory, req_va, "mu0", 64U);
    h.memory.Write<std::uint32_t>(req_va + 0x44U, dev_type_va);
    h.memory.Write<std::uint32_t>(dev_type_va, 0U);
    h.memory.ZeroGuest(ov_va, sizeof(GuestXamOverlapped));
    ctx = h.MakeContext();
    ctx.r[3] = 0x000000FEU;
    ctx.r[4] = 0x00020021U;
    ctx.r[5] = ov_va;
    ctx.r[6] = req_va;
    ctx.r[7] = 0x4CU;
    CHECK(h.CallByName("xam.xex", "XMsgStartIORequest", ctx) == x_error_io_pending);
    CHECK(h.memory.Read<std::uint32_t>(dev_type_va) == storage_device_type_mu);
    auto ext_ctx = h.MakeContext();
    ext_ctx.r[3] = ov_va;
    CHECK(h.CallByName("xam.xex", "XGetOverlappedExtendedError", ext_ctx) == x_error_success);
  }

  // 6. `disc:` fallback resolves disc content even when mounted under an alternate device path.
  {
    REQUIRE(h.vfs.UnmountDevice(xello::vfs::kCdromDevicePath) == xello::vfs::VfsStatus::kSuccess);
    REQUIRE(h.vfs.MountDevice(std::make_unique<xello::vfs::HostPathDevice>(
                R"(\Device\DiscAlt0)", disc_dir.path(), /*read_only=*/true)) ==
            xello::vfs::VfsStatus::kSuccess);
    REQUIRE(h.vfs.RegisterSymbolicLink("disc:", R"(\Device\DiscAlt0)"));
    CHECK(cm.ScanDiscEmbeddedContent() == 6U);
    const std::vector<ContentPackageInfo> god_list =
        cm.EnumerateContent(0ULL, k_title_id, 0x00007000U, storage_device_id_any, true);
    REQUIRE(god_list.size() == 1U);
    CHECK(god_list[0].file_name == god_file);
  }

  CHECK(h.ks.hle_dispatcher().UniqueUnimplementedCount() == 0U);
  CHECK(h.ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE(
    "Sprint 11 Track 1: Disc-embedded STFS DLC edge cases (extracted game:, 128-char display, "
    "license bits, cross-title aggregate & CreateInternal stack-garbage safety)",
    "[kernel][xam][content]") {
  constexpr std::uint32_t k_host_tid = 0x43430840U;
  constexpr std::uint32_t k_pirs_tid = 0x5841144CU;
  constexpr std::uint32_t k_other_tid = 0x4D53085FU;

  TempDirGuard root_dir("xello_s11_dlc_root");
  TempDirGuard extracted_disc_dir("xello_s11_extracted_disc");

  XamTestHarness h;
  XamConfig xam_cfg{};
  xam_cfg.content_root = root_dir.path() / "content";
  xam_cfg.profile_root = root_dir.path() / "profiles";
  h.Init(xam_cfg, k_pirs_tid);
  ContentManager& cm = GetXamState(h.ks).content_manager();

  const std::string ep1_file = "D84A892AF34BBA3691A8025E455CCD4A1276585F58";
  const std::string other_file = "162EB7AE7E3CAB11CD30B9D2F837C0A11492E15F58";
  REQUIRE(ep1_file.size() == content_max_file_name_chars);

  // Display name exceeding 64 UTF-16 code units (tests 0x520 probe window & 128-char preservation).
  const std::string long_display_name =
      "Episode Two Extended Compilation Pack With Very Long UTF16BE Display Title Beyond Sixty "
      "Four";
  REQUIRE(long_display_name.size() > 64U);

  const std::filesystem::path ep1_path = extracted_disc_dir.path() / "Content" /
                                         "0000000000000000" / "43430840" / "00000002" / ep1_file;
  const std::filesystem::path other_path = extracted_disc_dir.path() / "Content" /
                                           "0000000000000000" / "4D53085F" / "00000002" /
                                           other_file;
  WriteMinimalSyntheticStfs(ep1_path, xello::vfs::StfsMagic::kPirs, k_pirs_tid,
                            content_type_marketplace_content, long_display_name, "ep_data.bin",
                            "EXTRACTED_DISC_EP_DATA");
  WriteMinimalSyntheticStfs(other_path, xello::vfs::StfsMagic::kPirs, k_other_tid,
                            content_type_marketplace_content, "Other Title DLC", "other.bin",
                            "OTHER_TITLE_PAYLOAD");

  // Patch STFS license entry 0 at 0x22C (id = 0xFFFFFFFFFFFFFFFF, bits = 0x0000000F) and full
  // >64-char UTF-16BE display name at 0x411.
  {
    std::fstream f(ep1_path, std::ios::binary | std::ios::in | std::ios::out);
    REQUIRE(f.is_open());
    std::array<std::uint8_t, 16> lic_entry{};
    xello::base::StoreBigEndian<std::uint64_t>(lic_entry.data() + 0U, 0xFFFFFFFFFFFFFFFFULL);
    xello::base::StoreBigEndian<std::uint32_t>(lic_entry.data() + 8U, 0x0000000FU);
    xello::base::StoreBigEndian<std::uint32_t>(lic_entry.data() + 12U, 0U);
    f.seekp(0x22C);
    f.write(reinterpret_cast<const char*>(lic_entry.data()),
            static_cast<std::streamsize>(lic_entry.size()));

    std::array<xello::base::be<std::uint16_t>, content_max_display_name_chars> disp_u16{};
    for (std::size_t i = 0U; i < long_display_name.size() && (i + 1U) < disp_u16.size(); ++i) {
      disp_u16[i] = static_cast<std::uint16_t>(static_cast<unsigned char>(long_display_name[i]));
    }
    f.seekp(0x411);
    f.write(reinterpret_cast<const char*>(disp_u16.data()),
            static_cast<std::streamsize>(disp_u16.size() * sizeof(std::uint16_t)));
  }

  // 1. Mount extracted disc directory directly at `game:` (NO \Device\Cdrom0 or `disc:` symlink).
  REQUIRE(h.vfs.MountDevice(std::make_unique<xello::vfs::HostPathDevice>(
              R"(\Device\ExtractedGame0)", extracted_disc_dir.path(), /*read_only=*/true)) ==
          xello::vfs::VfsStatus::kSuccess);
  REQUIRE(h.vfs.RegisterSymbolicLink("game:", R"(\Device\ExtractedGame0)"));

  CHECK(cm.ScanDiscEmbeddedContent() == 2U);
  // Matches BOTH the STFS header TitleID (k_pirs_tid) AND directory TitleID (k_host_tid).
  const std::vector<ContentPackageInfo> by_pirs = cm.GetDiscoveredDlcPackages(k_pirs_tid);
  REQUIRE(by_pirs.size() == 1U);
  CHECK(by_pirs[0].display_name == long_display_name);
  CHECK(by_pirs[0].stfs_license_bits == 0x0000000FU);
  CHECK(by_pirs[0].directory_title_id == k_host_tid);

  const std::vector<ContentPackageInfo> by_host = cm.GetDiscoveredDlcPackages(k_host_tid);
  REQUIRE(by_host.size() == 1U);
  CHECK(by_host[0].file_name == ep1_file);

  // 2. XamContentCreateInternal (0x0271) with a 308-byte GuestXContentData whose trailing stack
  //    bytes at +0x134..+0x13F contain non-zero stack garbage MUST still mount active-title DLC.
  const std::uint32_t root_va = h.scratch_base + 0x000U;
  const std::uint32_t cdata_va = h.scratch_base + 0x040U;
  const std::uint32_t disp_va = h.scratch_base + 0x200U;
  const std::uint32_t lic_va = h.scratch_base + 0x204U;
  (void)WriteGuestString(h.memory, root_va, "ep_garbage", 32U);
  GuestXContentData cdata{};
  cdata.device_id = storage_device_id_hdd;
  cdata.content_type = content_type_marketplace_content;
  std::memcpy(cdata.file_name, ep1_file.data(), content_max_file_name_chars);
  h.memory.CopyToGuest(cdata_va, &cdata, sizeof(cdata));
  // Write uninitialized stack garbage immediately after the 308-byte GuestXContentData!
  h.memory.Write<std::uint32_t>(cdata_va + 0x134U, 0xDEADBEEFU);
  h.memory.Write<std::uint64_t>(cdata_va + 0x138U, 0xCAFEBABE12345678ULL);

  // Truncate on read-only STFS returns ERROR_ACCESS_DENIED.
  {
    auto tctx = h.MakeContext();
    tctx.r[3] = root_va;
    tctx.r[4] = cdata_va;
    tctx.r[5] = content_flag_truncate_existing;
    tctx.r[6] = disp_va;
    tctx.r[7] = lic_va;
    tctx.r[8] = 0U;
    tctx.r[9] = 0ULL;
    tctx.r[10] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x0271U, tctx) == x_error_access_denied);
  }

  // Open existing mounts zero-copy and reads inner file payload despite stack garbage at +0x134.
  {
    h.memory.Write<std::uint32_t>(disp_va, 0U);
    h.memory.Write<std::uint32_t>(lic_va, 0U);
    auto mctx = h.MakeContext();
    mctx.r[3] = root_va;
    mctx.r[4] = cdata_va;
    mctx.r[5] = content_flag_open_existing;
    mctx.r[6] = disp_va;
    mctx.r[7] = lic_va;
    mctx.r[8] = 0U;
    mctx.r[9] = 0ULL;
    mctx.r[10] = 0U;
    REQUIRE(h.CallByOrdinal("xam.xex", 0x0271U, mctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(disp_va) == content_disposition_existing);
    CHECK(h.memory.Read<std::uint32_t>(lic_va) == default_offline_license_mask);

    std::vector<std::byte> payload;
    REQUIRE(h.vfs.ReadFileAll(R"(ep_garbage:\ep_data.bin)", &payload) ==
            xello::vfs::VfsStatus::kSuccess);
    CHECK(std::string(reinterpret_cast<const char*>(payload.data()), payload.size()) ==
          "EXTRACTED_DISC_EP_DATA");
    REQUIRE(cm.CloseContent("ep_garbage") == x_error_success);
  }

  // 3. XamContentAggregateCreateEnumerator (0x0279) with target_title_id == 0xFFFFFFFF
  //    (XCONTENT_CROSS_TITLE_ALL) enumerates DLC across BOTH TitleIDs.
  {
    const std::uint32_t handle_va = h.scratch_base + 0x240U;
    const std::uint32_t items_va = h.scratch_base + 0x244U;
    const std::uint32_t agg_buf_va = h.scratch_base + 0x280U;
    auto ctx = h.MakeContext();
    ctx.r[3] = 0xFFFFFFFFFFFFFFFFULL;
    ctx.r[4] = storage_device_id_any;
    ctx.r[5] = content_type_marketplace_content;
    ctx.r[6] = 0xFFFFFFFFU;
    ctx.r[7] = handle_va;
    REQUIRE(h.CallByOrdinal("xam.xex", 0x0279U, ctx) == x_error_success);
    const auto agg_h = h.memory.Read<std::uint32_t>(handle_va);
    REQUIRE(agg_h != 0U);

    std::uint32_t found_count = 0U;
    for (int i = 0; i < 4; ++i) {
      ctx = h.MakeContext();
      ctx.r[3] = agg_h;
      ctx.r[4] = 0U;
      ctx.r[5] = agg_buf_va;
      ctx.r[6] = static_cast<std::uint32_t>(sizeof(GuestXContentAggregateData));
      ctx.r[7] = items_va;
      ctx.r[8] = 0U;
      const std::uint64_t rc = h.CallByOrdinal("xam.xex", 0x0250U, ctx);
      if (rc == x_error_no_more_files) {
        break;
      }
      REQUIRE(rc == x_error_success);
      ++found_count;
    }
    CHECK(found_count == 2U);
    REQUIRE(h.ks.object_table().RemoveHandle(agg_h) == x_status_success);
  }

  // 4. XamContentCreateEnumerator (0x025C) & XamContentCreateDeviceEnumerator (0x025D) expose
  //    valid private headers via XamGetPrivateEnumStructureFromHandle (0x024F) with 0 handle leaks.
  {
    const std::uint32_t buf_sz_va = h.scratch_base + 0x500U;
    const std::uint32_t handle_va = h.scratch_base + 0x504U;
    const std::uint32_t priv_va_out = h.scratch_base + 0x508U;

    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = storage_device_id_any;
    ctx.r[5] = content_type_marketplace_content;
    ctx.r[6] = 0U;
    ctx.r[7] = 4U;
    ctx.r[8] = buf_sz_va;
    ctx.r[9] = handle_va;
    REQUIRE(h.CallByOrdinal("xam.xex", 0x025CU, ctx) == x_error_success);
    const auto content_h = h.memory.Read<std::uint32_t>(handle_va);
    REQUIRE(content_h != 0U);

    ctx = h.MakeContext();
    ctx.r[3] = content_h;
    ctx.r[4] = priv_va_out;
    REQUIRE(h.CallByOrdinal("xam.xex", 0x024FU, ctx) == x_error_success);
    const auto priv_ptr = h.memory.Read<std::uint32_t>(priv_va_out);
    REQUIRE(priv_ptr != 0U);
    CHECK(h.memory.Read<std::uint32_t>(priv_ptr + 0x00U) == 0x000000FEU);
    CHECK(h.memory.Read<std::uint32_t>(priv_ptr + 0x04U) == 0x00020005U);
    CHECK(h.memory.Read<std::uint32_t>(priv_ptr + 0x18U) == content_h);
    if (ObjectRef<XObject> obj = h.ks.object_table().LookupByGuestPtr(priv_ptr); obj) {
      CHECK(obj->ReleasePointerReference());
      obj.Reset();
    }
    REQUIRE(h.ks.object_table().RemoveHandle(content_h) == x_status_success);

    ctx = h.MakeContext();
    ctx.r[3] = content_type_saved_game;
    ctx.r[4] = 0U;
    ctx.r[5] = 2U;
    ctx.r[6] = buf_sz_va;
    ctx.r[7] = handle_va;
    REQUIRE(h.CallByOrdinal("xam.xex", 0x025DU, ctx) == x_error_success);
    const auto dev_h = h.memory.Read<std::uint32_t>(handle_va);
    REQUIRE(dev_h != 0U);

    ctx = h.MakeContext();
    ctx.r[3] = dev_h;
    ctx.r[4] = priv_va_out;
    REQUIRE(h.CallByOrdinal("xam.xex", 0x024FU, ctx) == x_error_success);
    const auto dev_priv_ptr = h.memory.Read<std::uint32_t>(priv_va_out);
    REQUIRE(dev_priv_ptr != 0U);
    CHECK(h.memory.Read<std::uint32_t>(dev_priv_ptr + 0x04U) == 0x0002000BU);
    CHECK(h.memory.Read<std::uint32_t>(dev_priv_ptr + 0x18U) == dev_h);
    if (ObjectRef<XObject> obj = h.ks.object_table().LookupByGuestPtr(dev_priv_ptr); obj) {
      CHECK(obj->ReleasePointerReference());
      obj.Reset();
    }
    REQUIRE(h.ks.object_table().RemoveHandle(dev_h) == x_status_success);
  }

  CHECK(h.ks.hle_dispatcher().UniqueUnimplementedCount() == 0U);
  CHECK(h.ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE("Sprint 11 Track 1: Clean-room XamAvatar* subsystem lifecycle (0x05DC..0x05F7)",
          "[kernel][xam][avatar]") {
  XamTestHarness h;
  h.Init({}, 0x584109C0U);

  const std::uint32_t manifest_va = h.scratch_base + 0x000U;
  const std::uint32_t manifest2_va = h.scratch_base + 0x400U;
  const std::uint32_t random_va = h.scratch_base + 0x800U;   // 3 * 0x3E8 = 0xBB8 bytes
  const std::uint32_t assets_va = h.scratch_base + 0x1800U;  // 0x1000 bytes
  const std::uint32_t xuids_va = h.scratch_base + 0x2900U;
  const std::uint32_t out_u32_va = h.scratch_base + 0x2940U;
  const std::uint32_t ov_va = h.scratch_base + 0x2960U;

  // 1. Initialize & verify per-KernelState avatar flag.
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = 1U;  // coordinate system
    ctx.r[4] = 0U;  // flags
    CHECK(h.CallByOrdinal("xam.xex", 0x05DCU, ctx) == x_error_success);
    CHECK(GetXamState(h.ks).IsAvatarInitialized());
  }

  // 2. XamAvatarGetManifestLocalUser (0x05DE) — signed-in slot 0 succeeds; signed-out slot 2 fails.
  {
    h.memory.ZeroGuest(manifest_va, XamState::avatar_metadata_bytes);
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = manifest_va;
    ctx.r[5] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x05DEU, ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(manifest_va + 0x00U) == 1U);  // male body type
    CHECK(h.memory.Read<std::uint32_t>(manifest_va + 0x04U) == 1U);  // metadata version

    ctx = h.MakeContext();
    ctx.r[3] = 2U;  // unsigned-in slot
    ctx.r[4] = manifest_va;
    ctx.r[5] = 0U;
    CHECK(static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", 0x05DEU, ctx)) == 0x80070525U);
  }

  // 3. XamAvatarSetManifest (0x05E4) persists custom manifest and round-trips via LocalUser & XUID.
  {
    h.memory.ZeroGuest(manifest_va, XamState::avatar_metadata_bytes);
    h.memory.Write<std::uint32_t>(manifest_va + 0x00U, 2U);
    h.memory.Write<std::uint32_t>(manifest_va + 0x04U, 7U);
    h.memory.Write<std::uint32_t>(manifest_va + 0x20U, 0xCAFE1234U);

    h.memory.ZeroGuest(ov_va, sizeof(GuestXamOverlapped));
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = manifest_va;
    ctx.r[5] = ov_va;
    CHECK(h.CallByOrdinal("xam.xex", 0x05E4U, ctx) == x_error_io_pending);

    auto res_ctx = h.MakeContext();
    res_ctx.r[3] = ov_va;
    res_ctx.r[4] = out_u32_va;
    res_ctx.r[5] = 0U;
    CHECK(h.CallByName("xam.xex", "XamGetOverlappedResult", res_ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(out_u32_va) == XamState::avatar_metadata_bytes);

    h.memory.ZeroGuest(manifest2_va, XamState::avatar_metadata_bytes);
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = manifest2_va;
    ctx.r[5] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x05DEU, ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(manifest2_va + 0x20U) == 0xCAFE1234U);

    // XamAvatarGetManifestsByXuid (0x05DF) matches signed-in profile 0 custom manifest.
    const auto prof0 = GetXamState(h.ks).profile_manager().GetProfile(0U);
    REQUIRE(prof0.has_value());
    h.memory.Write<std::uint64_t>(xuids_va, prof0.value_or(UserProfile{}).xuid);
    h.memory.ZeroGuest(manifest2_va, XamState::avatar_metadata_bytes);
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 1U;
    ctx.r[5] = xuids_va;
    ctx.r[6] = manifest2_va;
    ctx.r[7] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x05DFU, ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(manifest2_va + 0x20U) == 0xCAFE1234U);
  }

  // 4. XamAvatarGetMetadataRandom (0x05EB) generates distinct female-masked metadata blocks.
  {
    h.memory.ZeroGuest(ov_va, sizeof(GuestXamOverlapped));
    auto ctx = h.MakeContext();
    ctx.r[3] = 2U;  // female mask
    ctx.r[4] = 2U;  // count
    ctx.r[5] = random_va;
    ctx.r[6] = ov_va;
    CHECK(h.CallByOrdinal("xam.xex", 0x05EBU, ctx) == x_error_io_pending);
    auto res_ctx = h.MakeContext();
    res_ctx.r[3] = ov_va;
    res_ctx.r[4] = out_u32_va;
    res_ctx.r[5] = 0U;
    CHECK(h.CallByName("xam.xex", "XamGetOverlappedResult", res_ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(out_u32_va) == 2U * XamState::avatar_metadata_bytes);
    CHECK(h.memory.Read<std::uint32_t>(random_va + 0x00U) == 2U);
    CHECK(h.memory.Read<std::uint32_t>(random_va + XamState::avatar_metadata_bytes) == 2U);
    CHECK(h.memory.Read<std::uint64_t>(random_va + 0x08U) !=
          h.memory.Read<std::uint64_t>(random_va + XamState::avatar_metadata_bytes + 0x08U));
  }

  // 5. XamAvatarGetAssetsResultSize (0x05E0, 2-arg & 3-arg) + XamAvatarGetAssets (0x05E1) +
  //    XamAvatarGenerateMipMaps (0x05E2) + XamAvatarSetCustomAsset (0x05E3).
  {
    h.memory.Write<std::uint32_t>(out_u32_va, 0U);
    auto ctx = h.MakeContext();
    ctx.r[3] = 0xFFFFFFFFU;
    ctx.r[4] = out_u32_va;
    CHECK(h.CallByOrdinal("xam.xex", 0x05E0U, ctx) == x_error_success);
    const auto req_sz = h.memory.Read<std::uint32_t>(out_u32_va);
    CHECK(req_sz == 0x1000U);

    // 3-arg variant `(metadata_ptr, component_mask, out_size_ptr)`.
    h.memory.Write<std::uint32_t>(out_u32_va, 0U);
    ctx = h.MakeContext();
    ctx.r[3] = manifest_va;
    ctx.r[4] = 0x000000FFU;  // non-mapped integer mask
    ctx.r[5] = out_u32_va;
    CHECK(h.CallByOrdinal("xam.xex", 0x05E0U, ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(out_u32_va) == 0x1000U);

    ctx = h.MakeContext();
    ctx.r[3] = manifest_va;
    ctx.r[4] = 0xFFFFFFFFU;
    ctx.r[5] = 0U;
    ctx.r[6] = req_sz;
    ctx.r[7] = assets_va;
    ctx.r[8] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x05E1U, ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(assets_va + 0x00U) == req_sz);
    CHECK(h.memory.Read<std::uint32_t>(assets_va + 0x08U) == 0U);

    ctx = h.MakeContext();
    ctx.r[3] = assets_va;
    ctx.r[4] = assets_va + 0x100U;
    ctx.r[5] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x05E2U, ctx) == x_error_success);

    ctx = h.MakeContext();
    ctx.r[3] = 1U;
    ctx.r[4] = 64U;
    ctx.r[5] = assets_va;
    CHECK(h.CallByOrdinal("xam.xex", 0x05E3U, ctx) == x_error_success);
  }

  // 6. XamAvatarBeginEnumAssets / EnumAssets / EndEnumAssets + LoadAnimation + SignedOut +
  //    InstalledAssetPackageDescription + Shutdown (zero handle leaks).
  {
    h.memory.Write<std::uint32_t>(out_u32_va, 0U);
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = out_u32_va;
    REQUIRE(h.CallByOrdinal("xam.xex", 0x05E8U, ctx) == x_error_success);
    const auto enum_h = h.memory.Read<std::uint32_t>(out_u32_va);
    REQUIRE(enum_h != 0U);

    const std::uint32_t count_va = h.scratch_base + 0x2944U;
    h.memory.Write<std::uint32_t>(count_va, 99U);
    ctx = h.MakeContext();
    ctx.r[3] = enum_h;
    ctx.r[4] = assets_va;
    ctx.r[5] = 0x200U;
    ctx.r[6] = count_va;
    ctx.r[7] = 0U;
    CHECK(static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", 0x05EAU, ctx)) == 0x80070012U);
    CHECK(h.memory.Read<std::uint32_t>(count_va) == 0U);

    ctx = h.MakeContext();
    ctx.r[3] = enum_h;
    CHECK(h.CallByOrdinal("xam.xex", 0x05E9U, ctx) == x_error_success);

    ctx = h.MakeContext();
    ctx.r[3] = 1U;
    ctx.r[4] = 0U;
    ctx.r[5] = out_u32_va;
    ctx.r[6] = 0U;
    CHECK(static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", 0x05E7U, ctx)) == 0x80070002U);

    h.memory.Write<std::uint32_t>(out_u32_va, 42U);
    ctx = h.MakeContext();
    ctx.r[3] = out_u32_va;
    CHECK(h.CallByOrdinal("xam.xex", 0x05EEU, ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(out_u32_va) == 0U);

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = manifest_va;
    CHECK(static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", 0x05EFU, ctx)) == 0x80070057U);

    h.memory.Write<std::uint32_t>(out_u32_va, 128U);
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = assets_va;
    ctx.r[5] = out_u32_va;
    CHECK(static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", 0x05F7U, ctx)) == 0x80070002U);
    CHECK(h.memory.Read<std::uint32_t>(out_u32_va) == 0U);

    ctx = h.MakeContext();
    CHECK(h.CallByOrdinal("xam.xex", 0x05DDU, ctx) == x_error_success);
    CHECK(!GetXamState(h.ks).IsAvatarInitialized());
  }

  CHECK(h.ks.hle_dispatcher().UniqueUnimplementedCount() == 0U);
  CHECK(h.ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE(
    "Sprint 11 Track 1: Long-tail XAM social/marketplace UI dialogs, gamerpic tiles, "
    "friends enumerator, and XamMediaVerificationCreate",
    "[kernel][xam][ui][user]") {
  XamTestHarness h;
  h.Init({}, 0x5841144CU);
  XamState& xam = GetXamState(h.ks);

  std::vector<UiDialogRequest> captured_dialogs;
  xam.SetUiCallback([&captured_dialogs](const UiDialogRequest& req) -> UiDialogResponse {
    captured_dialogs.push_back(req);
    UiDialogResponse resp{};
    resp.result_code = x_error_success;
    return resp;
  });

  // Create notification listener to verify authentic XN_SYS_UI(1 -> 0) pacing.
  auto lctx = h.MakeContext();
  lctx.r[3] = x_notify_area_system;
  const auto listener_h =
      static_cast<std::uint32_t>(h.CallByName("xam.xex", "XamNotifyCreateListener", lctx));
  REQUIRE(listener_h != 0U);

  const std::uint32_t nid_va = h.scratch_base + 0x000U;
  const std::uint32_t nparam_va = h.scratch_base + 0x004U;
  const auto pop_notify = [&]() -> std::pair<bool, std::pair<std::uint32_t, std::uint32_t>> {
    auto nctx = h.MakeContext();
    nctx.r[3] = listener_h;
    nctx.r[4] = 0U;
    nctx.r[5] = nid_va;
    nctx.r[6] = nparam_va;
    const bool ok = h.CallByName("xam.xex", "XNotifyGetNext", nctx) == 1ULL;
    return {ok, {h.memory.Read<std::uint32_t>(nid_va), h.memory.Read<std::uint32_t>(nparam_va)}};
  };
  while (pop_notify().first) {
  }

  // 1. Synchronous social / marketplace UI catalog calls.
  const std::uint32_t recip_va = h.scratch_base + 0x040U;
  const std::uint32_t text_va = h.scratch_base + 0x060U;
  const std::uint32_t offers_va = h.scratch_base + 0x100U;
  const std::uint32_t out_res_va = h.scratch_base + 0x120U;
  const std::uint32_t ov_va = h.scratch_base + 0x140U;
  h.memory.Write<std::uint64_t>(recip_va, 0x0009000011223344ULL);
  h.WriteUtf16Guest(text_va, "Join Co-op!");
  h.memory.Write<std::uint64_t>(offers_va, 0x5841144C00000002ULL);

  {
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x02BFU, ctx) == x_error_success);  // XamShowFriendsUI

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x02C0U, ctx) == x_error_success);  // XamShowMessagesUI

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x02C4U, ctx) == x_error_success);  // XamShowGamerCardUI

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0x0009000011223344ULL;
    CHECK(h.CallByOrdinal("xam.xex", 0x02C6U, ctx) == x_error_success);  // XamShowPlayerReviewUI

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 2U;  // entry_point
    ctx.r[5] = 0x5841144C00000002ULL;
    ctx.r[6] = 0x00000002U;
    CHECK(h.CallByOrdinal("xam.xex", 0x02C7U, ctx) == x_error_success);  // XamShowMarketplaceUI

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x02C8U, ctx) == x_error_success);  // XamShowPlayersUI

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 1U;
    ctx.r[5] = recip_va;
    ctx.r[6] = text_va;
    CHECK(h.CallByOrdinal("xam.xex", 0x02CCU, ctx) == x_error_success);  // XamShowMessageComposeUI

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0x0009000055667788ULL;
    CHECK(h.CallByOrdinal("xam.xex", 0x02CEU, ctx) == x_error_success);  // XamShowFriendRequestUI

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x02D6U, ctx) == x_error_success);  // ForcedNameChangeUI

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 1U;
    CHECK(h.CallByOrdinal("xam.xex", 0x02D7U, ctx) == x_error_success);  // XamShowLiveUpsellUI

    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 3U;
    ctx.r[5] = 0x5841144C00000003ULL;
    ctx.r[6] = 0U;
    ctx.r[7] = 1U;
    CHECK(h.CallByOrdinal("xam.xex", 0x02E8U, ctx) == x_error_success);  // XamShowMarketplaceUIEx
  }

  REQUIRE(captured_dialogs.size() == 11U);
  CHECK(captured_dialogs[0].kind == UiDialogKind::kFriends);
  CHECK(captured_dialogs[1].kind == UiDialogKind::kMessages);
  CHECK(captured_dialogs[2].kind == UiDialogKind::kGamerCard);
  CHECK(captured_dialogs[3].kind == UiDialogKind::kPlayerReview);
  CHECK(captured_dialogs[4].kind == UiDialogKind::kMarketplace);
  CHECK(captured_dialogs[4].offer_id == 0x5841144C00000002ULL);
  CHECK(captured_dialogs[5].kind == UiDialogKind::kPlayers);
  CHECK(captured_dialogs[6].kind == UiDialogKind::kMessageCompose);
  CHECK(captured_dialogs[6].target_xuid == 0x0009000011223344ULL);
  CHECK(captured_dialogs[6].text == "Join Co-op!");
  CHECK(captured_dialogs[7].kind == UiDialogKind::kFriendRequest);
  CHECK(captured_dialogs[7].target_xuid == 0x0009000055667788ULL);

  // Drain sync notifications, then verify async XamShowMarketplaceDownloadItemsUI (0x02E7) with
  // deferred XN_SYS_UI(1 -> 0) + XOVERLAPPED completion!
  while (pop_notify().first) {
  }
  xam.set_force_async_ui_completion(true);
  h.memory.Write<std::uint32_t>(out_res_va, 0xFFFFFFFFU);
  h.memory.ZeroGuest(ov_va, sizeof(GuestXamOverlapped));
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 1U;
    ctx.r[5] = offers_va;
    ctx.r[6] = 1U;
    ctx.r[7] = out_res_va;
    ctx.r[8] = ov_va;
    CHECK(h.CallByOrdinal("xam.xex", 0x02E7U, ctx) == x_error_io_pending);

    const auto n1 = pop_notify();
    REQUIRE(n1.first);
    CHECK(n1.second.first == x_notify_sys_ui);
    CHECK(n1.second.second == 1U);

    const std::uint32_t len_va = h.scratch_base + 0x160U;
    auto wctx = h.MakeContext();
    wctx.r[3] = ov_va;
    wctx.r[4] = len_va;
    wctx.r[5] = 1U;  // wait
    CHECK(h.CallByName("xam.xex", "XamGetOverlappedResult", wctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(out_res_va) == x_error_success);

    const auto n2 = pop_notify();
    REQUIRE(n2.first);
    CHECK(n2.second.first == x_notify_sys_ui);
    CHECK(n2.second.second == 0U);
  }
  xam.set_force_async_ui_completion(false);
  REQUIRE(h.ks.object_table().RemoveHandle(listener_h) == x_status_success);

  // 2. XamMediaVerificationCreate (0x09BB / 2491).
  {
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x09BBU, ctx) == x_error_success);
  }

  // 3. XamReadTile (0x02EF), XamReadTileToTexture (0x02F5), and XamParseGamerTileKey (0x030A).
  {
    const std::uint32_t tile_sz_va = h.scratch_base + 0x200U;
    const std::uint32_t tile_buf_va = h.scratch_base + 0x240U;
    const std::uint32_t tex_buf_va = h.scratch_base + 0x400U;

    // Size probe -> 67 bytes; insufficient buffer -> ERROR_INSUFFICIENT_BUFFER; full read -> PNG.
    h.memory.Write<std::uint32_t>(tile_sz_va, 0U);
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0x5841144CU;
    ctx.r[5] = 1ULL;
    ctx.r[6] = 0U;
    ctx.r[7] = 0U;
    ctx.r[8] = tile_sz_va;
    ctx.r[9] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x02EFU, ctx) == x_error_success);
    const auto png_sz = h.memory.Read<std::uint32_t>(tile_sz_va);
    REQUIRE(png_sz == 67U);

    h.memory.Write<std::uint32_t>(tile_sz_va, 16U);
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0x5841144CU;
    ctx.r[5] = 1ULL;
    ctx.r[6] = 0U;
    ctx.r[7] = tile_buf_va;
    ctx.r[8] = tile_sz_va;
    ctx.r[9] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x02EFU, ctx) == x_error_insufficient_buffer);

    h.memory.Write<std::uint32_t>(tile_sz_va, png_sz);
    ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0x5841144CU;
    ctx.r[5] = 1ULL;
    ctx.r[6] = 0U;
    ctx.r[7] = tile_buf_va;
    ctx.r[8] = tile_sz_va;
    ctx.r[9] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x02EFU, ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(tile_buf_va) == 0x89504E47U);  // PNG magic

    // XamReadTileToTexture (0x02F5): 8x8 ARGB8888 (pitch=32, height=8, 256 bytes) overlapped.
    h.memory.ZeroGuest(tex_buf_va, 256U);
    h.memory.ZeroGuest(ov_va, sizeof(GuestXamOverlapped));
    ctx = h.MakeContext();
    ctx.r[3] = 1U;
    ctx.r[4] = 0x5841144CU;
    ctx.r[5] = 0x0000000100000002ULL;
    ctx.r[6] = 0U;
    ctx.r[7] = tex_buf_va;
    ctx.r[8] = 32U;
    ctx.r[9] = 8U;
    ctx.r[10] = ov_va;
    CHECK(h.CallByOrdinal("xam.xex", 0x02F5U, ctx) == x_error_io_pending);
    auto rctx = h.MakeContext();
    rctx.r[3] = ov_va;
    rctx.r[4] = tile_sz_va;
    rctx.r[5] = 0U;
    CHECK(h.CallByName("xam.xex", "XamGetOverlappedResult", rctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(tile_sz_va) == 256U);
    CHECK((h.memory.Read<std::uint32_t>(tex_buf_va) >> 24U) == 0xFFU);  // opaque alpha

    // XamParseGamerTileKey (0x030A): 16-hex ASCII & 24-hex UTF-16BE.
    const std::uint32_t key_va = h.scratch_base + 0x600U;
    const std::uint32_t out1_va = h.scratch_base + 0x680U;
    const std::uint32_t out2_va = h.scratch_base + 0x684U;
    const std::uint32_t out3_va = h.scratch_base + 0x688U;
    (void)WriteGuestString(h.memory, key_va, "5841144C00020010", 32U);
    ctx = h.MakeContext();
    ctx.r[3] = key_va;
    ctx.r[4] = out1_va;
    ctx.r[5] = out2_va;
    ctx.r[6] = out3_va;
    CHECK(h.CallByOrdinal("xam.xex", 0x030AU, ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(out1_va) == 0x5841144CU);
    CHECK(h.memory.Read<std::uint32_t>(out2_va) == 0x0002U);
    CHECK(h.memory.Read<std::uint32_t>(out3_va) == 0x0010U);

    h.WriteUtf16Guest(key_va, "4D53085F1122334455667788");
    ctx = h.MakeContext();
    ctx.r[3] = key_va;
    ctx.r[4] = out1_va;
    ctx.r[5] = out2_va;
    ctx.r[6] = out3_va;
    CHECK(h.CallByOrdinal("xam.xex", 0x030AU, ctx) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(out1_va) == 0x4D53085FU);
    CHECK(h.memory.Read<std::uint32_t>(out2_va) == 0x11223344U);
    CHECK(h.memory.Read<std::uint32_t>(out3_va) == 0x55667788U);
  }

  // 4. Friends enumerator via retail XDK path (XamCreateEnumeratorHandle app=0xF9 + XamEnumerate +
  //    XamGetPrivateEnumStructureFromHandle + XMsgInProcessCall) + Achievement/Stats/TitlesPlayed
  //    enumerators all close with ActiveHandleCount() == 0.
  {
    const std::uint32_t h_va = h.scratch_base + 0x700U;
    const std::uint32_t priv_out_va = h.scratch_base + 0x704U;
    const std::uint32_t items_va = h.scratch_base + 0x708U;
    const std::uint32_t buf_va = h.scratch_base + 0x740U;

    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;
    ctx.r[4] = 0x000000F9U;  // XLiveBase
    ctx.r[5] = 0x00050002U;  // friends enumerate
    ctx.r[6] = 0x00050003U;  // friends close
    ctx.r[7] = 0x20U;
    ctx.r[8] = 16U;
    ctx.r[9] = 0U;
    ctx.r[10] = h_va;
    REQUIRE(h.CallByOrdinal("xam.xex", 0x024EU, ctx) == x_error_success);
    const auto fr_h = h.memory.Read<std::uint32_t>(h_va);
    REQUIRE(fr_h != 0U);

    ctx = h.MakeContext();
    ctx.r[3] = fr_h;
    ctx.r[4] = 0U;
    ctx.r[5] = buf_va;
    ctx.r[6] = 0x100U;
    ctx.r[7] = items_va;
    ctx.r[8] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x0250U, ctx) == x_error_no_more_files);
    CHECK(h.memory.Read<std::uint32_t>(items_va) == 0U);

    ctx = h.MakeContext();
    ctx.r[3] = 0x000000F9U;
    ctx.r[4] = 0x00050002U;
    ctx.r[5] = 0U;
    ctx.r[6] = 0U;
    CHECK(static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", 0x01F4U, ctx)) == 0x80070012U);

    ctx = h.MakeContext();
    ctx.r[3] = 0x000000F9U;
    ctx.r[4] = 0x00050003U;
    ctx.r[5] = 0U;
    ctx.r[6] = 0U;
    CHECK(h.CallByOrdinal("xam.xex", 0x01F4U, ctx) == x_error_success);

    ctx = h.MakeContext();
    ctx.r[3] = fr_h;
    ctx.r[4] = priv_out_va;
    REQUIRE(h.CallByOrdinal("xam.xex", 0x024FU, ctx) == x_error_success);
    const auto fr_priv = h.memory.Read<std::uint32_t>(priv_out_va);
    CHECK(h.memory.Read<std::uint32_t>(fr_priv + 0x18U) == fr_h);
    if (ObjectRef<XObject> obj = h.ks.object_table().LookupByGuestPtr(fr_priv); obj) {
      CHECK(obj->ReleasePointerReference());
      obj.Reset();
    }
    REQUIRE(h.ks.object_table().RemoveHandle(fr_h) == x_status_success);
  }

  CHECK(h.ks.hle_dispatcher().UniqueUnimplementedCount() == 0U);
  CHECK(h.ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE(
    "Sprint 13 [P1-VFS-03] & [P0-KRN-01]: .con save auto-migration under 00000001 and XAM "
    "Overlapped guest SignalState coherence",
    "[kernel][xam][content][sprint13]") {
  TempDirGuard root_dir("xello_s13_con_mig");
  XamTestHarness h;
  XamConfig xam_cfg{};
  xam_cfg.content_root = root_dir.path() / "content";
  xam_cfg.profile_root = root_dir.path() / "profiles";
  h.Init(xam_cfg, 0x4D530920U);
  ContentManager& cm = GetXamState(h.ks).content_manager();

  const std::filesystem::path save_dir =
      xam_cfg.content_root / "0009000000000001" / "4D530920" / "00000001";
  std::filesystem::create_directories(save_dir);

  const std::filesystem::path con_open_path = save_dir / "save_open_always";
  const std::filesystem::path con_create_path = save_dir / "save_create_always";
  WriteMinimalSyntheticStfs(con_open_path, xello::vfs::StfsMagic::kCon, 0x4D530920U,
                            content_type_saved_game, "Hero Save Slot 1", "profile.dat",
                            "HERO_DATA_V1");
  WriteMinimalSyntheticStfs(con_create_path, xello::vfs::StfsMagic::kCon, 0x4D530920U,
                            content_type_saved_game, "Hero Save Slot 2", "profile.dat",
                            "HERO_DATA_V2");
  REQUIRE(std::filesystem::is_regular_file(con_open_path));
  REQUIRE(std::filesystem::is_regular_file(con_create_path));

  // OPEN_ALWAYS on `.con` save migrates to writable HostPathDevice directory preserving files.
  {
    ContentPackageInfo info{};
    info.device_id = storage_device_id_hdd;
    info.content_type = content_type_saved_game;
    info.title_id = 0x4D530920U;
    info.file_name = "save_open_always";
    std::uint32_t disp = 0U;
    REQUIRE(cm.OpenContent(0U, default_offline_xuid_base, 0x4D530920U, "sav_mig1", info,
                           content_flag_open_always, &disp) == x_error_success);
    CHECK(disp == content_disposition_existing);
    CHECK(std::filesystem::is_directory(con_open_path));

    std::vector<std::byte> orig;
    REQUIRE(h.vfs.ReadFileAll(R"(sav_mig1:\profile.dat)", &orig) ==
            xello::vfs::VfsStatus::kSuccess);
    CHECK(std::string(reinterpret_cast<const char*>(orig.data()), orig.size()) == "HERO_DATA_V1");

    std::unique_ptr<xello::vfs::VfsFile> wf;
    xello::vfs::VfsEntry* root_dir_ent = h.vfs.ResolvePath(R"(sav_mig1:\)");
    REQUIRE(root_dir_ent != nullptr);
    xello::vfs::VfsEntry* created = nullptr;
    REQUIRE(root_dir_ent->CreateEntry("slot2.bin", xello::vfs::VfsAttributes::kNormal, &created) ==
            xello::vfs::VfsStatus::kSuccess);
    REQUIRE(created->Open(xello::vfs::VfsFileAccess::kReadWrite, &wf) ==
            xello::vfs::VfsStatus::kSuccess);
    const std::string payload = "WRITTEN_AFTER_MIGRATE";
    std::size_t nwritten = 0U;
    REQUIRE(wf->WriteSync(std::as_bytes(std::span<const char>(payload.data(), payload.size())), 0U,
                          &nwritten) == xello::vfs::VfsStatus::kSuccess);
    wf->Close();

    REQUIRE(cm.CloseContent("sav_mig1") == x_error_success);
    const auto listed =
        cm.ListContent(default_offline_xuid_base, 0x4D530920U, content_type_saved_game, 0U);
    bool saw_display_name = false;
    for (const auto& item : listed) {
      if (item.file_name == "save_open_always" && item.display_name == "Hero Save Slot 1") {
        saw_display_name = true;
      }
    }
    CHECK(saw_display_name);
  }

  // CREATE_ALWAYS on `.con` save migrates to a fresh empty writable directory.
  {
    ContentPackageInfo info{};
    info.device_id = storage_device_id_hdd;
    info.content_type = content_type_saved_game;
    info.title_id = 0x4D530920U;
    info.file_name = "save_create_always";
    info.display_name = "Fresh Save";
    std::uint32_t disp = 0U;
    REQUIRE(cm.OpenContent(0U, default_offline_xuid_base, 0x4D530920U, "sav_mig2", info,
                           content_flag_create_always, &disp) == x_error_success);
    CHECK(disp == content_disposition_existing);
    CHECK(std::filesystem::is_directory(con_create_path));
    CHECK(h.vfs.ResolvePath(R"(sav_mig2:\profile.dat)") == nullptr);
    REQUIRE(cm.CloseContent("sav_mig2") == x_error_success);
  }

  // [P0-KRN-01] XAM BeginOverlapped / CompleteOverlapped mirrors guest DISPATCHER_HEADER +0x04.
  const std::uint32_t ev_guest_va = h.scratch_base + 0x400U;
  const std::uint32_t ov_va = h.scratch_base + 0x440U;
  h.memory.ZeroGuest(ev_guest_va, 0x10U);
  h.memory.ZeroGuest(ov_va, 0x20U);

  auto ev = MakeObject<XEvent>(&h.ks);
  ev->Initialize(EventType::kNotificationEvent, true);
  ev->set_guest_object_ptr(ev_guest_va);
  ev->SyncGuestSignalState(1);
  std::uint32_t ev_handle = x_invalid_handle_value;
  REQUIRE(h.ks.object_table().AddHandle(ev.Get(), &ev_handle) == x_status_success);
  CHECK(h.memory.Read<std::uint32_t>(ev_guest_va + 0x04U) == 1U);

  h.memory.Write<std::uint32_t>(ov_va + 0x0CU, ev_handle);
  CHECK(BeginOverlapped(h.ks, ov_va));
  CHECK(h.memory.Read<std::uint32_t>(ev_guest_va + 0x04U) == 0U);
  CompleteOverlapped(h.ks, ov_va, x_error_success, x_error_success, 0U);
  CHECK(h.memory.Read<std::uint32_t>(ev_guest_va + 0x04U) == 1U);

  // [P1-KRN-04] Overlapped helpers safely reject MMIO / unmapped guest pointers.
  CHECK_FALSE(BeginOverlapped(h.ks, 0x7F000000U));
  CHECK_FALSE(BeginOverlapped(h.ks, 0xDEAD0000U));
  CompleteOverlapped(h.ks, 0x7F000000U, x_error_success, x_error_success, 0U);
  CompleteOverlapped(h.ks, 0xDEAD0000U, x_error_success, x_error_success, 0U);

  REQUIRE(h.ks.object_table().RemoveHandle(ev_handle) == x_status_success);
  ev.Reset();
  CHECK(h.ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE(
    "Sprint 14 Wave 0: XNotify initial sign-in, negative HRESULT overlapped, "
    "XMP/XGI/Session, XamContentOpenFile & NUI",
    "[kernel][xam][sprint14]") {
  XamTestHarness h;
  h.Init();
  xello::kernel::xboxkrnl::RegisterXboxkrnlExports(h.ks);

  const auto call_xam = [&](std::uint16_t ord, std::uint64_t r3 = 0U, std::uint64_t r4 = 0U,
                            std::uint64_t r5 = 0U, std::uint64_t r6 = 0U, std::uint64_t r7 = 0U,
                            std::uint64_t r8 = 0U, std::uint64_t r9 = 0U) -> std::uint32_t {
    auto ctx = h.MakeContext();
    ctx.r[3] = r3;
    ctx.r[4] = r4;
    ctx.r[5] = r5;
    ctx.r[6] = r6;
    ctx.r[7] = r7;
    ctx.r[8] = r8;
    ctx.r[9] = r9;
    return static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", ord, ctx));
  };

  SECTION("[P1-KRN-03.1] Cold-boot XNotifyCreateListener[Internal] enqueues XN_SYS_SIGNINCHANGED") {
    const std::uint32_t id_va = h.scratch_base + 0x040U;
    const std::uint32_t param_va = h.scratch_base + 0x044U;

    const std::uint32_t sys_h = call_xam(0x028AU, x_notify_area_system);
    REQUIRE(sys_h != 0U);
    CHECK(call_xam(0x028BU, sys_h, 0U, id_va, param_va) == 1U);
    CHECK(h.memory.Read<std::uint32_t>(id_va) == x_notify_sys_signin_changed);
    CHECK(h.memory.Read<std::uint32_t>(param_va) == 1U);
    CHECK(call_xam(0x028BU, sys_h, 0U, id_va, param_va) == 0U);

    // Second internal listener also gets initial sign-in without duplicating onto peer listener.
    const std::uint32_t int_h = call_xam(0x0291U, x_notify_area_system, 0U);
    REQUIRE(int_h != 0U);
    CHECK(call_xam(0x028BU, int_h, 0U, id_va, param_va) == 1U);
    CHECK(h.memory.Read<std::uint32_t>(id_va) == x_notify_sys_signin_changed);
    CHECK(call_xam(0x028BU, sys_h, 0U, id_va, param_va) == 0U);

    // Non-system listener does NOT receive XN_SYS_SIGNINCHANGED.
    const std::uint32_t live_h = call_xam(0x028AU, x_notify_area_live);
    REQUIRE(live_h != 0U);
    CHECK(call_xam(0x028BU, live_h, 0U, id_va, param_va) == 0U);

    REQUIRE(h.ks.object_table().RemoveHandle(sys_h) == x_status_success);
    REQUIRE(h.ks.object_table().RemoveHandle(int_h) == x_status_success);
    REQUIRE(h.ks.object_table().RemoveHandle(live_h) == x_status_success);
    CHECK(h.ks.object_table().ActiveHandleCount() == 0U);
  }

  SECTION("[P1-KRN-03.2] Overlapped dwExtendedError uses negative HRESULT_FROM_WIN32") {
    const std::uint32_t ids_va = h.scratch_base + 0x100U;
    const std::uint32_t sz_va = h.scratch_base + 0x110U;
    const std::uint32_t buf_va = h.scratch_base + 0x120U;
    const std::uint32_t ov_va = h.scratch_base + 0x200U;
    h.memory.Write<std::uint32_t>(ids_va, 0x10040006U);
    h.memory.Write<std::uint32_t>(sz_va, 0x100U);
    h.memory.ZeroGuest(ov_va, sizeof(GuestXamOverlapped));

    // Unsigned slot 1 in XamUserReadProfileSettings completes overlapped with 0x80070525.
    auto ctx = h.MakeContext();
    ctx.r[3] = 0U;      // title_id
    ctx.r[4] = 1U;      // unsigned user_index
    ctx.r[5] = 0U;      // xuid_count
    ctx.r[6] = 0U;      // xuids_ptr
    ctx.r[7] = 1U;      // setting_count
    ctx.r[8] = ids_va;  // setting_ids_ptr
    ctx.r[9] = sz_va;   // buffer_size_ptr
    ctx.r[10] = buf_va;
    h.WriteStackArg32(ctx, 8U, ov_va);
    CHECK(h.CallByName("xam.xex", "XamUserReadProfileSettings", ctx) == x_error_io_pending);
    GuestXamOverlapped ov{};
    h.memory.CopyFromGuest(&ov, ov_va, sizeof(ov));
    CHECK(ov.result.Value() == x_error_no_such_user);
    CHECK(ov.extended_error.Value() == 0x80070525U);
    CHECK(h.ks.object_table().ActiveHandleCount() == 0U);
  }

  SECTION("[P1-KRN-03.3] XMP & XGI XMsgStartIORequest + XamSession handle lifecycle") {
    const std::uint32_t sess_h_va = h.scratch_base + 0x300U;
    const std::uint32_t sess_obj_va = h.scratch_base + 0x304U;
    const std::uint32_t req_va = h.scratch_base + 0x320U;
    const std::uint32_t info_va = h.scratch_base + 0x380U;
    const std::uint32_t nonce_va = h.scratch_base + 0x400U;
    const std::uint32_t ov_va = h.scratch_base + 0x420U;

    REQUIRE(call_xam(0x0316U, sess_h_va) == x_error_success);
    const auto sess_h = h.memory.Read<std::uint32_t>(sess_h_va);
    REQUIRE(sess_h != x_invalid_handle_value);
    REQUIRE(call_xam(0x0317U, sess_h, sess_obj_va) == x_error_success);
    const auto sess_obj = h.memory.Read<std::uint32_t>(sess_obj_va);
    REQUIRE(sess_obj != 0U);

    // XGI XSessionCreate via XMsgStartIORequest (app 0xFB, msg 0x000B0010).
    h.memory.ZeroGuest(req_va, 32U);
    h.memory.ZeroGuest(info_va, 60U);
    h.memory.ZeroGuest(nonce_va, 8U);
    h.memory.ZeroGuest(ov_va, sizeof(GuestXamOverlapped));
    h.memory.Write<std::uint32_t>(req_va + 0x00U, sess_obj);
    h.memory.Write<std::uint32_t>(req_va + 0x04U, 0x00000001U);
    h.memory.Write<std::uint32_t>(req_va + 0x08U, 8U);
    h.memory.Write<std::uint32_t>(req_va + 0x0CU, 2U);
    h.memory.Write<std::uint32_t>(req_va + 0x10U, 0U);
    h.memory.Write<std::uint32_t>(req_va + 0x14U, info_va);
    h.memory.Write<std::uint32_t>(req_va + 0x18U, nonce_va);
    CHECK(call_xam(0x01F7U, 0xFBU, 0x000B0010U, ov_va, req_va, 28U) == x_error_io_pending);
    GuestXamOverlapped ov{};
    h.memory.CopyFromGuest(&ov, ov_va, sizeof(ov));
    CHECK(ov.result.Value() == x_error_success);
    CHECK(h.memory.Read<std::uint64_t>(nonce_va) != 0ULL);

    // Unsupported XGI sub-opcode returns ERROR_CALL_NOT_IMPLEMENTED -> 0x80070078.
    CHECK(call_xam(0x01FCU, 0xFBU, 0x000BFFFFU, ov_va, req_va, 28U) == x_error_io_pending);
    h.memory.CopyFromGuest(&ov, ov_va, sizeof(ov));
    CHECK(ov.result.Value() == x_error_call_not_implemented);
    CHECK(ov.extended_error.Value() == 0x80070078U);

    // XMP playlist create/delete via XMsgStartIORequest (app 0xFA).
    const std::uint32_t pl_out_va = h.scratch_base + 0x460U;
    h.memory.ZeroGuest(req_va, 36U);
    h.memory.Write<std::uint32_t>(req_va + 0x08U, pl_out_va);
    CHECK(call_xam(0x01F7U, 0xFAU, 0x0007000DU, ov_va, req_va, 12U) == x_error_io_pending);
    const auto pl_handle = h.memory.Read<std::uint32_t>(pl_out_va);
    CHECK(pl_handle != 0U);
    CHECK(GetXamState(h.ks).XmpHasPlaylist(pl_handle));
    h.memory.Write<std::uint32_t>(req_va + 0x04U, pl_handle);
    CHECK(call_xam(0x01F7U, 0xFAU, 0x00070013U, ov_va, req_va, 8U) == x_error_io_pending);
    CHECK_FALSE(GetXamState(h.ks).XmpHasPlaylist(pl_handle));

    // Dereference private session object via ObDereferenceObject and close handle via NtClose.
    auto deref_ctx = h.MakeContext();
    deref_ctx.r[3] = sess_obj;
    (void)h.CallByName("xboxkrnl.exe", "ObDereferenceObject", deref_ctx);
    auto close_ctx = h.MakeContext();
    close_ctx.r[3] = sess_h;
    REQUIRE(static_cast<std::uint32_t>(h.CallByName("xboxkrnl.exe", "NtClose", close_ctx)) ==
            x_status_success);
    CHECK(h.ks.object_table().ActiveHandleCount() == 0U);
  }

  SECTION("[P1-KRN-03.4] XamContentOpenFile & 17559 NUI disconnected ordinals") {
    const std::uint32_t root_va = h.scratch_base + 0x500U;
    const std::uint32_t path_va = h.scratch_base + 0x540U;
    const std::uint32_t ov_va = h.scratch_base + 0x5C0U;
    const std::string_view root_str = "dlc_missing";
    const std::string_view path_str = R"(game:\Content\missing.xmplr)";
    h.memory.CopyToGuest(root_va, root_str.data(), root_str.size() + 1U);
    h.memory.CopyToGuest(path_va, path_str.data(), path_str.size() + 1U);
    h.memory.ZeroGuest(ov_va, sizeof(GuestXamOverlapped));

    CHECK(call_xam(0x0269U, 0U, root_va, path_va, content_flag_open_existing, 0U, 0U, ov_va) ==
          x_error_io_pending);
    GuestXamOverlapped open_ov{};
    h.memory.CopyFromGuest(&open_ov, ov_va, sizeof(open_ov));
    CHECK(open_ov.result.Value() == x_error_file_not_found);
    CHECK(open_ov.extended_error.Value() == 0x80070002U);

    const std::uint32_t nui_status_va = h.scratch_base + 0x600U;
    h.memory.ZeroGuest(nui_status_va, 24U);
    CHECK(call_xam(0x0885U, nui_status_va) == x_e_nui_device_not_connected);
    CHECK(h.memory.Read<std::uint32_t>(nui_status_va + 0x0CU) == x_e_nui_device_not_connected);
    CHECK(call_xam(0x0686U, 0U, nui_status_va) == x_e_nui_device_not_connected);
    CHECK(call_xam(0x07E1U, nui_status_va) == x_e_nui_device_not_connected);
    CHECK(call_xam(0x086DU, 0U) == x_e_nui_device_not_connected);
    for (const std::uint16_t nui_ord : {0x0849U, 0x084AU, 0x0863U, 0x0865U, 0x0869U, 0x086AU,
                                        0x0870U, 0x0873U, 0x0880U, 0x0881U, 0x0883U, 0x0895U}) {
      CHECK(call_xam(nui_ord) == x_e_nui_device_not_connected);
    }
    CHECK(h.ks.object_table().ActiveHandleCount() == 0U);
  }
}

TEST_CASE(
    "Sprint 14 Wave 2: XamProfileCreateEnumerator, XamProfileEnumerate & "
    "XamXlfsInitializeUploadQueue",
    "[kernel][xam][profile][sprint14]") {
  XamTestHarness h;
  h.Init();
  xello::kernel::xboxkrnl::RegisterXboxkrnlExports(h.ks);

  constexpr std::uint16_t ord_profile_create_enum = 0x0231U;
  constexpr std::uint16_t ord_profile_enumerate = 0x0232U;
  constexpr std::uint16_t ord_xlfs_init_upload = 0x0482U;
  constexpr std::uint16_t ord_nt_close = 0x00CFU;
  constexpr std::uint32_t profile_info_size = 0x188U;

  const auto* create_entry = h.ks.export_resolver().FindExport("xam.xex", ord_profile_create_enum);
  const auto* enum_entry = h.ks.export_resolver().FindExport("xam.xex", ord_profile_enumerate);
  const auto* xlfs_entry = h.ks.export_resolver().FindExport("xam.xex", ord_xlfs_init_upload);
  REQUIRE(create_entry != nullptr);
  REQUIRE(create_entry->implemented);
  REQUIRE(enum_entry != nullptr);
  REQUIRE(enum_entry->implemented);
  REQUIRE(xlfs_entry != nullptr);
  REQUIRE(xlfs_entry->implemented);

  const auto call_xam = [&](std::uint16_t ord, std::uint64_t r3 = 0U, std::uint64_t r4 = 0U,
                            std::uint64_t r5 = 0U, std::uint64_t r6 = 0U) -> std::uint32_t {
    auto ctx = h.MakeContext();
    ctx.r[3] = r3;
    ctx.r[4] = r4;
    ctx.r[5] = r5;
    ctx.r[6] = r6;
    return static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", ord, ctx));
  };

  SECTION("Synchronous profile enumeration returns offline profile then terminates cleanly") {
    const std::uint32_t handle_out_va = h.scratch_base + 0x100U;
    const std::uint32_t buf_va = h.scratch_base + 0x200U;
    h.memory.ZeroGuest(handle_out_va, 4U);
    h.memory.ZeroGuest(buf_va, profile_info_size);

    // Invalid output pointer rejected cleanly.
    CHECK(call_xam(ord_profile_create_enum, 0U, 0U) == x_error_invalid_parameter);

    // Enumerate all devices (device_id = 0) returns the signed-in offline profile.
    REQUIRE(call_xam(ord_profile_create_enum, 0U, handle_out_va) == x_error_success);
    const auto enum_handle = h.memory.Read<std::uint32_t>(handle_out_va);
    REQUIRE(enum_handle != x_invalid_handle_value);
    REQUIRE(enum_handle != 0U);

    // First XamProfileEnumerate returns slot 0 profile with non-zero XUID, UTF-16BE gamertag,
    // and HDD device ID at +0x184.
    REQUIRE(call_xam(ord_profile_enumerate, enum_handle, 0U, buf_va, 0U) == x_error_success);
    const auto xuid = h.memory.Read<std::uint64_t>(buf_va + 0x00U);
    CHECK(xuid != 0ULL);
    CHECK(h.memory.Read<std::uint32_t>(buf_va + 0x184U) == storage_device_id_hdd);

    std::string gamertag;
    for (std::uint32_t i = 0U; i < 16U; ++i) {
      const auto ch = h.memory.Read<std::uint16_t>(buf_va + 0x10U + (i * 2U));
      if (ch == 0U) {
        break;
      }
      gamertag.push_back(static_cast<char>(ch & 0x7FU));
    }
    CHECK_FALSE(gamertag.empty());

    // Subsequent calls MUST return ERROR_NO_MORE_FILES (0x12) so callers exit their loop cleanly.
    CHECK(call_xam(ord_profile_enumerate, enum_handle, 0U, buf_va, 0U) == x_error_no_more_files);
    CHECK(call_xam(ord_profile_enumerate, enum_handle, 0U, buf_va, 0U) == x_error_no_more_files);

    // Close enumerator handle via NtClose and confirm zero leaked handles.
    auto close_ctx = h.MakeContext();
    close_ctx.r[3] = enum_handle;
    REQUIRE(static_cast<std::uint32_t>(h.CallByOrdinal("xboxkrnl.exe", ord_nt_close, close_ctx)) ==
            x_status_success);
    CHECK(h.ks.object_table().ActiveHandleCount() == 0U);
  }

  SECTION("Overlapped profile enumeration completes with ERROR_NO_MORE_FILES extended error") {
    const std::uint32_t handle_out_va = h.scratch_base + 0x100U;
    const std::uint32_t buf_va = h.scratch_base + 0x200U;
    const std::uint32_t ov_va = h.scratch_base + 0x500U;
    h.memory.ZeroGuest(handle_out_va, 4U);
    h.memory.ZeroGuest(buf_va, profile_info_size);
    h.memory.ZeroGuest(ov_va, sizeof(GuestXamOverlapped));

    // Overlapped enumeration on default device returns 1 profile, then ERROR_NO_MORE_FILES.
    REQUIRE(call_xam(ord_profile_create_enum, storage_device_id_hdd, handle_out_va) ==
            x_error_success);
    const auto hdd_handle = h.memory.Read<std::uint32_t>(handle_out_va);
    REQUIRE(hdd_handle != x_invalid_handle_value);

    REQUIRE(call_xam(ord_profile_enumerate, hdd_handle, 0U, buf_va, ov_va) == x_error_io_pending);
    GuestXamOverlapped ov{};
    h.memory.CopyFromGuest(&ov, ov_va, sizeof(ov));
    CHECK(ov.result.Value() == x_error_success);
    CHECK(ov.length.Value() == 1U);
    CHECK(ov.extended_error.Value() == x_error_success);
    CHECK(h.memory.Read<std::uint64_t>(buf_va) != 0ULL);

    REQUIRE(call_xam(ord_profile_enumerate, hdd_handle, 0U, buf_va, ov_va) == x_error_io_pending);
    h.memory.CopyFromGuest(&ov, ov_va, sizeof(ov));
    CHECK(ov.result.Value() == x_error_no_more_files);
    CHECK(ov.length.Value() == 0U);
    CHECK(ov.extended_error.Value() == 0x80070012U);

    auto close_ctx = h.MakeContext();
    close_ctx.r[3] = hdd_handle;
    REQUIRE(static_cast<std::uint32_t>(h.CallByOrdinal("xboxkrnl.exe", ord_nt_close, close_ctx)) ==
            x_status_success);

    // Non-HDD storage device has zero profiles -> immediate ERROR_NO_MORE_FILES via overlapped.
    REQUIRE(call_xam(ord_profile_create_enum, 0x00000099U, handle_out_va) == x_error_success);
    const auto empty_handle = h.memory.Read<std::uint32_t>(handle_out_va);
    REQUIRE(empty_handle != x_invalid_handle_value);

    REQUIRE(call_xam(ord_profile_enumerate, empty_handle, 0U, buf_va, ov_va) == x_error_io_pending);
    h.memory.CopyFromGuest(&ov, ov_va, sizeof(ov));
    CHECK(ov.result.Value() == x_error_no_more_files);
    CHECK(ov.length.Value() == 0U);
    CHECK(ov.extended_error.Value() == 0x80070012U);

    // Invalid handle returns ERROR_INVALID_HANDLE synchronously.
    CHECK(call_xam(ord_profile_enumerate, 0xDEADBEEFU, 0U, buf_va, 0U) == x_error_invalid_handle);

    close_ctx = h.MakeContext();
    close_ctx.r[3] = empty_handle;
    REQUIRE(static_cast<std::uint32_t>(h.CallByOrdinal("xboxkrnl.exe", ord_nt_close, close_ctx)) ==
            x_status_success);
    CHECK(h.ks.object_table().ActiveHandleCount() == 0U);
  }

  SECTION("XamXlfsInitializeUploadQueue returns S_OK and safely zeroes optional output handle") {
    const std::uint32_t params_va = h.scratch_base + 0x600U;
    const std::uint32_t out_handle_va = h.scratch_base + 0x620U;
    h.memory.Write<std::uint32_t>(params_va, 8U);
    h.memory.Write<std::uint32_t>(out_handle_va, 0xFFFFFFFFU);

    CHECK(call_xam(ord_xlfs_init_upload, params_va, out_handle_va) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(out_handle_va) == 0U);

    // Null output pointer is also accepted cleanly.
    CHECK(call_xam(ord_xlfs_init_upload, params_va, 0U) == x_error_success);
    CHECK(h.ks.object_table().ActiveHandleCount() == 0U);
  }
}

TEST_CASE("Sprint 15: XamCacheOpenFile (@692), XamCacheCloseFile (@693), XamCacheReset (@695)",
          "[kernel][xam][sprint15]") {
  XamTestHarness h;
  h.Init();
  constexpr std::uint16_t ord_cache_open = 0x02B4U;   // @692
  constexpr std::uint16_t ord_cache_close = 0x02B5U;  // @693
  constexpr std::uint16_t ord_cache_reset = 0x02B7U;  // @695

  auto call_xam = [&](std::uint16_t ord, std::uint32_t r3, std::uint32_t r4 = 0U) -> std::uint32_t {
    auto ctx = h.MakeContext();
    ctx.r[3] = r3;
    ctx.r[4] = r4;
    return static_cast<std::uint32_t>(h.CallByOrdinal("xam.xex", ord, ctx));
  };

  // Verify all 3 ordinals are registered as implemented HLE exports on xam.xex.
  for (const std::uint16_t ord : {ord_cache_open, ord_cache_close, ord_cache_reset}) {
    const ExportEntry* entry = h.ks.export_resolver().FindExport("xam.xex", ord);
    REQUIRE(entry != nullptr);
    CHECK(entry->implemented);
  }

  SECTION("Retail 0x248-byte context pin -> XamCacheReset -> close lifecycle leaves 0 leaks") {
    constexpr std::uint32_t k_type_a = 0x18U;
    constexpr std::uint32_t k_type_b = 0x19U;
    const std::uint32_t entry0_va = h.scratch_base + 0x100U;
    const std::uint32_t entry1_va =
        entry0_va + static_cast<std::uint32_t>(xam_cache_file_context_bytes);
    const std::uint32_t entry2_va =
        entry1_va + static_cast<std::uint32_t>(xam_cache_file_context_bytes);
    h.memory.ZeroGuest(entry0_va, xam_cache_file_context_bytes * 3U);

    // Populate 3 retail 0x248-byte cache entry contexts: (+0x04 = file_type, +0x10 = uint64 key).
    h.memory.Write<std::uint32_t>(entry0_va + 0x04U, k_type_a);
    h.memory.Write<std::uint64_t>(entry0_va + 0x10U, 0x00000001000000A1ULL);
    h.memory.Write<std::uint32_t>(entry1_va + 0x04U, k_type_a);
    h.memory.Write<std::uint64_t>(entry1_va + 0x10U, 0x00000001000000B2ULL);
    h.memory.Write<std::uint32_t>(entry2_va + 0x04U, k_type_b);
    h.memory.Write<std::uint64_t>(entry2_va + 0x10U, 0x00000002000000C3ULL);

    REQUIRE(call_xam(ord_cache_open, entry0_va) == x_error_success);
    REQUIRE(call_xam(ord_cache_open, entry1_va) == x_error_success);
    REQUIRE(call_xam(ord_cache_open, entry2_va) == x_error_success);

    const auto h0 = h.memory.Read<std::uint32_t>(entry0_va);
    const auto h1 = h.memory.Read<std::uint32_t>(entry1_va);
    const auto h2 = h.memory.Read<std::uint32_t>(entry2_va);
    CHECK(h0 != 0U);
    CHECK(h1 != 0U);
    CHECK(h2 != 0U);
    CHECK(h0 != h1);
    CHECK(h1 != h2);

    XamState& xam = GetXamState(h.ks);
    CHECK(xam.OpenCacheHandleCount() == 3U);
    CHECK(xam.CachedEntryCount(k_type_a) == 2U);
    CHECK(xam.CachedEntryCount(k_type_b) == 1U);
    CHECK(h.ks.object_table().ActiveHandleCount() == 3U);

    // Close entry1 (unpins key 0xB2 while keeping it cached until reset).
    REQUIRE(call_xam(ord_cache_close, entry1_va, 0U) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(entry1_va) == 0U);
    CHECK(xam.OpenCacheHandleCount() == 2U);
    CHECK(xam.CachedEntryCount(k_type_a) == 2U);

    // XamCacheReset(0x18) evicts unpinned entry1 while preserving pinned entry0 & type 0x19 entry2.
    REQUIRE(call_xam(ord_cache_reset, k_type_a) == x_error_success);
    CHECK(xam.cache_reset_count() == 1U);
    CHECK(xam.CachedEntryCount(k_type_a) == 1U);
    CHECK(xam.CachedEntryCount(k_type_b) == 1U);

    // Re-opening entry0 without closing first replaces the prior handle with zero ObjectTable leak.
    REQUIRE(call_xam(ord_cache_open, entry0_va) == x_error_success);
    CHECK(xam.OpenCacheHandleCount() == 2U);
    CHECK(h.ks.object_table().ActiveHandleCount() == 2U);

    // Close remaining handles (entry2 with flags=1 removes cached entry immediately; double-close
    // is idempotent).
    REQUIRE(call_xam(ord_cache_close, entry0_va, 0U) == x_error_success);
    REQUIRE(call_xam(ord_cache_close, entry0_va, 0U) == x_error_success);
    REQUIRE(call_xam(ord_cache_close, entry2_va, 1U) == x_error_success);
    CHECK(h.memory.Read<std::uint32_t>(entry0_va) == 0U);
    CHECK(h.memory.Read<std::uint32_t>(entry2_va) == 0U);
    CHECK(xam.OpenCacheHandleCount() == 0U);
    CHECK(xam.CachedEntryCount(k_type_b) == 0U);
    CHECK(h.ks.object_table().ActiveHandleCount() == 0U);
  }

  SECTION(
      "Null/unmapped entry pointers fail safely and ShutdownXam releases unclosed cache handles") {
    CHECK(call_xam(ord_cache_open, 0U) == x_error_invalid_parameter);
    CHECK(call_xam(ord_cache_close, 0U, 0U) == x_error_invalid_parameter);
    CHECK(call_xam(ord_cache_open, 0x00000100U) == x_error_invalid_parameter);
    CHECK(call_xam(ord_cache_close, 0x00000100U, 0U) == x_error_invalid_parameter);

    const std::uint32_t entry_va = h.scratch_base + 0x100U;
    h.memory.ZeroGuest(entry_va, sizeof(GuestXamCacheFileHeader));
    h.memory.Write<std::uint32_t>(entry_va + 0x04U, 0x18U);
    h.memory.Write<std::uint64_t>(entry_va + 0x10U, 0x123456789ABCDEF0ULL);
    REQUIRE(call_xam(ord_cache_open, entry_va) == x_error_success);
    REQUIRE(h.ks.object_table().ActiveHandleCount() == 1U);

    ShutdownXam(h.ks);
    CHECK(h.ks.object_table().ActiveHandleCount() == 0U);
  }
}
