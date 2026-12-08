// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/audio_system.h"
#include "xello/base/bit_ops.h"
#include "xello/base/clock.h"
#include "xello/base/cvar.h"
#include "xello/base/endian.h"
#include "xello/bridge/xello_bridge.h"
#include "xello/cpu/a64/a64_cpu_features.h"
#include "xello/cpu/aot/aot_cache_manager.h"
#include "xello/gpu/metal4/edram_rov.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/gpu/metal4/pipeline_cache.h"
#include "xello/hid/gamepad_mapping.h"
#include "xello/hid/mac_input_system.h"
#include "xello/kernel/content_manager.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xam.h"
#include "xello/kernel/xex_headers.h"
#include "xello/net/network_system.h"
#include "xello/runtime/emulator.h"
#include "xello/runtime/playtest_harness.h"
#include "xello/runtime/title_profile.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using xello::base::AlignUp;
using xello::base::StoreBigEndian;
using xello::base::StoreLittleEndian;
using namespace xello::kernel;

// Minimal big-endian PPC64 encoders for synthetic Phase 9 bridge XEX2 titles.
[[nodiscard]] constexpr std::uint32_t PpcAddi(std::uint32_t rd, std::uint32_t ra,
                                              std::int16_t simm) noexcept {
  return (14U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(simm));
}

[[nodiscard]] constexpr std::uint32_t PpcMflr(std::uint32_t rd) noexcept {
  return (31U << 26U) | ((rd & 31U) << 21U) | (8U << 16U) | (339U << 1U);
}

[[nodiscard]] constexpr std::uint32_t PpcMtlr(std::uint32_t rs) noexcept {
  return (31U << 26U) | ((rs & 31U) << 21U) | (8U << 16U) | (467U << 1U);
}

[[nodiscard]] constexpr std::uint32_t PpcB(std::uint32_t pc, std::uint32_t target) noexcept {
  return (18U << 26U) | ((target - pc) & 0x03FFFFFCU);
}

[[nodiscard]] constexpr std::uint32_t PpcBl(std::uint32_t pc, std::uint32_t target) noexcept {
  return (18U << 26U) | ((target - pc) & 0x03FFFFFCU) | 1U;
}

[[nodiscard]] constexpr std::uint32_t PpcCmpwi(std::uint32_t ra, std::int16_t simm) noexcept {
  return (11U << 26U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(simm));
}

[[nodiscard]] constexpr std::uint32_t PpcBne(std::uint32_t pc, std::uint32_t target) noexcept {
  return (16U << 26U) | (4U << 21U) | (2U << 16U) | ((target - pc) & 0xFFFCU);
}

constexpr std::uint32_t k_ppc_blr = 0x4E800020U;

constexpr std::uint32_t k_img_base = 0x82000000U;
constexpr std::uint32_t k_img_size = 0x6000U;
constexpr std::uint32_t k_main_rva = 0x1000U;
constexpr std::uint32_t k_helper_rva = 0x1200U;
constexpr std::uint32_t k_thunk_rva = 0x2000U;
constexpr std::uint32_t k_iat_rva = 0x3000U;
constexpr std::uint32_t k_main_va = k_img_base + k_main_rva;
constexpr std::uint32_t k_helper_va = k_img_base + k_helper_rva;
constexpr std::uint32_t k_vd_swap_thunk_va = k_img_base + k_thunk_rva;

constexpr std::uint32_t k_phase9_title_id = 0x584D0009U;
constexpr std::uint32_t k_phase9_media_id = 0x09090909U;
constexpr std::uint8_t k_phase9_disc_num = 2U;

class ScopedTempDir {
 public:
  explicit ScopedTempDir(std::string_view tag) {
    const auto stamp =
        static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    path_ = fs::temp_directory_path() /
            ("xello_phase9_bridge_" + std::string(tag) + "_" + std::to_string(stamp));
    fs::create_directories(path_);
  }
  ~ScopedTempDir() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }
  ScopedTempDir(const ScopedTempDir&) = delete;
  ScopedTempDir& operator=(const ScopedTempDir&) = delete;

  [[nodiscard]] const fs::path& path() const noexcept { return path_; }

 private:
  fs::path path_;
};

void WriteBinaryFile(const fs::path& path, const std::vector<std::byte>& data) {
  std::ofstream out(path, std::ios::out | std::ios::binary | std::ios::trunc);
  REQUIRE(out.is_open());
  if (!data.empty()) {
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size()));
  }
  REQUIRE(out.good());
}

void WriteTextFile(const fs::path& path, std::string_view text) {
  std::ofstream out(path, std::ios::out | std::ios::binary | std::ios::trunc);
  REQUIRE(out.is_open());
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  REQUIRE(out.good());
}

// Builds a synthetic unencrypted XEX2 image importing xboxkrnl.exe!VdSwap (0x025B).
// When `loop_forever` is true, main repeatedly invokes VdSwap with a short spin delay
// so async lifecycle tests can deterministically observe RUNNING, live frame times,
// PAUSED, RESUMED, RESET, and STOPPED states.
[[nodiscard]] std::vector<std::byte> BuildSyntheticPhase9Xex(
    bool loop_forever, std::uint32_t title_id = k_phase9_title_id) {
  std::vector<std::byte> pe(k_img_size, std::byte{0});
  auto* pe_u8 = reinterpret_cast<std::uint8_t*>(pe.data());

  StoreLittleEndian<std::uint16_t>(pe_u8 + 0x00U, 0x5A4DU);  // "MZ"
  constexpr std::uint32_t k_pe_off = 0x80U;
  StoreLittleEndian<std::uint32_t>(pe_u8 + 0x3CU, k_pe_off);
  StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_off, 0x00004550U);  // "PE\0\0"
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 4U, 0x01F2U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 6U, 4U);  // 4 sections
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 20U, 0xE0U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 22U, 0x0102U);

  const std::size_t opt_off = k_pe_off + 24U;
  StoreLittleEndian<std::uint16_t>(pe_u8 + opt_off + 0U, 0x010BU);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 16U, k_main_rva);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 28U, k_img_base);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 56U, k_img_size);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 92U, 16U);

  // Exception directory (.pdata) at RVA 0x5000 with 2 functions (16 bytes).
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 0U, 0x5000U);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 4U, 16U);

  const auto write_sec = [&](std::size_t idx, std::string_view name, std::uint32_t va,
                             std::uint32_t sz, std::uint32_t chars) {
    std::uint8_t* s = pe_u8 + opt_off + 0xE0U + (idx * 40U);
    const std::size_t copy_len = std::min<std::size_t>(name.size(), 8U);
    std::copy_n(reinterpret_cast<const std::uint8_t*>(name.data()), copy_len, s);
    StoreLittleEndian<std::uint32_t>(s + 8U, sz);
    StoreLittleEndian<std::uint32_t>(s + 12U, va);
    StoreLittleEndian<std::uint32_t>(s + 16U, sz);
    StoreLittleEndian<std::uint32_t>(s + 20U, va);
    StoreLittleEndian<std::uint32_t>(s + 36U, chars);
  };
  write_sec(0U, ".text", 0x1000U, 0x2000U, 0x60000020U);
  write_sec(1U, ".rdata", 0x3000U, 0x1000U, 0x40000040U);
  write_sec(2U, ".data", 0x4000U, 0x1000U, 0xC0000040U);
  write_sec(3U, ".pdata", 0x5000U, 0x1000U, 0x40000040U);

  // Helper function at k_helper_va: small spin loop so VdSwap calls are spaced in time.
  std::vector<std::uint32_t> helper_words;
  helper_words.push_back(PpcAddi(9U, 0U, 1000));
  const std::uint32_t spin_pc = k_helper_va + static_cast<std::uint32_t>(helper_words.size() * 4U);
  helper_words.push_back(PpcAddi(9U, 9U, -1));
  helper_words.push_back(PpcCmpwi(9U, 0));
  helper_words.push_back(
      PpcBne(k_helper_va + static_cast<std::uint32_t>(helper_words.size() * 4U), spin_pc));
  helper_words.push_back(k_ppc_blr);
  for (std::size_t i = 0U; i < helper_words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(pe_u8 + k_helper_rva + (i * 4U), helper_words[i]);
  }

  // Main function at k_main_va.
  std::vector<std::uint32_t> main_words;
  const auto cur_pc = [&]() {
    return k_main_va + static_cast<std::uint32_t>(main_words.size() * 4U);
  };
  main_words.push_back(PpcMflr(20U));
  const std::uint32_t loop_pc = cur_pc();
  // Call VdSwap(0, 0, 0, 0, 0, 0, 0, 0).
  main_words.push_back(PpcAddi(3U, 0U, 0));
  main_words.push_back(PpcAddi(4U, 0U, 0));
  main_words.push_back(PpcAddi(5U, 0U, 0));
  main_words.push_back(PpcAddi(6U, 0U, 0));
  main_words.push_back(PpcBl(cur_pc(), k_vd_swap_thunk_va));
  main_words.push_back(PpcBl(cur_pc(), k_helper_va));
  if (loop_forever) {
    main_words.push_back(PpcB(cur_pc(), loop_pc));
  } else {
    main_words.push_back(PpcAddi(3U, 0U, 0));
    main_words.push_back(PpcMtlr(20U));
    main_words.push_back(k_ppc_blr);
  }
  for (std::size_t i = 0U; i < main_words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(pe_u8 + k_main_rva + (i * 4U), main_words[i]);
  }

  // .pdata entries for main and helper.
  const auto write_pdata = [&](std::size_t idx, std::uint32_t va, std::uint32_t insn_count) {
    std::uint8_t* p = pe_u8 + 0x5000U + (idx * 8U);
    StoreBigEndian<std::uint32_t>(p + 0U, va);
    StoreBigEndian<std::uint32_t>(p + 4U, 1U | ((insn_count & 0x3FFFFFU) << 8U) | (1U << 30U));
  };
  write_pdata(0U, k_main_va, static_cast<std::uint32_t>(main_words.size()));
  write_pdata(1U, k_helper_va, static_cast<std::uint32_t>(helper_words.size()));

  // Import slot for xboxkrnl.exe ordinal 0x025B (VdSwap).
  constexpr std::uint32_t k_iat_va = k_img_base + k_iat_rva;
  constexpr std::uint16_t k_vd_swap_ord = 0x025BU;
  StoreBigEndian<std::uint32_t>(pe_u8 + k_iat_rva, (0x00U << 24U) | k_vd_swap_ord);
  StoreBigEndian<std::uint32_t>(pe_u8 + k_thunk_rva, (0x01U << 24U) | k_vd_swap_ord);

  // Assemble XEX2 headers.
  std::vector<std::byte> hdr;
  const auto append_zeros = [&](std::size_t n) -> std::size_t {
    const std::size_t off = hdr.size();
    hdr.resize(off + n, std::byte{0});
    return off;
  };
  const auto align_hdr = [&](std::size_t align) {
    hdr.resize(AlignUp<std::size_t>(hdr.size(), align), std::byte{0});
  };

  constexpr std::uint32_t k_opt_count = 7U;
  (void)append_zeros(sizeof(Xex2RawHeader) + (k_opt_count * sizeof(Xex2RawOptHeader)));
  std::vector<Xex2OptHeader> opts;
  const auto add_opt = [&](Xex2OptHeaderKey key, std::uint32_t val) {
    opts.push_back(Xex2OptHeader{.key = static_cast<std::uint32_t>(key), .value = val});
  };

  align_hdr(4U);
  const auto fmt_off = static_cast<std::uint32_t>(append_zeros(8U));
  StoreBigEndian<std::uint32_t>(hdr.data() + fmt_off + 0U, 8U);
  StoreBigEndian<std::uint16_t>(hdr.data() + fmt_off + 4U, 0U);
  StoreBigEndian<std::uint16_t>(hdr.data() + fmt_off + 6U, 0U);
  add_opt(Xex2OptHeaderKey::kBaseFileFormat, fmt_off);

  add_opt(Xex2OptHeaderKey::kEntryPoint, k_main_va);
  add_opt(Xex2OptHeaderKey::kImageBaseAddress, k_img_base);
  add_opt(Xex2OptHeaderKey::kDefaultStackSize, 0x10000U);

  align_hdr(4U);
  const auto exec_off = static_cast<std::uint32_t>(append_zeros(sizeof(Xex2RawExecutionInfo)));
  auto* exec_raw = reinterpret_cast<Xex2RawExecutionInfo*>(hdr.data() + exec_off);
  exec_raw->media_id = k_phase9_media_id;
  exec_raw->title_id = title_id;
  exec_raw->disc_number = k_phase9_disc_num;
  exec_raw->disc_count = 2U;
  add_opt(Xex2OptHeaderKey::kExecutionInfo, exec_off);

  align_hdr(4U);
  const auto pe_name_off = static_cast<std::uint32_t>(hdr.size());
  constexpr std::string_view pe_name = "phase9_test.exe";
  const auto pe_name_sz =
      AlignUp<std::uint32_t>(static_cast<std::uint32_t>(4U + pe_name.size() + 1U), 4U);
  (void)append_zeros(pe_name_sz);
  StoreBigEndian<std::uint32_t>(hdr.data() + pe_name_off, pe_name_sz);
  std::memcpy(hdr.data() + pe_name_off + 4U, pe_name.data(), pe_name.size());
  add_opt(Xex2OptHeaderKey::kOriginalPeName, pe_name_off);

  align_hdr(4U);
  const auto imp_off = static_cast<std::uint32_t>(hdr.size());
  constexpr std::string_view k_lib_name = "xboxkrnl.exe";
  const auto str_tbl_sz = AlignUp<std::size_t>(k_lib_name.size() + 1U, 4U);
  const std::uint32_t ver_raw = (2U << 28U) | (17559U << 8U);
  const std::uint32_t entry_sz = 0x28U + (2U * 4U);
  const std::uint32_t imp_total = 12U + static_cast<std::uint32_t>(str_tbl_sz) + entry_sz;
  (void)append_zeros(imp_total);
  StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 0U, imp_total);
  StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 4U, static_cast<std::uint32_t>(str_tbl_sz));
  StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 8U, 1U);
  std::memcpy(hdr.data() + imp_off + 12U, k_lib_name.data(), k_lib_name.size() + 1U);
  const std::size_t lib_off = imp_off + 12U + str_tbl_sz;
  StoreBigEndian<std::uint32_t>(hdr.data() + lib_off + 0x00U, entry_sz);
  StoreBigEndian<std::uint32_t>(hdr.data() + lib_off + 0x18U, 0U);
  StoreBigEndian<std::uint32_t>(hdr.data() + lib_off + 0x1CU, ver_raw);
  StoreBigEndian<std::uint32_t>(hdr.data() + lib_off + 0x20U, ver_raw);
  StoreBigEndian<std::uint16_t>(hdr.data() + lib_off + 0x24U, 0U);
  StoreBigEndian<std::uint16_t>(hdr.data() + lib_off + 0x26U, 2U);
  StoreBigEndian<std::uint32_t>(hdr.data() + lib_off + 0x28U, k_iat_va);
  StoreBigEndian<std::uint32_t>(hdr.data() + lib_off + 0x2CU, k_vd_swap_thunk_va);
  add_opt(Xex2OptHeaderKey::kImportLibraries, imp_off);

  align_hdr(16U);
  const auto sec_off = static_cast<std::uint32_t>(append_zeros(sizeof(Xex2RawSecurityInfo)));
  auto* sec_raw = reinterpret_cast<Xex2RawSecurityInfo*>(hdr.data() + sec_off);
  sec_raw->header_size = static_cast<std::uint32_t>(sizeof(Xex2RawSecurityInfo));
  sec_raw->image_size = k_img_size;
  sec_raw->load_address = k_img_base;
  sec_raw->import_table_count = 1U;

  align_hdr(16U);
  const auto pe_data_off = static_cast<std::uint32_t>(hdr.size());

  auto* xex_raw = reinterpret_cast<Xex2RawHeader*>(hdr.data());
  xex_raw->magic = kXex2Magic;
  xex_raw->module_flags = static_cast<std::uint32_t>(Xex2ModuleFlags::kTitle);
  xex_raw->pe_data_offset = pe_data_off;
  xex_raw->security_offset = sec_off;
  xex_raw->header_count = static_cast<std::uint32_t>(opts.size());

  auto* raw_opts = reinterpret_cast<Xex2RawOptHeader*>(hdr.data() + sizeof(Xex2RawHeader));
  for (std::size_t i = 0U; i < opts.size(); ++i) {
    raw_opts[i].key = opts[i].key;
    raw_opts[i].value = opts[i].value;
  }

  std::vector<std::byte> xex;
  xex.reserve(hdr.size() + pe.size());
  xex.insert(xex.end(), hdr.begin(), hdr.end());
  xex.insert(xex.end(), pe.begin(), pe.end());
  return xex;
}

struct RecordedStates {
  std::mutex mutex;
  std::vector<XelloSessionState> states;
};

void StateCallbackRecorder(XelloSessionState new_state, void* user_data) {
  auto* rec = static_cast<RecordedStates*>(user_data);
  if (rec != nullptr) {
    std::scoped_lock lock(rec->mutex);
    rec->states.push_back(new_state);
  }
}

void DummyGuideCallback(uint32_t /*user_index*/, uint8_t /*pressed*/, void* /*user_data*/) {}

[[nodiscard]] bool WaitForState(const XelloEngine* engine, XelloSessionState target,
                                std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (xello_engine_get_session_state(engine) == target) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return xello_engine_get_session_state(engine) == target;
}

}  // namespace

TEST_CASE("Phase 9 Bridge: Null/invalid argument guards across all C99 APIs",
          "[runtime][bridge][phase9]") {
  CHECK(xello_version_string() != nullptr);
  CHECK(xello_build_config_string() != nullptr);
  CHECK(xello_module_count() >= 15U);

  CHECK(xello_query_host_telemetry(nullptr) != 0);
  XelloHostTelemetry host{};
  REQUIRE(xello_query_host_telemetry(&host) == 0);
  CHECK(host.page_size_bytes == 16384U);
  xello_engine_destroy(nullptr);

  // Phase 6/8 bridge null guards
  XelloAudioTelemetry audio_t{};
  XelloInputTelemetry input_t{};
  XelloControllerInfo ctrl_info{};
  char err_buf[64]{};
  CHECK(xello_engine_get_audio_telemetry(nullptr, &audio_t) != 0);
  CHECK(xello_engine_get_input_telemetry(nullptr, &input_t) != 0);
  CHECK(xello_engine_get_controller_info(nullptr, 0U, &ctrl_info) != 0);
  CHECK(xello_engine_set_audio_muted(nullptr, 1U) != 0);
  CHECK(xello_engine_set_audio_force_stereo(nullptr, 1U) != 0);
  CHECK(xello_engine_query_guide_button_action(nullptr) == XELLO_GUIDE_BUTTON_ACTION_UNKNOWN);
  CHECK(xello_engine_open_guide_button_settings(nullptr, err_buf, sizeof(err_buf)) != 0);
  CHECK(std::strlen(err_buf) > 0U);
  CHECK(xello_engine_set_keyboard_key(nullptr, 0U, 1U) != 0);
  CHECK(xello_engine_set_guide_button_callback(nullptr, nullptr, nullptr) != 0);

  // Phase 9 bridge null & empty guards
  XelloGameMetadata meta{};
  XelloRuntimeSnapshot snap{};
  double ring[8]{};
  uint32_t written = 99U;
  char toml_buf[64]{};

  CHECK(xello_inspect_game_package("/nonexistent/path.iso", nullptr, nullptr) != 0);
  CHECK(xello_inspect_game_package(nullptr, nullptr, &meta) != 0);
  CHECK(xello_inspect_game_package("", nullptr, &meta) != 0);
  CHECK(xello_inspect_game_package("/nonexistent/does_not_exist.iso", nullptr, &meta) != 0);
  CHECK(meta.valid == 0U);

  CHECK(xello_engine_launch_title_async(nullptr, "/tmp/x.xex", nullptr, nullptr) != 0);
  CHECK(xello_engine_pause(nullptr) != 0);
  CHECK(xello_engine_resume(nullptr) != 0);
  CHECK(xello_engine_reset(nullptr) != 0);
  CHECK(xello_engine_stop(nullptr) != 0);
  CHECK(xello_engine_get_session_state(nullptr) == XELLO_SESSION_IDLE);
  CHECK(xello_engine_get_runtime_snapshot(nullptr, &snap) != 0);
  CHECK(xello_engine_set_state_change_callback(nullptr, nullptr, nullptr) != 0);
  CHECK(xello_engine_set_edram_mode(nullptr, XELLO_EDRAM_MODE_AUTO) != 0);
  CHECK(xello_engine_get_edram_mode(nullptr) == XELLO_EDRAM_MODE_AUTO);
  CHECK(xello_engine_read_profile_toml(nullptr, 0x12345678U, toml_buf, sizeof(toml_buf)) != 0);
  CHECK(xello_engine_read_profile_toml("", 0x12345678U, toml_buf, sizeof(toml_buf)) != 0);
  CHECK(xello_engine_read_profile_toml("/tmp", 0U, toml_buf, sizeof(toml_buf)) != 0);
  CHECK(xello_engine_read_profile_toml("/tmp", 0x12345678U, nullptr, sizeof(toml_buf)) != 0);
  CHECK(xello_engine_read_profile_toml("/tmp", 0x12345678U, toml_buf, 0U) != 0);
  CHECK(xello_engine_write_profile_toml(nullptr, 0x12345678U, "title_name = \"x\"\n") != 0);
  CHECK(xello_engine_write_profile_toml("", 0x12345678U, "title_name = \"x\"\n") != 0);
  CHECK(xello_engine_write_profile_toml("/tmp", 0U, "title_name = \"x\"\n") != 0);
  CHECK(xello_engine_write_profile_toml("/tmp", 0x12345678U, nullptr) != 0);
  CHECK(xello_engine_copy_frame_times(nullptr, ring, 8U, &written) != 0);
  CHECK(xello_engine_clear_caches(nullptr, 1U, 1U) != 0);

  XelloEngine* engine = xello_engine_create();
  REQUIRE(engine != nullptr);

  CHECK(xello_engine_get_audio_telemetry(engine, nullptr) != 0);
  CHECK(xello_engine_get_input_telemetry(engine, nullptr) != 0);
  CHECK(xello_engine_get_controller_info(engine, 99U, &ctrl_info) != 0);
  CHECK(xello_engine_get_controller_info(engine, 0U, nullptr) != 0);
  REQUIRE(xello_engine_get_audio_telemetry(engine, &audio_t) == 0);
  REQUIRE(xello_engine_get_input_telemetry(engine, &input_t) == 0);
  REQUIRE(xello_engine_get_controller_info(engine, 0U, &ctrl_info) == 0);
  (void)xello_engine_query_guide_button_action(engine);
  REQUIRE(xello_engine_set_keyboard_key(engine, 0U, 1U) == 0);
  REQUIRE(xello_engine_set_keyboard_key(engine, 0U, 0U) == 0);
  REQUIRE(xello_engine_set_guide_button_callback(engine, &DummyGuideCallback, nullptr) == 0);
  REQUIRE(xello_engine_set_guide_button_callback(engine, nullptr, nullptr) == 0);

  CHECK(xello_engine_launch_title_async(engine, nullptr, nullptr, nullptr) != 0);
  CHECK(xello_engine_launch_title_async(engine, "", nullptr, nullptr) != 0);
  CHECK(xello_engine_launch_title_async(engine, "/nonexistent/phase9.xex", nullptr, nullptr) != 0);
  CHECK(xello_engine_pause(engine) != 0);
  CHECK(xello_engine_resume(engine) != 0);
  CHECK(xello_engine_reset(engine) != 0);
  CHECK(xello_engine_stop(engine) == 0);
  CHECK(xello_engine_get_runtime_snapshot(engine, nullptr) != 0);
  CHECK(xello_engine_set_edram_mode(engine, static_cast<XelloEdramMode>(77)) != 0);
  CHECK(xello_engine_copy_frame_times(engine, nullptr, 8U, &written) != 0);
  CHECK(xello_engine_copy_frame_times(engine, ring, 8U, nullptr) != 0);
  REQUIRE(xello_engine_copy_frame_times(engine, ring, 0U, &written) == 0);
  CHECK(written == 0U);
  REQUIRE(xello_engine_copy_frame_times(engine, ring, 8U, &written) == 0);
  CHECK(written == 0U);
  REQUIRE(xello_engine_clear_caches(engine, 0U, 0U) == 0);

  REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
  CHECK(snap.state == XELLO_SESSION_IDLE);
  CHECK(snap.resident_memory_bytes > 0ULL);

  xello_engine_destroy(engine);
}

TEST_CASE("Phase 9 Bridge: Read-only xello_inspect_game_package (XEX2, dir, profiles, concurrent)",
          "[runtime][bridge][phase9]") {
  ScopedTempDir tmp("inspect");
  const std::vector<std::byte> xex_bytes = BuildSyntheticPhase9Xex(/*loop_forever=*/false);

  const fs::path direct_xex = tmp.path() / "SyntheticTitle.xex";
  WriteBinaryFile(direct_xex, xex_bytes);

  const fs::path dir_default = tmp.path() / "DefaultDirGame";
  fs::create_directories(dir_default);
  WriteBinaryFile(dir_default / "default.xex", xex_bytes);

  const fs::path dir_custom = tmp.path() / "CustomXexDirGame";
  fs::create_directories(dir_custom);
  WriteBinaryFile(dir_custom / "launch_me.xex", xex_bytes);

  const fs::path empty_dir = tmp.path() / "EmptyDir";
  fs::create_directories(empty_dir);

  const fs::path corrupt_xex = tmp.path() / "corrupt.xex";
  WriteTextFile(corrupt_xex, "NOT_A_VALID_XEX2_PAYLOAD");

  const fs::path bad_container = tmp.path() / "random.bin";
  WriteTextFile(bad_container, "RANDOM_NON_CONTAINER_BYTES");

  const fs::path profiles_dir = tmp.path() / "profiles";
  fs::create_directories(profiles_dir);
  WriteTextFile(profiles_dir / "584D0009.toml", R"(
title_name = "Phase 9 Synthetic Halo"
title_id = "584D0009"

[engine]
family = "XelloTestEngine"

[cvars.gpu]
edram_mode = "tier_b"
)");

  // 1. Direct .xex without profile directory.
  XelloGameMetadata meta{};
  REQUIRE(xello_inspect_game_package(direct_xex.c_str(), nullptr, &meta) == 0);
  CHECK(meta.valid == 1U);
  CHECK(meta.has_profile == 0U);
  CHECK(meta.title_id == k_phase9_title_id);
  CHECK(meta.media_id == k_phase9_media_id);
  CHECK(meta.pdata_function_count == 2U);
  CHECK(meta.disc_number == k_phase9_disc_num);
  CHECK(meta.file_size_bytes == xex_bytes.size());
  CHECK(std::string_view(meta.package_format) == "xex2");
  CHECK(std::string_view(meta.title_name) == "SyntheticTitle");
  CHECK(std::string_view(meta.engine_family).empty());
  CHECK(std::string_view(meta.default_edram_mode) == "auto");

  // 2. Direct .xex with profile enrichment.
  REQUIRE(xello_inspect_game_package(direct_xex.c_str(), profiles_dir.c_str(), &meta) == 0);
  CHECK(meta.valid == 1U);
  CHECK(meta.has_profile == 1U);
  CHECK(std::string_view(meta.title_name) == "Phase 9 Synthetic Halo");
  CHECK(std::string_view(meta.engine_family) == "XelloTestEngine");
  CHECK(std::string_view(meta.default_edram_mode) == "tier_b");

  // 3. Host directories containing default.xex and non-default .xex.
  REQUIRE(xello_inspect_game_package(dir_default.c_str(), profiles_dir.c_str(), &meta) == 0);
  CHECK(meta.valid == 1U);
  CHECK(meta.title_id == k_phase9_title_id);
  CHECK(meta.file_size_bytes >= xex_bytes.size());
  CHECK(std::string_view(meta.package_format).size() > 0U);

  REQUIRE(xello_inspect_game_package(dir_custom.c_str(), nullptr, &meta) == 0);
  CHECK(meta.valid == 1U);
  CHECK(meta.title_id == k_phase9_title_id);
  CHECK(std::string_view(meta.title_name) == "CustomXexDirGame");

  // 4. Negative package inspection cases.
  CHECK(xello_inspect_game_package(empty_dir.c_str(), nullptr, &meta) != 0);
  CHECK(meta.valid == 0U);
  CHECK(xello_inspect_game_package(corrupt_xex.c_str(), nullptr, &meta) != 0);
  CHECK(meta.valid == 0U);
  CHECK(xello_inspect_game_package(bad_container.c_str(), nullptr, &meta) != 0);
  CHECK(meta.valid == 0U);

  // 5. Concurrent multi-threaded inspection safety (mirrors Swift @concurrent Library scanner).
  std::atomic<std::uint32_t> ok_count{0U};
  std::vector<std::thread> workers;
  workers.reserve(6U);
  for (int i = 0; i < 6; ++i) {
    workers.emplace_back([&, i]() {
      XelloGameMetadata local_meta{};
      const fs::path& target = (i % 2 == 0) ? direct_xex : dir_default;
      if (xello_inspect_game_package(target.c_str(), profiles_dir.c_str(), &local_meta) == 0 &&
          local_meta.valid == 1U && local_meta.title_id == k_phase9_title_id &&
          local_meta.has_profile == 1U &&
          std::string_view(local_meta.engine_family) == "XelloTestEngine") {
        ok_count.fetch_add(1U, std::memory_order_relaxed);
      }
    });
  }
  for (auto& w : workers) {
    w.join();
  }
  CHECK(ok_count.load() == 6U);
}

TEST_CASE("Phase 9 Bridge: Async launch -> pause -> resume -> reset -> stop + callbacks & frames",
          "[runtime][bridge][phase9]") {
  ScopedTempDir tmp("lifecycle");
  const fs::path loop_xex = tmp.path() / "loop_swap.xex";
  const fs::path quick_xex = tmp.path() / "quick_exit.xex";
  const fs::path corrupt_xex = tmp.path() / "corrupt_launch.xex";
  const fs::path profiles_dir = tmp.path() / "profiles";
  fs::create_directories(profiles_dir);

  WriteBinaryFile(loop_xex, BuildSyntheticPhase9Xex(/*loop_forever=*/true));
  WriteBinaryFile(quick_xex, BuildSyntheticPhase9Xex(/*loop_forever=*/false));
  WriteTextFile(corrupt_xex, "CORRUPT_XEX2_BYTES");
  WriteTextFile(profiles_dir / "584D0009.toml", R"(
title_name = "Phase 9 Live Title"
title_id = "584D0009"
)");

  XelloEngine* engine = xello_engine_create();
  REQUIRE(engine != nullptr);

  RecordedStates rec;
  REQUIRE(xello_engine_set_state_change_callback(engine, &StateCallbackRecorder, &rec) == 0);
  REQUIRE(xello_engine_set_guide_button_callback(engine, &DummyGuideCallback, nullptr) == 0);
  REQUIRE(xello_engine_set_audio_muted(engine, 1U) == 0);
  REQUIRE(xello_engine_set_audio_force_stereo(engine, 1U) == 0);
  REQUIRE(xello_engine_set_upscaler_mode(engine, XELLO_UPSCALER_MODE_SPATIAL) == 0);
  REQUIRE(xello_engine_set_frame_interpolation(engine, 0U) == 0);
  REQUIRE(xello_engine_set_hdr_edr(engine, 1U) == 0);
  REQUIRE(xello_engine_set_target_fps(engine, 120U) == 0);

  // 1. Launch long-running VdSwap title asynchronously.
  REQUIRE(xello_engine_launch_title_async(engine, loop_xex.c_str(), profiles_dir.c_str(),
                                          nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));

  // Poll runtime snapshot until at least 2 swaps are observed so frame-time ring is populated.
  XelloRuntimeSnapshot snap{};
  const auto swap_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(3000);
  while (std::chrono::steady_clock::now() < swap_deadline) {
    REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
    if (snap.frame_count >= 2ULL && snap.frame_time_ms > 0.0) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  CHECK(snap.state == XELLO_SESSION_RUNNING);
  CHECK(snap.active_title_id == k_phase9_title_id);
  CHECK(snap.active_media_id == k_phase9_media_id);
  CHECK(std::string_view(snap.active_title_name) == "Phase 9 Live Title");
  CHECK(snap.resident_memory_bytes > 0ULL);
  CHECK(snap.frame_count >= 1ULL);
  CHECK(snap.hle_calls_total >= 1ULL);
  CHECK(snap.fps > 0.0);
  CHECK(snap.frame_time_ms > 0.0);

  // Zero-alloc copy of frame times into fixed buffer (matching Swift InlineArray / Span).
  std::array<double, 120U> ring{};
  uint32_t written = 0U;
  REQUIRE(xello_engine_copy_frame_times(engine, ring.data(), 120U, &written) == 0);
  REQUIRE(written >= 1U);
  for (uint32_t i = 0U; i < written; ++i) {
    CHECK(ring[i] > 0.0);
  }
  double single_sample = 0.0;
  uint32_t single_written = 0U;
  REQUIRE(xello_engine_copy_frame_times(engine, &single_sample, 1U, &single_written) == 0);
  CHECK(single_written == 1U);
  CHECK(single_sample > 0.0);

  // 2. Pause -> idempotent pause -> snapshot/audio-mute while paused -> Resume -> idempotent
  // resume.
  REQUIRE(xello_engine_pause(engine) == 0);
  CHECK(xello_engine_get_session_state(engine) == XELLO_SESSION_PAUSED);
  CHECK(xello_engine_pause(engine) == 0);
  REQUIRE(xello_engine_set_audio_muted(engine, 0U) == 0);
  REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
  CHECK(snap.state == XELLO_SESSION_PAUSED);

  REQUIRE(xello_engine_resume(engine) == 0);
  CHECK(xello_engine_get_session_state(engine) == XELLO_SESSION_RUNNING);
  CHECK(xello_engine_resume(engine) == 0);

  // 3. Reset restarts the active title cleanly.
  REQUIRE(xello_engine_reset(engine) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));

  // 4. Stop returns cleanly to IDLE.
  REQUIRE(xello_engine_stop(engine) == 0);
  CHECK(xello_engine_get_session_state(engine) == XELLO_SESSION_IDLE);

  // Verify expected state transitions fired through the @c callback.
  {
    std::scoped_lock lock(rec.mutex);
    const auto has_state = [&](XelloSessionState s) {
      return std::ranges::find(rec.states, s) != rec.states.end();
    };
    CHECK(has_state(XELLO_SESSION_LOADING));
    CHECK(has_state(XELLO_SESSION_RUNNING));
    CHECK(has_state(XELLO_SESSION_PAUSED));
    CHECK(has_state(XELLO_SESSION_STOPPING));
    CHECK(has_state(XELLO_SESSION_IDLE));
  }

  // 5. Natural completion of a quick-exiting title: LOADING -> RUNNING -> IDLE.
  REQUIRE(xello_engine_launch_title_async(engine, quick_xex.c_str(), profiles_dir.c_str(),
                                          nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_IDLE, std::chrono::milliseconds(5000)));
  REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
  CHECK(snap.state == XELLO_SESSION_IDLE);
  CHECK(std::string_view(snap.last_error).empty());

  // 6. Corrupt XEX2, empty dir, and invalid container all transition LOADING -> FAULTED.
  REQUIRE(xello_engine_launch_title_async(engine, corrupt_xex.c_str(), nullptr, nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_FAULTED, std::chrono::milliseconds(5000)));
  REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
  CHECK(snap.state == XELLO_SESSION_FAULTED);
  CHECK(std::string_view(snap.last_error).size() > 0U);

  const fs::path empty_dir = tmp.path() / "empty_launch_dir";
  fs::create_directories(empty_dir);
  REQUIRE(xello_engine_launch_title_async(engine, empty_dir.c_str(), nullptr, nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_FAULTED, std::chrono::milliseconds(5000)));
  REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
  CHECK(std::string_view(snap.last_error).find("no_primary_xex_found") != std::string_view::npos);

  const fs::path bad_bin = tmp.path() / "bad_launch.bin";
  WriteTextFile(bad_bin, "NOT_A_PACKAGE");
  REQUIRE(xello_engine_launch_title_async(engine, bad_bin.c_str(), nullptr, nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_FAULTED, std::chrono::milliseconds(5000)));
  REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
  CHECK(std::string_view(snap.last_error).find("mount_failed") != std::string_view::npos);

  // 7. Exercise guide button settings bridge call cleanly on initialized engine without
  //    popping open macOS System Settings -> Game Controllers on the host desktop.
  ::setenv("XELLO_SUPPRESS_SYSTEM_SETTINGS_UI", "1", 1);
  char guide_err[128]{};
  (void)xello_engine_open_guide_button_settings(engine, guide_err, sizeof(guide_err));
  ::unsetenv("XELLO_SUPPRESS_SYSTEM_SETTINGS_UI");

  xello_engine_destroy(engine);
  auto& reset_cvars = xello::base::CVarRegistry::Instance();
  reset_cvars.Register<bool>("apu", "mute", false).ResetToDefault();
  reset_cvars.Register<bool>("apu", "force_stereo", false).ResetToDefault();
  reset_cvars.Register<std::string>("gpu", "upscaler", std::string("spatial"), "").ResetToDefault();
  reset_cvars.Register<bool>("gpu", "frame_interpolation", false).ResetToDefault();
  reset_cvars.Register<bool>("gpu", "hdr_edr", true).ResetToDefault();
  reset_cvars.Register<std::int64_t>("gpu", "target_fps", 120).ResetToDefault();
}

TEST_CASE("Phase 9 Bridge: eDRAM mode CVar, profile TOML read/write round-trip & cache clear",
          "[runtime][bridge][phase9]") {
  ScopedTempDir tmp("config_cache");
  XelloEngine* engine = xello_engine_create();
  REQUIRE(engine != nullptr);

  // 1. eDRAM mode get/set synced with gpu.edram_mode CVar.
  REQUIRE(xello_engine_set_edram_mode(engine, XELLO_EDRAM_MODE_TIER_A) == 0);
  CHECK(xello_engine_get_edram_mode(engine) == XELLO_EDRAM_MODE_TIER_A);
  CHECK(xello::gpu::metal4::GetConfiguredEdramModeOverride() ==
        xello::gpu::metal4::EdramModeOverride::kTierA);

  REQUIRE(xello_engine_set_edram_mode(engine, XELLO_EDRAM_MODE_TIER_B) == 0);
  CHECK(xello_engine_get_edram_mode(engine) == XELLO_EDRAM_MODE_TIER_B);
  CHECK(xello::gpu::metal4::GetConfiguredEdramModeOverride() ==
        xello::gpu::metal4::EdramModeOverride::kTierB);

  REQUIRE(xello_engine_set_edram_mode(engine, XELLO_EDRAM_MODE_AUTO) == 0);
  CHECK(xello_engine_get_edram_mode(engine) == XELLO_EDRAM_MODE_AUTO);
  CHECK(xello::gpu::metal4::GetConfiguredEdramModeOverride() ==
        xello::gpu::metal4::EdramModeOverride::kAuto);

  // 2. Profile TOML write + read round-trip in isolated temp directory.
  const fs::path prof_dir = tmp.path() / "profiles_rw";
  constexpr std::uint32_t k_tid = 0x4D530919U;
  const char* k_valid_toml =
      "title_name = \"Halo 4 Custom\"\n"
      "title_id = \"4D530919\"\n\n"
      "[cvars.gpu]\n"
      "edram_mode = \"tier_b\"\n";

  // Reject malformed TOML and mismatched title_id.
  CHECK(xello_engine_write_profile_toml(prof_dir.c_str(), k_tid, "title_name = [broken") != 0);
  CHECK(xello_engine_write_profile_toml(prof_dir.c_str(), k_tid, "title_id = \"11223344\"\n") != 0);

  // Write valid TOML and read it back.
  REQUIRE(xello_engine_write_profile_toml(prof_dir.c_str(), k_tid, k_valid_toml) == 0);

  // Buffer-too-small guard must fail cleanly and still NUL-terminate.
  char tiny_buf[8]{};
  CHECK(xello_engine_read_profile_toml(prof_dir.c_str(), k_tid, tiny_buf, sizeof(tiny_buf)) != 0);
  CHECK(tiny_buf[sizeof(tiny_buf) - 1U] == '\0');

  std::array<char, 512U> read_buf{};
  REQUIRE(xello_engine_read_profile_toml(prof_dir.c_str(), k_tid, read_buf.data(),
                                         static_cast<uint32_t>(read_buf.size())) == 0);
  CHECK(std::string_view(read_buf.data()) == k_valid_toml);

  // Lowercase hex filename fallback lookup.
  WriteTextFile(prof_dir / "deadbeef.toml", "title_name = \"Lowercase\"\n");
  REQUIRE(xello_engine_read_profile_toml(prof_dir.c_str(), 0xDEADBEEFU, read_buf.data(),
                                         static_cast<uint32_t>(read_buf.size())) == 0);
  CHECK(std::string_view(read_buf.data()) == "title_name = \"Lowercase\"\n");
  CHECK(xello_engine_read_profile_toml(prof_dir.c_str(), 0x01020304U, read_buf.data(),
                                       static_cast<uint32_t>(read_buf.size())) != 0);

  // 3. Cache clear removes ONLY .xlaot / .mtl4archive files inside configured cache dirs.
  const fs::path aot_dir = tmp.path() / "aot_cache";
  const fs::path shader_dir = tmp.path() / "shader_cache";
  fs::create_directories(aot_dir);
  fs::create_directories(shader_dir);

  WriteTextFile(aot_dir / "sample.xlaot", "aot_data");
  WriteTextFile(aot_dir / "sample.xlaot.tmp.1", "aot_tmp");
  WriteTextFile(aot_dir / "keep.txt", "do_not_delete");
  WriteTextFile(shader_dir / "4D530919_apple11.mtl4archive", "shader_data");
  WriteTextFile(shader_dir / "4D530919_apple11.mtl4archive.tmp.1", "shader_tmp");
  WriteTextFile(shader_dir / "keep.txt", "do_not_delete");

  xello::cpu::aot::RegisterAotCVars();
  xello::gpu::metal4::RegisterShaderCacheCVars();
  auto& cvars = xello::base::CVarRegistry::Instance();
  const auto prev_aot_snap = cvars.Find("cpu.aot_cache_dir");
  const auto prev_shader_snap = cvars.Find("gpu.shader_cache_dir");
  (void)cvars.ClearEntryLayer("cpu.aot_cache_dir", xello::base::CVarSource::kRuntimeOverride);
  (void)cvars.ClearEntryLayer("gpu.shader_cache_dir", xello::base::CVarSource::kRuntimeOverride);
  (void)cvars.Set<std::string>("cpu.aot_cache_dir", aot_dir.string(),
                               xello::base::CVarSource::kGlobalToml);
  (void)cvars.Set<std::string>("gpu.shader_cache_dir", shader_dir.string(),
                               xello::base::CVarSource::kGlobalToml);

  REQUIRE(xello_engine_clear_caches(engine, 1U, 0U) == 0);
  CHECK_FALSE(fs::exists(aot_dir / "sample.xlaot"));
  CHECK_FALSE(fs::exists(aot_dir / "sample.xlaot.tmp.1"));
  CHECK(fs::exists(aot_dir / "keep.txt"));
  CHECK(fs::exists(shader_dir / "4D530919_apple11.mtl4archive"));

  REQUIRE(xello_engine_clear_caches(engine, 0U, 1U) == 0);
  CHECK_FALSE(fs::exists(shader_dir / "4D530919_apple11.mtl4archive"));
  CHECK_FALSE(fs::exists(shader_dir / "4D530919_apple11.mtl4archive.tmp.1"));
  CHECK(fs::exists(shader_dir / "keep.txt"));

  // Restore original cache directory CVars cleanly.
  if (prev_aot_snap.has_value() && prev_aot_snap->source != xello::base::CVarSource::kDefault) {
    (void)cvars.Set<std::string>("cpu.aot_cache_dir", std::get<std::string>(prev_aot_snap->value),
                                 prev_aot_snap->source);
  } else {
    (void)cvars.ClearEntryLayer("cpu.aot_cache_dir", xello::base::CVarSource::kGlobalToml);
  }
  if (prev_shader_snap.has_value() &&
      prev_shader_snap->source != xello::base::CVarSource::kDefault) {
    (void)cvars.Set<std::string>("gpu.shader_cache_dir",
                                 std::get<std::string>(prev_shader_snap->value),
                                 prev_shader_snap->source);
  } else {
    (void)cvars.ClearEntryLayer("gpu.shader_cache_dir", xello::base::CVarSource::kGlobalToml);
  }

  xello_engine_destroy(engine);
}

TEST_CASE("Phase 9 Bridge: 5 consecutive create/launch/pause/resume/stop/destroy cycles",
          "[runtime][bridge][phase9]") {
  ScopedTempDir tmp("five_cycles");
  const fs::path loop_xex = tmp.path() / "cycle_title.xex";
  WriteBinaryFile(loop_xex, BuildSyntheticPhase9Xex(/*loop_forever=*/true));

  for (int cycle = 0; cycle < 5; ++cycle) {
    XelloEngine* engine = xello_engine_create();
    REQUIRE(engine != nullptr);
    RecordedStates rec;
    REQUIRE(xello_engine_set_state_change_callback(engine, &StateCallbackRecorder, &rec) == 0);
    REQUIRE(xello_engine_launch_title_async(engine, loop_xex.c_str(), nullptr, nullptr) == 0);
    REQUIRE(WaitForState(engine, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));
    REQUIRE(xello_engine_pause(engine) == 0);
    CHECK(xello_engine_get_session_state(engine) == XELLO_SESSION_PAUSED);
    REQUIRE(xello_engine_resume(engine) == 0);
    CHECK(xello_engine_get_session_state(engine) == XELLO_SESSION_RUNNING);
    REQUIRE(xello_engine_stop(engine) == 0);
    CHECK(xello_engine_get_session_state(engine) == XELLO_SESSION_IDLE);
    xello_engine_destroy(engine);
  }
}

TEST_CASE("Sprint 1 Bridge: Readback mode, license mask, multi-XEX discovery & launch",
          "[runtime][bridge][sprint1]") {
  // 1. Null and invalid argument guards for Sprint 1 P0-6 & P0-10 APIs.
  XelloExecutableEntry entries[4]{};
  uint32_t count = 99U;
  CHECK(xello_engine_set_readback_mode(nullptr, XELLO_READBACK_MODE_FAST) != 0);
  CHECK(xello_engine_get_readback_mode(nullptr) == XELLO_READBACK_MODE_AUTO);
  CHECK(xello_engine_set_license_mask(nullptr, 0U) != 0);
  CHECK(xello_engine_get_license_mask(nullptr) == 0xFFFFFFFFU);
  CHECK(xello_inspect_package_executables(nullptr, entries, 4U, &count) != 0);
  CHECK(count == 0U);
  CHECK(xello_inspect_package_executables("", entries, 4U, &count) != 0);
  CHECK(xello_inspect_package_executables("/nonexistent/dir", entries, 4U, &count) != 0);
  CHECK(xello_inspect_package_executables("/tmp", nullptr, 4U, &count) != 0);
  CHECK(xello_inspect_package_executables("/tmp", entries, 4U, nullptr) != 0);
  CHECK(xello_engine_launch_executable_async(nullptr, "/tmp/x.xex", "default.xex", nullptr,
                                             nullptr) != 0);

  XelloEngine* engine = xello_engine_create();
  REQUIRE(engine != nullptr);

  // 2. P0-6: Readback mode round-trip synchronized with gpu.readback_mode CVar.
  CHECK(xello_engine_set_readback_mode(engine, static_cast<XelloReadbackMode>(99)) != 0);

  REQUIRE(xello_engine_set_readback_mode(engine, XELLO_READBACK_MODE_NONE) == 0);
  CHECK(xello_engine_get_readback_mode(engine) == XELLO_READBACK_MODE_NONE);
  CHECK(xello::gpu::metal4::GetConfiguredReadbackMode() == xello::gpu::metal4::ReadbackMode::kNone);

  REQUIRE(xello_engine_set_readback_mode(engine, XELLO_READBACK_MODE_FAST) == 0);
  CHECK(xello_engine_get_readback_mode(engine) == XELLO_READBACK_MODE_FAST);
  CHECK(xello::gpu::metal4::GetConfiguredReadbackMode() == xello::gpu::metal4::ReadbackMode::kFast);

  REQUIRE(xello_engine_set_readback_mode(engine, XELLO_READBACK_MODE_FULL) == 0);
  CHECK(xello_engine_get_readback_mode(engine) == XELLO_READBACK_MODE_FULL);
  CHECK(xello::gpu::metal4::GetConfiguredReadbackMode() == xello::gpu::metal4::ReadbackMode::kFull);

  REQUIRE(xello_engine_set_readback_mode(engine, XELLO_READBACK_MODE_AUTO) == 0);
  CHECK(xello_engine_get_readback_mode(engine) == XELLO_READBACK_MODE_AUTO);
  CHECK(xello::gpu::metal4::GetConfiguredReadbackMode() == xello::gpu::metal4::ReadbackMode::kAuto);

  // 3. P0-10: License mask round-trip synchronized with xam.license_mask CVar.
  CHECK(xello_engine_get_license_mask(engine) == 0xFFFFFFFFU);
  REQUIRE(xello_engine_set_license_mask(engine, 0U) == 0);
  CHECK(xello_engine_get_license_mask(engine) == 0U);
  CHECK(xello::kernel::xam::QueryLicenseMaskCVar() == 0U);

  REQUIRE(xello_engine_set_license_mask(engine, 0x00000003U) == 0);
  CHECK(xello_engine_get_license_mask(engine) == 0x00000003U);
  CHECK(xello::kernel::xam::QueryLicenseMaskCVar() == 0x00000003U);

  REQUIRE(xello_engine_set_license_mask(engine, 0xFFFFFFFFU) == 0);
  CHECK(xello_engine_get_license_mask(engine) == 0xFFFFFFFFU);
  CHECK(xello::kernel::xam::QueryLicenseMaskCVar() == 0xFFFFFFFFU);

  // 4. P0-10: Multi-.xex directory enumeration (default.xex always first) & launch.
  ScopedTempDir tmp("sprint1_multi_xex");
  const fs::path multi_dir = tmp.path() / "MultiXexTitle";
  const fs::path sub_dir = multi_dir / "modes";
  fs::create_directories(sub_dir);

  constexpr std::uint32_t k_tid_default = 0x584D0009U;
  constexpr std::uint32_t k_tid_mp = 0x584D0010U;
  constexpr std::uint32_t k_tid_coop = 0x584D0011U;

  WriteBinaryFile(multi_dir / "default.xex", BuildSyntheticPhase9Xex(true, k_tid_default));
  WriteBinaryFile(multi_dir / "arena.xex", BuildSyntheticPhase9Xex(true, k_tid_mp));
  WriteBinaryFile(sub_dir / "coop.xex", BuildSyntheticPhase9Xex(true, k_tid_coop));
  WriteTextFile(multi_dir / "broken.xex", "CORRUPT_NOT_XEX2");

  // Count-only query.
  uint32_t total_count = 0U;
  REQUIRE(xello_inspect_package_executables(multi_dir.c_str(), nullptr, 0U, &total_count) == 0);
  REQUIRE(total_count == 3U);

  // Full enumeration: default.xex first, then root arena.xex, then nested modes/coop.xex.
  std::array<XelloExecutableEntry, 8U> found{};
  uint32_t found_count = 0U;
  REQUIRE(xello_inspect_package_executables(multi_dir.c_str(), found.data(),
                                            static_cast<uint32_t>(found.size()),
                                            &found_count) == 0);
  REQUIRE(found_count == 3U);
  CHECK(std::string_view(found[0].relative_path) == "default.xex");
  CHECK(found[0].title_id == k_tid_default);
  CHECK(found[0].is_default == 1U);
  CHECK(std::string_view(found[1].relative_path) == "arena.xex");
  CHECK(found[1].title_id == k_tid_mp);
  CHECK(found[1].is_default == 0U);
  CHECK(std::string_view(found[2].relative_path) == "modes/coop.xex");
  CHECK(found[2].title_id == k_tid_coop);
  CHECK(found[2].is_default == 0U);

  // Bounded copy returns only max_entries items.
  XelloExecutableEntry single{};
  uint32_t single_count = 0U;
  REQUIRE(xello_inspect_package_executables(multi_dir.c_str(), &single, 1U, &single_count) == 0);
  REQUIRE(single_count == 1U);
  CHECK(std::string_view(single.relative_path) == "default.xex");
  CHECK(single.is_default == 1U);

  // Direct .xex inspection returns single default entry.
  const fs::path direct_xex = multi_dir / "arena.xex";
  REQUIRE(xello_inspect_package_executables(direct_xex.c_str(), &single, 1U, &single_count) == 0);
  REQUIRE(single_count == 1U);
  CHECK(std::string_view(single.relative_path) == "arena.xex");
  CHECK(single.title_id == k_tid_mp);
  CHECK(single.is_default == 1U);

  // Path traversal rejected synchronously.
  CHECK(xello_engine_launch_executable_async(engine, multi_dir.c_str(), "../escape.xex", nullptr,
                                             nullptr) != 0);

  // Launch explicit secondary executable (`arena.xex`) and verify its TitleID + reset persistence.
  REQUIRE(xello_engine_launch_executable_async(engine, multi_dir.c_str(), "arena.xex", nullptr,
                                               nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));
  XelloRuntimeSnapshot snap{};
  REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
  CHECK(snap.active_title_id == k_tid_mp);

  REQUIRE(xello_engine_reset(engine) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));
  REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
  CHECK(snap.active_title_id == k_tid_mp);
  REQUIRE(xello_engine_stop(engine) == 0);

  // Launch nested executable (`modes/coop.xex`).
  REQUIRE(xello_engine_launch_executable_async(engine, multi_dir.c_str(), "modes/coop.xex", nullptr,
                                               nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));
  REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
  CHECK(snap.active_title_id == k_tid_coop);
  REQUIRE(xello_engine_stop(engine) == 0);

  // Null / empty relative path falls back cleanly to default.xex.
  REQUIRE(xello_engine_launch_executable_async(engine, multi_dir.c_str(), nullptr, nullptr,
                                               nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));
  REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
  CHECK(snap.active_title_id == k_tid_default);
  REQUIRE(xello_engine_stop(engine) == 0);

  // Missing executable inside valid container transitions to FAULTED cleanly.
  REQUIRE(xello_engine_launch_executable_async(engine, multi_dir.c_str(), "nonexistent.xex",
                                               nullptr, nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_FAULTED, std::chrono::milliseconds(5000)));
  REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
  CHECK(std::string_view(snap.last_error) == "xex_not_found");

  xello_engine_destroy(engine);
}

namespace {

[[nodiscard]] bool IsValidUtf8(std::string_view text) noexcept {
  std::size_t i = 0U;
  while (i < text.size()) {
    const auto c = static_cast<unsigned char>(text[i]);
    if ((c & 0x80U) == 0x00U) {
      ++i;
    } else if ((c & 0xE0U) == 0xC0U) {
      if (i + 1U >= text.size() || (static_cast<unsigned char>(text[i + 1U]) & 0xC0U) != 0x80U) {
        return false;
      }
      i += 2U;
    } else if ((c & 0xF0U) == 0xE0U) {
      if (i + 2U >= text.size() || (static_cast<unsigned char>(text[i + 1U]) & 0xC0U) != 0x80U ||
          (static_cast<unsigned char>(text[i + 2U]) & 0xC0U) != 0x80U) {
        return false;
      }
      i += 3U;
    } else if ((c & 0xF8U) == 0xF0U) {
      if (i + 3U >= text.size() || (static_cast<unsigned char>(text[i + 1U]) & 0xC0U) != 0x80U ||
          (static_cast<unsigned char>(text[i + 2U]) & 0xC0U) != 0x80U ||
          (static_cast<unsigned char>(text[i + 3U]) & 0xC0U) != 0x80U) {
        return false;
      }
      i += 4U;
    } else {
      return false;
    }
  }
  return true;
}

struct BlockingCallbackGate {
  std::mutex mutex;
  std::condition_variable entered_cv;
  std::condition_variable release_cv;
  bool entered = false;
  bool release = false;
  std::atomic<std::uint32_t> invocations{0U};
  std::atomic<bool> callback_exited{false};
};

void BlockingStateCallback(XelloSessionState /*new_state*/, void* user_data) {
  auto* gate = static_cast<BlockingCallbackGate*>(user_data);
  if (gate == nullptr) {
    return;
  }
  const std::uint32_t count = gate->invocations.fetch_add(1U, std::memory_order_acq_rel);
  if (count == 0U) {
    std::unique_lock lock(gate->mutex);
    gate->entered = true;
    gate->entered_cv.notify_all();
    gate->release_cv.wait(lock, [gate]() { return gate->release; });
    gate->callback_exited.store(true, std::memory_order_release);
  }
}

}  // namespace

TEST_CASE("Hardening Bridge: Callback drain barrier prevents UAF on clear and destroy",
          "[runtime][bridge][hardening]") {
  ScopedTempDir tmp("cb_drain");
  const fs::path quick_xex = tmp.path() / "quick.xex";
  WriteBinaryFile(quick_xex, BuildSyntheticPhase9Xex(/*loop_forever=*/false));

  XelloEngine* engine = xello_engine_create();
  REQUIRE(engine != nullptr);

  BlockingCallbackGate gate;
  REQUIRE(xello_engine_set_state_change_callback(engine, &BlockingStateCallback, &gate) == 0);

  // Trigger state callback asynchronously from another thread so launch can block in callback #1.
  std::thread launcher([&]() {
    (void)xello_engine_launch_title_async(engine, quick_xex.c_str(), nullptr, nullptr);
  });

  {
    std::unique_lock lock(gate.mutex);
    REQUIRE(
        gate.entered_cv.wait_for(lock, std::chrono::seconds(5), [&]() { return gate.entered; }));
  }

  // Start clearing the callback while the callback is actively executing in-flight.
  std::atomic<bool> clear_returned{false};
  std::thread clearer([&]() {
    CHECK(xello_engine_set_state_change_callback(engine, nullptr, nullptr) == 0);
    clear_returned.store(true, std::memory_order_release);
  });

  // Drain barrier MUST hold clear_returned == false until the in-flight callback exits!
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  CHECK_FALSE(clear_returned.load(std::memory_order_acquire));
  CHECK_FALSE(gate.callback_exited.load(std::memory_order_acquire));

  {
    std::scoped_lock lock(gate.mutex);
    gate.release = true;
  }
  gate.release_cv.notify_all();

  clearer.join();
  CHECK(clear_returned.load(std::memory_order_acquire));
  CHECK(gate.callback_exited.load(std::memory_order_acquire));

  launcher.join();
  const std::uint32_t count_after_clear = gate.invocations.load(std::memory_order_acquire);
  REQUIRE(xello_engine_stop(engine) == 0);
  CHECK(gate.invocations.load(std::memory_order_acquire) == count_after_clear);

  xello_engine_destroy(engine);
}

TEST_CASE("Hardening Bridge: CVar global vs per-title profile precedence & fallback inspection",
          "[runtime][bridge][hardening]") {
  ScopedTempDir tmp("cvar_precedence");
  constexpr std::uint32_t k_prof_tid = 0x584D0055U;
  const fs::path xex_path = tmp.path() / "precedence_title.xex";
  WriteBinaryFile(xex_path, BuildSyntheticPhase9Xex(/*loop_forever=*/false, k_prof_tid));

  const fs::path bundled_dir = tmp.path() / "bundled_profiles";
  const fs::path user_dir = tmp.path() / "user_profiles";
  fs::create_directories(bundled_dir);
  fs::create_directories(user_dir);

  WriteTextFile(bundled_dir / "584D0055.toml", R"(
title_name = "Bundled Precedence Title"
title_id = "584D0055"

[engine]
family = "BundledEngine"

[cvars.gpu]
edram_mode = "tier_b"
readback_mode = "full"

[cvars.xam]
license_mask = -1
)");

  // 1. Dual-directory inspection: empty user_dir falls back cleanly to bundled_dir.
  XelloGameMetadata meta{};
  REQUIRE(xello_inspect_game_package_with_fallback(xex_path.c_str(), user_dir.c_str(),
                                                   bundled_dir.c_str(), &meta) == 0);
  CHECK(meta.valid == 1U);
  CHECK(meta.has_profile == 1U);
  CHECK(std::string_view(meta.title_name) == "Bundled Precedence Title");
  CHECK(std::string_view(meta.engine_family) == "BundledEngine");
  CHECK(std::string_view(meta.default_edram_mode) == "tier_b");

  // User override takes priority over bundled profile when present.
  WriteTextFile(user_dir / "584D0055.toml", R"(
title_name = "User Override Title"
title_id = "584D0055"

[cvars.gpu]
edram_mode = "tier_a"
)");
  REQUIRE(xello_inspect_game_package_with_fallback(xex_path.c_str(), user_dir.c_str(),
                                                   bundled_dir.c_str(), &meta) == 0);
  CHECK(meta.has_profile == 1U);
  CHECK(std::string_view(meta.title_name) == "User Override Title");
  CHECK(std::string_view(meta.default_edram_mode) == "tier_a");

  // 2. Global Settings defaults (kGlobalToml) MUST NOT clobber per-title profile (kProfileToml).
  XelloEngine* engine = xello_engine_create();
  REQUIRE(engine != nullptr);

  REQUIRE(xello_engine_set_edram_mode(engine, XELLO_EDRAM_MODE_TIER_A) == 0);
  REQUIRE(xello_engine_set_readback_mode(engine, XELLO_READBACK_MODE_NONE) == 0);
  REQUIRE(xello_engine_set_license_mask(engine, 0U) == 0);
  CHECK(xello_engine_get_edram_mode(engine) == XELLO_EDRAM_MODE_TIER_A);
  CHECK(xello_engine_get_readback_mode(engine) == XELLO_READBACK_MODE_NONE);
  CHECK(xello_engine_get_license_mask(engine) == 0U);

  REQUIRE(xello_engine_launch_title_async(engine, xex_path.c_str(), bundled_dir.c_str(), nullptr) ==
          0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_IDLE, std::chrono::milliseconds(5000)));
  CHECK(xello_engine_get_edram_mode(engine) == XELLO_EDRAM_MODE_TIER_B);
  CHECK(xello_engine_get_readback_mode(engine) == XELLO_READBACK_MODE_FULL);
  CHECK(xello_engine_get_license_mask(engine) == 0xFFFFFFFFU);

  // 3. Explicit mid-game kRuntimeOverride DOES override per-title profile while running, and
  //    [P0-BRG-02] clearing on Stop / Title switch restores kGlobalToml cleanly without promoting
  //    the mid-game override!
  const fs::path loop_xex_path = tmp.path() / "loop_prec.xex";
  WriteBinaryFile(loop_xex_path, BuildSyntheticPhase9Xex(/*loop_forever=*/true, k_prof_tid));
  REQUIRE(xello_engine_launch_title_async(engine, loop_xex_path.c_str(), bundled_dir.c_str(),
                                          nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));
  CHECK(xello_engine_get_edram_mode(engine) == XELLO_EDRAM_MODE_TIER_B);
  CHECK(xello_engine_get_readback_mode(engine) == XELLO_READBACK_MODE_FULL);
  CHECK(xello_engine_get_license_mask(engine) == 0xFFFFFFFFU);

  REQUIRE(xello_engine_set_edram_mode_with_source(engine, XELLO_EDRAM_MODE_TIER_A,
                                                  XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_readback_mode_with_source(engine, XELLO_READBACK_MODE_FAST,
                                                     XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_license_mask_with_source(engine, 0U,
                                                    XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  CHECK(xello_engine_get_edram_mode(engine) == XELLO_EDRAM_MODE_TIER_A);
  CHECK(xello_engine_get_readback_mode(engine) == XELLO_READBACK_MODE_FAST);
  CHECK(xello_engine_get_license_mask(engine) == 0U);

  // 4. Stopping the session clears transient runtime overrides and restores kGlobalToml
  //    (edram=TIER_A, readback=NONE, license=0), and launching again lets profiles win!
  REQUIRE(xello_engine_stop(engine) == 0);
  CHECK(xello_engine_get_edram_mode(engine) == XELLO_EDRAM_MODE_TIER_A);
  CHECK(xello_engine_get_readback_mode(engine) == XELLO_READBACK_MODE_NONE);
  CHECK(xello_engine_get_license_mask(engine) == 0U);

  REQUIRE(xello_engine_launch_title_async(engine, xex_path.c_str(), bundled_dir.c_str(), nullptr) ==
          0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_IDLE, std::chrono::milliseconds(5000)));
  CHECK(xello_engine_get_edram_mode(engine) == XELLO_EDRAM_MODE_TIER_B);
  CHECK(xello_engine_get_readback_mode(engine) == XELLO_READBACK_MODE_FULL);
  CHECK(xello_engine_get_license_mask(engine) == 0xFFFFFFFFU);

  // Reset global CVars cleanly for subsequent test cases.
  REQUIRE(xello_engine_set_edram_mode(engine, XELLO_EDRAM_MODE_AUTO) == 0);
  REQUIRE(xello_engine_set_readback_mode(engine, XELLO_READBACK_MODE_AUTO) == 0);
  REQUIRE(xello_engine_set_license_mask(engine, 0xFFFFFFFFU) == 0);
  xello_engine_destroy(engine);
}

TEST_CASE("Hardening Bridge: UTF-8 continuation-byte safe truncation in bounded C strings",
          "[runtime][bridge][hardening]") {
  ScopedTempDir tmp("utf8_trunc");
  constexpr std::uint32_t k_utf8_tid = 0x584D0077U;
  const fs::path prof_dir = tmp.path() / "profiles";
  fs::create_directories(prof_dir);

  // Mix 3-byte Japanese characters and 4-byte emoji so buffer boundaries land mid-codepoint.
  const std::string utf8_toml =
      "title_name = \"あいうえお🎮🎮🎮あいうえお\"\n"
      "title_id = \"584D0077\"\n";
  REQUIRE(xello_engine_write_profile_toml(prof_dir.c_str(), k_utf8_tid, utf8_toml.c_str()) == 0);

  for (uint32_t cap = 2U; cap <= 48U; ++cap) {
    std::vector<char> buf(cap, 'X');
    const int32_t rc =
        xello_engine_read_profile_toml(prof_dir.c_str(), k_utf8_tid, buf.data(), cap);
    CHECK(rc != 0);
    const std::size_t len = strnlen(buf.data(), cap);
    REQUIRE(len < cap);
    CHECK(buf[len] == '\0');
    CHECK(IsValidUtf8(std::string_view(buf.data(), len)));
  }

  // Also test >128-byte UTF-8 title_name truncation inside XelloGameMetadata.
  std::string long_name;
  for (int i = 0; i < 48; ++i) {
    long_name += "あ";  // 48 * 3 = 144 bytes > 128-byte title_name field.
  }
  const std::string long_toml = "title_name = \"" + long_name + "\"\ntitle_id = \"584D0077\"\n";
  REQUIRE(xello_engine_write_profile_toml(prof_dir.c_str(), k_utf8_tid, long_toml.c_str()) == 0);
  const fs::path xex_path = tmp.path() / "utf8_title.xex";
  WriteBinaryFile(xex_path, BuildSyntheticPhase9Xex(/*loop_forever=*/false, k_utf8_tid));

  XelloGameMetadata meta{};
  REQUIRE(xello_inspect_game_package(xex_path.c_str(), prof_dir.c_str(), &meta) == 0);
  CHECK(meta.valid == 1U);
  const std::string_view truncated_name(meta.title_name);
  CHECK(truncated_name.size() <= 126U);
  CHECK((truncated_name.size() % 3U) == 0U);
  CHECK(IsValidUtf8(truncated_name));
}

TEST_CASE("Hardening Bridge: 4 newly wired Settings APIs & 3 playtest/capture hooks",
          "[runtime][bridge][hardening]") {
  // Null guards for all newly added C99 bridge APIs.
  XelloVirtualGamepad pad{};
  pad.buttons = 0x1000U;  // A button
  pad.left_trigger = 128U;
  pad.right_trigger = 255U;
  pad.thumb_lx = 16000;
  pad.thumb_ly = -16000;
  CHECK(xello_engine_set_resolution_scale(nullptr, 2U) != 0);
  CHECK(xello_engine_get_resolution_scale(nullptr) == 1U);
  CHECK(xello_engine_set_rumble_enabled(nullptr, 0U) != 0);
  CHECK(xello_engine_get_rumble_enabled(nullptr) == 1U);
  CHECK(xello_engine_set_aot_cache_enabled(nullptr, 0U) != 0);
  CHECK(xello_engine_get_aot_cache_enabled(nullptr) == 1U);
  CHECK(xello_engine_set_shader_cache_enabled(nullptr, 0U) != 0);
  CHECK(xello_engine_get_shader_cache_enabled(nullptr) == 1U);
  CHECK(xello_engine_reset_keyboard_state(nullptr) != 0);
  CHECK(xello_engine_reconfigure_metal_layer(nullptr, 2.0F) != 0);
  CHECK(xello_engine_set_virtual_gamepad(nullptr, 0U, &pad) != 0);
  CHECK(xello_engine_clear_virtual_gamepad(nullptr, 0U) != 0);
  CHECK(xello_engine_capture_frame_png(nullptr, "/tmp/out.png") != 0);
  CHECK(xello_engine_request_gpu_trace(nullptr, "/tmp/out.gputrace") != 0);

  XelloEngine* engine = xello_engine_create();
  REQUIRE(engine != nullptr);
  struct EngineSettingsGuard {
    XelloEngine* eng = nullptr;
    ~EngineSettingsGuard() {
      if (eng != nullptr) {
        (void)xello_engine_stop(eng);
        (void)xello_engine_set_resolution_scale(eng, 1U);
        (void)xello_engine_set_rumble_enabled(eng, 1U);
        (void)xello_engine_set_aot_cache_enabled(eng, 1U);
        (void)xello_engine_set_shader_cache_enabled(eng, 1U);
        xello_engine_destroy(eng);
      }
    }
  } engine_guard{engine};

  // 1. Resolution scale (1..3 valid, 0 & 4 rejected).
  CHECK(xello_engine_set_resolution_scale(engine, 0U) != 0);
  CHECK(xello_engine_set_resolution_scale(engine, 4U) != 0);
  for (uint32_t scale : {2U, 3U, 1U}) {
    REQUIRE(xello_engine_set_resolution_scale(engine, scale) == 0);
    CHECK(xello_engine_get_resolution_scale(engine) == scale);
    CHECK(xello::base::CVarRegistry::Instance().Get<std::int64_t>("gpu.resolution_scale") ==
          static_cast<std::int64_t>(scale));
  }

  // 2. Rumble enabled synced with hid.rumble & MacInputSystem.
  REQUIRE(xello_engine_set_rumble_enabled(engine, 0U) == 0);
  CHECK(xello_engine_get_rumble_enabled(engine) == 0U);
  XelloInputTelemetry input_t{};
  REQUIRE(xello_engine_get_input_telemetry(engine, &input_t) == 0);
  CHECK(input_t.rumble_enabled == 0U);
  REQUIRE(xello_engine_set_rumble_enabled(engine, 1U) == 0);
  CHECK(xello_engine_get_rumble_enabled(engine) == 1U);
  REQUIRE(xello_engine_get_input_telemetry(engine, &input_t) == 0);
  CHECK(input_t.rumble_enabled == 1U);

  // 3. AOT cache & shader cache toggles synced with cpu.aot_enabled & gpu.shader_cache_enabled.
  REQUIRE(xello_engine_set_aot_cache_enabled(engine, 0U) == 0);
  CHECK(xello_engine_get_aot_cache_enabled(engine) == 0U);
  REQUIRE(xello_engine_set_shader_cache_enabled(engine, 0U) == 0);
  CHECK(xello_engine_get_shader_cache_enabled(engine) == 0U);
  CHECK_FALSE(xello::gpu::metal4::IsShaderCacheEnabled());

  // Verify AOT cache disable actually propagates to launched session config (no longer hardcoded).
  ScopedTempDir tmp("hooks");
  const fs::path loop_xex = tmp.path() / "hooks_loop.xex";
  WriteBinaryFile(loop_xex, BuildSyntheticPhase9Xex(/*loop_forever=*/true));
  REQUIRE(xello_engine_launch_title_async(engine, loop_xex.c_str(), nullptr, nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));
  XelloPerformanceTelemetry perf{};
  REQUIRE(xello_engine_get_performance_telemetry(engine, &perf) == 0);
  CHECK(perf.aot_enabled == 0U);

  // 4. Keyboard state reset & ARCH-1 virtual gamepad injection.
  REQUIRE(xello_engine_reset_keyboard_state(engine) == 0);
  CHECK(xello_engine_set_virtual_gamepad(engine, 0U, nullptr) != 0);
  CHECK(xello_engine_set_virtual_gamepad(engine, 4U, &pad) != 0);
  CHECK(xello_engine_clear_virtual_gamepad(engine, 4U) != 0);
  REQUIRE(xello_engine_set_virtual_gamepad(engine, 1U, &pad) == 0);
  XelloControllerInfo slot1{};
  REQUIRE(xello_engine_get_controller_info(engine, 1U, &slot1) == 0);
  CHECK(slot1.connected == 1U);
  REQUIRE(xello_engine_clear_virtual_gamepad(engine, 1U) == 0);

  // 5. ARCH-1 capture_frame_png after >= 1 swap + request_gpu_trace.
  XelloRuntimeSnapshot snap{};
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(3000);
  while (std::chrono::steady_clock::now() < deadline) {
    REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
    if (snap.frame_count >= 1ULL) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  REQUIRE(snap.frame_count >= 1ULL);

  CHECK(xello_engine_capture_frame_png(engine, nullptr) != 0);
  CHECK(xello_engine_capture_frame_png(engine, "") != 0);
  const fs::path png_path = tmp.path() / "captures" / "frame.png";
  REQUIRE(xello_engine_capture_frame_png(engine, png_path.c_str()) == 0);
  REQUIRE(fs::exists(png_path));
  const xello::runtime::PngDecodeResult decoded = xello::runtime::ReadPngFile(png_path);
  REQUIRE(decoded.ok);
  CHECK(decoded.image.width > 0U);
  CHECK(decoded.image.height > 0U);

  CHECK(xello_engine_request_gpu_trace(engine, nullptr) != 0);
  CHECK(xello_engine_request_gpu_trace(engine, "") != 0);
  const fs::path trace_path = tmp.path() / "traces" / "capture.gputrace";
  const int32_t trace_rc = xello_engine_request_gpu_trace(engine, trace_path.c_str());
  CHECK(fs::exists(trace_path.parent_path()));
  if (std::getenv("XELLO_REQUIRE_GPU") != nullptr) {
    REQUIRE(trace_rc == 0);
  } else {
    // Returns 0 when Metal 4.1 GPU is live, or -1 in headless sandbox (NullGraphicsSystem).
    CHECK((trace_rc == 0 || trace_rc == -1));
  }

  REQUIRE(xello_engine_stop(engine) == 0);
}

TEST_CASE("Audit BUG-16: Lazy xello_engine_create, cache-clear IDLE guard & RUNNING after main",
          "[runtime][bridge][audit]") {
  // 1. Lazy engine creation must stay instant (<50 ms even on debug builds) without allocating
  //    512 MiB UMA / Metal / AUHAL while serving idle config & telemetry queries cleanly.
  const auto t0 = std::chrono::steady_clock::now();
  XelloEngine* engine = xello_engine_create();
  const auto create_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  REQUIRE(engine != nullptr);
  CHECK(create_ms < 50.0);
  CHECK(xello_engine_get_session_state(engine) == XELLO_SESSION_IDLE);

  XelloAudioTelemetry audio_t{};
  REQUIRE(xello_engine_get_audio_telemetry(engine, &audio_t) == 0);
  CHECK(audio_t.hardware_buffer_frames > 0U);
  REQUIRE(xello_engine_set_audio_muted(engine, 1U) == 0);
  REQUIRE(xello_engine_get_audio_telemetry(engine, &audio_t) == 0);
  CHECK(audio_t.muted == 1U);
  REQUIRE(xello_engine_set_audio_muted(engine, 0U) == 0);

  XelloPerformanceTelemetry perf_t{};
  REQUIRE(xello_engine_get_performance_telemetry(engine, &perf_t) == 0);
  CHECK(perf_t.aot_enabled == 1U);
  REQUIRE(xello_engine_set_upscaler_mode(engine, XELLO_UPSCALER_MODE_TEMPORAL) == 0);
  REQUIRE(xello_engine_set_hdr_edr(engine, 0U) == 0);
  REQUIRE(xello_engine_get_performance_telemetry(engine, &perf_t) == 0);
  CHECK(perf_t.upscaler_mode == static_cast<uint8_t>(XELLO_UPSCALER_MODE_TEMPORAL));
  CHECK(perf_t.hdr_edr_enabled == 0U);
  REQUIRE(xello_engine_set_upscaler_mode(engine, XELLO_UPSCALER_MODE_SPATIAL) == 0);
  REQUIRE(xello_engine_set_hdr_edr(engine, 1U) == 0);

  ScopedTempDir tmp("audit_bug16");
  constexpr std::uint32_t k_tid_a = 0x584D00A1U;
  constexpr std::uint32_t k_tid_b = 0x584D00B2U;
  const fs::path loop_a = tmp.path() / "loop_a.xex";
  const fs::path loop_b = tmp.path() / "loop_b.xex";
  const fs::path corrupt_xex = tmp.path() / "corrupt.xex";
  WriteBinaryFile(loop_a, BuildSyntheticPhase9Xex(/*loop_forever=*/true, k_tid_a));
  WriteBinaryFile(loop_b, BuildSyntheticPhase9Xex(/*loop_forever=*/true, k_tid_b));
  WriteTextFile(corrupt_xex, "NOT_A_VALID_XEX2");

  // 2. Failing launch must transition LOADING -> FAULTED without ever entering RUNNING.
  RecordedStates fail_states;
  REQUIRE(xello_engine_set_state_change_callback(engine, &StateCallbackRecorder, &fail_states) ==
          0);
  REQUIRE(xello_engine_launch_title_async(engine, corrupt_xex.c_str(), nullptr, nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_FAULTED, std::chrono::milliseconds(5000)));
  {
    std::scoped_lock lock(fail_states.mutex);
    CHECK(std::ranges::find(fail_states.states, XELLO_SESSION_RUNNING) == fail_states.states.end());
    CHECK(std::ranges::find(fail_states.states, XELLO_SESSION_FAULTED) != fail_states.states.end());
  }
  REQUIRE(xello_engine_set_state_change_callback(engine, nullptr, nullptr) == 0);

  // 3. Configure isolated cache dirs and verify clear_caches is rejected during RUNNING & PAUSED
  //    and only succeeds once session returns to IDLE.
  const fs::path aot_dir = tmp.path() / "aot";
  const fs::path shader_dir = tmp.path() / "shaders";
  fs::create_directories(aot_dir);
  fs::create_directories(shader_dir);
  const fs::path sentinel_aot = aot_dir / "active.xlaot";
  // Use a non-active TitleID for the shader-cache sentinel so live Metal 4
  // PipelineCache corrupt-archive quarantine on the launching title (584D00A1 /
  // 584D00B2) does not remove this synthetic file before the IDLE-guard checks.
  const fs::path sentinel_shader = shader_dir / "584D00FF_apple11.mtl4archive";
  WriteTextFile(sentinel_aot, "live_aot");
  WriteTextFile(sentinel_shader, "live_shader");

  xello::cpu::aot::RegisterAotCVars();
  xello::gpu::metal4::RegisterShaderCacheCVars();
  auto& cvars = xello::base::CVarRegistry::Instance();
  const auto prev_aot_snap = cvars.Find("cpu.aot_cache_dir");
  const auto prev_shader_snap = cvars.Find("gpu.shader_cache_dir");
  (void)cvars.ClearEntryLayer("cpu.aot_cache_dir", xello::base::CVarSource::kRuntimeOverride);
  (void)cvars.ClearEntryLayer("gpu.shader_cache_dir", xello::base::CVarSource::kRuntimeOverride);
  (void)cvars.Set<std::string>("cpu.aot_cache_dir", aot_dir.string(),
                               xello::base::CVarSource::kGlobalToml);
  (void)cvars.Set<std::string>("gpu.shader_cache_dir", shader_dir.string(),
                               xello::base::CVarSource::kGlobalToml);

  // Also test canonical upscaler / hdr_edr profile keys + live RUNTIME_OVERRIDE (BUG-15).
  const fs::path prof_dir = tmp.path() / "profiles";
  fs::create_directories(prof_dir);
  WriteTextFile(prof_dir / "584D00A1.toml", R"(
title_name = "Audit Title A"
title_id = "584D00A1"

[cvars.gpu]
edram_mode = "tier_b"
readback_mode = "full"
upscaler = "temporal"
hdr_edr = false
)");

  REQUIRE(xello_engine_launch_title_async(engine, loop_a.c_str(), prof_dir.c_str(), nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));

  // Once RUNNING is reached, guest main_thread must already exist (no early Pause race!).
  XelloRuntimeSnapshot snap{};
  REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
  CHECK(snap.state == XELLO_SESSION_RUNNING);
  CHECK(snap.active_title_id == k_tid_a);
  CHECK(snap.active_threads >= 1U);

  // Canonical profile keys took effect and live RUNTIME_OVERRIDE updates active session
  // immediately.
  CHECK(cvars.Get<std::string>("gpu.upscaler").value_or("") == "temporal");
  CHECK(cvars.Get<bool>("gpu.hdr_edr").value_or(true) == false);
  REQUIRE(xello_engine_set_readback_mode_with_source(engine, XELLO_READBACK_MODE_FAST,
                                                     XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  CHECK(xello_engine_get_readback_mode(engine) == XELLO_READBACK_MODE_FAST);

  // Cache clear MUST be rejected while RUNNING!
  CHECK(xello_engine_clear_caches(engine, 1U, 1U) != 0);
  CHECK(fs::exists(sentinel_aot));
  CHECK(fs::exists(sentinel_shader));

  // Immediate Pause right after RUNNING must succeed and still block cache clearing!
  REQUIRE(xello_engine_pause(engine) == 0);
  CHECK(xello_engine_get_session_state(engine) == XELLO_SESSION_PAUSED);
  CHECK(xello_engine_clear_caches(engine, 1U, 1U) != 0);
  CHECK(fs::exists(sentinel_aot));
  CHECK(fs::exists(sentinel_shader));
  REQUIRE(xello_engine_resume(engine) == 0);

  // 4. Direct title switch (A -> B) destroys old_emu before initializing next_emu cleanly.
  REQUIRE(xello_engine_launch_title_async(engine, loop_b.c_str(), nullptr, nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));
  REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
  CHECK(snap.active_title_id == k_tid_b);

  // Stop returns cleanly to IDLE, where clear_caches now succeeds!
  REQUIRE(xello_engine_stop(engine) == 0);
  CHECK(xello_engine_get_session_state(engine) == XELLO_SESSION_IDLE);
  REQUIRE(xello_engine_clear_caches(engine, 1U, 1U) == 0);
  CHECK_FALSE(fs::exists(sentinel_aot));
  CHECK_FALSE(fs::exists(sentinel_shader));

  // Restore CVars cleanly.
  if (prev_aot_snap.has_value() && prev_aot_snap->source != xello::base::CVarSource::kDefault) {
    (void)cvars.Set<std::string>("cpu.aot_cache_dir", std::get<std::string>(prev_aot_snap->value),
                                 prev_aot_snap->source);
  } else {
    (void)cvars.ClearEntryLayer("cpu.aot_cache_dir", xello::base::CVarSource::kGlobalToml);
  }
  if (prev_shader_snap.has_value() &&
      prev_shader_snap->source != xello::base::CVarSource::kDefault) {
    (void)cvars.Set<std::string>("gpu.shader_cache_dir",
                                 std::get<std::string>(prev_shader_snap->value),
                                 prev_shader_snap->source);
  } else {
    (void)cvars.ClearEntryLayer("gpu.shader_cache_dir", xello::base::CVarSource::kGlobalToml);
  }
  REQUIRE(xello_engine_set_edram_mode(engine, XELLO_EDRAM_MODE_AUTO) == 0);
  REQUIRE(xello_engine_set_readback_mode(engine, XELLO_READBACK_MODE_AUTO) == 0);
  REQUIRE(xello_engine_set_upscaler_mode(engine, XELLO_UPSCALER_MODE_SPATIAL) == 0);
  REQUIRE(xello_engine_set_hdr_edr(engine, 1U) == 0);

  xello_engine_destroy(engine);
}

TEST_CASE(
    "S6-KRN-04: Toggled load-time code patches mix into .xlaot cache key and are never overwritten "
    "by unpatched warm cache",
    "[runtime][aot][patcher][sprint7]") {
  ScopedTempDir tmp("s6_krn_04_aot_patch");
  const fs::path aot_dir = tmp.path() / "aot";
  const fs::path patches_dir = tmp.path() / "patches";
  fs::create_directories(aot_dir);
  fs::create_directories(patches_dir);

  constexpr std::uint32_t k_tid = 0x584D0074U;
  const std::vector<std::byte> xex_bytes = BuildSyntheticPhase9Xex(/*loop_forever=*/false, k_tid);
  const fs::path xex_path = tmp.path() / "default.xex";
  WriteBinaryFile(xex_path, xex_bytes);

  // Patch target: instruction 7 of k_main_va (0x8200101C) is `li r3, 0` (0x38600000).
  // Patched value: `li r3, 0x42` (0x38600042), causing main to return exit_code 0x42!
  const auto write_patch_file = [&](bool enabled) {
    const std::string text = std::string(R"(
title_name = "S6-KRN-04 AOT Patch Isolation"
title_id = "584D0074"

[[patch]]
name = "Return 0x42 Exit Code"
is_enabled = )") + (enabled ? "true" : "false") +
                             R"(

[[patch.be32]]
address = 0x8200101C
value = 0x38600042
)";
    WriteTextFile(patches_dir / "584D0074.patch.toml", text);
  };

  auto& cvars = xello::base::CVarRegistry::Instance();
  xello::cpu::aot::RegisterAotCVars();
  auto aot_en_cvar = cvars.Register<bool>("cpu", "aot_enabled", true);
  const bool prev_aot_en = aot_en_cvar.Get();
  (void)aot_en_cvar.Set(true, xello::base::CVarSource::kRuntimeOverride);
  struct AotRestoreGuard {
    xello::base::CVar<bool> cvar;
    bool prev;
    ~AotRestoreGuard() {
      cvar.ResetToDefault();
      if (!prev) {
        (void)cvar.Set(prev, xello::base::CVarSource::kGlobalToml);
      }
    }
  } aot_guard{.cvar = aot_en_cvar, .prev = prev_aot_en};

  const auto run_once = [&](bool patch_enabled, bool persist_main_aot) {
    write_patch_file(patch_enabled);
    xello::runtime::Emulator emu;
    xello::runtime::EmulatorConfig cfg{};
    cfg.gpu_backend = xello::runtime::GpuBackendKind::kNull;
    cfg.audio_backend = xello::runtime::AudioBackendKind::kNull;
    cfg.input_backend = xello::runtime::InputBackendKind::kNull;
    cfg.network_backend = xello::runtime::NetworkBackendKind::kNull;
    cfg.enable_vblank_thread = false;
    cfg.enable_audio_pump = false;
    cfg.enable_aot_cache = true;
    cfg.aot_cache_dir = aot_dir;
    cfg.patches_dir = patches_dir;
    REQUIRE(emu.Initialize(cfg));
    const xello::runtime::BootReport rep = emu.LaunchTitle(xex_path, /*run_timeout_ms=*/5000U);
    REQUIRE(rep.ok);
    REQUIRE_FALSE(rep.crashed);
    if (persist_main_aot) {
      REQUIRE(emu.aot_cache() != nullptr);
      const auto comp = emu.aot_cache()->CompileFunctionSync(k_main_va);
      REQUIRE(comp.ok);
      emu.aot_cache()->StageCompiledFunction(comp.function);
      REQUIRE(emu.aot_cache()->FlushCacheToDisk() == xello::cpu::aot::AotFormatStatus::kOk);
    }
    emu.Shutdown();
    return rep;
  };

  // 1. Cold unpatched run: returns 0x00 and persists unpatched .xlaot warm cache.
  const auto r1 = run_once(/*patch_enabled=*/false, /*persist_main_aot=*/true);
  CHECK(r1.applied_patches == 0U);
  CHECK_FALSE(r1.aot_warm_cache_loaded);
  CHECK(r1.exit_code == 0U);

  // 2. Patch toggled ON: MUST NOT warm-load unpatched .xlaot; MUST execute patched 0x42!
  const auto r2 = run_once(/*patch_enabled=*/true, /*persist_main_aot=*/true);
  CHECK(r2.applied_patches == 1U);
  CHECK_FALSE(r2.aot_warm_cache_loaded);
  CHECK(r2.exit_code == 0x42U);

  // 3. Patch still ON: warms from the patched .xlaot cache and still returns 0x42!
  const auto r3 = run_once(/*patch_enabled=*/true, /*persist_main_aot=*/false);
  CHECK(r3.applied_patches == 1U);
  CHECK(r3.aot_warm_cache_loaded);
  CHECK(r3.aot_warm_loaded_functions >= 1U);
  CHECK(r3.exit_code == 0x42U);

  // 4. Patch toggled back OFF: cleanly hits original unpatched .xlaot and returns 0x00!
  const auto r4 = run_once(/*patch_enabled=*/false, /*persist_main_aot=*/false);
  CHECK(r4.applied_patches == 0U);
  CHECK(r4.aot_warm_cache_loaded);
  CHECK(r4.aot_warm_loaded_functions >= 1U);
  CHECK(r4.exit_code == 0U);
}

TEST_CASE(
    "S6-APP-01 & S6-APP-02: Per-title profile syncs memory.*/apu.force_stereo/cpu.aot_enabled and "
    "off-main presentation/bridge shutdown never deadlocks",
    "[runtime][bridge][profile][sprint7]") {
  ScopedTempDir tmp("s6_app_01_02");
  const fs::path prof_dir = tmp.path() / "profiles";
  fs::create_directories(prof_dir);

  constexpr std::uint32_t k_tid = 0x584D0075U;
  const fs::path xex_path = tmp.path() / "default.xex";
  WriteBinaryFile(xex_path, BuildSyntheticPhase9Xex(/*loop_forever=*/false, k_tid));

  WriteTextFile(prof_dir / "584D0075.toml", R"(
title_name = "S6-APP-01 Profile Sync"
title_id = "584D0075"

[cvars.memory]
protect_zero = false
scribble_heap = true

[cvars.apu]
force_stereo = true

[cvars.cpu]
aot_enabled = false
clock_scale = 2.0

[cvars.gpu]
hdr_edr = false
target_fps = 60
)");

  auto& cvars = xello::base::CVarRegistry::Instance();
  struct CVarCleanupGuard {
    static void ResetAll() {
      auto& r = xello::base::CVarRegistry::Instance();
      r.Register<bool>("memory", "protect_zero", true).ResetToDefault();
      r.Register<bool>("memory", "scribble_heap", false).ResetToDefault();
      r.Register<bool>("apu", "force_stereo", false).ResetToDefault();
      r.Register<bool>("cpu", "aot_enabled", true).ResetToDefault();
      r.Register<double>("cpu", "clock_scale", 1.0).ResetToDefault();
      r.Register<bool>("gpu", "hdr_edr", true).ResetToDefault();
      r.Register<std::int64_t>("gpu", "target_fps", 120).ResetToDefault();
      xello::base::GuestClock::Global().SetScale(1.0);
    }
    CVarCleanupGuard() { ResetAll(); }
    ~CVarCleanupGuard() { ResetAll(); }
  } cleanup;

  // 1. Run Emulator off-main thread to prove SyncRuntimeCVarsToSubsystems, SetHdrEdrEnabled,
  //    SetTargetFps, and PostProfileAppliedCallback work cleanly off-main without dispatch_sync!
  std::atomic<bool> callback_saw_profile{false};
  double live_clock_scale = 0.0;
  bool live_protect_zero = true;
  bool live_scribble_heap = false;
  bool live_force_stereo = false;
  bool live_aot_enabled = true;
  std::thread worker([&]() {
    xello::runtime::Emulator emu;
    xello::runtime::EmulatorConfig cfg{};
    cfg.gpu_backend = xello::runtime::GpuBackendKind::kNull;
    cfg.audio_backend = xello::runtime::AudioBackendKind::kAuhal;
    cfg.input_backend = xello::runtime::InputBackendKind::kNull;
    cfg.network_backend = xello::runtime::NetworkBackendKind::kNull;
    cfg.enable_vblank_thread = false;
    cfg.enable_audio_pump = false;
    cfg.enable_aot_cache = true;
    cfg.profiles_dir = prof_dir;
    REQUIRE(emu.Initialize(cfg));

    emu.SetPostProfileAppliedCallback([&]() {
      const bool pz_off = !emu.memory()->Config().protect_zero;
      const bool sh_on = emu.memory()->Config().scribble_heap;
      const bool stereo_on = emu.audio_system()->IsForceStereo();
      const bool aot_off = (emu.aot_cache() == nullptr) || !emu.aot_cache()->Stats().enabled;
      const bool hdr_off = !emu.IsHdrEdrEnabled();
      const bool fps_60 = (emu.GetTargetFps() == 60U);
      callback_saw_profile.store(pz_off && sh_on && stereo_on && aot_off && hdr_off && fps_60,
                                 std::memory_order_release);
    });

    const xello::runtime::BootReport rep = emu.LaunchTitle(xex_path, /*run_timeout_ms=*/5000U);
    REQUIRE(rep.ok);
    REQUIRE_FALSE(rep.crashed);

    // Snapshot profile-applied CVars BEFORE Shutdown() clears kProfileToml ([P0-RT-01]).
    live_clock_scale = xello::base::GuestClock::Global().GetScale();
    live_protect_zero = cvars.Get<bool>("memory.protect_zero").value_or(true);
    live_scribble_heap = cvars.Get<bool>("memory.scribble_heap").value_or(false);
    live_force_stereo = cvars.Get<bool>("apu.force_stereo").value_or(false);
    live_aot_enabled = cvars.Get<bool>("cpu.aot_enabled").value_or(true);

    // Verify off-main SetHdrEdrEnabled & SetTargetFps update immediately without deadlock.
    emu.SetHdrEdrEnabled(true);
    emu.SetTargetFps(120U);
    CHECK(emu.IsHdrEdrEnabled());
    CHECK(emu.GetTargetFps() == 120U);
    const auto snap = emu.CaptureTelemetry();
    CHECK(snap.hdr_edr_enabled);
    CHECK(snap.target_fps == 120U);

    emu.Shutdown();
  });
  worker.join();

  CHECK(callback_saw_profile.load(std::memory_order_acquire));
  CHECK(live_clock_scale == 2.0);
  CHECK(live_protect_zero == false);
  CHECK(live_scribble_heap == true);
  CHECK(live_force_stereo == true);
  CHECK(live_aot_enabled == false);
  // [P0-RT-01]: Shutdown() must cleanly clear kProfileToml so stale profile values never linger.
  CHECK(xello::base::GuestClock::Global().GetScale() == 1.0);
  CHECK(cvars.Get<bool>("memory.protect_zero").value_or(false) == true);
  CHECK(cvars.Get<bool>("memory.scribble_heap").value_or(true) == false);
  CHECK(cvars.Get<bool>("apu.force_stereo").value_or(true) == false);
  CHECK(cvars.Get<bool>("cpu.aot_enabled").value_or(false) == true);

  // 2. Unconfigured XelloEngine leaves untouched CVars at kDefault (never promoted to kGlobalToml)
  //    across title launch and destroys cleanly without deadlock.
  cvars.Register<bool>("memory", "protect_zero", true).ResetToDefault();
  cvars.Register<bool>("memory", "scribble_heap", false).ResetToDefault();
  cvars.Register<bool>("apu", "force_stereo", false).ResetToDefault();
  cvars.Register<bool>("cpu", "aot_enabled", true).ResetToDefault();
  cvars.Register<double>("cpu", "clock_scale", 1.0).ResetToDefault();
  cvars.Register<bool>("gpu", "hdr_edr", true).ResetToDefault();
  cvars.Register<std::int64_t>("gpu", "target_fps", 120).ResetToDefault();
  cvars.Register<std::string>("gpu", "upscaler", std::string("spatial"), "").ResetToDefault();

  const fs::path loop_xex = tmp.path() / "loop.xex";
  WriteBinaryFile(loop_xex, BuildSyntheticPhase9Xex(/*loop_forever=*/true, 0x584D0076U));

  XelloEngine* engine = xello_engine_create();
  REQUIRE(engine != nullptr);
  REQUIRE(xello_engine_launch_title_async(engine, loop_xex.c_str(), nullptr, nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));
  const auto up_snap = cvars.Find("gpu.upscaler");
  REQUIRE(up_snap.has_value());
  if (up_snap.has_value()) {
    CHECK(up_snap->source == xello::base::CVarSource::kDefault);
  }
  const auto fps_snap = cvars.Find("gpu.target_fps");
  REQUIRE(fps_snap.has_value());
  if (fps_snap.has_value()) {
    CHECK(fps_snap->source == xello::base::CVarSource::kDefault);
  }

  // Off-main presentation setter + immediate destroy must never deadlock.
  std::thread setter([engine]() {
    (void)xello_engine_set_hdr_edr_with_source(engine, 0U, XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE);
    (void)xello_engine_set_target_fps_with_source(engine, 60U, XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE);
  });
  setter.join();
  xello_engine_destroy(engine);
}

TEST_CASE(
    "Guest BREAKPOINT_PRINT (0x0FE00014 OutputDebugStringA) and debug-service traps return "
    "normally without terminating the guest thread",
    "[runtime][kernel][sprint7]") {
  // Patch the helper leaf at k_helper_va (0x82001200) to the exact Xbox 360 XDK DebugPrint leaf:
  //   0x82001200: 0x0FE00014  twi 31, r0, 0x14  (BREAKPOINT_PRINT: r3=buf, r4=len)
  //   0x82001204: 0x4E800020  blr
  // And patch main's exit code instruction (0x8200101C) to `li r3, 0x55` (0x38600055).
  // Main calls `bl k_helper_va` BEFORE returning 0x55, so if 0x0FE00014 erroneously terminates
  // the thread, exit_code would be x_status_unsuccessful (0xC0000001) instead of 0x55!
  ScopedTempDir tmp("breakpoint_print_trap");
  const fs::path patches_dir = tmp.path() / "patches";
  fs::create_directories(patches_dir);

  constexpr std::uint32_t k_tid = 0x584D0077U;
  const fs::path xex_path = tmp.path() / "default.xex";
  WriteBinaryFile(xex_path, BuildSyntheticPhase9Xex(/*loop_forever=*/false, k_tid));

  WriteTextFile(patches_dir / "584D0077.patch.toml", R"(
title_name = "BREAKPOINT_PRINT Non-Fatal Leaf Test"
title_id = "584D0077"

[[patch]]
name = "Inject BREAKPOINT_PRINT leaf and 0x55 exit code"
is_enabled = true

[[patch.be32]]
address = 0x82001200
value = 0x0FE00014

[[patch.be32]]
address = 0x82001204
value = 0x4E800020

[[patch.be32]]
address = 0x8200101C
value = 0x38600055
)");

  xello::runtime::Emulator emu;
  xello::runtime::EmulatorConfig cfg{};
  cfg.gpu_backend = xello::runtime::GpuBackendKind::kNull;
  cfg.audio_backend = xello::runtime::AudioBackendKind::kNull;
  cfg.input_backend = xello::runtime::InputBackendKind::kNull;
  cfg.network_backend = xello::runtime::NetworkBackendKind::kNull;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;
  cfg.enable_aot_cache = false;
  cfg.patches_dir = patches_dir;

  REQUIRE(emu.Initialize(cfg));
  const xello::runtime::BootReport rep = emu.LaunchTitle(xex_path, /*run_timeout_ms=*/5000U);
  REQUIRE(rep.ok);
  CHECK_FALSE(rep.crashed);
  CHECK(rep.applied_patches == 1U);
  CHECK(rep.stop_reason == "main_thread_exit");
  CHECK(rep.exit_code == 0x55U);
  emu.Shutdown();
}

TEST_CASE(
    "Emulator initializes writable default XAM content_root and profile_root when config leaves "
    "content_root empty",
    "[runtime][xam][sprint7]") {
  // 1. Default empty EmulatorConfig::content_root resolves to a writable host directory so
  //    retail saves (e.g. XamContentCreate with OPEN_ALWAYS) succeed out of the box!
  {
    xello::runtime::Emulator emu;
    xello::runtime::EmulatorConfig cfg{};
    cfg.gpu_backend = xello::runtime::GpuBackendKind::kNull;
    cfg.audio_backend = xello::runtime::AudioBackendKind::kNull;
    cfg.input_backend = xello::runtime::InputBackendKind::kNull;
    cfg.network_backend = xello::runtime::NetworkBackendKind::kNull;
    cfg.enable_vblank_thread = false;
    cfg.enable_audio_pump = false;
    cfg.enable_aot_cache = false;
    REQUIRE(cfg.content_root.empty());
    REQUIRE(cfg.profile_root.empty());

    REQUIRE(emu.Initialize(cfg));
    REQUIRE(emu.kernel_state() != nullptr);
    auto* xam = xello::kernel::xam::FindXamState(*emu.kernel_state());
    REQUIRE(xam != nullptr);

    const fs::path resolved_content = xam->content_manager().content_root();
    const fs::path resolved_profiles = xam->profile_manager().profile_root();
    CHECK_FALSE(resolved_content.empty());
    CHECK_FALSE(resolved_profiles.empty());
    CHECK(fs::is_directory(resolved_content));
    CHECK(fs::is_directory(resolved_profiles));

    xello::kernel::xam::ContentPackageInfo save_info{};
    save_info.device_id = xello::kernel::xam::storage_device_id_hdd;
    save_info.content_type = xello::kernel::xam::content_type_saved_game;
    save_info.title_id = 0x394F07D4U;
    save_info.display_name = "Default Root Save";
    save_info.file_name = "xello_default_root_test_save";

    std::uint32_t disposition = 0U;
    const std::uint32_t create_err = xam->content_manager().CreateContent(
        /*user_index=*/0U, xello::kernel::xam::default_offline_xuid_base, 0x394F07D4U, "save0",
        save_info, xello::kernel::xam::content_flag_open_always, &disposition);
    CHECK(create_err == xello::kernel::xam::x_error_success);
    CHECK(xam->content_manager().CloseContent("save0") == xello::kernel::xam::x_error_success);
    CHECK(xam->content_manager().DeleteContent(xello::kernel::xam::default_offline_xuid_base,
                                               0x394F07D4U,
                                               save_info) == xello::kernel::xam::x_error_success);
    emu.Shutdown();
  }

  // 2. Explicit config.content_root uses content_root / "profiles" by default.
  {
    ScopedTempDir tmp("explicit_content_root");
    xello::runtime::Emulator emu;
    xello::runtime::EmulatorConfig cfg{};
    cfg.gpu_backend = xello::runtime::GpuBackendKind::kNull;
    cfg.audio_backend = xello::runtime::AudioBackendKind::kNull;
    cfg.input_backend = xello::runtime::InputBackendKind::kNull;
    cfg.network_backend = xello::runtime::NetworkBackendKind::kNull;
    cfg.enable_vblank_thread = false;
    cfg.enable_audio_pump = false;
    cfg.enable_aot_cache = false;
    cfg.content_root = tmp.path() / "custom_content";

    REQUIRE(emu.Initialize(cfg));
    auto* xam = xello::kernel::xam::FindXamState(*emu.kernel_state());
    REQUIRE(xam != nullptr);
    CHECK(xam->content_manager().content_root() == cfg.content_root);
    CHECK(xam->profile_manager().profile_root() == (cfg.content_root / "profiles"));
    emu.Shutdown();
  }
}

TEST_CASE(
    "Sprint 8 S7-RT-01 & S7-NET-01: DerivePatchedModuleSha256 folds PatchUserOverrideStore & "
    "dependent XEX modules, and live AOT / NetworkMode toggles execute safely",
    "[runtime][bridge][sprint8]") {
  ScopedTempDir tmp("s8_rt_net_bridge");
  const fs::path patches_dir = tmp.path() / "patches";
  const fs::path overrides_dir = tmp.path() / "patch_overrides";
  const fs::path profiles_dir = tmp.path() / "profiles";
  const fs::path aot_dir = tmp.path() / "aot_cache";
  fs::create_directories(patches_dir);
  fs::create_directories(overrides_dir);
  fs::create_directories(profiles_dir);
  fs::create_directories(aot_dir);

  constexpr std::uint32_t k_tid = 0x584D0088U;
  constexpr std::uint32_t k_dll_tid = 0x584D0089U;
  const std::vector<std::byte> main_xex_bytes = BuildSyntheticPhase9Xex(true, k_tid);
  const std::vector<std::byte> dll_a_bytes = BuildSyntheticPhase9Xex(false, k_dll_tid);
  const std::vector<std::byte> dll_b_bytes = BuildSyntheticPhase9Xex(true, k_dll_tid);

  // 1. Verify DerivePatchedModuleSha256 folds PatchUserOverrideStore & dependent XEX modules.
  {
    xello::memory::Memory mem_a;
    xello::memory::Memory mem_b;
    REQUIRE(mem_a.Initialize());
    REQUIRE(mem_b.Initialize());

    auto mod_main = std::make_unique<xello::kernel::XexModule>();
    auto mod_dep_a = std::make_unique<xello::kernel::XexModule>();
    auto mod_dep_b = std::make_unique<xello::kernel::XexModule>();
    REQUIRE(mod_main->LoadFromBuffer("default.xex", main_xex_bytes, &mem_a).ok());
    REQUIRE(mod_dep_a->LoadFromBuffer("dep_a.xex", dll_a_bytes, &mem_b).ok());
    mem_b.Shutdown();
    REQUIRE(mem_b.Initialize());
    REQUIRE(mod_dep_b->LoadFromBuffer("dep_b.xex", dll_b_bytes, &mem_b).ok());

    WriteTextFile(patches_dir / "584D0088.patch.toml", R"(
title_name = "S7-RT-01 Override Key Test"
title_id = "584D0088"

[[patch]]
name = "Optional Perf Patch"
is_enabled = false

[[patch.be32]]
address = 0x82001000
value = 0x60000000

[[patch]]
name = "Default Active Fix"
is_enabled = true

[[patch.be32]]
address = 0x82001004
value = 0x60000000
)");

    xello::runtime::Patcher patcher_default;
    REQUIRE(patcher_default.LoadDirectoryWithOverrides(patches_dir, overrides_dir).ok);
    const auto sha_default = xello::runtime::Emulator::DerivePatchedModuleSha256(
        *mod_main, patcher_default, overrides_dir);

    REQUIRE(xello::runtime::PatchUserOverrideStore::SetPatchEnabled(overrides_dir, k_tid,
                                                                    "Optional Perf Patch", true));
    const auto sha_override_on = xello::runtime::Emulator::DerivePatchedModuleSha256(
        *mod_main, patcher_default, overrides_dir);
    CHECK(sha_override_on != sha_default);

    REQUIRE(xello::runtime::PatchUserOverrideStore::SetPatchEnabled(overrides_dir, k_tid,
                                                                    "Default Active Fix", false));
    const auto sha_override_off = xello::runtime::Emulator::DerivePatchedModuleSha256(
        *mod_main, patcher_default, overrides_dir);
    CHECK(sha_override_off != sha_override_on);
    CHECK(sha_override_off != sha_default);

    std::vector<std::unique_ptr<xello::kernel::XexModule>> mods_with_a;
    mods_with_a.push_back(std::move(mod_main));
    mods_with_a.push_back(std::move(mod_dep_a));
    const auto sha_with_dep_a = xello::runtime::Emulator::DerivePatchedModuleSha256(
        *mods_with_a[0], patcher_default, overrides_dir, mods_with_a);
    CHECK(sha_with_dep_a != sha_override_off);

    mods_with_a[1] = std::move(mod_dep_b);
    const auto sha_with_dep_b = xello::runtime::Emulator::DerivePatchedModuleSha256(
        *mods_with_a[0], patcher_default, overrides_dir, mods_with_a);
    CHECK(sha_with_dep_b != sha_with_dep_a);

    REQUIRE(xello::runtime::PatchUserOverrideStore::ResetOverrides(overrides_dir, k_tid));
  }

  // 2. Live AOT true -> false -> true toggle and NetworkMode toggle during active RUNNING session!
  auto& cvars = xello::base::CVarRegistry::Instance();
  xello::cpu::aot::RegisterAotCVars();
  xello::net::RegisterNetworkCVars();
  const std::string prev_aot_dir = cvars.Get<std::string>("cpu.aot_cache_dir").value_or("");
  (void)cvars.Set<std::string>("cpu.aot_cache_dir", aot_dir.string(),
                               xello::base::CVarSource::kRuntimeOverride);
  (void)cvars.Set<bool>("net.bonjour_enabled", false, xello::base::CVarSource::kRuntimeOverride);

  const fs::path loop_xex = tmp.path() / "loop_s8.xex";
  WriteBinaryFile(loop_xex, main_xex_bytes);

  XelloEngine* engine = xello_engine_create();
  REQUIRE(engine != nullptr);
  CHECK(xello_engine_set_network_mode(nullptr, XELLO_NETWORK_MODE_SYSTEM_LINK) != 0);
  CHECK(xello_engine_get_network_mode(nullptr) == XELLO_NETWORK_MODE_OFFLINE);
  CHECK(xello_engine_set_network_mode(engine, static_cast<XelloNetworkMode>(99)) != 0);

  REQUIRE(xello_engine_set_patch_overrides_dir(engine, overrides_dir.c_str()) == 0);
  REQUIRE(xello_engine_set_aot_cache_enabled_ex(engine, 1U, 0U) == 0);
  REQUIRE(xello_engine_set_network_mode_ex(engine, XELLO_NETWORK_MODE_OFFLINE, 0U) == 0);
  CHECK(xello_engine_get_network_mode(engine) == XELLO_NETWORK_MODE_OFFLINE);

  REQUIRE(xello_engine_launch_title_async(engine, loop_xex.c_str(), profiles_dir.c_str(),
                                          patches_dir.c_str()) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));

  REQUIRE(xello_engine_set_aot_cache_enabled_ex(engine, 0U, 1U) == 0);
  CHECK(xello_engine_get_aot_cache_enabled(engine) == 0U);
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  CHECK(xello_engine_get_session_state(engine) == XELLO_SESSION_RUNNING);

  REQUIRE(xello_engine_set_aot_cache_enabled_ex(engine, 1U, 1U) == 0);
  CHECK(xello_engine_get_aot_cache_enabled(engine) == 1U);
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  CHECK(xello_engine_get_session_state(engine) == XELLO_SESSION_RUNNING);

  REQUIRE(xello_engine_set_network_mode_ex(engine, XELLO_NETWORK_MODE_SYSTEM_LINK, 1U) == 0);
  CHECK(xello_engine_get_network_mode(engine) == XELLO_NETWORK_MODE_SYSTEM_LINK);
  REQUIRE(xello_engine_set_network_mode_ex(engine, XELLO_NETWORK_MODE_OFFLINE, 1U) == 0);
  CHECK(xello_engine_get_network_mode(engine) == XELLO_NETWORK_MODE_OFFLINE);

  REQUIRE(xello_engine_stop(engine) == 0);
  CHECK(xello_engine_get_session_state(engine) == XELLO_SESSION_IDLE);
  xello_engine_destroy(engine);

  (void)cvars.Set<std::string>("cpu.aot_cache_dir", prev_aot_dir,
                               xello::base::CVarSource::kRuntimeOverride);
  (void)cvars.Set<bool>("net.bonjour_enabled", true, xello::base::CVarSource::kRuntimeOverride);
  (void)cvars.Set<std::string>("net.mode", std::string("offline"),
                               xello::base::CVarSource::kRuntimeOverride);
}

namespace {

[[nodiscard]] constexpr std::uint32_t PpcLis(std::uint32_t rd, std::int16_t simm) noexcept {
  return (15U << 26U) | ((rd & 31U) << 21U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(simm));
}

[[nodiscard]] constexpr std::uint32_t PpcOri(std::uint32_t ra, std::uint32_t rs,
                                             std::uint16_t uimm) noexcept {
  return (24U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(uimm);
}

[[nodiscard]] constexpr std::uint32_t PpcLwz(std::uint32_t rd, std::uint32_t ra,
                                             std::int16_t d16) noexcept {
  return (32U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(d16));
}

[[nodiscard]] constexpr std::uint32_t PpcStw(std::uint32_t rs, std::uint32_t ra,
                                             std::int16_t d16) noexcept {
  return (36U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(d16));
}

[[nodiscard]] constexpr std::uint32_t PpcStwu(std::uint32_t rs, std::uint32_t ra,
                                              std::int16_t d16) noexcept {
  return (37U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(d16));
}

[[nodiscard]] constexpr std::uint32_t PpcCmpw(std::uint32_t ra, std::uint32_t rb) noexcept {
  return (31U << 26U) | ((ra & 31U) << 16U) | ((rb & 31U) << 11U);
}

[[nodiscard]] constexpr std::uint32_t PpcBeq(std::uint32_t pc, std::uint32_t target) noexcept {
  return (16U << 26U) | (12U << 21U) | (2U << 16U) | ((target - pc) & 0xFFFCU);
}

constexpr std::uint32_t k_disc_probe_data_va = 0x82004000U;
constexpr std::uint32_t k_disc_probe_magic_va = k_disc_probe_data_va + 0x58U;
constexpr std::uint32_t k_disc_probe_count_va = k_disc_probe_data_va + 0x5CU;

// Builds a synthetic XEX2 guest executable whose main loop repeatedly calls
// xboxkrnl.exe!NtOpenFile + NtReadFile + NtClose on "d:\disc_marker.bin" alongside VdSwap,
// publishing the latest 4-byte big-endian marker to k_disc_probe_magic_va and incrementing
// k_disc_probe_count_va. When `exit_on_magic != 0`, exits cleanly once that marker is observed.
[[nodiscard]] std::vector<std::byte> BuildSyntheticDiscPollingXex(
    std::uint32_t exit_on_magic, std::uint32_t title_id = 0x584D0099U) {
  std::vector<std::byte> pe(k_img_size, std::byte{0});
  auto* pe_u8 = reinterpret_cast<std::uint8_t*>(pe.data());

  StoreLittleEndian<std::uint16_t>(pe_u8 + 0x00U, 0x5A4DU);
  constexpr std::uint32_t k_pe_off = 0x80U;
  StoreLittleEndian<std::uint32_t>(pe_u8 + 0x3CU, k_pe_off);
  StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_off, 0x00004550U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 4U, 0x01F2U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 6U, 4U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 20U, 0xE0U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 22U, 0x0102U);

  const std::size_t opt_off = k_pe_off + 24U;
  StoreLittleEndian<std::uint16_t>(pe_u8 + opt_off + 0U, 0x010BU);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 16U, k_main_rva);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 28U, k_img_base);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 56U, k_img_size);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 92U, 16U);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 0U, 0x5000U);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 4U, 16U);

  const auto write_sec = [&](std::size_t idx, std::string_view name, std::uint32_t va,
                             std::uint32_t sz, std::uint32_t chars) {
    std::uint8_t* s = pe_u8 + opt_off + 0xE0U + (idx * 40U);
    std::copy_n(reinterpret_cast<const std::uint8_t*>(name.data()),
                std::min<std::size_t>(name.size(), 8U), s);
    StoreLittleEndian<std::uint32_t>(s + 8U, sz);
    StoreLittleEndian<std::uint32_t>(s + 12U, va);
    StoreLittleEndian<std::uint32_t>(s + 16U, sz);
    StoreLittleEndian<std::uint32_t>(s + 20U, va);
    StoreLittleEndian<std::uint32_t>(s + 36U, chars);
  };
  write_sec(0U, ".text", 0x1000U, 0x2000U, 0x60000020U);
  write_sec(1U, ".rdata", 0x3000U, 0x1000U, 0x40000040U);
  write_sec(2U, ".data", 0x4000U, 0x1000U, 0xC0000040U);
  write_sec(3U, ".pdata", 0x5000U, 0x1000U, 0x40000040U);

  // Static .data block at 0x82004000: ANSI_STRING + OBJECT_ATTRIBUTES for "d:\disc_marker.bin".
  constexpr std::string_view k_marker_path = "d:\\disc_marker.bin";
  std::memcpy(pe_u8 + 0x4000U, k_marker_path.data(), k_marker_path.size());
  StoreBigEndian<std::uint16_t>(pe_u8 + 0x4020U, static_cast<std::uint16_t>(k_marker_path.size()));
  StoreBigEndian<std::uint16_t>(pe_u8 + 0x4022U,
                                static_cast<std::uint16_t>(k_marker_path.size() + 1U));
  StoreBigEndian<std::uint32_t>(pe_u8 + 0x4024U, k_disc_probe_data_va);
  StoreBigEndian<std::uint32_t>(pe_u8 + 0x4028U, 0U);
  StoreBigEndian<std::uint32_t>(pe_u8 + 0x402CU, k_disc_probe_data_va + 0x20U);
  StoreBigEndian<std::uint32_t>(pe_u8 + 0x4030U, 0x00000040U);

  // Spin helper at k_helper_va.
  std::vector<std::uint32_t> helper_words;
  helper_words.push_back(PpcAddi(9U, 0U, 1500));
  const std::uint32_t spin_pc = k_helper_va + static_cast<std::uint32_t>(helper_words.size() * 4U);
  helper_words.push_back(PpcAddi(9U, 9U, -1));
  helper_words.push_back(PpcCmpwi(9U, 0));
  helper_words.push_back(
      PpcBne(k_helper_va + static_cast<std::uint32_t>(helper_words.size() * 4U), spin_pc));
  helper_words.push_back(k_ppc_blr);
  for (std::size_t i = 0U; i < helper_words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(pe_u8 + k_helper_rva + (i * 4U), helper_words[i]);
  }

  constexpr std::uint32_t k_nt_open_thunk_va = k_img_base + 0x2000U;
  constexpr std::uint32_t k_nt_read_thunk_va = k_img_base + 0x2010U;
  constexpr std::uint32_t k_nt_close_thunk_va = k_img_base + 0x2020U;
  constexpr std::uint32_t k_swap_thunk_va = k_img_base + 0x2030U;

  std::vector<std::uint32_t> main_words;
  const auto cur_pc = [&]() {
    return k_main_va + static_cast<std::uint32_t>(main_words.size() * 4U);
  };

  main_words.push_back(PpcMflr(20U));
  main_words.push_back(PpcStwu(1U, 1U, -0x80));
  main_words.push_back(PpcLis(21U, static_cast<std::int16_t>(0x8200U)));
  main_words.push_back(PpcOri(21U, 21U, 0x4000U));
  main_words.push_back(PpcLis(22U, static_cast<std::int16_t>(exit_on_magic >> 16U)));
  main_words.push_back(PpcOri(22U, 22U, static_cast<std::uint16_t>(exit_on_magic & 0xFFFFU)));

  const std::uint32_t loop_pc = cur_pc();
  main_words.push_back(PpcAddi(3U, 0U, 0));
  main_words.push_back(PpcStw(3U, 21U, 0x50));  // read_buf = 0

  // NtOpenFile(&handle_slot, GENERIC_READ | SYNCHRONIZE, &obj_attr, &iosb, FILE_SHARE_READ, 0x60)
  main_words.push_back(PpcAddi(3U, 21U, 0x38));
  main_words.push_back(PpcLis(4U, static_cast<std::int16_t>(0x8010U)));
  main_words.push_back(PpcAddi(5U, 21U, 0x28));
  main_words.push_back(PpcAddi(6U, 21U, 0x40));
  main_words.push_back(PpcAddi(7U, 0U, 1));
  main_words.push_back(PpcAddi(8U, 0U, 0x60));
  main_words.push_back(PpcBl(cur_pc(), k_nt_open_thunk_va));
  main_words.push_back(PpcCmpwi(3U, 0));
  const std::size_t skip_open_fail_idx = main_words.size();
  main_words.push_back(0U);  // Patched to bne after_io_pc

  main_words.push_back(PpcLwz(23U, 21U, 0x38));  // r23 = opened handle
  main_words.push_back(PpcOri(3U, 23U, 0U));
  main_words.push_back(PpcAddi(4U, 0U, 0));
  main_words.push_back(PpcAddi(5U, 0U, 0));
  main_words.push_back(PpcAddi(6U, 0U, 0));
  main_words.push_back(PpcAddi(7U, 21U, 0x40));  // &iosb
  main_words.push_back(PpcAddi(8U, 21U, 0x50));  // &read_buf
  main_words.push_back(PpcAddi(9U, 0U, 4));
  main_words.push_back(PpcAddi(10U, 0U, 0));
  main_words.push_back(PpcBl(cur_pc(), k_nt_read_thunk_va));
  main_words.push_back(PpcOri(24U, 3U, 0U));  // r24 = NtReadFile status

  main_words.push_back(PpcOri(3U, 23U, 0U));
  main_words.push_back(PpcBl(cur_pc(), k_nt_close_thunk_va));

  main_words.push_back(PpcCmpwi(24U, 0));
  const std::size_t skip_read_fail_idx = main_words.size();
  main_words.push_back(0U);  // Patched to bne after_io_pc

  main_words.push_back(PpcLwz(25U, 21U, 0x50));
  main_words.push_back(PpcStw(25U, 21U, 0x58));  // last_observed_magic = read_buf
  main_words.push_back(PpcLwz(11U, 21U, 0x5C));
  main_words.push_back(PpcAddi(11U, 11U, 1));
  main_words.push_back(PpcStw(11U, 21U, 0x5C));  // ++read_success_count

  const std::uint32_t after_io_pc = cur_pc();
  main_words[skip_open_fail_idx] =
      PpcBne(k_main_va + static_cast<std::uint32_t>(skip_open_fail_idx * 4U), after_io_pc);
  main_words[skip_read_fail_idx] =
      PpcBne(k_main_va + static_cast<std::uint32_t>(skip_read_fail_idx * 4U), after_io_pc);

  main_words.push_back(PpcAddi(3U, 0U, 0));
  main_words.push_back(PpcAddi(4U, 0U, 0));
  main_words.push_back(PpcAddi(5U, 0U, 0));
  main_words.push_back(PpcAddi(6U, 0U, 0));
  main_words.push_back(PpcBl(cur_pc(), k_swap_thunk_va));
  main_words.push_back(PpcBl(cur_pc(), k_helper_va));

  main_words.push_back(PpcCmpwi(22U, 0));
  main_words.push_back(PpcBeq(cur_pc(), loop_pc));
  main_words.push_back(PpcLwz(25U, 21U, 0x58));
  main_words.push_back(PpcCmpw(25U, 22U));
  main_words.push_back(PpcBne(cur_pc(), loop_pc));

  main_words.push_back(PpcOri(3U, 25U, 0U));
  main_words.push_back(PpcAddi(1U, 1U, 0x80));
  main_words.push_back(PpcMtlr(20U));
  main_words.push_back(k_ppc_blr);

  for (std::size_t i = 0U; i < main_words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(pe_u8 + k_main_rva + (i * 4U), main_words[i]);
  }

  const auto write_pdata = [&](std::size_t idx, std::uint32_t va, std::uint32_t insn_count) {
    std::uint8_t* p = pe_u8 + 0x5000U + (idx * 8U);
    StoreBigEndian<std::uint32_t>(p + 0U, va);
    StoreBigEndian<std::uint32_t>(p + 4U, 1U | ((insn_count & 0x3FFFFFU) << 8U) | (1U << 30U));
  };
  write_pdata(0U, k_main_va, static_cast<std::uint32_t>(main_words.size()));
  write_pdata(1U, k_helper_va, static_cast<std::uint32_t>(helper_words.size()));

  struct ImportDef {
    std::uint16_t ordinal;
    std::uint32_t iat_rva;
    std::uint32_t thunk_rva;
  };
  constexpr std::array<ImportDef, 4> k_imports = {{
      {.ordinal = 0x00DFU, .iat_rva = 0x3000U, .thunk_rva = 0x2000U},
      {.ordinal = 0x00F0U, .iat_rva = 0x3004U, .thunk_rva = 0x2010U},
      {.ordinal = 0x00CFU, .iat_rva = 0x3008U, .thunk_rva = 0x2020U},
      {.ordinal = 0x025BU, .iat_rva = 0x300CU, .thunk_rva = 0x2030U},
  }};
  for (const ImportDef& imp : k_imports) {
    StoreBigEndian<std::uint32_t>(pe_u8 + imp.iat_rva, (0x00U << 24U) | imp.ordinal);
    StoreBigEndian<std::uint32_t>(pe_u8 + imp.thunk_rva, (0x01U << 24U) | imp.ordinal);
  }

  std::vector<std::byte> hdr;
  const auto append_zeros = [&](std::size_t n) -> std::size_t {
    const std::size_t off = hdr.size();
    hdr.resize(off + n, std::byte{0});
    return off;
  };
  const auto align_hdr = [&](std::size_t align) {
    hdr.resize(AlignUp<std::size_t>(hdr.size(), align), std::byte{0});
  };

  constexpr std::uint32_t k_opt_count = 7U;
  (void)append_zeros(sizeof(Xex2RawHeader) + (k_opt_count * sizeof(Xex2RawOptHeader)));
  std::vector<Xex2OptHeader> opts;
  const auto add_opt = [&](Xex2OptHeaderKey key, std::uint32_t val) {
    opts.push_back(Xex2OptHeader{.key = static_cast<std::uint32_t>(key), .value = val});
  };

  align_hdr(4U);
  const auto fmt_off = static_cast<std::uint32_t>(append_zeros(8U));
  StoreBigEndian<std::uint32_t>(hdr.data() + fmt_off + 0U, 8U);
  add_opt(Xex2OptHeaderKey::kBaseFileFormat, fmt_off);
  add_opt(Xex2OptHeaderKey::kEntryPoint, k_main_va);
  add_opt(Xex2OptHeaderKey::kImageBaseAddress, k_img_base);
  add_opt(Xex2OptHeaderKey::kDefaultStackSize, 0x10000U);

  align_hdr(4U);
  const auto exec_off = static_cast<std::uint32_t>(append_zeros(sizeof(Xex2RawExecutionInfo)));
  auto* exec_raw = reinterpret_cast<Xex2RawExecutionInfo*>(hdr.data() + exec_off);
  exec_raw->media_id = k_phase9_media_id;
  exec_raw->title_id = title_id;
  exec_raw->disc_number = 1U;
  exec_raw->disc_count = 2U;
  add_opt(Xex2OptHeaderKey::kExecutionInfo, exec_off);

  align_hdr(4U);
  const auto pe_name_off = static_cast<std::uint32_t>(hdr.size());
  constexpr std::string_view pe_name = "disc_swap_probe.exe";
  const auto pe_name_sz =
      AlignUp<std::uint32_t>(static_cast<std::uint32_t>(4U + pe_name.size() + 1U), 4U);
  (void)append_zeros(pe_name_sz);
  StoreBigEndian<std::uint32_t>(hdr.data() + pe_name_off, pe_name_sz);
  std::memcpy(hdr.data() + pe_name_off + 4U, pe_name.data(), pe_name.size());
  add_opt(Xex2OptHeaderKey::kOriginalPeName, pe_name_off);

  align_hdr(4U);
  const auto imp_off = static_cast<std::uint32_t>(hdr.size());
  constexpr std::string_view k_lib_name = "xboxkrnl.exe";
  const auto str_tbl_sz = AlignUp<std::size_t>(k_lib_name.size() + 1U, 4U);
  const std::uint32_t ver_raw = (2U << 28U) | (17559U << 8U);
  constexpr auto k_rec_count = static_cast<std::uint16_t>(k_imports.size() * 2U);
  const std::uint32_t entry_sz = 0x28U + (static_cast<std::uint32_t>(k_rec_count) * 4U);
  const std::uint32_t imp_total = 12U + static_cast<std::uint32_t>(str_tbl_sz) + entry_sz;
  (void)append_zeros(imp_total);
  StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 0U, imp_total);
  StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 4U, static_cast<std::uint32_t>(str_tbl_sz));
  StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 8U, 1U);
  std::memcpy(hdr.data() + imp_off + 12U, k_lib_name.data(), k_lib_name.size() + 1U);
  const std::size_t lib_off = imp_off + 12U + str_tbl_sz;
  StoreBigEndian<std::uint32_t>(hdr.data() + lib_off + 0x00U, entry_sz);
  StoreBigEndian<std::uint32_t>(hdr.data() + lib_off + 0x1CU, ver_raw);
  StoreBigEndian<std::uint32_t>(hdr.data() + lib_off + 0x20U, ver_raw);
  StoreBigEndian<std::uint16_t>(hdr.data() + lib_off + 0x24U, 0U);
  StoreBigEndian<std::uint16_t>(hdr.data() + lib_off + 0x26U, k_rec_count);
  for (std::size_t i = 0U; i < k_imports.size(); ++i) {
    StoreBigEndian<std::uint32_t>(hdr.data() + lib_off + 0x28U + (i * 8U) + 0U,
                                  k_img_base + k_imports[i].iat_rva);
    StoreBigEndian<std::uint32_t>(hdr.data() + lib_off + 0x28U + (i * 8U) + 4U,
                                  k_img_base + k_imports[i].thunk_rva);
  }
  add_opt(Xex2OptHeaderKey::kImportLibraries, imp_off);

  align_hdr(16U);
  const auto sec_off = static_cast<std::uint32_t>(append_zeros(sizeof(Xex2RawSecurityInfo)));
  auto* sec_raw = reinterpret_cast<Xex2RawSecurityInfo*>(hdr.data() + sec_off);
  sec_raw->header_size = static_cast<std::uint32_t>(sizeof(Xex2RawSecurityInfo));
  sec_raw->image_size = k_img_size;
  sec_raw->load_address = k_img_base;
  sec_raw->import_table_count = 1U;

  align_hdr(16U);
  const auto pe_data_off = static_cast<std::uint32_t>(hdr.size());

  auto* xex_raw = reinterpret_cast<Xex2RawHeader*>(hdr.data());
  xex_raw->magic = kXex2Magic;
  xex_raw->module_flags = static_cast<std::uint32_t>(Xex2ModuleFlags::kTitle);
  xex_raw->pe_data_offset = pe_data_off;
  xex_raw->security_offset = sec_off;
  xex_raw->header_count = static_cast<std::uint32_t>(opts.size());

  auto* raw_opts = reinterpret_cast<Xex2RawOptHeader*>(hdr.data() + sizeof(Xex2RawHeader));
  for (std::size_t i = 0U; i < opts.size(); ++i) {
    raw_opts[i].key = opts[i].key;
    raw_opts[i].value = opts[i].value;
  }

  std::vector<std::byte> xex;
  xex.reserve(hdr.size() + pe.size());
  xex.insert(xex.end(), hdr.begin(), hdr.end());
  xex.insert(xex.end(), pe.begin(), pe.end());
  return xex;
}

// Builds a minimal valid trimmed GDFX XISO image containing a single root file (`disc_marker.bin`).
[[nodiscard]] std::vector<std::byte> BuildMinimalSingleFileXiso(std::string_view file_name,
                                                                std::string_view payload) {
  constexpr std::size_t k_sector_size = 2048U;
  constexpr std::uint32_t k_root_sector = 34U;
  constexpr std::uint32_t k_file_sector = 35U;
  constexpr std::size_t k_total_sectors = 38U;
  std::vector<std::byte> img(k_total_sectors * k_sector_size, std::byte{0});

  // GDFX Volume Descriptor at 0x10000 (sector 32).
  constexpr std::string_view k_magic = "MICROSOFT*XBOX*MEDIA";
  std::uint8_t* vd = reinterpret_cast<std::uint8_t*>(img.data()) + 0x10000U;
  std::memcpy(vd + 0U, k_magic.data(), k_magic.size());
  StoreLittleEndian<std::uint32_t>(vd + 20U, k_root_sector);
  StoreLittleEndian<std::uint32_t>(vd + 24U, static_cast<std::uint32_t>(k_sector_size));
  std::memcpy(vd + 0x7EC, k_magic.data(), k_magic.size());

  // Single directory entry in root sector 34.
  std::uint8_t* root =
      reinterpret_cast<std::uint8_t*>(img.data()) + (k_root_sector * k_sector_size);
  std::memset(root, 0xFF, k_sector_size);
  StoreLittleEndian<std::uint16_t>(root + 0U, 0xFFFFU);
  StoreLittleEndian<std::uint16_t>(root + 2U, 0xFFFFU);
  StoreLittleEndian<std::uint32_t>(root + 4U, k_file_sector);
  StoreLittleEndian<std::uint32_t>(root + 8U, static_cast<std::uint32_t>(payload.size()));
  root[12U] = 0x01U;  // Read-only file attribute
  root[13U] = static_cast<std::uint8_t>(file_name.size());
  std::memcpy(root + 14U, file_name.data(), file_name.size());

  // File payload at sector 35.
  std::uint8_t* data_dst =
      reinterpret_cast<std::uint8_t*>(img.data()) + (k_file_sector * k_sector_size);
  if (!payload.empty()) {
    std::memcpy(data_dst, payload.data(), payload.size());
  }
  return img;
}

}  // namespace

TEST_CASE(
    "Sprint 9 Track 4: 16 GiB vs 32 GiB UMA budget scaling, live Emulator::SwapDisc under "
    "SharedLifecycleLock, and C99 xello_engine_swap_disc guest NtOpenFile/NtReadFile visibility",
    "[runtime][bridge][emulator][sprint9]") {
  constexpr std::uint64_t k_gib = 1024ULL * 1024ULL * 1024ULL;
  constexpr std::uint32_t k_magic_dsc1 = 0x44534331U;  // "DSC1"
  constexpr std::uint32_t k_magic_dsc2 = 0x44534332U;  // "DSC2"
  constexpr std::uint32_t k_magic_iso3 = 0x49534F33U;  // "ISO3"

  // 1. Verify UMA-aware texture_cache_budget_mib scaling across RecommendHostTierDefaults & C99
  // ABI.
  xello::runtime::HostCapabilityProbe m6_probe{};
  m6_probe.has_metal4_gpu = true;
  m6_probe.supports_apple9 = true;
  m6_probe.supports_apple10 = true;
  m6_probe.supports_apple11 = true;
  m6_probe.supports_metal4 = true;
  m6_probe.supports_metalfx4 = true;
  m6_probe.feat_rpres = true;
  m6_probe.feat_afp = true;
  m6_probe.feat_cssc = true;
  m6_probe.super_cores = 2U;
  m6_probe.performance_cores = 4U;
  m6_probe.efficiency_cores = 6U;
  m6_probe.total_physical_cpus = 12U;

  m6_probe.unified_memory_bytes = 8ULL * k_gib;
  CHECK(xello::runtime::RecommendHostTierDefaults(m6_probe).texture_cache_budget_mib == 768ULL);
  CHECK(xello_recommend_texture_cache_budget_mib(8ULL * k_gib) == 768ULL);
  CHECK(xello_recommend_texture_cache_budget_mib(12ULL * k_gib) == 768ULL);

  m6_probe.unified_memory_bytes = 16ULL * k_gib;
  CHECK(xello::runtime::RecommendHostTierDefaults(m6_probe).texture_cache_budget_mib == 1536ULL);
  CHECK(xello_recommend_texture_cache_budget_mib(16ULL * k_gib) == 1536ULL);
  CHECK(xello_recommend_texture_cache_budget_mib(20ULL * k_gib) == 1536ULL);

  m6_probe.unified_memory_bytes = 24ULL * k_gib;
  CHECK(xello::runtime::RecommendHostTierDefaults(m6_probe).texture_cache_budget_mib == 2048ULL);
  CHECK(xello_recommend_texture_cache_budget_mib(24ULL * k_gib) == 2048ULL);
  CHECK(xello_recommend_texture_cache_budget_mib(28ULL * k_gib) == 2048ULL);

  m6_probe.unified_memory_bytes = 32ULL * k_gib;
  CHECK(xello::runtime::RecommendHostTierDefaults(m6_probe).texture_cache_budget_mib == 3072ULL);
  CHECK(xello_recommend_texture_cache_budget_mib(32ULL * k_gib) == 3072ULL);
  CHECK(xello_recommend_texture_cache_budget_mib(64ULL * k_gib) == 3072ULL);

  ScopedTempDir tmp("sprint9_disc_swap");
  const fs::path disc1_dir = tmp.path() / "Disc1";
  const fs::path disc2_dir = tmp.path() / "Disc2";
  const fs::path disc3_iso = tmp.path() / "Disc3.iso";
  const fs::path bad_file = tmp.path() / "not_a_disc.bin";
  fs::create_directories(disc1_dir);
  fs::create_directories(disc2_dir);

  WriteBinaryFile(disc1_dir / "default.xex", BuildSyntheticDiscPollingXex(/*exit_on_magic=*/0U));
  WriteTextFile(disc1_dir / "disc_marker.bin", "DSC1");
  WriteTextFile(disc2_dir / "disc_marker.bin", "DSC2");
  WriteBinaryFile(disc3_iso, BuildMinimalSingleFileXiso("disc_marker.bin", "ISO3"));
  WriteTextFile(bad_file, "NOT_AN_XBOX360_CONTAINER");

  // 2. Live Emulator::SwapDisc WHILE ExecuteLoadedTitle holds SharedLifecycleLock (zero deadlock!).
  {
    xello::runtime::Emulator uninit_emu;
    std::string uninit_err;
    CHECK_FALSE(uninit_emu.SwapDisc(disc2_dir, &uninit_err));
    CHECK(uninit_err == "emulator_not_initialized");
    CHECK(uninit_emu.DiscSwapGeneration() == 0U);
    CHECK(uninit_emu.ActiveDiscPath().empty());

    xello::runtime::Emulator emu;
    xello::runtime::EmulatorConfig cfg{};
    cfg.gpu_backend = xello::runtime::GpuBackendKind::kNull;
    cfg.audio_backend = xello::runtime::AudioBackendKind::kNull;
    cfg.input_backend = xello::runtime::InputBackendKind::kNull;
    cfg.network_backend = xello::runtime::NetworkBackendKind::kNull;
    cfg.enable_vblank_thread = false;
    cfg.enable_audio_pump = false;
    cfg.enable_aot_cache = false;
    cfg.content_root = tmp.path() / "content";
    REQUIRE(emu.Initialize(cfg));

    xello::runtime::BootReport boot_rep{};
    std::thread runner([&]() { boot_rep = emu.LaunchTitle(disc1_dir, /*run_timeout_ms=*/15000U); });

    const auto wait_for_guest_magic = [&](std::uint32_t expected_magic) -> bool {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
      while (std::chrono::steady_clock::now() < deadline) {
        xello::runtime::Emulator::ScopedSharedLifecycleLock obs_lock(emu);
        if (emu.memory() != nullptr && emu.memory()->IsInitialized() &&
            emu.memory()->shadow_page_table().LoadAddress(k_disc_probe_magic_va).IsReadable()) {
          const auto cur_magic = emu.memory()->Read<std::uint32_t>(k_disc_probe_magic_va);
          const auto cur_count = emu.memory()->Read<std::uint32_t>(k_disc_probe_count_va);
          if (cur_magic == expected_magic && cur_count >= 2U) {
            return true;
          }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      return false;
    };

    REQUIRE(wait_for_guest_magic(k_magic_dsc1));
    CHECK(emu.DiscSwapGeneration() == 0U);
    CHECK(emu.ActiveDiscPath() == disc1_dir.string());

    // Swap to Disc 2 directory while guest thread is actively running in ExecuteLoadedTitle!
    std::string swap_err;
    REQUIRE(emu.SwapDisc(disc2_dir, &swap_err));
    CHECK(swap_err.empty());
    CHECK(emu.DiscSwapGeneration() == 1U);
    CHECK(emu.ActiveDiscPath() == disc2_dir.string());
    REQUIRE(wait_for_guest_magic(k_magic_dsc2));

    // Swap to trimmed GDFX XISO image (.iso) while guest thread is still actively running!
    REQUIRE(emu.SwapDisc(disc3_iso, &swap_err));
    CHECK(swap_err.empty());
    CHECK(emu.DiscSwapGeneration() == 2U);
    CHECK(emu.ActiveDiscPath() == disc3_iso.string());
    REQUIRE(wait_for_guest_magic(k_magic_iso3));

    // Also verify re-entrant SwapDisc inside ScopedSharedLifecycleLock & clean error preservation!
    {
      xello::runtime::Emulator::ScopedSharedLifecycleLock reentrant_guard(emu);
      CHECK_FALSE(emu.SwapDisc(fs::path{}, &swap_err));
      CHECK(swap_err == "empty_disc_path");
      CHECK_FALSE(emu.SwapDisc(tmp.path() / "missing_disc.iso", &swap_err));
      CHECK(swap_err.find("disc_not_found") != std::string::npos);
      CHECK_FALSE(emu.SwapDisc(bad_file, &swap_err));
      CHECK(swap_err.find("invalid_disc_format") != std::string::npos);
      CHECK(emu.DiscSwapGeneration() == 2U);
      CHECK(emu.ActiveDiscPath() == disc3_iso.string());

      REQUIRE(emu.SwapDisc(disc1_dir, &swap_err));
      CHECK(emu.DiscSwapGeneration() == 3U);
      CHECK(emu.ActiveDiscPath() == disc1_dir.string());
    }
    REQUIRE(wait_for_guest_magic(k_magic_dsc1));
    CHECK(emu.kernel_state()->object_table().ActiveHandleCount() <= 1U);

    emu.Shutdown();
    runner.join();
    CHECK(emu.kernel_state() == nullptr);
    CHECK(boot_rep.ok);
    CHECK_FALSE(boot_rep.crashed);
    CHECK(emu.DiscSwapGeneration() == 0U);
    CHECK(emu.ActiveDiscPath().empty());
  }

  // 3. C99 XelloBridge xello_engine_swap_disc & xello_engine_get_disc_swap_generation end-to-end.
  {
    CHECK(xello_engine_swap_disc(nullptr, disc2_dir.c_str()) < 0);
    CHECK(xello_engine_get_disc_swap_generation(nullptr) == 0ULL);

    XelloEngine* engine = xello_engine_create();
    REQUIRE(engine != nullptr);

    XelloRuntimeSnapshot snap{};
    CHECK(xello_engine_get_disc_swap_generation(engine) == 0ULL);
    CHECK(xello_engine_swap_disc(engine, nullptr) < 0);
    REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
    CHECK(std::string_view(snap.last_error) == "empty_disc_path");

    CHECK(xello_engine_swap_disc(engine, disc2_dir.c_str()) < 0);
    REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
    CHECK(std::string_view(snap.last_error) == "no_active_session");

    const fs::path bridge_disc1 = tmp.path() / "BridgeDisc1";
    fs::create_directories(bridge_disc1);
    // Guest stays RUNNING while polling "DSC1" until "ISO3" is mounted via xello_engine_swap_disc!
    WriteBinaryFile(bridge_disc1 / "default.xex",
                    BuildSyntheticDiscPollingXex(/*exit_on_magic=*/k_magic_iso3));
    WriteTextFile(bridge_disc1 / "disc_marker.bin", "DSC1");

    REQUIRE(xello_engine_launch_title_async(engine, bridge_disc1.c_str(), nullptr, nullptr) == 0);
    REQUIRE(WaitForState(engine, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));

    const auto swap_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(3000);
    while (std::chrono::steady_clock::now() < swap_deadline) {
      REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
      if (snap.frame_count >= 3ULL) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(snap.state == XELLO_SESSION_RUNNING);
    CHECK(xello_engine_get_disc_swap_generation(engine) == 0ULL);

    // Invalid disc swap during RUNNING fails cleanly with last_error without killing the session.
    CHECK(xello_engine_swap_disc(engine, bad_file.c_str()) < 0);
    REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
    CHECK(snap.state == XELLO_SESSION_RUNNING);
    CHECK(std::string_view(snap.last_error).find("invalid_disc_format") != std::string_view::npos);
    CHECK(xello_engine_get_disc_swap_generation(engine) == 0ULL);

    // Swap to Disc 2 ("DSC2" != "ISO3") -> generation becomes 1, guest keeps running!
    REQUIRE(xello_engine_swap_disc(engine, disc2_dir.c_str()) == 0);
    CHECK(xello_engine_get_disc_swap_generation(engine) == 1ULL);
    REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
    CHECK(std::string_view(snap.last_error).empty());
    CHECK(snap.state == XELLO_SESSION_RUNNING);

    // Swap to Disc 3 ("ISO3") -> guest NtOpenFile/NtReadFile sees "ISO3" and exits cleanly to IDLE!
    REQUIRE(xello_engine_swap_disc(engine, disc3_iso.c_str()) == 0);
    REQUIRE(WaitForState(engine, XELLO_SESSION_IDLE, std::chrono::milliseconds(5000)));
    REQUIRE(xello_engine_get_runtime_snapshot(engine, &snap) == 0);
    CHECK(snap.state == XELLO_SESSION_IDLE);
    CHECK(std::string_view(snap.last_error).empty());

    xello_engine_destroy(engine);
  }
}

TEST_CASE(
    "Sprint 12 Bridge: XelloNetworkTelemetry, neural optical flow CVar/ABI, and teardown-safe "
    "xello_engine_test_controller_rumble",
    "[runtime][bridge][sprint12]") {
  // 1. Null and out-of-range guards for all Sprint #12 C99 bridge APIs.
  XelloNetworkTelemetry net_t{};
  CHECK(xello_engine_get_network_telemetry(nullptr, &net_t) != 0);
  CHECK(xello_engine_set_neural_optical_flow(nullptr, 1U) != 0);
  CHECK(xello_engine_set_neural_optical_flow_with_source(nullptr, 1U,
                                                         XELLO_CVAR_SOURCE_GLOBAL_CONFIG) != 0);
  CHECK(xello_engine_set_neural_optical_flow_ex(nullptr, 1U, 1U) != 0);
  CHECK(xello_engine_get_neural_optical_flow(nullptr) == 0U);
  CHECK(xello_engine_test_controller_rumble(nullptr, 0U) != 0);

  XelloEngine* engine = xello_engine_create();
  REQUIRE(engine != nullptr);

  CHECK(xello_engine_get_network_telemetry(engine, nullptr) != 0);
  CHECK(xello_engine_test_controller_rumble(engine, 4U) != 0);
  CHECK(xello_engine_test_controller_rumble(engine, 99U) != 0);

  // 2. Neural optical flow C99 ABI + XelloPerformanceTelemetry fields + CVar round-trip.
  REQUIRE(xello_engine_set_neural_optical_flow(engine, 0U) == 0);
  CHECK(xello_engine_get_neural_optical_flow(engine) == 0U);

  XelloPerformanceTelemetry perf{};
  REQUIRE(xello_engine_get_performance_telemetry(engine, &perf) == 0);
  CHECK(perf.neural_optical_flow_enabled == 0U);
  CHECK(perf.neural_optical_flow_active == 0U);
  CHECK(perf.metalfx_optical_flow_passes == 0ULL);
  CHECK(perf.metalfx_last_optical_flow_gpu_ms == 0.0);

  REQUIRE(xello_engine_set_neural_optical_flow_ex(engine, 1U, 1U) == 0);
  CHECK(xello_engine_get_neural_optical_flow(engine) == 1U);
  CHECK(xello::base::CVarRegistry::Instance().Get<bool>("gpu.neural_optical_flow").value_or(false));
  REQUIRE(xello_engine_get_performance_telemetry(engine, &perf) == 0);
  CHECK(perf.neural_optical_flow_enabled == 1U);

  // Global reset back to false (opt-in default) and stop resets runtime overrides cleanly.
  REQUIRE(xello_engine_set_neural_optical_flow_with_source(engine, 0U,
                                                           XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  CHECK(xello_engine_get_neural_optical_flow(engine) == 0U);
  REQUIRE(xello_engine_stop(engine) == 0);

  // 3. XelloNetworkTelemetry idle Offline vs idle System Link modes.
  REQUIRE(xello_engine_set_network_mode(engine, XELLO_NETWORK_MODE_OFFLINE) == 0);
  REQUIRE(xello_engine_get_network_telemetry(engine, &net_t) == 0);
  CHECK(net_t.mode == XELLO_NETWORK_MODE_OFFLINE);
  CHECK(net_t.initialized == 0U);
  CHECK(net_t.bonjour_active == 0U);
  CHECK(net_t.system_link_port == xello::net::default_system_link_port);
  CHECK(net_t.local_virtual_ipv4 == xello::net::inaddr_loopback);
  CHECK(std::string_view(net_t.local_ipv4_text) == "127.0.0.1");
  CHECK(std::string_view(net_t.service_type) == "_xello-syslink._udp");
  CHECK(net_t.discovered_peer_count == 0U);

  REQUIRE(xello_engine_set_network_mode(engine, XELLO_NETWORK_MODE_SYSTEM_LINK) == 0);
  REQUIRE(xello_engine_get_network_telemetry(engine, &net_t) == 0);
  CHECK(net_t.mode == XELLO_NETWORK_MODE_SYSTEM_LINK);
  CHECK(net_t.initialized == 0U);
  CHECK(net_t.system_link_port == xello::net::default_system_link_port);
  CHECK(std::string_view(net_t.service_type) == "_xello-syslink._udp");

  // Live session network telemetry verification (Offline mode avoids host mDNS sockets in sandbox).
  ScopedTempDir tmp("sprint12_net");
  const fs::path loop_xex = tmp.path() / "sprint12_loop.xex";
  WriteBinaryFile(loop_xex, BuildSyntheticPhase9Xex(/*loop_forever=*/true));
  REQUIRE(xello_engine_set_network_mode(engine, XELLO_NETWORK_MODE_OFFLINE) == 0);
  REQUIRE(xello_engine_launch_title_async(engine, loop_xex.c_str(), nullptr, nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));
  REQUIRE(xello_engine_get_network_telemetry(engine, &net_t) == 0);
  CHECK(net_t.mode == XELLO_NETWORK_MODE_OFFLINE);
  CHECK(net_t.initialized == 1U);
  CHECK(net_t.bonjour_active == 0U);
  CHECK(std::string_view(net_t.local_ipv4_text) == "127.0.0.1");
  CHECK(std::string_view(net_t.service_type) == "_xello-syslink._udp");
  REQUIRE(xello_engine_stop(engine) == 0);
  CHECK(xello_engine_get_session_state(engine) == XELLO_SESSION_IDLE);

  // 4. Dual-motor rumble test pulse on connected slot 0 (auto-zeroes after 250 ms).
  REQUIRE(xello_engine_test_controller_rumble(engine, 0U) == 0);
  // Repeated trigger refreshes deadline cleanly without spawning duplicate workers.
  REQUIRE(xello_engine_test_controller_rumble(engine, 0U) == 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  xello_engine_destroy(engine);

  // 5. Teardown safety under ASan: destroy engine immediately while a 250 ms rumble pulse is
  //    in flight — must cancel/join cleanly in << 250 ms with zero UAF or leaked threads.
  XelloEngine* short_lived = xello_engine_create();
  REQUIRE(short_lived != nullptr);
  REQUIRE(xello_engine_test_controller_rumble(short_lived, 0U) == 0);
  const auto t0 = std::chrono::steady_clock::now();
  xello_engine_destroy(short_lived);
  const auto destroy_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
          .count();
  CHECK(destroy_ms < 200);
}

TEST_CASE(
    "Sprint #13 [P0-BRG-02]: Layered XelloEngine settings never promote runtime overrides to "
    "kGlobalToml across Title A -> Title B switch or xello_engine_stop",
    "[runtime][bridge][sprint13]") {
  auto& cvars = xello::base::CVarRegistry::Instance();
  struct CVarCleanupGuard {
    xello::base::CVarRegistry& reg;
    ~CVarCleanupGuard() {
      (void)reg.ClearLayer(xello::base::CVarSource::kRuntimeOverride);
      (void)reg.ClearLayer(xello::base::CVarSource::kProfileToml);
      (void)reg.ClearLayer(xello::base::CVarSource::kGlobalToml);
    }
  } cleanup{cvars};
  (void)cvars.ClearLayer(xello::base::CVarSource::kRuntimeOverride);
  (void)cvars.ClearLayer(xello::base::CVarSource::kProfileToml);
  (void)cvars.ClearLayer(xello::base::CVarSource::kGlobalToml);

  ScopedTempDir tmp("sprint13_bridge_layered");
  const fs::path prof_dir = tmp.path() / "profiles";
  fs::create_directories(prof_dir);

  constexpr std::uint32_t k_tid_a = 0x584D00C1U;
  constexpr std::uint32_t k_tid_b = 0x584D00C2U;
  const fs::path xex_a = tmp.path() / "title_a.xex";
  const fs::path xex_b = tmp.path() / "title_b.xex";
  WriteBinaryFile(xex_a, BuildSyntheticPhase9Xex(/*loop_forever=*/true, k_tid_a));
  WriteBinaryFile(xex_b, BuildSyntheticPhase9Xex(/*loop_forever=*/true, k_tid_b));

  WriteTextFile(prof_dir / "584D00C1.toml", R"(
title_name = "Title A"
title_id = "584D00C1"
[cvars.gpu]
edram_mode = "tier_b"
resolution_scale = 2
)");
  WriteTextFile(prof_dir / "584D00C2.toml", R"(
title_name = "Title B"
title_id = "584D00C2"
[cvars.gpu]
edram_mode = "tier_a"
readback_mode = "full"
upscaler = "temporal"
)");

  XelloEngine* engine = xello_engine_create();
  REQUIRE(engine != nullptr);

  // Configure explicit global settings (leaving readback_mode intentionally unconfigured at global
  // to verify unconfigured runtime overrides revert all the way back to kDefault!).
  REQUIRE(xello_engine_set_edram_mode_with_source(engine, XELLO_EDRAM_MODE_AUTO,
                                                  XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_upscaler_mode_with_source(engine, XELLO_UPSCALER_MODE_NONE,
                                                     XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_resolution_scale_with_source(engine, 1U,
                                                        XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_target_fps_with_source(engine, 60U, XELLO_CVAR_SOURCE_GLOBAL_CONFIG) ==
          0);
  REQUIRE(xello_engine_set_audio_muted_with_source(engine, 0U, XELLO_CVAR_SOURCE_GLOBAL_CONFIG) ==
          0);
  REQUIRE(xello_engine_set_audio_force_stereo_with_source(engine, 1U,
                                                          XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_rumble_enabled_with_source(engine, 0U,
                                                      XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_left_deadzone_with_source(engine, 4000U,
                                                     XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_right_deadzone_with_source(engine, 5000U,
                                                      XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_trigger_threshold_with_source(engine, 45U,
                                                         XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_frame_interpolation_with_source(engine, 0U,
                                                           XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_neural_optical_flow_with_source(engine, 0U,
                                                           XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_hdr_edr_with_source(engine, 0U, XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_aot_cache_enabled_with_source(engine, 0U,
                                                         XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_shader_cache_enabled_with_source(engine, 0U,
                                                            XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_license_mask_with_source(engine, 0xFFFFFFFFU,
                                                    XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_network_mode_with_source(engine, XELLO_NETWORK_MODE_OFFLINE,
                                                    XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);

  // 1. Launch Title A -> verify profile A applies, then tweak EVERY setting via kRuntimeOverride.
  REQUIRE(xello_engine_launch_title_async(engine, xex_a.c_str(), prof_dir.c_str(), nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));
  CHECK(xello_engine_get_edram_mode(engine) == XELLO_EDRAM_MODE_TIER_B);
  CHECK(xello_engine_get_resolution_scale(engine) == 2U);

  REQUIRE(xello_engine_set_edram_mode_with_source(engine, XELLO_EDRAM_MODE_TIER_A,
                                                  XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_readback_mode_with_source(engine, XELLO_READBACK_MODE_NONE,
                                                     XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_upscaler_mode_with_source(engine, XELLO_UPSCALER_MODE_SPATIAL,
                                                     XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_resolution_scale_with_source(engine, 3U,
                                                        XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_target_fps_with_source(engine, 120U,
                                                  XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_audio_muted_with_source(engine, 1U,
                                                   XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_audio_force_stereo_with_source(engine, 0U,
                                                          XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_rumble_enabled_with_source(engine, 1U,
                                                      XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_left_deadzone_with_source(engine, 12000U,
                                                     XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_right_deadzone_with_source(engine, 13000U,
                                                      XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_trigger_threshold_with_source(engine, 90U,
                                                         XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_frame_interpolation_with_source(
              engine, 1U, XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_neural_optical_flow_with_source(
              engine, 1U, XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_hdr_edr_with_source(engine, 1U, XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) ==
          0);
  REQUIRE(xello_engine_set_aot_cache_enabled_with_source(engine, 1U,
                                                         XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_shader_cache_enabled_with_source(
              engine, 1U, XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_license_mask_with_source(engine, 0U,
                                                    XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);

  CHECK(xello_engine_get_resolution_scale(engine) == 3U);
  CHECK(xello_engine_get_left_deadzone(engine) == 12000U);
  CHECK(xello_engine_get_readback_mode(engine) == XELLO_READBACK_MODE_NONE);

  // 2. Switch DIRECTLY to Title B (without stopping first!): StartTitleSessionLocked MUST wipe
  //    every runtime override from Title A so Title B's profile wins AND global values survive!
  REQUIRE(xello_engine_launch_title_async(engine, xex_b.c_str(), prof_dir.c_str(), nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));
  CHECK(xello_engine_get_edram_mode(engine) == XELLO_EDRAM_MODE_TIER_A);
  CHECK(xello_engine_get_readback_mode(engine) == XELLO_READBACK_MODE_FULL);
  CHECK(cvars.Get<std::string>("gpu.upscaler").value_or("") == "temporal");
  CHECK(xello_engine_get_resolution_scale(engine) == 1U);
  CHECK(xello_engine_get_left_deadzone(engine) == 4000U);
  CHECK(xello_engine_get_right_deadzone(engine) == 5000U);
  CHECK(xello_engine_get_trigger_threshold(engine) == 45U);
  CHECK(xello_engine_get_rumble_enabled(engine) == 0U);
  CHECK(xello_engine_get_neural_optical_flow(engine) == 0U);
  CHECK(xello_engine_get_aot_cache_enabled(engine) == 0U);
  CHECK(xello_engine_get_shader_cache_enabled(engine) == 0U);
  CHECK(xello_engine_get_license_mask(engine) == 0xFFFFFFFFU);

  // 3. Stop session: Title B's profile clears, unconfigured readback reverts to AUTO (kDefault),
  //    and ALL explicit global settings stay completely intact!
  REQUIRE(xello_engine_stop(engine) == 0);
  CHECK(xello_engine_get_edram_mode(engine) == XELLO_EDRAM_MODE_AUTO);
  CHECK(xello_engine_get_readback_mode(engine) == XELLO_READBACK_MODE_AUTO);
  CHECK(cvars.Get<std::string>("gpu.upscaler").value_or("") == "none");
  CHECK(xello_engine_get_resolution_scale(engine) == 1U);
  CHECK(xello_engine_get_left_deadzone(engine) == 4000U);
  CHECK(xello_engine_get_right_deadzone(engine) == 5000U);
  CHECK(xello_engine_get_trigger_threshold(engine) == 45U);
  CHECK(xello_engine_get_rumble_enabled(engine) == 0U);
  CHECK(xello_engine_get_aot_cache_enabled(engine) == 0U);
  CHECK(xello_engine_get_shader_cache_enabled(engine) == 0U);

  xello_engine_destroy(engine);
}

TEST_CASE(
    "Sprint #13 Bridge APIs: deadzone/trigger bounds & live sync, user_profiles_dir overlay, "
    "has_feat_rpres, xello_module_count == 16, pause convergence, and executable launch disc swap",
    "[runtime][bridge][sprint13]") {
  auto& cvars = xello::base::CVarRegistry::Instance();
  struct CVarCleanupGuard {
    xello::base::CVarRegistry& reg;
    ~CVarCleanupGuard() {
      (void)reg.ClearLayer(xello::base::CVarSource::kRuntimeOverride);
      (void)reg.ClearLayer(xello::base::CVarSource::kProfileToml);
      (void)reg.ClearLayer(xello::base::CVarSource::kGlobalToml);
    }
  } cleanup{cvars};
  (void)cvars.ClearLayer(xello::base::CVarSource::kRuntimeOverride);
  (void)cvars.ClearLayer(xello::base::CVarSource::kProfileToml);
  (void)cvars.ClearLayer(xello::base::CVarSource::kGlobalToml);

  // 1. Module count (16) and XelloHostTelemetry::has_feat_rpres parity.
  CHECK(xello_module_count() == 16U);
  XelloHostTelemetry host_t{};
  REQUIRE(xello_query_host_telemetry(&host_t) == 0);
  const bool expected_rpres = xello::cpu::a64::A64CpuFeatures::DetectHost().feat_rpres;
  CHECK(host_t.has_feat_rpres == (expected_rpres ? 1U : 0U));
  CHECK(host_t.reserved == 0U);

  // 2. Null & out-of-range guards for deadzone / trigger / user_profiles_dir APIs.
  CHECK(xello_engine_set_left_deadzone(nullptr, 0U) != 0);
  CHECK(xello_engine_set_right_deadzone(nullptr, 0U) != 0);
  CHECK(xello_engine_set_trigger_threshold(nullptr, 0U) != 0);
  CHECK(xello_engine_get_left_deadzone(nullptr) == 0U);
  CHECK(xello_engine_get_right_deadzone(nullptr) == 0U);
  CHECK(xello_engine_get_trigger_threshold(nullptr) == 0U);
  CHECK(xello_engine_set_user_profiles_dir(nullptr, "/tmp") != 0);

  XelloEngine* engine = xello_engine_create();
  REQUIRE(engine != nullptr);

  CHECK(xello_engine_set_left_deadzone(engine, 32767U) != 0);
  CHECK(xello_engine_set_right_deadzone(engine, 32767U) != 0);
  CHECK(xello_engine_set_trigger_threshold(engine, 256U) != 0);

  REQUIRE(xello_engine_set_left_deadzone(engine, 0U) == 0);
  CHECK(xello_engine_get_left_deadzone(engine) == 0U);
  REQUIRE(xello_engine_set_left_deadzone(engine, 32766U) == 0);
  CHECK(xello_engine_get_left_deadzone(engine) == 32766U);
  REQUIRE(xello_engine_set_right_deadzone_ex(engine, 6000U, 0U) == 0);
  CHECK(xello_engine_get_right_deadzone(engine) == 6000U);
  REQUIRE(xello_engine_set_trigger_threshold_ex(engine, 255U, 0U) == 0);
  CHECK(xello_engine_get_trigger_threshold(engine) == 255U);

  // Runtime override on deadzone must revert cleanly to global value on xello_engine_stop.
  REQUIRE(xello_engine_set_left_deadzone_ex(engine, 1500U, 1U) == 0);
  CHECK(xello_engine_get_left_deadzone(engine) == 1500U);
  REQUIRE(xello_engine_stop(engine) == 0);
  CHECK(xello_engine_get_left_deadzone(engine) == 32766U);

  // 3. [P1-APP-06] Layered bundled + user_profiles_dir overlay via
  // xello_engine_set_user_profiles_dir.
  ScopedTempDir tmp("sprint13_bridge_extras");
  const fs::path bundled_dir = tmp.path() / "bundled";
  const fs::path user_dir = tmp.path() / "user";
  const fs::path disc1 = tmp.path() / "disc1";
  const fs::path disc2 = tmp.path() / "disc2";
  fs::create_directories(bundled_dir);
  fs::create_directories(user_dir);
  fs::create_directories(disc1 / "sub");
  fs::create_directories(disc2);

  constexpr std::uint32_t k_overlay_tid = 0x584D00E1U;
  WriteBinaryFile(disc1 / "sub" / "alt.xex",
                  BuildSyntheticPhase9Xex(/*loop_forever=*/true, k_overlay_tid));
  WriteTextFile(disc2 / "marker.txt", "disc2");
  WriteTextFile(bundled_dir / "584D00E1.toml", R"(
title_name = "Overlay Bundled"
title_id = "584D00E1"
[cvars.gpu]
edram_mode = "tier_b"
readback_mode = "full"
)");
  WriteTextFile(user_dir / "584D00E1.toml", R"(
title_name = "Overlay User"
title_id = "584D00E1"
[cvars.gpu]
edram_mode = "tier_a"
)");

  REQUIRE(xello_engine_set_user_profiles_dir(engine, user_dir.c_str()) == 0);

  // 4. [P2-BRG-04] xello_engine_launch_executable_async routes through Emulator::LaunchTitle so
  //    layered profiles, disc: symlink, and live xello_engine_swap_disc all work!
  REQUIRE(xello_engine_launch_executable_async(engine, disc1.c_str(), "sub/alt.xex",
                                               bundled_dir.c_str(), nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));
  CHECK(xello_engine_get_edram_mode(engine) == XELLO_EDRAM_MODE_TIER_A);
  CHECK(xello_engine_get_readback_mode(engine) == XELLO_READBACK_MODE_FULL);

  // Live disc swap succeeds on an executable-launched container!
  REQUIRE(xello_engine_swap_disc(engine, disc2.c_str()) == 0);
  CHECK(xello_engine_get_disc_swap_generation(engine) >= 1U);

  // 5. [P2-BRG-03] Pause freezes guest clock & converges threads cleanly, then Resume unfreezes.
  REQUIRE(xello_engine_pause(engine) == 0);
  CHECK(xello_engine_get_session_state(engine) == XELLO_SESSION_PAUSED);
  CHECK(xello::base::IsGuestClockPaused());
  const std::uint64_t ticks_at_pause = xello::base::QueryGuestTickCount();
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  CHECK(xello::base::QueryGuestTickCount() == ticks_at_pause);

  REQUIRE(xello_engine_resume(engine) == 0);
  CHECK(xello_engine_get_session_state(engine) == XELLO_SESSION_RUNNING);
  CHECK_FALSE(xello::base::IsGuestClockPaused());

  REQUIRE(xello_engine_stop(engine) == 0);
  CHECK(xello_engine_get_session_state(engine) == XELLO_SESSION_IDLE);
  REQUIRE(xello_engine_set_user_profiles_dir(engine, nullptr) == 0);

  xello_engine_destroy(engine);
}

TEST_CASE(
    "Sprint 16 [P2-QA-03]: Exhaustive coverage of all 18 xello_engine_set_*_with_source C99 APIs "
    "(null/bounds guards, global vs runtime-override CVar layer isolation & teardown)",
    "[runtime][bridge][p2-qa-03][sprint16]") {
  auto& cvars = xello::base::CVarRegistry::Instance();
  struct CVarCleanupGuard {
    xello::base::CVarRegistry& reg;
    ~CVarCleanupGuard() {
      (void)reg.ClearLayer(xello::base::CVarSource::kRuntimeOverride);
      (void)reg.ClearLayer(xello::base::CVarSource::kProfileToml);
      (void)reg.ClearLayer(xello::base::CVarSource::kGlobalToml);
    }
  } cleanup{cvars};
  (void)cvars.ClearLayer(xello::base::CVarSource::kRuntimeOverride);
  (void)cvars.ClearLayer(xello::base::CVarSource::kProfileToml);
  (void)cvars.ClearLayer(xello::base::CVarSource::kGlobalToml);

  // 1. Null-engine guards for ALL 18 xello_engine_set_*_with_source C99 APIs across both sources.
  for (const XelloCVarSource src :
       {XELLO_CVAR_SOURCE_GLOBAL_CONFIG, XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE}) {
    CHECK(xello_engine_set_audio_muted_with_source(nullptr, 1U, src) != 0);
    CHECK(xello_engine_set_audio_force_stereo_with_source(nullptr, 1U, src) != 0);
    CHECK(xello_engine_set_upscaler_mode_with_source(nullptr, XELLO_UPSCALER_MODE_SPATIAL, src) !=
          0);
    CHECK(xello_engine_set_frame_interpolation_with_source(nullptr, 1U, src) != 0);
    CHECK(xello_engine_set_neural_optical_flow_with_source(nullptr, 1U, src) != 0);
    CHECK(xello_engine_set_hdr_edr_with_source(nullptr, 1U, src) != 0);
    CHECK(xello_engine_set_target_fps_with_source(nullptr, 60U, src) != 0);
    CHECK(xello_engine_set_resolution_scale_with_source(nullptr, 2U, src) != 0);
    CHECK(xello_engine_set_rumble_enabled_with_source(nullptr, 1U, src) != 0);
    CHECK(xello_engine_set_left_deadzone_with_source(nullptr, 1000U, src) != 0);
    CHECK(xello_engine_set_right_deadzone_with_source(nullptr, 1000U, src) != 0);
    CHECK(xello_engine_set_trigger_threshold_with_source(nullptr, 10U, src) != 0);
    CHECK(xello_engine_set_aot_cache_enabled_with_source(nullptr, 1U, src) != 0);
    CHECK(xello_engine_set_shader_cache_enabled_with_source(nullptr, 1U, src) != 0);
    CHECK(xello_engine_set_edram_mode_with_source(nullptr, XELLO_EDRAM_MODE_AUTO, src) != 0);
    CHECK(xello_engine_set_readback_mode_with_source(nullptr, XELLO_READBACK_MODE_AUTO, src) != 0);
    CHECK(xello_engine_set_license_mask_with_source(nullptr, 0U, src) != 0);
    CHECK(xello_engine_set_network_mode_with_source(nullptr, XELLO_NETWORK_MODE_OFFLINE, src) != 0);
  }

  XelloEngine* engine = xello_engine_create();
  REQUIRE(engine != nullptr);

  // 2. Invalid enum & out-of-range guards directly through *_with_source.
  for (const XelloCVarSource src :
       {XELLO_CVAR_SOURCE_GLOBAL_CONFIG, XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE}) {
    CHECK(xello_engine_set_upscaler_mode_with_source(engine, static_cast<XelloUpscalerMode>(99U),
                                                     src) != 0);
    CHECK(xello_engine_set_target_fps_with_source(engine, 241U, src) != 0);
    CHECK(xello_engine_set_resolution_scale_with_source(engine, 0U, src) != 0);
    CHECK(xello_engine_set_resolution_scale_with_source(engine, 4U, src) != 0);
    CHECK(xello_engine_set_left_deadzone_with_source(engine, 32767U, src) != 0);
    CHECK(xello_engine_set_right_deadzone_with_source(engine, 32767U, src) != 0);
    CHECK(xello_engine_set_trigger_threshold_with_source(engine, 256U, src) != 0);
    CHECK(xello_engine_set_edram_mode_with_source(engine, static_cast<XelloEdramMode>(99U), src) !=
          0);
    CHECK(xello_engine_set_readback_mode_with_source(engine, static_cast<XelloReadbackMode>(99U),
                                                     src) != 0);
    CHECK(xello_engine_set_network_mode_with_source(engine, static_cast<XelloNetworkMode>(99U),
                                                    src) != 0);
  }

  auto check_source = [&](std::string_view key, xello::base::CVarSource expected_src) {
    const auto entry = cvars.Find(key);
    REQUIRE(entry.has_value());
    CHECK(entry->source == expected_src);
  };

  // 3. Configure ALL 18 settings at XELLO_CVAR_SOURCE_GLOBAL_CONFIG while idle.
  REQUIRE(xello_engine_set_audio_muted_with_source(engine, 0U, XELLO_CVAR_SOURCE_GLOBAL_CONFIG) ==
          0);
  REQUIRE(xello_engine_set_audio_force_stereo_with_source(engine, 1U,
                                                          XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_upscaler_mode_with_source(engine, XELLO_UPSCALER_MODE_NONE,
                                                     XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_frame_interpolation_with_source(engine, 0U,
                                                           XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_neural_optical_flow_with_source(engine, 0U,
                                                           XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_hdr_edr_with_source(engine, 0U, XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_target_fps_with_source(engine, 60U, XELLO_CVAR_SOURCE_GLOBAL_CONFIG) ==
          0);
  REQUIRE(xello_engine_set_resolution_scale_with_source(engine, 1U,
                                                        XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_rumble_enabled_with_source(engine, 0U,
                                                      XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_left_deadzone_with_source(engine, 2500U,
                                                     XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_right_deadzone_with_source(engine, 3500U,
                                                      XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_trigger_threshold_with_source(engine, 30U,
                                                         XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_aot_cache_enabled_with_source(engine, 0U,
                                                         XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_shader_cache_enabled_with_source(engine, 0U,
                                                            XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_edram_mode_with_source(engine, XELLO_EDRAM_MODE_TIER_A,
                                                  XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_readback_mode_with_source(engine, XELLO_READBACK_MODE_FAST,
                                                     XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_license_mask_with_source(engine, 0x00000001U,
                                                    XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_network_mode_with_source(engine, XELLO_NETWORK_MODE_OFFLINE,
                                                    XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);

  constexpr std::array<std::string_view, 18> k_all_18_keys = {
      "apu.mute",
      "apu.force_stereo",
      "gpu.upscaler",
      "gpu.frame_interpolation",
      "gpu.neural_optical_flow",
      "gpu.hdr_edr",
      "gpu.target_fps",
      "gpu.resolution_scale",
      "hid.rumble",
      "hid.left_deadzone",
      "hid.right_deadzone",
      "hid.trigger_threshold",
      "cpu.aot_enabled",
      "gpu.shader_cache_enabled",
      "gpu.edram_mode",
      "gpu.readback_mode",
      "xam.license_mask",
      "net.mode",
  };
  for (const std::string_view key : k_all_18_keys) {
    check_source(key, xello::base::CVarSource::kGlobalToml);
  }

  // 4. Launch active session and override ALL 18 settings via XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE.
  ScopedTempDir tmp("p2_qa03_with_source");
  const fs::path loop_xex = tmp.path() / "loop_qa03.xex";
  WriteBinaryFile(loop_xex, BuildSyntheticPhase9Xex(/*loop_forever=*/true, 0x584D00F3U));
  REQUIRE(xello_engine_launch_title_async(engine, loop_xex.c_str(), nullptr, nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));

  REQUIRE(xello_engine_set_audio_muted_with_source(engine, 1U,
                                                   XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_audio_force_stereo_with_source(engine, 0U,
                                                          XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_upscaler_mode_with_source(engine, XELLO_UPSCALER_MODE_TEMPORAL,
                                                     XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_frame_interpolation_with_source(
              engine, 1U, XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_neural_optical_flow_with_source(
              engine, 1U, XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_hdr_edr_with_source(engine, 1U, XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) ==
          0);
  REQUIRE(xello_engine_set_target_fps_with_source(engine, 120U,
                                                  XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_resolution_scale_with_source(engine, 3U,
                                                        XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_rumble_enabled_with_source(engine, 1U,
                                                      XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_left_deadzone_with_source(engine, 9000U,
                                                     XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_right_deadzone_with_source(engine, 10000U,
                                                      XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_trigger_threshold_with_source(engine, 80U,
                                                         XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_aot_cache_enabled_with_source(engine, 1U,
                                                         XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_shader_cache_enabled_with_source(
              engine, 1U, XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_edram_mode_with_source(engine, XELLO_EDRAM_MODE_TIER_B,
                                                  XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_readback_mode_with_source(engine, XELLO_READBACK_MODE_NONE,
                                                     XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_license_mask_with_source(engine, 0U,
                                                    XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_network_mode_with_source(engine, XELLO_NETWORK_MODE_SYSTEM_LINK,
                                                    XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);

  for (const std::string_view key : k_all_18_keys) {
    check_source(key, xello::base::CVarSource::kRuntimeOverride);
  }
  CHECK(cvars.Get<bool>("apu.mute") == true);
  CHECK(cvars.Get<bool>("apu.force_stereo") == false);
  CHECK(cvars.Get<std::string>("gpu.upscaler") == "temporal");
  CHECK(cvars.Get<bool>("gpu.frame_interpolation") == true);
  CHECK(xello_engine_get_neural_optical_flow(engine) == 1U);
  CHECK(cvars.Get<bool>("gpu.hdr_edr") == true);
  CHECK(cvars.Get<std::int64_t>("gpu.target_fps") == 120);
  CHECK(xello_engine_get_resolution_scale(engine) == 3U);
  CHECK(xello_engine_get_rumble_enabled(engine) == 1U);
  CHECK(xello_engine_get_left_deadzone(engine) == 9000U);
  CHECK(xello_engine_get_right_deadzone(engine) == 10000U);
  CHECK(xello_engine_get_trigger_threshold(engine) == 80U);
  CHECK(xello_engine_get_aot_cache_enabled(engine) == 1U);
  CHECK(xello_engine_get_shader_cache_enabled(engine) == 1U);
  CHECK(xello_engine_get_edram_mode(engine) == XELLO_EDRAM_MODE_TIER_B);
  CHECK(xello_engine_get_readback_mode(engine) == XELLO_READBACK_MODE_NONE);
  CHECK(xello_engine_get_license_mask(engine) == 0U);
  CHECK(xello_engine_get_network_mode(engine) == XELLO_NETWORK_MODE_SYSTEM_LINK);

  // 5. Stop clears kRuntimeOverride across ALL 18 settings and restores exact kGlobalToml values!
  REQUIRE(xello_engine_stop(engine) == 0);
  for (const std::string_view key : k_all_18_keys) {
    check_source(key, xello::base::CVarSource::kGlobalToml);
  }
  CHECK(cvars.Get<bool>("apu.mute") == false);
  CHECK(cvars.Get<bool>("apu.force_stereo") == true);
  CHECK(cvars.Get<std::string>("gpu.upscaler") == "none");
  CHECK(cvars.Get<bool>("gpu.frame_interpolation") == false);
  CHECK(xello_engine_get_neural_optical_flow(engine) == 0U);
  CHECK(cvars.Get<bool>("gpu.hdr_edr") == false);
  CHECK(cvars.Get<std::int64_t>("gpu.target_fps") == 60);
  CHECK(xello_engine_get_resolution_scale(engine) == 1U);
  CHECK(xello_engine_get_rumble_enabled(engine) == 0U);
  CHECK(xello_engine_get_left_deadzone(engine) == 2500U);
  CHECK(xello_engine_get_right_deadzone(engine) == 3500U);
  CHECK(xello_engine_get_trigger_threshold(engine) == 30U);
  CHECK(xello_engine_get_aot_cache_enabled(engine) == 0U);
  CHECK(xello_engine_get_shader_cache_enabled(engine) == 0U);
  CHECK(xello_engine_get_edram_mode(engine) == XELLO_EDRAM_MODE_TIER_A);
  CHECK(xello_engine_get_readback_mode(engine) == XELLO_READBACK_MODE_FAST);
  CHECK(xello_engine_get_license_mask(engine) == 0x00000001U);
  CHECK(xello_engine_get_network_mode(engine) == XELLO_NETWORK_MODE_OFFLINE);

  // 6. Direct teardown (xello_engine_destroy while RUNNING with active runtime overrides) completes
  //    safely without hanging/leaking, and launching a fresh XelloEngine session clears any stale
  //    kRuntimeOverride layers cleanly before the new title starts.
  REQUIRE(xello_engine_launch_title_async(engine, loop_xex.c_str(), nullptr, nullptr) == 0);
  REQUIRE(WaitForState(engine, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));
  REQUIRE(xello_engine_set_network_mode_with_source(engine, XELLO_NETWORK_MODE_SYSTEM_LINK,
                                                    XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  REQUIRE(xello_engine_set_readback_mode_with_source(engine, XELLO_READBACK_MODE_FULL,
                                                     XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) == 0);
  xello_engine_destroy(engine);

  XelloEngine* engine2 = xello_engine_create();
  REQUIRE(engine2 != nullptr);
  REQUIRE(xello_engine_set_network_mode_with_source(engine2, XELLO_NETWORK_MODE_OFFLINE,
                                                    XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_set_readback_mode_with_source(engine2, XELLO_READBACK_MODE_FAST,
                                                     XELLO_CVAR_SOURCE_GLOBAL_CONFIG) == 0);
  REQUIRE(xello_engine_launch_title_async(engine2, loop_xex.c_str(), nullptr, nullptr) == 0);
  REQUIRE(WaitForState(engine2, XELLO_SESSION_RUNNING, std::chrono::milliseconds(5000)));
  check_source("net.mode", xello::base::CVarSource::kGlobalToml);
  check_source("gpu.readback_mode", xello::base::CVarSource::kGlobalToml);
  CHECK(cvars.Get<std::string>("net.mode") == "offline");
  CHECK(cvars.Get<std::string>("gpu.readback_mode") == "fast");
  REQUIRE(xello_engine_stop(engine2) == 0);
  xello_engine_destroy(engine2);
}
