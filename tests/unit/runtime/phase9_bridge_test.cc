// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/base/bit_ops.h"
#include "xmetal/base/cvar.h"
#include "xmetal/base/endian.h"
#include "xmetal/bridge/xmetal_bridge.h"
#include "xmetal/cpu/aot/aot_cache_manager.h"
#include "xmetal/gpu/metal4/edram_rov.h"
#include "xmetal/gpu/metal4/pipeline_cache.h"
#include "xmetal/kernel/xex_headers.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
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
using xmetal::base::AlignUp;
using xmetal::base::StoreBigEndian;
using xmetal::base::StoreLittleEndian;
using namespace xmetal::kernel;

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
            ("xmetal_phase9_bridge_" + std::string(tag) + "_" + std::to_string(stamp));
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
[[nodiscard]] std::vector<std::byte> BuildSyntheticPhase9Xex(bool loop_forever) {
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
  exec_raw->title_id = k_phase9_title_id;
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
  const std::size_t str_tbl_sz = AlignUp<std::size_t>(k_lib_name.size() + 1U, 4U);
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
  std::vector<XMetalSessionState> states;
};

void StateCallbackRecorder(XMetalSessionState new_state, void* user_data) {
  auto* rec = static_cast<RecordedStates*>(user_data);
  if (rec != nullptr) {
    std::scoped_lock lock(rec->mutex);
    rec->states.push_back(new_state);
  }
}

void DummyGuideCallback(uint32_t /*user_index*/, uint8_t /*pressed*/, void* /*user_data*/) {}

[[nodiscard]] bool WaitForState(const XMetalEngine* engine, XMetalSessionState target,
                                std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (xmetal_engine_get_session_state(engine) == target) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return xmetal_engine_get_session_state(engine) == target;
}

}  // namespace

TEST_CASE("Phase 9 Bridge: Null/invalid argument guards across all C99 APIs",
          "[runtime][bridge][phase9]") {
  CHECK(xmetal_version_string() != nullptr);
  CHECK(xmetal_build_config_string() != nullptr);
  CHECK(xmetal_module_count() >= 15U);

  CHECK(xmetal_query_host_telemetry(nullptr) != 0);
  XMetalHostTelemetry host{};
  REQUIRE(xmetal_query_host_telemetry(&host) == 0);
  CHECK(host.page_size_bytes == 16384U);
  xmetal_engine_destroy(nullptr);

  // Phase 6/8 bridge null guards
  XMetalAudioTelemetry audio_t{};
  XMetalInputTelemetry input_t{};
  XMetalControllerInfo ctrl_info{};
  char err_buf[64]{};
  CHECK(xmetal_engine_get_audio_telemetry(nullptr, &audio_t) != 0);
  CHECK(xmetal_engine_get_input_telemetry(nullptr, &input_t) != 0);
  CHECK(xmetal_engine_get_controller_info(nullptr, 0U, &ctrl_info) != 0);
  CHECK(xmetal_engine_set_audio_muted(nullptr, 1U) != 0);
  CHECK(xmetal_engine_set_audio_force_stereo(nullptr, 1U) != 0);
  CHECK(xmetal_engine_query_guide_button_action(nullptr) == XMETAL_GUIDE_BUTTON_ACTION_UNKNOWN);
  CHECK(xmetal_engine_open_guide_button_settings(nullptr, err_buf, sizeof(err_buf)) != 0);
  CHECK(std::strlen(err_buf) > 0U);
  CHECK(xmetal_engine_set_keyboard_key(nullptr, 0U, 1U) != 0);
  CHECK(xmetal_engine_set_guide_button_callback(nullptr, nullptr, nullptr) != 0);

  // Phase 9 bridge null & empty guards
  XMetalGameMetadata meta{};
  XMetalRuntimeSnapshot snap{};
  double ring[8]{};
  uint32_t written = 99U;
  char toml_buf[64]{};

  CHECK(xmetal_inspect_game_package("/nonexistent/path.iso", nullptr, nullptr) != 0);
  CHECK(xmetal_inspect_game_package(nullptr, nullptr, &meta) != 0);
  CHECK(xmetal_inspect_game_package("", nullptr, &meta) != 0);
  CHECK(xmetal_inspect_game_package("/nonexistent/does_not_exist.iso", nullptr, &meta) != 0);
  CHECK(meta.valid == 0U);

  CHECK(xmetal_engine_launch_title_async(nullptr, "/tmp/x.xex", nullptr, nullptr) != 0);
  CHECK(xmetal_engine_pause(nullptr) != 0);
  CHECK(xmetal_engine_resume(nullptr) != 0);
  CHECK(xmetal_engine_reset(nullptr) != 0);
  CHECK(xmetal_engine_stop(nullptr) != 0);
  CHECK(xmetal_engine_get_session_state(nullptr) == XMETAL_SESSION_IDLE);
  CHECK(xmetal_engine_get_runtime_snapshot(nullptr, &snap) != 0);
  CHECK(xmetal_engine_set_state_change_callback(nullptr, nullptr, nullptr) != 0);
  CHECK(xmetal_engine_set_edram_mode(nullptr, XMETAL_EDRAM_MODE_AUTO) != 0);
  CHECK(xmetal_engine_get_edram_mode(nullptr) == XMETAL_EDRAM_MODE_AUTO);
  CHECK(xmetal_engine_read_profile_toml(nullptr, 0x12345678U, toml_buf, sizeof(toml_buf)) != 0);
  CHECK(xmetal_engine_read_profile_toml("", 0x12345678U, toml_buf, sizeof(toml_buf)) != 0);
  CHECK(xmetal_engine_read_profile_toml("/tmp", 0U, toml_buf, sizeof(toml_buf)) != 0);
  CHECK(xmetal_engine_read_profile_toml("/tmp", 0x12345678U, nullptr, sizeof(toml_buf)) != 0);
  CHECK(xmetal_engine_read_profile_toml("/tmp", 0x12345678U, toml_buf, 0U) != 0);
  CHECK(xmetal_engine_write_profile_toml(nullptr, 0x12345678U, "title_name = \"x\"\n") != 0);
  CHECK(xmetal_engine_write_profile_toml("", 0x12345678U, "title_name = \"x\"\n") != 0);
  CHECK(xmetal_engine_write_profile_toml("/tmp", 0U, "title_name = \"x\"\n") != 0);
  CHECK(xmetal_engine_write_profile_toml("/tmp", 0x12345678U, nullptr) != 0);
  CHECK(xmetal_engine_copy_frame_times(nullptr, ring, 8U, &written) != 0);
  CHECK(xmetal_engine_clear_caches(nullptr, 1U, 1U) != 0);

  XMetalEngine* engine = xmetal_engine_create();
  REQUIRE(engine != nullptr);

  CHECK(xmetal_engine_get_audio_telemetry(engine, nullptr) != 0);
  CHECK(xmetal_engine_get_input_telemetry(engine, nullptr) != 0);
  CHECK(xmetal_engine_get_controller_info(engine, 99U, &ctrl_info) != 0);
  CHECK(xmetal_engine_get_controller_info(engine, 0U, nullptr) != 0);
  REQUIRE(xmetal_engine_get_audio_telemetry(engine, &audio_t) == 0);
  REQUIRE(xmetal_engine_get_input_telemetry(engine, &input_t) == 0);
  REQUIRE(xmetal_engine_get_controller_info(engine, 0U, &ctrl_info) == 0);
  (void)xmetal_engine_query_guide_button_action(engine);
  REQUIRE(xmetal_engine_set_keyboard_key(engine, 0U, 1U) == 0);
  REQUIRE(xmetal_engine_set_keyboard_key(engine, 0U, 0U) == 0);
  REQUIRE(xmetal_engine_set_guide_button_callback(engine, &DummyGuideCallback, nullptr) == 0);
  REQUIRE(xmetal_engine_set_guide_button_callback(engine, nullptr, nullptr) == 0);

  CHECK(xmetal_engine_launch_title_async(engine, nullptr, nullptr, nullptr) != 0);
  CHECK(xmetal_engine_launch_title_async(engine, "", nullptr, nullptr) != 0);
  CHECK(xmetal_engine_launch_title_async(engine, "/nonexistent/phase9.xex", nullptr, nullptr) != 0);
  CHECK(xmetal_engine_pause(engine) != 0);
  CHECK(xmetal_engine_resume(engine) != 0);
  CHECK(xmetal_engine_reset(engine) != 0);
  CHECK(xmetal_engine_stop(engine) == 0);
  CHECK(xmetal_engine_get_runtime_snapshot(engine, nullptr) != 0);
  CHECK(xmetal_engine_set_edram_mode(engine, static_cast<XMetalEdramMode>(77)) != 0);
  CHECK(xmetal_engine_copy_frame_times(engine, nullptr, 8U, &written) != 0);
  CHECK(xmetal_engine_copy_frame_times(engine, ring, 8U, nullptr) != 0);
  REQUIRE(xmetal_engine_copy_frame_times(engine, ring, 0U, &written) == 0);
  CHECK(written == 0U);
  REQUIRE(xmetal_engine_copy_frame_times(engine, ring, 8U, &written) == 0);
  CHECK(written == 0U);
  REQUIRE(xmetal_engine_clear_caches(engine, 0U, 0U) == 0);

  REQUIRE(xmetal_engine_get_runtime_snapshot(engine, &snap) == 0);
  CHECK(snap.state == XMETAL_SESSION_IDLE);
  CHECK(snap.resident_memory_bytes > 0ULL);

  xmetal_engine_destroy(engine);
}

TEST_CASE("Phase 9 Bridge: Read-only xmetal_inspect_game_package (XEX2, dir, profiles, concurrent)",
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
family = "XMetalTestEngine"

[cvars.gpu]
edram_mode = "tier_b"
)");

  // 1. Direct .xex without profile directory.
  XMetalGameMetadata meta{};
  REQUIRE(xmetal_inspect_game_package(direct_xex.c_str(), nullptr, &meta) == 0);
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
  REQUIRE(xmetal_inspect_game_package(direct_xex.c_str(), profiles_dir.c_str(), &meta) == 0);
  CHECK(meta.valid == 1U);
  CHECK(meta.has_profile == 1U);
  CHECK(std::string_view(meta.title_name) == "Phase 9 Synthetic Halo");
  CHECK(std::string_view(meta.engine_family) == "XMetalTestEngine");
  CHECK(std::string_view(meta.default_edram_mode) == "tier_b");

  // 3. Host directories containing default.xex and non-default .xex.
  REQUIRE(xmetal_inspect_game_package(dir_default.c_str(), profiles_dir.c_str(), &meta) == 0);
  CHECK(meta.valid == 1U);
  CHECK(meta.title_id == k_phase9_title_id);
  CHECK(meta.file_size_bytes >= xex_bytes.size());
  CHECK(std::string_view(meta.package_format).size() > 0U);

  REQUIRE(xmetal_inspect_game_package(dir_custom.c_str(), nullptr, &meta) == 0);
  CHECK(meta.valid == 1U);
  CHECK(meta.title_id == k_phase9_title_id);
  CHECK(std::string_view(meta.title_name) == "CustomXexDirGame");

  // 4. Negative package inspection cases.
  CHECK(xmetal_inspect_game_package(empty_dir.c_str(), nullptr, &meta) != 0);
  CHECK(meta.valid == 0U);
  CHECK(xmetal_inspect_game_package(corrupt_xex.c_str(), nullptr, &meta) != 0);
  CHECK(meta.valid == 0U);
  CHECK(xmetal_inspect_game_package(bad_container.c_str(), nullptr, &meta) != 0);
  CHECK(meta.valid == 0U);

  // 5. Concurrent multi-threaded inspection safety (mirrors Swift @concurrent Library scanner).
  std::atomic<std::uint32_t> ok_count{0U};
  std::vector<std::thread> workers;
  workers.reserve(6U);
  for (int i = 0; i < 6; ++i) {
    workers.emplace_back([&, i]() {
      XMetalGameMetadata local_meta{};
      const fs::path& target = (i % 2 == 0) ? direct_xex : dir_default;
      if (xmetal_inspect_game_package(target.c_str(), profiles_dir.c_str(), &local_meta) == 0 &&
          local_meta.valid == 1U && local_meta.title_id == k_phase9_title_id &&
          local_meta.has_profile == 1U &&
          std::string_view(local_meta.engine_family) == "XMetalTestEngine") {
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

  XMetalEngine* engine = xmetal_engine_create();
  REQUIRE(engine != nullptr);

  RecordedStates rec;
  REQUIRE(xmetal_engine_set_state_change_callback(engine, &StateCallbackRecorder, &rec) == 0);
  REQUIRE(xmetal_engine_set_guide_button_callback(engine, &DummyGuideCallback, nullptr) == 0);
  REQUIRE(xmetal_engine_set_audio_muted(engine, 1U) == 0);
  REQUIRE(xmetal_engine_set_audio_force_stereo(engine, 1U) == 0);
  REQUIRE(xmetal_engine_set_upscaler_mode(engine, XMETAL_UPSCALER_MODE_SPATIAL) == 0);
  REQUIRE(xmetal_engine_set_frame_interpolation(engine, 0U) == 0);
  REQUIRE(xmetal_engine_set_hdr_edr(engine, 1U) == 0);
  REQUIRE(xmetal_engine_set_target_fps(engine, 120U) == 0);

  // 1. Launch long-running VdSwap title asynchronously.
  REQUIRE(xmetal_engine_launch_title_async(engine, loop_xex.c_str(), profiles_dir.c_str(),
                                           nullptr) == 0);
  REQUIRE(WaitForState(engine, XMETAL_SESSION_RUNNING, std::chrono::milliseconds(5000)));

  // Poll runtime snapshot until at least 2 swaps are observed so frame-time ring is populated.
  XMetalRuntimeSnapshot snap{};
  const auto swap_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(3000);
  while (std::chrono::steady_clock::now() < swap_deadline) {
    REQUIRE(xmetal_engine_get_runtime_snapshot(engine, &snap) == 0);
    if (snap.frame_count >= 2ULL && snap.frame_time_ms > 0.0) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  CHECK(snap.state == XMETAL_SESSION_RUNNING);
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
  REQUIRE(xmetal_engine_copy_frame_times(engine, ring.data(), 120U, &written) == 0);
  REQUIRE(written >= 1U);
  for (uint32_t i = 0U; i < written; ++i) {
    CHECK(ring[i] > 0.0);
  }
  double single_sample = 0.0;
  uint32_t single_written = 0U;
  REQUIRE(xmetal_engine_copy_frame_times(engine, &single_sample, 1U, &single_written) == 0);
  CHECK(single_written == 1U);
  CHECK(single_sample > 0.0);

  // 2. Pause -> idempotent pause -> snapshot/audio-mute while paused -> Resume -> idempotent
  // resume.
  REQUIRE(xmetal_engine_pause(engine) == 0);
  CHECK(xmetal_engine_get_session_state(engine) == XMETAL_SESSION_PAUSED);
  CHECK(xmetal_engine_pause(engine) == 0);
  REQUIRE(xmetal_engine_set_audio_muted(engine, 0U) == 0);
  REQUIRE(xmetal_engine_get_runtime_snapshot(engine, &snap) == 0);
  CHECK(snap.state == XMETAL_SESSION_PAUSED);

  REQUIRE(xmetal_engine_resume(engine) == 0);
  CHECK(xmetal_engine_get_session_state(engine) == XMETAL_SESSION_RUNNING);
  CHECK(xmetal_engine_resume(engine) == 0);

  // 3. Reset restarts the active title cleanly.
  REQUIRE(xmetal_engine_reset(engine) == 0);
  REQUIRE(WaitForState(engine, XMETAL_SESSION_RUNNING, std::chrono::milliseconds(5000)));

  // 4. Stop returns cleanly to IDLE.
  REQUIRE(xmetal_engine_stop(engine) == 0);
  CHECK(xmetal_engine_get_session_state(engine) == XMETAL_SESSION_IDLE);

  // Verify expected state transitions fired through the @c callback.
  {
    std::scoped_lock lock(rec.mutex);
    const auto has_state = [&](XMetalSessionState s) {
      return std::ranges::find(rec.states, s) != rec.states.end();
    };
    CHECK(has_state(XMETAL_SESSION_LOADING));
    CHECK(has_state(XMETAL_SESSION_RUNNING));
    CHECK(has_state(XMETAL_SESSION_PAUSED));
    CHECK(has_state(XMETAL_SESSION_STOPPING));
    CHECK(has_state(XMETAL_SESSION_IDLE));
  }

  // 5. Natural completion of a quick-exiting title: LOADING -> RUNNING -> IDLE.
  REQUIRE(xmetal_engine_launch_title_async(engine, quick_xex.c_str(), profiles_dir.c_str(),
                                           nullptr) == 0);
  REQUIRE(WaitForState(engine, XMETAL_SESSION_IDLE, std::chrono::milliseconds(5000)));
  REQUIRE(xmetal_engine_get_runtime_snapshot(engine, &snap) == 0);
  CHECK(snap.state == XMETAL_SESSION_IDLE);
  CHECK(std::string_view(snap.last_error).empty());

  // 6. Corrupt XEX2, empty dir, and invalid container all transition LOADING -> FAULTED.
  REQUIRE(xmetal_engine_launch_title_async(engine, corrupt_xex.c_str(), nullptr, nullptr) == 0);
  REQUIRE(WaitForState(engine, XMETAL_SESSION_FAULTED, std::chrono::milliseconds(5000)));
  REQUIRE(xmetal_engine_get_runtime_snapshot(engine, &snap) == 0);
  CHECK(snap.state == XMETAL_SESSION_FAULTED);
  CHECK(std::string_view(snap.last_error).size() > 0U);

  const fs::path empty_dir = tmp.path() / "empty_launch_dir";
  fs::create_directories(empty_dir);
  REQUIRE(xmetal_engine_launch_title_async(engine, empty_dir.c_str(), nullptr, nullptr) == 0);
  REQUIRE(WaitForState(engine, XMETAL_SESSION_FAULTED, std::chrono::milliseconds(5000)));
  REQUIRE(xmetal_engine_get_runtime_snapshot(engine, &snap) == 0);
  CHECK(std::string_view(snap.last_error).find("no_primary_xex_found") != std::string_view::npos);

  const fs::path bad_bin = tmp.path() / "bad_launch.bin";
  WriteTextFile(bad_bin, "NOT_A_PACKAGE");
  REQUIRE(xmetal_engine_launch_title_async(engine, bad_bin.c_str(), nullptr, nullptr) == 0);
  REQUIRE(WaitForState(engine, XMETAL_SESSION_FAULTED, std::chrono::milliseconds(5000)));
  REQUIRE(xmetal_engine_get_runtime_snapshot(engine, &snap) == 0);
  CHECK(std::string_view(snap.last_error).find("mount_failed") != std::string_view::npos);

  // 7. Exercise guide button settings bridge call cleanly on initialized engine.
  char guide_err[128]{};
  (void)xmetal_engine_open_guide_button_settings(engine, guide_err, sizeof(guide_err));

  xmetal_engine_destroy(engine);
}

TEST_CASE("Phase 9 Bridge: eDRAM mode CVar, profile TOML read/write round-trip & cache clear",
          "[runtime][bridge][phase9]") {
  ScopedTempDir tmp("config_cache");
  XMetalEngine* engine = xmetal_engine_create();
  REQUIRE(engine != nullptr);

  // 1. eDRAM mode get/set synced with gpu.edram_mode CVar.
  REQUIRE(xmetal_engine_set_edram_mode(engine, XMETAL_EDRAM_MODE_TIER_A) == 0);
  CHECK(xmetal_engine_get_edram_mode(engine) == XMETAL_EDRAM_MODE_TIER_A);
  CHECK(xmetal::gpu::metal4::GetConfiguredEdramModeOverride() ==
        xmetal::gpu::metal4::EdramModeOverride::kTierA);

  REQUIRE(xmetal_engine_set_edram_mode(engine, XMETAL_EDRAM_MODE_TIER_B) == 0);
  CHECK(xmetal_engine_get_edram_mode(engine) == XMETAL_EDRAM_MODE_TIER_B);
  CHECK(xmetal::gpu::metal4::GetConfiguredEdramModeOverride() ==
        xmetal::gpu::metal4::EdramModeOverride::kTierB);

  REQUIRE(xmetal_engine_set_edram_mode(engine, XMETAL_EDRAM_MODE_AUTO) == 0);
  CHECK(xmetal_engine_get_edram_mode(engine) == XMETAL_EDRAM_MODE_AUTO);
  CHECK(xmetal::gpu::metal4::GetConfiguredEdramModeOverride() ==
        xmetal::gpu::metal4::EdramModeOverride::kAuto);

  // 2. Profile TOML write + read round-trip in isolated temp directory.
  const fs::path prof_dir = tmp.path() / "profiles_rw";
  constexpr std::uint32_t k_tid = 0x4D530919U;
  const char* k_valid_toml =
      "title_name = \"Halo 4 Custom\"\n"
      "title_id = \"4D530919\"\n\n"
      "[cvars.gpu]\n"
      "edram_mode = \"tier_b\"\n";

  // Reject malformed TOML and mismatched title_id.
  CHECK(xmetal_engine_write_profile_toml(prof_dir.c_str(), k_tid, "title_name = [broken") != 0);
  CHECK(xmetal_engine_write_profile_toml(prof_dir.c_str(), k_tid, "title_id = \"11223344\"\n") !=
        0);

  // Write valid TOML and read it back.
  REQUIRE(xmetal_engine_write_profile_toml(prof_dir.c_str(), k_tid, k_valid_toml) == 0);

  // Buffer-too-small guard must fail cleanly and still NUL-terminate.
  char tiny_buf[8]{};
  CHECK(xmetal_engine_read_profile_toml(prof_dir.c_str(), k_tid, tiny_buf, sizeof(tiny_buf)) != 0);
  CHECK(tiny_buf[sizeof(tiny_buf) - 1U] == '\0');

  std::array<char, 512U> read_buf{};
  REQUIRE(xmetal_engine_read_profile_toml(prof_dir.c_str(), k_tid, read_buf.data(),
                                          static_cast<uint32_t>(read_buf.size())) == 0);
  CHECK(std::string_view(read_buf.data()) == k_valid_toml);

  // Lowercase hex filename fallback lookup.
  WriteTextFile(prof_dir / "deadbeef.toml", "title_name = \"Lowercase\"\n");
  REQUIRE(xmetal_engine_read_profile_toml(prof_dir.c_str(), 0xDEADBEEFU, read_buf.data(),
                                          static_cast<uint32_t>(read_buf.size())) == 0);
  CHECK(std::string_view(read_buf.data()) == "title_name = \"Lowercase\"\n");
  CHECK(xmetal_engine_read_profile_toml(prof_dir.c_str(), 0x01020304U, read_buf.data(),
                                        static_cast<uint32_t>(read_buf.size())) != 0);

  // 3. Cache clear removes ONLY .xmaot / .mtl4archive files inside configured cache dirs.
  const fs::path aot_dir = tmp.path() / "aot_cache";
  const fs::path shader_dir = tmp.path() / "shader_cache";
  fs::create_directories(aot_dir);
  fs::create_directories(shader_dir);

  WriteTextFile(aot_dir / "sample.xmaot", "aot_data");
  WriteTextFile(aot_dir / "sample.xmaot.tmp.1", "aot_tmp");
  WriteTextFile(aot_dir / "keep.txt", "do_not_delete");
  WriteTextFile(shader_dir / "4D530919_apple11.mtl4archive", "shader_data");
  WriteTextFile(shader_dir / "4D530919_apple11.mtl4archive.tmp.1", "shader_tmp");
  WriteTextFile(shader_dir / "keep.txt", "do_not_delete");

  xmetal::cpu::aot::RegisterAotCVars();
  xmetal::gpu::metal4::RegisterShaderCacheCVars();
  auto& cvars = xmetal::base::CVarRegistry::Instance();
  const std::string prev_aot_dir = cvars.Get<std::string>("cpu.aot_cache_dir").value_or("");
  const std::string prev_shader_dir = cvars.Get<std::string>("gpu.shader_cache_dir").value_or("");
  (void)cvars.Set<std::string>("cpu.aot_cache_dir", aot_dir.string(),
                               xmetal::base::CVarSource::kRuntimeOverride);
  (void)cvars.Set<std::string>("gpu.shader_cache_dir", shader_dir.string(),
                               xmetal::base::CVarSource::kRuntimeOverride);

  REQUIRE(xmetal_engine_clear_caches(engine, 1U, 0U) == 0);
  CHECK_FALSE(fs::exists(aot_dir / "sample.xmaot"));
  CHECK_FALSE(fs::exists(aot_dir / "sample.xmaot.tmp.1"));
  CHECK(fs::exists(aot_dir / "keep.txt"));
  CHECK(fs::exists(shader_dir / "4D530919_apple11.mtl4archive"));

  REQUIRE(xmetal_engine_clear_caches(engine, 0U, 1U) == 0);
  CHECK_FALSE(fs::exists(shader_dir / "4D530919_apple11.mtl4archive"));
  CHECK_FALSE(fs::exists(shader_dir / "4D530919_apple11.mtl4archive.tmp.1"));
  CHECK(fs::exists(shader_dir / "keep.txt"));

  // Restore original cache directory CVars cleanly.
  (void)cvars.Set<std::string>("cpu.aot_cache_dir", prev_aot_dir,
                               xmetal::base::CVarSource::kRuntimeOverride);
  (void)cvars.Set<std::string>("gpu.shader_cache_dir", prev_shader_dir,
                               xmetal::base::CVarSource::kRuntimeOverride);

  xmetal_engine_destroy(engine);
}

TEST_CASE("Phase 9 Bridge: 5 consecutive create/launch/pause/resume/stop/destroy cycles",
          "[runtime][bridge][phase9]") {
  ScopedTempDir tmp("five_cycles");
  const fs::path loop_xex = tmp.path() / "cycle_title.xex";
  WriteBinaryFile(loop_xex, BuildSyntheticPhase9Xex(/*loop_forever=*/true));

  for (int cycle = 0; cycle < 5; ++cycle) {
    XMetalEngine* engine = xmetal_engine_create();
    REQUIRE(engine != nullptr);
    RecordedStates rec;
    REQUIRE(xmetal_engine_set_state_change_callback(engine, &StateCallbackRecorder, &rec) == 0);
    REQUIRE(xmetal_engine_launch_title_async(engine, loop_xex.c_str(), nullptr, nullptr) == 0);
    REQUIRE(WaitForState(engine, XMETAL_SESSION_RUNNING, std::chrono::milliseconds(5000)));
    REQUIRE(xmetal_engine_pause(engine) == 0);
    CHECK(xmetal_engine_get_session_state(engine) == XMETAL_SESSION_PAUSED);
    REQUIRE(xmetal_engine_resume(engine) == 0);
    CHECK(xmetal_engine_get_session_state(engine) == XMETAL_SESSION_RUNNING);
    REQUIRE(xmetal_engine_stop(engine) == 0);
    CHECK(xmetal_engine_get_session_state(engine) == XMETAL_SESSION_IDLE);
    xmetal_engine_destroy(engine);
  }
}
