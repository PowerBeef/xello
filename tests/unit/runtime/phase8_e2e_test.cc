// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/base/bit_ops.h"
#include "xmetal/base/cvar.h"
#include "xmetal/base/endian.h"
#include "xmetal/bridge/xmetal_bridge.h"
#include "xmetal/cpu/a64/a64_backend.h"
#include "xmetal/cpu/aot/aot_cache_manager.h"
#include "xmetal/cpu/hir/hir_builder.h"
#include "xmetal/cpu/ppc/ppc_context.h"
#include "xmetal/gpu/metal4/metalfx_presenter.h"
#include "xmetal/gpu/metal4/pipeline_cache.h"
#include "xmetal/kernel/xex_headers.h"
#include "xmetal/memory/memory.h"
#include "xmetal/runtime/emulator.h"
#include "xmetal/runtime/telemetry.h"

#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using xmetal::base::AlignUp;
using xmetal::base::StoreBigEndian;
using xmetal::base::StoreLittleEndian;
using namespace xmetal::kernel;
using namespace xmetal::runtime;

// Minimal big-endian PPC64 encoders for a synthetic Phase 8 E2E XEX2 title.
[[nodiscard]] constexpr std::uint32_t PpcAddi(std::uint32_t rd, std::uint32_t ra,
                                              std::int16_t simm) noexcept {
  return (14U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(simm));
}

[[nodiscard]] constexpr std::uint32_t PpcAddis(std::uint32_t rd, std::uint32_t ra,
                                               std::int16_t simm) noexcept {
  return (15U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(simm));
}

[[nodiscard]] constexpr std::uint32_t PpcOri(std::uint32_t ra, std::uint32_t rs,
                                             std::uint16_t uimm) noexcept {
  return (24U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) | uimm;
}

[[nodiscard]] constexpr std::uint32_t PpcStw(std::uint32_t rs, std::uint32_t ra,
                                             std::int16_t disp) noexcept {
  return (36U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(disp));
}

[[nodiscard]] constexpr std::uint32_t PpcMflr(std::uint32_t rd) noexcept {
  return (31U << 26U) | ((rd & 31U) << 21U) | (8U << 16U) | (339U << 1U);
}

[[nodiscard]] constexpr std::uint32_t PpcMtlr(std::uint32_t rs) noexcept {
  return (31U << 26U) | ((rs & 31U) << 21U) | (8U << 16U) | (467U << 1U);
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
constexpr std::uint32_t k_main_va = k_img_base + k_main_rva;
constexpr std::uint32_t k_helper_va = k_img_base + k_helper_rva;
constexpr std::uint32_t k_data_va = k_img_base + 0x3000U;
constexpr std::uint32_t k_phase8_title_id = 0x584D0008U;
constexpr std::uint32_t k_phase8_media_id = 0x08080808U;

class ScopedTempDir {
 public:
  explicit ScopedTempDir(std::string_view tag) {
    const auto stamp =
        static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    path_ = fs::temp_directory_path() /
            ("xmetal_phase8_e2e_" + std::string(tag) + "_" + std::to_string(stamp));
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

[[nodiscard]] std::vector<std::byte> BuildSyntheticPhase8Xex() {
  std::vector<std::byte> pe(k_img_size, std::byte{0});
  auto* pe_u8 = reinterpret_cast<std::uint8_t*>(pe.data());

  StoreLittleEndian<std::uint16_t>(pe_u8 + 0x00U, 0x5A4DU);  // "MZ"
  constexpr std::uint32_t k_pe_off = 0x80U;
  StoreLittleEndian<std::uint32_t>(pe_u8 + 0x3CU, k_pe_off);
  StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_off, 0x00004550U);  // "PE\0\0"
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 4U, 0x01F2U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 6U, 3U);  // 3 sections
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
  write_sec(1U, ".data", 0x3000U, 0x2000U, 0xC0000040U);
  write_sec(2U, ".pdata", 0x5000U, 0x1000U, 0x40000040U);

  // Helper function at k_helper_va: sums r3 = r3 + r4; blr
  const std::array<std::uint32_t, 2U> helper_words = {
      PpcAddi(3U, 3U, 7),
      k_ppc_blr,
  };
  for (std::size_t i = 0U; i < helper_words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(pe_u8 + k_helper_rva + (i * 4U), helper_words[i]);
  }

  // Main function at k_main_va:
  //   mflr r12
  //   li r3, 0
  //   li r5, 80
  // loop:
  //   bl k_helper_va
  //   addi r5, r5, -1
  //   cmpwi r5, 0
  //   bne loop
  //   lis r6, hi(k_data_va)
  //   ori r6, r6, lo(k_data_va)
  //   stw r3, 0(r6)
  //   mtlr r12
  //   blr
  std::vector<std::uint32_t> main_words;
  const auto cur_pc = [&]() {
    return k_main_va + static_cast<std::uint32_t>(main_words.size() * 4U);
  };
  main_words.push_back(PpcMflr(12U));
  main_words.push_back(PpcAddi(3U, 0U, 0));
  main_words.push_back(PpcAddi(5U, 0U, 80));
  const std::uint32_t loop_pc = cur_pc();
  main_words.push_back(PpcBl(cur_pc(), k_helper_va));
  main_words.push_back(PpcAddi(5U, 5U, -1));
  main_words.push_back(PpcCmpwi(5U, 0));
  main_words.push_back(PpcBne(cur_pc(), loop_pc));
  main_words.push_back(PpcAddis(6U, 0U, static_cast<std::int16_t>((k_data_va >> 16U) & 0xFFFFU)));
  main_words.push_back(PpcOri(6U, 6U, static_cast<std::uint16_t>(k_data_va & 0xFFFFU)));
  main_words.push_back(PpcStw(3U, 6U, 0));
  main_words.push_back(PpcMtlr(12U));
  main_words.push_back(k_ppc_blr);

  for (std::size_t i = 0U; i < main_words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(pe_u8 + k_main_rva + (i * 4U), main_words[i]);
  }

  // .pdata entries for main and helper.
  auto write_pdata = [&](std::size_t idx, std::uint32_t va, std::uint32_t insn_count) {
    std::uint8_t* p = pe_u8 + 0x5000U + (idx * 8U);
    StoreBigEndian<std::uint32_t>(p + 0U, va);
    StoreBigEndian<std::uint32_t>(p + 4U, 1U | ((insn_count & 0x3FFFFFU) << 8U) | (1U << 30U));
  };
  write_pdata(0U, k_main_va, static_cast<std::uint32_t>(main_words.size()));
  write_pdata(1U, k_helper_va, static_cast<std::uint32_t>(helper_words.size()));

  // Wrap PE32 into a minimal unencrypted raw XEX2 image.
  std::vector<std::byte> hdr;
  const auto append_zeros = [&](std::size_t n) -> std::size_t {
    const std::size_t off = hdr.size();
    hdr.resize(off + n, std::byte{0});
    return off;
  };
  const auto align_hdr = [&](std::size_t align) {
    hdr.resize(AlignUp<std::size_t>(hdr.size(), align), std::byte{0});
  };

  constexpr std::uint32_t k_opt_count = 5U;
  (void)append_zeros(sizeof(Xex2RawHeader) + (k_opt_count * sizeof(Xex2RawOptHeader)));
  std::vector<Xex2OptHeader> opts;
  const auto add_opt = [&](Xex2OptHeaderKey key, std::uint32_t val) {
    opts.push_back(Xex2OptHeader{.key = static_cast<std::uint32_t>(key), .value = val});
  };

  align_hdr(4U);
  const auto fmt_off = static_cast<std::uint32_t>(append_zeros(8U));
  StoreBigEndian<std::uint32_t>(reinterpret_cast<std::uint8_t*>(hdr.data()) + fmt_off + 0U, 8U);
  StoreBigEndian<std::uint16_t>(reinterpret_cast<std::uint8_t*>(hdr.data()) + fmt_off + 4U, 0U);
  StoreBigEndian<std::uint16_t>(reinterpret_cast<std::uint8_t*>(hdr.data()) + fmt_off + 6U, 0U);
  add_opt(Xex2OptHeaderKey::kBaseFileFormat, fmt_off);

  align_hdr(4U);
  const auto exec_off = static_cast<std::uint32_t>(append_zeros(sizeof(Xex2RawExecutionInfo)));
  auto* exec_raw = reinterpret_cast<Xex2RawExecutionInfo*>(hdr.data() + exec_off);
  exec_raw->media_id = k_phase8_media_id;
  exec_raw->title_id = k_phase8_title_id;
  add_opt(Xex2OptHeaderKey::kExecutionInfo, exec_off);

  add_opt(Xex2OptHeaderKey::kEntryPoint, k_main_va);
  add_opt(Xex2OptHeaderKey::kImageBaseAddress, k_img_base);
  add_opt(Xex2OptHeaderKey::kDefaultStackSize, 0x10000U);

  align_hdr(16U);
  const auto sec_off = static_cast<std::uint32_t>(append_zeros(sizeof(Xex2RawSecurityInfo)));
  auto* sec_raw = reinterpret_cast<Xex2RawSecurityInfo*>(hdr.data() + sec_off);
  sec_raw->header_size = static_cast<std::uint32_t>(sizeof(Xex2RawSecurityInfo));
  sec_raw->image_size = k_img_size;
  sec_raw->load_address = k_img_base;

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

}  // namespace

TEST_CASE("Phase 8 E2E: Emulator cold->warm Tier-2 AOT cache lifecycle and SMC invalidation",
          "[runtime][phase8][aot]") {
  ScopedTempDir tmp("aot_lifecycle");
  const std::vector<std::byte> xex_bytes = BuildSyntheticPhase8Xex();

  // 1. Cold boot: register .pdata, execute title, compile hot functions on Efficiency core, flush.
  {
    Emulator emu;
    EmulatorConfig cfg{};
    cfg.gpu_backend = GpuBackendKind::kNull;
    cfg.audio_backend = AudioBackendKind::kNull;
    cfg.input_backend = InputBackendKind::kNull;
    cfg.enable_vblank_thread = false;
    cfg.enable_audio_pump = false;
    cfg.enable_aot_cache = true;
    cfg.aot_cache_dir = tmp.path();

    REQUIRE(emu.Initialize(cfg));
    REQUIRE(emu.aot_cache() != nullptr);
    REQUIRE(emu.aot_cache()->IsInitialized());

    const BootReport cold = emu.LaunchXexBuffer("phase8_cold.xex", xex_bytes, 3000U);
    REQUIRE(cold.ok);
    REQUIRE_FALSE(cold.crashed);
    REQUIRE_FALSE(cold.aot_warm_cache_loaded);
    REQUIRE(emu.memory()->Read<std::uint32_t>(k_data_va) == 560U);  // 80 * 7

    // Confirm .pdata bounds registered and compile both guest functions on Efficiency-core worker.
    REQUIRE(emu.aot_cache()->profiler().LookupFunctionEnd(k_main_va) > k_main_va);
    REQUIRE(emu.aot_cache()->profiler().LookupFunctionEnd(k_helper_va) > k_helper_va);

    REQUIRE(emu.aot_cache()->EnqueueCandidate(xmetal::cpu::aot::HotFunctionCandidate{
        .guest_addr = k_main_va,
        .guest_end_addr = emu.aot_cache()->profiler().LookupFunctionEnd(k_main_va),
        .execution_count = 100U,
    }));
    REQUIRE(emu.aot_cache()->EnqueueCandidate(xmetal::cpu::aot::HotFunctionCandidate{
        .guest_addr = k_helper_va,
        .guest_end_addr = emu.aot_cache()->profiler().LookupFunctionEnd(k_helper_va),
        .execution_count = 100U,
    }));
    emu.aot_cache()->WaitForBackgroundIdle();
    REQUIRE(emu.aot_cache()->Stats().background_compiled_functions >= 2U);

    // Shutdown() atomically flushes the .xmaot archive to disk with zero leaks.
    emu.Shutdown();
  }

  // Verify content-addressed .xmaot file exists on disk.
  std::size_t xmaot_files = 0U;
  for (const auto& entry : fs::directory_iterator(tmp.path())) {
    if (entry.path().extension() == ".xmaot") {
      ++xmaot_files;
      REQUIRE(fs::file_size(entry.path()) > 0U);
    }
  }
  REQUIRE(xmaot_files == 1U);

  // 2. Warm boot on a fresh Emulator: loads .xmaot in 1 W^X toggle, executes with 0 gameplay W^X!
  {
    Emulator warm_emu;
    EmulatorConfig cfg{};
    cfg.gpu_backend = GpuBackendKind::kNull;
    cfg.audio_backend = AudioBackendKind::kNull;
    cfg.input_backend = InputBackendKind::kNull;
    cfg.enable_vblank_thread = false;
    cfg.enable_audio_pump = false;
    cfg.enable_aot_cache = true;
    cfg.aot_cache_dir = tmp.path();

    REQUIRE(warm_emu.Initialize(cfg));
    const BootReport warm = warm_emu.LaunchXexBuffer("phase8_warm.xex", xex_bytes, 3000U);
    REQUIRE(warm.ok);
    REQUIRE_FALSE(warm.crashed);
    REQUIRE(warm.aot_warm_cache_loaded);
    REQUIRE(warm.aot_warm_loaded_functions >= 2U);
    REQUIRE(warm.aot_warm_load_ms < 500.0);
    REQUIRE(warm_emu.memory()->Read<std::uint32_t>(k_data_va) == 560U);

    const TelemetrySnapshot snap = warm_emu.CaptureTelemetry();
    REQUIRE(snap.aot_enabled);
    REQUIRE(snap.aot_warm_cache_loaded);
    REQUIRE(snap.aot_warm_loaded_functions >= 2U);
    REQUIRE(snap.aot_active_functions >= 2U);
    REQUIRE(snap.aot_warm_boot_wx_toggles == 1U);
    REQUIRE(snap.aot_gameplay_wx_toggles == 0U);

    // 3. SMC invalidation clears intersecting AOT code with 0 gameplay W^X toggles!
    const std::size_t inv = warm_emu.InvalidateGuestCodeRange(k_helper_va, 16U);
    REQUIRE(inv >= 1U);
    const TelemetrySnapshot after_smc = warm_emu.CaptureTelemetry();
    REQUIRE(after_smc.aot_smc_invalidations >= 1U);
    REQUIRE(after_smc.aot_gameplay_wx_toggles == 0U);

    warm_emu.Shutdown();
  }
}

TEST_CASE("Phase 8 E2E: TelemetrySnapshot Phase 8 JSON/summary formatting & presentation controls",
          "[runtime][phase8][telemetry]") {
  Emulator emu;
  EmulatorConfig cfg{};
  cfg.gpu_backend = GpuBackendKind::kNull;
  cfg.audio_backend = AudioBackendKind::kNull;
  cfg.input_backend = InputBackendKind::kNull;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;
  REQUIRE(emu.Initialize(cfg));

  emu.SetUpscalerMode(xmetal::gpu::metal4::UpscalerMode::kTemporal);
  emu.SetFrameInterpolationEnabled(true);
  emu.SetHdrEdrEnabled(false);
  emu.SetTargetFps(60U);
  REQUIRE(emu.AttachPresentationLayer(nullptr));
  REQUIRE_FALSE(emu.HasAttachedPresentationLayer());

  REQUIRE(emu.GetUpscalerMode() == xmetal::gpu::metal4::UpscalerMode::kTemporal);
  REQUIRE(emu.IsFrameInterpolationEnabled());
  REQUIRE_FALSE(emu.IsHdrEdrEnabled());
  REQUIRE(emu.GetTargetFps() == 60U);

  const TelemetrySnapshot snap = emu.CaptureTelemetry();
  REQUIRE(snap.upscaler_mode ==
          static_cast<std::uint8_t>(xmetal::gpu::metal4::UpscalerMode::kTemporal));
  REQUIRE(snap.frame_interpolation_enabled);
  REQUIRE_FALSE(snap.hdr_edr_enabled);
  REQUIRE(snap.target_fps == 60U);

  const std::string json = FormatTelemetryJson(snap);
  CHECK(json.find("\"aot_enabled\":true") != std::string::npos);
  CHECK(json.find("\"aot_warm_boot_wx_toggles\":") != std::string::npos);
  CHECK(json.find("\"shader_archive_loaded\":") != std::string::npos);
  CHECK(json.find("\"upscaler_mode\":\"temporal\"") != std::string::npos);
  CHECK(json.find("\"frame_interpolation_enabled\":true") != std::string::npos);
  CHECK(json.find("\"hdr_edr_enabled\":false") != std::string::npos);
  CHECK(json.find("\"target_fps\":60") != std::string::npos);

  const std::string summary = FormatTelemetrySummary(snap);
  CHECK(summary.find("upscaler=temporal") != std::string::npos);
  CHECK(summary.find("fi=1") != std::string::npos);
  CHECK(summary.find("fps_cap=60") != std::string::npos);

  emu.DetachPresentationLayer();
  emu.Shutdown();
}

TEST_CASE("Phase 8 E2E: XMetalBridge C99 performance telemetry, settings & null/range guards",
          "[runtime][bridge][phase8]") {
  // Null/invalid-argument guard coverage.
  XMetalPerformanceTelemetry perf{};
  CHECK(xmetal_engine_get_performance_telemetry(nullptr, &perf) != 0);
  CHECK(xmetal_engine_set_upscaler_mode(nullptr, XMETAL_UPSCALER_MODE_SPATIAL) != 0);
  CHECK(xmetal_engine_set_frame_interpolation(nullptr, 1U) != 0);
  CHECK(xmetal_engine_set_hdr_edr(nullptr, 1U) != 0);
  CHECK(xmetal_engine_set_target_fps(nullptr, 120U) != 0);
  CHECK(xmetal_engine_attach_metal_layer(nullptr, nullptr) != 0);
  CHECK(xmetal_engine_detach_metal_layer(nullptr) != 0);

  XMetalEngine* engine = xmetal_engine_create();
  REQUIRE(engine != nullptr);

  CHECK(xmetal_engine_get_performance_telemetry(engine, nullptr) != 0);
  REQUIRE(xmetal_engine_get_performance_telemetry(engine, &perf) == 0);
  CHECK(perf.aot_enabled == 1U);
  CHECK(perf.aot_gameplay_wx_toggles == 0U);
  CHECK(perf.target_fps == 120U);

  // Exercise all valid upscaler modes + reject invalid enum value.
  REQUIRE(xmetal_engine_set_upscaler_mode(engine, XMETAL_UPSCALER_MODE_NONE) == 0);
  REQUIRE(xmetal_engine_get_performance_telemetry(engine, &perf) == 0);
  CHECK(perf.upscaler_mode == static_cast<uint8_t>(XMETAL_UPSCALER_MODE_NONE));

  REQUIRE(xmetal_engine_set_upscaler_mode(engine, XMETAL_UPSCALER_MODE_TEMPORAL) == 0);
  REQUIRE(xmetal_engine_get_performance_telemetry(engine, &perf) == 0);
  CHECK(perf.upscaler_mode == static_cast<uint8_t>(XMETAL_UPSCALER_MODE_TEMPORAL));

  REQUIRE(xmetal_engine_set_upscaler_mode(engine, XMETAL_UPSCALER_MODE_SPATIAL) == 0);
  REQUIRE(xmetal_engine_get_performance_telemetry(engine, &perf) == 0);
  CHECK(perf.upscaler_mode == static_cast<uint8_t>(XMETAL_UPSCALER_MODE_SPATIAL));

  CHECK(xmetal_engine_set_upscaler_mode(engine, static_cast<XMetalUpscalerMode>(99)) != 0);

  // Frame interpolation, HDR/EDR, target FPS (including 0 uncapped and >240 rejection).
  REQUIRE(xmetal_engine_set_frame_interpolation(engine, 1U) == 0);
  REQUIRE(xmetal_engine_set_hdr_edr(engine, 0U) == 0);
  REQUIRE(xmetal_engine_set_target_fps(engine, 60U) == 0);
  REQUIRE(xmetal_engine_get_performance_telemetry(engine, &perf) == 0);
  CHECK(perf.frame_interpolation_enabled == 1U);
  CHECK(perf.hdr_edr_enabled == 0U);
  CHECK(perf.target_fps == 60U);

  REQUIRE(xmetal_engine_set_frame_interpolation(engine, 0U) == 0);
  REQUIRE(xmetal_engine_set_hdr_edr(engine, 1U) == 0);
  REQUIRE(xmetal_engine_set_target_fps(engine, 0U) == 0);
  REQUIRE(xmetal_engine_get_performance_telemetry(engine, &perf) == 0);
  CHECK(perf.frame_interpolation_enabled == 0U);
  CHECK(perf.hdr_edr_enabled == 1U);
  CHECK(perf.target_fps == 0U);

  CHECK(xmetal_engine_set_target_fps(engine, 241U) != 0);
  CHECK(xmetal_engine_set_target_fps(engine, 120U) == 0);

  // Headless attach (nullptr CAMetalLayer) and detach must succeed cleanly.
  REQUIRE(xmetal_engine_attach_metal_layer(engine, nullptr) == 0);
  REQUIRE(xmetal_engine_get_performance_telemetry(engine, &perf) == 0);
  CHECK(perf.layer_attached == 0U);
  REQUIRE(xmetal_engine_detach_metal_layer(engine) == 0);

  xmetal_engine_destroy(engine);
}

TEST_CASE("Phase 8 regression: Tier-1 A64 64-bit dynamic kSha with spilled src1 is bit-exact",
          "[a64][phase8]") {
  using namespace xmetal::cpu::a64;
  using namespace xmetal::cpu::hir;
  using namespace xmetal::cpu::ppc;

  xmetal::memory::Memory mem;
  REQUIRE(mem.Initialize());
  A64Backend backend;
  A64BackendConfig cfg{};
  cfg.code_cache_size = 4ULL * 1024ULL * 1024ULL;
  cfg.install_exception_handler = false;
  REQUIRE(backend.Initialize(&mem, cfg));

  // Force src1 into a spilled stack slot by keeping 18 live 64-bit values across kSha!
  HIRBuilder b;
  b.SetGuestRange(0x82060000U, 0x82060080U);
  b.SetGuestPc(0x82060000U);

  std::array<HIRValue*, 18U> vals{};
  for (std::uint32_t i = 0U; i < 18U; ++i) {
    vals[i] = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U + i)), TypeName::kInt64);
  }
  HIRValue* shift_amt =
      b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(25U)), TypeName::kInt64);

  // Shift every live value (including spilled ones) by dynamic shift_amt and sum them.
  HIRValue* acc = b.LoadConstantUint64(0ULL);
  for (std::uint32_t i = 0U; i < 18U; ++i) {
    HIRValue* shifted = b.Sha(vals[i], shift_amt);
    acc = b.Add(acc, shifted);
  }
  // Keep originals live past shifts to force spilling!
  for (std::uint32_t i = 0U; i < 18U; ++i) {
    acc = b.Xor(acc, vals[i]);
  }
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), acc);
  b.Return();
  b.Finalize();

  const A64CompileResult comp = backend.CompileHIR(b.Module(), 0x82060000U, "ksha_spill_test");
  REQUIRE(comp.ok);

  for (const std::uint64_t sh : {0ULL, 1ULL, 13ULL, 63ULL, 64ULL, 100ULL}) {
    PPCContext ctx{};
    std::uint64_t expected = 0ULL;
    for (std::uint32_t i = 0U; i < 18U; ++i) {
      const std::int64_t v =
          ((i & 1U) == 0U) ? static_cast<std::int64_t>(0x8000000012345678ULL + (i * 0x10001ULL))
                           : static_cast<std::int64_t>(0x123456789ABCDEF0ULL + (i * 0x777ULL));
      ctx.r[3U + i] = static_cast<std::uint64_t>(v);
      const std::uint64_t eff_sh = (sh >= 64ULL) ? 63ULL : sh;
      expected += static_cast<std::uint64_t>(v >> eff_sh);
    }
    for (std::uint32_t i = 0U; i < 18U; ++i) {
      expected ^= ctx.r[3U + i];
    }
    ctx.r[25U] = sh;

    REQUIRE(backend.ExecuteHostCode(&ctx, comp.host_code));
    REQUIRE(ctx.r[3U] == expected);
  }

  backend.Shutdown();
  mem.Shutdown();
}
