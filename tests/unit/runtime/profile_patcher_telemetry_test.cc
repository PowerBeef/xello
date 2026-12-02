// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/audio_system.h"
#include "xello/base/cvar.h"
#include "xello/bridge/xello_bridge.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/gpu/metal4/metalfx_presenter.h"
#include "xello/gpu/metal4/pipeline_cache.h"
#include "xello/memory/dirty_tracker.h"
#include "xello/memory/memory.h"
#include "xello/runtime/patcher.h"
#include "xello/runtime/telemetry.h"
#include "xello/runtime/title_profile.h"

#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>

namespace {

class ScopedTempDir {
 public:
  explicit ScopedTempDir(std::string_view tag) {
    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() /
            ("xello_runtime_test_" + std::string(tag) + "_" + std::to_string(now_ns));
    std::filesystem::create_directories(path_);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  ScopedTempDir(const ScopedTempDir&) = delete;
  ScopedTempDir& operator=(const ScopedTempDir&) = delete;

  [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

  void WriteFile(std::string_view filename, std::string_view content) const {
    const auto file_path = path_ / filename;
    std::ofstream out(file_path, std::ios::out | std::ios::binary | std::ios::trunc);
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
  }

 private:
  std::filesystem::path path_;
};

}  // namespace

TEST_CASE("TitleProfile parses metadata and [cvars] and respects kProfileToml CVar precedence",
          "[runtime][profile]") {
  using namespace xello::base;
  using namespace xello::runtime;

  // FormatTitleId & ParseTitleId edge cases.
  CHECK(TitleProfile::FormatTitleId(0x4D5307E6U) == "4D5307E6");
  CHECK(TitleProfile::FormatTitleId(0x000000ABU) == "000000AB");
  CHECK(TitleProfile::ParseTitleId("4D5307E6") == 0x4D5307E6U);
  CHECK(TitleProfile::ParseTitleId(" 0x4d530919 ") == 0x4D530919U);
  CHECK(TitleProfile::ParseTitleId("0X1") == 1U);
  CHECK_FALSE(TitleProfile::ParseTitleId("").has_value());
  CHECK_FALSE(TitleProfile::ParseTitleId("0x").has_value());
  CHECK_FALSE(TitleProfile::ParseTitleId("123456789").has_value());
  CHECK_FALSE(TitleProfile::ParseTitleId("4D53ZZZZ").has_value());

  // Parse both flat dotted keys and nested tables inside [cvars].
  constexpr std::string_view profile_toml = R"(
    title_name = "Halo 4"
    title_id = "4D530919"
    notes = "Verify both flat dotted keys and nested tables"

    [cvars]
    "memory.protect_zero" = false
    "cpu.clock_scale" = 1.25
    "cpu.jit_code_cache_mb" = 96

    [cvars.gpu]
    edram_mode = "tier_b"
    resolution-scale = 2

    [cvars.apu]
    force_stereo = true
  )";

  const auto parsed = TitleProfile::ParseFromString(profile_toml);
  REQUIRE(parsed.ok);
  CHECK(parsed.profile.title_name == "Halo 4");
  CHECK(parsed.profile.title_id == 0x4D530919U);
  CHECK(parsed.profile.notes == "Verify both flat dotted keys and nested tables");
  CHECK(parsed.profile.cvars.size() == 6U);

  REQUIRE(parsed.profile.FindCVar("memory.protect_zero") != nullptr);
  CHECK_FALSE(std::get<bool>(*parsed.profile.FindCVar("memory.protect_zero")));
  REQUIRE(parsed.profile.FindCVar("gpu.edram_mode") != nullptr);
  CHECK(std::get<std::string>(*parsed.profile.FindCVar("gpu.edram_mode")) == "tier_b");
  REQUIRE(parsed.profile.FindCVar("gpu.resolution-scale") != nullptr);
  CHECK(std::get<std::int64_t>(*parsed.profile.FindCVar("gpu.resolution_scale")) == 2);
  CHECK(parsed.profile.FindCVar("nonexistent.key") == nullptr);

  // Apply to CVarRegistry and verify strict precedence:
  // CLI > Env > Profile TOML > Global TOML > Default, including late registration.
  CVarRegistry registry;
  auto protect_zero = registry.Register<bool>("memory", "protect_zero", true);
  auto edram_mode = registry.Register<std::string>("gpu", "edram_mode", std::string("auto"));
  auto force_stereo = registry.Register<bool>("apu", "force_stereo", false);
  auto clock_scale = registry.Register<double>("cpu", "clock_scale", 1.0);
  auto jit_cache_mb = registry.Register<std::uint64_t>("cpu", "jit_code_cache_mb", 128ULL);

  // Global TOML sets edram_mode = "tier_a" and protect_zero = true.
  REQUIRE(registry
              .LoadTomlString(R"(
                [memory]
                protect_zero = true
                [gpu]
                edram_mode = "tier_a"
              )",
                              CVarSource::kGlobalToml)
              .ok);
  CHECK(edram_mode.Get() == "tier_a");
  CHECK(edram_mode.Source() == CVarSource::kGlobalToml);

  // Env overrides force_stereo = false (higher precedence than kProfileToml).
  const std::unordered_map<std::string, std::string> env = {
      {"XELLO_APU_FORCE_STEREO", "false"},
  };
  REQUIRE(registry.LoadFromEnvironmentMap(env) == 1U);
  CHECK(force_stereo.Source() == CVarSource::kEnv);

  // CLI overrides clock_scale = 2.0 (higher precedence than kProfileToml).
  const std::array<std::string_view, 1> cli_args = {"--cpu.clock_scale=2.0"};
  const auto cli_res = registry.ParseCommandLine(cli_args);
  CHECK(cli_res.errors.empty());
  CHECK(clock_scale.Get() == Catch::Approx(2.0));
  CHECK(clock_scale.Source() == CVarSource::kCli);

  // Apply profile at kProfileToml precedence.
  const auto apply_res = parsed.profile.ApplyTo(registry);
  REQUIRE(apply_res.ok);
  CHECK(apply_res.entries_loaded == 6U);
  CHECK(apply_res.pending_count == 1U);  // gpu.resolution_scale not registered yet

  // Profile overrides Global TOML and Default.
  CHECK_FALSE(protect_zero.Get());
  CHECK(protect_zero.Source() == CVarSource::kProfileToml);
  CHECK(edram_mode.Get() == "tier_b");
  CHECK(edram_mode.Source() == CVarSource::kProfileToml);
  CHECK(jit_cache_mb.Get() == 96ULL);
  CHECK(jit_cache_mb.Source() == CVarSource::kProfileToml);

  // Env and CLI retain precedence over Profile TOML.
  CHECK_FALSE(force_stereo.Get());
  CHECK(force_stereo.Source() == CVarSource::kEnv);
  CHECK(clock_scale.Get() == Catch::Approx(2.0));
  CHECK(clock_scale.Source() == CVarSource::kCli);

  // Late-registered CVar receives pending kProfileToml override automatically.
  auto res_scale = registry.Register<std::int64_t>("gpu", "resolution_scale", 1);
  CHECK(res_scale.Get() == 2);
  CHECK(res_scale.Source() == CVarSource::kProfileToml);

  // Empty profile and large uint64 manual override paths.
  TitleProfile empty_profile{};
  const auto empty_res = empty_profile.ApplyTo(registry);
  CHECK(empty_res.ok);
  CHECK(empty_res.entries_loaded == 0U);

  auto big_u64 = registry.Register<std::uint64_t>("test", "big_u64", 0ULL);
  TitleProfile big_profile{};
  big_profile.cvars.emplace_back("test.big_u64", CVarValue{0xF000000000000001ULL});
  big_profile.cvars.emplace_back("test.unregistered_big_u64", CVarValue{0xF000000000000002ULL});
  const auto big_res = big_profile.ApplyTo(registry);
  CHECK(big_res.ok);
  CHECK(big_res.applied_count == 1U);
  CHECK(big_res.pending_count == 1U);
  CHECK(big_u64.Get() == 0xF000000000000001ULL);
  CHECK(big_u64.Source() == CVarSource::kProfileToml);
}

TEST_CASE("TitleProfile file loading, directory lookup, and validation errors",
          "[runtime][profile]") {
  using namespace xello::runtime;

  ScopedTempDir dir("profiles");
  dir.WriteFile("4D5307E6.toml", R"(
    title_name = "Halo 3"
    title_id = 0x4D5307E6
    notes = "Integer title_id test"
  )");
  dir.WriteFile("454108ab.toml", R"(
    title_name = "Lowercase Filename Fallback"
  )");
  dir.WriteFile("11112222.toml", R"(
    title_name = "Mismatched ID"
    title_id = "99998888"
  )");

  const auto halo3 = TitleProfile::LoadForTitle(dir.path(), 0x4D5307E6U);
  REQUIRE(halo3.ok);
  CHECK(halo3.profile.title_name == "Halo 3");
  CHECK(halo3.profile.title_id == 0x4D5307E6U);
  CHECK(halo3.profile.source_path == dir.path() / "4D5307E6.toml");

  // Lowercase filename fallback & implicit title_id assignment when omitted in file.
  const auto fallback = TitleProfile::LoadForTitle(dir.path(), 0x454108ABU);
  REQUIRE(fallback.ok);
  CHECK(fallback.profile.title_id == 0x454108ABU);
  CHECK(fallback.profile.title_name == "Lowercase Filename Fallback");

  // Mismatched title_id inside file fails cleanly.
  const auto mismatch = TitleProfile::LoadForTitle(dir.path(), 0x11112222U);
  CHECK_FALSE(mismatch.ok);
  CHECK(!mismatch.error_message.empty());

  // Missing file fails cleanly.
  const auto missing = TitleProfile::LoadForTitle(dir.path(), 0xDEADBEEFU);
  CHECK_FALSE(missing.ok);

  // Malformed TOML and field type errors.
  CHECK_FALSE(TitleProfile::ParseFromString("title_name = [unterminated").ok);
  CHECK_FALSE(TitleProfile::ParseFromString("title_name = 123").ok);
  CHECK_FALSE(TitleProfile::ParseFromString("title_id = \"NOTHEX\"").ok);
  CHECK_FALSE(TitleProfile::ParseFromString("title_id = -5").ok);
  CHECK_FALSE(TitleProfile::ParseFromString("title_id = true").ok);
  CHECK_FALSE(TitleProfile::ParseFromString("notes = 42").ok);
  CHECK_FALSE(TitleProfile::ParseFromString("cvars = 42").ok);
  CHECK_FALSE(TitleProfile::ParseFromString("[cvars]\n\"bad.arr\" = [1, 2, 3]\n").ok);
}

TEST_CASE("Patcher applies all big-endian TOML patch types to Memory and validates bounds",
          "[runtime][patcher]") {
  using namespace xello::memory;
  using namespace xello::runtime;

  Memory memory;
  REQUIRE(memory.Initialize());

  // Allocate an execute-read title region (like an XEX2 .text section at 0x82000000) and a
  // physical mirror allocation to test both VirtualHeap permission restoration & DirtyTracker.
  REQUIRE(memory.AllocateAt(0x82000000U, 0x4000U, PageAccess::kExecuteRead));
  const std::uint32_t phys_addr = memory.AllocatePhysical(0x4000U, 0x1000U, PageAccess::kReadWrite);
  REQUIRE(phys_addr != 0U);
  memory.dirty_tracker().ResetAllClean();

  // Pre-fill string target with sentinel bytes to confirm exact length (no trailing NUL clobber).
  REQUIRE(memory.Protect(0x82000000U, 0x1000U, PageAccess::kExecuteReadWrite));
  memory.FillGuest(0x82000200U, 0xAAU, 16U);
  REQUIRE(memory.Protect(0x82000000U, 0x1000U, PageAccess::kExecuteRead));
  REQUIRE(memory.QueryProtect(0x82000000U) == PageAccess::kExecuteRead);

  const std::string patch_toml = R"(
    title_name = "Halo 4"
    title_id = "4D530919"
    hash = ["abcdef0123456789", "0011223344556677"]

    [[patch]]
    name = "All Types Patch"
    desc = "Exercises be8, be16, be32, be64, f32, f64, string"
    author = "Xello"
    is_enabled = true

    [[patch.be8]]
    address = 0x82000100
    value = 0x5A

    [[patch.be16]]
    address = "0x82000102"
    value = 0x1234

    [[patch.be32]]
    address = 0x82000104
    value = 0x60000000

    [[patch.be64]]
    address = 0x82000108
    value = "0xFEDCBA9876543210"

    [[patch.be64]]
    address = 0x82000110
    value = -2

    [[patch.f32]]
    address = 0x82000118
    value = 60.0

    [[patch.f32]]
    address = 0x8200011C
    value = 30

    [[patch.f64]]
    address = 0x82000120
    value = 0.016666666666666666

    [[patch.f64]]
    address = 0x82000128
    value = 120

    [[patch.string]]
    address = 0x82000200
    value = "XELLO"

    [[patch]]
    name = "Disabled Patch"
    author = "Xello"
    is_enabled = false

    [[patch.be32]]
    address = 0x82000104
    value = 0xDEADBEEF
  )";

  Patcher patcher;
  const auto load_res = patcher.LoadString(patch_toml, "halo4.patch.toml");
  REQUIRE(load_res.ok);
  CHECK(load_res.patches_loaded == 2U);
  CHECK(patcher.loaded_file_count() == 1U);

  // Add a second patch without hash pin targeting physical RAM.
  const std::string phys_patch_toml =
      "title_name = \"Halo 4\"\n"
      "title_id = 0x4D530919\n"
      "[[patch]]\n"
      "name = \"Physical Mirror Patch\"\n"
      "is_enabled = true\n"
      "[[patch.be32]]\n"
      "address = " +
      std::to_string(phys_addr + 0x10U) +
      "\n"
      "value = 0xCAFEBABE\n";
  REQUIRE(patcher.LoadString(phys_patch_toml, "phys.patch.toml").ok);

  // Wrong hash only matches the unpinned physical patch; empty hash does not match pinned patch.
  {
    Patcher hash_check;
    REQUIRE(hash_check.LoadString(patch_toml).ok);
    const auto wrong_hash = hash_check.ApplyPatchesForTitle(memory, 0x4D530919U, "FFFFFFFF");
    CHECK(wrong_hash.patches_evaluated == 0U);
    const auto no_hash = hash_check.ApplyPatchesForTitle(memory, 0x4D530919U, "");
    CHECK(no_hash.patches_evaluated == 0U);
    const auto wrong_id = hash_check.ApplyPatchesForTitle(memory, 0x12345678U, "ABCDEF0123456789");
    CHECK(wrong_id.patches_evaluated == 0U);
  }

  // Apply with matching hash (case-insensitive with 0x prefix).
  const auto apply_res = patcher.ApplyPatchesForTitle(memory, 0x4D530919U, "0xABCDEF0123456789");
  CHECK(apply_res.errors.empty());
  CHECK(apply_res.patches_evaluated == 3U);
  CHECK(apply_res.patches_applied == 2U);
  CHECK(apply_res.patches_skipped_disabled == 1U);
  CHECK(apply_res.patches_failed == 0U);
  CHECK(apply_res.entries_written == 11U);
  // Bytes: 1 + 2 + 4 + 8 + 8 + 4 + 4 + 8 + 8 + 5 ("XELLO") + 4 = 56 bytes
  CHECK(apply_res.bytes_written == 56U);
  CHECK(patcher.applied_patch_count() == 2U);
  CHECK(patcher.applied_entry_count() == 11U);
  CHECK(patcher.applied_bytes_count() == 56U);

  // Verify exact big-endian values in Memory.
  CHECK(memory.Read<std::uint8_t>(0x82000100U) == 0x5AU);
  CHECK(memory.Read<std::uint16_t>(0x82000102U) == 0x1234U);
  CHECK(memory.Read<std::uint32_t>(0x82000104U) == 0x60000000U);
  CHECK(memory.Read<std::uint64_t>(0x82000108U) == 0xFEDCBA9876543210ULL);
  CHECK(memory.Read<std::uint64_t>(0x82000110U) == 0xFFFFFFFFFFFFFFFEULL);
  CHECK(memory.Read<float>(0x82000118U) == Catch::Approx(60.0F));
  CHECK(memory.Read<float>(0x8200011CU) == Catch::Approx(30.0F));
  CHECK(memory.Read<double>(0x82000120U) == Catch::Approx(0.016666666666666666));
  CHECK(memory.Read<double>(0x82000128U) == Catch::Approx(120.0));

  // Verify exact raw big-endian wire bytes for be32 (0x60000000) and be64.
  const std::uint8_t* raw_be32 = memory.TranslateVirtual(0x82000104U);
  CHECK(raw_be32[0] == 0x60U);
  CHECK(raw_be32[1] == 0x00U);
  CHECK(raw_be32[2] == 0x00U);
  CHECK(raw_be32[3] == 0x00U);
  const std::uint8_t* raw_be64 = memory.TranslateVirtual(0x82000108U);
  CHECK(raw_be64[0] == 0xFEU);
  CHECK(raw_be64[7] == 0x10U);

  // Verify string write did not clobber adjacent sentinel byte.
  std::array<std::uint8_t, 6> str_bytes{};
  memory.CopyFromGuest(str_bytes.data(), 0x82000200U, str_bytes.size());
  CHECK(std::string_view(reinterpret_cast<const char*>(str_bytes.data()), 5U) == "XELLO");
  CHECK(str_bytes[5] == 0xAAU);

  // Verify read-only/execute-read page permissions were restored cleanly!
  CHECK(memory.QueryProtect(0x82000000U) == PageAccess::kExecuteRead);

  // Verify physical mirror patch wrote big-endian value and marked dirty page.
  CHECK(memory.Read<std::uint32_t>(phys_addr + 0x10U) == 0xCAFEBABEU);
  CHECK(memory.dirty_tracker().HasDirtyPagesInRange(Memory::PhysicalMirrorToPhysical(phys_addr),
                                                    0x1000U));

  // Atomic bounds validation: a patch with 1 valid entry + 1 invalid entry writes ZERO bytes!
  const std::string bad_bounds_toml = R"(
    title_id = "4D530919"

    [[patch]]
    name = "Unallocated Target"
    is_enabled = true
    [[patch.be32]]
    address = 0x82000104
    value = 0x11111111
    [[patch.be32]]
    address = 0x82100000
    value = 0x22222222

    [[patch]]
    name = "Guarded Zero Page"
    is_enabled = true
    [[patch.be32]]
    address = 0x00000000
    value = 0x33333333

    [[patch]]
    name = "MMIO Target"
    is_enabled = true
    [[patch.be32]]
    address = 0x7FEA0000
    value = 0x44444444

    [[patch]]
    name = "Address Overflow"
    is_enabled = true
    [[patch.be64]]
    address = 0xFFFFFFFC
    value = 1

    [[patch]]
    name = "Empty String Noop"
    is_enabled = true
    [[patch.string]]
    address = 0x82000200
    value = ""
  )";
  Patcher bounds_patcher;
  REQUIRE(bounds_patcher.LoadString(bad_bounds_toml).ok);
  const auto bounds_res = bounds_patcher.ApplyPatchesForTitle(memory, 0x4D530919U);
  CHECK(bounds_res.patches_evaluated == 5U);
  CHECK(bounds_res.patches_failed == 4U);
  CHECK(bounds_res.patches_applied == 1U);  // Empty string no-op
  CHECK(bounds_res.errors.size() == 4U);
  // Original patched word at 0x82000104 remains untouched (no partial write!).
  CHECK(memory.Read<std::uint32_t>(0x82000104U) == 0x60000000U);

  // Uninitialized memory fails cleanly.
  Memory uninit_mem;
  const auto uninit_res = bounds_patcher.ApplyPatchesForTitle(uninit_mem, 0x4D530919U);
  CHECK(!uninit_res.errors.empty());
  CHECK(uninit_res.patches_applied == 0U);

  patcher.Clear();
  CHECK(patcher.loaded_file_count() == 0U);
  CHECK(patcher.applied_patch_count() == 0U);
  CHECK(patcher.applied_bytes_count() == 0U);
}

TEST_CASE("Patcher directory loading and schema parse error handling", "[runtime][patcher]") {
  using namespace xello::runtime;

  ScopedTempDir dir("patches");
  dir.WriteFile("4D5307E6 - Halo 3.patch.toml", R"(
    title_name = "Halo 3"
    title_id = "4D5307E6"
    hash = "0123456789ABCDEF"
    [[patch]]
    name = "Patch A"
    is_enabled = true
    [[patch.be32]]
    address = 0x82000000
    value = 0x60000000
  )");
  dir.WriteFile("README.txt", "ignored file");

  Patcher patcher;
  const auto dir_res = patcher.LoadDirectory(dir.path());
  CHECK(dir_res.ok);
  CHECK(dir_res.files_loaded == 1U);
  CHECK(dir_res.files_failed == 0U);
  CHECK(dir_res.patches_loaded == 1U);
  CHECK(patcher.patch_files().size() == 1U);

  // Directory with a malformed .patch.toml reports failure while still loading valid ones.
  dir.WriteFile("broken.patch.toml", "title_id = [bad");
  Patcher patcher2;
  const auto dir_res2 = patcher2.LoadDirectory(dir.path());
  CHECK_FALSE(dir_res2.ok);
  CHECK(dir_res2.files_loaded == 1U);
  CHECK(dir_res2.files_failed == 1U);
  CHECK(dir_res2.errors.size() == 1U);

  // Missing directory and missing file.
  CHECK_FALSE(patcher.LoadDirectory(dir.path() / "does_not_exist").ok);
  CHECK_FALSE(patcher.LoadFile(dir.path() / "missing.patch.toml").ok);

  // Schema validation error branches.
  CHECK_FALSE(patcher.LoadString("title_name = 123\ntitle_id = \"4D5307E6\"").ok);
  CHECK_FALSE(patcher.LoadString("title_name = \"No ID\"").ok);
  CHECK_FALSE(patcher.LoadString("title_id = \"ZZZZ\"").ok);
  CHECK_FALSE(patcher.LoadString("title_id = -1").ok);
  CHECK_FALSE(patcher.LoadString("title_id = true").ok);
  CHECK_FALSE(patcher.LoadString("title_id = \"4D5307E6\"\nhash = 42").ok);
  CHECK_FALSE(patcher.LoadString("title_id = \"4D5307E6\"\nhash = [123]").ok);
  CHECK_FALSE(patcher.LoadString("title_id = \"4D5307E6\"\npatch = 42").ok);
  CHECK_FALSE(patcher.LoadString("title_id = \"4D5307E6\"\npatch = [123]").ok);
  CHECK_FALSE(patcher.LoadString("title_id = \"4D5307E6\"\n[[patch]]\nis_enabled = \"yes\"").ok);
  CHECK_FALSE(patcher.LoadString("title_id = \"4D5307E6\"\n[[patch]]\nbe32 = 42").ok);
  CHECK_FALSE(patcher.LoadString("title_id = \"4D5307E6\"\n[[patch]]\nbe32 = [123]").ok);
  CHECK_FALSE(
      patcher.LoadString("title_id = \"4D5307E6\"\n[[patch]]\n[[patch.be32]]\naddress = 1").ok);
  CHECK_FALSE(
      patcher
          .LoadString("title_id = \"4D5307E6\"\n[[patch]]\n[[patch.be32]]\naddress = -1\nvalue = 0")
          .ok);
  CHECK_FALSE(
      patcher
          .LoadString(
              "title_id = \"4D5307E6\"\n[[patch]]\n[[patch.be32]]\naddress = true\nvalue = 0")
          .ok);
  CHECK_FALSE(patcher
                  .LoadString("title_id = \"4D5307E6\"\n[[patch]]\n[[patch.be8]]\naddress = "
                              "0x82000000\nvalue = 300")
                  .ok);
  CHECK_FALSE(patcher
                  .LoadString("title_id = \"4D5307E6\"\n[[patch]]\n[[patch.be16]]\naddress = "
                              "0x82000000\nvalue = 70000")
                  .ok);
  CHECK_FALSE(patcher
                  .LoadString("title_id = \"4D5307E6\"\n[[patch]]\n[[patch.be32]]\naddress = "
                              "0x82000000\nvalue = \"not_hex\"")
                  .ok);
  CHECK_FALSE(patcher
                  .LoadString("title_id = \"4D5307E6\"\n[[patch]]\n[[patch.be64]]\naddress = "
                              "0x82000000\nvalue = false")
                  .ok);
  CHECK_FALSE(patcher
                  .LoadString("title_id = \"4D5307E6\"\n[[patch]]\n[[patch.f32]]\naddress = "
                              "0x82000000\nvalue = \"abc\"")
                  .ok);
  CHECK_FALSE(patcher
                  .LoadString("title_id = \"4D5307E6\"\n[[patch]]\n[[patch.f64]]\naddress = "
                              "0x82000000\nvalue = true")
                  .ok);
  CHECK_FALSE(patcher
                  .LoadString("title_id = \"4D5307E6\"\n[[patch]]\n[[patch.string]]\naddress = "
                              "0x82000000\nvalue = 123")
                  .ok);
}

TEST_CASE("TelemetryCollector captures runtime and subsystem counters and formats JSON/summary",
          "[runtime][telemetry]") {
  using namespace xello::runtime;

  TelemetryCollector collector;
  collector.SetTitleInfo(0x4D530919U, 0x1A2B3C4DU);
  collector.SetGuestThreadsActive(2U);
  collector.IncrementGuestThreadsActive();
  collector.DecrementGuestThreadsActive();
  collector.SetCompiledFunctions(100U);
  collector.IncrementCompiledFunctions(25U);
  collector.SetSwapCount(10U);
  collector.IncrementSwapCount(2U);
  collector.SetVBlankCount(20U);
  collector.IncrementVBlankCount(4U);
  collector.SetAudioFrames(50U);
  collector.IncrementAudioFrames(5U);
  collector.SetAppliedPatches(2U, 16U);
  collector.AddAppliedPatches(1U, 8U);
  collector.SetUnimplementedOrdinals(3U);
  collector.IncrementUnimplementedOrdinals(2U);

  std::this_thread::sleep_for(std::chrono::milliseconds(5));

  const TelemetrySnapshot snap = collector.Capture();
  CHECK(snap.title_id == 0x4D530919U);
  CHECK(snap.media_id == 0x1A2B3C4DU);
  CHECK(snap.guest_threads_active == 2U);
  CHECK(snap.compiled_functions == 125U);
  CHECK(snap.swap_count == 12U);
  CHECK(snap.vblank_count == 24U);
  CHECK(snap.audio_frames == 55U);
  CHECK(snap.applied_patches == 3U);
  CHECK(snap.applied_patch_bytes == 24U);
  CHECK(snap.unimplemented_ordinals == 5U);
  CHECK(snap.uptime_ms >= 1U);

  // Pull live counters directly from NullGraphicsSystem and NullAudioSystem.
  xello::gpu::NullGraphicsSystem gfx(xello::gpu::NullGraphicsConfig{.enable_vblank_thread = false});
  xello::apu::NullAudioSystem apu(xello::apu::NullAudioConfig{.enable_pump_thread = false});
  REQUIRE(gfx.Initialize(nullptr));
  REQUIRE(apu.Initialize(nullptr));
  gfx.Swap(0xA0001000U, 1280U, 720U);
  gfx.Swap(0xA0101000U, 1280U, 720U);
  gfx.TriggerVBlank();
  gfx.TriggerVBlank();
  gfx.TriggerVBlank();
  std::uint32_t client_idx = 0U;
  REQUIRE(apu.RegisterClient({}, 0U, &client_idx));
  REQUIRE(apu.SubmitFrame(client_idx, 0xA0200000U));

  const TelemetrySnapshot live_snap = collector.Capture(&gfx, &apu);
  CHECK(live_snap.swap_count == 2U);
  CHECK(live_snap.vblank_count == 3U);
  CHECK(live_snap.audio_frames == 1U);

  const std::string json = FormatTelemetryJson(live_snap);
  CHECK(json.find("\"title_id\":\"4D530919\"") != std::string::npos);
  CHECK(json.find("\"media_id\":\"1A2B3C4D\"") != std::string::npos);
  CHECK(json.find("\"swap_count\":2") != std::string::npos);
  CHECK(json.find("\"vblank_count\":3") != std::string::npos);
  CHECK(json.find("\"audio_frames\":1") != std::string::npos);
  CHECK(json.find("\"applied_patches\":3") != std::string::npos);
  CHECK(json.find("\"unimplemented_ordinals\":5") != std::string::npos);

  const std::string summary = FormatTelemetrySummary(live_snap);
  CHECK(summary.find("title=4D530919") != std::string::npos);
  CHECK(summary.find("swaps=2") != std::string::npos);
  CHECK(summary.find("vblanks=3") != std::string::npos);

  // Reset clears counters and clamps DecrementGuestThreadsActive at zero.
  collector.Reset(0x4D5307E6U, 0x00000001U);
  collector.DecrementGuestThreadsActive();
  const TelemetrySnapshot reset_snap = collector.Capture();
  CHECK(reset_snap.title_id == 0x4D5307E6U);
  CHECK(reset_snap.media_id == 0x00000001U);
  CHECK(reset_snap.guest_threads_active == 0U);
  CHECK(reset_snap.compiled_functions == 0U);
  CHECK(reset_snap.swap_count == 0U);
  CHECK(reset_snap.applied_patches == 0U);
  CHECK(reset_snap.unimplemented_ordinals == 0U);

  gfx.Shutdown();
  apu.Shutdown();
}

TEST_CASE("P1-7 RecommendHostTierDefaults scales across M3/M4/M5/M6 and respects CVar overrides",
          "[runtime][profile][telemetry]") {
  using namespace xello::base;
  using namespace xello::runtime;

  constexpr std::uint64_t k_gib = 1024ULL * 1024ULL * 1024ULL;

  // 1. Constrained 8 GiB Apple M3 (Apple9, 4P+4E, no FEAT_RPRES).
  HostCapabilityProbe m3_8g{};
  m3_8g.has_metal4_gpu = true;
  m3_8g.supports_apple9 = true;
  m3_8g.supports_metal4 = true;
  m3_8g.supports_metalfx4 = true;
  m3_8g.feat_rpres = false;
  m3_8g.total_physical_cpus = 8U;
  m3_8g.performance_cores = 4U;
  m3_8g.efficiency_cores = 4U;
  m3_8g.unified_memory_bytes = 8ULL * k_gib;

  const HostTierDefaults d_m3_8g = RecommendHostTierDefaults(m3_8g);
  CHECK(d_m3_8g.tier == AppleSiliconTier::kM3_Apple9);
  CHECK(ToString(d_m3_8g.tier) == "m3_apple9");
  CHECK_FALSE(d_m3_8g.enable_rpres_12bit_recip);
  CHECK_FALSE(d_m3_8g.supports_neural_accelerators);
  CHECK(d_m3_8g.upscaler == "none");
  CHECK(d_m3_8g.target_fps == 60);
  CHECK(d_m3_8g.background_aot_threads == 2U);
  CHECK(d_m3_8g.mtl4_compiler_threads == 1U);
  CHECK(d_m3_8g.aot_hot_threshold == 128ULL);
  CHECK(d_m3_8g.texture_cache_budget_mib == 768ULL);

  // 2. 16 GiB Apple M4 (Apple9 + FEAT_RPRES + FEAT_CSSC, 4P+6E).
  HostCapabilityProbe m4_16g = m3_8g;
  m4_16g.feat_rpres = true;
  m4_16g.feat_afp = true;
  m4_16g.feat_cssc = true;
  m4_16g.total_physical_cpus = 10U;
  m4_16g.performance_cores = 4U;
  m4_16g.efficiency_cores = 6U;
  m4_16g.unified_memory_bytes = 16ULL * k_gib;

  const HostTierDefaults d_m4 = RecommendHostTierDefaults(m4_16g);
  CHECK(d_m4.tier == AppleSiliconTier::kM4_Apple9Rpres);
  CHECK(ToString(d_m4.tier) == "m4_apple9_rpres");
  CHECK(d_m4.enable_rpres_12bit_recip);
  CHECK_FALSE(d_m4.supports_neural_accelerators);
  CHECK(d_m4.upscaler == "spatial");
  CHECK(d_m4.target_fps == 120);
  CHECK(d_m4.background_aot_threads == 3U);
  CHECK(d_m4.mtl4_compiler_threads == 2U);
  CHECK(d_m4.aot_hot_threshold == 64ULL);
  CHECK(d_m4.texture_cache_budget_mib == 1536ULL);

  // 3. 24 GiB Apple M5 (Apple10 + Neural Accelerators, 4P+6E).
  HostCapabilityProbe m5_24g = m4_16g;
  m5_24g.supports_apple10 = true;
  m5_24g.unified_memory_bytes = 24ULL * k_gib;

  const HostTierDefaults d_m5 = RecommendHostTierDefaults(m5_24g);
  CHECK(d_m5.tier == AppleSiliconTier::kM5_Apple10);
  CHECK(ToString(d_m5.tier) == "m5_apple10");
  CHECK(d_m5.supports_neural_accelerators);
  CHECK(d_m5.upscaler == "temporal");
  CHECK(d_m5.target_fps == 120);
  CHECK(d_m5.background_aot_threads == 4U);
  CHECK(d_m5.mtl4_compiler_threads == 3U);
  CHECK(d_m5.aot_hot_threshold == 48ULL);
  CHECK(d_m5.texture_cache_budget_mib == 2048ULL);

  // 4. 8/12/16/24/32/64 GiB Apple M6 (Apple11, 3-tier 2S+4P+6E) UMA budget curve.
  HostCapabilityProbe m6_16g = m5_24g;
  m6_16g.supports_apple11 = true;
  m6_16g.total_physical_cpus = 12U;
  m6_16g.super_cores = 2U;
  m6_16g.performance_cores = 4U;
  m6_16g.efficiency_cores = 6U;
  m6_16g.unified_memory_bytes = 16ULL * k_gib;

  const HostTierDefaults d_m6_16g = RecommendHostTierDefaults(m6_16g);
  CHECK(d_m6_16g.tier == AppleSiliconTier::kM6_Apple11);
  CHECK(ToString(d_m6_16g.tier) == "m6_apple11");
  CHECK(d_m6_16g.enable_rpres_12bit_recip);
  CHECK(d_m6_16g.supports_neural_accelerators);
  CHECK(d_m6_16g.upscaler == "spatial");
  CHECK(d_m6_16g.target_fps == 120);
  CHECK(d_m6_16g.background_aot_threads == 4U);
  CHECK(d_m6_16g.mtl4_compiler_threads == 4U);
  CHECK(d_m6_16g.texture_cache_budget_mib == 1536ULL);

  HostCapabilityProbe m6_12g = m6_16g;
  m6_12g.unified_memory_bytes = 12ULL * k_gib;
  CHECK(RecommendHostTierDefaults(m6_12g).texture_cache_budget_mib == 768ULL);

  HostCapabilityProbe m6_23g = m6_16g;
  m6_23g.unified_memory_bytes = 23ULL * k_gib;
  CHECK(RecommendHostTierDefaults(m6_23g).texture_cache_budget_mib == 1536ULL);

  HostCapabilityProbe m6_24g = m6_16g;
  m6_24g.unified_memory_bytes = 24ULL * k_gib;
  CHECK(RecommendHostTierDefaults(m6_24g).texture_cache_budget_mib == 2048ULL);

  HostCapabilityProbe m6_31g = m6_16g;
  m6_31g.unified_memory_bytes = 31ULL * k_gib;
  CHECK(RecommendHostTierDefaults(m6_31g).texture_cache_budget_mib == 2048ULL);

  HostCapabilityProbe m6_32g = m6_16g;
  m6_32g.unified_memory_bytes = 32ULL * k_gib;
  const HostTierDefaults d_m6_32g = RecommendHostTierDefaults(m6_32g);
  CHECK(d_m6_32g.upscaler == "temporal");
  CHECK(d_m6_32g.texture_cache_budget_mib == 3072ULL);

  HostCapabilityProbe m6_64g = m6_16g;
  m6_64g.unified_memory_bytes = 64ULL * k_gib;
  CHECK(RecommendHostTierDefaults(m6_64g).texture_cache_budget_mib == 3072ULL);

  // 5. Unsupported GPU device (missing Apple9/Metal4 floor).
  HostCapabilityProbe unsupported{};
  unsupported.has_metal4_gpu = true;
  unsupported.supports_apple9 = false;
  unsupported.supports_metal4 = false;
  CHECK(ClassifyAppleSiliconTier(unsupported) == AppleSiliconTier::kUnsupported);
  CHECK(ToString(AppleSiliconTier::kUnsupported) == "unsupported");

  // 6. ApplyHostTierDefaults & CVar/TOML/Profile/CLI override precedence.
  CVarRegistry reg;
  auto up_cvar = reg.Register<std::string>("gpu", "upscaler", std::string("spatial"));
  auto fps_cvar = reg.Register<std::int64_t>("gpu", "target_fps", 120);
  auto aot_cvar = reg.Register<std::uint64_t>("cpu", "aot_hot_threshold", 64ULL);

  CHECK(ApplyHostTierDefaults(reg, d_m6_32g) == 3U);
  CHECK(up_cvar.Get() == "temporal");
  CHECK(up_cvar.Source() == CVarSource::kDefault);
  CHECK(aot_cvar.Get() == 48ULL);
  CHECK(aot_cvar.Source() == CVarSource::kDefault);

  // Register remaining 4 HostTierDefaults CVars and verify all 7 apply at kDefault on 8 GiB M3 vs
  // 32 GiB M6 without clobbering GlobalToml/ProfileToml overrides.
  auto edram_cvar = reg.Register<std::string>("gpu", "edram_mode", std::string("tier_a"));
  auto hdr_cvar = reg.Register<bool>("gpu", "hdr_edr", true);
  auto fi_cvar = reg.Register<bool>("gpu", "frame_interpolation", true);
  auto aot_en_cvar = reg.Register<bool>("cpu", "aot_enabled", false);

  CHECK(ApplyHostTierDefaults(reg, d_m3_8g) == 7U);
  CHECK(edram_cvar.Get() == "auto");
  CHECK_FALSE(hdr_cvar.Get());
  CHECK_FALSE(fi_cvar.Get());
  CHECK(up_cvar.Get() == "none");
  CHECK(aot_en_cvar.Get());
  CHECK(fps_cvar.Get() == 60);
  CHECK(aot_cvar.Get() == 128ULL);
  CHECK(edram_cvar.Source() == CVarSource::kDefault);
  CHECK(hdr_cvar.Source() == CVarSource::kDefault);

  // Explicit Global TOML override beats kDefault and is never clobbered by ApplyHostTierDefaults.
  REQUIRE(reg.LoadTomlString("[gpu]\nupscaler = \"none\"\n", CVarSource::kGlobalToml).ok);
  CHECK(up_cvar.Get() == "none");
  CHECK(up_cvar.Source() == CVarSource::kGlobalToml);
  CHECK(ApplyHostTierDefaults(reg, d_m6_32g) == 6U);
  CHECK(up_cvar.Get() == "none");
  CHECK(hdr_cvar.Get());
  CHECK(fps_cvar.Get() == 120);

  // TitleProfile overrides Global TOML, while CLI overrides TitleProfile.
  const auto prof_loaded = TitleProfile::ParseFromString(R"(
    title_id = "4D530910"
    [cvars.gpu]
    upscaler = "spatial"
    target_fps = 60
    [cvars.cpu]
    aot_hot_threshold = 96
  )");
  REQUIRE(prof_loaded.ok);

  const HostTierDefaults with_prof = RecommendHostTierDefaults(m6_32g, &reg, &prof_loaded.profile);
  CHECK(with_prof.upscaler == "spatial");
  CHECK(with_prof.upscaler_overridden);
  CHECK(with_prof.target_fps == 60);
  CHECK(with_prof.target_fps_overridden);
  CHECK(with_prof.aot_hot_threshold == 96ULL);
  CHECK(with_prof.aot_hot_threshold_overridden);

  const std::array<std::string_view, 1> cli_args = {"--gpu.target_fps=30"};
  CHECK(reg.ParseCommandLine(cli_args).errors.empty());
  const HostTierDefaults with_cli = RecommendHostTierDefaults(m6_32g, &reg, &prof_loaded.profile);
  CHECK(with_cli.target_fps == 30);
  CHECK(with_cli.upscaler == "spatial");

  // 7. Live host probe smoke check.
  const HostCapabilityProbe live = HostCapabilityProbe::DetectLiveHost();
  CHECK(live.total_physical_cpus > 0U);
  CHECK(live.unified_memory_bytes > 0ULL);
  const HostTierDefaults live_defaults = RecommendHostTierDefaults();
  CHECK(live_defaults.background_aot_threads >= 1U);
}

namespace {

[[nodiscard]] std::filesystem::path LocateRepositoryRoot() {
  std::error_code ec;
  std::filesystem::path cur = std::filesystem::path(__FILE__).parent_path();
  for (int depth = 0; depth < 8 && !cur.empty(); ++depth) {
    if (std::filesystem::exists(cur / "config" / "default.config.toml", ec) &&
        std::filesystem::is_directory(cur / "profiles", ec)) {
      return cur;
    }
    cur = cur.parent_path();
  }
  return {};
}

void CloneRealSubsystemRegistrationsInto(xello::base::CVarRegistry* dst) {
  using namespace xello::base;
  const std::vector<CVarSnapshot> snapshots = CVarRegistry::Instance().ListAll();
  for (const CVarSnapshot& snap : snapshots) {
    std::visit(
        [&](const auto& def_val) {
          using ValT = std::decay_t<decltype(def_val)>;
          (void)dst->Register<ValT>(snap.section, snap.name, def_val, snap.description);
        },
        snap.default_value);
  }
}

}  // namespace

TEST_CASE(
    "APP-NEW-02 + TITLE-GOW2: Canonical default.config.toml and all profiles/*.toml load "
    "with 0 pending CVars against real subsystem registrations",
    "[runtime][profile][cvar][sprint5]") {
  using namespace xello::base;
  using namespace xello::runtime;

  // Trigger real subsystem CVar registrations across memory, cpu, gpu, apu, hid, xam, xex, general.
  XelloEngine* bootstrap_engine = xello_engine_create();
  REQUIRE(bootstrap_engine != nullptr);
  xello_engine_destroy(bootstrap_engine);

  const std::filesystem::path repo_root = LocateRepositoryRoot();
  REQUIRE(!repo_root.empty());

  // 1. Validate config/default.config.toml against cloned real subsystem CVarRegistry (zero
  //    synthetic compat CVars — all 43 keys are registered live!).
  {
    CVarRegistry cfg_reg;
    CloneRealSubsystemRegistrationsInto(&cfg_reg);
    const TomlLoadResult cfg_res =
        cfg_reg.LoadTomlFile(repo_root / "config" / "default.config.toml", CVarSource::kGlobalToml);
    INFO("default.config.toml error: " << cfg_res.error_message);
    REQUIRE(cfg_res.ok);
    CHECK(cfg_res.entries_loaded >= 35U);
    CHECK(cfg_res.pending_count == 0U);
    CHECK(cfg_res.applied_count == cfg_res.entries_loaded);
  }

  // 1b. S6-APP-01: LoadFactoryDefaultsToml keeps untouched keys at kDefault so
  //     ApplyHostTierDefaults takes effect on Apple Silicon tiers, while explicit kGlobalToml
  //     user overrides still win!
  {
    CVarRegistry tier_reg;
    CloneRealSubsystemRegistrationsInto(&tier_reg);
    const TomlLoadResult factory_res =
        LoadFactoryDefaultsToml(tier_reg, repo_root / "config" / "default.config.toml");
    REQUIRE(factory_res.ok);
    CHECK(factory_res.pending_count == 0U);
    const auto up_snap = tier_reg.Find("gpu.upscaler");
    REQUIRE(up_snap.has_value());
    if (up_snap.has_value()) {
      CHECK(up_snap->source == CVarSource::kDefault);
    }
    const auto aot_snap = tier_reg.Find("cpu.aot_hot_threshold");
    REQUIRE(aot_snap.has_value());
    if (aot_snap.has_value()) {
      CHECK(aot_snap->source == CVarSource::kDefault);
    }

    // Explicit user Global TOML override on gpu.target_fps wins over host tier default.
    REQUIRE(tier_reg.LoadTomlString("[gpu]\ntarget_fps = 60\n", CVarSource::kGlobalToml).ok);

    HostCapabilityProbe m6_32g{};
    m6_32g.has_metal4_gpu = true;
    m6_32g.supports_apple9 = true;
    m6_32g.supports_apple10 = true;
    m6_32g.supports_apple11 = true;
    m6_32g.supports_metal4 = true;
    m6_32g.supports_metalfx4 = true;
    m6_32g.feat_rpres = true;
    m6_32g.feat_afp = true;
    m6_32g.feat_cssc = true;
    m6_32g.total_physical_cpus = 12U;
    m6_32g.super_cores = 2U;
    m6_32g.performance_cores = 4U;
    m6_32g.efficiency_cores = 6U;
    m6_32g.unified_memory_bytes = 32ULL * 1024ULL * 1024ULL * 1024ULL;

    const HostTierDefaults rec = RecommendHostTierDefaults(m6_32g, &tier_reg);
    CHECK(ApplyHostTierDefaults(tier_reg, rec) == 10U);
    CHECK(tier_reg.Get<std::string>("gpu.upscaler").value_or("") == "temporal");
    CHECK(tier_reg.Get<std::uint64_t>("cpu.aot_hot_threshold").value_or(0ULL) == 48ULL);
    CHECK(tier_reg.Get<bool>("cpu.rpres_12bit_recip").value_or(false));
    CHECK(tier_reg.Get<std::uint64_t>("cpu.aot_worker_threads").value_or(0ULL) == 4ULL);
    CHECK(tier_reg.Get<std::uint64_t>("gpu.texture_cache_budget_mib").value_or(0ULL) == 3072ULL);
    CHECK(tier_reg.Get<std::uint64_t>("gpu.compiler_threads").value_or(0ULL) == 4ULL);
    CHECK(tier_reg.Get<std::int64_t>("gpu.target_fps").value_or(0) == 60);
    const auto fps_snap = tier_reg.Find("gpu.target_fps");
    REQUIRE(fps_snap.has_value());
    if (fps_snap.has_value()) {
      CHECK(fps_snap->source == CVarSource::kGlobalToml);
    }

    // Verify M3 8 GiB HostTierDefaults also wire all 4 newly connected CVars at kDefault.
    HostCapabilityProbe m3_8g{};
    m3_8g.has_metal4_gpu = true;
    m3_8g.supports_apple9 = true;
    m3_8g.supports_metal4 = true;
    m3_8g.supports_metalfx4 = true;
    m3_8g.feat_rpres = false;
    m3_8g.total_physical_cpus = 8U;
    m3_8g.performance_cores = 4U;
    m3_8g.efficiency_cores = 4U;
    m3_8g.unified_memory_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    const HostTierDefaults rec_m3 = RecommendHostTierDefaults(m3_8g, &tier_reg);
    CHECK(ApplyHostTierDefaults(tier_reg, rec_m3) == 10U);
    CHECK_FALSE(tier_reg.Get<bool>("cpu.rpres_12bit_recip").value_or(true));
    CHECK(tier_reg.Get<std::uint64_t>("cpu.aot_worker_threads").value_or(0ULL) == 2ULL);
    CHECK(tier_reg.Get<std::uint64_t>("gpu.texture_cache_budget_mib").value_or(0ULL) == 768ULL);
    CHECK(tier_reg.Get<std::uint64_t>("gpu.compiler_threads").value_or(0ULL) == 1ULL);
  }

  // 2. Validate Gears of War 2 (4D53082D) profile specifically.
  {
    const TitleProfileLoadResult gow2 =
        TitleProfile::LoadForTitle(repo_root / "profiles", 0x4D53082DU);
    INFO("4D53082D load error: " << gow2.error_message);
    REQUIRE(gow2.ok);
    CHECK(gow2.profile.title_id == 0x4D53082DU);
    CHECK(gow2.profile.title_name == "Gears of War 2");
    CHECK(gow2.profile.notes.find("Unreal Engine 3") != std::string::npos);
    CHECK(gow2.profile.FindCVar("gpu.clear_memory_page_state") != nullptr);
    CHECK(gow2.profile.FindCVar("memory.clear_memory_page_state") == nullptr);
  }

  // 3. Validate EVERY profiles/*.toml against a clean real-registrations-only CVarRegistry
  //    (zero synthetic test CVars!) asserting pending_count == 0.
  std::size_t profile_count = 0U;
  for (const auto& entry : std::filesystem::directory_iterator(repo_root / "profiles")) {
    if (!entry.is_regular_file() || entry.path().extension() != ".toml") {
      continue;
    }
    ++profile_count;
    const std::string filename = entry.path().filename().string();
    INFO("Validating profile: " << filename);

    const TitleProfileLoadResult loaded = TitleProfile::LoadFromFile(entry.path());
    INFO("Parse error in " << filename << ": " << loaded.error_message);
    REQUIRE(loaded.ok);
    CHECK(loaded.profile.title_id != 0U);
    CHECK(!loaded.profile.title_name.empty());
    CHECK(loaded.profile.FindCVar("memory.clear_memory_page_state") == nullptr);

    CVarRegistry prof_reg;
    CloneRealSubsystemRegistrationsInto(&prof_reg);
    const TomlLoadResult applied = loaded.profile.ApplyTo(prof_reg);
    CHECK(applied.pending_count == 0U);
    CHECK(applied.applied_count == loaded.profile.cvars.size());
  }
  CHECK(profile_count >= 11U);
}

TEST_CASE(
    "APP-NEW-03 + APP-NEW-04: Bridge global vs runtime override precedence preserves "
    "per-title profiles across settings and layer reconfiguration",
    "[runtime][bridge][profile][sprint5]") {
  using namespace xello::base;
  using namespace xello::runtime;

  XelloEngine* engine = xello_engine_create();
  REQUIRE(engine != nullptr);

  struct CleanupGuard {
    XelloEngine* eng = nullptr;
    ~CleanupGuard() {
      if (eng != nullptr) {
        (void)xello_engine_stop(eng);
        (void)xello_engine_set_edram_mode_ex(eng, XELLO_EDRAM_MODE_AUTO, 0U);
        (void)xello_engine_set_readback_mode_ex(eng, XELLO_READBACK_MODE_AUTO, 0U);
        (void)xello_engine_set_license_mask_ex(eng, 0xFFFFFFFFU, 0U);
        (void)xello_engine_set_upscaler_mode_ex(eng, XELLO_UPSCALER_MODE_SPATIAL, 0U);
        (void)xello_engine_set_frame_interpolation_ex(eng, 0U, 0U);
        (void)xello_engine_set_hdr_edr_ex(eng, 1U, 0U);
        (void)xello_engine_set_target_fps_ex(eng, 120U, 0U);
        (void)xello_engine_set_resolution_scale_ex(eng, 1U, 0U);
        (void)xello_engine_set_audio_muted_ex(eng, 0U, 0U);
        (void)xello_engine_set_audio_force_stereo_ex(eng, 0U, 0U);
        (void)xello_engine_set_rumble_enabled_ex(eng, 1U, 0U);
        (void)xello_engine_set_aot_cache_enabled_ex(eng, 1U, 0U);
        (void)xello_engine_set_shader_cache_enabled_ex(eng, 1U, 0U);
        xello_engine_destroy(eng);
      }
    }
  } guard{engine};

  // 1. Pre-launch user preferences write at kGlobalToml (is_runtime_override = 0).
  REQUIRE(xello_engine_set_hdr_edr_ex(engine, 1U, 0U) == 0);
  REQUIRE(xello_engine_set_target_fps_ex(engine, 120U, 0U) == 0);
  REQUIRE(xello_engine_set_upscaler_mode_ex(engine, XELLO_UPSCALER_MODE_TEMPORAL, 0U) == 0);
  REQUIRE(xello_engine_set_frame_interpolation_ex(engine, 1U, 0U) == 0);
  REQUIRE(xello_engine_set_resolution_scale_ex(engine, 1U, 0U) == 0);
  REQUIRE(xello_engine_set_audio_force_stereo_ex(engine, 0U, 0U) == 0);
  REQUIRE(xello_engine_set_aot_cache_enabled_ex(engine, 1U, 0U) == 0);
  REQUIRE(xello_engine_set_shader_cache_enabled_ex(engine, 1U, 0U) == 0);
  REQUIRE(xello_engine_set_edram_mode_ex(engine, XELLO_EDRAM_MODE_TIER_A, 0U) == 0);
  REQUIRE(xello_engine_set_readback_mode_ex(engine, XELLO_READBACK_MODE_NONE, 0U) == 0);
  REQUIRE(xello_engine_set_license_mask_ex(engine, 0U, 0U) == 0);

  // 2. Per-title profile applies at kProfileToml and wins over all global preferences.
  const TitleProfileLoadResult prof = TitleProfile::ParseFromString(R"(
    title_name = "Precedence Test Title"
    title_id = "4D53082D"
    [cvars.gpu]
    hdr_edr = false
    target_fps = 60
    upscaler = "none"
    frame_interpolation = false
    resolution_scale = 2
    shader_cache_enabled = false
    edram_mode = "tier_b"
    readback_mode = "full"
    [cvars.apu]
    force_stereo = true
    [cvars.cpu]
    aot_enabled = false
    [cvars.xam]
    license_mask = -1
  )");
  REQUIRE(prof.ok);
  const TomlLoadResult applied = prof.profile.ApplyTo(CVarRegistry::Instance());
  CHECK(applied.pending_count == 0U);
  CHECK(applied.applied_count == 11U);

  // Reconfiguring layer headroom while profile is active must NOT clobber profile CVars.
  REQUIRE(xello_engine_reconfigure_metal_layer(engine, 2.5F) == 0);

  const auto fx_after_profile = xello::gpu::metal4::GetMetalFxCVarSettings();
  CHECK_FALSE(fx_after_profile.hdr_edr);
  CHECK(fx_after_profile.target_fps == 60);
  CHECK(fx_after_profile.upscaler == "none");
  CHECK_FALSE(fx_after_profile.frame_interpolation);
  CHECK(xello_engine_get_resolution_scale(engine) == 2U);
  CHECK(xello_engine_get_aot_cache_enabled(engine) == 0U);
  CHECK(xello_engine_get_shader_cache_enabled(engine) == 0U);
  CHECK(xello_engine_get_edram_mode(engine) == XELLO_EDRAM_MODE_TIER_B);
  CHECK(xello_engine_get_readback_mode(engine) == XELLO_READBACK_MODE_FULL);
  CHECK(xello_engine_get_license_mask(engine) == 0xFFFFFFFFU);
  CHECK(CVarRegistry::Instance().Get<bool>("apu.force_stereo") == true);

  // 3. Explicit mid-game runtime overrides (is_runtime_override = 1) beat kProfileToml.
  REQUIRE(xello_engine_set_hdr_edr_ex(engine, 1U, 1U) == 0);
  REQUIRE(xello_engine_set_target_fps_ex(engine, 30U, 1U) == 0);
  REQUIRE(xello_engine_set_upscaler_mode_ex(engine, XELLO_UPSCALER_MODE_SPATIAL, 1U) == 0);
  REQUIRE(xello_engine_set_resolution_scale_ex(engine, 3U, 1U) == 0);
  REQUIRE(xello_engine_set_aot_cache_enabled_ex(engine, 1U, 1U) == 0);
  REQUIRE(xello_engine_set_shader_cache_enabled_ex(engine, 1U, 1U) == 0);
  REQUIRE(xello_engine_set_edram_mode_ex(engine, XELLO_EDRAM_MODE_TIER_A, 1U) == 0);
  REQUIRE(xello_engine_set_readback_mode_ex(engine, XELLO_READBACK_MODE_FAST, 1U) == 0);
  REQUIRE(xello_engine_set_license_mask_ex(engine, 0U, 1U) == 0);

  const auto fx_after_rt = xello::gpu::metal4::GetMetalFxCVarSettings();
  CHECK(fx_after_rt.hdr_edr);
  CHECK(fx_after_rt.target_fps == 30);
  CHECK(fx_after_rt.upscaler == "spatial");
  CHECK(xello_engine_get_resolution_scale(engine) == 3U);
  CHECK(xello_engine_get_aot_cache_enabled(engine) == 1U);
  CHECK(xello_engine_get_shader_cache_enabled(engine) == 1U);
  CHECK(xello_engine_get_edram_mode(engine) == XELLO_EDRAM_MODE_TIER_A);
  CHECK(xello_engine_get_readback_mode(engine) == XELLO_READBACK_MODE_FAST);
  CHECK(xello_engine_get_license_mask(engine) == 0U);

  // 4. Stopping the session clears runtime overrides back to global preferences so a subsequent
  //    title's profile wins again cleanly.
  REQUIRE(xello_engine_stop(engine) == 0);
  const TomlLoadResult reapplied = prof.profile.ApplyTo(CVarRegistry::Instance());
  CHECK(reapplied.applied_count == 11U);
  CHECK_FALSE(xello::gpu::metal4::GetMetalFxCVarSettings().hdr_edr);
  CHECK(xello::gpu::metal4::GetMetalFxCVarSettings().target_fps == 60);
  CHECK(xello_engine_get_resolution_scale(engine) == 2U);
}

TEST_CASE(
    "P2-6: Per-title PatchUserOverrideStore, Patcher query/apply, and C99 XelloBridge patch APIs",
    "[runtime][patcher][bridge][p26]") {
  using namespace xello::memory;
  using namespace xello::runtime;

  ScopedTempDir root("p26_patches");
  const std::filesystem::path patches_dir = root.path() / "patches";
  const std::filesystem::path overrides_dir = root.path() / "patch_overrides";
  std::filesystem::create_directories(patches_dir);

  constexpr std::uint32_t k_title_id = 0x584D0042U;
  constexpr std::string_view k_patch_text = R"(
    title_name = "Synthetic Patch Toggle Test"
    title_id = "584D0042"
    hash = ["AABBCCDD11223344"]

    [[patch]]
    name = "60 FPS Frame Interval"
    desc = "Raises frame cap to 60 FPS."
    author = "Xello Contributors"
    is_enabled = false

    [[patch.be32]]
    address = 0x82000100
    value = 0x60000000

    [[patch]]
    name = "Quoted \"Special\" Default-On Patch"
    desc = "Enabled by default to verify opt-out override."
    author = "Xello QA"
    is_enabled = true

    [[patch.be32]]
    address = 0x82000104
    value = 0x4E800020
  )";

  const std::filesystem::path bundled_file = patches_dir / "584D0042 - Synthetic.patch.toml";
  {
    std::ofstream out(bundled_file, std::ios::out | std::ios::binary | std::ios::trunc);
    out.write(k_patch_text.data(), static_cast<std::streamsize>(k_patch_text.size()));
  }

  // 1. Default query with no overrides preserves bundled default_enabled verbatim.
  const auto initial_meta = Patcher::QueryTitlePatches(patches_dir, overrides_dir, k_title_id);
  REQUIRE(initial_meta.size() == 2U);
  CHECK(initial_meta[0].name == "60 FPS Frame Interval");
  CHECK(initial_meta[0].desc == "Raises frame cap to 60 FPS.");
  CHECK(initial_meta[0].author == "Xello Contributors");
  CHECK(initial_meta[0].source_file == "584D0042 - Synthetic.patch.toml");
  CHECK(initial_meta[0].entry_count == 1U);
  CHECK_FALSE(initial_meta[0].default_enabled);
  CHECK_FALSE(initial_meta[0].is_enabled);
  CHECK_FALSE(initial_meta[0].has_user_override);

  CHECK(initial_meta[1].name == "Quoted \"Special\" Default-On Patch");
  CHECK(initial_meta[1].default_enabled);
  CHECK(initial_meta[1].is_enabled);
  CHECK_FALSE(initial_meta[1].has_user_override);

  // 2. Toggle both patches via C99 XelloBridge API and verify persistence + non-mutation of disk!
  REQUIRE(xello_patches_set_enabled(overrides_dir.c_str(), k_title_id, "60 FPS Frame Interval",
                                    true) == 0);
  REQUIRE(xello_patches_set_enabled(overrides_dir.c_str(), k_title_id,
                                    "Quoted \"Special\" Default-On Patch", false) == 0);

  // Bundled patch file on disk MUST remain byte-for-byte identical.
  {
    std::ifstream in(bundled_file, std::ios::in | std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    CHECK(ss.str() == k_patch_text);
  }

  // Verify count-query and bounded struct copy via C99 xello_patches_list_for_title.
  std::uint32_t total_count = 0U;
  REQUIRE(xello_patches_list_for_title(patches_dir.c_str(), overrides_dir.c_str(), k_title_id,
                                       nullptr, 0U, &total_count) == 0);
  CHECK(total_count == 2U);

  std::array<XelloTitlePatchInfo, 2> bridge_items{};
  std::uint32_t copied_count = 0U;
  REQUIRE(xello_patches_list_for_title(patches_dir.c_str(), overrides_dir.c_str(), k_title_id,
                                       bridge_items.data(), 2U, &copied_count) == 0);
  REQUIRE(copied_count == 2U);
  CHECK(std::string_view(bridge_items[0].name) == "60 FPS Frame Interval");
  CHECK(std::string_view(bridge_items[0].source_file) == "584D0042 - Synthetic.patch.toml");
  CHECK(bridge_items[0].entry_count == 1U);
  CHECK_FALSE(bridge_items[0].default_enabled);
  CHECK(bridge_items[0].is_enabled);
  CHECK(bridge_items[0].has_user_override);

  CHECK(std::string_view(bridge_items[1].name) == "Quoted \"Special\" Default-On Patch");
  CHECK(bridge_items[1].default_enabled);
  CHECK_FALSE(bridge_items[1].is_enabled);
  CHECK(bridge_items[1].has_user_override);

  // 3. Apply LoadDirectoryWithOverrides onto real Memory and verify effective overrides take hold!
  Memory memory;
  REQUIRE(memory.Initialize());
  REQUIRE(memory.AllocateAt(0x82000000U, 0x4000U, PageAccess::kExecuteReadWrite));
  memory.Write<std::uint32_t>(0x82000100U, 0x11111111U);
  memory.Write<std::uint32_t>(0x82000104U, 0x22222222U);

  Patcher patcher;
  const auto load_res = patcher.LoadDirectoryWithOverrides(patches_dir, overrides_dir);
  REQUIRE(load_res.ok);
  const auto apply_res = patcher.ApplyPatchesForTitle(memory, k_title_id, "AABBCCDD11223344");
  CHECK(apply_res.errors.empty());
  CHECK(apply_res.patches_evaluated == 2U);
  CHECK(apply_res.patches_applied == 1U);
  CHECK(apply_res.patches_skipped_disabled == 1U);
  CHECK(memory.Read<std::uint32_t>(0x82000100U) == 0x60000000U);  // Overridden ON
  CHECK(memory.Read<std::uint32_t>(0x82000104U) == 0x22222222U);  // Overridden OFF

  // 4. Reset overrides via C99 bridge and verify return to exact bundled defaults.
  REQUIRE(xello_patches_reset_overrides(overrides_dir.c_str(), k_title_id) == 0);
  CHECK_FALSE(
      std::filesystem::exists(PatchUserOverrideStore::OverrideFilePath(overrides_dir, k_title_id)));
  CHECK(patcher.ApplyUserOverrides(overrides_dir) == 0U);

  const auto reset_meta = Patcher::QueryTitlePatches(patches_dir, overrides_dir, k_title_id);
  REQUIRE(reset_meta.size() == 2U);
  CHECK_FALSE(reset_meta[0].is_enabled);
  CHECK_FALSE(reset_meta[0].has_user_override);
  CHECK(reset_meta[1].is_enabled);
  CHECK_FALSE(reset_meta[1].has_user_override);

  // 5. Engine setter, null/zero guards, and live repo patches/example_homebrew.patch.toml check.
  XelloEngine* eng = xello_engine_create();
  REQUIRE(eng != nullptr);
  CHECK(xello_engine_set_patch_overrides_dir(eng, overrides_dir.c_str()) == 0);
  CHECK(xello_engine_set_patch_overrides_dir(eng, nullptr) == 0);
  xello_engine_destroy(eng);

  CHECK(xello_engine_set_patch_overrides_dir(nullptr, overrides_dir.c_str()) == -1);
  CHECK(xello_patches_list_for_title(nullptr, nullptr, k_title_id, nullptr, 0U, &total_count) ==
        -1);
  CHECK(xello_patches_list_for_title(patches_dir.c_str(), nullptr, 0U, nullptr, 0U, &total_count) ==
        -1);
  CHECK(xello_patches_list_for_title(patches_dir.c_str(), nullptr, k_title_id, nullptr, 1U,
                                     &total_count) == -1);
  CHECK(xello_patches_set_enabled(nullptr, k_title_id, "x", true) == -1);
  CHECK(xello_patches_set_enabled(overrides_dir.c_str(), 0U, "x", true) == -1);
  CHECK(xello_patches_set_enabled(overrides_dir.c_str(), k_title_id, "", true) == -1);
  CHECK(xello_patches_reset_overrides(nullptr, k_title_id) == -1);
  CHECK(xello_patches_reset_overrides(overrides_dir.c_str(), 0U) == -1);

  const std::filesystem::path repo_root = LocateRepositoryRoot();
  REQUIRE(!repo_root.empty());
  const auto bundled_example =
      Patcher::QueryTitlePatches(repo_root / "patches", overrides_dir, 0x584D0001U);
  REQUIRE(bundled_example.size() == 1U);
  CHECK_FALSE(bundled_example[0].default_enabled);
  CHECK_FALSE(bundled_example[0].is_enabled);
  CHECK_FALSE(bundled_example[0].has_user_override);
}
