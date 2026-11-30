// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/apu/audio_system.h"
#include "xmetal/base/cvar.h"
#include "xmetal/gpu/common/graphics_system.h"
#include "xmetal/memory/dirty_tracker.h"
#include "xmetal/memory/memory.h"
#include "xmetal/runtime/patcher.h"
#include "xmetal/runtime/telemetry.h"
#include "xmetal/runtime/title_profile.h"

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
            ("xmetal_runtime_test_" + std::string(tag) + "_" + std::to_string(now_ns));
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
  using namespace xmetal::base;
  using namespace xmetal::runtime;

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
      {"XMETAL_APU_FORCE_STEREO", "false"},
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
  using namespace xmetal::runtime;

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
  using namespace xmetal::memory;
  using namespace xmetal::runtime;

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
    author = "X-Metal"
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
    value = "X-METAL"

    [[patch]]
    name = "Disabled Patch"
    author = "X-Metal"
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
  // Bytes: 1 + 2 + 4 + 8 + 8 + 4 + 4 + 8 + 8 + 7 ("X-METAL") + 4 = 58 bytes
  CHECK(apply_res.bytes_written == 58U);
  CHECK(patcher.applied_patch_count() == 2U);
  CHECK(patcher.applied_entry_count() == 11U);
  CHECK(patcher.applied_bytes_count() == 58U);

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
  std::array<std::uint8_t, 8> str_bytes{};
  memory.CopyFromGuest(str_bytes.data(), 0x82000200U, str_bytes.size());
  CHECK(std::string_view(reinterpret_cast<const char*>(str_bytes.data()), 7U) == "X-METAL");
  CHECK(str_bytes[7] == 0xAAU);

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
  using namespace xmetal::runtime;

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
  using namespace xmetal::runtime;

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
  xmetal::gpu::NullGraphicsSystem gfx(
      xmetal::gpu::NullGraphicsConfig{.enable_vblank_thread = false});
  xmetal::apu::NullAudioSystem apu(xmetal::apu::NullAudioConfig{.enable_pump_thread = false});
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
