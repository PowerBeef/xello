// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/cvar.h"

#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace {

XELLO_DEFINE_CVAR_BOOL(base_test, macro_flag, false, "Macro registration smoke flag");

}  // namespace

TEST_CASE("CVarRegistry supports all 5 typed values, parsing, callbacks, and snapshots",
          "[base][cvar]") {
  using namespace xello::base;

  CVarRegistry reg;
  auto b = reg.Register<bool>("memory", "protect_zero", true, "Guard zero page");
  auto i = reg.Register<std::int64_t>("telemetry", "capture_frame", -1, "Capture frame");
  auto u = reg.Register<std::uint64_t>("cpu", "jit_code_cache_mb", 128ULL, "JIT cache size");
  auto d = reg.Register<double>("cpu", "clock_scale", 1.0, "Timebase multiplier");
  auto s = reg.Register<std::string>("gpu", "backend", std::string("metal4"), "GPU backend");

  CHECK(b.IsValid());
  CHECK(b.Get());
  CHECK(i.Get() == -1);
  CHECK(u.Get() == 128ULL);
  CHECK(d.Get() == Catch::Approx(1.0));
  CHECK(s.Get() == "metal4");
  CHECK(b.Source() == CVarSource::kDefault);
  CHECK(b.FullName() == "memory.protect_zero");
  CHECK(b.Section() == "memory");
  CHECK(b.Name() == "protect_zero");

  // Re-registering with the same type returns the same handle; mismatched type throws.
  auto b_again = reg.Register<bool>("memory", "protect_zero", false, "Duplicate");
  CHECK(b_again.Get());
  CHECK_THROWS_AS(reg.Register<std::int64_t>("memory", "protect_zero", 0, "Wrong type"),
                  std::invalid_argument);

  // Change callback can safely query the registry without deadlocking.
  int callback_hits = 0;
  std::string observed_backend;
  s.AddChangeCallback([&](const CVarSnapshot& snap) {
    ++callback_hits;
    const auto found = reg.Find(snap.full_name);
    REQUIRE(found.has_value());
    observed_backend = std::get<std::string>(found->value);
  });

  REQUIRE(s.Set("null", CVarSource::kRuntimeOverride));
  CHECK(callback_hits == 1);
  CHECK(observed_backend == "null");
  CHECK(s.Get() == "null");
  CHECK(s.Source() == CVarSource::kRuntimeOverride);

  // Reset restores default and source, notifying change callbacks once.
  s.ResetToDefault();
  CHECK(s.Get() == "metal4");
  CHECK(s.Source() == CVarSource::kDefault);
  CHECK(callback_hits == 2);
  CHECK(observed_backend == "metal4");

  // ListAll returns sorted entries.
  const auto all = reg.ListAll();
  REQUIRE(all.size() == 5U);
  CHECK(all[0].full_name == "cpu.clock_scale");
  CHECK(all[1].full_name == "cpu.jit_code_cache_mb");
  CHECK(all[2].full_name == "gpu.backend");
  CHECK(all[3].full_name == "memory.protect_zero");
  CHECK(all[4].full_name == "telemetry.capture_frame");

  // String parser edge cases.
  CHECK(std::get<bool>(*CVarRegistry::ParseValueString(CVarType::kBool, "YES")));
  CHECK_FALSE(std::get<bool>(*CVarRegistry::ParseValueString(CVarType::kBool, "off")));
  CHECK_FALSE(CVarRegistry::ParseValueString(CVarType::kBool, "maybe").has_value());
  CHECK(std::get<std::int64_t>(*CVarRegistry::ParseValueString(CVarType::kInt64, "-0x20")) == -32);
  CHECK_FALSE(CVarRegistry::ParseValueString(CVarType::kInt64, "123abc").has_value());
  CHECK(std::get<std::uint64_t>(*CVarRegistry::ParseValueString(CVarType::kUint64, "0x100")) ==
        256ULL);
  CHECK_FALSE(CVarRegistry::ParseValueString(CVarType::kUint64, "-1").has_value());
  CHECK(std::get<double>(*CVarRegistry::ParseValueString(CVarType::kDouble, "2.25")) ==
        Catch::Approx(2.25));
  CHECK_FALSE(CVarRegistry::ParseValueString(CVarType::kDouble, "nan").has_value());

  // Global singleton macro registration works.
  CHECK(cvar_base_test_macro_flag.IsValid());
  CHECK(CVarRegistry::Instance().Find("base_test.macro_flag").has_value());

  // Enum-to-name helpers for all types and sources.
  CHECK(CVarTypeName(CVarType::kBool) == "bool");
  CHECK(CVarTypeName(CVarType::kInt64) == "int64");
  CHECK(CVarTypeName(CVarType::kUint64) == "uint64");
  CHECK(CVarTypeName(CVarType::kDouble) == "double");
  CHECK(CVarTypeName(CVarType::kString) == "string");
  CHECK(CVarSourceName(CVarSource::kDefault) == "default");
  CHECK(CVarSourceName(CVarSource::kGlobalToml) == "global_toml");
  CHECK(CVarSourceName(CVarSource::kProfileToml) == "profile_toml");
  CHECK(CVarSourceName(CVarSource::kEnv) == "env");
  CHECK(CVarSourceName(CVarSource::kCli) == "cli");
  CHECK(CVarSourceName(CVarSource::kRuntimeOverride) == "runtime");

  // Default-constructed invalid CVar handle behaves safely as a no-op.
  CVar<bool> invalid_bool;
  CHECK_FALSE(invalid_bool.IsValid());
  CHECK_FALSE(invalid_bool.Get());
  CHECK_FALSE(invalid_bool.Set(true));
  CHECK_FALSE(invalid_bool.DefaultValue());
  CHECK(invalid_bool.Source() == CVarSource::kDefault);
  CHECK(invalid_bool.FullName().empty());
  CHECK(invalid_bool.Section().empty());
  CHECK(invalid_bool.Name().empty());
  CHECK(invalid_bool.Description().empty());
  invalid_bool.ResetToDefault();
  invalid_bool.AddChangeCallback([](const CVarSnapshot&) {});

  // Empty name rejection, single-arg registration, hyphen normalization, and registry Get/Set.
  CHECK_THROWS_AS(reg.Register<bool>("section", "", false), std::invalid_argument);
  auto dotted = reg.Register<std::int64_t>("net.port", 3074, "Dotted register");
  auto bare = reg.Register<std::string>("standalone-flag", std::string("ok"), "No section");
  CHECK(dotted.FullName() == "net.port");
  CHECK(bare.FullName() == "standalone_flag");
  CHECK(bare.Section().empty());
  CHECK(bare.DefaultValue() == "ok");
  CHECK(bare.Description() == "No section");

  CHECK(reg.Get<std::int64_t>("net.port") == 3074);
  CHECK_FALSE(reg.Get<bool>("net.port").has_value());
  CHECK_FALSE(reg.Find("does.not_exist").has_value());
  CHECK(reg.Set<std::int64_t>("net.port", 4000));
  CHECK(dotted.Get() == 4000);
  CHECK_FALSE(reg.Set<std::int64_t>("missing.cvar", 1));

  // SetFromString success, missing key, and invalid string rejection.
  CHECK(reg.SetFromString("net.port", " +0x20 "));
  CHECK(dotted.Get() == 32);
  CHECK(reg.SetFromString("cpu.clock_scale", " 1.75 "));
  CHECK(d.Get() == Catch::Approx(1.75));
  CHECK_FALSE(reg.SetFromString("net.port", "not_an_int"));
  CHECK_FALSE(reg.SetFromString("missing.cvar", "123"));

  // Additional ParseValueString edge cases (whitespace, +sign, hex, min/max, overflow, empty).
  CHECK_FALSE(CVarRegistry::ParseValueString(CVarType::kBool, "   ").has_value());
  CHECK(std::get<bool>(*CVarRegistry::ParseValueString(CVarType::kBool, "  TrUe  ")));
  CHECK(std::get<std::int64_t>(*CVarRegistry::ParseValueString(CVarType::kInt64, " +42 ")) == 42);
  CHECK(std::get<std::int64_t>(*CVarRegistry::ParseValueString(CVarType::kInt64, "0x10")) == 16);
  CHECK(std::get<std::int64_t>(*CVarRegistry::ParseValueString(CVarType::kInt64, "+0x10")) == 16);
  CHECK(std::get<std::int64_t>(*CVarRegistry::ParseValueString(
            CVarType::kInt64, "-0x8000000000000000")) == std::numeric_limits<std::int64_t>::min());
  CHECK_FALSE(CVarRegistry::ParseValueString(CVarType::kInt64, "-0x8000000000000001").has_value());
  CHECK_FALSE(CVarRegistry::ParseValueString(CVarType::kInt64, "0x8000000000000000").has_value());
  CHECK_FALSE(CVarRegistry::ParseValueString(CVarType::kInt64, "0xZZ").has_value());
  CHECK(std::get<std::uint64_t>(*CVarRegistry::ParseValueString(CVarType::kUint64, "+99")) ==
        99ULL);
  CHECK_FALSE(CVarRegistry::ParseValueString(CVarType::kUint64, "0xZZ").has_value());
  CHECK(std::get<std::string>(*CVarRegistry::ParseValueString(CVarType::kString, "  keep  ")) ==
        "  keep  ");
}

TEST_CASE(
    "CVarRegistry enforces strict CLI > Env > Profile TOML > Global TOML > Default precedence",
    "[base][cvar]") {
  using namespace xello::base;

  // Forward order: Default -> Global TOML -> Profile TOML -> Env -> CLI.
  {
    CVarRegistry reg;
    auto max_fps = reg.Register<std::uint64_t>("gpu", "max_fps", 60ULL);
    auto clock_scale = reg.Register<double>("cpu", "clock_scale", 1.0);
    auto protect_zero = reg.Register<bool>("memory", "protect_zero", true);
    auto backend = reg.Register<std::string>("gpu", "backend", std::string("metal4"));

    const auto global_res = reg.LoadTomlString(R"(
      [gpu]
      max_fps = 120
      backend = "metal4"
      [cpu]
      clock_scale = 1.25
      [memory]
      protect_zero = true
    )",
                                               CVarSource::kGlobalToml);
    REQUIRE(global_res.ok);
    CHECK(max_fps.Get() == 120ULL);
    CHECK(max_fps.Source() == CVarSource::kGlobalToml);
    CHECK(clock_scale.Get() == Catch::Approx(1.25));

    const auto profile_res = reg.LoadTomlString(R"(
      [gpu]
      max_fps = 90
      [memory]
      protect_zero = false
    )",
                                                CVarSource::kProfileToml);
    REQUIRE(profile_res.ok);
    CHECK(max_fps.Get() == 90ULL);
    CHECK(max_fps.Source() == CVarSource::kProfileToml);
    CHECK_FALSE(protect_zero.Get());
    CHECK(protect_zero.Source() == CVarSource::kProfileToml);

    const std::unordered_map<std::string, std::string> env = {
        {"XELLO_GPU_MAX_FPS", "144"},
        {"XELLO_CPU_CLOCK_SCALE", "1.5"},
        {"UNRELATED_VAR", "ignored"},
    };
    CHECK(reg.LoadFromEnvironmentMap(env) == 2U);
    CHECK(max_fps.Get() == 144ULL);
    CHECK(max_fps.Source() == CVarSource::kEnv);
    CHECK(clock_scale.Get() == Catch::Approx(1.5));
    CHECK(clock_scale.Source() == CVarSource::kEnv);

    const std::array<std::string_view, 3> cli = {
        "--gpu.max_fps=240",
        "--protect_zero=true",
        "game.iso",
    };
    const auto cli_res = reg.ParseCommandLine(cli);
    CHECK(cli_res.errors.empty());
    CHECK(cli_res.applied_count == 2U);
    REQUIRE(cli_res.positional_args.size() == 1U);
    CHECK(cli_res.positional_args[0] == "game.iso");
    CHECK(max_fps.Get() == 240ULL);
    CHECK(max_fps.Source() == CVarSource::kCli);
    CHECK(protect_zero.Get());
    CHECK(protect_zero.Source() == CVarSource::kCli);
    // Untouched by CLI -> still Env / Global TOML.
    CHECK(clock_scale.Get() == Catch::Approx(1.5));
    CHECK(backend.Get() == "metal4");
  }

  // Reverse order: CLI applied FIRST, then Env, then TOML -> lower tiers must NEVER clobber CLI.
  {
    CVarRegistry reg;
    auto max_fps = reg.Register<std::uint64_t>("gpu", "max_fps", 60ULL);
    auto clock_scale = reg.Register<double>("cpu", "clock_scale", 1.0);

    const std::array<std::string_view, 1> cli = {"--gpu.max_fps=240"};
    const auto cli_res = reg.ParseCommandLine(cli);
    CHECK(cli_res.errors.empty());
    CHECK(max_fps.Get() == 240ULL);

    const std::unordered_map<std::string, std::string> env = {
        {"XELLO_GPU_MAX_FPS", "30"},
        {"XELLO_CPU_CLOCK_SCALE", "2.0"},
    };
    reg.LoadFromEnvironmentMap(env);
    CHECK(max_fps.Get() == 240ULL);  // CLI protected against Env.
    CHECK(max_fps.Source() == CVarSource::kCli);
    CHECK(clock_scale.Get() == Catch::Approx(2.0));
    CHECK(clock_scale.Source() == CVarSource::kEnv);

    reg.LoadTomlString(R"(
      [gpu]
      max_fps = 15
      [cpu]
      clock_scale = 0.5
    )",
                       CVarSource::kGlobalToml);
    CHECK(max_fps.Get() == 240ULL);                  // CLI protected against TOML.
    CHECK(clock_scale.Get() == Catch::Approx(2.0));  // Env protected against TOML.
  }
}

TEST_CASE("CVarRegistry supports late registration across TOML, Env, and CLI", "[base][cvar]") {
  using namespace xello::base;

  CVarRegistry reg;

  // Load all three tiers BEFORE any CVar is registered.
  const auto toml_res = reg.LoadTomlString(R"(
    [general]
    log_level = "debug"
    [memory]
    protect_zero = false
    scribble_heap = true
    [cpu]
    clock_scale = 1.25
    jit_code_cache_mb = 64
    [gpu]
    vsync = true
    max_fps = 120
    [telemetry]
    capture_frame = 42
  )",
                                           CVarSource::kGlobalToml);
  REQUIRE(toml_res.ok);
  CHECK(toml_res.pending_count == 8U);

  const std::unordered_map<std::string, std::string> env = {
      {"XELLO_CPU_JIT_CODE_CACHE_MB", "96"},
      {"XELLO_CPU_CLOCK_SCALE", "1.75"},
      {"XELLO_MEMORY_PROTECT_ZERO", "true"},
  };
  reg.LoadFromEnvironmentMap(env);

  const std::array<std::string_view, 5> cli = {
      "--cpu.clock_scale=2.5", "--no-gpu.vsync", "--capture_frame", "-7", "--log_level=warn",
  };
  const auto cli_res = reg.ParseCommandLine(cli);
  CHECK(cli_res.errors.empty());
  CHECK(cli_res.pending_count == 4U);

  // Now modules register late and automatically pick up the winning tier.
  auto log_level = reg.Register<std::string>("general", "log_level", std::string("info"));
  auto protect_zero = reg.Register<bool>("memory", "protect_zero", true);
  auto scribble_heap = reg.Register<bool>("memory", "scribble_heap", false);
  auto clock_scale = reg.Register<double>("cpu", "clock_scale", 1.0);
  auto jit_cache_mb = reg.Register<std::uint64_t>("cpu", "jit_code_cache_mb", 128ULL);
  auto vsync = reg.Register<bool>("gpu", "vsync", true);
  auto max_fps = reg.Register<std::uint64_t>("gpu", "max_fps", 60ULL);
  auto capture_frame = reg.Register<std::int64_t>("telemetry", "capture_frame", -1);

  CHECK(log_level.Get() == "warn");
  CHECK(log_level.Source() == CVarSource::kCli);

  CHECK(protect_zero.Get());  // Env ("true") beats Global TOML ("false").
  CHECK(protect_zero.Source() == CVarSource::kEnv);

  CHECK(scribble_heap.Get());  // Global TOML ("true") beats default ("false").
  CHECK(scribble_heap.Source() == CVarSource::kGlobalToml);

  CHECK(clock_scale.Get() == Catch::Approx(2.5));  // CLI beats Env & TOML.
  CHECK(clock_scale.Source() == CVarSource::kCli);

  CHECK(jit_cache_mb.Get() == 96ULL);  // Env beats TOML.
  CHECK(jit_cache_mb.Source() == CVarSource::kEnv);

  CHECK_FALSE(vsync.Get());  // --no-gpu.vsync sets false at CLI tier.
  CHECK(vsync.Source() == CVarSource::kCli);

  CHECK(max_fps.Get() == 120ULL);  // Global TOML.
  CHECK(max_fps.Source() == CVarSource::kGlobalToml);

  CHECK(capture_frame.Get() == -7);  // Space-separated negative int64 leaf flag.
  CHECK(capture_frame.Source() == CVarSource::kCli);
}

TEST_CASE("CVarRegistry reports ambiguous bare CLI flags and loads TOML files from disk",
          "[base][cvar]") {
  using namespace xello::base;

  CVarRegistry reg;
  auto gpu_backend = reg.Register<std::string>("gpu", "backend", std::string("metal4"));
  auto apu_backend = reg.Register<std::string>("apu", "backend", std::string("auhal"));

  const std::array<std::string_view, 2> ambiguous_cli = {"--backend=null", "--gpu.backend=null"};
  const auto res = reg.ParseCommandLine(ambiguous_cli);
  CHECK(res.errors.size() == 1U);
  CHECK(gpu_backend.Get() == "null");
  CHECK(apu_backend.Get() == "auhal");

  // Load a TOML file from disk and test missing-file error reporting.
  const std::filesystem::path tmp_toml =
      std::filesystem::temp_directory_path() / "xello_cvar_test.toml";
  {
    std::ofstream out(tmp_toml);
    out << "[apu]\nbackend = \"null\"\nforce_stereo = true\n";
  }

  auto force_stereo = reg.Register<bool>("apu", "force_stereo", false);
  const auto file_res = reg.LoadTomlFile(tmp_toml, CVarSource::kGlobalToml);
  REQUIRE(file_res.ok);
  CHECK(apu_backend.Get() == "null");
  CHECK(force_stereo.Get());

  std::error_code ec;
  std::filesystem::remove(tmp_toml, ec);

  const auto missing_res = reg.LoadTomlFile(tmp_toml);
  CHECK_FALSE(missing_res.ok);
  CHECK(!missing_res.error_message.empty());

#ifdef XELLO_DEFAULT_CONFIG_PATH
  {
    CVarRegistry default_reg;
    const auto def_res = default_reg.LoadTomlFile(XELLO_DEFAULT_CONFIG_PATH);
    REQUIRE(def_res.ok);
    CHECK(def_res.entries_loaded >= 20U);

    auto log_level = default_reg.Register<std::string>("general", "log_level", std::string("off"));
    auto jit_mb = default_reg.Register<std::uint64_t>("cpu", "jit_code_cache_mb", 0ULL);
    auto clock_scale = default_reg.Register<double>("cpu", "clock_scale", 0.5);
    auto protect_zero = default_reg.Register<bool>("memory", "protect_zero", false);
    auto capture_frame = default_reg.Register<std::int64_t>("telemetry", "capture_frame", 99);

    CHECK(log_level.Get() == "info");
    CHECK(jit_mb.Get() == 128ULL);
    CHECK(clock_scale.Get() == Catch::Approx(1.0));
    CHECK(protect_zero.Get());
    CHECK(capture_frame.Get() == -1);
  }
#endif
}

TEST_CASE("CVarRegistry covers CLI argc/argv, live env, TOML errors, coercion, and ResetForTesting",
          "[base][cvar]") {
  using namespace xello::base;

  CVarRegistry reg;
  auto flag_a = reg.Register<bool>("sec", "flag_a", false);
  auto flag_b = reg.Register<bool>("sec", "flag_b", true);
  auto count = reg.Register<std::int64_t>("sec", "count", 0);
  auto limit = reg.Register<std::uint64_t>("sec", "limit", 10ULL);
  auto ratio = reg.Register<double>("sec", "ratio", 0.0);
  auto label = reg.Register<std::string>("sec", "label", std::string("init"));

  // Invalid TOML syntax reports an error cleanly.
  const auto bad_toml = reg.LoadTomlString("broken = [1, 2");
  CHECK_FALSE(bad_toml.ok);
  CHECK(!bad_toml.error_message.empty());

  // Coercion rules: int -> double succeeds, uint -> double succeeds, mismatched types fail safely.
  const auto coerce_res = reg.LoadTomlString(R"(
    [sec]
    flag_a = 123
    count = "not_int"
    limit = -5
    ratio = 3
    label = false
  )");
  REQUIRE(coerce_res.ok);
  CHECK_FALSE(flag_a.Get());
  CHECK(count.Get() == 0);
  CHECK(limit.Get() == 10ULL);
  CHECK(ratio.Get() == Catch::Approx(3.0));
  CHECK(label.Get() == "init");
  CHECK_FALSE(reg.Set<std::string>("sec.ratio", std::string("bad")));
  CHECK_FALSE(reg.Set<std::string>("sec.limit", std::string("bad")));

  // Pending profile TOML applied on late registration.
  const auto pending_prof = reg.LoadTomlString("[late]\nval = 77\n", CVarSource::kProfileToml);
  REQUIRE(pending_prof.ok);
  auto late_val = reg.Register<std::int64_t>("late", "val", 0);
  CHECK(late_val.Get() == 77);
  CHECK(late_val.Source() == CVarSource::kProfileToml);

  // Live process environment scan via LoadFromEnvironment().
  REQUIRE(::setenv("XELLO_ENVTEST_NUM", "555", 1) == 0);
  const std::size_t env_count = reg.LoadFromEnvironment("XELLO_");
  CHECK(env_count >= 1U);
  auto env_num = reg.Register<std::uint64_t>("envtest", "num", 0ULL);
  CHECK(env_num.Get() == 555ULL);
  CHECK(env_num.Source() == CVarSource::kEnv);
  ::unsetenv("XELLO_ENVTEST_NUM");

  // ParseCommandLine(int argc, const char* const* argv) with bare bools, space-separated bools,
  // malformed flag, invalid value, `--` separator, and trailing bare pending flag.
  const std::array<const char*, 12> argv = {
      "xello-cli",
      "--sec.flag-a",
      "--sec.flag_b",
      "false",
      "--sec.limit=not_a_uint",
      "--=missing_key",
      "--pending_bare_bool",
      "--",
      "--after_separator_positional",
      "disc1.iso",
      nullptr,
      nullptr,
  };
  const auto cli_res = reg.ParseCommandLine(10, argv.data());
  CHECK(flag_a.Get());
  CHECK_FALSE(flag_b.Get());
  CHECK(cli_res.errors.size() == 2U);
  REQUIRE(cli_res.positional_args.size() == 2U);
  CHECK(cli_res.positional_args[0] == "--after_separator_positional");
  CHECK(cli_res.positional_args[1] == "disc1.iso");

  auto pending_bare = reg.Register<bool>("pending_bare_bool", false);
  CHECK(pending_bare.Get());
  CHECK(pending_bare.Source() == CVarSource::kCli);

  // ResetForTesting wipes all registered entries and pending state.
  reg.ResetForTesting();
  CHECK(reg.ListAll().empty());
  CHECK_FALSE(reg.Find("sec.flag_a").has_value());
}

TEST_CASE("CVarEntry::ResetToDefault notifies change callbacks safely only on value changes",
          "[base][cvar]") {
  using namespace xello::base;

  CVarRegistry reg;
  auto readback =
      reg.Register<std::string>("gpu", "readback_mode", std::string("auto"), "GPU readback mode");

  int callback_hits = 0;
  std::string cached_mode = readback.Get();
  std::string reentrant_get;
  CVarSource observed_source = CVarSource::kDefault;

  readback.AddChangeCallback([&](const CVarSnapshot& snap) {
    ++callback_hits;
    cached_mode = std::get<std::string>(snap.value);
    observed_source = snap.source;
    // Must not deadlock when callback re-enters CVar::Get() or CVarRegistry::Find().
    reentrant_get = readback.Get();
    const auto found = reg.Find(snap.full_name);
    REQUIRE(found.has_value());
    CHECK(std::get<std::string>(found->value) == cached_mode);
  });

  // 1. Resetting when already at default must NOT fire callbacks spuriously.
  readback.ResetToDefault();
  CHECK(callback_hits == 0);
  CHECK(cached_mode == "auto");
  CHECK(readback.Source() == CVarSource::kDefault);

  // 2. Runtime override changes cached mode to "fast".
  REQUIRE(readback.Set("fast", CVarSource::kRuntimeOverride));
  CHECK(callback_hits == 1);
  CHECK(cached_mode == "fast");
  CHECK(reentrant_get == "fast");
  CHECK(observed_source == CVarSource::kRuntimeOverride);

  // 3. ResetToDefault() followed by kGlobalToml set back to default ("auto") must
  //    fire the callback during reset so cached observers never stay stale at "fast".
  readback.ResetToDefault();
  CHECK(callback_hits == 2);
  CHECK(cached_mode == "auto");
  CHECK(reentrant_get == "auto");
  CHECK(observed_source == CVarSource::kDefault);
  CHECK(readback.Get() == "auto");
  CHECK(readback.Source() == CVarSource::kDefault);

  REQUIRE(readback.Set("auto", CVarSource::kGlobalToml));
  CHECK(callback_hits == 2);
  CHECK(cached_mode == "auto");
  CHECK(readback.Source() == CVarSource::kGlobalToml);

  // 4. Second ResetToDefault() when value already equals default restores source without
  //    firing a spurious callback.
  readback.ResetToDefault();
  CHECK(callback_hits == 2);
  CHECK(readback.Source() == CVarSource::kDefault);
}

TEST_CASE("CVarEntry layered storage and ClearLayer preserve lower layers and clear pending maps",
          "[base][cvar]") {
  using namespace xello::base;

  CVarRegistry reg;
  auto edram = reg.Register<std::string>("gpu", "edram_mode", std::string("auto"), "eDRAM mode");
  auto scale = reg.Register<std::int64_t>("gpu", "resolution_scale", 1, "Resolution scale");
  auto mute = reg.Register<bool>("apu", "mute", false, "Mute audio");

  int edram_cb_hits = 0;
  std::string last_cb_val;
  CVarSource last_cb_src = CVarSource::kDefault;
  edram.AddChangeCallback([&](const CVarSnapshot& snap) {
    ++edram_cb_hits;
    last_cb_val = std::get<std::string>(snap.value);
    last_cb_src = snap.source;
    // Callback must be safe to re-enter CVarRegistry::Find() without deadlocking.
    const auto found = reg.Find("gpu.edram_mode");
    REQUIRE(found.has_value());
    CHECK(std::get<std::string>(found->value) == last_cb_val);
  });

  // 1. Populate all 6 layers (kDefault tier -> kGlobalToml -> kProfileToml -> kEnv -> kCli ->
  //    kRuntimeOverride) and verify strict precedence at each step.
  REQUIRE(edram.Set("tier_a", CVarSource::kDefault));
  CHECK(edram.Get() == "tier_a");
  CHECK(edram.Source() == CVarSource::kDefault);
  CHECK(edram_cb_hits == 1);

  REQUIRE(edram.Set("tier_b", CVarSource::kGlobalToml));
  REQUIRE(scale.Set(2, CVarSource::kGlobalToml));
  CHECK(edram.Get() == "tier_b");
  CHECK(edram.Source() == CVarSource::kGlobalToml);
  CHECK(edram_cb_hits == 2);

  REQUIRE(edram.Set("auto", CVarSource::kProfileToml));
  REQUIRE(mute.Set(true, CVarSource::kProfileToml));
  CHECK(edram.Get() == "auto");
  CHECK(edram.Source() == CVarSource::kProfileToml);
  CHECK(edram_cb_hits == 3);

  // Updating kGlobalToml while kProfileToml is active records into layers[kGlobalToml] without
  // clobbering active kProfileToml (returns false because kGlobalToml did not become effective).
  CHECK_FALSE(edram.Set("tier_a", CVarSource::kGlobalToml));
  CHECK(edram.Get() == "auto");
  CHECK(edram.Source() == CVarSource::kProfileToml);
  CHECK(edram_cb_hits == 3);

  REQUIRE(edram.Set("tier_b", CVarSource::kEnv));
  CHECK(edram.Get() == "tier_b");
  CHECK(edram.Source() == CVarSource::kEnv);

  REQUIRE(edram.Set("tier_a", CVarSource::kCli));
  CHECK(edram.Get() == "tier_a");
  CHECK(edram.Source() == CVarSource::kCli);

  REQUIRE(edram.Set("auto", CVarSource::kRuntimeOverride));
  CHECK(edram.Get() == "auto");
  CHECK(edram.Source() == CVarSource::kRuntimeOverride);

  // 2. Peel layers off from highest to lowest via ClearLayer(); every lower layer must survive
  //    intact and become effective deterministically.
  CHECK(reg.ClearLayer(CVarSource::kRuntimeOverride) == 1U);
  CHECK(edram.Get() == "tier_a");
  CHECK(edram.Source() == CVarSource::kCli);

  CHECK(reg.ClearLayer(CVarSource::kCli) == 1U);
  CHECK(edram.Get() == "tier_b");
  CHECK(edram.Source() == CVarSource::kEnv);

  CHECK(reg.ClearLayer(CVarSource::kEnv) == 1U);
  CHECK(edram.Get() == "auto");
  CHECK(edram.Source() == CVarSource::kProfileToml);

  // Clearing kProfileToml removes Title A's profile (both edram & mute) while preserving
  // kGlobalToml (including the updated edram="tier_a" and scale=2)!
  CHECK(reg.ClearLayer(CVarSource::kProfileToml) == 2U);
  CHECK(edram.Get() == "tier_a");
  CHECK(edram.Source() == CVarSource::kGlobalToml);
  CHECK(last_cb_val == "tier_a");
  CHECK(last_cb_src == CVarSource::kGlobalToml);
  CHECK(scale.Get() == 2);
  CHECK(scale.Source() == CVarSource::kGlobalToml);
  CHECK_FALSE(mute.Get());
  CHECK(mute.Source() == CVarSource::kDefault);

  // Clearing kGlobalToml falls back to kDefault tier override ("tier_a" -> no value change, so no
  // spurious callback!) then clearing kDefault falls back to original registration default
  // ("auto").
  const int hits_before_clear_global = edram_cb_hits;
  CHECK(reg.ClearLayer(CVarSource::kGlobalToml) == 2U);
  CHECK(edram.Get() == "tier_a");
  CHECK(edram.Source() == CVarSource::kDefault);
  CHECK(edram_cb_hits == hits_before_clear_global);
  CHECK(scale.Get() == 1);

  CHECK(reg.ClearLayer(CVarSource::kDefault) == 1U);
  CHECK(edram.Get() == "auto");
  CHECK(edram.Source() == CVarSource::kDefault);
  CHECK(edram_cb_hits == hits_before_clear_global + 1);

  // 3. ClearLayer(kProfileToml) MUST also purge pending_profile_toml_ for late-registered CVars
  //    while leaving pending_global_toml_ intact!
  const auto glob_res =
      reg.LoadTomlString("[late]\nsetting = \"from_global\"\n", CVarSource::kGlobalToml);
  REQUIRE(glob_res.ok);
  const auto prof_res =
      reg.LoadTomlString("[late]\nsetting = \"from_profile\"\n", CVarSource::kProfileToml);
  REQUIRE(prof_res.ok);
  CHECK(reg.ClearLayer(CVarSource::kProfileToml) == 0U);

  auto late = reg.Register<std::string>("late", "setting", std::string("from_default"));
  CHECK(late.Get() == "from_global");
  CHECK(late.Source() == CVarSource::kGlobalToml);

  // 4. ClearEntryLayer clears only one entry's layer without touching sibling keys.
  REQUIRE(edram.Set("tier_b", CVarSource::kRuntimeOverride));
  REQUIRE(scale.Set(3, CVarSource::kRuntimeOverride));
  CHECK(reg.ClearEntryLayer("gpu.edram_mode", CVarSource::kRuntimeOverride));
  CHECK(edram.Get() == "auto");
  CHECK(edram.Source() == CVarSource::kDefault);
  CHECK(scale.Get() == 3);
  CHECK(scale.Source() == CVarSource::kRuntimeOverride);
}
