// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/auhal_audio_system.h"
#include "xello/base/cvar.h"
#include "xello/base/logging.h"
#include "xello/cpu/aot/aot_cache_manager.h"
#include "xello/gpu/metal4/edram_manager.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/gpu/metal4/metalfx_presenter.h"
#include "xello/gpu/metal4/pipeline_cache.h"
#include "xello/hid/mac_input_system.h"
#include "xello/kernel/xex_headers.h"
#include "xello/memory/memory.h"
#include "xello/net/network_system.h"
#include "xello/runtime/emulator.h"
#include "xello/runtime/title_profile.h"

#include "cli_internal.h"
#include "playtest_runner.h"

#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

int RunCli(int argc, char* argv[]) {
  if (argc <= 1) {
    xello::cli::PrintVersion();
    return 0;
  }

  // Register Phase 1+ CVars in the centralized registry.
  auto& cvars = xello::base::CVarRegistry::Instance();
  auto cvar_log_level =
      cvars.Register<std::string>("general", "log_level", "warn", "CLI log verbosity level");
  auto cvar_enable_os_log =
      cvars.Register<bool>("general", "enable_os_log", true, "Emit macOS Unified Logging");
  auto cvar_enable_signposts =
      cvars.Register<bool>("general", "enable_signposts", true, "Emit os_signpost intervals");
  xello::memory::RegisterMemoryCVars();
  const auto get_protect_zero = [&cvars]() -> bool {
    return cvars.Get<bool>("memory.protect_zero").value_or(true);
  };
  const auto get_scribble_heap = [&cvars]() -> bool {
    return cvars.Get<bool>("memory.scribble_heap").value_or(false);
  };
  auto cvar_retail_key = cvars.Register<std::string>(
      "xex", "retail_key", "", "Optional 32-hex AES-128 XEX2 retail master key override");
  auto cvar_capture_frame = cvars.Register<std::int64_t>(
      "gpu", "capture_frame", -1, "Optional frame index to capture into a .gputrace document");
  auto cvar_capture_output = cvars.Register<std::string>(
      "gpu", "capture_output", "", "Optional output path for .gputrace frame capture");
  xello::runtime::RegisterRuntimeCVars();
  xello::gpu::metal4::RegisterEdramModeCVar();
  xello::cpu::aot::RegisterAotCVars();
  xello::gpu::metal4::RegisterShaderCacheCVars();
  xello::gpu::metal4::RegisterMetalFxCVars();
  (void)xello::apu::RegisterApuCVars();
  xello::hid::EnsureHidCVarsRegistered();
  xello::net::RegisterNetworkCVars();

  std::vector<std::string_view> raw_args;
  raw_args.reserve(static_cast<std::size_t>(argc - 1));
  for (int i = 1; i < argc; ++i) {
    raw_args.emplace_back(argv[i]);
  }

  xello::cli::CliParseResult parsed = xello::cli::ParseCliArgs(raw_args);
  if (!parsed.ok) {
    std::cerr << parsed.error_message << "\n";
    if (parsed.print_usage_on_error) {
      xello::cli::PrintUsage();
    }
    return 1;
  }
  xello::cli::CliParsedArgs& args = parsed.args;

  if (args.show_version) {
    xello::cli::PrintVersion();
    return 0;
  }
  if (args.show_host_info) {
    xello::cli::PrintHostInfo();
    return 0;
  }
  if (args.show_help) {
    xello::cli::PrintUsage();
    return 0;
  }

  // Load Factory defaults (kDefault) -> optional user --config (kGlobalToml) -> Env -> CLI ->
  // HostTierDefaults (strictly for unedited kDefault keys, never clobbering user/Env/CLI).
  std::error_code ec;
  const fs::path factory_toml = fs::path("config") / "default.config.toml";
  if (fs::is_regular_file(factory_toml, ec)) {
    (void)xello::runtime::LoadFactoryDefaultsToml(cvars, factory_toml);
  }
  if (args.config_override.has_value() && fs::is_regular_file(*args.config_override, ec)) {
    (void)cvars.LoadTomlFile(*args.config_override, xello::base::CVarSource::kGlobalToml);
  }
  (void)cvars.LoadFromEnvironment("XELLO_");
  if (!args.cvar_cli_args.empty()) {
    const auto parse_res = cvars.ParseCommandLine(args.cvar_cli_args);
    for (const auto& err : parse_res.errors) {
      std::cerr << "CVar error: " << err << "\n";
    }
    if (!parse_res.errors.empty()) {
      return 1;
    }
  }
  if (args.capture_frame_opt.has_value()) {
    (void)cvar_capture_frame.Set(*args.capture_frame_opt, xello::base::CVarSource::kCli);
  }
  if (args.capture_output_opt.has_value()) {
    (void)cvar_capture_output.Set(args.capture_output_opt->string(), xello::base::CVarSource::kCli);
  }
  (void)xello::runtime::ApplyHostTierDefaults(cvars,
                                              xello::runtime::RecommendHostTierDefaults(&cvars));

  // Initialize Unified Logging (com.xello.emulator) + spdlog.
  xello::base::LogConfig log_cfg{};
  log_cfg.enable_os_log = cvar_enable_os_log.Get();
  log_cfg.enable_console = (cvar_log_level.Source() >= xello::base::CVarSource::kEnv);
  if (const auto parsed_level = xello::base::ParseLogLevel(cvar_log_level.Get())) {
    log_cfg.level = *parsed_level;
  } else {
    log_cfg.level = xello::base::LogLevel::kInfo;
  }
  xello::base::InitLogging(log_cfg);
  xello::base::SetSignpostsEnabled(cvar_enable_signposts.Get());

  const auto build_emulator_config = [&]() -> xello::runtime::EmulatorConfig {
    xello::runtime::EmulatorConfig cfg{};
    cfg.gpu_backend = xello::cli::ParseGpuBackend(args.gpu_backend_arg);
    cfg.audio_backend = xello::cli::ParseAudioBackend(args.audio_backend_arg);
    cfg.input_backend = xello::cli::ParseInputBackend(args.input_backend_arg);
    if (!args.input_backend_explicit) {
      if (const auto hid_snap = cvars.Find("hid.backend");
          hid_snap.has_value() && hid_snap->type == xello::base::CVarType::kString &&
          hid_snap->source >= xello::base::CVarSource::kGlobalToml) {
        cfg.input_backend = xello::cli::ParseInputBackend(std::get<std::string>(hid_snap->value));
      }
    }
    const xello::net::NetworkCVarSettings net_cvars = xello::net::GetNetworkCVarSettings();
    if (xello::net::ParseNetworkMode(net_cvars.mode) != xello::net::NetworkMode::kOffline) {
      cfg.network_backend = xello::runtime::NetworkBackendKind::kMac;
    }
    cfg.memory_config.protect_zero = get_protect_zero();
    cfg.memory_config.scribble_heap = get_scribble_heap();
    cfg.retail_key_hex = cvar_retail_key.Get();
    if (args.dlc_dir.has_value()) {
      cfg.dlc_dir = *args.dlc_dir;
    }
    if (args.system_update_dir.has_value()) {
      cfg.system_update_dir = *args.system_update_dir;
    }
    if (args.profiles_dir.has_value()) {
      cfg.profiles_dir = *args.profiles_dir;
    } else if (fs::is_directory("profiles", ec)) {
      cfg.profiles_dir = "profiles";
    }
    if (args.patches_dir.has_value()) {
      cfg.patches_dir = *args.patches_dir;
    } else if (fs::is_directory("patches", ec)) {
      cfg.patches_dir = "patches";
    }
    return cfg;
  };

  (void)args.headless_flag;

  if (!args.verify_golden && !xello::cli::EqualsIgnoreCaseAscii(args.stage, "playtest") &&
      args.gpu_backend_explicit &&
      xello::cli::ParseGpuBackend(args.gpu_backend_arg) ==
          xello::runtime::GpuBackendKind::kMetal4) {
    if (!xello::cli::VerifyLiveMetal4ForExplicitCliFlag("--gpu=metal4")) {
      xello::base::FlushLogs();
      xello::base::ShutdownLogging();
      return 1;
    }
  }

  int exit_code = 0;

  if (args.verify_golden) {
    const bool want_metal4 =
        args.gpu_backend_explicit
            ? (xello::cli::ParseGpuBackend(args.gpu_backend_arg) ==
               xello::runtime::GpuBackendKind::kMetal4)
            : xello::gpu::metal4::ProbeMetal4Capabilities().MeetsMinimumFloor();
    xello::cli::HwGoldenCliOptions hg_opts{};
    hg_opts.fixtures_dir = std::move(args.fixtures_dir);
    hg_opts.suite_name = std::move(args.verify_suite_name);
    hg_opts.json_output = args.json_output;
    hg_opts.try_live_metal4 = want_metal4;
    hg_opts.require_live_metal4 = want_metal4 && args.gpu_backend_explicit;
    hg_opts.report_json = std::move(args.report_json);
    exit_code = xello::cli::RunVerifyGoldenStage(hg_opts);
  } else if (args.benchmark_aot_mode.has_value()) {
    xello::memory::MemoryConfig mem_cfg{};
    mem_cfg.protect_zero = get_protect_zero();
    mem_cfg.scribble_heap = get_scribble_heap();
    exit_code =
        xello::cli::RunBenchmarkAot(*args.benchmark_aot_mode, args.benchmark_aot_batches, mem_cfg);
  } else if (args.run_cmd) {
    if (!args.run_target_path.has_value()) {
      std::cerr << "run: requires a <path> argument\n";
      xello::cli::PrintUsage();
      exit_code = 1;
    } else {
      const xello::runtime::EmulatorConfig emu_cfg = build_emulator_config();
      exit_code = xello::cli::RunSingleTitle(*args.run_target_path, emu_cfg,
                                             args.timeout_ms_opt.value_or(0U), args.report_json);
    }
  } else if (args.run_ppc_cmd) {
    xello::memory::MemoryConfig mem_cfg{};
    mem_cfg.protect_zero = get_protect_zero();
    mem_cfg.scribble_heap = get_scribble_heap();
    exit_code = xello::cli::RunPpcBenchmarks(args.bench_name, args.bench_threads,
                                             args.bench_duration_ms, mem_cfg);
  } else if (args.vfs_dump_path.has_value()) {
    exit_code = xello::cli::RunVfsDump(*args.vfs_dump_path);
  } else if (xello::cli::EqualsIgnoreCaseAscii(args.stage, "playtest")) {
    if (!args.playtest_gpu_explicit && args.gpu_backend_explicit) {
      args.playtest_gpu_arg = args.gpu_backend_arg;
      args.playtest_gpu_explicit = true;
    }
    xello::cli::PlaytestCliOptions pt_opts{};
    pt_opts.title_path = std::move(args.title_path);
    pt_opts.games_dir = std::move(args.games_dir);
    pt_opts.system_update_dir = std::move(args.system_update_dir);
    pt_opts.script_path = std::move(args.playtest_script);
    pt_opts.swap_checkpoints = std::move(args.playtest_swap_checkpoints);
    pt_opts.ref_spec_path = std::move(args.playtest_ref_spec);
    if (args.playtest_out.has_value()) {
      pt_opts.output_dir = std::move(*args.playtest_out);
      pt_opts.output_dir_explicit = true;
    }
    pt_opts.golden_dir = std::move(args.playtest_golden_dir);
    pt_opts.disc2_path = std::move(args.playtest_disc2);
    pt_opts.report_json = std::move(args.report_json);
    pt_opts.max_ms = args.timeout_ms_opt.value_or(args.playtest_max_ms);
    pt_opts.max_ms_explicit = args.timeout_ms_opt.has_value() || args.playtest_max_ms_explicit;
    pt_opts.full_mode = args.full_mode;
    pt_opts.capture_gputrace_on_error = args.playtest_capture_gputrace_on_error;
    pt_opts.ab_tier_a = args.playtest_ab_tier_a;
    pt_opts.gpu_backend = std::move(args.playtest_gpu_arg);
    pt_opts.gpu_backend_explicit = args.playtest_gpu_explicit;
    // Honest [P1-QA-01] default: --stage=playtest defaults to AudioBackendKind::kAuhal unless the
    // caller explicitly overrides with --audio=null (use --apu.mute=true for silent speaker runs).
    pt_opts.audio_backend = args.audio_backend_explicit ? args.audio_backend_arg : "auhal";
    pt_opts.audio_backend_explicit = args.audio_backend_explicit;
    pt_opts.base_emu_config = build_emulator_config();
    exit_code = xello::cli::RunPlaytestStage(pt_opts);
  } else if (args.games_dir.has_value() || args.system_update_dir.has_value()) {
    if (args.stage.empty()) {
      args.stage = "vfs-xex";
    }
    const bool is_vfs_xex = xello::cli::EqualsIgnoreCaseAscii(args.stage, "vfs-xex");
    const bool is_ppc_scan = xello::cli::EqualsIgnoreCaseAscii(args.stage, "ppc-scan");
    const bool is_kernel_boot = xello::cli::EqualsIgnoreCaseAscii(args.stage, "kernel-boot");
    const bool is_shader_sweep = xello::cli::EqualsIgnoreCaseAscii(args.stage, "shader-sweep");
    const bool is_frame_capture = xello::cli::EqualsIgnoreCaseAscii(args.stage, "frame-capture");
    const bool is_audio_soak = xello::cli::EqualsIgnoreCaseAscii(args.stage, "audio-soak");
    const bool is_gpu_accuracy = xello::cli::EqualsIgnoreCaseAscii(args.stage, "gpu-accuracy");
    const bool is_full_soak = xello::cli::EqualsIgnoreCaseAscii(args.stage, "full-soak");
    if (!is_vfs_xex && !is_ppc_scan && !is_kernel_boot && !is_shader_sweep && !is_frame_capture &&
        !is_audio_soak && !is_gpu_accuracy && !is_full_soak) {
      std::cerr << "Unsupported stage '" << args.stage
                << "' (supported: vfs-xex, ppc-scan, kernel-boot, shader-sweep, frame-capture, "
                   "audio-soak, gpu-accuracy, full-soak, playtest)\n";
      exit_code = 1;
    } else if (is_full_soak) {
      xello::memory::MemoryConfig mem_cfg{};
      mem_cfg.protect_zero = get_protect_zero();
      mem_cfg.scribble_heap = get_scribble_heap();

      xello::kernel::XexKeyRing key_ring;
      (void)key_ring.LoadFromDefaultLocations(cvar_retail_key.Get());

      if (args.games_dir.has_value()) {
        exit_code =
            xello::cli::RunGamesDirFullSoak(*args.games_dir, args.full_mode, args.report_json,
                                            args.baseline_dir, mem_cfg, key_ring);
      } else if (args.system_update_dir.has_value()) {
        exit_code =
            xello::cli::RunGamesDirFullSoak(*args.system_update_dir, args.full_mode,
                                            args.report_json, args.baseline_dir, mem_cfg, key_ring);
      }
    } else if (is_gpu_accuracy) {
      xello::memory::MemoryConfig mem_cfg{};
      mem_cfg.protect_zero = get_protect_zero();
      mem_cfg.scribble_heap = get_scribble_heap();

      xello::kernel::XexKeyRing key_ring;
      (void)key_ring.LoadFromDefaultLocations(cvar_retail_key.Get());

      const fs::path eff_profiles_dir =
          xello::cli::ResolveProfilesDir(args.profiles_dir, args.games_dir);

      if (args.games_dir.has_value()) {
        exit_code = xello::cli::RunGamesDirGpuAccuracy(*args.games_dir, args.full_mode,
                                                       eff_profiles_dir, args.report_json,
                                                       args.baseline_dir, mem_cfg, key_ring);
      } else if (args.system_update_dir.has_value()) {
        exit_code = xello::cli::RunGamesDirGpuAccuracy(*args.system_update_dir, args.full_mode,
                                                       eff_profiles_dir, args.report_json,
                                                       args.baseline_dir, mem_cfg, key_ring);
      }
    } else if (is_audio_soak) {
      const xello::runtime::EmulatorConfig emu_cfg = build_emulator_config();
      const std::uint32_t effective_timeout =
          args.timeout_ms_opt.value_or(args.full_mode ? 1500U : 500U);
      if (args.games_dir.has_value()) {
        exit_code = xello::cli::RunGamesDirAudioSoak(*args.games_dir, args.full_mode, emu_cfg,
                                                     effective_timeout, args.report_json,
                                                     args.baseline_dir);
      } else if (args.system_update_dir.has_value()) {
        exit_code = xello::cli::RunGamesDirAudioSoak(*args.system_update_dir, args.full_mode,
                                                     emu_cfg, effective_timeout, args.report_json,
                                                     args.baseline_dir);
      }
    } else if (is_frame_capture) {
      const xello::runtime::EmulatorConfig emu_cfg = build_emulator_config();
      const std::uint32_t effective_timeout =
          args.timeout_ms_opt.value_or(args.full_mode ? 1500U : 500U);
      if (args.games_dir.has_value()) {
        exit_code = xello::cli::RunGamesDirFrameCapture(*args.games_dir, args.full_mode, emu_cfg,
                                                        effective_timeout, args.report_json,
                                                        args.baseline_dir);
      } else if (args.system_update_dir.has_value()) {
        exit_code = xello::cli::RunGamesDirFrameCapture(*args.system_update_dir, args.full_mode,
                                                        emu_cfg, effective_timeout,
                                                        args.report_json, args.baseline_dir);
      }
    } else if (is_shader_sweep) {
      xello::memory::MemoryConfig mem_cfg{};
      mem_cfg.protect_zero = get_protect_zero();
      mem_cfg.scribble_heap = get_scribble_heap();

      xello::kernel::XexKeyRing key_ring;
      (void)key_ring.LoadFromDefaultLocations(cvar_retail_key.Get());

      if (args.games_dir.has_value()) {
        exit_code =
            xello::cli::RunGamesDirShaderSweep(*args.games_dir, args.full_mode, args.report_json,
                                               args.baseline_dir, mem_cfg, key_ring);
      } else if (args.system_update_dir.has_value()) {
        exit_code = xello::cli::RunGamesDirShaderSweep(*args.system_update_dir, args.full_mode,
                                                       args.report_json, args.baseline_dir, mem_cfg,
                                                       key_ring);
      }
    } else if (is_kernel_boot) {
      const xello::runtime::EmulatorConfig emu_cfg = build_emulator_config();
      const std::uint32_t effective_timeout =
          args.timeout_ms_opt.value_or(args.full_mode ? 1500U : 500U);
      if (args.games_dir.has_value()) {
        exit_code = xello::cli::RunGamesDirKernelBoot(*args.games_dir, args.full_mode, emu_cfg,
                                                      effective_timeout, args.report_json,
                                                      args.baseline_dir);
      } else if (args.system_update_dir.has_value()) {
        const fs::path dash_xex = *args.system_update_dir / "dash.xex";
        if (fs::is_regular_file(dash_xex, ec)) {
          exit_code =
              xello::cli::RunSingleTitle(dash_xex, emu_cfg, effective_timeout, args.report_json);
        } else {
          std::cerr << "system-update-dir: dash.xex not found in "
                    << args.system_update_dir->string() << "\n";
          exit_code = 1;
        }
      }
    } else {
      xello::memory::MemoryConfig mem_cfg{};
      mem_cfg.protect_zero = get_protect_zero();
      mem_cfg.scribble_heap = get_scribble_heap();

      xello::kernel::XexKeyRing key_ring;
      (void)key_ring.LoadFromDefaultLocations(cvar_retail_key.Get());

      if (args.games_dir.has_value()) {
        const int rc =
            is_ppc_scan
                ? xello::cli::RunGamesDirPpcScan(*args.games_dir, args.full_mode, args.report_json,
                                                 args.baseline_dir, mem_cfg, key_ring)
                : xello::cli::RunGamesDirHarness(*args.games_dir, args.full_mode, args.report_json,
                                                 args.baseline_dir, mem_cfg, key_ring);
        if (rc != 0) {
          exit_code = rc;
        }
      }
      if (args.system_update_dir.has_value()) {
        const int rc = is_ppc_scan ? xello::cli::RunSystemUpdatePpcScan(
                                         *args.system_update_dir, args.full_mode, args.report_json,
                                         args.baseline_dir, mem_cfg, key_ring)
                                   : xello::cli::RunSystemUpdateHarness(
                                         *args.system_update_dir, args.full_mode, args.report_json,
                                         args.baseline_dir, mem_cfg, key_ring);
        if (rc != 0) {
          exit_code = rc;
        }
      }
    }
  } else {
    xello::cli::PrintUsage();
    exit_code = 1;
  }

  xello::base::FlushLogs();
  xello::base::ShutdownLogging();
  return exit_code;
}

}  // namespace

int main(int argc, char* argv[]) {
  try {
    return RunCli(argc, argv);
  } catch (const std::exception& ex) {
    std::cerr << "xello-cli: unhandled exception: " << ex.what() << "\n";
    return 1;
  } catch (...) {
    std::cerr << "xello-cli: unhandled unknown exception\n";
    return 1;
  }
}
