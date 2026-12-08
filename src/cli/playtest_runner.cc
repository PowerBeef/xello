// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "playtest_runner.h"

#include "xello/base/cvar.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/kernel/xex_headers.h"
#include "xello/runtime/playtest_harness.h"
#include "xello/runtime/title_profile.h"
#include "xello/vfs/stfs_container_device.h"
#include "xello/vfs/virtual_file_system.h"
#include "xello/vfs/xcontent_device.h"

#include "cli_internal.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mach-o/dyld.h>
#include <ranges>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace xello::cli {

namespace {

namespace fs = std::filesystem;

[[nodiscard]] std::string SanitizeDirToken(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());
  for (const unsigned char ch : raw) {
    if (std::isalnum(ch) != 0 || ch == '_' || ch == '-') {
      out.push_back(static_cast<char>(ch));
    } else if (ch == ' ' || ch == '.') {
      out.push_back('_');
    }
  }
  return out.empty() ? std::string("title") : out;
}

// Fast read-only probe extracting a package's 32-bit Xbox 360 Title ID without booting guest code,
// so `--games-dir` & `--title` runs can auto-discover `tests/playtest/reference_specs/<ID>.toml`.
[[nodiscard]] std::uint32_t ProbePackageTitleId(const fs::path& target_path) {
  std::error_code ec;
  if (fs::is_regular_file(target_path, ec) &&
      ToLowerAscii(target_path.extension().string()) == ".xex") {
    std::ifstream in(target_path, std::ios::in | std::ios::binary);
    if (in.is_open()) {
      constexpr std::size_t k_max_probe_bytes = 256U * 1024U;
      std::vector<std::byte> buf(k_max_probe_bytes);
      in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
      const auto n = static_cast<std::size_t>(in.gcount());
      buf.resize(n);
      xello::kernel::Xex2ParsedHeaders hdrs{};
      if (xello::kernel::ParseXex2Headers(buf, &hdrs) == xello::kernel::XexLoadStatus::kSuccess &&
          hdrs.execution_info.has_value() && hdrs.execution_info->title_id != 0U) {
        return hdrs.execution_info->title_id;
      }
    }
    return 0U;
  }

  xello::vfs::VirtualFileSystem vfs;
  const xello::vfs::AutoMountResult mount =
      vfs.AutoMountPackage(target_path, xello::vfs::kCdromDevicePath, /*host_dir_read_only=*/true);
  if (mount.status != xello::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
    return 0U;
  }

  std::uint32_t container_tid = 0U;
  if (const auto* stfs = dynamic_cast<const xello::vfs::StfsContainerDevice*>(mount.device)) {
    container_tid = stfs->header_info().title_id;
  } else if (const auto* svod =
                 dynamic_cast<const xello::vfs::XContentContainerDevice*>(mount.device)) {
    container_tid = svod->header_info().title_id;
  }

  const std::string xex_vfs = FindPrimaryXexVfsPath(vfs, mount.device);
  if (!xex_vfs.empty()) {
    std::unique_ptr<xello::vfs::VfsFile> file;
    if (vfs.OpenFile(xex_vfs, xello::vfs::VfsFileAccess::kReadOnly, &file) ==
            xello::vfs::VfsStatus::kSuccess &&
        file != nullptr && file->entry() != nullptr) {
      constexpr std::size_t k_max_probe_bytes = 256U * 1024U;
      const std::size_t to_read = static_cast<std::size_t>(
          std::min<std::uint64_t>(file->entry()->size(), k_max_probe_bytes));
      std::vector<std::byte> buf(to_read);
      std::size_t bytes_read = 0U;
      if (file->ReadSync(buf, 0U, &bytes_read) == xello::vfs::VfsStatus::kSuccess &&
          bytes_read >= 24U) {
        buf.resize(bytes_read);
        xello::kernel::Xex2ParsedHeaders hdrs{};
        if (xello::kernel::ParseXex2Headers(buf, &hdrs) == xello::kernel::XexLoadStatus::kSuccess &&
            hdrs.execution_info.has_value() && hdrs.execution_info->title_id != 0U) {
          return hdrs.execution_info->title_id;
        }
      }
    }
  }
  return container_tid;
}

void PrintPlaytestSummary(std::string_view label, const xello::runtime::PlaytestReport& rep) {
  std::cout << "  [" << (rep.passed ? "PASS" : "FAIL") << "] " << label << " ("
            << xello::runtime::TitleProfile::FormatTitleId(rep.title_id) << " / "
            << xello::runtime::TitleProfile::FormatTitleId(rep.media_id) << ")\n"
            << "      Script:  " << rep.script_name << " | Steps=" << rep.steps.size();
  if (rep.steps_total > 0U && rep.steps_skipped_by_cap > 0U) {
    std::cout << "/" << rep.steps_total << " (cap_skipped=" << rep.steps_skipped_by_cap << ")";
  }
  std::cout << " | Frames=" << rep.frames.size() << " | Swaps=" << rep.boot.swaps
            << " | GPU=" << rep.gpu.backend_name << " (draws=" << rep.gpu.draws_executed
            << ", TierA=" << rep.gpu.tier_a_passes << ", TierB=" << rep.gpu.tier_b_passes << ")\n"
            << "      Perf:    avg_fps=" << std::fixed << std::setprecision(1) << rep.perf.avg_fps
            << " | p50=" << std::setprecision(2) << rep.perf.p50_ms << "ms"
            << " p95=" << rep.perf.p95_ms << "ms p99=" << rep.perf.p99_ms << "ms"
            << " | hitches(>100ms)=" << rep.perf.steady_state_hitches_gt_100ms << " steady ("
            << rep.perf.cold_boot_hitches_gt_100ms << " cold)"
            << " | RSS=" << std::setprecision(1) << rep.perf.peak_rss_mib << " MiB"
            << " (start=" << rep.perf.rss_start_mib << ", end=" << rep.perf.rss_end_mib
            << ", slope=" << std::setprecision(2) << rep.perf.rss_slope_mib_per_min << " MiB/min)"
            << " | Elapsed=" << std::setprecision(1) << rep.elapsed_ms << " ms\n";
  if (rep.gpu.texture_cache_resident_bytes > 0U || rep.gpu.texture_cache_lru_evictions > 0U ||
      rep.gpu.edram_private_resident_bytes > 0U || rep.gpu.edram_surface_evictions > 0U ||
      rep.gpu.shader_archive_loaded || rep.gpu.draws_executed > 0U) {
    const double tex_mib =
        static_cast<double>(rep.gpu.texture_cache_resident_bytes) / (1024.0 * 1024.0);
    const double edram_mib =
        static_cast<double>(rep.gpu.edram_private_resident_bytes) / (1024.0 * 1024.0);
    const std::string_view archive_state = rep.gpu.archive_state.empty()
                                               ? xello::runtime::ClassifyShaderArchiveState(rep.gpu)
                                               : std::string_view(rep.gpu.archive_state);
    std::cout << "      GpuLru:  tex=" << std::fixed << std::setprecision(1) << tex_mib
              << " MiB (entries=" << rep.gpu.texture_cache_entries
              << ", evict=" << rep.gpu.texture_cache_lru_evictions << ")"
              << " | edram=" << edram_mib << " MiB (evict=" << rep.gpu.edram_surface_evictions
              << ")"
              << " | archive=" << archive_state << " (hits=" << rep.gpu.shader_archive_binary_hits
              << ", pso_hitches=" << rep.gpu.pipeline_hitches_gt_100ms << ")\n";
  }
  {
    std::size_t ref_frames = 0U;
    double min_struct_ssim = 1.0;
    double max_hist_dist = 0.0;
    for (const auto& f : rep.frames) {
      if (f.metrics.has_golden_comparison) {
        ++ref_frames;
        min_struct_ssim = std::min(min_struct_ssim, f.metrics.ref_structural_ssim);
        max_hist_dist = std::max(max_hist_dist, f.metrics.ref_color_hist_distance);
      }
    }
    if (ref_frames > 0U) {
      std::cout << "      RefCmp:  frames=" << ref_frames << " | min_struct_ssim=" << std::fixed
                << std::setprecision(4) << min_struct_ssim << " | max_color_hist=" << max_hist_dist
                << "\n";
    }
  }
  std::cout << "      Issues:  errors=" << rep.error_count << " warnings=" << rep.warning_count
            << " info=" << rep.info_count << " | Stop=" << rep.boot.stop_reason << "\n"
            << "      Diag:    tier="
            << xello::runtime::ToString(rep.diagnostics.compatibility_tier)
            << " | HLE=" << rep.diagnostics.hle_calls_total
            << " (unimpl_hits=" << rep.diagnostics.unimplemented_ordinals_hit << ")"
            << " | active_threads=" << rep.diagnostics.active_thread_count
            << " | timeline=" << rep.diagnostics.swap_timeline.size() << " pts";
  if (rep.diagnostics.disc_swap_generation > 0U) {
    std::cout << " | disc_swap_gen=" << rep.diagnostics.disc_swap_generation;
  }
  if (rep.diagnostics.stalled) {
    std::cout << " | STALLED@swap=" << rep.diagnostics.stall_swap << " (since " << std::fixed
              << std::setprecision(1) << rep.diagnostics.stall_since_ms << " ms)";
  }
  std::cout << "\n";
  std::cout << "      Audio:   backend="
            << (rep.audio_backend_name.empty() ? "unspecified" : rep.audio_backend_name)
            << " | underruns=" << rep.telemetry.audio_underruns
            << " | frames_sub=" << std::max(rep.telemetry.audio_frames, rep.boot.audio_frames)
            << " | xma_active=" << rep.telemetry.xma_contexts_active
            << " (muted=" << rep.telemetry.xma_muted_contexts << ")\n";
  if (rep.playable_rubric.has_value()) {
    std::cout << "      Rubric:  " << rep.playable_rubric->summary << "\n";
  }
  if (!rep.report_json_path.empty()) {
    std::cout << "      Report:  " << rep.report_json_path << "\n";
  }
  if (!rep.gputrace_path.empty()) {
    std::cout << "      Trace:   " << rep.gputrace_path << "\n";
  }
  if (rep.ab_tier_comparison.has_value() && rep.ab_tier_comparison->enabled) {
    std::cout << "      " << rep.ab_tier_comparison->summary_line << "\n";
  }
  const std::size_t shown = std::min<std::size_t>(rep.issues.size(), 5U);
  for (std::size_t i = 0U; i < shown; ++i) {
    const auto& iss = rep.issues[i];
    std::cout << "      - [" << xello::runtime::ToString(iss.severity) << "/"
              << xello::runtime::ToString(iss.category) << "] " << iss.diagnosis << " ("
              << iss.suggested_subsystem << ")\n";
  }
}

}  // namespace

int RunPlaytestStage(const PlaytestCliOptions& options) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kRuntime, "cli_playtest_stage");

  if (!options.title_path.has_value() && !options.games_dir.has_value() &&
      !options.system_update_dir.has_value()) {
    std::cerr << "playtest: specify --title=<path>, --games-dir=<dir>, or "
                 "--system-update-dir=<dir>\n";
    return 1;
  }

  xello::runtime::PlaytestScript script = xello::runtime::PlaytestScript::CreateDefaultMenuProbe();
  if (options.script_path.has_value()) {
    const auto loaded = xello::runtime::PlaytestScript::LoadFromFile(*options.script_path);
    if (!loaded.ok || !loaded.script) {
      std::cerr << "playtest: failed to load script '" << options.script_path->string()
                << "': " << loaded.error_message << "\n";
      return 1;
    }
    script = *loaded.script;
  } else if (!options.swap_checkpoints.empty()) {
    script = xello::runtime::PlaytestScript::CreateSwapCheckpointProbe(options.swap_checkpoints);
  }

  const std::uint32_t effective_max_ms =
      options.max_ms_explicit ? options.max_ms : std::max(options.max_ms, script.default_max_ms);

  std::optional<xello::runtime::ReferenceSpec> ref_spec;
  if (options.ref_spec_path.has_value()) {
    const auto loaded_ref = xello::runtime::LoadReferenceSpecFromFile(*options.ref_spec_path);
    if (!loaded_ref.ok) {
      std::cerr << "playtest: failed to load reference spec '" << options.ref_spec_path->string()
                << "': " << loaded_ref.error_message << "\n";
      return 1;
    }
    ref_spec = loaded_ref.spec;
  }

  xello::runtime::EmulatorConfig emu_cfg = options.base_emu_config;
  emu_cfg.enable_vblank_thread = true;

  if (EqualsIgnoreCaseAscii(options.audio_backend, "null")) {
    emu_cfg.audio_backend = xello::runtime::AudioBackendKind::kNull;
  } else if (EqualsIgnoreCaseAscii(options.audio_backend, "auhal")) {
    emu_cfg.audio_backend = xello::runtime::AudioBackendKind::kAuhal;
  } else {
    std::cerr << "playtest: invalid --audio backend '" << options.audio_backend
              << "' (supported: auhal, null)\n";
    return 1;
  }

  if (EqualsIgnoreCaseAscii(options.gpu_backend, "null")) {
    emu_cfg.gpu_backend = xello::runtime::GpuBackendKind::kNull;
  } else if (EqualsIgnoreCaseAscii(options.gpu_backend, "metal4") ||
             EqualsIgnoreCaseAscii(options.gpu_backend, "metal")) {
    const auto caps = xello::gpu::metal4::ProbeMetal4Capabilities();
    if (caps.MeetsMinimumFloor()) {
      emu_cfg.gpu_backend = xello::runtime::GpuBackendKind::kMetal4;
    } else if (options.gpu_backend_explicit) {
      std::cerr << "playtest: live Apple9 + Metal 4.1 GPU device is unavailable ("
                << (caps.has_device
                        ? ("device '" + caps.device_name + "' lacks Apple9/Metal4 support")
                        : "MTLCreateSystemDefaultDevice() returned nil / sandbox-blocked")
                << "). Re-run outside the terminal sandbox for live Metal 4.1 rendering, or pass "
                   "--playtest-gpu=null for headless CPU-only execution.\n";
      return 1;
    } else {
      std::cout << "[playtest] Metal 4.1 GPU unavailable in current environment; falling back to "
                   "null graphics backend (pass --playtest-gpu=metal4 to enforce live GPU).\n";
      emu_cfg.gpu_backend = xello::runtime::GpuBackendKind::kNull;
    }
  } else {
    std::cerr << "playtest: invalid --playtest-gpu backend '" << options.gpu_backend
              << "' (supported: metal4, null)\n";
    return 1;
  }

  std::vector<fs::path> targets;
  std::optional<fs::path> discovered_dlc_dir;
  std::error_code ec;

  if (options.title_path.has_value()) {
    if (!fs::exists(*options.title_path, ec)) {
      std::cerr << "playtest: title path not found: " << options.title_path->string() << "\n";
      return 1;
    }
    targets.push_back(*options.title_path);
  } else if (options.games_dir.has_value()) {
    if (!fs::is_directory(*options.games_dir, ec)) {
      std::cerr << "playtest: games directory not found: " << options.games_dir->string() << "\n";
      return 1;
    }
    std::vector<fs::path> candidates;
    for (const auto& entry : fs::directory_iterator(*options.games_dir, ec)) {
      if (ec) {
        break;
      }
      const fs::path& p = entry.path();
      const std::string fname = p.filename().string();
      if (!fname.empty() && fname[0] == '.') {
        continue;
      }
      if (entry.is_regular_file(ec)) {
        if (xello::vfs::DetectPackageFormat(p) != xello::vfs::PackageFormat::kUnknown) {
          candidates.push_back(p);
        }
      } else if (entry.is_directory(ec)) {
        if (EqualsIgnoreCaseAscii(fname, "dlc")) {
          discovered_dlc_dir = p;
        } else if (IsSupportedGameDirectory(p)) {
          candidates.push_back(p);
        }
      }
    }
    std::ranges::sort(candidates, [](const fs::path& a, const fs::path& b) {
      return a.filename().string() < b.filename().string();
    });
    if (candidates.empty()) {
      std::cout << "[playtest] No supported titles discovered in '" << options.games_dir->string()
                << "'.\n";
      return 0;
    }
    if (options.full_mode) {
      targets = std::move(candidates);
    } else {
      for (const fs::path& p : candidates) {
        const std::string lower = ToLowerAscii(p.filename().string());
        if (lower.find("halo 4") != std::string::npos &&
            lower.find("disc 1") != std::string::npos) {
          targets.push_back(p);
          break;
        }
      }
      if (targets.empty()) {
        targets.push_back(candidates.front());
      }
    }
  } else if (options.system_update_dir.has_value()) {
    const fs::path dash = *options.system_update_dir / "dash.xex";
    if (!fs::is_regular_file(dash, ec)) {
      std::cerr << "playtest: dash.xex not found in " << options.system_update_dir->string()
                << "\n";
      return 1;
    }
    targets.push_back(dash);
  }

  if (emu_cfg.dlc_dir.empty() && discovered_dlc_dir.has_value()) {
    emu_cfg.dlc_dir = *discovered_dlc_dir;
  }

  const bool apu_muted =
      xello::base::CVarRegistry::Instance().Get<bool>("apu.mute").value_or(false);
  std::cout << "Xello Phase 9 Deterministic Playtest & Visual/Perf Harness (stage=playtest, "
               "script="
            << script.name << ", titles=" << targets.size() << ", gpu="
            << ((emu_cfg.gpu_backend == xello::runtime::GpuBackendKind::kMetal4) ? "metal4"
                                                                                 : "null")
            << ", audio="
            << ((emu_cfg.audio_backend == xello::runtime::AudioBackendKind::kAuhal) ? "auhal"
                                                                                    : "null")
            << (apu_muted ? " [muted]" : "") << ", max_ms=" << effective_max_ms
            << (options.ab_tier_a ? ", ab_tier_a=1" : "") << ")\n";

  std::vector<xello::runtime::PlaytestReport> reports;
  reports.reserve(targets.size());
  bool any_failure = false;

  const bool single_explicit_dir =
      (targets.size() == 1U) && options.output_dir_explicit && options.title_path.has_value();

  const bool enforce_15min_soak =
      EqualsIgnoreCaseAscii(script.name, "playable_soak") || (script.default_max_ms >= 900000U);

  for (const fs::path& target : targets) {
    xello::runtime::PlaytestRunConfig run_cfg{};
    run_cfg.max_ms = effective_max_ms;
    run_cfg.min_soak_duration_ms = enforce_15min_soak ? 900000.0 : 0.0;
    run_cfg.capture_gputrace_on_error = options.capture_gputrace_on_error;
    run_cfg.require_live_metal4 = (emu_cfg.gpu_backend == xello::runtime::GpuBackendKind::kMetal4);
    if (options.golden_dir.has_value()) {
      run_cfg.golden_dir = *options.golden_dir;
    }
    if (options.disc2_path.has_value()) {
      run_cfg.disc2_path = *options.disc2_path;
    }
    if (ref_spec.has_value()) {
      run_cfg.reference_spec = *ref_spec;
    } else {
      const std::uint32_t probed_tid = ProbePackageTitleId(target);
      if (probed_tid != 0U) {
        if (auto auto_spec =
                xello::runtime::PlaytestHarness::AutoDiscoverReferenceSpecForTitle(probed_tid);
            auto_spec.has_value()) {
          std::cout << "  [ref-spec] Auto-discovered " << auto_spec->source_path.filename().string()
                    << " for " << target.filename().string() << " ("
                    << xello::runtime::TitleProfile::FormatTitleId(probed_tid) << ")\n";
          run_cfg.reference_spec = std::move(*auto_spec);
        }
      }
    }
    run_cfg.output_dir = single_explicit_dir
                             ? options.output_dir
                             : (options.output_dir / SanitizeDirToken(target.stem().string()));

    xello::runtime::PlaytestReport rep =
        options.ab_tier_a
            ? xello::runtime::PlaytestHarness::RunTitleAbTierA(target, emu_cfg, script, run_cfg)
            : xello::runtime::PlaytestHarness::RunTitle(target, emu_cfg, script, run_cfg);

    // Fallback reference-spec discovery if Title ID only became known at boot/relaunch time.
    if (!run_cfg.reference_spec.has_value() && rep.title_id != 0U) {
      if (auto late_spec =
              xello::runtime::PlaytestHarness::AutoDiscoverReferenceSpecForTitle(rep.title_id);
          late_spec.has_value()) {
        if (rep.title_name.empty()) {
          rep.title_name = late_spec->title_name;
        }
        rep.reference_spec_active = true;
        xello::runtime::PlayableRubricConfig rubric_cfg =
            xello::runtime::PlayableRubricConfig::FromReferenceSpec(*late_spec,
                                                                    run_cfg.min_soak_duration_ms);
        rubric_cfg.allow_missing_reference_baselines = run_cfg.allow_missing_reference_baselines;
        rep.playable_rubric =
            xello::runtime::PlaytestHarness::EvaluatePlayableRubric(rep, rubric_cfg);
        if (!rep.report_json_path.empty()) {
          (void)xello::runtime::PlaytestHarness::WriteReportJson(rep, rep.report_json_path);
        }
      }
    }

    if (run_cfg.require_live_metal4 && (rep.boot.stop_reason == "metal4_gpu_unavailable" ||
                                        !EqualsIgnoreCaseAscii(rep.gpu.backend_name, "metal4"))) {
      std::cerr << "playtest: Metal4GraphicsSystem failed to initialize for '"
                << target.filename().string()
                << "' (live Apple9 + Metal 4.1 GPU device unavailable or sandbox-blocked).\n";
      any_failure = true;
    }
    PrintPlaytestSummary(target.filename().string(), rep);

    // Rotation-persistent Playable certification receipt ([P1-QA-02]): preserve auditable proof
    // across <= 12-game local SSD rotations.
    if (rep.playable_rubric.has_value() && rep.playable_rubric->playable && rep.title_id != 0U) {
      fs::path receipt_path;
      const std::string title_hint =
          !rep.title_name.empty() ? rep.title_name : target.stem().string();
      if (xello::runtime::PlaytestHarness::WriteCertificationReceipt(
              rep, options.certifications_dir, &receipt_path, title_hint)) {
        std::cout << "      Cert:    " << receipt_path.string() << " (PLAYABLE certified)\n";
      }
    }

    if (!rep.passed) {
      any_failure = true;
    }
    reports.push_back(std::move(rep));
  }

  if (reports.size() == 1U) {
    if (options.report_json.has_value()) {
      if (!xello::runtime::PlaytestHarness::WriteReportJson(reports.front(),
                                                            *options.report_json)) {
        std::cerr << "playtest: failed to write JSON report: " << options.report_json->string()
                  << "\n";
        return 1;
      }
    }
  } else {
    std::ostringstream os;
    os << "{\n"
       << "  \"stage\": \"playtest\",\n"
       << R"(  "script_name": ")" << JsonEscape(script.name) << "\",\n"
       << R"(  "mode": ")" << (options.full_mode ? "full" : "smoke") << "\",\n"
       << R"(  "ab_tier_a": )" << (options.ab_tier_a ? "true" : "false") << ",\n"
       << R"(  "title_count": )" << reports.size() << ",\n"
       << R"(  "passed": )" << (!any_failure ? "true" : "false") << ",\n"
       << "  \"titles\": [\n";
    for (std::size_t i = 0U; i < reports.size(); ++i) {
      const auto& r = reports[i];
      os << "    {\n"
         << R"(      "title_path": ")" << JsonEscape(r.title_path) << "\",\n"
         << R"(      "title_id": ")" << xello::runtime::TitleProfile::FormatTitleId(r.title_id)
         << "\",\n"
         << R"(      "passed": )" << (r.passed ? "true" : "false") << ",\n"
         << R"(      "audio_backend": ")" << JsonEscape(r.audio_backend_name) << "\",\n"
         << R"(      "playable_rubric_passed": )"
         << ((r.playable_rubric.has_value() && r.playable_rubric->playable) ? "true" : "false")
         << ",\n"
         << R"(      "reference_baselines_missing": )"
         << ((r.playable_rubric.has_value() && r.playable_rubric->reference_baselines_missing)
                 ? "true"
                 : "false")
         << ",\n"
         << R"(      "terminated_by_max_ms_cap": )"
         << (r.terminated_by_max_ms_cap ? "true" : "false") << ",\n"
         << R"(      "compatibility_tier": ")"
         << xello::runtime::ToString(r.diagnostics.compatibility_tier) << "\",\n"
         << R"(      "stalled": )" << (r.diagnostics.stalled ? "true" : "false") << ",\n"
         << R"(      "stall_swap": )" << r.diagnostics.stall_swap << ",\n"
         << R"(      "errors": )" << r.error_count << ",\n"
         << R"(      "warnings": )" << r.warning_count << ",\n"
         << R"(      "swaps": )" << r.boot.swaps << ",\n"
         << R"(      "frames_captured": )" << r.frames.size() << ",\n"
         << R"(      "rss_start_mib": )" << std::fixed << std::setprecision(2)
         << r.perf.rss_start_mib << ",\n"
         << R"(      "rss_end_mib": )" << r.perf.rss_end_mib << ",\n"
         << R"(      "peak_rss_mib": )" << r.perf.peak_rss_mib << ",\n"
         << R"(      "rss_slope_mib_per_min": )" << std::setprecision(4)
         << r.perf.rss_slope_mib_per_min << ",\n"
         << R"(      "cold_boot_hitches_gt_100ms": )" << r.perf.cold_boot_hitches_gt_100ms << ",\n"
         << R"(      "steady_state_hitches_gt_100ms": )" << r.perf.steady_state_hitches_gt_100ms
         << ",\n"
         << R"(      "archive_state": ")"
         << JsonEscape(r.gpu.archive_state.empty()
                           ? xello::runtime::ClassifyShaderArchiveState(r.gpu)
                           : std::string_view(r.gpu.archive_state))
         << "\",\n"
         << R"(      "report_json": ")" << JsonEscape(r.report_json_path) << "\"";
      if (r.ab_tier_comparison.has_value() && r.ab_tier_comparison->enabled) {
        const auto& ab = *r.ab_tier_comparison;
        os << ",\n"
           << "      \"ab_tier_comparison\": {\n"
           << R"(        "all_frames_match": )" << (ab.all_frames_match ? "true" : "false") << ",\n"
           << R"(        "compared_frames": )" << ab.compared_frames << ",\n"
           << R"(        "divergent_frames": )" << ab.divergent_frames << ",\n"
           << R"(        "min_ssim": )" << std::fixed << std::setprecision(5) << ab.min_ssim
           << ",\n"
           << R"(        "mean_abs_diff": )" << std::setprecision(3) << ab.mean_abs_diff << ",\n"
           << R"(        "max_abs_diff": )" << static_cast<std::uint32_t>(ab.max_abs_diff) << ",\n"
           << R"(        "white_or_black_divergence": )"
           << (ab.white_or_black_divergence ? "true" : "false") << ",\n"
           << R"(        "suspected_locus": ")" << JsonEscape(ab.suspected_locus) << "\",\n"
           << R"(        "summary_line": ")" << JsonEscape(ab.summary_line) << "\"\n"
           << "      }";
      }
      os << "\n    }" << ((i + 1U < reports.size()) ? "," : "") << "\n";
    }
    os << "  ]\n"
       << "}\n";

    const std::string agg_json = os.str();
    (void)WriteTextFile(options.output_dir / "playtest_summary.json", agg_json);
    if (options.report_json.has_value()) {
      if (!WriteTextFile(*options.report_json, agg_json)) {
        std::cerr << "playtest: failed to write summary JSON report: "
                  << options.report_json->string() << "\n";
        return 1;
      }
    }
  }

  return any_failure ? 1 : 0;
}

int RunVerifyGoldenStage(const HwGoldenCliOptions& options) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kRuntime, "cli_verify_golden");

  fs::path resolved_fixtures = fs::path("tests") / "hw_fixtures";
  if (options.fixtures_dir.has_value()) {
    resolved_fixtures = *options.fixtures_dir;
  } else {
    std::error_code ec;
    if (!fs::is_directory(resolved_fixtures, ec)) {
      fs::path probe = fs::current_path(ec);
      for (int depth = 0; depth < 5 && !probe.empty(); ++depth) {
        const fs::path cand = probe / "tests" / "hw_fixtures";
        if (fs::is_directory(cand, ec)) {
          resolved_fixtures = cand;
          break;
        }
        const fs::path parent = probe.parent_path();
        if (parent == probe) {
          break;
        }
        probe = parent;
      }
    }
    if (!fs::is_directory(resolved_fixtures, ec)) {
      std::uint32_t exe_len = 0U;
      (void)_NSGetExecutablePath(nullptr, &exe_len);
      if (exe_len > 0U) {
        std::string exe_buf(exe_len, '\0');
        if (_NSGetExecutablePath(exe_buf.data(), &exe_len) == 0) {
          fs::path probe = fs::path(exe_buf.c_str()).parent_path();
          for (int depth = 0; depth < 6 && !probe.empty(); ++depth) {
            const fs::path cand = probe / "tests" / "hw_fixtures";
            if (fs::is_directory(cand, ec)) {
              resolved_fixtures = cand;
              break;
            }
            const fs::path parent = probe.parent_path();
            if (parent == probe) {
              break;
            }
            probe = parent;
          }
        }
      }
    }
  }

  xello::runtime::HwGoldenVerifyOptions verify_opts{};
  verify_opts.fixtures_dir = std::move(resolved_fixtures);
  verify_opts.suite_filter = options.suite_name;
  verify_opts.try_live_metal4 = options.try_live_metal4;
  verify_opts.require_live_metal4 = options.require_live_metal4;

  const auto summary = xello::runtime::HwGoldenVerifier::Verify(verify_opts);
  const std::string json_text = xello::runtime::HwGoldenVerifier::SerializeJsonReport(summary);

  if (options.report_json.has_value()) {
    if (!WriteTextFile(*options.report_json, json_text)) {
      std::cerr << "verify-golden: failed to write JSON report: " << options.report_json->string()
                << "\n";
      return 1;
    }
  }

  if (options.json_output) {
    std::cout << json_text;
  } else {
    std::cout << xello::runtime::HwGoldenVerifier::FormatTableReport(summary);
  }

  return summary.passed ? 0 : 1;
}

}  // namespace xello::cli
