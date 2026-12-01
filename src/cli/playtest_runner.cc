// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "playtest_runner.h"

#include "xmetal/base/logging.h"
#include "xmetal/base/profiling.h"
#include "xmetal/gpu/metal4/metal4_context.h"
#include "xmetal/runtime/playtest_harness.h"
#include "xmetal/runtime/title_profile.h"
#include "xmetal/vfs/virtual_file_system.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <ranges>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace xmetal::cli {

namespace {

namespace fs = std::filesystem;

[[nodiscard]] std::string ToLowerAscii(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  for (const unsigned char ch : input) {
    out.push_back(static_cast<char>(std::tolower(ch)));
  }
  return out;
}

[[nodiscard]] bool EqualsIgnoreCaseAscii(std::string_view lhs, std::string_view rhs) noexcept {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (std::size_t i = 0U; i < lhs.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(lhs[i])) !=
        std::tolower(static_cast<unsigned char>(rhs[i]))) {
      return false;
    }
  }
  return true;
}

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

[[nodiscard]] std::string JsonEscape(std::string_view text) {
  std::string out;
  out.reserve(text.size() + 8U);
  for (const unsigned char ch : text) {
    switch (ch) {
      case '\"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        out.push_back(static_cast<char>(ch));
        break;
    }
  }
  return out;
}

[[nodiscard]] bool IsSupportedGameDirectory(const fs::path& dir) {
  std::error_code ec;
  const std::string name_lower = ToLowerAscii(dir.filename().string());
  if (name_lower.ends_with(".data")) {
    return false;
  }
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (ec) {
      break;
    }
    if (entry.is_regular_file(ec)) {
      const std::string fname = ToLowerAscii(entry.path().filename().string());
      if (fname == "default.xex" || fname.ends_with(".xex")) {
        return true;
      }
    }
  }
  return false;
}

[[nodiscard]] bool WriteTextFile(const fs::path& path, const std::string& content) {
  std::error_code ec;
  if (path.has_parent_path()) {
    fs::create_directories(path.parent_path(), ec);
    if (ec) {
      return false;
    }
  }
  std::ofstream out(path, std::ios::out | std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    return false;
  }
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
  return out.good();
}

void PrintPlaytestSummary(std::string_view label, const xmetal::runtime::PlaytestReport& rep) {
  std::cout << "  [" << (rep.passed ? "PASS" : "FAIL") << "] " << label << " ("
            << xmetal::runtime::TitleProfile::FormatTitleId(rep.title_id) << " / "
            << xmetal::runtime::TitleProfile::FormatTitleId(rep.media_id) << ")\n"
            << "      Script:  " << rep.script_name << " | Steps=" << rep.steps.size()
            << " | Frames=" << rep.frames.size() << " | Swaps=" << rep.boot.swaps
            << " | GPU=" << rep.gpu.backend_name << " (draws=" << rep.gpu.draws_executed
            << ", TierA=" << rep.gpu.tier_a_passes << ", TierB=" << rep.gpu.tier_b_passes << ")\n"
            << "      Perf:    avg_fps=" << std::fixed << std::setprecision(1) << rep.perf.avg_fps
            << " | p50=" << std::setprecision(2) << rep.perf.p50_ms << "ms"
            << " p95=" << rep.perf.p95_ms << "ms p99=" << rep.perf.p99_ms << "ms"
            << " | hitches(>100ms)=" << rep.perf.hitches_gt_100ms
            << " | RSS=" << std::setprecision(1) << rep.perf.peak_rss_mib << " MiB"
            << " | Elapsed=" << rep.elapsed_ms << " ms\n"
            << "      Issues:  errors=" << rep.error_count << " warnings=" << rep.warning_count
            << " info=" << rep.info_count << " | Stop=" << rep.boot.stop_reason << "\n";
  if (!rep.report_json_path.empty()) {
    std::cout << "      Report:  " << rep.report_json_path << "\n";
  }
  if (!rep.gputrace_path.empty()) {
    std::cout << "      Trace:   " << rep.gputrace_path << "\n";
  }
  const std::size_t shown = std::min<std::size_t>(rep.issues.size(), 5U);
  for (std::size_t i = 0U; i < shown; ++i) {
    const auto& iss = rep.issues[i];
    std::cout << "      - [" << xmetal::runtime::ToString(iss.severity) << "/"
              << xmetal::runtime::ToString(iss.category) << "] " << iss.diagnosis << " ("
              << iss.suggested_subsystem << ")\n";
  }
}

}  // namespace

int RunPlaytestStage(const PlaytestCliOptions& options) {
  XMETAL_SIGNPOST_SCOPE(xmetal::base::LogCategory::kRuntime, "cli_playtest_stage");

  if (!options.title_path.has_value() && !options.games_dir.has_value() &&
      !options.system_update_dir.has_value()) {
    std::cerr << "playtest: specify --title=<path>, --games-dir=<dir>, or "
                 "--system-update-dir=<dir>\n";
    return 1;
  }

  xmetal::runtime::PlaytestScript script =
      xmetal::runtime::PlaytestScript::CreateDefaultMenuProbe();
  if (options.script_path.has_value()) {
    const auto loaded = xmetal::runtime::PlaytestScript::LoadFromFile(*options.script_path);
    if (!loaded.ok || !loaded.script) {
      std::cerr << "playtest: failed to load script '" << options.script_path->string()
                << "': " << loaded.error_message << "\n";
      return 1;
    }
    script = *loaded.script;
  }

  std::optional<xmetal::runtime::ReferenceSpec> ref_spec;
  if (options.ref_spec_path.has_value()) {
    const auto loaded_ref = xmetal::runtime::LoadReferenceSpecFromFile(*options.ref_spec_path);
    if (!loaded_ref.ok) {
      std::cerr << "playtest: failed to load reference spec '" << options.ref_spec_path->string()
                << "': " << loaded_ref.error_message << "\n";
      return 1;
    }
    ref_spec = loaded_ref.spec;
  }

  xmetal::runtime::EmulatorConfig emu_cfg = options.base_emu_config;
  emu_cfg.enable_vblank_thread = true;

  if (EqualsIgnoreCaseAscii(options.gpu_backend, "null")) {
    emu_cfg.gpu_backend = xmetal::runtime::GpuBackendKind::kNull;
  } else if (EqualsIgnoreCaseAscii(options.gpu_backend, "metal4") ||
             EqualsIgnoreCaseAscii(options.gpu_backend, "metal")) {
    const auto caps = xmetal::gpu::metal4::ProbeMetal4Capabilities();
    if (caps.has_device && caps.supports_apple9 && caps.supports_metal4) {
      emu_cfg.gpu_backend = xmetal::runtime::GpuBackendKind::kMetal4;
    } else {
      std::cout << "[playtest] Metal 4.1 GPU unavailable in current environment; falling back to "
                   "null graphics backend.\n";
      emu_cfg.gpu_backend = xmetal::runtime::GpuBackendKind::kNull;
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
        if (xmetal::vfs::DetectPackageFormat(p) != xmetal::vfs::PackageFormat::kUnknown) {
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

  std::cout << "X-Metal Phase 9 Deterministic Playtest & Visual/Perf Harness (stage=playtest, "
               "script="
            << script.name << ", titles=" << targets.size() << ", gpu="
            << ((emu_cfg.gpu_backend == xmetal::runtime::GpuBackendKind::kMetal4) ? "metal4"
                                                                                  : "null")
            << ", max_ms=" << options.max_ms << ")\n";

  std::vector<xmetal::runtime::PlaytestReport> reports;
  reports.reserve(targets.size());
  bool any_failure = false;

  const bool single_explicit_dir =
      (targets.size() == 1U) && options.output_dir_explicit && options.title_path.has_value();

  for (const fs::path& target : targets) {
    xmetal::runtime::PlaytestRunConfig run_cfg{};
    run_cfg.max_ms = options.max_ms;
    run_cfg.capture_gputrace_on_error = options.capture_gputrace_on_error;
    if (options.golden_dir.has_value()) {
      run_cfg.golden_dir = *options.golden_dir;
    }
    if (ref_spec.has_value()) {
      run_cfg.reference_spec = *ref_spec;
    }
    run_cfg.output_dir = single_explicit_dir
                             ? options.output_dir
                             : (options.output_dir / SanitizeDirToken(target.stem().string()));

    xmetal::runtime::PlaytestReport rep =
        xmetal::runtime::PlaytestHarness::RunTitle(target, emu_cfg, script, run_cfg);
    PrintPlaytestSummary(target.filename().string(), rep);
    if (!rep.passed) {
      any_failure = true;
    }
    reports.push_back(std::move(rep));
  }

  if (reports.size() == 1U) {
    if (options.report_json.has_value()) {
      if (!xmetal::runtime::PlaytestHarness::WriteReportJson(reports.front(),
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
       << R"(  "title_count": )" << reports.size() << ",\n"
       << R"(  "passed": )" << (!any_failure ? "true" : "false") << ",\n"
       << "  \"titles\": [\n";
    for (std::size_t i = 0U; i < reports.size(); ++i) {
      const auto& r = reports[i];
      os << "    {\n"
         << R"(      "title_path": ")" << JsonEscape(r.title_path) << "\",\n"
         << R"(      "title_id": ")" << xmetal::runtime::TitleProfile::FormatTitleId(r.title_id)
         << "\",\n"
         << R"(      "passed": )" << (r.passed ? "true" : "false") << ",\n"
         << R"(      "errors": )" << r.error_count << ",\n"
         << R"(      "warnings": )" << r.warning_count << ",\n"
         << R"(      "swaps": )" << r.boot.swaps << ",\n"
         << R"(      "frames_captured": )" << r.frames.size() << ",\n"
         << R"(      "report_json": ")" << JsonEscape(r.report_json_path) << "\"\n"
         << "    }" << ((i + 1U < reports.size()) ? "," : "") << "\n";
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

}  // namespace xmetal::cli
