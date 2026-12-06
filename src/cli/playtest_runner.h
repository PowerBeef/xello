// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/runtime/emulator.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace xello::cli {

struct PlaytestCliOptions {
  std::optional<std::filesystem::path> title_path;
  std::optional<std::filesystem::path> games_dir;
  std::optional<std::filesystem::path> system_update_dir;
  std::optional<std::filesystem::path> script_path;
  std::vector<std::uint32_t> swap_checkpoints;
  std::optional<std::filesystem::path> ref_spec_path;
  std::filesystem::path output_dir = std::filesystem::path(".local-baselines") / "playtest";
  bool output_dir_explicit = false;
  std::optional<std::filesystem::path> golden_dir;
  std::optional<std::filesystem::path> disc2_path;
  std::optional<std::filesystem::path> report_json;
  std::uint32_t max_ms = 8000U;
  bool max_ms_explicit = false;
  bool full_mode = false;
  bool capture_gputrace_on_error = false;
  bool ab_tier_a = false;
  std::string gpu_backend = "metal4";
  bool gpu_backend_explicit = false;
  std::string audio_backend = "auhal";
  bool audio_backend_explicit = false;
  std::filesystem::path certifications_dir =
      std::filesystem::path(".local-baselines") / "certifications";
  xello::runtime::EmulatorConfig base_emu_config{};
};

struct HwGoldenCliOptions {
  std::optional<std::filesystem::path> fixtures_dir;
  std::string suite_name;
  bool json_output = false;
  bool try_live_metal4 = false;
  bool require_live_metal4 = false;
  std::optional<std::filesystem::path> report_json;
};

[[nodiscard]] int RunPlaytestStage(const PlaytestCliOptions& options);
[[nodiscard]] int RunVerifyGoldenStage(const HwGoldenCliOptions& options);

}  // namespace xello::cli
