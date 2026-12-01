// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/runtime/emulator.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace xello::cli {

struct PlaytestCliOptions {
  std::optional<std::filesystem::path> title_path;
  std::optional<std::filesystem::path> games_dir;
  std::optional<std::filesystem::path> system_update_dir;
  std::optional<std::filesystem::path> script_path;
  std::optional<std::filesystem::path> ref_spec_path;
  std::filesystem::path output_dir = std::filesystem::path(".local-baselines") / "playtest";
  bool output_dir_explicit = false;
  std::optional<std::filesystem::path> golden_dir;
  std::optional<std::filesystem::path> report_json;
  std::uint32_t max_ms = 8000U;
  bool full_mode = false;
  bool capture_gputrace_on_error = false;
  bool ab_tier_a = false;
  std::string gpu_backend = "metal4";
  bool gpu_backend_explicit = false;
  xello::runtime::EmulatorConfig base_emu_config{};
};

[[nodiscard]] int RunPlaytestStage(const PlaytestCliOptions& options);

}  // namespace xello::cli
