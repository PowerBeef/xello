// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/base/cvar.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace xmetal::runtime {

struct TitleProfileLoadResult;

// Declarative per-Title-ID TOML compatibility profile (profiles/<TITLE_ID_HEX>.toml).
// Parses title metadata and [cvars] overrides and applies them to base::CVarRegistry at
// CVarSource::kProfileToml precedence (above Global TOML/Defaults, below Env/CLI/Runtime).
struct TitleProfile {
  std::string title_name;
  std::uint32_t title_id = 0U;
  std::string notes;
  std::filesystem::path source_path;
  std::vector<std::pair<std::string, xmetal::base::CVarValue>> cvars;

  [[nodiscard]] static std::string FormatTitleId(std::uint32_t title_id);
  [[nodiscard]] static std::optional<std::uint32_t> ParseTitleId(std::string_view text) noexcept;

  [[nodiscard]] static TitleProfileLoadResult ParseFromString(std::string_view toml_text);
  [[nodiscard]] static TitleProfileLoadResult LoadFromFile(const std::filesystem::path& path);
  [[nodiscard]] static TitleProfileLoadResult LoadForTitle(
      const std::filesystem::path& profiles_dir, std::uint32_t title_id);

  xmetal::base::TomlLoadResult ApplyTo(xmetal::base::CVarRegistry& registry) const;
  [[nodiscard]] const xmetal::base::CVarValue* FindCVar(std::string_view full_name) const noexcept;
};

struct TitleProfileLoadResult {
  bool ok = false;
  TitleProfile profile;
  std::string error_message;
};

}  // namespace xmetal::runtime
