// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/base/cvar.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace xello::runtime {

struct TitleProfileLoadResult;

// Declarative per-Title-ID TOML compatibility profile (profiles/<TITLE_ID_HEX>.toml).
// Parses title metadata and [cvars] overrides and applies them to base::CVarRegistry at
// CVarSource::kProfileToml precedence (above Global TOML/Defaults, below Env/CLI/Runtime).
struct TitleProfile {
  std::string title_name;
  std::uint32_t title_id = 0U;
  std::string notes;
  std::filesystem::path source_path;
  std::vector<std::pair<std::string, xello::base::CVarValue>> cvars;

  [[nodiscard]] static std::string FormatTitleId(std::uint32_t title_id);
  [[nodiscard]] static std::optional<std::uint32_t> ParseTitleId(std::string_view text) noexcept;

  [[nodiscard]] static TitleProfileLoadResult ParseFromString(std::string_view toml_text);
  [[nodiscard]] static TitleProfileLoadResult LoadFromFile(const std::filesystem::path& path);
  [[nodiscard]] static TitleProfileLoadResult LoadForTitle(
      const std::filesystem::path& profiles_dir, std::uint32_t title_id);

  xello::base::TomlLoadResult ApplyTo(xello::base::CVarRegistry& registry) const;
  [[nodiscard]] const xello::base::CVarValue* FindCVar(std::string_view full_name) const noexcept;
};

struct TitleProfileLoadResult {
  bool ok = false;
  TitleProfile profile;
  std::string error_message;
};

// ============================================================================
// P1-7: Apple Silicon Capability-Tier Classification & Auto-Presets
// ============================================================================

enum class AppleSiliconTier : std::uint8_t {
  kUnsupported = 0U,
  kM3_Apple9 = 1U,       // Apple M3 family (MTLGPUFamilyApple9 + Metal 4.1 baseline)
  kM4_Apple9Rpres = 2U,  // Apple M4 family (Apple9 + FEAT_RPRES 12-bit FRECPE/FRSQRTE + FEAT_CSSC)
  kM5_Apple10 = 3U,      // Apple M5 family (MTLGPUFamilyApple10 + Neural Accelerators)
  kM6_Apple11 = 4U,      // Apple M6 family (MTLGPUFamilyApple11 + 3-tier 2S+P+E topology)
};

[[nodiscard]] constexpr std::string_view ToString(AppleSiliconTier tier) noexcept {
  switch (tier) {
    case AppleSiliconTier::kM3_Apple9:
      return "m3_apple9";
    case AppleSiliconTier::kM4_Apple9Rpres:
      return "m4_apple9_rpres";
    case AppleSiliconTier::kM5_Apple10:
      return "m5_apple10";
    case AppleSiliconTier::kM6_Apple11:
      return "m6_apple11";
    case AppleSiliconTier::kUnsupported:
      break;
  }
  return "unsupported";
}

// Pure hardware capability input for deterministic SoC tier preset calculation.
struct HostCapabilityProbe {
  bool has_metal4_gpu = false;
  bool supports_apple9 = false;
  bool supports_apple10 = false;
  bool supports_apple11 = false;
  bool supports_metal4 = false;
  bool supports_metalfx4 = false;
  bool feat_rpres = false;
  bool feat_afp = false;
  bool feat_cssc = false;
  std::uint32_t total_physical_cpus = 0U;
  std::uint32_t super_cores = 0U;
  std::uint32_t performance_cores = 0U;
  std::uint32_t efficiency_cores = 0U;
  std::uint64_t unified_memory_bytes = 0ULL;

  [[nodiscard]] static HostCapabilityProbe DetectLiveHost();
};

struct HostTierDefaults {
  AppleSiliconTier tier = AppleSiliconTier::kUnsupported;
  std::string edram_mode = "auto";
  bool hdr_edr = true;
  bool frame_interpolation = false;
  bool neural_optical_flow = false;
  std::string upscaler = "spatial";
  bool aot_enabled = true;
  std::int64_t target_fps = 120;
  std::uint32_t background_aot_threads = 2U;
  std::uint32_t mtl4_compiler_threads = 2U;
  std::uint64_t aot_hot_threshold = 64ULL;
  // Scaled by host unified_memory_bytes (<16 GiB: 768, 16..23 GiB: 1536, 24..31 GiB: 2048,
  // >=32 GiB: 3072 MiB) so 16 GiB Apple Silicon Macs sustain <= 3.5 GiB total process RSS.
  std::uint64_t texture_cache_budget_mib = 1536ULL;
  bool enable_rpres_12bit_recip = false;
  bool supports_neural_accelerators = false;
  bool edram_mode_overridden = false;
  bool hdr_edr_overridden = false;
  bool frame_interpolation_overridden = false;
  bool neural_optical_flow_overridden = false;
  bool upscaler_overridden = false;
  bool aot_enabled_overridden = false;
  bool target_fps_overridden = false;
  bool aot_hot_threshold_overridden = false;
  bool background_aot_threads_overridden = false;
  bool mtl4_compiler_threads_overridden = false;
  bool texture_cache_budget_mib_overridden = false;
  bool enable_rpres_12bit_recip_overridden = false;
};

[[nodiscard]] AppleSiliconTier ClassifyAppleSiliconTier(const HostCapabilityProbe& probe) noexcept;

// Computes optimal non-overridden defaults across M3 (Apple9), M4 (Apple9+FEAT_RPRES), and
// M5/M6 (Apple10/Apple11) + core counts + unified memory size while honoring any explicit
// CVar/TOML/Profile/Env/CLI overrides when `registry` and/or `profile` are supplied.
[[nodiscard]] HostTierDefaults RecommendHostTierDefaults(
    const HostCapabilityProbe& probe, const xello::base::CVarRegistry* registry = nullptr,
    const TitleProfile* profile = nullptr);

[[nodiscard]] HostTierDefaults RecommendHostTierDefaults(
    const xello::base::CVarRegistry* registry = nullptr, const TitleProfile* profile = nullptr);

// Applies recommended tier defaults to registered CVars strictly at CVarSource::kDefault so
// explicit Global TOML, Profile TOML, Env, CLI, and Runtime overrides are never clobbered.
// Returns the number of CVar entries updated.
std::size_t ApplyHostTierDefaults(xello::base::CVarRegistry& registry,
                                  const HostTierDefaults& defaults);

// Loads factory default TOML (e.g. config/default.config.toml) strictly at CVarSource::kDefault
// without elevating untouched keys to kGlobalToml, so ApplyHostTierDefaults() still applies to
// unedited keys while explicit user configs (kGlobalToml+), profiles, Env, and CLI always win.
xello::base::TomlLoadResult LoadFactoryDefaultsToml(xello::base::CVarRegistry& registry,
                                                    const std::filesystem::path& path);

}  // namespace xello::runtime
