// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/runtime/title_profile.h"

#include "xello/base/host_telemetry.h"
#include "xello/base/threading.h"
#include "xello/cpu/a64/a64_cpu_features.h"
#include "xello/gpu/metal4/metal4_context.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <toml++/toml.hpp>
#include <type_traits>
#include <utility>

namespace xello::runtime {

namespace {

std::string NormalizeCVarKey(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());
  for (const unsigned char ch : raw) {
    if (ch == '-') {
      out.push_back('_');
    } else {
      out.push_back(static_cast<char>(std::tolower(ch)));
    }
  }
  return out;
}

std::string_view TrimAscii(std::string_view text) noexcept {
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())) != 0) {
    text.remove_prefix(1U);
  }
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())) != 0) {
    text.remove_suffix(1U);
  }
  return text;
}

std::string ToLowerAscii(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  for (const unsigned char ch : input) {
    out.push_back(static_cast<char>(std::tolower(ch)));
  }
  return out;
}

bool FlattenCVarTable(const toml::table& table, const std::string& prefix,
                      std::vector<std::pair<std::string, xello::base::CVarValue>>& out,
                      std::string& error_out) {
  for (const auto& [key, node] : table) {
    const std::string norm_key = NormalizeCVarKey(key.str());
    std::string full_key;
    if (prefix.empty()) {
      full_key = norm_key;
    } else {
      full_key.reserve(prefix.size() + 1U + norm_key.size());
      full_key.append(prefix);
      full_key.push_back('.');
      full_key.append(norm_key);
    }

    if (const auto* sub = node.as_table()) {
      if (!FlattenCVarTable(*sub, full_key, out, error_out)) {
        return false;
      }
    } else if (const auto* bval = node.as_boolean()) {
      out.emplace_back(std::move(full_key), xello::base::CVarValue{bval->get()});
    } else if (const auto* ival = node.as_integer()) {
      out.emplace_back(std::move(full_key),
                       xello::base::CVarValue{static_cast<std::int64_t>(ival->get())});
    } else if (const auto* fval = node.as_floating_point()) {
      out.emplace_back(std::move(full_key), xello::base::CVarValue{fval->get()});
    } else if (const auto* sval = node.as_string()) {
      out.emplace_back(std::move(full_key), xello::base::CVarValue{sval->get()});
    } else {
      error_out = "Unsupported TOML value type for profile CVar '" + full_key + "'";
      return false;
    }
  }
  return true;
}

bool EqualsNormalizedCVarKey(std::string_view normalized_key, std::string_view candidate) noexcept {
  if (normalized_key.size() != candidate.size()) {
    return false;
  }
  for (std::size_t i = 0U; i < normalized_key.size(); ++i) {
    const auto raw_ch = static_cast<unsigned char>(candidate[i]);
    const char norm_ch = (raw_ch == '-') ? '_' : static_cast<char>(std::tolower(raw_ch));
    if (normalized_key[i] != norm_ch) {
      return false;
    }
  }
  return true;
}

}  // namespace

std::string TitleProfile::FormatTitleId(std::uint32_t title_id) {
  std::array<char, 9> buf{};
  (void)std::snprintf(buf.data(), buf.size(), "%08X", title_id);
  return {buf.data(), 8U};
}

std::optional<std::uint32_t> TitleProfile::ParseTitleId(std::string_view text) noexcept {
  std::string_view digits = TrimAscii(text);
  if (digits.size() >= 2U && digits[0U] == '0' && (digits[1U] == 'x' || digits[1U] == 'X')) {
    digits.remove_prefix(2U);
  }
  if (digits.empty() || digits.size() > 8U) {
    return std::nullopt;
  }

  std::uint32_t parsed = 0U;
  const char* begin = digits.data();
  const char* end = digits.data() + digits.size();
  const auto [ptr, ec] = std::from_chars(begin, end, parsed, 16);
  if (ec != std::errc{} || ptr != end) {
    return std::nullopt;
  }
  return parsed;
}

TitleProfileLoadResult TitleProfile::ParseFromString(std::string_view toml_text) {
  TitleProfileLoadResult result{};
  toml::table root;
  try {
    root = toml::parse(toml_text);
  } catch (const toml::parse_error& err) {
    result.ok = false;
    result.error_message = std::string(err.description());
    return result;
  }

  if (const auto* name_node = root.get("title_name")) {
    const auto* sval = name_node->as_string();
    if (sval == nullptr) {
      result.error_message = "Profile field 'title_name' must be a string";
      return result;
    }
    result.profile.title_name = sval->get();
  }

  if (const auto* id_node = root.get("title_id")) {
    if (const auto* sval = id_node->as_string()) {
      const auto parsed = ParseTitleId(sval->get());
      if (!parsed.has_value()) {
        result.error_message = "Invalid hex 'title_id': " + sval->get();
        return result;
      }
      result.profile.title_id = *parsed;
    } else if (const auto* ival = id_node->as_integer()) {
      const std::int64_t raw = ival->get();
      if (raw < 0 || std::cmp_greater(raw, std::numeric_limits<std::uint32_t>::max())) {
        result.error_message = "Integer 'title_id' out of 32-bit unsigned range";
        return result;
      }
      result.profile.title_id = static_cast<std::uint32_t>(raw);
    } else {
      result.error_message = "Profile field 'title_id' must be a hex string or 32-bit integer";
      return result;
    }
  }

  if (const auto* notes_node = root.get("notes")) {
    const auto* sval = notes_node->as_string();
    if (sval == nullptr) {
      result.error_message = "Profile field 'notes' must be a string";
      return result;
    }
    result.profile.notes = sval->get();
  }

  if (const auto* cvars_node = root.get("cvars")) {
    const auto* cvars_table = cvars_node->as_table();
    if (cvars_table == nullptr) {
      result.error_message = "Profile field 'cvars' must be a TOML table";
      return result;
    }
    if (!FlattenCVarTable(*cvars_table, {}, result.profile.cvars, result.error_message)) {
      return result;
    }
    std::ranges::sort(result.profile.cvars,
                      [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
  }

  result.ok = true;
  return result;
}

TitleProfileLoadResult TitleProfile::LoadFromFile(const std::filesystem::path& path) {
  TitleProfileLoadResult result{};
  std::ifstream file(path, std::ios::in | std::ios::binary);
  if (!file.is_open()) {
    result.ok = false;
    result.error_message = "Failed to open title profile: " + path.string();
    return result;
  }

  std::ostringstream buffer;
  buffer << file.rdbuf();
  result = ParseFromString(buffer.str());
  result.profile.source_path = path;
  return result;
}

TitleProfileLoadResult TitleProfile::LoadForTitle(const std::filesystem::path& profiles_dir,
                                                  std::uint32_t title_id) {
  const std::string upper_hex = FormatTitleId(title_id);
  std::filesystem::path candidate = profiles_dir / (upper_hex + ".toml");
  std::error_code ec;
  if (!std::filesystem::exists(candidate, ec)) {
    const std::filesystem::path lower_candidate =
        profiles_dir / (ToLowerAscii(upper_hex) + ".toml");
    if (std::filesystem::exists(lower_candidate, ec)) {
      candidate = lower_candidate;
    }
  }

  TitleProfileLoadResult result = LoadFromFile(candidate);
  if (!result.ok) {
    return result;
  }

  if (result.profile.title_id == 0U) {
    result.profile.title_id = title_id;
  } else if (result.profile.title_id != title_id) {
    result.ok = false;
    result.error_message = "Title profile ID mismatch: expected " + upper_hex + ", found " +
                           FormatTitleId(result.profile.title_id);
  }
  return result;
}

xello::base::TomlLoadResult TitleProfile::ApplyTo(xello::base::CVarRegistry& registry) const {
  xello::base::TomlLoadResult result{};
  if (cvars.empty()) {
    result.ok = true;
    return result;
  }

  toml::table table;
  std::vector<std::pair<std::string, std::uint64_t>> large_uints;

  for (const auto& [key, val] : cvars) {
    std::visit(
        [&](const auto& typed_val) {
          using T = std::decay_t<decltype(typed_val)>;
          if constexpr (std::is_same_v<T, bool> || std::is_same_v<T, std::int64_t> ||
                        std::is_same_v<T, double> || std::is_same_v<T, std::string>) {
            table.insert_or_assign(key, typed_val);
          } else if constexpr (std::is_same_v<T, std::uint64_t>) {
            if (typed_val <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
              table.insert_or_assign(key, static_cast<std::int64_t>(typed_val));
            } else {
              large_uints.emplace_back(key, typed_val);
            }
          }
        },
        val);
  }

  if (!table.empty()) {
    std::ostringstream toml_stream;
    toml_stream << table;
    result = registry.LoadTomlString(toml_stream.str(), xello::base::CVarSource::kProfileToml);
    if (!result.ok) {
      return result;
    }
  } else {
    result.ok = true;
  }

  for (const auto& [key, uval] : large_uints) {
    ++result.entries_loaded;
    if (registry.Set<std::uint64_t>(key, uval, xello::base::CVarSource::kProfileToml)) {
      ++result.applied_count;
    } else if (!registry.Find(key).has_value()) {
      ++result.pending_count;
    }
  }

  return result;
}

const xello::base::CVarValue* TitleProfile::FindCVar(std::string_view full_name) const noexcept {
  for (const auto& [entry_key, entry_val] : cvars) {
    if (EqualsNormalizedCVarKey(entry_key, full_name)) {
      return &entry_val;
    }
  }
  return nullptr;
}

HostCapabilityProbe HostCapabilityProbe::DetectLiveHost() {
  const xello::base::HostTelemetry host = xello::base::QueryHostTelemetry();
  const xello::base::CoreTopology& topo = xello::base::QueryCoreTopology();
  const xello::cpu::a64::A64CpuFeatures& cpu_feat = xello::cpu::a64::A64CpuFeatures::DetectHost();
  const xello::gpu::metal4::Metal4HardwareCapabilities gpu =
      xello::gpu::metal4::ProbeMetal4Capabilities();

  HostCapabilityProbe probe{};
  probe.has_metal4_gpu = gpu.has_device;
  probe.supports_apple9 = gpu.supports_apple9;
  probe.supports_apple10 = gpu.supports_apple10;
  probe.supports_apple11 = gpu.supports_apple11;
  probe.supports_metal4 = gpu.supports_metal4;
  probe.supports_metalfx4 = gpu.supports_metalfx4;
  probe.feat_rpres = cpu_feat.feat_rpres;
  probe.feat_afp = cpu_feat.feat_afp || host.has_feat_afp;
  probe.feat_cssc = cpu_feat.feat_cssc || host.has_feat_cssc;
  probe.total_physical_cpus =
      (topo.total_physical_cpus > 0U) ? topo.total_physical_cpus : host.physical_cpu_count;
  probe.super_cores = topo.super_cores;
  probe.performance_cores = topo.performance_cores;
  probe.efficiency_cores = topo.efficiency_cores;
  probe.unified_memory_bytes = host.memory_size_bytes;
  return probe;
}

AppleSiliconTier ClassifyAppleSiliconTier(const HostCapabilityProbe& probe) noexcept {
  if (probe.has_metal4_gpu && (!probe.supports_apple9 || !probe.supports_metal4)) {
    return AppleSiliconTier::kUnsupported;
  }
  if (probe.supports_apple11 || (!probe.has_metal4_gpu && probe.super_cores > 0U)) {
    return AppleSiliconTier::kM6_Apple11;
  }
  if (probe.supports_apple10) {
    return AppleSiliconTier::kM5_Apple10;
  }
  if (probe.feat_rpres) {
    return AppleSiliconTier::kM4_Apple9Rpres;
  }
  if (probe.supports_apple9 || (!probe.has_metal4_gpu && probe.total_physical_cpus > 0U)) {
    return AppleSiliconTier::kM3_Apple9;
  }
  return AppleSiliconTier::kUnsupported;
}

HostTierDefaults RecommendHostTierDefaults(const HostCapabilityProbe& probe,
                                           const xello::base::CVarRegistry* registry,
                                           const TitleProfile* profile) {
  constexpr std::uint64_t k_gib = 1024ULL * 1024ULL * 1024ULL;

  HostTierDefaults out{};
  out.tier = ClassifyAppleSiliconTier(probe);
  out.enable_rpres_12bit_recip = probe.feat_rpres;
  out.supports_neural_accelerators = probe.supports_apple10 || probe.supports_apple11 ||
                                     (out.tier >= AppleSiliconTier::kM5_Apple10);

  const std::uint64_t ram_bytes = probe.unified_memory_bytes;
  const bool constrained_8gib = (ram_bytes > 0ULL) && (ram_bytes <= 8ULL * k_gib);
  const bool spacious_24gib_plus = ram_bytes >= 24ULL * k_gib;
  const std::uint32_t high_perf_cores = probe.super_cores + probe.performance_cores;
  const std::uint32_t eff_cores = probe.efficiency_cores;
  const std::uint32_t total_cores =
      (probe.total_physical_cpus > 0U) ? probe.total_physical_cpus : (high_perf_cores + eff_cores);

  // Texture residency budget scales with unified memory capacity so 16 GiB UMA Macs sustain
  // <= 3.5 GiB total process RSS (512 MiB guest RAM + 384 MiB eDRAM + 128 MiB JIT + 1.5 GiB tex):
  //   < 16 GiB   ->  768 MiB
  //   16..23 GiB -> 1536 MiB (1.5 GiB)
  //   24..31 GiB -> 2048 MiB (2.0 GiB)
  //   >= 32 GiB  -> 3072 MiB (3.0 GiB)
  if (ram_bytes > 0ULL && ram_bytes < 16ULL * k_gib) {
    out.texture_cache_budget_mib = 768ULL;
  } else if (ram_bytes >= 32ULL * k_gib) {
    out.texture_cache_budget_mib = 3072ULL;
  } else if (ram_bytes >= 24ULL * k_gib) {
    out.texture_cache_budget_mib = 2048ULL;
  } else {
    out.texture_cache_budget_mib = 1536ULL;
  }

  out.edram_mode = "auto";
  out.hdr_edr = !constrained_8gib;
  out.frame_interpolation = false;
  out.neural_optical_flow = false;
  out.aot_enabled = true;

  // Tier-specific GPU presentation & compiler concurrency defaults.
  switch (out.tier) {
    case AppleSiliconTier::kUnsupported:
    case AppleSiliconTier::kM3_Apple9: {
      out.upscaler = constrained_8gib ? "none" : "spatial";
      out.target_fps = (constrained_8gib && high_perf_cores <= 4U && total_cores <= 8U) ? 60 : 120;
      out.aot_hot_threshold = constrained_8gib ? 128ULL : 64ULL;
      const std::uint32_t e_budget =
          (eff_cores > 1U) ? (eff_cores - 1U) : std::max<std::uint32_t>(1U, total_cores / 4U);
      out.background_aot_threads =
          std::clamp<std::uint32_t>(e_budget, 1U, constrained_8gib ? 2U : 3U);
      out.mtl4_compiler_threads = (constrained_8gib || total_cores <= 8U) ? 1U : 2U;
      break;
    }
    case AppleSiliconTier::kM4_Apple9Rpres: {
      out.upscaler = constrained_8gib ? "none" : "spatial";
      out.target_fps = constrained_8gib ? 60 : 120;
      out.aot_hot_threshold = constrained_8gib ? 96ULL : 64ULL;
      const std::uint32_t e_budget =
          (eff_cores > 1U) ? (eff_cores - 1U) : std::max<std::uint32_t>(2U, total_cores / 3U);
      out.background_aot_threads =
          std::clamp<std::uint32_t>(e_budget, 1U, constrained_8gib ? 2U : 3U);
      out.mtl4_compiler_threads = (total_cores >= 12U) ? 3U : 2U;
      break;
    }
    case AppleSiliconTier::kM5_Apple10: {
      out.upscaler = (spacious_24gib_plus && (probe.supports_metalfx4 || !probe.has_metal4_gpu))
                         ? "temporal"
                         : (constrained_8gib ? "none" : "spatial");
      out.target_fps = 120;
      out.aot_hot_threshold = 48ULL;
      const std::uint32_t e_budget =
          (eff_cores > 1U) ? (eff_cores - 1U) : std::max<std::uint32_t>(2U, total_cores / 3U);
      out.background_aot_threads = std::clamp<std::uint32_t>(e_budget, 2U, 4U);
      out.mtl4_compiler_threads = 3U;
      break;
    }
    case AppleSiliconTier::kM6_Apple11: {
      out.upscaler = (spacious_24gib_plus && (probe.supports_metalfx4 || !probe.has_metal4_gpu))
                         ? "temporal"
                         : "spatial";
      out.target_fps = 120;
      out.aot_hot_threshold = 48ULL;
      const std::uint32_t e_budget =
          (eff_cores > 2U) ? (eff_cores - 2U) : std::max<std::uint32_t>(2U, total_cores / 3U);
      out.background_aot_threads = std::clamp<std::uint32_t>(e_budget, 2U, 4U);
      out.mtl4_compiler_threads = (total_cores >= 12U) ? 4U : 3U;
      break;
    }
  }

  // Respect explicit CVar / TOML / TitleProfile / Env / CLI / Runtime overrides:
  // Precedence: RuntimeOverride > CLI > Env > ProfileToml > GlobalToml > HostTierDefault.
  if (profile != nullptr) {
    if (const auto* prof_edram = profile->FindCVar("gpu.edram_mode")) {
      if (const auto* sval = std::get_if<std::string>(prof_edram)) {
        out.edram_mode = *sval;
        out.edram_mode_overridden = true;
      }
    }
    if (const auto* prof_hdr = profile->FindCVar("gpu.hdr_edr")) {
      if (const auto* bval = std::get_if<bool>(prof_hdr)) {
        out.hdr_edr = *bval;
        out.hdr_edr_overridden = true;
      }
    }
    if (const auto* prof_fi = profile->FindCVar("gpu.frame_interpolation")) {
      if (const auto* bval = std::get_if<bool>(prof_fi)) {
        out.frame_interpolation = *bval;
        out.frame_interpolation_overridden = true;
      }
    }
    if (const auto* prof_nof = profile->FindCVar("gpu.neural_optical_flow")) {
      if (const auto* bval = std::get_if<bool>(prof_nof)) {
        out.neural_optical_flow = *bval;
        out.neural_optical_flow_overridden = true;
      }
    }
    if (const auto* prof_up = profile->FindCVar("gpu.upscaler")) {
      if (const auto* sval = std::get_if<std::string>(prof_up)) {
        out.upscaler = *sval;
        out.upscaler_overridden = true;
      }
    }
    if (const auto* prof_aot_en = profile->FindCVar("cpu.aot_enabled")) {
      if (const auto* bval = std::get_if<bool>(prof_aot_en)) {
        out.aot_enabled = *bval;
        out.aot_enabled_overridden = true;
      }
    }
    if (const auto* prof_fps = profile->FindCVar("gpu.target_fps")) {
      if (const auto* ival = std::get_if<std::int64_t>(prof_fps)) {
        out.target_fps = *ival;
        out.target_fps_overridden = true;
      }
    }
    if (const auto* prof_aot = profile->FindCVar("cpu.aot_hot_threshold")) {
      if (const auto* uval = std::get_if<std::uint64_t>(prof_aot)) {
        out.aot_hot_threshold = *uval;
        out.aot_hot_threshold_overridden = true;
      } else if (const auto* ival = std::get_if<std::int64_t>(prof_aot);
                 ival != nullptr && *ival >= 0) {
        out.aot_hot_threshold = static_cast<std::uint64_t>(*ival);
        out.aot_hot_threshold_overridden = true;
      }
    }
    if (const auto* prof_aot_threads = profile->FindCVar("cpu.aot_worker_threads")) {
      if (const auto* uval = std::get_if<std::uint64_t>(prof_aot_threads)) {
        out.background_aot_threads = static_cast<std::uint32_t>(*uval);
        out.background_aot_threads_overridden = true;
      } else if (const auto* ival = std::get_if<std::int64_t>(prof_aot_threads);
                 ival != nullptr && *ival >= 0) {
        out.background_aot_threads = static_cast<std::uint32_t>(*ival);
        out.background_aot_threads_overridden = true;
      }
    }
    if (const auto* prof_comp_threads = profile->FindCVar("gpu.compiler_threads")) {
      if (const auto* uval = std::get_if<std::uint64_t>(prof_comp_threads)) {
        out.mtl4_compiler_threads = static_cast<std::uint32_t>(*uval);
        out.mtl4_compiler_threads_overridden = true;
      } else if (const auto* ival = std::get_if<std::int64_t>(prof_comp_threads);
                 ival != nullptr && *ival >= 0) {
        out.mtl4_compiler_threads = static_cast<std::uint32_t>(*ival);
        out.mtl4_compiler_threads_overridden = true;
      }
    }
    if (const auto* prof_tex_budget = profile->FindCVar("gpu.texture_cache_budget_mib")) {
      if (const auto* uval = std::get_if<std::uint64_t>(prof_tex_budget)) {
        out.texture_cache_budget_mib = *uval;
        out.texture_cache_budget_mib_overridden = true;
      } else if (const auto* ival = std::get_if<std::int64_t>(prof_tex_budget);
                 ival != nullptr && *ival >= 0) {
        out.texture_cache_budget_mib = static_cast<std::uint64_t>(*ival);
        out.texture_cache_budget_mib_overridden = true;
      }
    }
    if (const auto* prof_rpres = profile->FindCVar("cpu.rpres_12bit_recip")) {
      if (const auto* bval = std::get_if<bool>(prof_rpres)) {
        out.enable_rpres_12bit_recip = *bval;
        out.enable_rpres_12bit_recip_overridden = true;
      }
    }
  }

  if (registry != nullptr) {
    const auto min_reg_source = (profile != nullptr) ? xello::base::CVarSource::kProfileToml
                                                     : xello::base::CVarSource::kGlobalToml;
    const auto should_apply_reg = [min_reg_source](xello::base::CVarSource src,
                                                   bool profile_overridden) noexcept -> bool {
      const bool beats_profile = !profile_overridden || (src >= xello::base::CVarSource::kEnv);
      return src >= min_reg_source ||
             (src >= xello::base::CVarSource::kGlobalToml && beats_profile);
    };

    if (const auto snap = registry->Find("gpu.edram_mode");
        snap.has_value() && snap->type == xello::base::CVarType::kString &&
        should_apply_reg(snap->source, out.edram_mode_overridden)) {
      out.edram_mode = std::get<std::string>(snap->value);
      out.edram_mode_overridden = true;
    }
    if (const auto snap = registry->Find("gpu.hdr_edr");
        snap.has_value() && snap->type == xello::base::CVarType::kBool &&
        should_apply_reg(snap->source, out.hdr_edr_overridden)) {
      out.hdr_edr = std::get<bool>(snap->value);
      out.hdr_edr_overridden = true;
    }
    if (const auto snap = registry->Find("gpu.frame_interpolation");
        snap.has_value() && snap->type == xello::base::CVarType::kBool &&
        should_apply_reg(snap->source, out.frame_interpolation_overridden)) {
      out.frame_interpolation = std::get<bool>(snap->value);
      out.frame_interpolation_overridden = true;
    }
    if (const auto snap = registry->Find("gpu.neural_optical_flow");
        snap.has_value() && snap->type == xello::base::CVarType::kBool &&
        should_apply_reg(snap->source, out.neural_optical_flow_overridden)) {
      out.neural_optical_flow = std::get<bool>(snap->value);
      out.neural_optical_flow_overridden = true;
    }
    if (const auto snap = registry->Find("gpu.upscaler");
        snap.has_value() && snap->type == xello::base::CVarType::kString &&
        should_apply_reg(snap->source, out.upscaler_overridden)) {
      out.upscaler = std::get<std::string>(snap->value);
      out.upscaler_overridden = true;
    }
    if (const auto snap = registry->Find("cpu.aot_enabled");
        snap.has_value() && snap->type == xello::base::CVarType::kBool &&
        should_apply_reg(snap->source, out.aot_enabled_overridden)) {
      out.aot_enabled = std::get<bool>(snap->value);
      out.aot_enabled_overridden = true;
    }
    if (const auto snap = registry->Find("gpu.target_fps");
        snap.has_value() && snap->type == xello::base::CVarType::kInt64 &&
        should_apply_reg(snap->source, out.target_fps_overridden)) {
      out.target_fps = std::get<std::int64_t>(snap->value);
      out.target_fps_overridden = true;
    }
    if (const auto snap = registry->Find("cpu.aot_hot_threshold");
        snap.has_value() && snap->type == xello::base::CVarType::kUint64 &&
        should_apply_reg(snap->source, out.aot_hot_threshold_overridden)) {
      out.aot_hot_threshold = std::get<std::uint64_t>(snap->value);
      out.aot_hot_threshold_overridden = true;
    }
    if (const auto snap = registry->Find("cpu.aot_worker_threads");
        snap.has_value() && snap->type == xello::base::CVarType::kUint64 &&
        should_apply_reg(snap->source, out.background_aot_threads_overridden)) {
      out.background_aot_threads = static_cast<std::uint32_t>(std::get<std::uint64_t>(snap->value));
      out.background_aot_threads_overridden = true;
    }
    if (const auto snap = registry->Find("gpu.compiler_threads");
        snap.has_value() && snap->type == xello::base::CVarType::kUint64 &&
        should_apply_reg(snap->source, out.mtl4_compiler_threads_overridden)) {
      out.mtl4_compiler_threads = static_cast<std::uint32_t>(std::get<std::uint64_t>(snap->value));
      out.mtl4_compiler_threads_overridden = true;
    }
    if (const auto snap = registry->Find("gpu.texture_cache_budget_mib");
        snap.has_value() && snap->type == xello::base::CVarType::kUint64 &&
        should_apply_reg(snap->source, out.texture_cache_budget_mib_overridden)) {
      out.texture_cache_budget_mib = std::get<std::uint64_t>(snap->value);
      out.texture_cache_budget_mib_overridden = true;
    }
    if (const auto snap = registry->Find("cpu.rpres_12bit_recip");
        snap.has_value() && snap->type == xello::base::CVarType::kBool &&
        should_apply_reg(snap->source, out.enable_rpres_12bit_recip_overridden)) {
      out.enable_rpres_12bit_recip = std::get<bool>(snap->value);
      out.enable_rpres_12bit_recip_overridden = true;
    }
  }

  return out;
}

HostTierDefaults RecommendHostTierDefaults(const xello::base::CVarRegistry* registry,
                                           const TitleProfile* profile) {
  return RecommendHostTierDefaults(HostCapabilityProbe::DetectLiveHost(), registry, profile);
}

std::size_t ApplyHostTierDefaults(xello::base::CVarRegistry& registry,
                                  const HostTierDefaults& defaults) {
  std::size_t applied = 0U;
  const auto apply_if_default = [&registry, &applied]<typename T>(std::string_view key,
                                                                  bool overridden, const T& value) {
    if (overridden) {
      return;
    }
    if (const auto snap = registry.Find(key);
        snap.has_value() && snap->source == xello::base::CVarSource::kDefault) {
      if (registry.Set<T>(key, value, xello::base::CVarSource::kDefault)) {
        ++applied;
      }
    }
  };

  apply_if_default("gpu.edram_mode", defaults.edram_mode_overridden, defaults.edram_mode);
  apply_if_default("gpu.hdr_edr", defaults.hdr_edr_overridden, defaults.hdr_edr);
  apply_if_default("gpu.frame_interpolation", defaults.frame_interpolation_overridden,
                   defaults.frame_interpolation);
  // Note: gpu.neural_optical_flow is strictly opt-in (default false on all Apple Silicon tiers)
  // and is only enabled by explicit user config or TitleProfile overrides.
  apply_if_default("gpu.upscaler", defaults.upscaler_overridden, defaults.upscaler);
  apply_if_default("cpu.aot_enabled", defaults.aot_enabled_overridden, defaults.aot_enabled);
  apply_if_default("gpu.target_fps", defaults.target_fps_overridden, defaults.target_fps);
  apply_if_default("cpu.aot_hot_threshold", defaults.aot_hot_threshold_overridden,
                   defaults.aot_hot_threshold);
  apply_if_default("cpu.aot_worker_threads", defaults.background_aot_threads_overridden,
                   static_cast<std::uint64_t>(defaults.background_aot_threads));
  apply_if_default("gpu.compiler_threads", defaults.mtl4_compiler_threads_overridden,
                   static_cast<std::uint64_t>(defaults.mtl4_compiler_threads));
  apply_if_default("gpu.texture_cache_budget_mib", defaults.texture_cache_budget_mib_overridden,
                   defaults.texture_cache_budget_mib);
  apply_if_default("cpu.rpres_12bit_recip", defaults.enable_rpres_12bit_recip_overridden,
                   defaults.enable_rpres_12bit_recip);
  return applied;
}

xello::base::TomlLoadResult LoadFactoryDefaultsToml(xello::base::CVarRegistry& registry,
                                                    const std::filesystem::path& path) {
  xello::base::TomlLoadResult result{};
  std::ifstream file(path, std::ios::in | std::ios::binary);
  if (!file.is_open()) {
    result.ok = false;
    result.error_message = "Failed to open factory defaults TOML file: " + path.string();
    return result;
  }
  std::ostringstream buffer;
  buffer << file.rdbuf();

  toml::table root;
  try {
    root = toml::parse(buffer.str());
  } catch (const toml::parse_error& err) {
    result.ok = false;
    result.error_message = std::string(err.description());
    return result;
  }

  std::vector<std::pair<std::string, xello::base::CVarValue>> flattened;
  const auto flatten = [&](auto& self, const toml::table& tbl, const std::string& prefix) -> void {
    for (const auto& [key, node] : tbl) {
      const std::string norm = NormalizeCVarKey(key.str());
      std::string full;
      if (prefix.empty()) {
        full = norm;
      } else {
        full.reserve(prefix.size() + 1U + norm.size());
        full.append(prefix);
        full.push_back('.');
        full.append(norm);
      }
      if (const auto* sub = node.as_table()) {
        self(self, *sub, full);
      } else if (const auto* bval = node.as_boolean()) {
        flattened.emplace_back(full, xello::base::CVarValue{bval->get()});
      } else if (const auto* ival = node.as_integer()) {
        flattened.emplace_back(full,
                               xello::base::CVarValue{static_cast<std::int64_t>(ival->get())});
      } else if (const auto* dval = node.as_floating_point()) {
        flattened.emplace_back(full, xello::base::CVarValue{dval->get()});
      } else if (const auto* sval = node.as_string()) {
        flattened.emplace_back(full, xello::base::CVarValue{sval->get()});
      }
    }
  };
  flatten(flatten, root, {});
  result.entries_loaded = flattened.size();

  for (const auto& [full_key, raw_val] : flattened) {
    const auto snap = registry.Find(full_key);
    if (!snap.has_value()) {
      ++result.pending_count;
      continue;
    }
    if (snap->source != xello::base::CVarSource::kDefault) {
      continue;
    }
    bool applied = false;
    switch (snap->type) {
      case xello::base::CVarType::kBool:
        if (const auto* bval = std::get_if<bool>(&raw_val)) {
          applied = registry.Set<bool>(full_key, *bval, xello::base::CVarSource::kDefault);
        }
        break;
      case xello::base::CVarType::kInt64:
        if (const auto* ival = std::get_if<std::int64_t>(&raw_val)) {
          applied = registry.Set<std::int64_t>(full_key, *ival, xello::base::CVarSource::kDefault);
        }
        break;
      case xello::base::CVarType::kUint64:
        if (const auto* uval = std::get_if<std::uint64_t>(&raw_val)) {
          applied = registry.Set<std::uint64_t>(full_key, *uval, xello::base::CVarSource::kDefault);
        } else if (const auto* ival = std::get_if<std::int64_t>(&raw_val);
                   ival != nullptr && *ival >= 0) {
          applied = registry.Set<std::uint64_t>(full_key, static_cast<std::uint64_t>(*ival),
                                                xello::base::CVarSource::kDefault);
        }
        break;
      case xello::base::CVarType::kDouble:
        if (const auto* dval = std::get_if<double>(&raw_val)) {
          applied = registry.Set<double>(full_key, *dval, xello::base::CVarSource::kDefault);
        } else if (const auto* ival = std::get_if<std::int64_t>(&raw_val)) {
          applied = registry.Set<double>(full_key, static_cast<double>(*ival),
                                         xello::base::CVarSource::kDefault);
        }
        break;
      case xello::base::CVarType::kString:
        if (const auto* sval = std::get_if<std::string>(&raw_val)) {
          applied = registry.Set<std::string>(full_key, *sval, xello::base::CVarSource::kDefault);
        }
        break;
    }
    if (applied) {
      ++result.applied_count;
    }
  }

  result.ok = true;
  return result;
}

}  // namespace xello::runtime
