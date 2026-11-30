// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/runtime/title_profile.h"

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

namespace xmetal::runtime {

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
                      std::vector<std::pair<std::string, xmetal::base::CVarValue>>& out,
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
      out.emplace_back(std::move(full_key), xmetal::base::CVarValue{bval->get()});
    } else if (const auto* ival = node.as_integer()) {
      out.emplace_back(std::move(full_key),
                       xmetal::base::CVarValue{static_cast<std::int64_t>(ival->get())});
    } else if (const auto* fval = node.as_floating_point()) {
      out.emplace_back(std::move(full_key), xmetal::base::CVarValue{fval->get()});
    } else if (const auto* sval = node.as_string()) {
      out.emplace_back(std::move(full_key), xmetal::base::CVarValue{sval->get()});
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

xmetal::base::TomlLoadResult TitleProfile::ApplyTo(xmetal::base::CVarRegistry& registry) const {
  xmetal::base::TomlLoadResult result{};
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
    result = registry.LoadTomlString(toml_stream.str(), xmetal::base::CVarSource::kProfileToml);
    if (!result.ok) {
      return result;
    }
  } else {
    result.ok = true;
  }

  for (const auto& [key, uval] : large_uints) {
    ++result.entries_loaded;
    if (registry.Set<std::uint64_t>(key, uval, xmetal::base::CVarSource::kProfileToml)) {
      ++result.applied_count;
    } else if (!registry.Find(key).has_value()) {
      ++result.pending_count;
    }
  }

  return result;
}

const xmetal::base::CVarValue* TitleProfile::FindCVar(std::string_view full_name) const noexcept {
  for (const auto& [entry_key, entry_val] : cvars) {
    if (EqualsNormalizedCVarKey(entry_key, full_name)) {
      return &entry_val;
    }
  }
  return nullptr;
}

}  // namespace xmetal::runtime
