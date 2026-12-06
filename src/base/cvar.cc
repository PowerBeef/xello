// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/cvar.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <crt_externs.h>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <toml++/toml.hpp>

namespace xello::base {

namespace {

std::string NormalizeKey(std::string_view raw) {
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

std::string MakeFullName(std::string_view section, std::string_view name) {
  std::string norm_section = NormalizeKey(section);
  std::string norm_name = NormalizeKey(name);
  if (norm_section.empty()) {
    return norm_name;
  }
  norm_section.push_back('.');
  norm_section.append(norm_name);
  return norm_section;
}

bool EqualsIgnoreCaseAscii(std::string_view lhs, std::string_view rhs) noexcept {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (std::size_t i = 0; i < lhs.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(lhs[i])) !=
        std::tolower(static_cast<unsigned char>(rhs[i]))) {
      return false;
    }
  }
  return true;
}

std::string ToLowerAscii(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  for (const unsigned char ch : input) {
    out.push_back(static_cast<char>(std::tolower(ch)));
  }
  return out;
}

std::string ToUpperAscii(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  for (const unsigned char ch : input) {
    out.push_back(static_cast<char>(std::toupper(ch)));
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

bool IsBoolLiteral(std::string_view text) noexcept {
  const std::string_view trimmed = TrimAscii(text);
  return EqualsIgnoreCaseAscii(trimmed, "true") || EqualsIgnoreCaseAscii(trimmed, "false") ||
         trimmed == "1" || trimmed == "0" || EqualsIgnoreCaseAscii(trimmed, "yes") ||
         EqualsIgnoreCaseAscii(trimmed, "no") || EqualsIgnoreCaseAscii(trimmed, "on") ||
         EqualsIgnoreCaseAscii(trimmed, "off");
}

// Coerces a TOML-typed CVarValue (bool, int64, double, string) to a target CVarType
// when lossless/well-defined (e.g., non-negative int64 -> uint64, int64 -> double).
std::optional<CVarValue> CoerceTomlValue(CVarType target_type, const CVarValue& raw) {
  switch (target_type) {
    case CVarType::kBool:
      if (const auto* val = std::get_if<bool>(&raw)) {
        return CVarValue{*val};
      }
      return std::nullopt;
    case CVarType::kInt64:
      if (const auto* val = std::get_if<std::int64_t>(&raw)) {
        return CVarValue{*val};
      }
      return std::nullopt;
    case CVarType::kUint64:
      if (const auto* uval = std::get_if<std::uint64_t>(&raw)) {
        return CVarValue{*uval};
      }
      if (const auto* ival = std::get_if<std::int64_t>(&raw)) {
        if (*ival >= 0) {
          return CVarValue{static_cast<std::uint64_t>(*ival)};
        }
      }
      return std::nullopt;
    case CVarType::kDouble:
      if (const auto* dval = std::get_if<double>(&raw)) {
        return CVarValue{*dval};
      }
      if (const auto* ival = std::get_if<std::int64_t>(&raw)) {
        return CVarValue{static_cast<double>(*ival)};
      }
      if (const auto* uval = std::get_if<std::uint64_t>(&raw)) {
        return CVarValue{static_cast<double>(*uval)};
      }
      return std::nullopt;
    case CVarType::kString:
      if (const auto* sval = std::get_if<std::string>(&raw)) {
        return CVarValue{*sval};
      }
      return std::nullopt;
  }
  return std::nullopt;
}

void FlattenTomlTable(const toml::table& table, const std::string& prefix,
                      std::vector<std::pair<std::string, CVarValue>>& out) {
  for (const auto& [key, node] : table) {
    const std::string norm_key = NormalizeKey(key.str());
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
      FlattenTomlTable(*sub, full_key, out);
    } else if (const auto* bval = node.as_boolean()) {
      out.emplace_back(full_key, CVarValue{bval->get()});
    } else if (const auto* ival = node.as_integer()) {
      out.emplace_back(full_key, CVarValue{static_cast<std::int64_t>(ival->get())});
    } else if (const auto* fval = node.as_floating_point()) {
      out.emplace_back(full_key, CVarValue{fval->get()});
    } else if (const auto* sval = node.as_string()) {
      out.emplace_back(full_key, CVarValue{sval->get()});
    }
  }
}

}  // namespace

namespace detail {

void CVarEntry::SyncScalarCacheLocked() noexcept {
  switch (type) {
    case CVarType::kBool:
      if (const auto* val = std::get_if<bool>(&value)) {
        cached_bool.store(*val, std::memory_order_relaxed);
      }
      break;
    case CVarType::kInt64:
      if (const auto* val = std::get_if<std::int64_t>(&value)) {
        cached_int64.store(*val, std::memory_order_relaxed);
      }
      break;
    case CVarType::kUint64:
      if (const auto* val = std::get_if<std::uint64_t>(&value)) {
        cached_uint64.store(*val, std::memory_order_relaxed);
      }
      break;
    case CVarType::kDouble:
      if (const auto* val = std::get_if<double>(&value)) {
        cached_double.store(*val, std::memory_order_relaxed);
      }
      break;
    case CVarType::kString:
      break;
  }
}

bool CVarEntry::RecomputeEffectiveLocked() {
  CVarValue next_value = default_value;
  CVarSource next_source = CVarSource::kDefault;
  for (std::size_t idx = cvar_source_count; idx > 0U; --idx) {
    const std::size_t slot = idx - 1U;
    if (const auto& layer_val = layers[slot]; layer_val.has_value()) {
      next_value = *layer_val;
      next_source = static_cast<CVarSource>(slot);
      break;
    }
  }
  const bool changed = (value != next_value);
  value = std::move(next_value);
  SyncScalarCacheLocked();
  source.store(static_cast<std::uint8_t>(next_source), std::memory_order_release);
  return changed;
}

CVarSnapshot CVarEntry::SnapshotLocked() const {
  return CVarSnapshot{
      .full_name = full_name,
      .section = section,
      .name = name,
      .description = description,
      .type = type,
      .source = static_cast<CVarSource>(source.load(std::memory_order_acquire)),
      .value = value,
      .default_value = default_value,
  };
}

bool CVarEntry::ApplyValue(const CVarValue& new_value, CVarSource new_source) {
  const auto slot = static_cast<std::size_t>(new_source);
  if (slot >= cvar_source_count) {
    return false;
  }

  std::vector<CVarChangeCallback> callbacks_copy;
  std::optional<CVarSnapshot> updated_snapshot;
  bool took_effect = false;

  {
    std::scoped_lock lock(mutex);
    const auto coerced = CoerceTomlValue(type, new_value);
    if (!coerced.has_value()) {
      return false;
    }

    layers[slot] = *coerced;
    const bool changed = RecomputeEffectiveLocked();
    const auto effective_source = static_cast<CVarSource>(source.load(std::memory_order_relaxed));
    took_effect = (effective_source == new_source);

    if (changed && !callbacks.empty()) {
      callbacks_copy = callbacks;
      updated_snapshot = SnapshotLocked();
    }
  }

  if (updated_snapshot.has_value()) {
    for (const auto& cb : callbacks_copy) {
      if (cb) {
        cb(*updated_snapshot);
      }
    }
  }
  return took_effect;
}

bool CVarEntry::ClearLayer(CVarSource layer_source) {
  const auto slot = static_cast<std::size_t>(layer_source);
  if (slot >= cvar_source_count) {
    return false;
  }

  std::vector<CVarChangeCallback> callbacks_copy;
  std::optional<CVarSnapshot> updated_snapshot;

  {
    std::scoped_lock lock(mutex);
    if (!layers[slot].has_value()) {
      return false;
    }
    layers[slot].reset();
    const bool changed = RecomputeEffectiveLocked();

    if (changed && !callbacks.empty()) {
      callbacks_copy = callbacks;
      updated_snapshot = SnapshotLocked();
    }
  }

  if (updated_snapshot.has_value()) {
    for (const auto& cb : callbacks_copy) {
      if (cb) {
        cb(*updated_snapshot);
      }
    }
  }
  return true;
}

void CVarEntry::ResetToDefault() {
  std::vector<CVarChangeCallback> callbacks_copy;
  std::optional<CVarSnapshot> updated_snapshot;

  {
    std::scoped_lock lock(mutex);
    for (auto& layer : layers) {
      layer.reset();
    }
    const bool changed = RecomputeEffectiveLocked();

    if (changed && !callbacks.empty()) {
      callbacks_copy = callbacks;
      updated_snapshot = SnapshotLocked();
    }
  }

  if (updated_snapshot.has_value()) {
    for (const auto& cb : callbacks_copy) {
      if (cb) {
        cb(*updated_snapshot);
      }
    }
  }
}

}  // namespace detail

CVarRegistry& CVarRegistry::Instance() {
  static CVarRegistry instance;
  return instance;
}

std::string CVarRegistry::ToEnvVarName(std::string_view full_name, std::string_view prefix) {
  std::string out = ToUpperAscii(prefix);
  out.reserve(out.size() + full_name.size());
  for (const unsigned char ch : full_name) {
    if (ch == '.' || ch == '-') {
      out.push_back('_');
    } else {
      out.push_back(static_cast<char>(std::toupper(ch)));
    }
  }
  return out;
}

std::optional<CVarValue> CVarRegistry::ParseValueString(CVarType type, std::string_view text) {
  if (type == CVarType::kString) {
    return CVarValue{std::string(text)};
  }

  const std::string_view trimmed = TrimAscii(text);
  if (trimmed.empty()) {
    return std::nullopt;
  }

  switch (type) {
    case CVarType::kBool: {
      const std::string lowered = ToLowerAscii(trimmed);
      if (lowered == "true" || lowered == "1" || lowered == "yes" || lowered == "on") {
        return CVarValue{true};
      }
      if (lowered == "false" || lowered == "0" || lowered == "no" || lowered == "off") {
        return CVarValue{false};
      }
      return std::nullopt;
    }
    case CVarType::kInt64: {
      std::string_view digits = trimmed;
      int base = 10;
      bool negative = false;
      if (!digits.empty() && (digits.front() == '-' || digits.front() == '+')) {
        negative = (digits.front() == '-');
        if (digits.size() >= 3U && digits[1U] == '0' && (digits[2U] == 'x' || digits[2U] == 'X')) {
          base = 16;
          digits.remove_prefix(3U);
        }
      } else if (digits.size() >= 2U && digits[0U] == '0' &&
                 (digits[1U] == 'x' || digits[1U] == 'X')) {
        base = 16;
        digits.remove_prefix(2U);
      }

      if (base == 16) {
        std::uint64_t magnitude = 0;
        const auto* begin = digits.data();
        const auto* end = digits.data() + digits.size();
        const auto [ptr, ec] = std::from_chars(begin, end, magnitude, 16);
        if (ec != std::errc{} || ptr != end) {
          return std::nullopt;
        }
        if (negative) {
          constexpr std::uint64_t max_neg =
              static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) + 1ULL;
          if (magnitude > max_neg) {
            return std::nullopt;
          }
          if (magnitude == max_neg) {
            return CVarValue{std::numeric_limits<std::int64_t>::min()};
          }
          return CVarValue{-static_cast<std::int64_t>(magnitude)};
        }
        if (magnitude > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
          return std::nullopt;
        }
        return CVarValue{static_cast<std::int64_t>(magnitude)};
      }

      std::int64_t value = 0;
      const auto* begin = trimmed.data();
      const auto* end = trimmed.data() + trimmed.size();
      if (!trimmed.empty() && trimmed.front() == '+') {
        ++begin;
      }
      const auto [ptr, ec] = std::from_chars(begin, end, value, 10);
      if (ec != std::errc{} || ptr != end) {
        return std::nullopt;
      }
      return CVarValue{value};
    }
    case CVarType::kUint64: {
      std::string_view digits = trimmed;
      if (digits.front() == '-') {
        return std::nullopt;
      }
      if (digits.front() == '+') {
        digits.remove_prefix(1U);
      }
      int base = 10;
      if (digits.size() >= 2U && digits[0U] == '0' && (digits[1U] == 'x' || digits[1U] == 'X')) {
        base = 16;
        digits.remove_prefix(2U);
      }
      std::uint64_t value = 0;
      const auto* begin = digits.data();
      const auto* end = digits.data() + digits.size();
      const auto [ptr, ec] = std::from_chars(begin, end, value, base);
      if (ec != std::errc{} || ptr != end) {
        return std::nullopt;
      }
      return CVarValue{value};
    }
    case CVarType::kDouble: {
      const std::string buf(trimmed);
      char* end_ptr = nullptr;
      const double value = std::strtod(buf.c_str(), &end_ptr);
      if (end_ptr != buf.c_str() + buf.size() || !std::isfinite(value)) {
        return std::nullopt;
      }
      return CVarValue{value};
    }
    case CVarType::kString:
      return CVarValue{std::string(text)};
  }
  return std::nullopt;
}

std::shared_ptr<detail::CVarEntry> CVarRegistry::RegisterImpl(std::string_view section,
                                                              std::string_view name, CVarType type,
                                                              CVarValue default_value,
                                                              std::string_view description) {
  const std::string norm_section = NormalizeKey(section);
  const std::string norm_name = NormalizeKey(name);
  const std::string full_name = MakeFullName(norm_section, norm_name);
  if (norm_name.empty()) {
    throw std::invalid_argument("CVar name must not be empty");
  }

  std::scoped_lock lock(mutex_);
  if (const auto it = entries_.find(full_name); it != entries_.end()) {
    if (it->second->type != type) {
      throw std::invalid_argument("CVar '" + full_name + "' re-registered with mismatched type");
    }
    return it->second;
  }

  auto entry = std::make_shared<detail::CVarEntry>();
  entry->full_name = full_name;
  entry->section = norm_section;
  entry->name = norm_name;
  entry->description = std::string(description);
  entry->type = type;
  entry->default_value = default_value;
  entry->value = std::move(default_value);
  entry->SyncScalarCacheLocked();
  entry->source.store(static_cast<std::uint8_t>(CVarSource::kDefault), std::memory_order_release);

  entries_.emplace(full_name, entry);
  ApplyPendingLocked(entry);
  return entry;
}

void CVarRegistry::ApplyPendingLocked(const std::shared_ptr<detail::CVarEntry>& entry) {
  // Apply pending values strictly in ascending precedence order:
  // Global TOML -> Profile TOML -> Env -> CLI (leaf, then full qualified name).
  if (const auto it = pending_global_toml_.find(entry->full_name);
      it != pending_global_toml_.end()) {
    entry->ApplyValue(it->second.value, CVarSource::kGlobalToml);
  }

  if (const auto it = pending_profile_toml_.find(entry->full_name);
      it != pending_profile_toml_.end()) {
    entry->ApplyValue(it->second.value, CVarSource::kProfileToml);
  }

  const std::string env_key = ToEnvVarName(entry->full_name, env_prefix_);
  if (const auto it = pending_env_.find(env_key); it != pending_env_.end()) {
    if (const auto parsed = ParseValueString(entry->type, it->second)) {
      entry->ApplyValue(*parsed, CVarSource::kEnv);
    }
  }

  // Bare leaf CLI flag (e.g. --protect_zero=false) applies if no exact full-name override exists
  // and leaf name is unambiguous.
  if (entry->name != entry->full_name) {
    if (const auto it = pending_cli_.find(entry->name); it != pending_cli_.end()) {
      bool ambiguous = false;
      const auto resolved = ResolveKeyLocked(entry->name, /*allow_leaf_match=*/true, &ambiguous);
      if (!ambiguous && resolved == entry) {
        if (const auto parsed = ParseValueString(entry->type, it->second)) {
          entry->ApplyValue(*parsed, CVarSource::kCli);
        }
      }
    }
  }

  if (const auto it = pending_cli_.find(entry->full_name); it != pending_cli_.end()) {
    if (const auto parsed = ParseValueString(entry->type, it->second)) {
      entry->ApplyValue(*parsed, CVarSource::kCli);
    }
  }
}

std::shared_ptr<detail::CVarEntry> CVarRegistry::ResolveKeyLocked(std::string_view normalized_key,
                                                                  bool allow_leaf_match,
                                                                  bool* out_ambiguous) const {
  if (out_ambiguous != nullptr) {
    *out_ambiguous = false;
  }

  if (const auto it = entries_.find(std::string(normalized_key)); it != entries_.end()) {
    return it->second;
  }

  if (!allow_leaf_match || normalized_key.find('.') != std::string_view::npos) {
    return nullptr;
  }

  std::shared_ptr<detail::CVarEntry> match;
  for (const auto& [full_key, entry] : entries_) {
    (void)full_key;
    if (entry->name == normalized_key) {
      if (match != nullptr) {
        if (out_ambiguous != nullptr) {
          *out_ambiguous = true;
        }
        return nullptr;
      }
      match = entry;
    }
  }
  return match;
}

std::optional<CVarSnapshot> CVarRegistry::Find(std::string_view full_name) const {
  const std::string key = NormalizeKey(full_name);
  std::scoped_lock lock(mutex_);
  const auto it = entries_.find(key);
  if (it == entries_.end()) {
    return std::nullopt;
  }
  std::scoped_lock entry_lock(it->second->mutex);
  return it->second->SnapshotLocked();
}

std::vector<CVarSnapshot> CVarRegistry::ListAll() const {
  std::vector<CVarSnapshot> result;
  {
    std::scoped_lock lock(mutex_);
    result.reserve(entries_.size());
    for (const auto& [key, entry] : entries_) {
      (void)key;
      std::scoped_lock entry_lock(entry->mutex);
      result.push_back(entry->SnapshotLocked());
    }
  }
  std::ranges::sort(result, [](const CVarSnapshot& lhs, const CVarSnapshot& rhs) {
    return lhs.full_name < rhs.full_name;
  });
  return result;
}

bool CVarRegistry::SetValueImpl(std::string_view full_name, const CVarValue& value,
                                CVarSource source) {
  const std::string key = NormalizeKey(full_name);
  std::shared_ptr<detail::CVarEntry> entry;
  {
    std::scoped_lock lock(mutex_);
    entry = ResolveKeyLocked(key, /*allow_leaf_match=*/false);
  }
  if (!entry) {
    return false;
  }
  return entry->ApplyValue(value, source);
}

bool CVarRegistry::SetFromString(std::string_view full_name, std::string_view value_text,
                                 CVarSource source) {
  const std::string key = NormalizeKey(full_name);
  std::shared_ptr<detail::CVarEntry> entry;
  {
    std::scoped_lock lock(mutex_);
    entry = ResolveKeyLocked(key, /*allow_leaf_match=*/false);
  }
  if (!entry) {
    return false;
  }
  const auto parsed = ParseValueString(entry->type, value_text);
  if (!parsed.has_value()) {
    return false;
  }
  return entry->ApplyValue(*parsed, source);
}

TomlLoadResult CVarRegistry::LoadTomlFile(const std::filesystem::path& path, CVarSource source) {
  TomlLoadResult result{};
  std::ifstream file(path, std::ios::in | std::ios::binary);
  if (!file.is_open()) {
    result.ok = false;
    result.error_message = "Failed to open TOML file: " + path.string();
    return result;
  }
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return LoadTomlString(buffer.str(), source);
}

TomlLoadResult CVarRegistry::LoadTomlString(std::string_view toml_text, CVarSource source) {
  TomlLoadResult result{};
  toml::table root;
  try {
    root = toml::parse(toml_text);
  } catch (const toml::parse_error& err) {
    result.ok = false;
    result.error_message = std::string(err.description());
    return result;
  }

  std::vector<std::pair<std::string, CVarValue>> flattened;
  FlattenTomlTable(root, {}, flattened);
  result.entries_loaded = flattened.size();

  const CVarSource effective_source =
      (source == CVarSource::kProfileToml) ? CVarSource::kProfileToml : CVarSource::kGlobalToml;

  struct PendingApply {
    std::shared_ptr<detail::CVarEntry> entry;
    CVarValue value;
    CVarSource source;
  };
  std::vector<PendingApply> to_apply;

  {
    std::scoped_lock lock(mutex_);
    auto& pending_map = (effective_source == CVarSource::kProfileToml) ? pending_profile_toml_
                                                                       : pending_global_toml_;

    for (const auto& [key, val] : flattened) {
      pending_map[key] = PendingTomlValue{.value = val, .source = effective_source};
      if (const auto it = entries_.find(key); it != entries_.end()) {
        to_apply.push_back(
            PendingApply{.entry = it->second, .value = val, .source = effective_source});
      } else {
        ++result.pending_count;
      }
    }
  }

  for (const auto& item : to_apply) {
    if (item.entry->ApplyValue(item.value, item.source)) {
      ++result.applied_count;
    }
  }

  result.ok = true;
  return result;
}

std::size_t CVarRegistry::LoadFromEnvironment(std::string_view prefix) {
  std::unordered_map<std::string, std::string> env_map;
  char** const envp = *_NSGetEnviron();
  if (envp != nullptr) {
    for (char** cursor = envp; *cursor != nullptr; ++cursor) {
      const std::string_view entry(*cursor);
      const auto eq = entry.find('=');
      if (eq == std::string_view::npos || eq == 0U) {
        continue;
      }
      env_map.emplace(std::string(entry.substr(0U, eq)), std::string(entry.substr(eq + 1U)));
    }
  }
  return LoadFromEnvironmentMap(env_map, prefix);
}

std::size_t CVarRegistry::LoadFromEnvironmentMap(
    const std::unordered_map<std::string, std::string>& env, std::string_view prefix) {
  const std::string upper_prefix = ToUpperAscii(prefix);
  std::size_t matched = 0;

  struct PendingEnvApply {
    std::shared_ptr<detail::CVarEntry> entry;
    CVarValue value;
  };
  std::vector<PendingEnvApply> to_apply;

  {
    std::scoped_lock lock(mutex_);
    env_prefix_ = upper_prefix;

    for (const auto& [raw_key, val] : env) {
      const std::string upper_key = ToUpperAscii(raw_key);
      if (!upper_key.starts_with(upper_prefix) || upper_key.size() <= upper_prefix.size()) {
        continue;
      }
      pending_env_[upper_key] = val;
      ++matched;
    }

    for (const auto& [full_name, entry] : entries_) {
      const std::string expected_env = ToEnvVarName(full_name, upper_prefix);
      if (const auto it = pending_env_.find(expected_env); it != pending_env_.end()) {
        if (const auto parsed = ParseValueString(entry->type, it->second)) {
          to_apply.push_back(PendingEnvApply{.entry = entry, .value = *parsed});
        }
      }
    }
  }

  for (const auto& item : to_apply) {
    item.entry->ApplyValue(item.value, CVarSource::kEnv);
  }

  return matched;
}

CliParseResult CVarRegistry::ParseCommandLine(int argc, const char* const* argv) {
  std::vector<std::string_view> args;
  if (argc > 1 && argv != nullptr) {
    args.reserve(static_cast<std::size_t>(argc - 1));
    for (int i = 1; i < argc; ++i) {
      if (argv[i] != nullptr) {
        args.emplace_back(argv[i]);
      }
    }
  }
  return ParseCommandLine(std::span<const std::string_view>(args));
}

CliParseResult CVarRegistry::ParseCommandLine(std::span<const std::string_view> args) {
  CliParseResult result{};

  struct PendingCliApply {
    std::shared_ptr<detail::CVarEntry> entry;
    CVarValue value;
  };
  std::vector<PendingCliApply> to_apply;

  {
    std::scoped_lock lock(mutex_);

    bool positional_only = false;
    for (std::size_t i = 0; i < args.size(); ++i) {
      const std::string_view arg = args[i];
      if (positional_only) {
        result.positional_args.emplace_back(arg);
        continue;
      }
      if (arg == "--") {
        positional_only = true;
        continue;
      }
      if (!arg.starts_with("--") || arg.size() == 2U) {
        result.positional_args.emplace_back(arg);
        continue;
      }

      const std::string_view body = arg.substr(2U);
      std::string raw_key;
      std::string raw_value;
      bool has_explicit_value = false;

      const auto eq = body.find('=');
      if (eq != std::string_view::npos) {
        raw_key = NormalizeKey(body.substr(0U, eq));
        raw_value = std::string(body.substr(eq + 1U));
        has_explicit_value = true;
      } else if (body.starts_with("no-") && body.size() > 3U) {
        raw_key = NormalizeKey(body.substr(3U));
        raw_value = "false";
        has_explicit_value = true;
      } else {
        raw_key = NormalizeKey(body);
        bool ambiguous = false;
        const auto existing = ResolveKeyLocked(raw_key, /*allow_leaf_match=*/true, &ambiguous);
        const bool has_next = (i + 1U < args.size()) && !args[i + 1U].starts_with("--");

        if (existing && existing->type == CVarType::kBool) {
          if (has_next && IsBoolLiteral(args[i + 1U])) {
            raw_value = std::string(args[++i]);
          } else {
            raw_value = "true";
          }
          has_explicit_value = true;
        } else if (has_next) {
          raw_value = std::string(args[++i]);
          has_explicit_value = true;
        } else {
          raw_value = "true";
          has_explicit_value = true;
        }
      }

      if (raw_key.empty() || !has_explicit_value) {
        result.errors.push_back("Malformed CLI flag: " + std::string(arg));
        continue;
      }

      pending_cli_[raw_key] = raw_value;

      bool ambiguous = false;
      const auto entry = ResolveKeyLocked(raw_key, /*allow_leaf_match=*/true, &ambiguous);
      if (ambiguous) {
        std::string err_msg = "Ambiguous CLI flag '--";
        err_msg.append(raw_key);
        err_msg.append("'; specify '--<section>.");
        err_msg.append(raw_key);
        err_msg.push_back('\'');
        result.errors.push_back(std::move(err_msg));
        continue;
      }

      if (!entry) {
        ++result.pending_count;
        continue;
      }

      const auto parsed = ParseValueString(entry->type, raw_value);
      if (!parsed.has_value()) {
        std::string err_msg = "Invalid value '";
        err_msg.append(raw_value);
        err_msg.append("' for CVar '");
        err_msg.append(entry->full_name);
        err_msg.append("' (expected ");
        err_msg.append(CVarTypeName(entry->type));
        err_msg.push_back(')');
        result.errors.push_back(std::move(err_msg));
        continue;
      }

      to_apply.push_back(PendingCliApply{.entry = entry, .value = *parsed});
    }
  }

  for (const auto& item : to_apply) {
    if (item.entry->ApplyValue(item.value, CVarSource::kCli)) {
      ++result.applied_count;
    }
  }

  return result;
}

std::size_t CVarRegistry::ClearLayer(CVarSource source) {
  std::vector<std::shared_ptr<detail::CVarEntry>> all_entries;
  {
    std::scoped_lock lock(mutex_);
    switch (source) {
      case CVarSource::kGlobalToml:
        pending_global_toml_.clear();
        break;
      case CVarSource::kProfileToml:
        pending_profile_toml_.clear();
        break;
      case CVarSource::kEnv:
        pending_env_.clear();
        break;
      case CVarSource::kCli:
        pending_cli_.clear();
        break;
      case CVarSource::kDefault:
      case CVarSource::kRuntimeOverride:
        break;
    }
    all_entries.reserve(entries_.size());
    for (const auto& [key, entry] : entries_) {
      (void)key;
      all_entries.push_back(entry);
    }
  }

  std::size_t cleared_count = 0U;
  for (const auto& entry : all_entries) {
    if (entry && entry->ClearLayer(source)) {
      ++cleared_count;
    }
  }
  return cleared_count;
}

bool CVarRegistry::ClearEntryLayer(std::string_view full_name, CVarSource source) {
  const std::string key = NormalizeKey(full_name);
  std::shared_ptr<detail::CVarEntry> entry;
  bool erased_pending = false;
  {
    std::scoped_lock lock(mutex_);
    switch (source) {
      case CVarSource::kGlobalToml:
        erased_pending = (pending_global_toml_.erase(key) > 0U);
        break;
      case CVarSource::kProfileToml:
        erased_pending = (pending_profile_toml_.erase(key) > 0U);
        break;
      case CVarSource::kEnv:
        erased_pending = (pending_env_.erase(ToEnvVarName(key, env_prefix_)) > 0U);
        break;
      case CVarSource::kCli:
        erased_pending = (pending_cli_.erase(key) > 0U);
        break;
      case CVarSource::kDefault:
      case CVarSource::kRuntimeOverride:
        break;
    }
    entry = ResolveKeyLocked(key, /*allow_leaf_match=*/false);
  }
  if (entry) {
    return entry->ClearLayer(source) || erased_pending;
  }
  return erased_pending;
}

void CVarRegistry::ResetForTesting() {
  std::scoped_lock lock(mutex_);
  entries_.clear();
  pending_global_toml_.clear();
  pending_profile_toml_.clear();
  pending_env_.clear();
  pending_cli_.clear();
  env_prefix_ = "XELLO_";
}

}  // namespace xello::base
