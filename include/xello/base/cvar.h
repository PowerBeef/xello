// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

namespace xello::base {

enum class CVarType : std::uint8_t {
  kBool = 0,
  kInt64 = 1,
  kUint64 = 2,
  kDouble = 3,
  kString = 4,
};

// Strictly ordered precedence tiers (higher numeric value wins):
//   RuntimeOverride > CLI > Env > Profile TOML > Global TOML > Default.
enum class CVarSource : std::uint8_t {
  kDefault = 0,
  kGlobalToml = 1,
  kProfileToml = 2,
  kEnv = 3,
  kCli = 4,
  kRuntimeOverride = 5,
};

inline constexpr std::size_t cvar_source_count = 6U;

using CVarValue = std::variant<bool, std::int64_t, std::uint64_t, double, std::string>;

template <typename T>
concept CVarSupportedType =
    std::same_as<T, bool> || std::same_as<T, std::int64_t> || std::same_as<T, std::uint64_t> ||
    std::same_as<T, double> || std::same_as<T, std::string>;

[[nodiscard]] constexpr std::string_view CVarTypeName(CVarType type) noexcept {
  switch (type) {
    case CVarType::kBool:
      return "bool";
    case CVarType::kInt64:
      return "int64";
    case CVarType::kUint64:
      return "uint64";
    case CVarType::kDouble:
      return "double";
    case CVarType::kString:
      return "string";
  }
  return "unknown";
}

[[nodiscard]] constexpr std::string_view CVarSourceName(CVarSource source) noexcept {
  switch (source) {
    case CVarSource::kDefault:
      return "default";
    case CVarSource::kGlobalToml:
      return "global_toml";
    case CVarSource::kProfileToml:
      return "profile_toml";
    case CVarSource::kEnv:
      return "env";
    case CVarSource::kCli:
      return "cli";
    case CVarSource::kRuntimeOverride:
      return "runtime";
  }
  return "default";
}

template <CVarSupportedType T>
[[nodiscard]] constexpr CVarType CVarTypeOf() noexcept {
  if constexpr (std::same_as<T, bool>) {
    return CVarType::kBool;
  } else if constexpr (std::same_as<T, std::int64_t>) {
    return CVarType::kInt64;
  } else if constexpr (std::same_as<T, std::uint64_t>) {
    return CVarType::kUint64;
  } else if constexpr (std::same_as<T, double>) {
    return CVarType::kDouble;
  } else {
    return CVarType::kString;
  }
}

struct CVarSnapshot {
  std::string full_name;
  std::string section;
  std::string name;
  std::string description;
  CVarType type = CVarType::kBool;
  CVarSource source = CVarSource::kDefault;
  CVarValue value{false};
  CVarValue default_value{false};
};

struct TomlLoadResult {
  bool ok = false;
  std::size_t entries_loaded = 0;
  std::size_t applied_count = 0;
  std::size_t pending_count = 0;
  std::string error_message;
};

struct CliParseResult {
  std::size_t applied_count = 0;
  std::size_t pending_count = 0;
  std::vector<std::string> positional_args;
  std::vector<std::string> errors;
};

using CVarChangeCallback = std::function<void(const CVarSnapshot&)>;

namespace detail {

struct CVarEntry {
  std::string full_name;
  std::string section;
  std::string name;
  std::string description;
  CVarType type = CVarType::kBool;

  mutable std::mutex mutex;
  CVarValue value{false};
  CVarValue default_value{false};
  std::array<std::optional<CVarValue>, cvar_source_count> layers{};
  std::atomic<std::uint8_t> source{static_cast<std::uint8_t>(CVarSource::kDefault)};

  // Lock-free relaxed mirrors for hot scalar reads.
  std::atomic<bool> cached_bool{false};
  std::atomic<std::int64_t> cached_int64{0};
  std::atomic<std::uint64_t> cached_uint64{0};
  std::atomic<double> cached_double{0.0};

  std::vector<CVarChangeCallback> callbacks;

  void SyncScalarCacheLocked() noexcept;
  bool RecomputeEffectiveLocked();
  [[nodiscard]] CVarSnapshot SnapshotLocked() const;
  bool ApplyValue(const CVarValue& new_value, CVarSource new_source);
  bool ClearLayer(CVarSource layer_source);
  void ResetToDefault();
};

}  // namespace detail

// Typed, thread-safe handle to a registered CVar inside a CVarRegistry.
template <CVarSupportedType T>
class CVar {
 public:
  CVar() = default;
  explicit CVar(std::shared_ptr<detail::CVarEntry> entry) noexcept : entry_(std::move(entry)) {}

  [[nodiscard]] bool IsValid() const noexcept { return entry_ != nullptr; }

  [[nodiscard]] T Get() const {
    if (!entry_) {
      return T{};
    }
    if constexpr (std::same_as<T, bool>) {
      return entry_->cached_bool.load(std::memory_order_relaxed);
    } else if constexpr (std::same_as<T, std::int64_t>) {
      return entry_->cached_int64.load(std::memory_order_relaxed);
    } else if constexpr (std::same_as<T, std::uint64_t>) {
      return entry_->cached_uint64.load(std::memory_order_relaxed);
    } else if constexpr (std::same_as<T, double>) {
      return entry_->cached_double.load(std::memory_order_relaxed);
    } else {
      std::scoped_lock lock(entry_->mutex);
      return std::get<std::string>(entry_->value);
    }
  }

  bool Set(T value, CVarSource source = CVarSource::kRuntimeOverride) {
    if (!entry_) {
      return false;
    }
    return entry_->ApplyValue(CVarValue{std::move(value)}, source);
  }

  [[nodiscard]] T DefaultValue() const {
    if (!entry_) {
      return T{};
    }
    std::scoped_lock lock(entry_->mutex);
    return std::get<T>(entry_->default_value);
  }

  [[nodiscard]] CVarSource Source() const noexcept {
    if (!entry_) {
      return CVarSource::kDefault;
    }
    return static_cast<CVarSource>(entry_->source.load(std::memory_order_acquire));
  }

  [[nodiscard]] std::string_view FullName() const noexcept {
    return entry_ ? std::string_view(entry_->full_name) : std::string_view{};
  }

  [[nodiscard]] std::string_view Section() const noexcept {
    return entry_ ? std::string_view(entry_->section) : std::string_view{};
  }

  [[nodiscard]] std::string_view Name() const noexcept {
    return entry_ ? std::string_view(entry_->name) : std::string_view{};
  }

  [[nodiscard]] std::string_view Description() const noexcept {
    return entry_ ? std::string_view(entry_->description) : std::string_view{};
  }

  bool ClearLayer(CVarSource source) { return entry_ ? entry_->ClearLayer(source) : false; }

  void ResetToDefault() {
    if (entry_) {
      entry_->ResetToDefault();
    }
  }

  void AddChangeCallback(CVarChangeCallback callback) {
    if (!entry_ || !callback) {
      return;
    }
    std::scoped_lock lock(entry_->mutex);
    entry_->callbacks.push_back(std::move(callback));
  }

 private:
  std::shared_ptr<detail::CVarEntry> entry_;
};

// Centralized typed CVar registry supporting late registration and strict precedence:
//   CLI flags (--section.name=val / --name=val) > Env vars (XELLO_SECTION_NAME) >
//   Profile TOML > Global TOML (config/default.config.toml) > Defaults.
class CVarRegistry {
 public:
  CVarRegistry() = default;

  [[nodiscard]] static CVarRegistry& Instance();

  // Converts a canonical CVar full name (e.g. "memory.protect_zero") into its
  // environment variable name (e.g. "XELLO_MEMORY_PROTECT_ZERO").
  [[nodiscard]] static std::string ToEnvVarName(std::string_view full_name,
                                                std::string_view prefix = "XELLO_");

  // Parses a string into a typed CVarValue for the requested type.
  [[nodiscard]] static std::optional<CVarValue> ParseValueString(CVarType type,
                                                                 std::string_view text);

  template <CVarSupportedType T>
  CVar<T> Register(std::string_view section, std::string_view name, T default_value,
                   std::string_view description = {}) {
    auto entry = RegisterImpl(section, name, CVarTypeOf<T>(), CVarValue{std::move(default_value)},
                              description);
    return CVar<T>(std::move(entry));
  }

  template <CVarSupportedType T>
  CVar<T> Register(std::string_view full_name, T default_value, std::string_view description = {}) {
    const auto dot = full_name.find('.');
    if (dot != std::string_view::npos) {
      return Register<T>(full_name.substr(0U, dot), full_name.substr(dot + 1U),
                         std::move(default_value), description);
    }
    return Register<T>(std::string_view{}, full_name, std::move(default_value), description);
  }

  [[nodiscard]] std::optional<CVarSnapshot> Find(std::string_view full_name) const;
  [[nodiscard]] std::vector<CVarSnapshot> ListAll() const;

  template <CVarSupportedType T>
  [[nodiscard]] std::optional<T> Get(std::string_view full_name) const {
    const auto snapshot = Find(full_name);
    if (!snapshot || snapshot->type != CVarTypeOf<T>()) {
      return std::nullopt;
    }
    return std::get<T>(snapshot->value);
  }

  template <CVarSupportedType T>
  bool Set(std::string_view full_name, T value, CVarSource source = CVarSource::kRuntimeOverride) {
    return SetValueImpl(full_name, CVarValue{std::move(value)}, source);
  }

  bool SetFromString(std::string_view full_name, std::string_view value_text,
                     CVarSource source = CVarSource::kRuntimeOverride);

  TomlLoadResult LoadTomlFile(const std::filesystem::path& path,
                              CVarSource source = CVarSource::kGlobalToml);
  TomlLoadResult LoadTomlString(std::string_view toml_text,
                                CVarSource source = CVarSource::kGlobalToml);

  // Scans the current process environment for prefix-matched variables (default "XELLO_").
  std::size_t LoadFromEnvironment(std::string_view prefix = "XELLO_");
  // Hermetic overload for deterministic tests or synthetic environments.
  std::size_t LoadFromEnvironmentMap(const std::unordered_map<std::string, std::string>& env,
                                     std::string_view prefix = "XELLO_");

  CliParseResult ParseCommandLine(int argc, const char* const* argv);
  CliParseResult ParseCommandLine(std::span<const std::string_view> args);

  // Clears `source` across every registered CVar entry (recomputing each entry's effective value
  // and source from remaining lower layers and invoking change callbacks outside locks when the
  // effective value changes) AND clears the corresponding pending map for late registrations.
  // Returns the number of registered entries that had an active value in `source`.
  std::size_t ClearLayer(CVarSource source);

  // Clears `source` on a single entry (and removes any matching pending entry for `source`).
  bool ClearEntryLayer(std::string_view full_name, CVarSource source);

  void ResetForTesting();

 private:
  struct PendingTomlValue {
    CVarValue value;
    CVarSource source = CVarSource::kGlobalToml;
  };

  std::shared_ptr<detail::CVarEntry> RegisterImpl(std::string_view section, std::string_view name,
                                                  CVarType type, CVarValue default_value,
                                                  std::string_view description);
  bool SetValueImpl(std::string_view full_name, const CVarValue& value, CVarSource source);
  void ApplyPendingLocked(const std::shared_ptr<detail::CVarEntry>& entry);
  [[nodiscard]] std::shared_ptr<detail::CVarEntry> ResolveKeyLocked(
      std::string_view normalized_key, bool allow_leaf_match, bool* out_ambiguous = nullptr) const;

  mutable std::mutex mutex_;
  std::string env_prefix_ = "XELLO_";
  std::unordered_map<std::string, std::shared_ptr<detail::CVarEntry>> entries_;
  std::unordered_map<std::string, PendingTomlValue> pending_global_toml_;
  std::unordered_map<std::string, PendingTomlValue> pending_profile_toml_;
  // Keyed by exact uppercase environment variable name (e.g. "XELLO_MEMORY_PROTECT_ZERO").
  std::unordered_map<std::string, std::string> pending_env_;
  // Keyed by normalized CLI flag name ("section.name" or bare "name").
  std::unordered_map<std::string, std::string> pending_cli_;
};

}  // namespace xello::base

#define XELLO_DEFINE_CVAR(type, section, name, default_val, description)                     \
  ::xello::base::CVar<type> cvar_##section##_##name =                                        \
      ::xello::base::CVarRegistry::Instance().Register<type>(#section, #name, (default_val), \
                                                             (description))

#define XELLO_DECLARE_CVAR(type, section, name) \
  extern ::xello::base::CVar<type> cvar_##section##_##name

#define XELLO_DEFINE_CVAR_BOOL(section, name, default_val, description) \
  XELLO_DEFINE_CVAR(bool, section, name, default_val, description)

#define XELLO_DEFINE_CVAR_INT64(section, name, default_val, description) \
  XELLO_DEFINE_CVAR(std::int64_t, section, name, default_val, description)

#define XELLO_DEFINE_CVAR_UINT64(section, name, default_val, description) \
  XELLO_DEFINE_CVAR(std::uint64_t, section, name, default_val, description)

#define XELLO_DEFINE_CVAR_DOUBLE(section, name, default_val, description) \
  XELLO_DEFINE_CVAR(double, section, name, default_val, description)

#define XELLO_DEFINE_CVAR_STRING(section, name, default_val, description) \
  XELLO_DEFINE_CVAR(std::string, section, name, default_val, description)
