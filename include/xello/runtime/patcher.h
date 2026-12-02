// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace xello::memory {
class Memory;
}  // namespace xello::memory

namespace xello::runtime {

enum class PatchValueType : std::uint8_t {
  kBe8 = 0,
  kBe16 = 1,
  kBe32 = 2,
  kBe64 = 3,
  kF32 = 4,
  kF64 = 5,
  kString = 6,
};

using PatchValue = std::variant<std::uint8_t, std::uint16_t, std::uint32_t, std::uint64_t, float,
                                double, std::string>;

struct PatchDataEntry {
  PatchValueType type = PatchValueType::kBe32;
  std::uint32_t address = 0U;
  PatchValue value{std::uint32_t{0U}};

  [[nodiscard]] std::size_t ByteSize() const noexcept;
};

struct PatchEntry {
  std::string name;
  std::string desc;
  std::string author;
  bool default_enabled = false;
  bool is_enabled = false;
  bool has_user_override = false;
  std::vector<PatchDataEntry> entries;
};

struct TitlePatchMetadata {
  std::string name;
  std::string desc;
  std::string author;
  std::string source_file;
  std::uint32_t entry_count = 0U;
  bool default_enabled = false;
  bool is_enabled = false;
  bool has_user_override = false;
};

// Persists per-title user patch toggle overrides under
// `<overrides_dir>/<TITLE_ID>.patch_overrides.toml` without ever mutating bundled
// `patches/*.patch.toml` files on disk.
class PatchUserOverrideStore {
 public:
  using OverrideMap = std::unordered_map<std::string, bool>;

  [[nodiscard]] static std::filesystem::path OverrideFilePath(
      const std::filesystem::path& overrides_dir, std::uint32_t title_id);

  [[nodiscard]] static OverrideMap LoadOverrides(const std::filesystem::path& overrides_dir,
                                                 std::uint32_t title_id);

  [[nodiscard]] static bool SetPatchEnabled(const std::filesystem::path& overrides_dir,
                                            std::uint32_t title_id, std::string_view patch_name,
                                            bool enabled);

  [[nodiscard]] static bool ResetOverrides(const std::filesystem::path& overrides_dir,
                                           std::uint32_t title_id);
};

struct PatchFile {
  std::string title_name;
  std::uint32_t title_id = 0U;
  // Normalized uppercase hex strings (without "0x"); empty means match any hash for title_id.
  std::vector<std::string> hashes;
  std::filesystem::path source_path;
  std::vector<PatchEntry> patches;

  [[nodiscard]] bool MatchesTitle(std::uint32_t candidate_title_id,
                                  std::string_view candidate_hash = {}) const noexcept;
};

struct PatchLoadResult {
  bool ok = false;
  std::size_t patches_loaded = 0U;
  std::string error_message;
};

struct PatchDirectoryLoadResult {
  bool ok = false;
  std::size_t files_loaded = 0U;
  std::size_t files_failed = 0U;
  std::size_t patches_loaded = 0U;
  std::vector<std::string> errors;
};

struct PatchApplyResult {
  std::size_t patches_evaluated = 0U;
  std::size_t patches_applied = 0U;
  std::size_t patches_skipped_disabled = 0U;
  std::size_t patches_failed = 0U;
  std::size_t entries_written = 0U;
  std::size_t bytes_written = 0U;
  std::vector<std::string> applied_patch_names;
  std::vector<std::string> errors;
};

// Load-time TOML binary patcher matching Xenia Canary's *.patch.toml schema.
// Validates guest address bounds atomically per [[patch]] before writing big-endian bytes into
// xello::memory::Memory and records applied patch counts & bytes for runtime telemetry.
class Patcher {
 public:
  Patcher() = default;
  ~Patcher() = default;

  PatchLoadResult LoadFile(const std::filesystem::path& path);
  PatchLoadResult LoadString(std::string_view toml_text, std::string source_name = "<memory>");
  PatchDirectoryLoadResult LoadDirectory(const std::filesystem::path& patches_dir);
  PatchDirectoryLoadResult LoadDirectoryWithOverrides(const std::filesystem::path& patches_dir,
                                                      const std::filesystem::path& overrides_dir);

  // Applies user patch enable/disable overrides from
  // `<overrides_dir>/<TITLE_ID>.patch_overrides.toml` onto currently loaded patches (resetting any
  // non-overridden patch back to `default_enabled`). Returns the number of patch entries modified
  // by user overrides.
  std::size_t ApplyUserOverrides(const std::filesystem::path& overrides_dir);

  PatchApplyResult ApplyPatchesForTitle(xello::memory::Memory& memory, std::uint32_t title_id,
                                        std::string_view module_hash = {});

  // Discovers all patches targeting `title_id` under `patches_dir`, merging effective state from
  // `overrides_dir` while preserving bundled `default_enabled` metadata. When `module_hash` is
  // empty, returns all patches matching `title_id` regardless of optional hash pinning.
  [[nodiscard]] static std::vector<TitlePatchMetadata> QueryTitlePatches(
      const std::filesystem::path& patches_dir, const std::filesystem::path& overrides_dir,
      std::uint32_t title_id, std::string_view module_hash = {});

  void Clear();

  [[nodiscard]] const std::vector<PatchFile>& patch_files() const noexcept { return patch_files_; }
  [[nodiscard]] std::size_t loaded_file_count() const noexcept { return patch_files_.size(); }
  [[nodiscard]] std::uint64_t applied_patch_count() const noexcept { return applied_patch_count_; }
  [[nodiscard]] std::uint64_t applied_entry_count() const noexcept { return applied_entry_count_; }
  [[nodiscard]] std::uint64_t applied_bytes_count() const noexcept { return applied_bytes_count_; }

  [[nodiscard]] static std::string NormalizeHash(std::string_view raw_hash);

 private:
  std::vector<PatchFile> patch_files_;
  std::uint64_t applied_patch_count_ = 0U;
  std::uint64_t applied_entry_count_ = 0U;
  std::uint64_t applied_bytes_count_ = 0U;
};

}  // namespace xello::runtime
