// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/runtime/patcher.h"

#include "xello/memory/dirty_tracker.h"
#include "xello/memory/memory.h"
#include "xello/runtime/title_profile.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <toml++/toml.hpp>
#include <unistd.h>
#include <utility>

namespace xello::runtime {

namespace {

std::atomic<std::uint64_t> g_override_write_seq{0ULL};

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

bool HasPatchTomlSuffix(const std::filesystem::path& path) {
  const std::string lower_name = ToLowerAscii(path.filename().string());
  return lower_name.ends_with(".patch.toml");
}

std::optional<std::uint64_t> ParseHexUint64(std::string_view text) noexcept {
  std::string_view digits = TrimAscii(text);
  if (digits.size() >= 2U && digits[0U] == '0' && (digits[1U] == 'x' || digits[1U] == 'X')) {
    digits.remove_prefix(2U);
  }
  if (digits.empty() || digits.size() > 16U) {
    return std::nullopt;
  }

  std::uint64_t value = 0ULL;
  const char* begin = digits.data();
  const char* end = digits.data() + digits.size();
  const auto [ptr, ec] = std::from_chars(begin, end, value, 16);
  if (ec != std::errc{} || ptr != end) {
    return std::nullopt;
  }
  return value;
}

std::optional<std::uint32_t> ParseAddressNode(const toml::node& node) noexcept {
  if (const auto* ival = node.as_integer()) {
    const std::int64_t raw = ival->get();
    if (raw < 0 || std::cmp_greater(raw, std::numeric_limits<std::uint32_t>::max())) {
      return std::nullopt;
    }
    return static_cast<std::uint32_t>(raw);
  }
  if (const auto* sval = node.as_string()) {
    const auto parsed = ParseHexUint64(sval->get());
    if (!parsed.has_value() || *parsed > std::numeric_limits<std::uint32_t>::max()) {
      return std::nullopt;
    }
    return static_cast<std::uint32_t>(*parsed);
  }
  return std::nullopt;
}

template <typename UnsignedT>
std::optional<UnsignedT> ParseIntegerPatchValue(const toml::node& node) noexcept {
  if (const auto* ival = node.as_integer()) {
    const std::int64_t raw = ival->get();
    if constexpr (sizeof(UnsignedT) == 8U) {
      return static_cast<std::uint64_t>(raw);
    } else {
      constexpr auto min_signed =
          -static_cast<std::int64_t>(std::uint64_t{1U} << ((sizeof(UnsignedT) * 8U) - 1U));
      if (raw < min_signed || std::cmp_greater(raw, std::numeric_limits<UnsignedT>::max())) {
        return std::nullopt;
      }
      return static_cast<UnsignedT>(raw);
    }
  }
  if (const auto* sval = node.as_string()) {
    const auto parsed = ParseHexUint64(sval->get());
    if (!parsed.has_value() || *parsed > std::numeric_limits<UnsignedT>::max()) {
      return std::nullopt;
    }
    return static_cast<UnsignedT>(*parsed);
  }
  return std::nullopt;
}

std::optional<double> ParseFloatingPatchValue(const toml::node& node) noexcept {
  if (const auto* fval = node.as_floating_point()) {
    return fval->get();
  }
  if (const auto* ival = node.as_integer()) {
    return static_cast<double>(ival->get());
  }
  return std::nullopt;
}

bool ParseTypedDataArray(const toml::table& patch_table, std::string_view key, PatchValueType type,
                         std::vector<PatchDataEntry>& out_entries, std::string& error_out) {
  const auto* node = patch_table.get(key);
  if (node == nullptr) {
    return true;
  }

  const auto* arr = node->as_array();
  if (arr == nullptr) {
    error_out = "Patch field '" + std::string(key) + "' must be an array of tables";
    return false;
  }

  for (const auto& elem : *arr) {
    const auto* item = elem.as_table();
    if (item == nullptr) {
      error_out = "Entries in 'patch." + std::string(key) + "' must be TOML tables";
      return false;
    }

    const auto* addr_node = item->get("address");
    const auto* val_node = item->get("value");
    if (addr_node == nullptr || val_node == nullptr) {
      error_out = "Entry in 'patch." + std::string(key) + "' requires both 'address' and 'value'";
      return false;
    }

    const auto addr = ParseAddressNode(*addr_node);
    if (!addr.has_value()) {
      error_out = "Invalid 32-bit guest 'address' in 'patch." + std::string(key) + "'";
      return false;
    }

    PatchDataEntry entry{};
    entry.type = type;
    entry.address = *addr;

    switch (type) {
      case PatchValueType::kBe8: {
        const auto val = ParseIntegerPatchValue<std::uint8_t>(*val_node);
        if (!val.has_value()) {
          error_out = "Invalid 'be8' value in patch";
          return false;
        }
        entry.value = *val;
        break;
      }
      case PatchValueType::kBe16: {
        const auto val = ParseIntegerPatchValue<std::uint16_t>(*val_node);
        if (!val.has_value()) {
          error_out = "Invalid 'be16' value in patch";
          return false;
        }
        entry.value = *val;
        break;
      }
      case PatchValueType::kBe32: {
        const auto val = ParseIntegerPatchValue<std::uint32_t>(*val_node);
        if (!val.has_value()) {
          error_out = "Invalid 'be32' value in patch";
          return false;
        }
        entry.value = *val;
        break;
      }
      case PatchValueType::kBe64: {
        const auto val = ParseIntegerPatchValue<std::uint64_t>(*val_node);
        if (!val.has_value()) {
          error_out = "Invalid 'be64' value in patch";
          return false;
        }
        entry.value = *val;
        break;
      }
      case PatchValueType::kF32: {
        const auto val = ParseFloatingPatchValue(*val_node);
        if (!val.has_value()) {
          error_out = "Invalid 'f32' value in patch";
          return false;
        }
        entry.value = static_cast<float>(*val);
        break;
      }
      case PatchValueType::kF64: {
        const auto val = ParseFloatingPatchValue(*val_node);
        if (!val.has_value()) {
          error_out = "Invalid 'f64' value in patch";
          return false;
        }
        entry.value = *val;
        break;
      }
      case PatchValueType::kString: {
        const auto* sval = val_node->as_string();
        if (sval == nullptr) {
          error_out = "Invalid 'string' value in patch";
          return false;
        }
        entry.value = sval->get();
        break;
      }
    }

    out_entries.push_back(std::move(entry));
  }

  return true;
}

bool ValidateAddressBounds(const xello::memory::Memory& memory, std::uint32_t address,
                           std::size_t byte_size, std::string& reason_out) {
  if (byte_size == 0U) {
    return true;
  }

  const std::uint64_t start = address;
  const std::uint64_t end = start + byte_size;
  if (end > xello::memory::virtual_address_space_size || end < start) {
    reason_out = "Patch range overflows 32-bit guest address space";
    return false;
  }

  const std::uint64_t first_page = start & ~static_cast<std::uint64_t>(0xFFFU);
  const std::uint64_t last_page = (end - 1ULL) & ~static_cast<std::uint64_t>(0xFFFU);

  const auto* expected_heap = memory.LookupHeap(static_cast<std::uint32_t>(first_page));
  if (expected_heap == nullptr) {
    reason_out = "Patch address falls in unmapped or MMIO region";
    return false;
  }

  const auto& shadow = memory.shadow_page_table();
  for (std::uint64_t page = first_page; page <= last_page;
       page += xello::memory::guest_page_size_4k) {
    const auto page_addr = static_cast<std::uint32_t>(page);
    if (memory.LookupHeap(page_addr) != expected_heap) {
      reason_out = "Patch range crosses guest heap boundary or enters MMIO";
      return false;
    }

    const auto sp = shadow.LoadAddress(page_addr);
    if (!sp.IsAllocated() || sp.IsGuard()) {
      reason_out = "Patch target page is unallocated or guarded";
      return false;
    }
  }

  return true;
}

void WritePatchEntryToMemory(xello::memory::Memory& memory, const PatchDataEntry& entry) {
  const std::size_t byte_size = entry.ByteSize();
  if (byte_size == 0U) {
    return;
  }

  // Temporarily elevate write protection on read-only/execute-read VirtualHeap pages (e.g. XEX2
  // .text pages at 0x82000000), restoring exact original permissions immediately after patching.
  // Never call Protect() on physical mirrors (>= 0xA0000000), which are permanently RW.
  struct SavedPageAccess {
    std::uint32_t page_addr = 0U;
    xello::memory::PageAccess original_access = xello::memory::PageAccess::kNoAccess;
  };
  std::vector<SavedPageAccess> elevated_pages;

  if (!xello::memory::Memory::IsPhysicalMirrorAddress(entry.address)) {
    const std::uint64_t first_page =
        static_cast<std::uint64_t>(entry.address) & ~static_cast<std::uint64_t>(0xFFFU);
    const std::uint64_t last_page = (static_cast<std::uint64_t>(entry.address) + byte_size - 1ULL) &
                                    ~static_cast<std::uint64_t>(0xFFFU);
    const auto& shadow = memory.shadow_page_table();
    for (std::uint64_t page = first_page; page <= last_page;
         page += xello::memory::guest_page_size_4k) {
      const auto page_addr = static_cast<std::uint32_t>(page);
      const auto sp = shadow.LoadAddress(page_addr);
      if (!sp.IsWritable()) {
        const auto orig = sp.Access();
        const auto writable =
            xello::memory::CombinePageAccess(orig, xello::memory::PageAccess::kWriteOnly);
        if (memory.Protect(page_addr, xello::memory::guest_page_size_4k, writable)) {
          elevated_pages.push_back(
              SavedPageAccess{.page_addr = page_addr, .original_access = orig});
        }
      }
    }
  }

  switch (entry.type) {
    case PatchValueType::kBe8:
      memory.Write<std::uint8_t>(entry.address, std::get<std::uint8_t>(entry.value));
      break;
    case PatchValueType::kBe16:
      memory.Write<std::uint16_t>(entry.address, std::get<std::uint16_t>(entry.value));
      break;
    case PatchValueType::kBe32:
      memory.Write<std::uint32_t>(entry.address, std::get<std::uint32_t>(entry.value));
      break;
    case PatchValueType::kBe64:
      memory.Write<std::uint64_t>(entry.address, std::get<std::uint64_t>(entry.value));
      break;
    case PatchValueType::kF32:
      memory.Write<float>(entry.address, std::get<float>(entry.value));
      break;
    case PatchValueType::kF64:
      memory.Write<double>(entry.address, std::get<double>(entry.value));
      break;
    case PatchValueType::kString: {
      const auto& text = std::get<std::string>(entry.value);
      memory.CopyToGuest(entry.address, text.data(), text.size());
      break;
    }
  }

  for (const auto& saved : elevated_pages) {
    (void)memory.Protect(saved.page_addr, xello::memory::guest_page_size_4k, saved.original_access);
  }
}

bool EqualsNormalizedHash(std::string_view normalized_upper,
                          std::string_view raw_candidate) noexcept {
  std::string_view trimmed = TrimAscii(raw_candidate);
  if (trimmed.size() >= 2U && trimmed[0U] == '0' && (trimmed[1U] == 'x' || trimmed[1U] == 'X')) {
    trimmed.remove_prefix(2U);
  }
  if (normalized_upper.size() != trimmed.size()) {
    return false;
  }
  for (std::size_t i = 0U; i < normalized_upper.size(); ++i) {
    if (normalized_upper[i] !=
        static_cast<char>(std::toupper(static_cast<unsigned char>(trimmed[i])))) {
      return false;
    }
  }
  return true;
}

}  // namespace

std::size_t PatchDataEntry::ByteSize() const noexcept {
  switch (type) {
    case PatchValueType::kBe8:
      return 1U;
    case PatchValueType::kBe16:
      return 2U;
    case PatchValueType::kBe32:
    case PatchValueType::kF32:
      return 4U;
    case PatchValueType::kBe64:
    case PatchValueType::kF64:
      return 8U;
    case PatchValueType::kString:
      if (const auto* text = std::get_if<std::string>(&value)) {
        return text->size();
      }
      return 0U;
  }
  return 0U;
}

bool PatchFile::MatchesTitle(std::uint32_t candidate_title_id,
                             std::string_view candidate_hash) const noexcept {
  if (title_id == 0U || title_id != candidate_title_id) {
    return false;
  }
  if (hashes.empty()) {
    return true;
  }
  if (candidate_hash.empty()) {
    return false;
  }

  return std::ranges::any_of(hashes, [&](const std::string& h) noexcept {
    return EqualsNormalizedHash(h, candidate_hash);
  });
}

std::string Patcher::NormalizeHash(std::string_view raw_hash) {
  std::string_view trimmed = TrimAscii(raw_hash);
  if (trimmed.size() >= 2U && trimmed[0U] == '0' && (trimmed[1U] == 'x' || trimmed[1U] == 'X')) {
    trimmed.remove_prefix(2U);
  }
  std::string out;
  out.reserve(trimmed.size());
  for (const unsigned char ch : trimmed) {
    out.push_back(static_cast<char>(std::toupper(ch)));
  }
  return out;
}

PatchLoadResult Patcher::LoadFile(const std::filesystem::path& path) {
  PatchLoadResult result{};
  std::ifstream file(path, std::ios::in | std::ios::binary);
  if (!file.is_open()) {
    result.ok = false;
    result.error_message = "Failed to open patch file: " + path.string();
    return result;
  }

  std::ostringstream buffer;
  buffer << file.rdbuf();
  return LoadString(buffer.str(), path.string());
}

PatchLoadResult Patcher::LoadString(std::string_view toml_text, std::string source_name) {
  PatchLoadResult result{};
  toml::table root;
  try {
    root = toml::parse(toml_text);
  } catch (const toml::parse_error& err) {
    result.ok = false;
    result.error_message = source_name + ": " + std::string(err.description());
    return result;
  }

  PatchFile parsed_file{};
  parsed_file.source_path = std::move(source_name);

  if (const auto* name_node = root.get("title_name")) {
    const auto* sval = name_node->as_string();
    if (sval == nullptr) {
      result.error_message = "Patch field 'title_name' must be a string";
      return result;
    }
    parsed_file.title_name = sval->get();
  }

  const auto* id_node = root.get("title_id");
  if (id_node == nullptr) {
    result.error_message = "Patch file missing required 'title_id'";
    return result;
  }
  if (const auto* sval = id_node->as_string()) {
    const auto parsed_id = TitleProfile::ParseTitleId(sval->get());
    if (!parsed_id.has_value()) {
      result.error_message = "Invalid hex 'title_id' in patch file: " + sval->get();
      return result;
    }
    parsed_file.title_id = *parsed_id;
  } else if (const auto* ival = id_node->as_integer()) {
    const std::int64_t raw = ival->get();
    if (raw < 0 || std::cmp_greater(raw, std::numeric_limits<std::uint32_t>::max())) {
      result.error_message = "Integer 'title_id' out of 32-bit range in patch file";
      return result;
    }
    parsed_file.title_id = static_cast<std::uint32_t>(raw);
  } else {
    result.error_message = "Patch field 'title_id' must be a hex string or 32-bit integer";
    return result;
  }

  if (const auto* hash_node = root.get("hash")) {
    if (const auto* sval = hash_node->as_string()) {
      const std::string norm = NormalizeHash(sval->get());
      if (!norm.empty()) {
        parsed_file.hashes.push_back(norm);
      }
    } else if (const auto* arr = hash_node->as_array()) {
      for (const auto& item : *arr) {
        const auto* elem_str = item.as_string();
        if (elem_str == nullptr) {
          result.error_message = "Patch 'hash' array entries must be strings";
          return result;
        }
        const std::string norm = NormalizeHash(elem_str->get());
        if (!norm.empty()) {
          parsed_file.hashes.push_back(norm);
        }
      }
    } else {
      result.error_message = "Patch field 'hash' must be a string or array of strings";
      return result;
    }
  }

  if (const auto* patches_node = root.get("patch")) {
    const auto* patches_arr = patches_node->as_array();
    if (patches_arr == nullptr) {
      result.error_message = "Patch field 'patch' must be an array of tables ([[patch]])";
      return result;
    }

    for (const auto& patch_elem : *patches_arr) {
      const auto* patch_table = patch_elem.as_table();
      if (patch_table == nullptr) {
        result.error_message = "Each [[patch]] entry must be a TOML table";
        return result;
      }

      PatchEntry patch{};
      if (const auto* pname = patch_table->get("name")) {
        if (const auto* sval = pname->as_string()) {
          patch.name = sval->get();
        }
      }
      if (const auto* pdesc = patch_table->get("desc")) {
        if (const auto* sval = pdesc->as_string()) {
          patch.desc = sval->get();
        }
      }
      if (const auto* pauthor = patch_table->get("author")) {
        if (const auto* sval = pauthor->as_string()) {
          patch.author = sval->get();
        }
      }
      if (const auto* penabled = patch_table->get("is_enabled")) {
        const auto* bval = penabled->as_boolean();
        if (bval == nullptr) {
          result.error_message = "Patch field 'is_enabled' must be a boolean";
          return result;
        }
        patch.default_enabled = bval->get();
        patch.is_enabled = patch.default_enabled;
      }
      patch.has_user_override = false;

      const bool parsed_ok = ParseTypedDataArray(*patch_table, "be8", PatchValueType::kBe8,
                                                 patch.entries, result.error_message) &&
                             ParseTypedDataArray(*patch_table, "be16", PatchValueType::kBe16,
                                                 patch.entries, result.error_message) &&
                             ParseTypedDataArray(*patch_table, "be32", PatchValueType::kBe32,
                                                 patch.entries, result.error_message) &&
                             ParseTypedDataArray(*patch_table, "be64", PatchValueType::kBe64,
                                                 patch.entries, result.error_message) &&
                             ParseTypedDataArray(*patch_table, "f32", PatchValueType::kF32,
                                                 patch.entries, result.error_message) &&
                             ParseTypedDataArray(*patch_table, "f64", PatchValueType::kF64,
                                                 patch.entries, result.error_message) &&
                             ParseTypedDataArray(*patch_table, "string", PatchValueType::kString,
                                                 patch.entries, result.error_message);
      if (!parsed_ok) {
        return result;
      }

      parsed_file.patches.push_back(std::move(patch));
    }
  }

  result.patches_loaded = parsed_file.patches.size();
  patch_files_.push_back(std::move(parsed_file));
  result.ok = true;
  return result;
}

PatchDirectoryLoadResult Patcher::LoadDirectory(const std::filesystem::path& patches_dir) {
  PatchDirectoryLoadResult result{};
  std::error_code ec;
  if (!std::filesystem::exists(patches_dir, ec) ||
      !std::filesystem::is_directory(patches_dir, ec)) {
    result.ok = false;
    result.errors.push_back("Patches directory does not exist: " + patches_dir.string());
    return result;
  }

  std::vector<std::filesystem::path> patch_paths;
  for (const auto& entry : std::filesystem::directory_iterator(patches_dir, ec)) {
    if (ec) {
      break;
    }
    if (entry.is_regular_file(ec) && HasPatchTomlSuffix(entry.path())) {
      patch_paths.push_back(entry.path());
    }
  }

  std::ranges::sort(patch_paths);

  for (const auto& path : patch_paths) {
    const PatchLoadResult load_res = LoadFile(path);
    if (load_res.ok) {
      ++result.files_loaded;
      result.patches_loaded += load_res.patches_loaded;
    } else {
      ++result.files_failed;
      result.errors.push_back(load_res.error_message);
    }
  }

  result.ok = (result.files_failed == 0U);
  return result;
}

std::filesystem::path PatchUserOverrideStore::OverrideFilePath(
    const std::filesystem::path& overrides_dir, std::uint32_t title_id) {
  if (overrides_dir.empty() || title_id == 0U) {
    return {};
  }
  return overrides_dir / (TitleProfile::FormatTitleId(title_id) + ".patch_overrides.toml");
}

PatchUserOverrideStore::OverrideMap PatchUserOverrideStore::LoadOverrides(
    const std::filesystem::path& overrides_dir, std::uint32_t title_id) {
  OverrideMap overrides;
  if (overrides_dir.empty() || title_id == 0U) {
    return overrides;
  }

  std::error_code ec;
  const std::string upper_hex = TitleProfile::FormatTitleId(title_id);
  std::filesystem::path candidate = overrides_dir / (upper_hex + ".patch_overrides.toml");
  if (!std::filesystem::exists(candidate, ec) || ec) {
    ec.clear();
    const std::filesystem::path lower_candidate =
        overrides_dir / (ToLowerAscii(upper_hex) + ".patch_overrides.toml");
    if (!std::filesystem::exists(lower_candidate, ec) || ec) {
      return overrides;
    }
    candidate = lower_candidate;
  }

  std::ifstream in(candidate, std::ios::in | std::ios::binary);
  if (!in.is_open()) {
    return overrides;
  }
  std::ostringstream ss;
  ss << in.rdbuf();

  toml::table root;
  try {
    root = toml::parse(ss.str());
  } catch (const toml::parse_error&) {
    return overrides;
  }

  if (const auto* overrides_node = root.get("overrides")) {
    if (const auto* overrides_tbl = overrides_node->as_table()) {
      for (const auto& [key, val] : *overrides_tbl) {
        if (const auto* bval = val.as_boolean()) {
          overrides.emplace(std::string(key.str()), bval->get());
        }
      }
    }
  }
  return overrides;
}

bool PatchUserOverrideStore::SetPatchEnabled(const std::filesystem::path& overrides_dir,
                                             std::uint32_t title_id, std::string_view patch_name,
                                             bool enabled) {
  if (overrides_dir.empty() || title_id == 0U || patch_name.empty()) {
    return false;
  }

  std::error_code ec;
  (void)std::filesystem::create_directories(overrides_dir, ec);
  if (ec) {
    return false;
  }

  OverrideMap overrides = LoadOverrides(overrides_dir, title_id);
  overrides[std::string(patch_name)] = enabled;

  const std::string hex = TitleProfile::FormatTitleId(title_id);
  toml::table overrides_tbl;
  for (const auto& [name, state] : overrides) {
    overrides_tbl.insert_or_assign(name, state);
  }

  toml::table root;
  root.insert_or_assign("title_id", hex);
  root.insert_or_assign("overrides", std::move(overrides_tbl));

  std::ostringstream rendered;
  rendered << "# User load-time patch overrides for " << hex
           << " (bundled patches/*.patch.toml are never modified)\n";
  rendered << root << "\n";
  const std::string payload = rendered.str();

  const std::filesystem::path final_path = OverrideFilePath(overrides_dir, title_id);
  const std::uint64_t seq = g_override_write_seq.fetch_add(1ULL, std::memory_order_relaxed);
  const std::filesystem::path tmp_path =
      overrides_dir /
      (hex + ".patch_overrides.toml.tmp." + std::to_string(::getpid()) + "." + std::to_string(seq));

  {
    std::ofstream out(tmp_path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
      return false;
    }
    out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    out.flush();
    if (!out.good()) {
      (void)std::filesystem::remove(tmp_path, ec);
      return false;
    }
  }

  std::filesystem::rename(tmp_path, final_path, ec);
  if (ec) {
    (void)std::filesystem::remove(tmp_path, ec);
    return false;
  }
  return true;
}

bool PatchUserOverrideStore::ResetOverrides(const std::filesystem::path& overrides_dir,
                                            std::uint32_t title_id) {
  if (overrides_dir.empty() || title_id == 0U) {
    return false;
  }

  const std::string upper_hex = TitleProfile::FormatTitleId(title_id);
  const std::filesystem::path upper_path = overrides_dir / (upper_hex + ".patch_overrides.toml");
  const std::filesystem::path lower_path =
      overrides_dir / (ToLowerAscii(upper_hex) + ".patch_overrides.toml");

  std::error_code ec;
  (void)std::filesystem::remove(upper_path, ec);
  if (ec) {
    return false;
  }
  if (lower_path != upper_path) {
    ec.clear();
    (void)std::filesystem::remove(lower_path, ec);
    if (ec) {
      return false;
    }
  }
  return true;
}

PatchDirectoryLoadResult Patcher::LoadDirectoryWithOverrides(
    const std::filesystem::path& patches_dir, const std::filesystem::path& overrides_dir) {
  PatchDirectoryLoadResult result = LoadDirectory(patches_dir);
  (void)ApplyUserOverrides(overrides_dir);
  return result;
}

std::size_t Patcher::ApplyUserOverrides(const std::filesystem::path& overrides_dir) {
  for (auto& patch_file : patch_files_) {
    for (auto& patch : patch_file.patches) {
      patch.is_enabled = patch.default_enabled;
      patch.has_user_override = false;
    }
  }

  if (overrides_dir.empty() || patch_files_.empty()) {
    return 0U;
  }

  std::unordered_map<std::uint32_t, PatchUserOverrideStore::OverrideMap> cache;
  std::size_t overridden_count = 0U;
  for (auto& patch_file : patch_files_) {
    if (patch_file.title_id == 0U) {
      continue;
    }
    auto it = cache.find(patch_file.title_id);
    if (it == cache.end()) {
      it = cache
               .emplace(patch_file.title_id,
                        PatchUserOverrideStore::LoadOverrides(overrides_dir, patch_file.title_id))
               .first;
    }
    const auto& title_overrides = it->second;
    if (title_overrides.empty()) {
      continue;
    }
    for (auto& patch : patch_file.patches) {
      if (const auto ov_it = title_overrides.find(patch.name); ov_it != title_overrides.end()) {
        patch.is_enabled = ov_it->second;
        patch.has_user_override = true;
        ++overridden_count;
      }
    }
  }
  return overridden_count;
}

std::vector<TitlePatchMetadata> Patcher::QueryTitlePatches(
    const std::filesystem::path& patches_dir, const std::filesystem::path& overrides_dir,
    std::uint32_t title_id, std::string_view module_hash) {
  std::vector<TitlePatchMetadata> items;
  if (patches_dir.empty() || title_id == 0U) {
    return items;
  }

  Patcher local_patcher;
  (void)local_patcher.LoadDirectoryWithOverrides(patches_dir, overrides_dir);

  for (const auto& patch_file : local_patcher.patch_files()) {
    const bool matches = module_hash.empty() ? (patch_file.title_id == title_id)
                                             : patch_file.MatchesTitle(title_id, module_hash);
    if (!matches) {
      continue;
    }

    const std::string source_file = patch_file.source_path.filename().string();
    for (const auto& patch : patch_file.patches) {
      items.push_back(TitlePatchMetadata{
          .name = patch.name,
          .desc = patch.desc,
          .author = patch.author,
          .source_file = source_file,
          .entry_count = static_cast<std::uint32_t>(patch.entries.size()),
          .default_enabled = patch.default_enabled,
          .is_enabled = patch.is_enabled,
          .has_user_override = patch.has_user_override,
      });
    }
  }
  return items;
}

PatchApplyResult Patcher::ApplyPatchesForTitle(xello::memory::Memory& memory,
                                               std::uint32_t title_id,
                                               std::string_view module_hash) {
  PatchApplyResult result{};
  if (!memory.IsInitialized()) {
    result.errors.emplace_back("Cannot apply patches: Memory is not initialized");
    return result;
  }

  for (const auto& patch_file : patch_files_) {
    if (!patch_file.MatchesTitle(title_id, module_hash)) {
      continue;
    }

    for (const auto& patch : patch_file.patches) {
      ++result.patches_evaluated;
      if (!patch.is_enabled) {
        ++result.patches_skipped_disabled;
        continue;
      }

      // Atomically validate every entry in this [[patch]] before writing any byte.
      bool all_valid = true;
      std::string fail_reason;
      for (const auto& entry : patch.entries) {
        if (!ValidateAddressBounds(memory, entry.address, entry.ByteSize(), fail_reason)) {
          all_valid = false;
          char addr_buf[16]{};
          (void)std::snprintf(addr_buf, sizeof(addr_buf), "0x%08X", entry.address);
          result.errors.push_back("Patch '" + patch.name + "' rejected at " +
                                  std::string(addr_buf) + ": " + fail_reason);
          break;
        }
      }

      if (!all_valid) {
        ++result.patches_failed;
        continue;
      }

      for (const auto& entry : patch.entries) {
        WritePatchEntryToMemory(memory, entry);
        ++result.entries_written;
        result.bytes_written += entry.ByteSize();
      }

      ++result.patches_applied;
      result.applied_patch_names.push_back(patch.name);
    }
  }

  applied_patch_count_ += result.patches_applied;
  applied_entry_count_ += result.entries_written;
  applied_bytes_count_ += result.bytes_written;
  return result;
}

void Patcher::Clear() {
  patch_files_.clear();
  applied_patch_count_ = 0U;
  applied_entry_count_ = 0U;
  applied_bytes_count_ = 0U;
}

}  // namespace xello::runtime
