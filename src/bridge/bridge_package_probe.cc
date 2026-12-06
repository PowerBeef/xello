// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/xex_module.h"
#include "xello/runtime/patcher.h"
#include "xello/runtime/title_profile.h"
#include "xello/vfs/stfs_container_device.h"
#include "xello/vfs/virtual_file_system.h"
#include "xello/vfs/xcontent_device.h"

#include "bridge_internal.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <toml++/toml.hpp>
#include <unistd.h>
#include <utility>
#include <vector>

namespace xello::bridge::detail {

namespace {

namespace fs = std::filesystem;

std::atomic<std::uint64_t> g_profile_write_seq{0U};

struct DiscoveredExecutable {
  std::string relative_path;
  std::uint32_t title_id = 0U;
  std::size_t depth = 0U;
  bool is_root_default = false;
};

void CollectVfsExecutables(const xello::vfs::VfsEntry* entry, const std::string& prefix,
                           std::size_t depth, std::size_t* visited_count,
                           std::vector<DiscoveredExecutable>* out) {
  constexpr std::size_t k_max_depth = 6U;
  constexpr std::size_t k_max_visited = 8192U;
  if (entry == nullptr || depth > k_max_depth || *visited_count >= k_max_visited) {
    return;
  }
  for (const auto& child : entry->children()) {
    if (*visited_count >= k_max_visited) {
      break;
    }
    ++(*visited_count);
    const std::string rel = prefix.empty() ? child->name() : (prefix + "/" + child->name());
    if (child->is_directory()) {
      CollectVfsExecutables(child.get(), rel, depth + 1U, visited_count, out);
    } else {
      const std::string lower = ToLowerAscii(child->name());
      if (lower.ends_with(".xex")) {
        DiscoveredExecutable item{};
        item.relative_path = rel;
        item.depth = depth;
        item.is_root_default = (depth == 0U && lower == "default.xex");
        out->push_back(std::move(item));
      }
    }
  }
}

[[nodiscard]] std::string FindPrimaryXexVfsPath(const xello::vfs::VirtualFileSystem& vfs,
                                                const xello::vfs::VfsDevice* device) {
  if (vfs.ResolvePath(R"(game:\default.xex)") != nullptr) {
    return R"(game:\default.xex)";
  }
  if (device == nullptr || device->root_entry() == nullptr) {
    return {};
  }
  for (const auto& child : device->root_entry()->children()) {
    if (!child->is_directory()) {
      const std::string lower = ToLowerAscii(child->name());
      if (lower.ends_with(".xex")) {
        return "game:\\" + child->name();
      }
    }
  }
  return {};
}

[[nodiscard]] std::uint64_t ComputePathSizeReadOnly(const fs::path& path) noexcept {
  std::error_code ec;
  if (fs::is_regular_file(path, ec)) {
    const auto sz = fs::file_size(path, ec);
    return ec ? 0ULL : static_cast<std::uint64_t>(sz);
  }
  if (!fs::is_directory(path, ec)) {
    return 0ULL;
  }
  std::uint64_t total = 0ULL;
  std::size_t visited = 0U;
  for (const auto& entry :
       fs::recursive_directory_iterator(path, fs::directory_options::skip_permission_denied, ec)) {
    if (ec || visited >= 4096U) {
      break;
    }
    ++visited;
    if (entry.is_regular_file(ec) && !ec) {
      const auto sz = entry.file_size(ec);
      if (!ec) {
        total += static_cast<std::uint64_t>(sz);
      }
    }
  }
  return total;
}

[[nodiscard]] std::string ExtractEngineFamilyFromProfile(const fs::path& profile_path) {
  try {
    const toml::table root = toml::parse_file(profile_path.string());
    if (const auto* engine_tbl = root["engine"].as_table()) {
      if (const auto* fam = engine_tbl->get("family")) {
        if (const auto* sval = fam->as_string()) {
          return sval->get();
        }
      }
    }
  } catch (...) {
    return {};
  }
  return {};
}

}  // namespace

int32_t InspectGamePackageInternal(const fs::path& pkg_path, const fs::path& primary_profiles_dir,
                                   const fs::path& fallback_profiles_dir,
                                   XelloGameMetadata* out_meta, std::string* out_error,
                                   std::string_view xex_relative_path) {
  std::memset(out_meta, 0, sizeof(*out_meta));
  CopyCStringBounded(out_meta->default_edram_mode, sizeof(out_meta->default_edram_mode), "auto");

  std::error_code ec;
  if (!fs::exists(pkg_path, ec)) {
    if (out_error != nullptr) {
      *out_error = "path_not_found";
    }
    return -1;
  }

  std::uint64_t file_size_bytes = ComputePathSizeReadOnly(pkg_path);
  std::string package_format;
  std::string fallback_title_name;
  std::uint32_t fallback_title_id = 0U;
  std::uint32_t fallback_media_id = 0U;

  xello::kernel::XexKeyRing key_ring;
  (void)key_ring.LoadFromDefaultLocations();

  xello::kernel::XexModule xex_mod;
  xello::kernel::XexLoadResult load_res{};

  const std::string normalized_rel = NormalizeRelativeXexPath(xex_relative_path);
  const bool is_direct_xex =
      fs::is_regular_file(pkg_path, ec) && ToLowerAscii(pkg_path.extension().string()) == ".xex";

  if (is_direct_xex) {
    if (!normalized_rel.empty() &&
        ToLowerAscii(normalized_rel) != ToLowerAscii(pkg_path.filename().string())) {
      if (out_error != nullptr) {
        *out_error = "xex_not_found";
      }
      return -1;
    }
    package_format = "xex2";
    load_res = xex_mod.LoadFromHostFile(pkg_path, /*memory=*/nullptr, key_ring);
  } else {
    xello::vfs::VirtualFileSystem local_vfs;
    const xello::vfs::AutoMountResult mount =
        local_vfs.AutoMountPackage(pkg_path, xello::vfs::kCdromDevicePath,
                                   /*host_dir_read_only=*/true);
    if (mount.status != xello::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
      if (out_error != nullptr) {
        *out_error = "mount_failed:" + std::string(xello::vfs::ToString(mount.status));
      }
      return -1;
    }
    package_format = !mount.format_name.empty() ? mount.format_name
                                                : std::string(xello::vfs::ToString(mount.format));

    if (const auto* stfs = dynamic_cast<const xello::vfs::StfsContainerDevice*>(mount.device);
        stfs != nullptr) {
      fallback_title_id = stfs->header_info().title_id;
      fallback_media_id = stfs->header_info().media_id;
      fallback_title_name = stfs->header_info().display_name;
    } else if (const auto* svod =
                   dynamic_cast<const xello::vfs::XContentContainerDevice*>(mount.device);
               svod != nullptr) {
      fallback_title_id = svod->header_info().title_id;
      fallback_title_name = svod->header_info().display_name;
      file_size_bytes += svod->header_info().data_file_combined_size;
    }

    std::string xex_vfs_path;
    if (!normalized_rel.empty()) {
      xex_vfs_path = BuildGameVfsPath(normalized_rel);
      const xello::vfs::VfsEntry* target_entry = local_vfs.ResolvePath(xex_vfs_path);
      if (target_entry == nullptr || target_entry->is_directory()) {
        if (out_error != nullptr) {
          *out_error = "xex_not_found";
        }
        return -1;
      }
    } else {
      xex_vfs_path = FindPrimaryXexVfsPath(local_vfs, mount.device);
      if (xex_vfs_path.empty()) {
        if (out_error != nullptr) {
          *out_error = "no_primary_xex_found";
        }
        return -1;
      }
    }
    load_res = xex_mod.LoadFromVfs(xex_vfs_path, local_vfs, /*memory=*/nullptr, key_ring);
  }

  if (!load_res.headers_parsed) {
    if (out_error != nullptr) {
      *out_error = "xex_parse_failed:" + std::string(xello::kernel::ToString(load_res.status));
    }
    return -1;
  }

  const std::uint32_t title_id =
      (xex_mod.title_id() != 0U) ? xex_mod.title_id() : fallback_title_id;
  const std::uint32_t media_id =
      (xex_mod.media_id() != 0U) ? xex_mod.media_id() : fallback_media_id;
  const std::uint32_t disc_number =
      xex_mod.headers().execution_info.has_value()
          ? static_cast<std::uint32_t>(xex_mod.headers().execution_info->disc_number)
          : 0U;

  std::string title_name = fallback_title_name;
  std::string engine_family;
  std::string default_edram_mode = "auto";
  bool has_profile = false;

  // Apply fallback (bundled) profile first, then overlay primary (user) profile fields so user
  // edits override specific fields without losing bundled title_name / engine_family / edram_mode.
  const auto apply_profile_metadata_dir = [&](const fs::path& dir) {
    if (dir.empty() || title_id == 0U) {
      return;
    }
    const xello::runtime::TitleProfileLoadResult prof =
        xello::runtime::TitleProfile::LoadForTitle(dir, title_id);
    if (!prof.ok) {
      return;
    }
    has_profile = true;
    if (!prof.profile.title_name.empty()) {
      title_name = prof.profile.title_name;
    }
    if (const std::string fam = ExtractEngineFamilyFromProfile(prof.profile.source_path);
        !fam.empty()) {
      engine_family = fam;
    }
    if (const xello::base::CVarValue* mode_val = prof.profile.FindCVar("gpu.edram_mode");
        mode_val != nullptr && std::holds_alternative<std::string>(*mode_val)) {
      default_edram_mode = std::get<std::string>(*mode_val);
    }
  };
  apply_profile_metadata_dir(fallback_profiles_dir);
  if (primary_profiles_dir != fallback_profiles_dir) {
    apply_profile_metadata_dir(primary_profiles_dir);
  }

  if (title_name.empty()) {
    title_name =
        fs::is_directory(pkg_path, ec) ? pkg_path.filename().string() : pkg_path.stem().string();
    if (title_name.empty() && !xex_mod.headers().original_pe_name.empty()) {
      title_name = xex_mod.headers().original_pe_name;
    }
  }

  out_meta->title_id = title_id;
  out_meta->media_id = media_id;
  out_meta->pdata_function_count = static_cast<std::uint32_t>(xex_mod.pdata_functions().size());
  out_meta->disc_number = disc_number;
  out_meta->file_size_bytes = file_size_bytes;
  out_meta->valid = 1U;
  out_meta->has_profile = has_profile ? 1U : 0U;
  CopyCStringBounded(out_meta->package_format, sizeof(out_meta->package_format), package_format);
  CopyCStringBounded(out_meta->title_name, sizeof(out_meta->title_name), title_name);
  CopyCStringBounded(out_meta->engine_family, sizeof(out_meta->engine_family), engine_family);
  CopyCStringBounded(out_meta->default_edram_mode, sizeof(out_meta->default_edram_mode),
                     default_edram_mode);
  return 0;
}

}  // namespace xello::bridge::detail

using namespace xello::bridge::detail;

extern "C" {

int32_t xello_inspect_game_package(const char* path, const char* profiles_dir,
                                   XelloGameMetadata* out_meta) {
  return xello_inspect_game_package_with_fallback(path, profiles_dir, nullptr, out_meta);
}

int32_t xello_inspect_game_package_with_fallback(const char* path, const char* user_profiles_dir,
                                                 const char* bundled_profiles_dir,
                                                 XelloGameMetadata* out_meta) {
  if (out_meta == nullptr) {
    return -1;
  }
  if (path == nullptr || path[0] == '\0') {
    std::memset(out_meta, 0, sizeof(*out_meta));
    return -1;
  }
  const std::filesystem::path user_prof =
      (user_profiles_dir != nullptr && user_profiles_dir[0] != '\0')
          ? std::filesystem::path(user_profiles_dir)
          : std::filesystem::path{};
  const std::filesystem::path bundled_prof =
      (bundled_profiles_dir != nullptr && bundled_profiles_dir[0] != '\0')
          ? std::filesystem::path(bundled_profiles_dir)
          : std::filesystem::path{};
  return InspectGamePackageInternal(std::filesystem::path(path), user_prof, bundled_prof, out_meta,
                                    nullptr);
}

int32_t xello_inspect_package_executables(const char* container_path,
                                          XelloExecutableEntry* out_entries, uint32_t max_entries,
                                          uint32_t* out_count) {
  if (out_count != nullptr) {
    *out_count = 0U;
  }
  if (container_path == nullptr || container_path[0] == '\0' || out_count == nullptr) {
    return -1;
  }
  if (max_entries > 0U && out_entries == nullptr) {
    return -1;
  }

  const std::filesystem::path pkg_path(container_path);
  std::error_code ec;
  if (!std::filesystem::exists(pkg_path, ec)) {
    return -1;
  }

  xello::kernel::XexKeyRing key_ring;
  (void)key_ring.LoadFromDefaultLocations();

  std::vector<DiscoveredExecutable> valid_entries;
  const bool is_direct_xex = std::filesystem::is_regular_file(pkg_path, ec) &&
                             ToLowerAscii(pkg_path.extension().string()) == ".xex";

  if (is_direct_xex) {
    xello::kernel::XexModule xex_mod;
    const xello::kernel::XexLoadResult load_res =
        xex_mod.LoadFromHostFile(pkg_path, /*memory=*/nullptr, key_ring);
    if (!load_res.headers_parsed) {
      return -1;
    }
    valid_entries.push_back(DiscoveredExecutable{
        .relative_path = pkg_path.filename().string(),
        .title_id = xex_mod.title_id(),
        .depth = 0U,
        .is_root_default = true,
    });
  } else {
    xello::vfs::VirtualFileSystem local_vfs;
    const xello::vfs::AutoMountResult mount =
        local_vfs.AutoMountPackage(pkg_path, xello::vfs::kCdromDevicePath,
                                   /*host_dir_read_only=*/true);
    if (mount.status != xello::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
      return -1;
    }

    std::uint32_t fallback_title_id = 0U;
    if (const auto* stfs = dynamic_cast<const xello::vfs::StfsContainerDevice*>(mount.device);
        stfs != nullptr) {
      fallback_title_id = stfs->header_info().title_id;
    } else if (const auto* svod =
                   dynamic_cast<const xello::vfs::XContentContainerDevice*>(mount.device);
               svod != nullptr) {
      fallback_title_id = svod->header_info().title_id;
    }

    std::vector<DiscoveredExecutable> discovered;
    std::size_t visited = 0U;
    CollectVfsExecutables(mount.device->root_entry(), "", 0U, &visited, &discovered);

    std::ranges::sort(discovered, [](const DiscoveredExecutable& a, const DiscoveredExecutable& b) {
      if (a.is_root_default != b.is_root_default) {
        return a.is_root_default;
      }
      if (a.depth != b.depth) {
        return a.depth < b.depth;
      }
      return ToLowerAscii(a.relative_path) < ToLowerAscii(b.relative_path);
    });

    valid_entries.reserve(discovered.size());
    for (DiscoveredExecutable& candidate : discovered) {
      xello::kernel::XexModule xex_mod;
      const xello::kernel::XexLoadResult load_res = xex_mod.LoadFromVfs(
          BuildGameVfsPath(candidate.relative_path), local_vfs, /*memory=*/nullptr, key_ring);
      if (!load_res.headers_parsed) {
        continue;
      }
      candidate.title_id = (xex_mod.title_id() != 0U) ? xex_mod.title_id() : fallback_title_id;
      valid_entries.push_back(std::move(candidate));
    }
  }

  if (max_entries == 0U && out_entries == nullptr) {
    *out_count = static_cast<uint32_t>(valid_entries.size());
    return 0;
  }

  const std::size_t to_copy = std::min<std::size_t>(valid_entries.size(), max_entries);
  for (std::size_t i = 0U; i < to_copy; ++i) {
    std::memset(&out_entries[i], 0, sizeof(out_entries[i]));
    CopyCStringBounded(out_entries[i].relative_path, sizeof(out_entries[i].relative_path),
                       valid_entries[i].relative_path);
    out_entries[i].title_id = valid_entries[i].title_id;
    out_entries[i].is_default = (i == 0U) ? 1U : 0U;
  }
  *out_count = static_cast<uint32_t>(to_copy);
  return 0;
}

int32_t xello_engine_read_profile_toml(const char* profiles_dir, uint32_t title_id, char* out_buf,
                                       uint32_t buf_size) {
  if (profiles_dir == nullptr || profiles_dir[0] == '\0' || title_id == 0U || out_buf == nullptr ||
      buf_size == 0U) {
    return -1;
  }
  out_buf[0] = '\0';

  const std::filesystem::path dir(profiles_dir);
  const std::string upper_hex = xello::runtime::TitleProfile::FormatTitleId(title_id);
  std::filesystem::path candidate = dir / (upper_hex + ".toml");
  std::error_code ec;
  if (!std::filesystem::exists(candidate, ec)) {
    const std::filesystem::path lower_candidate = dir / (ToLowerAscii(upper_hex) + ".toml");
    if (std::filesystem::exists(lower_candidate, ec)) {
      candidate = lower_candidate;
    } else {
      return -1;
    }
  }

  std::ifstream in(candidate, std::ios::in | std::ios::binary);
  if (!in.is_open()) {
    return -1;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string content = ss.str();
  if (content.size() + 1U > static_cast<std::size_t>(buf_size)) {
    CopyCStringBounded(out_buf, buf_size, content);
    return -1;
  }
  CopyCStringBounded(out_buf, buf_size, content);
  return 0;
}

int32_t xello_engine_write_profile_toml(const char* profiles_dir, uint32_t title_id,
                                        const char* toml_utf8) {
  if (profiles_dir == nullptr || profiles_dir[0] == '\0' || title_id == 0U ||
      toml_utf8 == nullptr) {
    return -1;
  }

  const xello::runtime::TitleProfileLoadResult parsed =
      xello::runtime::TitleProfile::ParseFromString(toml_utf8);
  if (!parsed.ok) {
    return -1;
  }
  if (parsed.profile.title_id != 0U && parsed.profile.title_id != title_id) {
    return -1;
  }

  const std::filesystem::path dir(profiles_dir);
  std::error_code ec;
  (void)std::filesystem::create_directories(dir, ec);
  if (ec) {
    return -1;
  }

  const std::string hex = xello::runtime::TitleProfile::FormatTitleId(title_id);
  const std::filesystem::path final_path = dir / (hex + ".toml");
  const std::uint64_t seq = g_profile_write_seq.fetch_add(1U, std::memory_order_relaxed);
  const std::filesystem::path tmp_path =
      dir / (hex + ".toml.tmp." + std::to_string(::getpid()) + "." + std::to_string(seq));

  {
    std::ofstream out(tmp_path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
      return -1;
    }
    const std::size_t len = std::strlen(toml_utf8);
    if (len > 0U) {
      out.write(toml_utf8, static_cast<std::streamsize>(len));
    }
    out.flush();
    if (!out.good()) {
      (void)std::filesystem::remove(tmp_path, ec);
      return -1;
    }
  }

  std::filesystem::rename(tmp_path, final_path, ec);
  if (ec) {
    (void)std::filesystem::remove(tmp_path, ec);
    return -1;
  }
  return 0;
}

int32_t xello_patches_list_for_title(const char* patches_dir, const char* overrides_dir,
                                     uint32_t title_id, XelloTitlePatchInfo* out_items,
                                     uint32_t capacity, uint32_t* out_count) {
  if (out_count != nullptr) {
    *out_count = 0U;
  }
  if (patches_dir == nullptr || patches_dir[0] == '\0' || title_id == 0U || out_count == nullptr) {
    return -1;
  }
  if (capacity > 0U && out_items == nullptr) {
    return -1;
  }

  const std::filesystem::path overrides_path =
      (overrides_dir != nullptr && overrides_dir[0] != '\0') ? std::filesystem::path(overrides_dir)
                                                             : std::filesystem::path{};
  const std::vector<xello::runtime::TitlePatchMetadata> patches =
      xello::runtime::Patcher::QueryTitlePatches(std::filesystem::path(patches_dir), overrides_path,
                                                 title_id);

  if (capacity == 0U && out_items == nullptr) {
    *out_count = static_cast<uint32_t>(patches.size());
    return 0;
  }

  const std::size_t to_copy = std::min<std::size_t>(patches.size(), capacity);
  for (std::size_t i = 0U; i < to_copy; ++i) {
    std::memset(&out_items[i], 0, sizeof(out_items[i]));
    CopyCStringBounded(out_items[i].name, sizeof(out_items[i].name), patches[i].name);
    CopyCStringBounded(out_items[i].desc, sizeof(out_items[i].desc), patches[i].desc);
    CopyCStringBounded(out_items[i].author, sizeof(out_items[i].author), patches[i].author);
    CopyCStringBounded(out_items[i].source_file, sizeof(out_items[i].source_file),
                       patches[i].source_file);
    out_items[i].entry_count = patches[i].entry_count;
    out_items[i].default_enabled = patches[i].default_enabled;
    out_items[i].is_enabled = patches[i].is_enabled;
    out_items[i].has_user_override = patches[i].has_user_override;
  }
  *out_count = static_cast<uint32_t>(to_copy);
  return 0;
}

int32_t xello_patches_set_enabled(const char* overrides_dir, uint32_t title_id,
                                  const char* patch_name, bool enabled) {
  if (overrides_dir == nullptr || overrides_dir[0] == '\0' || title_id == 0U ||
      patch_name == nullptr || patch_name[0] == '\0') {
    return -1;
  }
  const bool ok = xello::runtime::PatchUserOverrideStore::SetPatchEnabled(
      std::filesystem::path(overrides_dir), title_id, patch_name, enabled);
  return ok ? 0 : -1;
}

int32_t xello_patches_reset_overrides(const char* overrides_dir, uint32_t title_id) {
  if (overrides_dir == nullptr || overrides_dir[0] == '\0' || title_id == 0U) {
    return -1;
  }
  const bool ok = xello::runtime::PatchUserOverrideStore::ResetOverrides(
      std::filesystem::path(overrides_dir), title_id);
  return ok ? 0 : -1;
}

}  // extern "C"
