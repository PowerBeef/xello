// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/base/cvar.h"
#include "xmetal/base/host_telemetry.h"
#include "xmetal/base/logging.h"
#include "xmetal/base/profiling.h"
#include "xmetal/base/version.h"
#include "xmetal/gpu/metal4/metal4_graphics_system.h"
#include "xmetal/kernel/export_resolver.h"
#include "xmetal/kernel/xex_headers.h"
#include "xmetal/kernel/xex_module.h"
#include "xmetal/memory/memory.h"
#include "xmetal/runtime/emulator.h"
#include "xmetal/vfs/disc_image_device.h"
#include "xmetal/vfs/stfs_container_device.h"
#include "xmetal/vfs/virtual_file_system.h"
#include "xmetal/vfs/xcontent_device.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <ranges>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

namespace fs = std::filesystem;

[[nodiscard]] std::string ToLowerAscii(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  for (const unsigned char ch : input) {
    out.push_back(static_cast<char>(std::tolower(ch)));
  }
  return out;
}

[[nodiscard]] bool EqualsIgnoreCaseAscii(std::string_view lhs, std::string_view rhs) noexcept {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (std::size_t i = 0U; i < lhs.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(lhs[i])) !=
        std::tolower(static_cast<unsigned char>(rhs[i]))) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] std::string Hex32(std::uint32_t value) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%08X", value);
  return {buf};
}

[[nodiscard]] std::string Hex32Plain(std::uint32_t value) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%08X", value);
  return {buf};
}

[[nodiscard]] std::string Hex64(std::uint64_t value) {
  char buf[24];
  std::snprintf(buf, sizeof(buf), "0x%08llX", static_cast<unsigned long long>(value));
  return {buf};
}

[[nodiscard]] std::string JsonEscape(std::string_view text) {
  std::string out;
  out.reserve(text.size() + 8U);
  for (const unsigned char ch : text) {
    switch (ch) {
      case '\"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (ch < 0x20U) {
          char esc[8];
          std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned>(ch));
          out += esc;
        } else {
          out.push_back(static_cast<char>(ch));
        }
        break;
    }
  }
  return out;
}

void CountVfsEntries(const xmetal::vfs::VfsEntry* entry, std::size_t* files, std::size_t* dirs) {
  if (entry == nullptr) {
    return;
  }
  if (entry->is_directory()) {
    ++(*dirs);
    for (const auto& child : entry->children()) {
      CountVfsEntries(child.get(), files, dirs);
    }
  } else {
    ++(*files);
  }
}

[[nodiscard]] std::string FindPrimaryXexVfsPath(const xmetal::vfs::VirtualFileSystem& vfs,
                                                const xmetal::vfs::VfsDevice* device) {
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

[[nodiscard]] bool WriteTextFile(const fs::path& path, const std::string& contents) {
  std::error_code ec;
  if (path.has_parent_path()) {
    fs::create_directories(path.parent_path(), ec);
    if (ec) {
      return false;
    }
  }
  std::ofstream out(path, std::ios::out | std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    return false;
  }
  out.write(contents.data(), static_cast<std::streamsize>(contents.size()));
  return out.good();
}

void PrintVersion() {
  const auto& info = xmetal::base::VersionInfo();
  const auto host = xmetal::base::QueryHostTelemetry();
  std::cout << "X-Metal " << info.version << " (" << info.build_config << ", " << info.target_arch
            << ")\n"
            << "Compiler: " << info.compiler << "\n"
            << "Modules: " << info.module_count << " ("
            << xmetal::runtime::Emulator::LinkedModuleCount() << " runtime + xmetal-bridge)\n"
            << "Host: " << host.CpuBrandView() << " (" << host.physical_cpu_count << " cores, "
            << host.perf_level_count << " perf tiers, " << host.page_size_bytes << " B pages, "
            << host.cache_line_bytes << " B cache line)\n";
}

void PrintHostInfo() {
  const auto& info = xmetal::base::VersionInfo();
  const auto host = xmetal::base::QueryHostTelemetry();
  const auto gpu = xmetal::gpu::metal4::ProbeMetal4Capabilities();
  const std::uint64_t memory_gib = host.memory_size_bytes / (1024ULL * 1024ULL * 1024ULL);

  const std::string_view metal_device_name =
      gpu.has_device ? std::string_view(gpu.device_name) : std::string_view("none");

  std::cout << "X-Metal Host Telemetry (" << info.version << " / " << info.build_config << ")\n"
            << "  CPU Brand:      " << host.CpuBrandView() << "\n"
            << "  Physical CPUs:  " << host.physical_cpu_count << "\n"
            << "  Perf Tiers:     " << host.perf_level_count << "\n"
            << "  Unified Memory: " << memory_gib << " GiB (" << host.memory_size_bytes
            << " bytes)\n"
            << "  Page Size:      " << host.page_size_bytes << " bytes\n"
            << "  Cache Line:     " << host.cache_line_bytes << " bytes\n"
            << "  ARM64 ISA:      LSE=" << (host.has_feat_lse ? 1 : 0)
            << " LSE2=" << (host.has_feat_lse2 ? 1 : 0)
            << " CRC32=" << (host.has_feat_crc32 ? 1 : 0)
            << " FRINTTS=" << (host.has_feat_frintts ? 1 : 0)
            << " AFP=" << (host.has_feat_afp ? 1 : 0) << " CSSC=" << (host.has_feat_cssc ? 1 : 0)
            << "\n"
            << "  MAP_JIT W^X:    " << (host.jit_write_protect_supported ? "supported" : "no")
            << "\n"
            << "  Metal Device:   " << metal_device_name << "\n"
            << "  Metal Families: Apple9=" << (gpu.supports_apple9 ? 1 : 0)
            << " Apple10=" << (gpu.supports_apple10 ? 1 : 0)
            << " Apple11=" << (gpu.supports_apple11 ? 1 : 0)
            << " Metal4=" << (gpu.supports_metal4 ? 1 : 0)
            << " MetalFX4=" << (gpu.supports_metalfx4 ? 1 : 0) << "\n"
            << "  Modules (" << info.module_count << "):";

  for (const std::string_view name : xmetal::runtime::Emulator::LinkedModules()) {
    std::cout << ' ' << name;
  }
  std::cout << " xmetal-bridge\n";
}

void PrintUsage() {
  std::cout << "Usage:\n"
            << "  xmetal-cli --version | --host-info | --help\n"
            << "  xmetal-cli vfs-dump <path>\n"
            << "  xmetal-cli --games-dir <dir> --stage=vfs-xex [--smoke|--full]\n"
            << "             [--report-json <path>] [--baseline-dir <dir>]\n"
            << "  xmetal-cli --system-update-dir <dir> --stage=vfs-xex [--smoke|--full]\n"
            << "             [--report-json <path>] [--baseline-dir <dir>]\n"
            << "\nCVar overrides (CLI > Env XMETAL_* > TOML > Default):\n"
            << "  --general.log_level=<trace|debug|info|warn|error|off>\n"
            << "  --memory.protect_zero=<true|false>\n"
            << "  --memory.scribble_heap=<true|false>\n"
            << "  --xex.retail_key=<32-hex-chars>\n";
}

int RunVfsDump(const fs::path& target_path) {
  XMETAL_SIGNPOST_SCOPE(xmetal::base::LogCategory::kVfs, "cli_vfs_dump");

  xmetal::vfs::VirtualFileSystem vfs;
  const xmetal::vfs::AutoMountResult mount =
      vfs.AutoMountPackage(target_path, xmetal::vfs::kCdromDevicePath,
                           /*host_dir_read_only=*/true);
  if (mount.status != xmetal::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
    std::cerr << "vfs-dump: failed to mount '" << target_path.string() << "' ("
              << xmetal::vfs::ToString(mount.status) << ")\n";
    return 1;
  }

  std::size_t file_count = 0U;
  std::size_t dir_count = 0U;
  CountVfsEntries(mount.device->root_entry(), &file_count, &dir_count);

  std::cout << "Path:       " << target_path.string() << "\n"
            << "Mount:      " << mount.mount_path << "\n"
            << "Device:     " << mount.device->DeviceName() << "\n"
            << "Format:     " << mount.format_name << "\n";

  if (const auto* disc = dynamic_cast<const xmetal::vfs::DiscImageDevice*>(mount.device)) {
    std::cout << "Partition:  " << Hex64(disc->partition_offset()) << "\n"
              << "Image Size: " << disc->image_size() << " bytes\n";
  } else if (const auto* stfs =
                 dynamic_cast<const xmetal::vfs::StfsContainerDevice*>(mount.device)) {
    const auto& hdr = stfs->header_info();
    std::cout << "STFS Magic: " << xmetal::vfs::ToString(hdr.magic) << "\n"
              << "Title ID:   " << Hex32(hdr.title_id) << "\n"
              << "Display:    " << hdr.display_name << "\n"
              << "Blocks:     " << hdr.total_allocated_blocks << " allocated\n";
  } else if (const auto* svod =
                 dynamic_cast<const xmetal::vfs::XContentContainerDevice*>(mount.device)) {
    const auto& hdr = svod->header_info();
    std::cout << "SVOD Magic: " << xmetal::vfs::ToString(hdr.magic) << "\n"
              << "Title ID:   " << Hex32(hdr.title_id) << "\n"
              << "Display:    " << hdr.display_name << "\n"
              << "Logical:    " << svod->total_logical_bytes() << " bytes\n";
  }

  std::cout << "Entries:    " << file_count << " files, " << dir_count << " directories\n\n";
  mount.device->DumpTree(std::cout);

  XMETAL_LOG_INFO(xmetal::base::LogCategory::kVfs, "vfs-dump '{}' format='{}' files={} dirs={}",
                  target_path.filename().string(), mount.format_name, file_count, dir_count);
  return 0;
}

struct XexTelemetryRecord {
  std::string name;
  std::string status;
  std::string error_detail;
  std::string key_used = "none";
  bool headers_parsed = false;
  bool image_loaded = false;
  bool is_dll = false;
  bool resource_only = false;
  std::uint32_t title_id = 0U;
  std::uint32_t media_id = 0U;
  std::string version;
  std::uint32_t entry_point = 0U;
  std::uint32_t base_address = 0U;
  std::uint32_t image_size = 0U;
  std::uint32_t mapped_size = 0U;
  std::uint32_t default_stack_size = 0U;
  std::string encryption;
  std::string compression;
  std::uint32_t tls_slots = 0U;
  std::size_t section_count = 0U;
  std::size_t pdata_function_count = 0U;
  std::size_t import_library_count = 0U;
  std::size_t import_record_count = 0U;
  std::size_t import_entry_count = 0U;
  std::size_t resolved_hle = 0U;
  std::size_t resolved_guest_dll = 0U;
  std::size_t unresolved_imports = 0U;
  std::size_t export_count = 0U;
  std::size_t resource_count = 0U;
  std::map<std::string, std::size_t> imports_by_library;
  std::string sha256;
  double load_ms = 0.0;
};

struct GameHarnessRecord {
  std::string filename;
  std::string package_format;
  bool has_partition_offset = false;
  std::uint64_t partition_offset = 0ULL;
  std::size_t vfs_files = 0U;
  std::size_t vfs_dirs = 0U;
  double mount_ms = 0.0;
  double total_ms = 0.0;
  bool mount_ok = false;
  std::string mount_error;
  std::string xex_vfs_path;
  XexTelemetryRecord xex{};
};

struct StfsPackageRecord {
  std::string filename;
  std::string format;
  bool mount_ok = false;
  std::string error;
  std::uint32_t title_id = 0U;
  std::string display_name;
  std::size_t file_count = 0U;
  std::size_t dir_count = 0U;
  std::uint32_t allocated_blocks = 0U;
  double mount_ms = 0.0;
};

struct DlcPackageRecord {
  std::string relative_path;
  std::string filename;
  std::string format;
  bool mount_ok = false;
  std::string error;
  std::uint32_t title_id = 0U;
  std::optional<std::uint32_t> expected_title_id;
  bool title_id_matches = true;
  std::string display_name;
  std::size_t file_count = 0U;
  std::size_t dir_count = 0U;
  std::uint32_t allocated_blocks = 0U;
  double mount_ms = 0.0;
};

[[nodiscard]] std::optional<std::uint32_t> TryParseHex8(std::string_view segment) noexcept {
  if (segment.size() != 8U) {
    return std::nullopt;
  }
  std::uint32_t value = 0U;
  for (const char ch : segment) {
    std::uint32_t nibble = 0U;
    if (ch >= '0' && ch <= '9') {
      nibble = static_cast<std::uint32_t>(ch - '0');
    } else if (ch >= 'a' && ch <= 'f') {
      nibble = 10U + static_cast<std::uint32_t>(ch - 'a');
    } else if (ch >= 'A' && ch <= 'F') {
      nibble = 10U + static_cast<std::uint32_t>(ch - 'A');
    } else {
      return std::nullopt;
    }
    value = (value << 4U) | nibble;
  }
  return value;
}

[[nodiscard]] bool IsContentTypeFolder(std::uint32_t hex_id) noexcept {
  // Standard Xbox 360 content type subdirectories under <TitleID>/<ContentType>/<STFS>.
  return hex_id == 0x00000000U || hex_id == 0x00000001U || hex_id == 0x00000002U ||
         hex_id == 0x00007000U || hex_id == 0x00080000U || hex_id == 0x000B0000U;
}

[[nodiscard]] std::optional<std::uint32_t> ExtractExpectedDlcTitleId(const fs::path& file_path,
                                                                     const fs::path& dlc_root) {
  std::error_code ec;
  const fs::path rel = fs::relative(file_path, dlc_root, ec);
  if (ec || rel.empty()) {
    return std::nullopt;
  }

  std::vector<std::string> parts;
  for (const auto& part : rel.parent_path()) {
    parts.push_back(part.string());
  }
  for (const auto& part : std::views::reverse(parts)) {
    if (const auto parsed = TryParseHex8(part); parsed.has_value()) {
      if (!IsContentTypeFolder(*parsed)) {
        return parsed;
      }
    }
  }
  return std::nullopt;
}

[[nodiscard]] bool HasHiddenPathComponent(const fs::path& rel_path) {
  for (const auto& part : rel_path) {
    const std::string s = part.string();
    if (!s.empty() && s[0] == '.' && s != "." && s != "..") {
      return true;
    }
  }
  return false;
}

[[nodiscard]] std::string SerializeDlcRecordJson(const DlcPackageRecord& rec, int indent_spaces) {
  const std::string pad(static_cast<std::size_t>(indent_spaces), ' ');
  const std::string pad2(static_cast<std::size_t>(indent_spaces + 2), ' ');
  std::ostringstream os;
  os << std::fixed << std::setprecision(2);
  os << "{\n"
     << pad2 << R"("relative_path": ")" << JsonEscape(rec.relative_path) << "\",\n"
     << pad2 << R"("filename": ")" << JsonEscape(rec.filename) << "\",\n"
     << pad2 << R"("mount_ok": )" << (rec.mount_ok ? "true" : "false") << ",\n"
     << pad2 << R"("format": ")" << JsonEscape(rec.format) << "\",\n"
     << pad2 << R"("title_id": ")" << Hex32Plain(rec.title_id) << "\",\n";
  if (rec.expected_title_id.has_value()) {
    os << pad2 << R"("expected_title_id": ")" << Hex32Plain(*rec.expected_title_id) << "\",\n"
       << pad2 << R"("title_id_matches": )" << (rec.title_id_matches ? "true" : "false") << ",\n";
  }
  os << pad2 << R"("display_name": ")" << JsonEscape(rec.display_name) << "\",\n"
     << pad2 << R"("file_count": )" << rec.file_count << ",\n"
     << pad2 << R"("dir_count": )" << rec.dir_count << ",\n"
     << pad2 << R"("allocated_blocks": )" << rec.allocated_blocks << ",\n"
     << pad2 << R"("mount_ms": )" << rec.mount_ms;
  if (!rec.error.empty()) {
    os << ",\n" << pad2 << R"("error": ")" << JsonEscape(rec.error) << "\"";
  }
  os << "\n" << pad << "}";
  return os.str();
}

void PopulateXexTelemetry(const xmetal::kernel::XexModule* mod,
                          const xmetal::kernel::XexLoadResult& res,
                          const xmetal::kernel::ImportResolutionReport* imp_report,
                          XexTelemetryRecord* out) {
  out->status = std::string(xmetal::kernel::ToString(res.status));
  out->error_detail = res.error_detail;
  out->key_used = std::string(xmetal::kernel::ToString(res.key_used));
  out->headers_parsed = res.headers_parsed;
  out->image_loaded = res.image_loaded;
  out->load_ms = res.parse_ms;

  if (mod == nullptr || !res.headers_parsed) {
    return;
  }

  const auto& hdr = mod->headers();
  out->is_dll = mod->is_dll();
  out->resource_only = mod->is_resource_only();
  out->title_id = mod->title_id();
  out->media_id = mod->media_id();
  if (hdr.execution_info.has_value()) {
    out->version = hdr.execution_info->version.FormatString();
  }
  out->entry_point = mod->entry_point();
  out->base_address = mod->base_address();
  out->image_size = mod->image_size();
  out->mapped_size = mod->mapped_size();
  out->default_stack_size = hdr.default_stack_size;
  out->encryption = std::string(xmetal::kernel::ToString(hdr.file_format.encryption_type));
  out->compression = std::string(xmetal::kernel::ToString(hdr.file_format.compression_type));
  out->tls_slots = hdr.tls_info ? hdr.tls_info->slot_count : 0U;
  out->section_count = mod->sections().size();
  out->pdata_function_count = mod->pdata_functions().size();
  out->import_library_count = hdr.import_libraries.libraries.size();
  out->import_record_count = hdr.TotalImportRecordCount();
  out->import_entry_count = mod->imports().size();
  out->export_count = mod->exports().size();
  out->resource_count = hdr.resources.size();
  out->sha256 = hdr.sha256_hex;

  if (res.image_loaded) {
    for (const auto& imp : mod->imports()) {
      ++out->imports_by_library[xmetal::kernel::ExportResolver::NormalizeLibraryName(
          imp.library_name)];
    }
  } else {
    for (const auto& lib : hdr.import_libraries.libraries) {
      out->imports_by_library[xmetal::kernel::ExportResolver::NormalizeLibraryName(lib.name)] +=
          lib.records.size();
    }
  }

  if (imp_report != nullptr) {
    out->resolved_hle = imp_report->resolved_hle;
    out->resolved_guest_dll = imp_report->resolved_guest_dll;
    out->unresolved_imports = imp_report->unresolved;
  }
}

[[nodiscard]] std::string SerializeXexJson(const XexTelemetryRecord& rec, int indent_spaces) {
  const std::string pad(static_cast<std::size_t>(indent_spaces), ' ');
  const std::string pad2(static_cast<std::size_t>(indent_spaces + 2), ' ');
  std::ostringstream os;
  os << std::fixed << std::setprecision(2);
  os << "{\n"
     << pad2 << R"("name": ")" << JsonEscape(rec.name) << "\",\n"
     << pad2 << R"("status": ")" << JsonEscape(rec.status) << "\",\n"
     << pad2 << R"("headers_parsed": )" << (rec.headers_parsed ? "true" : "false") << ",\n"
     << pad2 << R"("image_loaded": )" << (rec.image_loaded ? "true" : "false") << ",\n"
     << pad2 << R"("is_dll": )" << (rec.is_dll ? "true" : "false") << ",\n"
     << pad2 << R"("resource_only": )" << (rec.resource_only ? "true" : "false") << ",\n"
     << pad2 << R"("key_used": ")" << JsonEscape(rec.key_used) << "\",\n"
     << pad2 << R"("title_id": ")" << Hex32Plain(rec.title_id) << "\",\n"
     << pad2 << R"("media_id": ")" << Hex32Plain(rec.media_id) << "\",\n"
     << pad2 << R"("version": ")" << JsonEscape(rec.version) << "\",\n"
     << pad2 << R"("entry_point": ")" << Hex32(rec.entry_point) << "\",\n"
     << pad2 << R"("base_address": ")" << Hex32(rec.base_address) << "\",\n"
     << pad2 << R"("image_size": )" << rec.image_size << ",\n"
     << pad2 << R"("mapped_size": )" << rec.mapped_size << ",\n"
     << pad2 << R"("default_stack_size": )" << rec.default_stack_size << ",\n"
     << pad2 << R"("encryption": ")" << JsonEscape(rec.encryption) << "\",\n"
     << pad2 << R"("compression": ")" << JsonEscape(rec.compression) << "\",\n"
     << pad2 << R"("tls_slots": )" << rec.tls_slots << ",\n"
     << pad2 << R"("section_count": )" << rec.section_count << ",\n"
     << pad2 << R"("pdata_function_count": )" << rec.pdata_function_count << ",\n"
     << pad2 << R"("import_library_count": )" << rec.import_library_count << ",\n"
     << pad2 << R"("import_record_count": )" << rec.import_record_count << ",\n"
     << pad2 << R"("import_entry_count": )" << rec.import_entry_count << ",\n"
     << pad2 << R"("resolved_hle": )" << rec.resolved_hle << ",\n"
     << pad2 << R"("resolved_guest_dll": )" << rec.resolved_guest_dll << ",\n"
     << pad2 << R"("unresolved_imports": )" << rec.unresolved_imports << ",\n"
     << pad2 << R"("export_count": )" << rec.export_count << ",\n"
     << pad2 << R"("resource_count": )" << rec.resource_count << ",\n"
     << pad2 << R"("imports_by_library": {)";
  bool first_lib = true;
  for (const auto& [lib_name, count] : rec.imports_by_library) {
    if (!first_lib) {
      os << ", ";
    }
    first_lib = false;
    os << "\"" << JsonEscape(lib_name) << "\": " << count;
  }
  os << "},\n"
     << pad2 << R"("sha256": ")" << JsonEscape(rec.sha256) << "\",\n"
     << pad2 << R"("load_ms": )" << rec.load_ms;
  if (!rec.error_detail.empty()) {
    os << ",\n" << pad2 << R"("error_detail": ")" << JsonEscape(rec.error_detail) << "\"";
  }
  os << "\n" << pad << "}";
  return os.str();
}

[[nodiscard]] std::string SerializeGameRecordJson(const GameHarnessRecord& rec, int indent_spaces) {
  const std::string pad(static_cast<std::size_t>(indent_spaces), ' ');
  const std::string pad2(static_cast<std::size_t>(indent_spaces + 2), ' ');
  std::ostringstream os;
  os << std::fixed << std::setprecision(2);
  os << "{\n"
     << pad2 << R"("filename": ")" << JsonEscape(rec.filename) << "\",\n"
     << pad2 << R"("mount_ok": )" << (rec.mount_ok ? "true" : "false") << ",\n"
     << pad2 << R"("format": ")" << JsonEscape(rec.package_format) << "\",\n";
  if (rec.has_partition_offset) {
    os << pad2 << R"("partition_offset": ")" << Hex64(rec.partition_offset) << "\",\n";
  }
  os << pad2 << R"("vfs_files": )" << rec.vfs_files << ",\n"
     << pad2 << R"("vfs_dirs": )" << rec.vfs_dirs << ",\n"
     << pad2 << R"("mount_ms": )" << rec.mount_ms << ",\n"
     << pad2 << R"("total_ms": )" << rec.total_ms << ",\n"
     << pad2 << R"("xex_vfs_path": ")" << JsonEscape(rec.xex_vfs_path) << "\",\n"
     << pad2 << R"("xex": )" << SerializeXexJson(rec.xex, indent_spaces + 2);
  if (!rec.mount_error.empty()) {
    os << ",\n" << pad2 << R"("mount_error": ")" << JsonEscape(rec.mount_error) << "\"";
  }
  os << "\n" << pad << "}";
  return os.str();
}

[[nodiscard]] bool IsSupportedGameDirectory(const fs::path& dir) {
  std::error_code ec;
  const std::string name_lower = ToLowerAscii(dir.filename().string());
  if (name_lower.ends_with(".data")) {
    return false;
  }
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (ec) {
      break;
    }
    if (entry.is_regular_file(ec)) {
      const std::string fname = ToLowerAscii(entry.path().filename().string());
      if (fname == "default.xex" || fname.ends_with(".xex")) {
        return true;
      }
    }
  }
  return false;
}

int RunGamesDirHarness(const fs::path& games_dir, bool full_mode,
                       const std::optional<fs::path>& report_json,
                       const std::optional<fs::path>& baseline_dir,
                       const xmetal::memory::MemoryConfig& mem_config,
                       const xmetal::kernel::XexKeyRing& key_ring) {
  XMETAL_SIGNPOST_SCOPE(xmetal::base::LogCategory::kRuntime, "cli_games_vfs_xex");

  std::error_code ec;
  if (!fs::is_directory(games_dir, ec)) {
    std::cerr << "games-dir: directory not found: " << games_dir.string() << "\n";
    return 1;
  }

  std::vector<fs::path> candidates;
  std::optional<fs::path> dlc_dir;
  for (const auto& entry : fs::directory_iterator(games_dir, ec)) {
    if (ec) {
      break;
    }
    const fs::path& p = entry.path();
    const std::string fname = p.filename().string();
    if (!fname.empty() && fname[0] == '.') {
      continue;
    }
    if (entry.is_regular_file(ec)) {
      if (xmetal::vfs::DetectPackageFormat(p) != xmetal::vfs::PackageFormat::kUnknown) {
        candidates.push_back(p);
      }
    } else if (entry.is_directory(ec)) {
      if (EqualsIgnoreCaseAscii(fname, "dlc")) {
        dlc_dir = p;
      } else if (IsSupportedGameDirectory(p)) {
        candidates.push_back(p);
      }
    }
  }
  std::ranges::sort(candidates, [](const fs::path& a, const fs::path& b) {
    return a.filename().string() < b.filename().string();
  });

  std::vector<fs::path> dlc_files;
  if (dlc_dir.has_value()) {
    std::error_code dlc_ec;
    for (const auto& entry : fs::recursive_directory_iterator(
             *dlc_dir, fs::directory_options::skip_permission_denied, dlc_ec)) {
      if (dlc_ec) {
        break;
      }
      if (!entry.is_regular_file(dlc_ec)) {
        continue;
      }
      const fs::path& p = entry.path();
      std::error_code rel_ec;
      const fs::path rel = fs::relative(p, *dlc_dir, rel_ec);
      if (rel_ec || HasHiddenPathComponent(rel)) {
        continue;
      }
      if (xmetal::vfs::DetectPackageFormat(p) == xmetal::vfs::PackageFormat::kStfs) {
        dlc_files.push_back(p);
      }
    }
    std::ranges::sort(dlc_files, [&](const fs::path& a, const fs::path& b) {
      std::error_code sort_ec;
      return fs::relative(a, games_dir, sort_ec).generic_string() <
             fs::relative(b, games_dir, sort_ec).generic_string();
    });
  }

  if (candidates.empty() && dlc_files.empty()) {
    std::cout << "[vfs-xex] No supported titles or DLC discovered in '" << games_dir.string()
              << "'.\n";
    return 0;
  }

  xmetal::memory::Memory memory;
  if (!memory.Initialize(mem_config)) {
    std::cerr << "games-dir: failed to initialize 512 MiB UMA guest memory\n";
    return 1;
  }

  std::vector<GameHarnessRecord> records;
  records.reserve(candidates.size());
  std::vector<DlcPackageRecord> dlc_records;
  dlc_records.reserve(dlc_files.size());
  bool any_failure = false;

  std::cout << "X-Metal Phase 1 Compatibility Harness (stage=vfs-xex, mode="
            << (full_mode ? "full" : "smoke") << ", titles=" << candidates.size()
            << ", dlc=" << dlc_files.size() << ")\n";

  for (const fs::path& item : candidates) {
    const auto t0 = std::chrono::steady_clock::now();
    GameHarnessRecord rec{};
    rec.filename = item.filename().string();

    xmetal::vfs::VirtualFileSystem vfs;
    const xmetal::vfs::AutoMountResult mount =
        vfs.AutoMountPackage(item, xmetal::vfs::kCdromDevicePath, /*host_dir_read_only=*/true);
    const auto t_mount = std::chrono::steady_clock::now();
    rec.mount_ms = std::chrono::duration<double, std::milli>(t_mount - t0).count();

    if (mount.status != xmetal::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
      rec.mount_ok = false;
      rec.mount_error = std::string(xmetal::vfs::ToString(mount.status));
      rec.total_ms = rec.mount_ms;
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }

    rec.mount_ok = true;
    rec.package_format = mount.format_name;
    if (const auto* disc = dynamic_cast<const xmetal::vfs::DiscImageDevice*>(mount.device)) {
      rec.has_partition_offset = true;
      rec.partition_offset = disc->partition_offset();
    }
    CountVfsEntries(mount.device->root_entry(), &rec.vfs_files, &rec.vfs_dirs);

    rec.xex_vfs_path = FindPrimaryXexVfsPath(vfs, mount.device);
    rec.xex.name = rec.xex_vfs_path;
    if (rec.xex_vfs_path.empty()) {
      rec.xex.status = "not_found";
      rec.xex.error_detail = "No default.xex found in mounted package";
      any_failure = true;
    } else {
      xmetal::kernel::ExportResolver resolver;
      resolver.RegisterDefaultPhase1Metadata();
      xmetal::kernel::ModuleManager mod_mgr(&memory, &resolver);

      xmetal::kernel::XexLoadResult load_res{};
      xmetal::kernel::XexModule* mod =
          mod_mgr.LoadModuleFromVfs(rec.xex_vfs_path, vfs, key_ring, &load_res);

      std::optional<xmetal::kernel::ImportResolutionReport> imp_report;
      if (mod != nullptr && mod->is_loaded()) {
        imp_report = mod_mgr.ResolveImports(*mod, &vfs, &key_ring);
      }

      PopulateXexTelemetry(mod, load_res, imp_report ? &(*imp_report) : nullptr, &rec.xex);

      if (load_res.status != xmetal::kernel::XexLoadStatus::kSuccess &&
          load_res.status != xmetal::kernel::XexLoadStatus::kMissingRetailKey) {
        any_failure = true;
      }

      mod_mgr.UnloadAll();
    }

    const auto t_end = std::chrono::steady_clock::now();
    rec.total_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();

    std::cout << "  - " << rec.filename << "\n"
              << "      Format:   " << rec.package_format;
    if (rec.has_partition_offset) {
      std::cout << " (partition " << Hex64(rec.partition_offset) << ")";
    }
    std::cout << " | VFS: " << rec.vfs_files << " files, " << rec.vfs_dirs << " dirs\n"
              << "      XEX2:     status=" << rec.xex.status << " key=" << rec.xex.key_used
              << " title_id=" << Hex32Plain(rec.xex.title_id)
              << " media_id=" << Hex32Plain(rec.xex.media_id)
              << " base=" << Hex32(rec.xex.base_address) << " entry=" << Hex32(rec.xex.entry_point)
              << " size=" << rec.xex.image_size << " B\n"
              << "      Details:  " << rec.xex.encryption << "/" << rec.xex.compression
              << " | sections=" << rec.xex.section_count
              << " | .pdata=" << rec.xex.pdata_function_count
              << " | imports=" << rec.xex.import_entry_count << " (hle=" << rec.xex.resolved_hle
              << ", dll=" << rec.xex.resolved_guest_dll << ", unres=" << rec.xex.unresolved_imports
              << ")"
              << " | total=" << std::fixed << std::setprecision(1) << rec.total_ms << " ms\n";

    XMETAL_LOG_INFO(xmetal::base::LogCategory::kKernel,
                    "vfs-xex title='{}' format='{}' title_id={:08X} status={} pdata={} imports={} "
                    "total_ms={:.2f}",
                    rec.filename, rec.package_format, rec.xex.title_id, rec.xex.status,
                    rec.xex.pdata_function_count, rec.xex.import_entry_count, rec.total_ms);

    if (baseline_dir.has_value()) {
      const std::string title_folder =
          (rec.xex.title_id != 0U) ? Hex32Plain(rec.xex.title_id) : item.stem().string();
      const std::string baseline_file = (rec.xex.media_id != 0U)
                                            ? (Hex32Plain(rec.xex.media_id) + "_vfs_xex.json")
                                            : "vfs_xex.json";
      const fs::path baseline_path = *baseline_dir / title_folder / baseline_file;
      if (!WriteTextFile(baseline_path, SerializeGameRecordJson(rec, 0) + "\n")) {
        std::cerr << "  [warn] failed to write baseline JSON: " << baseline_path.string() << "\n";
      }
    }

    records.push_back(std::move(rec));
  }

  // Validate discovered STFS/LIVE DLC packages inside <games-dir>/dlc/ (read-only).
  if (dlc_dir.has_value() && !dlc_files.empty()) {
    for (const fs::path& dlc_path : dlc_files) {
      const auto t0 = std::chrono::steady_clock::now();
      DlcPackageRecord drec{};
      std::error_code rel_ec;
      drec.relative_path = fs::relative(dlc_path, games_dir, rel_ec).generic_string();
      drec.filename = dlc_path.filename().string();
      drec.expected_title_id = ExtractExpectedDlcTitleId(dlc_path, *dlc_dir);

      xmetal::vfs::VirtualFileSystem vfs;
      const xmetal::vfs::AutoMountResult mount =
          vfs.AutoMountPackage(dlc_path, xmetal::vfs::kContentDevicePath,
                               /*host_dir_read_only=*/true);
      const auto t1 = std::chrono::steady_clock::now();
      drec.mount_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

      if (mount.status != xmetal::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
        drec.mount_ok = false;
        drec.error = std::string(xmetal::vfs::ToString(mount.status));
        any_failure = true;
      } else {
        drec.mount_ok = true;
        drec.format = mount.format_name;
        if (const auto* stfs =
                dynamic_cast<const xmetal::vfs::StfsContainerDevice*>(mount.device)) {
          drec.title_id = stfs->header_info().title_id;
          drec.display_name = stfs->header_info().display_name;
          drec.allocated_blocks = stfs->header_info().total_allocated_blocks;
        }
        CountVfsEntries(mount.device->root_entry(), &drec.file_count, &drec.dir_count);

        if (drec.expected_title_id.has_value() && drec.title_id != *drec.expected_title_id) {
          drec.title_id_matches = false;
          drec.error = "Title ID mismatch (package=" + Hex32Plain(drec.title_id) +
                       ", path=" + Hex32Plain(*drec.expected_title_id) + ")";
          any_failure = true;
        }
      }

      std::cout << "  [DLC] " << drec.relative_path << "\n"
                << "      Format:   " << drec.format << " | title_id=" << Hex32Plain(drec.title_id);
      if (drec.expected_title_id.has_value()) {
        std::cout << (drec.title_id_matches ? " (match)" : " (MISMATCH)");
      }
      if (!drec.display_name.empty()) {
        std::cout << " | \"" << drec.display_name << "\"";
      }
      std::cout << " | files=" << drec.file_count << " dirs=" << drec.dir_count << " | "
                << std::fixed << std::setprecision(1) << drec.mount_ms << " ms\n";

      XMETAL_LOG_INFO(xmetal::base::LogCategory::kVfs,
                      "vfs-xex dlc='{}' format='{}' title_id={:08X} match={} files={} ok={}",
                      drec.relative_path, drec.format, drec.title_id, drec.title_id_matches,
                      drec.file_count, drec.mount_ok);
      dlc_records.push_back(std::move(drec));
    }

    if (baseline_dir.has_value()) {
      std::ostringstream dlc_os;
      dlc_os << "{\n"
             << R"(  "dlc_count": )" << dlc_records.size() << ",\n"
             << "  \"dlc_packages\": [\n";
      for (std::size_t i = 0U; i < dlc_records.size(); ++i) {
        dlc_os << "    " << SerializeDlcRecordJson(dlc_records[i], 4);
        if (i + 1U < dlc_records.size()) {
          dlc_os << ",";
        }
        dlc_os << "\n";
      }
      dlc_os << "  ]\n}\n";
      const fs::path dlc_baseline = *baseline_dir / "dlc" / "vfs_stfs.json";
      if (!WriteTextFile(dlc_baseline, dlc_os.str())) {
        std::cerr << "  [warn] failed to write DLC baseline JSON: " << dlc_baseline.string()
                  << "\n";
      }
    }
  }

  if (report_json.has_value()) {
    std::ostringstream os;
    os << "{\n"
       << "  \"stage\": \"vfs-xex\",\n"
       << R"(  "mode": ")" << (full_mode ? "full" : "smoke") << "\",\n"
       << R"(  "title_count": )" << records.size() << ",\n"
       << R"(  "dlc_count": )" << dlc_records.size() << ",\n"
       << R"(  "passed": )" << (!any_failure ? "true" : "false") << ",\n"
       << "  \"titles\": [\n";
    for (std::size_t i = 0U; i < records.size(); ++i) {
      os << "    " << SerializeGameRecordJson(records[i], 4);
      if (i + 1U < records.size()) {
        os << ",";
      }
      os << "\n";
    }
    os << "  ],\n"
       << "  \"dlc_packages\": [\n";
    for (std::size_t i = 0U; i < dlc_records.size(); ++i) {
      os << "    " << SerializeDlcRecordJson(dlc_records[i], 4);
      if (i + 1U < dlc_records.size()) {
        os << ",";
      }
      os << "\n";
    }
    os << "  ]\n}\n";
    if (!WriteTextFile(*report_json, os.str())) {
      std::cerr << "games-dir: failed to write JSON report: " << report_json->string() << "\n";
      return 1;
    }
  }

  return any_failure ? 1 : 0;
}

int RunSystemUpdateHarness(const fs::path& update_dir, bool full_mode,
                           const std::optional<fs::path>& report_json,
                           const std::optional<fs::path>& baseline_dir,
                           const xmetal::memory::MemoryConfig& mem_config,
                           const xmetal::kernel::XexKeyRing& key_ring) {
  XMETAL_SIGNPOST_SCOPE(xmetal::base::LogCategory::kRuntime, "cli_sysupdate_vfs_xex");

  std::error_code ec;
  if (!fs::is_directory(update_dir, ec)) {
    std::cerr << "system-update-dir: directory not found: " << update_dir.string() << "\n";
    return 1;
  }

  std::vector<fs::path> stfs_files;
  std::vector<fs::path> xex_files;
  for (const auto& entry : fs::directory_iterator(update_dir, ec)) {
    if (ec) {
      break;
    }
    if (!entry.is_regular_file(ec)) {
      continue;
    }
    const fs::path& p = entry.path();
    const std::string fname = p.filename().string();
    if (!fname.empty() && fname[0] == '.') {
      continue;
    }
    const std::string lower = ToLowerAscii(fname);
    if (lower.ends_with(".xex") || lower.ends_with(".lex")) {
      xex_files.push_back(p);
    } else if (xmetal::vfs::DetectPackageFormat(p) == xmetal::vfs::PackageFormat::kStfs) {
      stfs_files.push_back(p);
    }
  }

  std::ranges::sort(stfs_files, [](const fs::path& a, const fs::path& b) {
    return a.filename().string() < b.filename().string();
  });
  std::ranges::sort(xex_files, [](const fs::path& a, const fs::path& b) {
    return a.filename().string() < b.filename().string();
  });

  // In --smoke mode, validate ALL STFS/PIRS containers plus key representative .xex/.lex binaries
  // (dash.xex, AvatarEditor.xex, Xna_TitleLauncher.xex, dash.ClosedCaptionDll.xex, and a .lex).
  std::vector<fs::path> selected_xex;
  if (full_mode) {
    selected_xex = xex_files;
  } else {
    static constexpr std::string_view priority_names[] = {
        "dash.xex",
        "avatareditor.xex",
        "xna_titlelauncher.xex",
        "dash.closedcaptiondll.xex",
        "dash.fieldcalibration.lex",
    };
    std::unordered_set<std::string> added;
    for (const std::string_view pri : priority_names) {
      for (const fs::path& p : xex_files) {
        const std::string low = ToLowerAscii(p.filename().string());
        if (low == pri && added.insert(low).second) {
          selected_xex.push_back(p);
        }
      }
    }
    for (const fs::path& p : xex_files) {
      if (selected_xex.size() >= 8U) {
        break;
      }
      const std::string low = ToLowerAscii(p.filename().string());
      if (added.insert(low).second) {
        selected_xex.push_back(p);
      }
    }
  }

  xmetal::memory::Memory memory;
  if (!memory.Initialize(mem_config)) {
    std::cerr << "system-update-dir: failed to initialize 512 MiB UMA guest memory\n";
    return 1;
  }

  std::vector<StfsPackageRecord> stfs_records;
  stfs_records.reserve(stfs_files.size());
  std::vector<XexTelemetryRecord> xex_records;
  xex_records.reserve(selected_xex.size());
  bool any_failure = false;

  std::cout << "X-Metal SystemUpdate Validation (stage=vfs-xex, mode="
            << (full_mode ? "full" : "smoke") << ", stfs=" << stfs_files.size()
            << ", xex=" << selected_xex.size() << "/" << xex_files.size() << ")\n";

  // 1. Validate STFS/PIRS containers.
  for (const fs::path& p : stfs_files) {
    const auto t0 = std::chrono::steady_clock::now();
    StfsPackageRecord rec{};
    rec.filename = p.filename().string();

    xmetal::vfs::VirtualFileSystem vfs;
    const xmetal::vfs::AutoMountResult mount =
        vfs.AutoMountPackage(p, xmetal::vfs::kContentDevicePath, /*host_dir_read_only=*/true);
    const auto t1 = std::chrono::steady_clock::now();
    rec.mount_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (mount.status != xmetal::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
      rec.mount_ok = false;
      rec.error = std::string(xmetal::vfs::ToString(mount.status));
      any_failure = true;
    } else {
      rec.mount_ok = true;
      rec.format = mount.format_name;
      if (const auto* stfs = dynamic_cast<const xmetal::vfs::StfsContainerDevice*>(mount.device)) {
        rec.title_id = stfs->header_info().title_id;
        rec.display_name = stfs->header_info().display_name;
        rec.allocated_blocks = stfs->header_info().total_allocated_blocks;
      }
      CountVfsEntries(mount.device->root_entry(), &rec.file_count, &rec.dir_count);
    }

    std::cout << "  [STFS] " << rec.filename << " | " << rec.format
              << " | title_id=" << Hex32Plain(rec.title_id) << " | files=" << rec.file_count
              << " dirs=" << rec.dir_count << " | " << std::fixed << std::setprecision(1)
              << rec.mount_ms << " ms\n";

    XMETAL_LOG_INFO(xmetal::base::LogCategory::kVfs,
                    "sysupdate stfs='{}' format='{}' title_id={:08X} files={} ok={}", rec.filename,
                    rec.format, rec.title_id, rec.file_count, rec.mount_ok);
    stfs_records.push_back(std::move(rec));
  }

  // 2. Validate retail system .xex / .lex executables & DLLs.
  xmetal::kernel::ExportResolver resolver;
  resolver.RegisterDefaultPhase1Metadata();

  for (const fs::path& p : selected_xex) {
    xmetal::kernel::ModuleManager mod_mgr(&memory, &resolver);
    xmetal::kernel::XexLoadResult res{};
    xmetal::kernel::XexModule* mod = mod_mgr.LoadModuleFromHostFile(p, key_ring, &res);

    std::optional<xmetal::kernel::ImportResolutionReport> imp_report;
    if (mod != nullptr && mod->is_loaded()) {
      imp_report = mod_mgr.ResolveImports(*mod, nullptr, &key_ring);
    }

    XexTelemetryRecord xrec{};
    xrec.name = p.filename().string();
    PopulateXexTelemetry(mod, res, imp_report ? &(*imp_report) : nullptr, &xrec);

    if (res.status != xmetal::kernel::XexLoadStatus::kSuccess &&
        res.status != xmetal::kernel::XexLoadStatus::kMissingRetailKey) {
      any_failure = true;
    }

    std::cout << "  [XEX2] " << xrec.name << " | status=" << xrec.status << " key=" << xrec.key_used
              << (xrec.is_dll ? " [DLL]" : "") << (xrec.resource_only ? " [RES]" : "") << " | "
              << xrec.encryption << "/" << xrec.compression
              << " | base=" << Hex32(xrec.base_address) << " | .pdata=" << xrec.pdata_function_count
              << " | imports=" << xrec.import_entry_count << " (hle=" << xrec.resolved_hle << ")"
              << " | exports=" << xrec.export_count << " | res=" << xrec.resource_count << " | "
              << std::fixed << std::setprecision(1) << xrec.load_ms << " ms\n";

    XMETAL_LOG_INFO(xmetal::base::LogCategory::kKernel,
                    "sysupdate xex='{}' status={} dll={} pdata={} imports={} exports={} ms={:.2f}",
                    xrec.name, xrec.status, xrec.is_dll, xrec.pdata_function_count,
                    xrec.import_entry_count, xrec.export_count, xrec.load_ms);

    mod_mgr.UnloadAll();
    xex_records.push_back(std::move(xrec));
  }

  const auto build_json = [&]() -> std::string {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2);
    os << "{\n"
       << "  \"stage\": \"vfs-xex\",\n"
       << "  \"corpus\": \"system-update\",\n"
       << R"(  "mode": ")" << (full_mode ? "full" : "smoke") << "\",\n"
       << R"(  "passed": )" << (!any_failure ? "true" : "false") << ",\n"
       << "  \"stfs_packages\": [\n";
    for (std::size_t i = 0U; i < stfs_records.size(); ++i) {
      const auto& s = stfs_records[i];
      os << "    {\n"
         << R"(      "filename": ")" << JsonEscape(s.filename) << "\",\n"
         << R"(      "mount_ok": )" << (s.mount_ok ? "true" : "false") << ",\n"
         << R"(      "format": ")" << JsonEscape(s.format) << "\",\n"
         << R"(      "title_id": ")" << Hex32Plain(s.title_id) << "\",\n"
         << R"(      "display_name": ")" << JsonEscape(s.display_name) << "\",\n"
         << R"(      "file_count": )" << s.file_count << ",\n"
         << R"(      "dir_count": )" << s.dir_count << ",\n"
         << R"(      "allocated_blocks": )" << s.allocated_blocks << ",\n"
         << R"(      "mount_ms": )" << s.mount_ms << "\n"
         << "    }";
      if (i + 1U < stfs_records.size()) {
        os << ",";
      }
      os << "\n";
    }
    os << "  ],\n"
       << "  \"executables\": [\n";
    for (std::size_t i = 0U; i < xex_records.size(); ++i) {
      os << "    " << SerializeXexJson(xex_records[i], 4);
      if (i + 1U < xex_records.size()) {
        os << ",";
      }
      os << "\n";
    }
    os << "  ]\n}\n";
    return os.str();
  };

  const std::string json_text = build_json();
  if (baseline_dir.has_value()) {
    const fs::path baseline_path = *baseline_dir / "SystemUpdate" / "vfs_xex.json";
    if (!WriteTextFile(baseline_path, json_text)) {
      std::cerr << "  [warn] failed to write baseline JSON: " << baseline_path.string() << "\n";
    }
  }
  if (report_json.has_value()) {
    if (!WriteTextFile(*report_json, json_text)) {
      std::cerr << "system-update-dir: failed to write JSON report: " << report_json->string()
                << "\n";
      return 1;
    }
  }

  return any_failure ? 1 : 0;
}

int RunCli(int argc, char* argv[]) {
  if (argc <= 1) {
    PrintVersion();
    return 0;
  }

  // Register Phase 1 CVars in the centralized registry.
  auto& cvars = xmetal::base::CVarRegistry::Instance();
  auto cvar_log_level =
      cvars.Register<std::string>("general", "log_level", "warn", "CLI log verbosity level");
  auto cvar_enable_os_log =
      cvars.Register<bool>("general", "enable_os_log", true, "Emit macOS Unified Logging");
  auto cvar_enable_signposts =
      cvars.Register<bool>("general", "enable_signposts", true, "Emit os_signpost intervals");
  auto cvar_protect_zero =
      cvars.Register<bool>("memory", "protect_zero", true, "Guard guest page 0x00000000");
  auto cvar_scribble_heap = cvars.Register<bool>("memory", "scribble_heap", false,
                                                 "Fill new guest allocations with 0xCD");
  auto cvar_retail_key = cvars.Register<std::string>(
      "xex", "retail_key", "", "Optional 32-hex AES-128 XEX2 retail master key override");

  // Load config/default.config.toml (if present), then environment variables (XMETAL_*).
  std::optional<fs::path> config_override;
  bool show_version = false;
  bool show_host_info = false;
  bool show_help = false;
  bool full_mode = false;
  std::optional<fs::path> vfs_dump_path;
  std::optional<fs::path> games_dir;
  std::optional<fs::path> system_update_dir;
  std::optional<fs::path> report_json;
  std::optional<fs::path> baseline_dir;
  std::string stage;

  std::vector<std::string_view> cvar_cli_args;

  bool arg_parse_error = false;
  const auto take_value = [&](int& idx, std::string_view flag, std::string_view prefix,
                              std::string* out) -> bool {
    if (flag == prefix) {
      if (idx + 1 >= argc) {
        std::cerr << "Missing value for " << prefix << "\n";
        arg_parse_error = true;
        return true;
      }
      *out = argv[++idx];
      return true;
    }
    if (flag.starts_with(prefix) && flag.size() > prefix.size() && flag[prefix.size()] == '=') {
      *out = std::string(flag.substr(prefix.size() + 1U));
      return true;
    }
    return false;
  };

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    std::string val;

    if (arg == "--version" || arg == "-v") {
      show_version = true;
    } else if (arg == "--host-info") {
      show_host_info = true;
    } else if (arg == "--help" || arg == "-h") {
      show_help = true;
    } else if (arg == "--smoke") {
      full_mode = false;
    } else if (arg == "--full") {
      full_mode = true;
    } else if (arg == "vfs-dump") {
      if (i + 1 >= argc) {
        std::cerr << "vfs-dump requires a <path> argument\n";
        return 1;
      }
      vfs_dump_path = fs::path(argv[++i]);
    } else if (take_value(i, arg, "--games-dir", &val)) {
      games_dir = fs::path(val);
    } else if (take_value(i, arg, "--system-update-dir", &val)) {
      system_update_dir = fs::path(val);
    } else if (take_value(i, arg, "--stage", &val)) {
      stage = val;
    } else if (take_value(i, arg, "--report-json", &val)) {
      report_json = fs::path(val);
    } else if (take_value(i, arg, "--baseline-dir", &val)) {
      baseline_dir = fs::path(val);
    } else if (take_value(i, arg, "--config", &val)) {
      config_override = fs::path(val);
    } else if (arg.starts_with("--") && arg.find('.') != std::string_view::npos) {
      cvar_cli_args.push_back(arg);
      if (arg.find('=') == std::string_view::npos && i + 1 < argc &&
          !std::string_view(argv[i + 1]).starts_with("--")) {
        cvar_cli_args.emplace_back(argv[++i]);
      }
    } else {
      std::cerr << "Unknown option: " << arg << "\n";
      PrintUsage();
      return 1;
    }
    if (arg_parse_error) {
      return 1;
    }
  }

  if (show_version) {
    PrintVersion();
    return 0;
  }
  if (show_host_info) {
    PrintHostInfo();
    return 0;
  }
  if (show_help) {
    PrintUsage();
    return 0;
  }

  // Load Global TOML -> Env -> CLI CVars (strict precedence enforced by CVarRegistry).
  std::error_code ec;
  const fs::path toml_path = config_override.value_or(fs::path("config") / "default.config.toml");
  if (fs::is_regular_file(toml_path, ec)) {
    (void)cvars.LoadTomlFile(toml_path, xmetal::base::CVarSource::kGlobalToml);
  }
  (void)cvars.LoadFromEnvironment("XMETAL_");
  if (!cvar_cli_args.empty()) {
    const auto parse_res = cvars.ParseCommandLine(cvar_cli_args);
    for (const auto& err : parse_res.errors) {
      std::cerr << "CVar error: " << err << "\n";
    }
    if (!parse_res.errors.empty()) {
      return 1;
    }
  }

  // Initialize Unified Logging (com.xmetal.emulator) + spdlog.
  // Keep CLI stdout clean by routing logs at info+ to os_log while keeping console logs at warn+
  // unless the user explicitly requested trace/debug via CLI/Env.
  xmetal::base::LogConfig log_cfg{};
  log_cfg.enable_os_log = cvar_enable_os_log.Get();
  log_cfg.enable_console = (cvar_log_level.Source() >= xmetal::base::CVarSource::kEnv);
  if (const auto parsed_level = xmetal::base::ParseLogLevel(cvar_log_level.Get())) {
    log_cfg.level = *parsed_level;
  } else {
    log_cfg.level = xmetal::base::LogLevel::kInfo;
  }
  xmetal::base::InitLogging(log_cfg);
  xmetal::base::SetSignpostsEnabled(cvar_enable_signposts.Get());

  int exit_code = 0;

  if (vfs_dump_path.has_value()) {
    exit_code = RunVfsDump(*vfs_dump_path);
  } else if (games_dir.has_value() || system_update_dir.has_value()) {
    if (stage.empty()) {
      stage = "vfs-xex";
    }
    if (!EqualsIgnoreCaseAscii(stage, "vfs-xex")) {
      std::cerr << "Unsupported Phase 1 stage '" << stage << "' (supported: vfs-xex)\n";
      exit_code = 1;
    } else {
      xmetal::memory::MemoryConfig mem_cfg{};
      mem_cfg.protect_zero = cvar_protect_zero.Get();
      mem_cfg.scribble_heap = cvar_scribble_heap.Get();

      xmetal::kernel::XexKeyRing key_ring;
      (void)key_ring.LoadFromDefaultLocations(cvar_retail_key.Get());

      if (games_dir.has_value()) {
        const int rc =
            RunGamesDirHarness(*games_dir, full_mode, report_json, baseline_dir, mem_cfg, key_ring);
        if (rc != 0) {
          exit_code = rc;
        }
      }
      if (system_update_dir.has_value()) {
        const int rc = RunSystemUpdateHarness(*system_update_dir, full_mode, report_json,
                                              baseline_dir, mem_cfg, key_ring);
        if (rc != 0) {
          exit_code = rc;
        }
      }
    }
  } else {
    PrintUsage();
    exit_code = 1;
  }

  xmetal::base::FlushLogs();
  xmetal::base::ShutdownLogging();
  return exit_code;
}

}  // namespace

int main(int argc, char* argv[]) {
  try {
    return RunCli(argc, argv);
  } catch (const std::exception& ex) {
    std::cerr << "xmetal-cli: unhandled exception: " << ex.what() << "\n";
    return 1;
  } catch (...) {
    std::cerr << "xmetal-cli: unhandled unknown exception\n";
    return 1;
  }
}
